"""A bounded scored workflow shared by controlled outputs and real generation."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .calls import score_prediction
from .native import MODEL_ID, MODEL_REVISION, render_input
from .metrics import METRICS, aggregate_metrics, prediction_outcome, render_metrics_report


def _identity(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class ControlledSource:
    """Replay independently supplied native outputs; never derive them from labels."""
    kind = 'controlled_fixture'
    metadata: dict = {'generation': 'replayed', 'actual_model_inference': False}

    def __init__(self, responses: list[str], tokenizer):
        self.responses = list(responses)
        self.tokenizer = tokenizer
        self.position = 0

    def predict(self, rendered: dict) -> dict:
        if self.position >= len(self.responses):
            raise RuntimeError('controlled prediction source exhausted')
        raw = self.responses[self.position]
        self.position += 1
        ids = self.tokenizer.encode(raw, add_special_tokens=False)
        return dict(raw_text=raw, raw_token_ids=ids, latency_seconds=None,
                    generation_complete=True, truncated=False)


def run_evaluation(records: list[dict], catalog: list[dict], tokenizer, source, output_dir: str | Path,
                   *, provenance: dict, max_input_tokens: int = 4096,
                   restart_from: str | Path | None = None,
                   freeze_manifest: str | Path | None = None, experiment_id: str | None = None,
                   records_path: str | Path | None = None, dataset_root: str | Path | None = None) -> dict:
    """Run once; persist every prediction and keep infrastructure errors separate."""
    if not records:
        raise ValueError('dry-run requires at least one incident')
    records = sorted(deepcopy(records), key=lambda r: r['incident']['incident_id'])
    catalog = deepcopy(catalog)
    provenance = deepcopy(provenance)
    from .test_access import guard_evaluation
    if dataset_root is not None and not isinstance(source, ControlledSource):
        from .test_access import DATASET
        if Path(dataset_root).resolve() != DATASET.resolve():
            raise ValueError('real inference requires the protected experiment dataset; fixture roots are controlled-output only')
    official_test = guard_evaluation(records, catalog, tokenizer, source, provenance, max_input_tokens,
                                     freeze_manifest, experiment_id, records_path, dataset_root)
    catalog_sha256 = provenance.get('audit', {}).get('catalog_sha256', _identity(catalog))
    source_metadata = deepcopy(source.metadata)
    configuration = dict(model_id=MODEL_ID, model_revision=MODEL_REVISION,
        tokenizer_id=MODEL_ID, tokenizer_revision=MODEL_REVISION, max_input_tokens=max_input_tokens,
        source_kind=source.kind, source=source_metadata, catalog_sha256=catalog_sha256,
        template_sha256=hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        records_sha256=_identity(records),
        provenance=deepcopy(provenance),
        implementation_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ('corpus.py', 'native.py', 'runtime.py', 'calls.py', 'dry_run.py', 'metrics.py', 'experiment.py')})
    configuration_id = _identity(configuration)
    previous = None
    if restart_from is not None:
        previous = json.loads((Path(restart_from) / 'run.json').read_text(encoding='utf-8'))
        if previous['status'] not in ('failed', 'running') or previous['configuration_id'] != configuration_id:
            raise ValueError('restart requires an incomplete attempt with identical configuration and records')
    output = Path(output_dir)
    official_attempt = None
    if official_test:
        assert freeze_manifest is not None
        from .attempts import begin_attempt
        official_attempt = begin_attempt(freeze_manifest, source.metadata['model_arm'], output,
                                         configuration_id, restart_from=restart_from)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', source_kind=source.kind, model_id=MODEL_ID, model_revision=MODEL_REVISION,
                  evidence_kind='controlled_fixture' if isinstance(source, ControlledSource) else 'model',
                  source=source_metadata, provenance=provenance, run_id=output.name,
                  configuration=configuration, configuration_id=configuration_id,
                  started_at_utc=datetime.now(timezone.utc).isoformat(), completed_at_utc=None,
                  restart_of=previous['run_id'] if previous else None,
                  attempted_records=0, completed_records=0,
                  selected_incident_ids=[r['incident']['incident_id'] for r in records])
    if official_test:
        assert freeze_manifest is not None
        from .pilot import file_checksum
        report.update(experiment_id=experiment_id, freeze_sha256=file_checksum(Path(freeze_manifest)),
                      official_attempt=str(official_attempt))
    manifest = output / 'run.json'
    manifest.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    completed = 0
    predictions = []
    try:
        with (output / 'predictions.jsonl').open('x', encoding='utf-8') as saved:
            for record in records:
                if source.metadata != source_metadata:
                    raise RuntimeError('source configuration changed during evaluation')
                if hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != configuration['template_sha256']:
                    raise RuntimeError('native template changed during evaluation')
                rendered = render_input(record, catalog, tokenizer, max_input_tokens=max_input_tokens)
                report['attempted_records'] += 1
                prediction = source.predict(rendered)
                if source.metadata != source_metadata:
                    raise RuntimeError('source configuration changed during evaluation')
                scored = score_prediction(prediction['raw_text'], record['expected_tool_call'], catalog,
                                          record['available_tools'])
                if prediction['truncated'] or not prediction['generation_complete']:
                    scored.update(error='generation_truncated', tool_choice_match=False, complete_call_match=False)
                artifact = dict(incident_id=record['incident']['incident_id'],
                    expected_tool_call=deepcopy(record['expected_tool_call']),
                    prompt_text=rendered['text'], prompt_token_ids=rendered['input_ids'],
                    prompt_sha256=rendered['prompt_sha256'], template_sha256=rendered['template_sha256'],
                    prompt_token_count=len(rendered['input_ids']),
                    generated_token_count=len(prediction['raw_token_ids']), **prediction, **scored)
                artifact.update(configuration_id=configuration_id, catalog_sha256=catalog_sha256,
                    outcome=prediction_outcome(artifact),
                    failure_flags=dict(incorrect_tool=artifact['call'] is not None and not artifact['tool_choice_match'],
                        incorrect_arguments=artifact['call'] is not None and not artifact['argument_exact_match'],
                        schema_violation=artifact['error'] == 'schema_invalid',
                        malformed=artifact['parse_error'] is not None, truncated=artifact['truncated']))
                saved.write(json.dumps(artifact) + '\n')
                saved.flush()
                completed += 1
                report['completed_records'] = completed
                predictions.append(artifact)
        metrics = aggregate_metrics(predictions, [e['function']['name'] for e in catalog])
        report.update(status='completed', counts=metrics['counts'], metrics=metrics['rates'],
                      completed_at_utc=datetime.now(timezone.utc).isoformat())
        (output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
        (output / 'report.md').write_text(render_metrics_report(metrics, report), encoding='utf-8')
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        report.update(status='failed', completed_records=completed, error_category='infrastructure_failure',
                      error_type=type(exc).__name__, error=str(exc),
                      failed_at_utc=datetime.now(timezone.utc).isoformat())
        manifest.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        if official_attempt is not None:
            from .attempts import finish_attempt
            finish_attempt(official_attempt, 'failed')
        raise
    manifest.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if official_attempt is not None:
        from .attempts import finish_attempt
        finish_attempt(official_attempt, 'completed')
    return report


# Keep the Issue #2 public entry point on exactly the same execution path.
run_dry_run = run_evaluation

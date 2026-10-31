"""A bounded scored workflow shared by controlled outputs and real generation."""
from copy import deepcopy
import json
from pathlib import Path

from .calls import score_prediction
from .native import MODEL_ID, MODEL_REVISION, render_input


METRICS = ('tool_choice_match', 'argument_exact_match', 'schema_valid', 'complete_call_match')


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


def run_dry_run(records: list[dict], catalog: list[dict], tokenizer, source, output_dir: str | Path,
                *, provenance: dict, max_input_tokens: int = 4096) -> dict:
    """Run once; persist every prediction and keep infrastructure errors separate."""
    if not records:
        raise ValueError('dry-run requires at least one incident')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', source_kind=source.kind, model_id=MODEL_ID, model_revision=MODEL_REVISION,
                  source=source.metadata, provenance=provenance,
                  selected_incident_ids=[r['incident']['incident_id'] for r in records])
    manifest = output / 'run.json'
    manifest.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    counts = {key: 0 for key in METRICS}
    completed = 0
    try:
        with (output / 'predictions.jsonl').open('x', encoding='utf-8') as saved:
            for record in records:
                rendered = render_input(record, catalog, tokenizer, max_input_tokens=max_input_tokens)
                prediction = source.predict(rendered)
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
                saved.write(json.dumps(artifact) + '\n')
                saved.flush()
                completed += 1
                for key in METRICS:
                    counts[key] += int(scored[key])
        report.update(status='completed', counts=dict(records=completed, **counts),
            metrics={key.replace('_match', '') + ('_accuracy' if key.endswith('_match') else '_rate'): value / completed
                     for key, value in counts.items()})
    except Exception as exc:
        report.update(status='failed', completed_records=completed, error_category='infrastructure_failure',
                      error_type=type(exc).__name__, error=str(exc))
        manifest.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        raise
    manifest.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report

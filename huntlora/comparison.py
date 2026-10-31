"""Offline paired reporting over the shared evaluation runner's saved artifacts."""
import json
import hashlib
from pathlib import Path

from .calls import score_prediction
from .corpus import _read
from .metrics import aggregate_metrics, RATE_NAMES
from .dry_run import _identity
from .native import MODEL_ID, MODEL_REVISION
from .uncertainty import BOOTSTRAP_SEED, BOOTSTRAP_REPLICATES, paired_uncertainty
from .comparison_report import error_flags, render_comparison

CATEGORIES = ('both_correct', 'both_wrong', 'corrected', 'regressed')


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_settings(runs: list[dict], predictions: list[list[dict]], records: list[dict],
                       catalog: list[dict], catalog_path: Path, records_path: Path) -> dict:
    configs = [r['configuration'] for r in runs]
    keys = ('model_id', 'model_revision', 'tokenizer_id', 'tokenizer_revision', 'max_input_tokens',
            'catalog_sha256', 'template_sha256', 'records_sha256')
    if any(not configs[0].get(k) or configs[0][k] != configs[1].get(k) for k in keys):
        raise ValueError('incompatible model, tokenizer, catalog, template or input configuration')
    if configs[0]['model_id'] != MODEL_ID or configs[0]['model_revision'] != MODEL_REVISION:
        raise ValueError('model configuration must identify the pinned FunctionGemma base')
    if configs[0]['records_sha256'] != _identity(records):
        raise ValueError('frozen input configuration checksum differs')
    kinds = [r['source_kind'] for r in runs]
    fixture = kinds == ['controlled_fixture', 'controlled_fixture']
    if not fixture and kinds != ['pretrained_model', 'adapter_model']:
        raise ValueError('require two controlled fixtures or untouched base and adapter model arms')
    for run, rows, config in zip(runs, predictions, configs):
        if run['configuration_id'] != _identity(config):
            raise ValueError('configuration checksum mismatch')
        if any(run[k] != config[k] for k in ('model_id', 'model_revision', 'source_kind', 'source', 'provenance')):
            raise ValueError('run provenance differs from configuration')
        if config['catalog_sha256'] not in (_sha(catalog_path), _identity(catalog)):
            raise ValueError('canonical catalog checksum mismatch')
        for name in ('corpus.py', 'native.py', 'runtime.py', 'calls.py', 'dry_run.py', 'metrics.py', 'experiment.py'):
            if config['implementation_sha256'].get(name) != _sha(Path(__file__).parent / name):
                raise ValueError(f'incompatible scoring/prompt implementation: {name}')
        if not fixture:
            hashes = run['provenance']['audit']['source_sha256']
            if hashes.get(f'data/{run["provenance"]["split"]}.jsonl') != _sha(records_path):
                raise ValueError('frozen split provenance checksum mismatch')
            if not run['source']['actual_model_inference']:
                raise ValueError('real runs require actual inference without fallback')
        for row, record in zip(rows, records):
            if row['configuration_id'] != run['configuration_id']:
                raise ValueError('prediction configuration mismatch')
            if _identity(row['expected_tool_call']) != _identity(record['expected_tool_call']):
                raise ValueError('ground-truth label mismatch')
            if any(row.get(k) for k in ('fallback', 'fallback_used', 'repaired', 'manually_repaired')):
                raise ValueError('fallback or repaired prediction prohibited')
            if (row['catalog_sha256'] != config['catalog_sha256']
                    or row['template_sha256'] != config['template_sha256']
                    or row['prompt_sha256'] != hashlib.sha256(row['prompt_text'].encode()).hexdigest()):
                raise ValueError('prompt/catalog checksum mismatch')
    if runs[0]['provenance'] != runs[1]['provenance']:
        raise ValueError('incompatible dataset split provenance')
    for base, tuned in zip(*predictions):
        if any(base[k] != tuned[k] for k in ('prompt_sha256', 'prompt_text', 'prompt_token_ids')):
            raise ValueError('paired prompt inputs differ')
    if not fixture:
        base, tuned = (r['source'] for r in runs)
        if base['model_arm'] != 'base' or base['adapter_sha256'] is not None or tuned['model_arm'] != 'adapter':
            raise ValueError('incorrect model/adapter identity')
        adapter = tuned['adapter_sha256']
        if not isinstance(adapter, str) or len(adapter) != 64 or any(c not in '0123456789abcdef' for c in adapter):
            raise ValueError('missing immutable adapter checksum')
        for key in ('generation_config', 'seed', 'use_model_defaults', 'attention_implementation', 'dtype'):
            if key not in base or base[key] != tuned.get(key):
                raise ValueError(f'incompatible decoding configuration: {key}')
        for package in ('transformers', 'tokenizers', 'torch', 'jinja2', 'jsonschema'):
            if not base['packages'].get(package) or base['packages'][package] != tuned['packages'].get(package):
                raise ValueError(f'incompatible runtime package: {package}')
    return dict(status='passed', source_kind='controlled_fixture' if fixture else 'model',
                checks=['complete unique coverage', 'unchanged order', 'frozen split and labels',
                        'canonical tools', 'identical prompts and tokens', 'configuration checksums',
                        'shared parsing and scoring implementation', 'model and adapter identity',
                        'compatible decoding', 'no recorded fallback or repairs'],
                limitation='Unsigned local artifacts establish recorded provenance, not tamper-proof authenticity.')


def _validate_coverage(runs: list[dict], predictions: list[list[dict]], ids: list[str]) -> None:
    for run, rows in zip(runs, predictions):
        if run['status'] != 'completed' or not run['completed_at_utc']:
            raise ValueError('comparison requires successfully completed runs')
        actual = [r['incident_id'] for r in rows]
        if len(set(actual)) != len(actual):
            raise ValueError('duplicate incident IDs in predictions')
        if set(actual) != set(ids):
            raise ValueError('incident coverage differs from frozen records')
        if actual != ids or run['selected_incident_ids'] != ids:
            raise ValueError('changed incident order is incompatible with Issue #5')
        if run['completed_records'] != len(ids) or run['attempted_records'] != len(ids):
            raise ValueError('incomplete run coverage')


def compare_runs(baseline_run: str | Path, finetuned_run: str | Path, *,
                 records_path: str | Path, family_metadata_path: str | Path,
                 catalog_path: str | Path, output_dir: str | Path,
                 bootstrap_seed: int = BOOTSTRAP_SEED, bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
                 freeze_manifest: str | Path | None = None, experiment_id: str | None = None,
                 dataset_root: str | Path | None = None) -> dict:
    """Recompute saved predictions and write a fresh paired comparison directory."""
    try:
        return _compare_runs(baseline_run, finetuned_run, records_path=records_path,
            family_metadata_path=family_metadata_path, catalog_path=catalog_path, output_dir=output_dir,
            bootstrap_seed=bootstrap_seed, bootstrap_replicates=bootstrap_replicates,
            freeze_manifest=freeze_manifest, experiment_id=experiment_id, dataset_root=dataset_root)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f'invalid comparison artifact: missing or malformed field {exc}') from exc


def _compare_runs(baseline_run, finetuned_run, *, records_path, family_metadata_path,
                  catalog_path, output_dir, bootstrap_seed, bootstrap_replicates,
                  freeze_manifest, experiment_id, dataset_root) -> dict:
    from .test_access import guard_comparison_paths
    runs = [_read(Path(root) / 'run.json') for root in (baseline_run, finetuned_run)]
    for run in runs:
        run['source_kind']
        run['provenance']
    if runs[0]['provenance'] != runs[1]['provenance']:
        raise ValueError('incompatible paired split provenance')
    for run, root in zip(runs, (baseline_run, finetuned_run)):
        run['_artifact_root'] = str(Path(root).resolve())
    official = guard_comparison_paths(Path(records_path), runs, freeze_manifest, experiment_id,
                                      bootstrap_seed, bootstrap_replicates, dataset_root)
    if official:
        frozen = _read(Path(freeze_manifest))
        for actual, expected in ((catalog_path, Path(frozen['dataset']['root']) / 'configs/tools.json'),
                                  (family_metadata_path, Path(frozen['dataset']['root']) / 'data/label_rationales.jsonl')):
            if Path(actual).resolve() != expected.resolve():
                raise ValueError('frozen comparison catalog/membership artifact path differs')
    catalog = _read(Path(catalog_path))
    source_records = sorted(_read(Path(records_path)), key=lambda r: r['incident']['incident_id'])
    records = {r['incident']['incident_id']: r for r in source_records}
    if not records or len(records) != len(source_records):
        raise ValueError('frozen records require nonempty unique incident coverage')
    predictions = [_read(Path(root) / 'predictions.jsonl') for root in (baseline_run, finetuned_run)]
    _validate_coverage(runs, predictions, sorted(records))
    checks = _validate_settings(runs, predictions, source_records, catalog, Path(catalog_path), Path(records_path))
    family_path = Path(family_metadata_path)
    members = [r for r in _read(family_path) if r['incident_id'] in records]
    if len(members) != len(records) or len({r['incident_id'] for r in members}) != len(records):
        raise ValueError('family metadata requires exact unique incident coverage')
    if any(r['split'] != runs[0]['provenance']['split'] for r in members):
        raise ValueError('family metadata split differs')
    if checks['source_kind'] == 'model':
        if runs[0]['provenance']['audit']['source_sha256'].get('data/label_rationales.jsonl') != _sha(family_path):
            raise ValueError('family metadata checksum differs from frozen audit')
    families = {r['incident_id']: r['family_id'] for r in members}
    scored = []
    for rows in predictions:
        arm = {}
        for row in rows:
            record = records[row['incident_id']]
            score = score_prediction(row['raw_text'], record['expected_tool_call'], catalog, record['available_tools'])
            score['call_error'] = score['error']
            if row['truncated'] or not row['generation_complete']:
                score.update(error='generation_truncated', tool_choice_match=False, complete_call_match=False)
            arm[row['incident_id']] = {**row, **score}
        scored.append(arm)
    paired = []
    for iid in sorted(records):
        base, tuned = (arm[iid] for arm in scored)
        b, t = base['complete_call_match'], tuned['complete_call_match']
        category = ('both_correct' if t else 'regressed') if b else ('corrected' if t else 'both_wrong')
        paired.append(dict(incident_id=iid, family_id=families[iid], expected_tool_call=records[iid]['expected_tool_call'],
                           baseline=base, finetuned=tuned, baseline_correct=b, finetuned_correct=t, category=category))
    metrics = [aggregate_metrics(list(arm.values()), [t['function']['name'] for t in catalog]) for arm in scored]
    counts = {category: sum(p['category'] == category for p in paired) for category in CATEGORIES}
    differences = {name: 100 * (metrics[1]['rates'][name] - metrics[0]['rates'][name]) for name in RATE_NAMES}
    differences['complete_call_accuracy'] = 100 * (counts['corrected'] - counts['regressed']) / len(paired)
    result = dict(baseline_run_id=runs[0]['run_id'], finetuned_run_id=runs[1]['run_id'],
                  dataset_split=runs[0]['provenance']['split'], total_incidents=len(paired),
                  baseline=metrics[0], finetuned=metrics[1], differences_pp=differences,
                  paired_counts=counts, net_improvement=counts['corrected'] - counts['regressed'],
                  comparability_checks=checks)
    uncertainty = paired_uncertainty(paired, seed=bootstrap_seed, replicates=bootstrap_replicates)
    result['paired_incident_ids'] = {c: [p['incident_id'] for p in paired if p['category'] == c] for c in CATEGORIES}
    result['per_tool_differences_pp'] = {
        tool: {name: (100 * (metrics[1]['per_tool'][tool]['rates'][name] - group['rates'][name])
                      if group['denominator'] else None) for name in RATE_NAMES}
        for tool, group in metrics[0]['per_tool'].items()}
    result['error_flags'] = {name: {flag: sum(error_flags(row)[flag] for row in arm.values())
                                 for flag in error_flags(next(iter(arm.values())))}
                             for name, arm in zip(('baseline', 'finetuned'), scored)}
    result['run_configuration'] = {name: run['configuration'] for name, run in zip(('baseline', 'finetuned'), runs)}
    result['input_sha256'] = {name: _sha(Path(path)) for name, path in
        (('records', records_path), ('family_metadata', family_metadata_path), ('catalog', catalog_path))}
    result['run_artifact_sha256'] = {name: {file: _sha(Path(root) / file) for file in ('run.json', 'predictions.jsonl')}
                                    for name, root in zip(('baseline', 'finetuned'), (baseline_run, finetuned_run))}
    conditions = ('device', 'device_name', 'device_memory_bytes', 'dtype', 'cuda_version', 'python', 'platform', 'timing')
    environments = [{key: run['source'].get(key) for key in conditions} for run in runs]
    controlled_latency = checks['source_kind'] == 'model' and all(environments[0].values()) and environments[0] == environments[1]
    result['latency'] = dict(controlled_comparison=bool(controlled_latency),
        interpretation=('Matched recorded timing and hardware conditions; first-call effects included.' if controlled_latency
                        else 'Latency reported separately; no controlled speed comparison because hardware/timing is missing or incompatible.'),
        **{name: dict(environment=env, **metric['latency_seconds'])
           for name, env, metric in zip(('baseline', 'finetuned'), environments, metrics)})
    _write_artifacts(Path(output_dir), result, paired, uncertainty)
    return result


def _write_artifacts(output: Path, result: dict, paired: list[dict], uncertainty: dict) -> None:
    # Render before creating a directory so malformed reports cannot look official.
    artifacts = {'comparison.json': json.dumps(result, indent=2) + '\n',
                 'paired_outcomes.jsonl': ''.join(json.dumps(p) + '\n' for p in paired),
                 'uncertainty.json': json.dumps(uncertainty, indent=2) + '\n',
                 'comparison.md': render_comparison(result, paired, uncertainty)}
    output.mkdir(parents=True, exist_ok=False)
    for name, text in artifacts.items():
        (output / name).write_text(text, encoding='utf-8')

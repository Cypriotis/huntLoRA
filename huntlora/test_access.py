"""Shared evaluation access checks; a split label never grants development access."""
import hashlib
from pathlib import Path

from .corpus import _read
from .pilot import file_checksum


PROJECT = Path(__file__).resolve().parents[1]
DATASET = PROJECT / 'security-incident-dataset'


def development_audit(project: Path, dataset: Path) -> dict:
    """Revalidate historical dataset hashes without parsing held-out narratives."""
    from copy import deepcopy
    from .pilot import read_json
    baseline = project / 'artifacts/baseline/validation/untouched-base-v1-001/run.json'
    audit = deepcopy(read_json(baseline)['provenance']['audit'])
    for name, digest in audit['source_sha256'].items():
        if file_checksum(dataset / name) != digest:
            raise ValueError(f'changed frozen dataset asset: {name}')
    if file_checksum(project / 'examples/tools.json') != audit['catalog_sha256']:
        raise ValueError('changed canonical tools')
    audit['dataset_root'] = str(dataset.resolve())
    return audit


def development_records(records: list[dict], dataset: Path) -> bool:
    """Accept only exact rows from train/validation; never open the held-out file."""
    from .dry_run import _identity
    if dataset.resolve() == DATASET.resolve():
        development_audit(PROJECT, dataset)
    known: set[str] = set()
    for split in ('train', 'validation'):
        path = dataset / f'data/{split}.jsonl'
        known.update(_identity(row) for row in _read(path))
    return bool(records) and all(_identity(row) in known for row in records)


def requires_lock(records: list[dict], provenance: dict, source_kind: str,
                  dataset: str | Path | None = None) -> bool:
    if provenance.get('split') == 'test':
        return True
    if source_kind == 'controlled_fixture':
        return False
    return not development_records(records, Path(dataset) if dataset is not None else DATASET)


def guard_evaluation(records, catalog, tokenizer, source, provenance, max_input_tokens,
                     freeze_manifest, experiment_id, records_path, dataset=None) -> bool:
    """Return whether this is an authorized official test arm; fail before prediction."""
    from .freeze import preflight_test, read_json
    from .native import MODEL_ID, MODEL_REVISION
    from .dry_run import _identity
    if not requires_lock(records, provenance, source.kind, dataset):
        if freeze_manifest is not None:
            raise ValueError('frozen test request cannot evaluate a development subset')
        return False
    request = dict(experiment_id=experiment_id, split=provenance.get('split'),
        model_id=MODEL_ID, model_revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION,
        records_path=str(records_path) if records_path else None,
        catalog_path=None, adapter_path=None, source=source.metadata,
        max_input_tokens=max_input_tokens,
        template_sha256=hashlib.sha256(tokenizer.chat_template.encode()).hexdigest())
    if freeze_manifest is not None:
        frozen = read_json(Path(freeze_manifest))
        request['catalog_path'] = str(Path(frozen['dataset']['root']) / 'configs/tools.json')
        if source.metadata.get('model_arm') == 'adapter':
            request['adapter_path'] = getattr(source, 'adapter_path', None)
            if request['adapter_path'] is None:
                raise ValueError('selected adapter path is required for frozen evaluation')
    preflight_test(freeze_manifest, request)
    frozen = read_json(Path(freeze_manifest))
    # Only after valid authorization may the caller's in-memory records be checked
    # against the actual held-out corpus, including exact coverage and ordering.
    expected = sorted(_read(Path(request['records_path'])), key=lambda r: r['incident']['incident_id'])
    if _identity(records) != _identity(expected):
        raise ValueError('frozen test incidents/subset/order differ')
    if _identity(catalog) != _identity(_read(Path(request['catalog_path']))):
        raise ValueError('frozen canonical tool definitions differ')
    if provenance.get('audit') != frozen['dataset']['audit']:
        raise ValueError('frozen dataset audit differs')
    return True


def guard_comparison_paths(records_path: Path, runs: list[dict], freeze_manifest,
                           experiment_id, bootstrap_seed, bootstrap_replicates, dataset=None) -> bool:
    """Authorize before loading records or predictions, including disguised test paths."""
    from .freeze import verify_freeze, read_json
    fixtures = all(r.get('source_kind') == 'controlled_fixture' for r in runs)
    if dataset is not None and not all(r.get('evidence_kind') == 'controlled_fixture' for r in runs):
        if Path(dataset).resolve() != DATASET.resolve():
            raise ValueError('alternative dataset roots require controlled fixture evidence')
    fixture_dataset = Path(dataset) if dataset is not None else None
    dataset = fixture_dataset if fixture_dataset is not None else DATASET
    heldout = dataset / 'data/test.jsonl'
    heldout_hash = None
    if fixture_dataset is not None and heldout.is_file():
        heldout_hash = file_checksum(heldout)
    elif (PROJECT / 'artifacts/baseline/validation/untouched-base-v1-001/run.json').is_file():
        baseline = read_json(PROJECT / 'artifacts/baseline/validation/untouched-base-v1-001/run.json')
        heldout_hash = baseline['provenance']['audit']['source_sha256']['data/test.jsonl']
    known_test = records_path.resolve() == heldout.resolve() or (heldout_hash is not None and file_checksum(records_path) == heldout_hash)
    dataset_hashes = ({file_checksum(dataset / f'data/{split}.jsonl') for split in ('train', 'validation')}
                      if not fixtures else set())
    official = (known_test or any(r.get('provenance', {}).get('split') == 'test' for r in runs)
                or (not fixtures and file_checksum(records_path) not in dataset_hashes))
    if not official:
        if freeze_manifest is not None:
            raise ValueError('frozen comparison requires held-out records')
        return False
    if freeze_manifest is None or verify_freeze(freeze_manifest)['status'] != 'READY':
        raise ValueError('paired held-out comparison requires a valid experiment freeze')
    frozen = read_json(Path(freeze_manifest))
    if (experiment_id != frozen['experiment_id']
            or records_path.resolve() != (Path(frozen['dataset']['root']) / 'data/test.jsonl').resolve()
            or bootstrap_seed != frozen['metrics']['uncertainty']['seed']
            or bootstrap_replicates != frozen['metrics']['uncertainty']['replicates']):
        raise ValueError('frozen paired dataset/uncertainty settings differ')
    for run, arm in zip(runs, ('base', 'adapter')):
        if (run.get('freeze_sha256') != file_checksum(Path(freeze_manifest))
                or run.get('experiment_id') != experiment_id or run['source']['model_arm'] != arm):
            raise ValueError('paired arms belong to different or missing freezes')
        from .attempts import verify_official_attempt
        from .freeze import preflight_test
        record = verify_official_attempt(run['official_attempt'], run['_artifact_root'])
        if (record['freeze_sha256'] != file_checksum(Path(freeze_manifest))
                or record['configuration_id'] != run['configuration_id'] or record['arm'] != arm):
            raise ValueError('official attempt configuration differs')
        config = run['configuration']
        preflight_test(freeze_manifest, dict(experiment_id=experiment_id, split=run['provenance']['split'],
            model_id=config['model_id'], model_revision=config['model_revision'], tokenizer_revision=config['tokenizer_revision'],
            records_path=str(records_path), catalog_path=str(Path(frozen['dataset']['root']) / 'configs/tools.json'),
            adapter_path=frozen['adapter']['path'] if arm == 'adapter' else None,
            source=run['source'], max_input_tokens=config['max_input_tokens'], template_sha256=config['template_sha256']))
    return True

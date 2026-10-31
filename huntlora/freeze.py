"""Immutable local protocol locks. No command in this module performs inference."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import re
import subprocess
import sys

from .native import MODEL_ID, MODEL_REVISION
from .pilot import configuration_checksum, file_checksum, read_json, select_checkpoint


def serialize_manifest(value: dict) -> bytes:
    """Canonical UTF-8 JSON, including a single final newline."""
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                       allow_nan=False) + '\n').encode('utf-8')


def validate_manifest(manifest: dict) -> None:
    """Reject incomplete locks rather than interpreting missing settings as defaults."""
    from jsonschema import validate, ValidationError
    digest = {'type': 'string', 'pattern': '^[0-9a-f]{64}$'}
    hashes = {'type': 'object', 'minProperties': 1, 'additionalProperties': digest}
    text = {'type': 'string', 'minLength': 1}
    positive = {'type': 'integer', 'minimum': 1}
    def obj(properties):
        return {'type': 'object', 'properties': properties, 'required': list(properties)}
    source = obj(dict(model_arm={'const': 'base'}, adapter_sha256={'type': 'null'},
        actual_model_inference={'const': True}, device=text, dtype=text,
        generation_config=obj(dict(do_sample={'const': False}, max_new_tokens=positive)),
        packages={'type': 'object', 'minProperties': 1, 'additionalProperties': text},
        seed={'const': 0}, use_model_defaults={'const': False}, attention_implementation={'const': 'eager'},
        timing=text, python=text, platform=text))
    uncertainty = obj(dict(method=text, seed={'type': 'integer'}, replicates={'type': 'integer', 'minimum': 100},
        interval={'const': [0.025, 0.975]}, quantile=text, family_size={'const': 5}))
    fields = dict(schema_version={'const': 1}, state={'const': 'frozen'},
        experiment_id={'type': 'string', 'pattern': r'^[A-Za-z0-9][A-Za-z0-9_-]*$'},
        frozen_at_utc={'type': 'string', 'minLength': 20}, project_root={'type': 'string'},
        git_commit={'type': 'string', 'pattern': '^[0-9a-f]{40}$'},
        model={'type': 'object', 'required': ['model_id', 'revision', 'tokenizer_revision'],
               'properties': {'model_id': {'const': MODEL_ID}, 'revision': {'const': MODEL_REVISION},
                              'tokenizer_revision': {'const': MODEL_REVISION}}},
        dataset=obj(dict(root=text, audit=obj(dict(source_sha256=hashes, membership_sha256=digest,
            catalog_sha256=digest, counts=obj(dict(incidents={'const': 500},
            splits={'const': {'train': 350, 'validation': 75, 'test': 75}})))))),
        adapter=obj(dict(path=text, sha256=hashes, configuration=obj(dict(r=positive, lora_alpha=positive,
            lora_dropout={'type': 'number', 'minimum': 0, 'maximum': 1},
            target_modules={'type': 'array', 'minItems': 1, 'items': text},
            base_model_name_or_path={'const': MODEL_ID}, revision={'const': MODEL_REVISION})), winner={'type': 'object'})),
        inference=obj(dict(source=source, max_input_tokens=positive, template_sha256=digest,
            developer_instruction=text, incident_fields={'type': 'array', 'minItems': 1, 'items': text},
            tokenization={'const': {'truncation': False, 'add_generation_prompt': True}})),
        selection=obj(dict(plan={'type': 'object'}, results={'type': 'array', 'minItems': 1, 'items': {'type': 'object'}},
                           winner={'type': 'object'}, recorded_winner={'type': 'object'})),
        artifacts={'type': 'object', 'minProperties': 1, 'additionalProperties':
                   {'type': 'string', 'pattern': '^[0-9a-f]{64}$'}},
        implementation_sha256=hashes,
        software={'type': 'object', 'minProperties': 1, 'additionalProperties': text},
        metrics=obj(dict(primary={'const': 'complete_call_accuracy'}, diagnostics={'type': 'array', 'minItems': 1, 'items': text},
            implementation=text, latency=text, paired_outcomes={'const': ['both_correct', 'both_wrong', 'corrected', 'regressed']},
            uncertainty=uncertainty, training_seed={'const': 0})),
        test_exposure=obj(dict(prior_attempts={'type': 'array', 'items': text}, disclosure={'type': ['string', 'null']})),
        failure_policy={'type': 'string', 'minLength': 1})
    try:
        validate(manifest, {'type': 'object', 'required': list(fields), 'properties': fields,
                            'additionalProperties': False})
    except ValidationError as exc:
        raise ValueError(f'invalid freeze manifest at {list(exc.path)}: {exc.message}') from exc


def verify_selection(plan: dict, results: list[dict], recorded_winner: dict) -> dict:
    winner = select_checkpoint(plan, results)
    if winner != recorded_winner:
        raise ValueError('selection report differs from the validation-only selection rule')
    return winner


def _git(project: Path, *args: str) -> str:
    return subprocess.check_output(['git', '-C', str(project), *args], text=True,
                                   stderr=subprocess.PIPE).strip()


def source_revision(project: Path) -> str:
    if _git(project, 'status', '--porcelain', '--', 'huntlora', 'configs', 'tests',
            'requirements*.txt', 'examples/tools.json'):
        raise ValueError('uncommitted experiment implementation changes; commit before freezing')
    return _git(project, 'rev-parse', 'HEAD')


def _source_check(manifest: dict) -> None:
    project = Path(manifest['project_root'])
    if source_revision(project) != manifest['git_commit']:
        raise ValueError('experiment-source revision differs from frozen Git commit')
    paths = {p.name: file_checksum(p) for p in (project / 'huntlora').glob('*.py')}
    if paths != manifest['implementation_sha256']:
        raise ValueError('scoring/formatter/evaluator/reporting implementation changed')
    for name, digest in paths.items():
        committed = subprocess.check_output(['git', '-C', str(project), 'show',
                                             f'{manifest["git_commit"]}:huntlora/{name}'])
        # Git may normalize CRLF in the working copy. Compare the committed bytes
        # after checkout normalization, while local hashes still detect byte changes.
        local = (project / 'huntlora' / name).read_bytes()
        if committed.replace(b'\r\n', b'\n') != local.replace(b'\r\n', b'\n'):
            raise ValueError(f'source not present in recorded commit: {name}')


def _artifact_check(manifest: dict) -> None:
    for name, expected in manifest['artifacts'].items():
        path = Path(name)
        if not path.is_file():
            raise ValueError(f'missing frozen artifact: {path}')
        if file_checksum(path) != expected:
            raise ValueError(f'changed frozen artifact checksum: {path}')


def _dataset_check(manifest: dict) -> None:
    data = manifest['dataset']
    audit = data['audit']
    if audit['counts']['incidents'] != 500 or audit['counts']['splits'] != {'train': 350, 'validation': 75, 'test': 75}:
        raise ValueError('frozen dataset counts differ from 350/75/75 protocol')
    hashes = audit['source_sha256']
    for name in ('data/train.jsonl', 'data/validation.jsonl', 'data/test.jsonl', 'data/split_manifest.json', 'configs/tools.json'):
        path = str(Path(data['root']) / name)
        if not hashes.get(name) or manifest['artifacts'].get(path) != hashes[name]:
            raise ValueError(f'dataset/split provenance not bound to artifact: {name}')
    if hashes['configs/tools.json'] != audit['catalog_sha256']:
        raise ValueError('canonical tool checksum differs')


def _adapter_check(manifest: dict) -> None:
    from .pilot import adapter_hashes
    adapter = manifest['adapter']
    if adapter_hashes(Path(adapter['path'])) != adapter['sha256']:
        raise ValueError('selected adapter integrity differs from frozen checkpoint')
    if (adapter['sha256'] != manifest['selection']['winner']['adapter_sha256']
            or read_json(Path(adapter['path']) / 'adapter_config.json') != adapter['configuration']):
        raise ValueError('selected adapter reference differs from selection evidence')


def _selection_check(manifest: dict) -> None:
    selection = manifest['selection']
    if verify_selection(selection['plan'], selection['results'], selection['recorded_winner']) != selection['winner']:
        raise ValueError('frozen winning checkpoint differs')
    if manifest['adapter']['winner'] != selection['winner']:
        raise ValueError('adapter identity differs from selected checkpoint')


def _software_check(manifest: dict) -> None:
    for name, expected in manifest['software'].items():
        try:
            installed = version(name)
        except PackageNotFoundError as exc:
            raise ValueError(f'frozen software unavailable: {name}') from exc
        if installed != expected:
            raise ValueError(f'frozen software differs: {name}')


def _inference_check(manifest: dict) -> None:
    from .native import DEVELOPER_INSTRUCTION
    from .corpus import INCIDENT_FIELDS
    inference = manifest['inference']
    if (inference['developer_instruction'] != DEVELOPER_INSTRUCTION
            or inference['incident_fields'] != list(INCIDENT_FIELDS)
            or inference['tokenization'] != {'truncation': False, 'add_generation_prompt': True}):
        raise ValueError('frozen prompt/tokenization configuration differs')
    if inference['source'].get('model_arm') != 'base' or inference['source'].get('adapter_sha256') is not None:
        raise ValueError('frozen original-model condition must be untouched base')
    from .uncertainty import BOOTSTRAP_SEED, BOOTSTRAP_REPLICATES
    uncertainty = manifest['metrics']['uncertainty']
    if uncertainty['seed'] != BOOTSTRAP_SEED or uncertainty['replicates'] != BOOTSTRAP_REPLICATES:
        raise ValueError('frozen uncertainty differs from Issue #5 predeclaration')
    if manifest['test_exposure']['prior_attempts'] and not manifest['test_exposure']['disclosure']:
        raise ValueError('prior held-out exposure requires explicit disclosure')
    if 'snapshot' in manifest['model']:
        snapshot = Path(manifest['model']['snapshot'])
        if {p.name: file_checksum(p) for p in snapshot.iterdir() if p.is_file()} != manifest['model']['asset_sha256']:
            raise ValueError('cached base/tokenizer snapshot contents differ')


def protocol_identity(manifest: dict) -> str:
    """A name or timestamp change cannot create a new executable protocol."""
    return configuration_checksum(dict(model=manifest['model'], dataset=manifest['dataset']['audit'],
        adapter_sha256=manifest['adapter']['sha256'], inference=manifest['inference'],
        software=manifest['software'], metrics=manifest['metrics'], implementation=manifest['implementation_sha256']))


def prior_test_attempts(project: Path) -> list[str]:
    return sorted(str(p.resolve()) for p in (project / 'artifacts/test_attempts').glob('*/*/[0-9]*'))


def _readiness(manifest: dict) -> dict:
    checks = []
    for name, check in (('Manifest schema and base-model revision', validate_manifest),
                        ('Dataset integrity and split provenance', _dataset_check),
                        ('Artifact integrity', _artifact_check),
                        ('Selected adapter integrity', _adapter_check),
                        ('Selection-rule verification', _selection_check),
                        ('Frozen inference configuration', _inference_check),
                        ('Software identity', _software_check),
                        ('Experiment-source and scoring implementation revision', _source_check)):
        try:
            check(manifest)
            checks.append(dict(check=name, status='PASS'))
        except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError, subprocess.SubprocessError) as exc:
            checks.append(dict(check=name, status='FAIL', error=str(exc)))
    return dict(status='READY' if all(c['status'] == 'PASS' for c in checks) else 'BLOCKED', checks=checks)


def verify_freeze(path: str | Path) -> dict:
    """Read-only preflight; hashes held-out bytes but never parses test records."""
    path = Path(path)
    try:
        manifest = read_json(path)
        integrity = read_json(path.parent / 'freeze_integrity.json')
        if (path.read_bytes() != serialize_manifest(manifest)
                or integrity['manifest_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError('freeze manifest integrity checksum/serialization mismatch')
        selection = read_json(path.parent / 'selection_verification.json')
        if selection != manifest['selection'] or integrity['selection_sha256'] != file_checksum(path.parent / 'selection_verification.json'):
            raise ValueError('selection verification integrity mismatch')
        return _readiness(manifest)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        return dict(status='BLOCKED', checks=[dict(check='Manifest integrity', status='FAIL', error=str(exc))])


def render_readiness(report: dict, manifest: dict | None = None) -> str:
    lines = ['# Experiment freeze readiness', '', f'Final test authorization: {report["status"]}', '']
    if manifest:
        winner = manifest['selection']['winner']
        lines += [f'Experiment: {manifest["experiment_id"]}; source: {manifest["git_commit"]}.',
            f'Base/tokenizer: {MODEL_ID}@{manifest["model"]["revision"]}.',
            f'Selected configuration: {winner["configuration_id"]}, epoch {winner["epoch"]}, '
            f'{winner["optimizer_steps"]} optimizer steps; validation {winner["correct"]}/75.',
            f'Adapter: {manifest["adapter"]["path"]}.',
            f'Adapter weight SHA-256: {manifest["adapter"]["sha256"]["adapter_model.safetensors"]}.',
            f'Canonical tools SHA-256: {manifest["dataset"]["audit"]["catalog_sha256"]}.',
            'Dataset: unchanged historical audit, 500 incidents, 350/75/75; opaque byte checks only.',
            'Both arms share native template, allowlist, tokenizer, greedy decoding, parser, metrics and timing.', '']
    lines += [f'- {c["check"]}: {c["status"]}' + (f' — {c["error"]}' if 'error' in c else '') for c in report['checks']]
    lines += ['', 'No held-out inference or test scores produced. READY authorizes preflight only; Issue #8 remains separate.',
        'Unsigned local hashes detect changes; they do not provide cryptographic authenticity.', '']
    return '\n'.join(lines)


def write_freeze(manifest: dict, output: str | Path) -> Path:
    """Reserve a fresh directory exclusively; publish the integrity marker last.

    Interrupted writes stay invalid and are preserved; they cannot be overwritten.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'freeze already exists: {output}; use a new experiment identity')
    report = _readiness(manifest)
    if report['status'] != 'READY':
        raise ValueError(render_readiness(report))
    prior = prior_test_attempts(Path(manifest['project_root']))
    if prior and (manifest['test_exposure']['prior_attempts'] != prior or not manifest['test_exposure']['disclosure']):
        raise ValueError('prior held-out test attempts require an explicit complete test-exposure disclosure')
    if output.name != manifest['experiment_id']:
        raise ValueError('freeze directory must match experiment identity')
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (('freeze_manifest.json', manifest), ('selection_verification.json', manifest['selection'])):
        with (output / name).open('xb') as saved:
            saved.write(serialize_manifest(value))
    (output / 'readiness_report.md').write_text(render_readiness(report, manifest), encoding='utf-8')
    integrity = dict(schema_version=1, manifest_sha256=file_checksum(output / 'freeze_manifest.json'),
                     selection_sha256=file_checksum(output / 'selection_verification.json'), checks=report['checks'])
    with (output / 'freeze_integrity.json').open('xb') as saved:
        saved.write(serialize_manifest(integrity))
    return output / 'freeze_manifest.json'


def preflight_test(path: str | Path | None, request: dict) -> dict:
    """Authorize an exact arm request without opening held-out records for parsing."""
    if path is None:
        raise ValueError('held-out evaluation requires a valid experiment freeze')
    report = verify_freeze(path)
    if report['status'] != 'READY':
        raise ValueError(render_readiness(report))
    manifest = read_json(Path(path))
    expected = dict(experiment_id=manifest['experiment_id'], model_id=manifest['model']['model_id'],
        model_revision=manifest['model']['revision'], tokenizer_revision=manifest['model']['tokenizer_revision'],
        split='test', max_input_tokens=manifest['inference']['max_input_tokens'],
        template_sha256=manifest['inference']['template_sha256'])
    for name, value in expected.items():
        if request.get(name) != value:
            raise ValueError(f'frozen request mismatch: {name}')
    for name, target in (('records_path', Path(manifest['dataset']['root']) / 'data/test.jsonl'),
                         ('catalog_path', Path(manifest['dataset']['root']) / 'configs/tools.json')):
        if request.get(name) is None or Path(request[name]).resolve() != target.resolve():
            raise ValueError(f'frozen dataset identity mismatch: {name}')
    expected_source = dict(manifest['inference']['source'])
    adapter = request.get('adapter_path')
    if adapter is not None:
        if Path(adapter).resolve() != Path(manifest['adapter']['path']).resolve():
            raise ValueError('frozen selected adapter path differs')
        expected_source.update(model_arm='adapter', adapter_sha256=hashlib.sha256(
            json.dumps(manifest['adapter']['sha256'], sort_keys=True).encode()).hexdigest())
    actual_source = dict(request.get('source', {}))
    # Adapter-only loader packages are frozen separately in software; both arms
    # otherwise require exactly the same measured environment and generation policy.
    for value in (expected_source, actual_source):
        if 'packages' in value:
            value['packages'] = {k: v for k, v in value['packages'].items() if k not in ('peft', 'accelerate')}
    if actual_source != expected_source:
        raise ValueError('frozen inference source/prompt/decoding/measurement configuration differs')
    return report


def verify_pilot(root: str | Path) -> dict:
    """Recheck original evidence; never repair a historical manifest in place."""
    from .pilot import validate_settings, checkpoint_result, adapter_hashes
    from .corpus import _read
    from .calls import score_prediction
    from .metrics import aggregate_metrics
    from .dry_run import _identity
    root = Path(root).resolve()
    plan = read_json(root / 'experiment_config.json')
    pilot = read_json(root / 'experiment_manifest.json')
    validate_settings(plan)
    if pilot['configuration_sha256'] != configuration_checksum(plan) or pilot['status'] != 'completed':
        raise ValueError('bounded pilot is incomplete or its frozen configuration changed')
    dataset = Path(plan['dataset_path'])
    base_dir = Path(plan['baseline_dir'])
    base = read_json(base_dir / 'run.json')
    audit = base['provenance']['audit']
    if (base['status'] != 'completed' or base['completed_records'] != 75
            or base['source_kind'] != 'pretrained_model' or base['source']['model_arm'] != 'base'
            or base['source']['adapter_sha256'] is not None or base['provenance']['split'] != 'validation'
            or base['model_id'] != MODEL_ID or base['model_revision'] != MODEL_REVISION):
        raise ValueError('completed untouched-base validation prerequisite differs')
    evidence = {Path(p): digest for p, digest in plan['prerequisites_sha256'].items()}
    for name, digest in audit['source_sha256'].items():
        evidence[dataset / name] = digest
    evidence[Path(plan['project_root']) / 'examples/tools.json'] = audit['catalog_sha256']
    for path, digest in evidence.items():
        if not path.is_file() or file_checksum(path) != digest:
            raise ValueError(f'missing or changed prerequisite artifact: {path}')
    if any(audit['source_sha256'].get(p) != h for p, h in plan['source_sha256'].items()):
        raise ValueError('pilot dataset identity differs from original-model audit')
    catalog = _read(dataset / 'configs/tools.json')
    records = sorted(_read(dataset / 'data/validation.jsonl'), key=lambda r: r['incident']['incident_id'])
    ids = [r['incident']['incident_id'] for r in records]
    if len(ids) != 75 or ids != plan['validation_incident_ids'] or ids != base['selected_incident_ids']:
        raise ValueError('validation membership differs')

    def verify_run(directory: Path) -> dict:
        run = read_json(directory / 'run.json')
        config = run['configuration']
        rows = _read(directory / 'predictions.jsonl')
        if (run['configuration_id'] != configuration_checksum(config)
                or run['status'] != 'completed' or run['completed_records'] != 75
                or run['attempted_records'] != 75 or len(rows) != 75
                or [r['incident_id'] for r in rows] != ids
                or config['records_sha256'] != _identity(records)
                or config['catalog_sha256'] != audit['catalog_sha256']
                or run['provenance'] != base['provenance']):
            raise ValueError(f'incomplete or inconsistent validation evidence: {directory}')
        for key in ('model_id', 'model_revision', 'source', 'source_kind', 'provenance'):
            if run[key] != config[key]:
                raise ValueError(f'run/configuration provenance mismatch: {directory}: {key}')
        for key in ('model_id', 'model_revision', 'tokenizer_id', 'tokenizer_revision',
                    'max_input_tokens', 'template_sha256', 'catalog_sha256', 'records_sha256'):
            if config[key] != base['configuration'][key]:
                raise ValueError(f'validation condition differs: {directory}: {key}')
        for key, value in base['source'].items():
            if key in ('model_arm', 'adapter_sha256', 'packages'):
                continue
            if run['source'].get(key) != value:
                raise ValueError(f'validation inference condition differs: {directory}: {key}')
        rescored = []
        for row, record in zip(rows, records):
            if (row['expected_tool_call'] != record['expected_tool_call']
                    or row['configuration_id'] != run['configuration_id']
                    or row['prompt_sha256'] != hashlib.sha256(row['prompt_text'].encode()).hexdigest()):
                raise ValueError(f'validation prediction provenance differs: {directory}')
            if any(row.get(k) for k in ('fallback', 'fallback_used', 'repaired', 'manually_repaired')):
                raise ValueError('repaired validation prediction cannot qualify')
            score = score_prediction(row['raw_text'], record['expected_tool_call'], catalog, record['available_tools'])
            if row['truncated'] or not row['generation_complete']:
                score.update(error='generation_truncated', tool_choice_match=False, complete_call_match=False)
            rescored.append(row | score)
        metrics = aggregate_metrics(rescored, [t['function']['name'] for t in catalog])
        if metrics != read_json(directory / 'metrics.json') or metrics['counts'] != run['counts']:
            raise ValueError(f'validation metrics differ from independent rescoring: {directory}')
        return run

    verify_run(base_dir)
    results = []
    for candidate in plan['candidates']:
        directory = root / 'configurations' / candidate['id']
        training = read_json(directory / 'run_manifest.json')
        if (training['status'] != 'completed' or training['experiment_sha256'] != configuration_checksum(plan)
                or training['provenance']['split'] != 'train'
                or training['provenance']['selected_incident_ids'] != plan['training_incident_ids']
                or len(set(plan['training_incident_ids'])) != 350
                or set(ids) & set(plan['training_incident_ids'])
                or datetime.fromisoformat(training['started_at_utc']) <= datetime.fromisoformat(pilot['frozen_at_utc'])):
            raise ValueError(f'train-only complete frozen provenance differs: {candidate["id"]}')
        for epoch in range(1, plan['epochs'] + 1):
            epoch_dir = directory / f'epoch_{epoch}'
            checkpoint = read_json(epoch_dir / 'checkpoint.json')
            if checkpoint['training_records'] != 350 or checkpoint['epoch'] != epoch:
                raise ValueError('checkpoint training denominator or epoch differs')
            verify_run(epoch_dir / 'validation')
            results.append(checkpoint_result(plan, epoch_dir))
    if results != pilot['results']:
        raise ValueError('pilot checkpoint results differ from retained evidence')
    selection = read_json(root / 'selection_summary.json')
    winner = verify_selection(plan, results, selection['winner'])
    if (selection['experiment_sha256'] != configuration_checksum(plan) or selection['rule'] != plan['selection']
            or pilot['selection'] != winner or adapter_hashes(root / 'selected_adapter') != winner['adapter_sha256']):
        raise ValueError('selected adapter/report identity differs from winning checkpoint')
    reload = read_json(root / 'reload_verification.json')
    if reload['status'] != 'passed' or not reload['fresh_process'] or reload['predictions_match'] != 75:
        raise ValueError('selected adapter reload verification incomplete')
    verify_run(root / 'reload_validation')
    # Preserve all small evidence and each original checkpoint, not just the winner.
    for path in [*root.rglob('*.json'), *root.rglob('*.jsonl'), *root.rglob('*.safetensors'),
                 root / 'selection_report.md', base_dir / 'run.json', base_dir / 'predictions.jsonl', base_dir / 'metrics.json']:
        evidence[path] = file_checksum(path)
    return dict(plan=plan, base=base, audit=audit, winner=winner, results=results,
                artifacts={str(p): h for p, h in evidence.items()})


def create_freeze(project: str | Path, pilot_root: str | Path, output: str | Path,
                  *, exposure_disclosure: str | None = None) -> Path:
    """Create the official lock only from fully verified pilot artifacts and committed code."""
    from .corpus import INCIDENT_FIELDS
    from .native import DEVELOPER_INSTRUCTION
    from .runtime import runtime_versions
    from .uncertainty import BOOTSTRAP_SEED, BOOTSTRAP_REPLICATES
    project, output = Path(project).resolve(), Path(output).resolve()
    if not output.is_relative_to(project / 'artifacts') or output == project / 'artifacts':
        raise ValueError('freeze artifacts must remain inside ignored artifacts/')
    if output.exists():
        raise FileExistsError(f'freeze already exists: {output}')
    commit = source_revision(project)
    evidence = verify_pilot(pilot_root)
    plan, base, winner = evidence['plan'], evidence['base'], evidence['winner']
    if Path(plan['project_root']).resolve() != project:
        raise ValueError('pilot belongs to a different project')
    adapter = Path(pilot_root).resolve() / 'selected_adapter'
    artifacts = evidence['artifacts']
    snapshot = project / '.cache/huggingface/hub/models--google--functiongemma-270m-it/snapshots' / MODEL_REVISION
    required_assets = ('config.json', 'generation_config.json', 'model.safetensors', 'tokenizer.json',
                       'tokenizer_config.json', 'chat_template.jinja', 'special_tokens_map.json')
    for name in required_assets:
        path = snapshot / name
        artifacts[str(path)] = file_checksum(path)
    asset_hashes = {p.name: file_checksum(p) for p in snapshot.iterdir() if p.is_file()}
    artifacts.update({str(snapshot / name): digest for name, digest in asset_hashes.items()})
    if file_checksum(snapshot / 'chat_template.jinja') != base['configuration']['template_sha256']:
        raise ValueError('cached native chat template differs from completed baseline')
    software = dict(plan['dependencies'], **runtime_versions())
    for name in ('peft', 'accelerate'):
        software[name] = version(name)
    for path in project.glob('requirements*.txt'):
        artifacts[str(path)] = file_checksum(path)
    manifest = dict(schema_version=1, state='frozen', experiment_id=output.name,
        frozen_at_utc=datetime.now(timezone.utc).isoformat(), project_root=str(project), git_commit=commit,
        model=dict(model_id=MODEL_ID, revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION,
                   loading='local pinned safetensors; trust_remote_code=False; eager attention; eval mode',
                   snapshot=str(snapshot), asset_sha256=asset_hashes),
        dataset=dict(root=plan['dataset_path'], audit=evidence['audit']),
        adapter=dict(path=str(adapter), sha256=winner['adapter_sha256'],
            configuration=read_json(adapter / 'adapter_config.json'), winner=winner,
            training_run_id=f'{Path(pilot_root).name}/{winner["configuration_id"]}',
            validation_run_id=read_json(Path(winner['checkpoint']) / 'validation/run.json')['run_id']),
        inference=dict(source=base['source'], max_input_tokens=base['configuration']['max_input_tokens'],
            template_sha256=base['configuration']['template_sha256'], developer_instruction=DEVELOPER_INSTRUCTION,
            incident_fields=list(INCIDENT_FIELDS), tokenization={'truncation': False, 'add_generation_prompt': True}),
        selection=dict(plan=plan, results=evidence['results'], winner=winner, recorded_winner=winner),
        artifacts=artifacts, implementation_sha256={p.name: file_checksum(p) for p in sorted((project / 'huntlora').glob('*.py'))},
        software=software,
        test_exposure=dict(prior_attempts=prior_test_attempts(project), disclosure=exposure_disclosure),
        metrics=dict(primary='complete_call_accuracy', diagnostics=['tool_choice_accuracy', 'argument_exact_accuracy',
            'schema_valid_rate', 'per_tool', 'confusion_matrix'], implementation='Issue #5: metrics.py, comparison.py, uncertainty.py',
            latency=base['source']['timing'], paired_outcomes=['both_correct', 'both_wrong', 'corrected', 'regressed'],
            uncertainty=dict(method='family percentile bootstrap; exact McNemar exploratory', seed=BOOTSTRAP_SEED,
                replicates=BOOTSTRAP_REPLICATES, interval=[0.025, 0.975], quantile='linear (B-1)*q', family_size=5),
            training_seed=plan['seed']),
        failure_policy='Malformed calls scored once as failures; infrastructure failures preserve partial diagnostics; '
            'restart whole arm under identical lock; no mixing or resume; completed arms cannot rerun. '
            'Settings changes require a new experiment and test-exposure disclosure.')
    return write_freeze(manifest, output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    verify = commands.add_parser('verify', help='Read-only readiness check; no model loading')
    verify.add_argument('--manifest', type=Path, required=True)
    pilot = commands.add_parser('check-pilot', help='Verify all retained validation and training evidence')
    pilot.add_argument('--pilot', type=Path, required=True)
    create = commands.add_parser('create', help='Create an immutable lock from a completed pilot')
    create.add_argument('--project-root', type=Path, default=Path.cwd())
    create.add_argument('--pilot', type=Path, required=True)
    create.add_argument('--output', type=Path, required=True)
    create.add_argument('--exposure-disclosure', help='Required narrative disclosure if any official test was previously attempted')
    args = parser.parse_args()
    try:
        if args.command == 'verify':
            report = verify_freeze(args.manifest)
            print(render_readiness(report))
            return 0 if report['status'] == 'READY' else 1
        if args.command == 'check-pilot':
            evidence = verify_pilot(args.pilot)
            print(json.dumps(dict(status='verified', winner=evidence['winner'], artifacts=len(evidence['artifacts'])), indent=2))
        else:
            manifest = create_freeze(args.project_root, args.pilot, args.output,
                                     exposure_disclosure=args.exposure_disclosure)
            print(manifest)
            print(render_readiness(verify_freeze(manifest)))
        return 0
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        report = dict(status='BLOCKED', checks=[dict(check='Freeze prerequisites', status='FAIL', error=str(exc))])
        print(render_readiness(report), file=sys.stderr)
        # Retain a truthful readiness record even when no freeze can be created.
        # Never overwrite an existing successful or failed identity.
        if args.command == 'create' and not args.output.exists():
            args.output.mkdir(parents=True, exist_ok=False)
            (args.output / 'readiness_report.md').write_text(render_readiness(report), encoding='utf-8')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

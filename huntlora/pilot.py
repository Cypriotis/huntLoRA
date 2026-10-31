"""Frozen single-seed pilot orchestration; validation-only adapter selection.

Run ``python -m huntlora.pilot --help``. All evidence remains in ignored artifacts/.
No pilot operation reads the held-out incident file or runs investigation tools.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .native import MODEL_ID, MODEL_REVISION
from .training import SmokeConfig


def configuration_checksum(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def file_checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def experiment_settings() -> dict:
    training = asdict(SmokeConfig())
    for key in ('steps', 'subset_size', 'selection_seed', 'rank', 'alpha', 'learning_rate'):
        del training[key]
    training['target_modules'] = list(training['target_modules'])
    return dict(version=1, model_id=MODEL_ID, model_revision=MODEL_REVISION,
        tokenizer_revision=MODEL_REVISION, train_split='train', validation_split='validation',
        seed=0, epochs=3, candidates=[dict(id='A', rank=8, learning_rate=1e-4),
            dict(id='B', rank=8, learning_rate=2e-4), dict(id='C', rank=16, learning_rate=1e-4)],
        training=training, alpha_policy='2 * rank',
        optimizer_policy=dict(scheduler='constant', weight_decay=0.0, warmup_steps=0, adam_beta1=0.9,
            adam_beta2=0.999, adam_epsilon=1e-8, max_grad_norm=1.0, packing=False, gradient_checkpointing=False),
        validation=dict(schedule='every completed epoch', records=75, max_input_tokens=4096,
                        max_new_tokens=128, device='cuda', decoding='shared deterministic greedy runner'),
        retention='retain every epoch adapter and all attempts; no overwrite or resume',
        failure_policy='stop on first infrastructure failure; no selection unless all candidates complete',
        selection=['highest validation complete_call_match / 75', 'fewest cumulative optimizer steps',
                   'fewest trainable parameters', 'fixed candidate order'])


def validate_settings(plan: dict) -> None:
    candidates = plan['candidates']
    ids = [c['id'] for c in candidates]
    if (not 1 <= len(candidates) <= 3
            or any(not isinstance(i, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', i) for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('require one to three unique safe ordered configuration IDs')
    if (plan['train_split'], plan['validation_split']) != ('train', 'validation'):
        raise ValueError('pilot permits only train optimization and validation selection')
    if type(plan['epochs']) is not int or not 1 <= plan['epochs'] <= 3 or plan['seed'] != 0:
        raise ValueError('pilot requires seed 0 and one to three full epochs')
    if any(plan[k] != experiment_settings()[k] for k in
           ('model_id', 'model_revision', 'tokenizer_revision', 'selection', 'validation',
            'retention', 'failure_policy', 'alpha_policy', 'training', 'optimizer_policy')):
        raise ValueError('unsupported change to fixed model, training or selection policy')
    for candidate in candidates:
        SmokeConfig(**(plan['training'] | dict(rank=candidate['rank'], alpha=2*candidate['rank'],
                                               learning_rate=candidate['learning_rate'])))


def adapter_hashes(directory: Path) -> dict:
    return {name: file_checksum(directory / name)
            for name in ('adapter_config.json', 'adapter_model.safetensors')}


def select_checkpoint(plan: dict, results: list[dict]) -> dict:
    """Rank a complete experiment by integer counts, never rounded percentages."""
    validate_settings(plan)
    order = {c['id']: i for i, c in enumerate(plan['candidates'])}
    expected = {(c, e) for c in order for e in range(1, plan['epochs'] + 1)}
    actual = []
    for row in results:
        for field in ('epoch', 'correct', 'denominator', 'optimizer_steps', 'trainable_parameters'):
            if type(row.get(field)) is not int:
                raise ValueError(f'malformed checkpoint {field}')
        if (row.get('status') != 'completed' or row['denominator'] != 75
                or not 0 <= row['correct'] <= 75 or row['optimizer_steps'] < 1
                or row['trainable_parameters'] < 1 or row.get('configuration_id') not in order):
            raise ValueError('incomplete or invalid checkpoint result')
        actual.append((row['configuration_id'], row['epoch']))
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError('every declared candidate epoch must complete exactly once before selection')
    return deepcopy(min(results, key=lambda r: (-r['correct'], r['optimizer_steps'],
                         r['trainable_parameters'], order[r['configuration_id']])))


def load_pilot_data(project: Path, dataset: Path, baseline: dict) -> dict:
    """Validate current train/validation assets against the pre-existing baseline audit.

    The historical test checksum is retained as provenance only; its file is never opened.
    Sidecars are consumed only by the existing training membership reader.
    """
    from .training_data import load_training_split
    from .corpus import _read
    from jsonschema import Draft202012Validator, FormatChecker
    data = load_training_split(project, dataset)
    hashes = baseline['provenance']['audit']['source_sha256']
    paths = [*data['provenance']['source_sha256'], 'data/validation.jsonl']
    if any(file_checksum(dataset / p) != hashes[p] for p in paths):
        raise ValueError('frozen training/validation/schema assets changed since baseline')
    validation = sorted(_read(dataset / 'data/validation.jsonl'), key=lambda r: r['incident']['incident_id'])
    ids = [r['incident']['incident_id'] for r in validation]
    if (len(ids) != 75 or len(set(ids)) != 75 or ids != baseline['selected_incident_ids']
            or set(ids) & set(data['provenance']['selected_incident_ids'])):
        raise ValueError('require disjoint complete frozen train/validation membership')
    validator = Draft202012Validator(_read(dataset / 'configs/incident.schema.json'), format_checker=FormatChecker())
    for row in validation:
        validator.validate(row)
    data.update(validation=validation, source_sha256={p: hashes[p] for p in paths})
    return data


def freeze_experiment(project: Path, dataset_path: str | Path, output: Path,
                      baseline_dir: Path, smoke_dir: Path, *, settings: dict | None = None) -> dict:
    project, output = project.resolve(), output.resolve()
    if not output.is_relative_to(project / 'artifacts') or output == project / 'artifacts':
        raise ValueError('pilot evidence must remain inside ignored artifacts/')
    output.mkdir(parents=True, exist_ok=False)
    manifest: dict = dict(status='freezing', experiment_id=output.name, started_at_utc=datetime.now(timezone.utc).isoformat())
    try:
        baseline_dir, smoke_dir = baseline_dir.resolve(), smoke_dir.resolve()
        baseline, smoke = read_json(baseline_dir / 'run.json'), read_json(smoke_dir / 'run_manifest.json')
        if (baseline['status'] != 'completed' or baseline['completed_records'] != 75
                or baseline['source_kind'] != 'pretrained_model' or baseline['source']['model_arm'] != 'base'
                or baseline['provenance']['split'] != 'validation'
                or baseline['model_revision'] != MODEL_REVISION):
            raise ValueError('completed untouched-base full validation is required')
        if (smoke['status'] != 'completed' or smoke['model_revision'] != MODEL_REVISION
                or not smoke['training']['loss_improved'] or smoke['reload']['status'] != 'passed'
                or not smoke['reload']['fresh_process'] or not smoke['reload']['generation_match']):
            raise ValueError('successful train-only learning/save/reload smoke required')
        dataset = (project / dataset_path).resolve()
        data = load_pilot_data(project, dataset, baseline)
        plan = deepcopy(settings if settings is not None else experiment_settings())
        validate_settings(plan)
        evaluation = plan['validation']
        if (baseline['configuration']['max_input_tokens'] != evaluation['max_input_tokens']
                or baseline['source']['generation_config']['max_new_tokens'] != evaluation['max_new_tokens']
                or baseline['source']['dtype'] != 'torch.bfloat16' or baseline['source']['device'] != 'cuda:0'):
            raise ValueError('baseline does not match the declared pilot inference settings')
        plan.update(experiment_id=output.name, project_root=str(project), dataset_path=str(dataset),
            cache_dir=str(project / '.cache/huggingface/hub'), baseline_dir=str(baseline_dir), smoke_dir=str(smoke_dir),
            source_sha256=data['source_sha256'], training_incident_ids=data['provenance']['selected_incident_ids'],
            validation_incident_ids=baseline['selected_incident_ids'],
            evaluation_settings=baseline['configuration'],
            prerequisites_sha256={str(p): file_checksum(p) for p in
                (baseline_dir/'run.json', baseline_dir/'metrics.json', baseline_dir/'predictions.jsonl',
                 smoke_dir/'run_manifest.json', smoke_dir/'reload_verification.json')},
            implementation_sha256={p.name: file_checksum(p) for p in sorted((project/'huntlora').glob('*.py'))},
            dependencies={name: version(name) for name in ('torch', 'transformers', 'trl', 'peft', 'accelerate',
                'datasets', 'pyarrow', 'pandas', 'fsspec', 'huggingface-hub', 'tokenizers', 'safetensors')},
            feasibility_evidence=dict(smoke_dir=str(smoke_dir), peak_allocated_bytes=smoke['training']['peak_allocated_bytes'],
                max_supervised_length=max(r['prompt_tokens']+r['target_tokens'] for r in smoke['formatting']['lengths']),
                rationale='same batch, precision and length as successful smoke; rank 16 modestly expands adapter storage'),
            historical_test_sha256_not_rechecked=baseline['provenance']['audit']['source_sha256'].get('data/test.jsonl'))
        write_json(output/'experiment_config.json', plan)
        manifest.update(status='frozen', configuration_sha256=configuration_checksum(plan),
                        frozen_at_utc=datetime.now(timezone.utc).isoformat(), results=[])
    except BaseException as exc:
        manifest.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        write_json(output/'experiment_manifest.json', manifest)
    return plan


def load_frozen_experiment(root: Path) -> dict:
    plan = read_json(root/'experiment_config.json')
    if configuration_checksum(plan) != read_json(root/'experiment_manifest.json')['configuration_sha256']:
        raise ValueError('frozen experiment configuration checksum mismatch')
    validate_settings(plan)
    if any(file_checksum(Path(p)) != digest for p, digest in plan['prerequisites_sha256'].items()):
        raise ValueError('prerequisite evidence changed after freeze')
    project = Path(plan['project_root'])
    if any(file_checksum(project/'huntlora'/name) != digest for name, digest in plan['implementation_sha256'].items()):
        raise ValueError('implementation changed after freeze; declare a new experiment')
    if any(version(name) != value for name, value in plan['dependencies'].items()):
        raise ValueError('dependency versions changed after freeze')
    if any(file_checksum(Path(plan['dataset_path'])/name) != digest for name, digest in plan['source_sha256'].items()):
        raise ValueError('frozen data changed after freeze')
    return plan


def checkpoint_result(plan: dict, epoch_dir: Path) -> dict:
    """Require a real saved adapter and complete, matching shared-runner evidence."""
    from .metrics import aggregate_metrics
    from .corpus import _read
    record = read_json(epoch_dir/'checkpoint.json')
    adapter = epoch_dir/'adapter'
    if record['adapter_sha256'] != adapter_hashes(adapter):
        raise ValueError('checkpoint integrity mismatch')
    config = read_json(adapter/'adapter_config.json')
    candidate = next((c for c in plan['candidates'] if c['id'] == record['configuration_id']), None)
    if (candidate is None or config['r'] != candidate['rank'] or config['lora_alpha'] != 2*candidate['rank']
            or config['base_model_name_or_path'] != MODEL_ID or config['revision'] != MODEL_REVISION
            or record['experiment_sha256'] != configuration_checksum(plan)):
        raise ValueError('checkpoint metadata differs from frozen experiment')
    run = read_json(epoch_dir/'validation/run.json')
    rows = _read(epoch_dir/'validation/predictions.jsonl')
    ids = plan['validation_incident_ids']
    if (run['status'] != 'completed' or run['completed_records'] != 75 or run['attempted_records'] != 75
            or run['selected_incident_ids'] != ids or [r['incident_id'] for r in rows] != ids
            or run['provenance']['split'] != 'validation' or run['source_kind'] != 'adapter_model'
            or not run['source']['actual_model_inference']):
        raise ValueError('incomplete or incompatible validation cannot qualify')
    expected_identity = hashlib.sha256(json.dumps(record['adapter_sha256'], sort_keys=True).encode()).hexdigest()
    if run['source']['adapter_sha256'] != expected_identity:
        raise ValueError('validation evaluated a different adapter')
    catalog = _read(Path(plan['dataset_path'])/'configs/tools.json')
    metrics = aggregate_metrics(rows, [e['function']['name'] for e in catalog])
    if metrics != read_json(epoch_dir/'validation/metrics.json') or metrics['counts'] != run['counts']:
        raise ValueError('validation metrics disagree with prediction evidence')
    return dict(configuration_id=record['configuration_id'], epoch=record['epoch'], status='completed',
        correct=metrics['counts']['complete_call_match'], denominator=75,
        optimizer_steps=record['optimizer_steps'], trainable_parameters=record['parameters']['trainable_parameters'],
        training_loss=record['training_loss'], checkpoint=str(epoch_dir.resolve()), adapter_sha256=record['adapter_sha256'],
        metrics=metrics, validation_configuration_id=run['configuration_id'])


def run_worker(root: Path, mode: str, target: str) -> None:
    environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    log = root / f'{mode}_{target.replace("/", "_")}.log'
    with log.open('x', encoding='utf-8') as saved:
        result = subprocess.run([sys.executable, '-m', 'huntlora.pilot', '--worker', mode,
            '--output', str(root), '--target', target], cwd=Path(__file__).resolve().parents[1],
            env=environment, stdout=saved, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f'{mode} {target} failed (exit {result.returncode}); see {log}')


def train_configuration(root: Path, configuration_id: str) -> None:
    from .native import load_tokenizer
    from .runtime import load_model_source
    from .training_data import encode_supervised
    from .training import attach_lora, train_adapter
    from .persistence import save_adapter
    from transformers import set_seed
    import torch
    import platform
    plan = load_frozen_experiment(root)
    candidate = next(c for c in plan['candidates'] if c['id'] == configuration_id)
    output = root/'configurations'/configuration_id
    output.mkdir(parents=True, exist_ok=False)
    manifest: dict = dict(status='running', configuration_id=configuration_id, training_pid=os.getpid(),
        started_at_utc=datetime.now(timezone.utc).isoformat(), experiment_sha256=configuration_checksum(plan))
    write_json(output/'run_manifest.json', manifest)
    try:
        baseline = read_json(Path(plan['baseline_dir'])/'run.json')
        data = load_pilot_data(Path(plan['project_root']), Path(plan['dataset_path']), baseline)
        config = SmokeConfig(**(plan['training'] | dict(rank=candidate['rank'], alpha=2*candidate['rank'],
            learning_rate=candidate['learning_rate'], seed=plan['seed'])))
        tokenizer = load_tokenizer(plan['cache_dir'], local_files_only=True)
        features = [encode_supervised(r, data['catalog'], tokenizer, max_length=config.max_length) for r in data['records']]
        source = load_model_source(tokenizer, plan['cache_dir'], device=config.device, local_files_only=True)
        set_seed(plan['seed'])
        model, parameters = attach_lora(source.model, config)
        manifest.update(parameters=parameters, runtime=source.metadata, provenance=data['provenance'],
            config=asdict(config), epochs=plan['epochs'], effective_batch_size=config.batch_size*config.gradient_accumulation,
            python=platform.python_version(), platform=platform.platform(), cuda_version=torch.version.cuda,
            dependencies=plan['dependencies'],
            formatting=[{k: f[k] for k in ('incident_id', 'prompt_tokens', 'target_tokens')} for f in features])
        write_json(output/'run_manifest.json', manifest)

        def completed_epoch(model, record):
            epoch = output/f'epoch_{record["epoch"]}'
            epoch.mkdir(exist_ok=False)
            save_adapter(model, epoch/'adapter')
            record = dict(record, configuration_id=configuration_id, training_pid=os.getpid(), parameters=parameters,
                experiment_sha256=configuration_checksum(plan), adapter_sha256=adapter_hashes(epoch/'adapter'))
            write_json(epoch/'checkpoint.json', record)
            run_worker(root, 'evaluate', f'{configuration_id}/epoch_{record["epoch"]}')
            checkpoint_result(plan, epoch)

        metrics = train_adapter(model, tokenizer, features, config, output, epochs=plan['epochs'], on_epoch=completed_epoch)
        manifest.update(status='completed', training=metrics, completed_at_utc=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        manifest.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        write_json(output/'run_manifest.json', manifest)


def evaluate_checkpoint(root: Path, target: str, *, reload: bool = False) -> None:
    from .native import load_tokenizer
    from .runtime import load_model_source
    from .dry_run import run_evaluation
    from .persistence import execution_conditions, verify_adapter_tensors, generated_tokens
    plan = load_frozen_experiment(root)
    epoch = root/'configurations'/target
    checkpoint = read_json(epoch/'checkpoint.json')
    adapter = root/'selected_adapter' if reload else epoch/'adapter'
    if adapter_hashes(adapter) != checkpoint['adapter_sha256']:
        raise ValueError('adapter checksum differs from original epoch checkpoint')
    baseline = read_json(Path(plan['baseline_dir'])/'run.json')
    data = load_pilot_data(Path(plan['project_root']), Path(plan['dataset_path']), baseline)
    tokenizer = load_tokenizer(plan['cache_dir'], local_files_only=True)
    source = load_model_source(tokenizer, plan['cache_dir'], device=plan['validation']['device'],
        max_new_tokens=plan['validation']['max_new_tokens'], local_files_only=True, adapter_path=adapter)
    tensors = verify_adapter_tensors(source.model, adapter)
    conditions = execution_conditions()
    if reload:
        previous = read_json(epoch/'validation/run.json')
        if (os.getpid() in (checkpoint['training_pid'], read_json(epoch/'evaluation_environment.json')['pid'])
                or conditions != read_json(epoch/'evaluation_environment.json')['conditions']
                or source.metadata != previous['source']):
            raise ValueError('fresh-process reload conditions differ from checkpoint evaluation')
    destination = root/'reload_validation' if reload else epoch/'validation'
    run_evaluation(data['validation'], data['catalog'], tokenizer, source, destination,
        provenance=baseline['provenance'], max_input_tokens=plan['validation']['max_input_tokens'])
    if reload:
        if generated_tokens(destination) != generated_tokens(epoch/'validation'):
            raise ValueError('fresh-process predictions differ from winning checkpoint')
        write_json(root/'reload_verification.json', dict(status='passed', fresh_process=True, reload_pid=os.getpid(),
            training_pid=checkpoint['training_pid'], predictions_match=75, **tensors, execution_conditions=conditions))
    else:
        write_json(epoch/'evaluation_environment.json', dict(pid=os.getpid(), conditions=conditions))


def export_selected_adapter(plan: dict, results: list[dict], destination: Path) -> dict:
    """Copy only the verified winning checkpoint; never substitute the latest epoch."""
    winner = select_checkpoint(plan, results)
    verified = checkpoint_result(plan, Path(winner['checkpoint']))
    if verified != winner:
        raise ValueError('selection evidence changed before export')
    shutil.copytree(Path(winner['checkpoint'])/'adapter', destination)
    if adapter_hashes(destination) != winner['adapter_sha256']:
        raise ValueError('selected adapter copy differs from winning checkpoint')
    return winner


def render_selection_report(root: Path, plan: dict, manifest: dict) -> str:
    lines = ['# Bounded exploratory pilot', '', f'Status: {manifest["status"]}.', '',
        f'Experiment checksum: `{manifest["configuration_sha256"]}`.', '',
        f'Attempted training configurations: {manifest.get("attempted_configurations", 0)}; '
        f'completed: {manifest.get("completed_configurations", 0)}.', '',
        '## Frozen configuration', '', '```json', json.dumps(plan, indent=2), '```', '',
        '## Checkpoint comparison', '',
        '| Configuration | Epoch | Steps | Trainable parameters | Training loss | Complete calls / 75 | Accuracy |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in manifest['results']:
        lines.append(f'| {row["configuration_id"]} | {row["epoch"]} | {row["optimizer_steps"]} | '
            f'{row["trainable_parameters"]} | {row["training_loss"]:.6f} | {row["correct"]}/75 | '
            f'{100*row["correct"]/75:.2f}% |')
    if 'selection' in manifest:
        winner = manifest['selection']
        baseline = read_json(Path(plan['baseline_dir'])/'metrics.json')
        lines += ['', f'Winner: {winner["configuration_id"]}, epoch {winner["epoch"]}, '
            f'checkpoint `{winner["checkpoint"]}`.', '',
            'Selection sorts by (-complete-call count, cumulative optimizer steps, trainable parameters, '
            'frozen configuration order). All denominators are 75. No loss or latency tie-breaker.', '',
            f'Base validation: {baseline["counts"]["complete_call_match"]}/75; selected adapter: '
            f'{winner["correct"]}/75. Change: {winner["correct"]-baseline["counts"]["complete_call_match"]:+d} calls.', '',
            '## Full metrics for every checkpoint', '', '```json',
            json.dumps(manifest['results'], indent=2), '```', '',
            '## Persistence', '', f'Selected adapter: `{root/"selected_adapter"}`.', '',
            '```json', json.dumps(winner['adapter_sha256'], indent=2), '```', '',
            f'Reload: {json.dumps(manifest.get("reload", {"status": "pending"}), sort_keys=True)}.', '',
            'Paired validation changes and family-clustered uncertainty are in validation_comparison/. '
            'All epoch predictions, metrics, error counts, per-tool results and latency remain in epoch validation directories.']
    lines += ['', '## Failures and limitations', '', manifest.get('error', 'No recorded infrastructure failure.'), '',
        'One seed, at most three predeclared configurations, and validation-based selection constitute an exploratory '
        'pilot. Selection induces optimism on validation. Synthetic author-reviewed preferred calls do not establish '
        'autonomous investigation capability, production readiness, or generalization to real incidents. '
        'No held-out test incident file was opened by this workflow. Historical test provenance is copied from the '
        'existing audit, not reverified. No tools execute. GPU arithmetic may vary on another stack. '
        'Training loss is target-token-weighted teacher-forced loss on the full training split at each epoch end. '
        'Reported training duration includes epoch checkpointing and child-process evaluation. '
        'Abrupt termination can leave running manifests; these cannot qualify for selection.', '']
    return '\n'.join(lines)


def run_pilot(root: Path) -> dict:
    root = root.resolve()
    plan = load_frozen_experiment(root)
    manifest = read_json(root/'experiment_manifest.json')
    if manifest['status'] != 'frozen':
        raise ValueError('pilot requires a new frozen experiment; no overwrite or implicit resume')
    manifest.update(status='running', attempted_configurations=0, completed_configurations=0)
    write_json(root/'experiment_manifest.json', manifest)
    try:
        for candidate in plan['candidates']:
            manifest['attempted_configurations'] += 1
            write_json(root/'experiment_manifest.json', manifest)
            run_worker(root, 'train', candidate['id'])
            if read_json(root/'configurations'/candidate['id']/'run_manifest.json')['status'] != 'completed':
                raise ValueError('training configuration incomplete')
            manifest['completed_configurations'] += 1
            manifest['results'].extend(checkpoint_result(plan, root/'configurations'/candidate['id']/f'epoch_{e}')
                                      for e in range(1, plan['epochs']+1))
            write_json(root/'experiment_manifest.json', manifest)
        winner = export_selected_adapter(plan, manifest['results'], root/'selected_adapter')
        order = {c['id']: i for i, c in enumerate(plan['candidates'])}
        ranked = sorted(manifest['results'], key=lambda r: (-r['correct'], r['optimizer_steps'],
            r['trainable_parameters'], order[r['configuration_id']]))
        decision = dict(winner=winner, ranked_candidates=[dict(configuration_id=r['configuration_id'], epoch=r['epoch'],
            selection_key=[-r['correct'], r['optimizer_steps'], r['trainable_parameters'], order[r['configuration_id']]])
            for r in ranked], rule=plan['selection'], experiment_sha256=configuration_checksum(plan))
        write_json(root/'selection_summary.json', decision)
        manifest['selection'] = winner
        run_worker(root, 'reload', f'{winner["configuration_id"]}/epoch_{winner["epoch"]}')
        manifest['reload'] = read_json(root/'reload_verification.json')
        from .comparison import compare_runs
        dataset = Path(plan['dataset_path'])
        compare_runs(plan['baseline_dir'], Path(winner['checkpoint'])/'validation',
            records_path=dataset/'data/validation.jsonl', family_metadata_path=dataset/'data/label_rationales.jsonl',
            catalog_path=dataset/'configs/tools.json', output_dir=root/'validation_comparison')
        load_frozen_experiment(root)
        manifest.update(status='completed', completed_at_utc=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        manifest.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        # Collect completed epoch evidence even when a later epoch/configuration fails.
        manifest['results'] = []
        for c in plan['candidates']:
            for e in range(1, plan['epochs']+1):
                epoch = root/'configurations'/c['id']/f'epoch_{e}'
                try:
                    manifest['results'].append(checkpoint_result(plan, epoch))
                except (OSError, ValueError, KeyError):
                    pass
        write_json(root/'experiment_manifest.json', manifest)
        (root/'selection_report.md').write_text(render_selection_report(root, plan, manifest), encoding='utf-8')
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--freeze', action='store_true', help='freeze only; run separately after inspecting plan')
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    parser.add_argument('--dataset', default='security-incident-dataset')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--smoke', type=Path)
    parser.add_argument('--settings', type=Path, help='versioned JSON settings; cannot expand an existing experiment')
    parser.add_argument('--worker', choices=('train', 'evaluate', 'reload'), help=argparse.SUPPRESS)
    parser.add_argument('--target', help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = (args.project_root / args.output).resolve()
    if args.worker:
        if not args.target or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*(/epoch_[1-3])?', args.target):
            parser.error('invalid worker target')
        if args.worker == 'train':
            train_configuration(root, args.target)
        else:
            evaluate_checkpoint(root, args.target, reload=args.worker == 'reload')
    elif args.freeze:
        if not args.baseline or not args.smoke:
            parser.error('--freeze requires --baseline and --smoke')
        plan = freeze_experiment(args.project_root, args.dataset, root, args.baseline, args.smoke,
            settings=read_json(args.settings) if args.settings else None)
        print(configuration_checksum(plan))
    else:
        print(json.dumps(dict(status=run_pilot(root)['status'])))


if __name__ == '__main__':
    main()

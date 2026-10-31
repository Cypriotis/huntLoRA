"""One bounded train-only experiment, followed by an inference-only fresh process."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from .native import MODEL_ID, MODEL_REVISION
from .training import SmokeConfig


def _write(root: Path, manifest: dict) -> None:
    (root / 'run_manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _stage(root: Path, manifest: dict, stage: str) -> None:
    manifest['stage'] = stage
    _write(root, manifest)


def _train_worker(root: Path) -> None:
    manifest = json.loads((root / 'run_manifest.json').read_text(encoding='utf-8'))
    config = SmokeConfig(**manifest['config'])
    try:
        from .training_data import encode_supervised, select_training_subset
        subset = select_training_subset(manifest['project_root'], manifest['dataset_path'],
                                        seed=config.selection_seed, count=config.subset_size)
        manifest.update(training_pid=os.getpid(), provenance=subset['provenance'])
        _stage(root, manifest, 'tokenization_masking')
        from .native import load_tokenizer, render_input
        tokenizer = load_tokenizer(manifest['cache_dir'], local_files_only=True)
        features = [encode_supervised(row, subset['catalog'], tokenizer, max_length=config.max_length)
                    for row in subset['records']]
        manifest['formatting'] = dict(template_sha256=hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
            policy='exact native inference prefix ignored; native assistant call and stop token supervised; no truncation',
            lengths=[{k: feature[k] for k in ('incident_id', 'prompt_tokens', 'target_tokens')} for feature in features],
            length_measurement_scope='selected training incidents only; no validation/test records inspected',
            prompt_target_separation_verified=True, pad_token_id=tokenizer.pad_token_id)
        _stage(root, manifest, 'model_loading')
        from .runtime import load_model_source, FunctionGemmaSource
        source = load_model_source(tokenizer, manifest['cache_dir'], device=config.device, local_files_only=True)
        import torch
        from transformers import set_seed
        from .training import attach_lora, train_adapter
        set_seed(config.seed)
        model, parameters = attach_lora(source.model, config)
        manifest.update(parameters=parameters, runtime=source.metadata,
            versions={name: version(name) for name in ('torch', 'transformers', 'trl', 'peft', 'accelerate',
                'datasets', 'pyarrow', 'pandas', 'fsspec', 'huggingface-hub', 'tokenizers', 'safetensors')},
            python=platform.python_version(), platform=platform.platform(), cuda_version=torch.version.cuda,
            precision_policy='base and adapter bf16 on CUDA; float32 on explicit CPU; no quantization or adapter autocasting')
        if version('trl') != '0.25.1' or version('datasets') != '4.4.1':
            raise RuntimeError('training requires requirements-training.txt pinned versions')
        expected_dtype = 'torch.bfloat16' if config.precision == 'bf16' else 'torch.float32'
        if set(parameters['adapter_dtypes']) != {expected_dtype}:
            raise RuntimeError('adapter precision differs from declared conditions')
        _stage(root, manifest, 'training')
        metrics = train_adapter(model, tokenizer, features, config, root)
        manifest['training'] = metrics
        _stage(root, manifest, 'learning_verification')
        if not metrics['loss_improved']:
            raise RuntimeError('teacher-forced training loss did not decrease; learning demonstration incomplete')
        model.eval()
        _stage(root, manifest, 'before_save_prediction')
        from .dry_run import run_evaluation
        from .persistence import execution_conditions, prompt_logits, save_adapter
        from safetensors.torch import save_file
        adapted = FunctionGemmaSource(model, tokenizer, max_new_tokens=128)
        adapted.kind = 'adapter_model'
        adapted.metadata['model_arm'] = 'adapter'
        manifest['execution_conditions'] = execution_conditions()
        run_evaluation(subset['records'], subset['catalog'], tokenizer, adapted, root / 'before_save_predictions',
                       provenance=subset['provenance'], max_input_tokens=config.max_length)
        prompt = render_input(subset['records'][0], subset['catalog'], tokenizer, max_input_tokens=config.max_length)
        save_file({'logits': prompt_logits(model, prompt['input_ids'])}, str(root / 'before_save_logits.safetensors'))
        _stage(root, manifest, 'adapter_serialization')
        save_adapter(model, root / 'adapter')
        manifest['adapter'] = dict(path=str(root / 'adapter'), base_model_id=MODEL_ID, revision=MODEL_REVISION,
            files_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / 'adapter').iterdir() if p.is_file()})
        _stage(root, manifest, 'training_process_complete')
    except BaseException as exc:
        _failure(root, manifest, exc)
        raise


def _failure(root: Path, manifest: dict, exc: BaseException) -> None:
    stage = manifest['stage']
    category = {'data_format': 'data_format_failure', 'tokenization_masking': 'tokenization_masking_failure',
        'model_loading': 'model_loading_failure', 'training': 'training_execution_failure',
        'learning_verification': 'learning_verification_failure', 'before_save_prediction': 'prediction_failure',
        'adapter_serialization': 'adapter_serialization_failure', 'adapter_reload': 'adapter_reload_failure'}.get(stage, stage)
    if isinstance(exc, FloatingPointError):
        category = 'training_numerical_instability'
    if 'out of memory' in str(exc).lower() or 'cuda' in type(exc).__name__.lower():
        category = 'cuda_memory_failure'
    manifest.update(status='failed', error_category=category, error_type=type(exc).__name__, error=str(exc),
                    completed_at_utc=datetime.now(timezone.utc).isoformat())
    _write(root, manifest)
    (root / 'report.md').write_text(f"# Incomplete training smoke: {root.name}\n\n"
        f"Failed at {stage}: {category}. {type(exc).__name__}: {exc}\n\n"
        "No successful end-to-end learning and persistence demonstration is claimed. "
        "See run_manifest.json and worker console logs for retained evidence.\n", encoding='utf-8')


def run_training_smoke(project_root: str | Path, dataset_path: str | Path, output_dir: str | Path,
                       *, cache_dir: str | Path, config: SmokeConfig | None = None) -> dict:
    """Workers exit between training and reload; no trained model remains resident."""
    project = Path(project_root).resolve()
    root = (project / output_dir).resolve()
    if not root.is_relative_to(project / 'artifacts'):
        raise ValueError('training artifacts must remain inside ignored project artifacts/')
    root.mkdir(parents=True, exist_ok=False)
    manifest: dict = dict(run_id=root.name, status='running', stage='data_format', model_id=MODEL_ID,
        model_revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION,
        project_root=str(project), dataset_path=str((project / dataset_path).resolve()),
        cache_dir=str(Path(cache_dir).resolve()), config=asdict(config or SmokeConfig()),
        started_at_utc=datetime.now(timezone.utc).isoformat(),
        implementation_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ('training.py', 'training_data.py', 'training_smoke.py', 'persistence.py')})
    _write(root, manifest)
    try:
        for mode in ('train', 'reload'):
            command = ([sys.executable, '-m', 'huntlora.training_smoke', '--train-worker', str(root)] if mode == 'train'
                       else [sys.executable, '-m', 'huntlora.persistence', str(root)])
            if mode == 'reload':
                manifest = json.loads((root / 'run_manifest.json').read_text(encoding='utf-8'))
                _stage(root, manifest, 'adapter_reload')
            environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
            with (root / f'{mode}_console.log').open('x', encoding='utf-8') as console:
                process = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                                         env=environment, stdout=console, stderr=subprocess.STDOUT, check=False)
            manifest = json.loads((root / 'run_manifest.json').read_text(encoding='utf-8'))
            if process.returncode:
                raise RuntimeError(f'{mode} process failed (exit {process.returncode}); see {mode}_console.log')
        manifest.update(reload=json.loads((root / 'reload_verification.json').read_text(encoding='utf-8')),
                        status='completed', stage='complete', completed_at_utc=datetime.now(timezone.utc).isoformat())
        _write(root, manifest)
        metrics, reload = manifest['training'], manifest['reload']
        report = (f"# Train-only LoRA smoke: {root.name}\n\n"
            f"Selected {len(manifest['provenance']['selected_incident_ids'])} frozen training incidents. "
            f"{metrics['optimizer_steps']} optimizer steps; {manifest['parameters']['trainable_parameters']} trainable parameters.\n\n"
            f"Teacher-forced training loss: {metrics['initial_loss']:.6f} → {metrics['final_loss']:.6f} "
            f"(change {metrics['final_loss'] - metrics['initial_loss']:.6f}). "
            f"Changed adapter tensors: {metrics['changed_adapter_tensors']}. Frozen base fingerprints match.\n\n"
            f"Adapter saved in adapter/. Fresh process {reload['reload_pid']} matches process {reload['training_pid']}: "
            f"exact adapter tensors and greedy token IDs; maximum logit difference {reload['max_absolute_logit_difference']}, "
            f"atol={reload['logits_atol']}, rtol={reload['logits_rtol']}.\n\n"
            "No validation/test examples or performance inspected. This establishes training and persistence on selected training "
            "examples; generalization remains unmeasured. Configuration, provenance, versions, per-step losses and memory "
            "are in run_manifest.json and training_metrics.json. GPU floating-point behavior may differ across hardware/software.\n")
        (root / 'report.md').write_text(report, encoding='utf-8')
        return manifest
    except BaseException as exc:
        if manifest.get('status') != 'failed':
            _failure(root, manifest, exc)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    parser.add_argument('--dataset', default='security-incident-dataset')
    parser.add_argument('--cache-dir', type=Path, default=Path('.cache/huggingface/hub'))
    parser.add_argument('--config', type=Path, help='JSON SmokeConfig overrides, declared before a new run')
    args = parser.parse_args()
    if args.train_worker:
        _train_worker(args.train_worker)
    else:
        if not args.output:
            parser.error('--output is required')
        config = SmokeConfig(**json.loads(args.config.read_text(encoding='utf-8'))) if args.config else SmokeConfig()
        result = run_training_smoke(args.project_root, args.dataset, args.output,
                                   cache_dir=args.project_root / args.cache_dir, config=config)
        print(json.dumps(dict(status=result['status'], run_id=result['run_id'],
                             initial_loss=result['training']['initial_loss'], final_loss=result['training']['final_loss'])))


if __name__ == '__main__':
    main()

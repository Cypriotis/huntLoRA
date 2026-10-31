"""Inference-only adapter persistence checks; does not import training or TRL."""
import json
import math
import os
from pathlib import Path

from .dry_run import run_evaluation
from .native import MODEL_ID, MODEL_REVISION, load_tokenizer, render_input
from .runtime import load_model_source
from .training_data import select_training_subset


def execution_conditions() -> dict:
    import torch
    return dict(cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        matmul_precision=torch.get_float32_matmul_precision(),
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark)


def save_adapter(model, directory: str | Path) -> None:
    """Save PEFT weights only, bound to the original pinned base revision."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    config = model.peft_config['default']
    config.base_model_name_or_path = MODEL_ID
    config.revision = MODEL_REVISION
    model.save_pretrained(str(directory), safe_serialization=True, save_embedding_layers=False)
    verify_adapter_tensors(model, directory)


def verify_adapter_tensors(model, directory: str | Path) -> dict:
    import torch
    from peft import get_peft_model_state_dict
    from peft.tuners.lora import LoraLayer
    from safetensors.torch import load_file
    saved = load_file(str(Path(directory) / 'adapter_model.safetensors'))
    active = get_peft_model_state_dict(model, save_embedding_layers=False)
    if (set(saved) != set(active) or not saved or any(saved[n].shape != active[n].shape
            or saved[n].dtype != active[n].dtype or not torch.equal(saved[n], active[n].detach().cpu()) for n in saved)):
        raise ValueError('adapter tensors, shapes, or precision differ from saved weights')
    layers = [module for module in model.modules() if isinstance(module, LoraLayer)]
    if not model.active_adapters or not layers or any(layer.merged or layer.disable_adapters for layer in layers):
        raise ValueError('saved adapter is not active and unmerged')
    return dict(adapter_tensors_exact=True, adapter_tensor_count=len(saved),
                adapter_dtypes=sorted({str(t.dtype) for t in saved.values()}))


def compare_behavior(before, after, before_tokens: list[list[int]], after_tokens: list[list[int]],
                     *, atol: float, rtol: float) -> dict:
    import torch
    if any(not math.isfinite(v) or v < 0 for v in (atol, rtol)):
        raise ValueError('invalid declared logit tolerances')
    if (before.shape != after.shape or not before.numel() or not torch.isfinite(before).all()
            or not torch.isfinite(after).all() or not torch.allclose(before, after, atol=atol, rtol=rtol)):
        raise ValueError('fresh-process logits differ beyond declared tolerance or are invalid')
    if not before_tokens or any(not row for row in before_tokens) or before_tokens != after_tokens:
        raise ValueError('fresh-process greedy generation differs')
    return dict(logits_match=True, generation_match=True, logits_atol=atol, logits_rtol=rtol,
                max_absolute_logit_difference=float((before - after).abs().max()))


def prompt_logits(model, input_ids: list[int]):
    """Compare the complete next-token distribution on one fixed native prompt."""
    import torch
    model.eval()
    ids = torch.tensor([input_ids], device=model.device)
    with torch.inference_mode():
        return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1].float().cpu()


def generated_tokens(directory: Path) -> list[list[int]]:
    return [json.loads(line)['raw_token_ids'] for line in
            (directory / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()]


def verify_reload(run_dir: str | Path) -> dict:
    """Load saved weights through the existing inference path in a fresh process."""
    from safetensors.torch import load_file
    root = Path(run_dir).resolve()
    manifest = json.loads((root / 'run_manifest.json').read_text(encoding='utf-8'))
    if os.getpid() == manifest['training_pid']:
        raise RuntimeError('reload verification requires a fresh Python process')
    subset = select_training_subset(manifest['project_root'], manifest['dataset_path'],
        seed=manifest['config']['selection_seed'], incident_ids=manifest['provenance']['selected_incident_ids'])
    if subset['provenance'] != manifest['provenance']:
        raise ValueError('training provenance changed before reload')
    tokenizer = load_tokenizer(manifest['cache_dir'], local_files_only=True)
    source = load_model_source(tokenizer, manifest['cache_dir'], device=manifest['config']['device'],
                               local_files_only=True, adapter_path=root / 'adapter')
    if execution_conditions() != manifest['execution_conditions']:
        raise ValueError('fresh-process arithmetic execution conditions differ from training')
    tensors = verify_adapter_tensors(source.model, root / 'adapter')
    before_run = json.loads((root / 'before_save_predictions/run.json').read_text(encoding='utf-8'))
    if source.metadata['generation_config'] != before_run['source']['generation_config']:
        raise ValueError('fresh-process generation conditions changed')
    prompt = render_input(subset['records'][0], subset['catalog'], tokenizer,
                          max_input_tokens=manifest['config']['max_length'])
    logits = prompt_logits(source.model, prompt['input_ids'])
    before = load_file(str(root / 'before_save_logits.safetensors'))['logits']
    run_evaluation(subset['records'], subset['catalog'], tokenizer, source, root / 'reload_predictions',
                   provenance=subset['provenance'], max_input_tokens=manifest['config']['max_length'])
    result = compare_behavior(before, logits, generated_tokens(root / 'before_save_predictions'),
        generated_tokens(root / 'reload_predictions'), atol=manifest['config']['logits_atol'],
        rtol=manifest['config']['logits_rtol'])
    result.update(status='passed', training_pid=manifest['training_pid'], reload_pid=os.getpid(),
                  fresh_process=True, **tensors,
                  shared_parser_used=True, execution_conditions=execution_conditions(), source=source.metadata)
    (root / 'reload_verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir')
    verify_reload(parser.parse_args().run_dir)

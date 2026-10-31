"""Pinned base loading and optional inference-only adapters; no tool execution."""
from copy import deepcopy
from importlib.metadata import version
import os
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter
from typing import Any

from .native import MODEL_ID, MODEL_REVISION


PINNED_PACKAGES = {'torch': '2.9.1+cu128', 'transformers': '4.57.3', 'huggingface-hub': '0.36.2',
                   'tokenizers': '0.22.2', 'safetensors': '0.8.0', 'jinja2': '3.1.6', 'jsonschema': '4.26.0'}


def runtime_versions() -> dict:
    return {name: version(name) for name in PINNED_PACKAGES}


class FunctionGemmaSource:
    kind = 'pretrained_model'
    adapter_path: str | None = None

    def __init__(self, model, tokenizer, *, max_new_tokens: int):
        self.model = model
        self.tokenizer = tokenizer
        self.config = deepcopy(model.generation_config)
        self.config.do_sample = False
        self.config.num_beams = 1
        self.config.max_new_tokens = max_new_tokens
        self.config.cache_implementation = 'dynamic'
        self.config.disable_compile = True
        self.config.temperature = 1.0
        self.config.top_p = 1.0
        self.config.top_k = 50
        self.config.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self.metadata = dict(actual_model_inference=True, device=str(model.device), dtype=str(model.dtype),
            packages=runtime_versions(), python=platform.python_version(), platform=platform.system(),
            generation_config=self.config.to_dict(), use_model_defaults=False, seed=0, attention_implementation='eager',
            timing='synchronized generate only; excludes loading, tokenization and parsing; no warmup')

    def predict(self, rendered: dict) -> dict:
        import torch
        if self.config.to_dict() != self.metadata['generation_config']:
            raise RuntimeError('generation configuration changed after model loading')
        if len(rendered['input_ids']) + self.config.max_new_tokens > self.model.config.max_position_embeddings:
            raise ValueError('input plus generation token overflow exceeds model context')
        ids = torch.tensor([rendered['input_ids']], dtype=torch.long, device=self.model.device)
        attention = torch.ones_like(ids)
        cuda = self.model.device.type == 'cuda'
        if cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        with torch.inference_mode():
            output = self.model.generate(input_ids=ids, attention_mask=attention, generation_config=self.config,
                                         use_model_defaults=False, do_sample=False)
        if cuda:
            torch.cuda.synchronize()
        latency = perf_counter() - start
        generated = output[0, ids.shape[-1]:].tolist()
        stop_ids = self.config.eos_token_id
        if isinstance(stop_ids, int):
            stop_ids = [stop_ids]
        complete = bool(generated and generated[-1] in (stop_ids or []))
        raw = self.tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return dict(raw_text=raw, raw_token_ids=generated, latency_seconds=latency,
                    generation_complete=complete, truncated=not complete)


def load_model_source(tokenizer, cache_dir: str | Path, *, device: str = 'cuda',
                      max_new_tokens: int = 128, local_files_only: bool = False,
                      adapter_path: str | Path | None = None) -> FunctionGemmaSource:
    """Require declared conditions; report access/device failures without fallback."""
    if device not in ('cuda', 'cpu') or type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError('device must be cuda or cpu; max_new_tokens must be a positive integer')
    adapter_identity = None
    if adapter_path is not None:
        adapter = Path(adapter_path).resolve()
        config = json.loads((adapter / 'adapter_config.json').read_text(encoding='utf-8'))
        if config.get('base_model_name_or_path') != MODEL_ID or config.get('revision') != MODEL_REVISION:
            raise ValueError('adapter must be bound to the pinned base model and revision')
        if config.get('peft_type') != 'LORA' or config.get('task_type') != 'CAUSAL_LM':
            raise ValueError('adapter must be a causal language-model LoRA checkpoint')
        hashes = {name: hashlib.sha256((adapter / name).read_bytes()).hexdigest()
                  for name in ('adapter_config.json', 'adapter_model.safetensors')}
        adapter_identity = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        if version('peft') != '0.18.0' or version('accelerate') != '1.12.0':
            raise RuntimeError('adapter loading requires requirements-adapters.txt')
    installed = runtime_versions()
    if installed != PINNED_PACKAGES:
        raise RuntimeError('runtime package versions differ from requirements-inference.txt')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    from transformers import AutoModelForCausalLM
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Check the NVIDIA driver and pinned CUDA PyTorch installation. '
                           'Use --device cpu only as an explicit change of diagnostic conditions.')
    if device == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA bfloat16 unsupported; diagnostic conditions require explicit revision')
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    try:
        from huggingface_hub import snapshot_download
        snapshot = snapshot_download(MODEL_ID, revision=MODEL_REVISION, cache_dir=str(cache_dir),
            local_files_only=local_files_only,
            allow_patterns=['config.json', 'generation_config.json', '*.safetensors', 'model.safetensors.index.json'])
        if (Path(snapshot) / 'adapter_config.json').exists():
            raise RuntimeError('pinned base snapshot unexpectedly contains an adapter configuration')
        # The AutoModel PEFT detector can otherwise probe an unpinned `main`
        # adapter_config.json despite local_files_only=True in this version.
        model: Any = AutoModelForCausalLM.from_pretrained(snapshot,
            local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.bfloat16 if device == 'cuda' else torch.float32,
            attn_implementation='eager')
        model = model.to(device)
        if adapter_path is not None:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False,
                                              autocast_adapter_dtype=False, local_files_only=True)
    except (OSError, ValueError, ImportError) as exc:
        raise RuntimeError('Pinned FunctionGemma weights unavailable; verify Hub model access, local '
                           'authentication, and requirements-inference.txt. No inference completed.') from exc
    model.eval()
    source = FunctionGemmaSource(model, tokenizer, max_new_tokens=max_new_tokens)
    source.adapter_path = str(adapter) if adapter_path is not None else None
    source.metadata.update(model_arm='adapter' if adapter_path is not None else 'base',
                           adapter_sha256=adapter_identity)
    if adapter_path is not None:
        source.kind = 'adapter_model'
        source.metadata['packages'].update(peft=version('peft'), accelerate=version('accelerate'))
    if device == 'cuda':
        source.metadata.update(device_name=torch.cuda.get_device_name(), cuda_version=torch.version.cuda,
                               device_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
    return source

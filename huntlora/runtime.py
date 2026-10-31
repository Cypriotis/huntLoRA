"""Untouched, unquantized FunctionGemma generation; no adapters or tool execution."""
from copy import deepcopy
from importlib.metadata import version
import os
from pathlib import Path
import platform
from time import perf_counter
from typing import Any

from .native import MODEL_ID, MODEL_REVISION


PINNED_PACKAGES = {'torch': '2.9.1+cu128', 'transformers': '4.57.3', 'huggingface-hub': '0.36.2',
                   'tokenizers': '0.22.2', 'safetensors': '0.8.0', 'jinja2': '3.1.6'}


def runtime_versions() -> dict:
    return {name: version(name) for name in PINNED_PACKAGES}


class FunctionGemmaSource:
    kind = 'pretrained_model'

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
                      max_new_tokens: int = 128, local_files_only: bool = False) -> FunctionGemmaSource:
    """Require declared conditions; report access/device failures without fallback."""
    if device not in ('cuda', 'cpu') or type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError('device must be cuda or cpu; max_new_tokens must be a positive integer')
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
        model: Any = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
            cache_dir=str(cache_dir), local_files_only=local_files_only, trust_remote_code=False,
            use_safetensors=True, dtype=torch.bfloat16 if device == 'cuda' else torch.float32,
            attn_implementation='eager')
        model = model.to(device)
    except (OSError, ValueError, ImportError) as exc:
        raise RuntimeError('Pinned FunctionGemma weights unavailable; verify Hub model access, local '
                           'authentication, and requirements-inference.txt. No inference completed.') from exc
    model.eval()
    source = FunctionGemmaSource(model, tokenizer, max_new_tokens=max_new_tokens)
    if device == 'cuda':
        source.metadata.update(device_name=torch.cuda.get_device_name(), cuda_version=torch.version.cuda,
                               device_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
    return source

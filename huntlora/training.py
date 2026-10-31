"""Bounded, completion-only LoRA learning; no validation/test selection."""
from dataclasses import dataclass
from collections import Counter
import math
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Callable

from .training_data import CompletionCollator


@dataclass(frozen=True)
class SmokeConfig:
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ('q_proj', 'v_proj')
    learning_rate: float = 2e-4
    batch_size: int = 1
    gradient_accumulation: int = 1
    max_length: int = 1024
    steps: int = 10
    seed: int = 0
    selection_seed: int = 0
    subset_size: int = 5
    optimizer: str = 'adamw_torch'
    device: str = 'cuda'
    precision: str = 'bf16'
    logits_atol: float = 0.05
    logits_rtol: float = 0.02

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in
               (self.rank, self.alpha, self.batch_size, self.gradient_accumulation, self.max_length, self.steps)):
            raise ValueError('rank, alpha, batch, accumulation, length and steps must be positive integers')
        if type(self.subset_size) is not int or not 1 <= self.steps <= 20 or not 2 <= self.subset_size <= 5:
            raise ValueError('bounded smoke requires 2–5 records and 1–20 optimizer steps')
        if (not math.isfinite(self.learning_rate) or self.learning_rate <= 0
                or not math.isfinite(self.dropout) or not 0 <= self.dropout < 1):
            raise ValueError('invalid learning rate or LoRA dropout')
        if self.optimizer not in ('adamw_torch', 'sgd') or (self.device, self.precision) not in (('cuda', 'bf16'), ('cpu', 'float32')):
            raise ValueError('supported conditions: AdamW/SGD, CUDA bf16 or explicit CPU float32')
        if not self.target_modules or len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError('LoRA target modules must be nonempty and unique')
        if any(not isinstance(name, str) or not name for name in self.target_modules):
            raise ValueError('LoRA target module names must be nonempty strings')
        if any(type(v) is not int or v < 0 for v in (self.seed, self.selection_seed)):
            raise ValueError('seeds must be nonnegative integers')
        if any(not math.isfinite(v) or v < 0 for v in (self.logits_atol, self.logits_rtol)):
            raise ValueError('logit tolerances must be finite and nonnegative')


def attach_lora(model, config: SmokeConfig):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    matches = {name: list(module.weight.shape) for name, module in model.named_modules()
               if isinstance(module, torch.nn.Linear) and name.rsplit('.', 1)[-1] in config.target_modules}
    if not config.target_modules or {n.rsplit('.', 1)[-1] for n in matches} != set(config.target_modules):
        raise ValueError('requested LoRA target modules do not exist as linear layers')
    adapted = get_peft_model(model, LoraConfig(r=config.rank, lora_alpha=config.alpha,
        lora_dropout=config.dropout, target_modules=list(config.target_modules), bias='none',
        task_type=TaskType.CAUSAL_LM), autocast_adapter_dtype=False)
    trainable = [(name, p) for name, p in adapted.named_parameters() if p.requires_grad]
    if not trainable or any('lora_' not in name for name, _ in trainable):
        raise RuntimeError('unexpected trainable base parameters or missing LoRA parameters')
    total = sum(p.numel() for p in adapted.parameters())
    count = sum(p.numel() for _, p in trainable)
    return adapted, dict(total_parameters=total, trainable_parameters=count, trainable_percentage=count / total * 100,
                         trainable_names=[name for name, _ in trainable], target_shapes=matches,
                         adapter_dtypes=dict(Counter(str(p.dtype) for _, p in trainable)))


def parameter_fingerprints(model, *, trainable: bool) -> dict[str, str]:
    """Hash tensor storage without converting bf16 values to another precision."""
    import torch
    result = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad == trainable:
            digest = hashlib.sha256(str((parameter.dtype, tuple(parameter.shape))).encode())
            digest.update(parameter.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            result[name] = digest.hexdigest()
    return result


def teacher_forced_loss(model, features: list[dict], collator: CompletionCollator) -> float:
    import torch
    if not features:
        raise ValueError('teacher-forced loss requires training examples')
    model.eval()
    total, tokens = 0.0, 0
    with torch.inference_mode():
        for feature in features:
            batch = {k: v.to(model.device) for k, v in collator([feature]).items()}
            count = int((batch['labels'][:, 1:] != -100).sum())
            loss = model(**batch, use_cache=False).loss
            if not count or not torch.isfinite(loss):
                raise FloatingPointError('nonfinite or empty teacher-forced supervised loss')
            total += float(loss) * count
            tokens += count
    return total / tokens


def train_adapter(model, tokenizer, features: list[dict], config: SmokeConfig, output_dir: str | Path,
                  *, epochs: int | None = None, on_epoch: Callable | None = None) -> dict:
    """Run actual SFTTrainer optimizer steps with independently checked labels."""
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    if epochs is not None and (type(epochs) is not int or not 1 <= epochs <= 3 or on_epoch is None):
        raise ValueError('full training requires one to three epochs and a checkpoint callback')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    steps: dict[int, dict] = {}
    epoch_records: list[dict] = []
    class GradientAudit(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            norm2, tensors = 0.0, 0
            for name, p in kwargs['model'].named_parameters():
                if p.grad is None:
                    continue
                if not p.requires_grad or 'lora_' not in name or not torch.isfinite(p.grad).all():
                    raise FloatingPointError('unexpected base gradient or nonfinite adapter gradient')
                norm2 += float(p.grad.float().square().sum())
                tensors += 1
            if not tensors or not math.isfinite(norm2) or norm2 <= 0:
                raise FloatingPointError('no finite nonzero LoRA gradient')
            steps[state.global_step + 1] = dict(step=state.global_step + 1,
                gradient_norm=math.sqrt(norm2), gradient_tensors=tensors)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and 'loss' in logs:
                record = steps[state.global_step]
                record.update(loss=logs['loss'], learning_rate=logs['learning_rate'], epoch=state.epoch)
                with (output / 'training_log.jsonl').open('a', encoding='utf-8') as saved:
                    saved.write(json.dumps(record) + '\n')

        def on_epoch_end(self, args, state, control, **kwargs):
            if epochs is None:
                return
            epoch = round(state.epoch)
            if not math.isclose(state.epoch, epoch) or epoch != len(epoch_records) + 1:
                raise RuntimeError('checkpoint callback requires consecutive completed full epochs')
            current = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False)
            if parameter_fingerprints(current, trainable=False) != before_base:
                raise RuntimeError('base weights changed before epoch checkpoint')
            if parameter_fingerprints(current, trainable=True) == before_adapter:
                raise RuntimeError('adapter weights did not update before epoch checkpoint')
            was_training = current.training
            record = dict(epoch=epoch, optimizer_steps=state.global_step,
                training_loss=teacher_forced_loss(current, features, collator),
                training_records=len(features), elapsed_seconds=perf_counter()-started,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if config.device == 'cuda' else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if config.device == 'cuda' else None)
            current.generation_config = deepcopy(generation)
            if on_epoch is not None:
                on_epoch(current, record)
            epoch_records.append(record)
            current.train(was_training)

    class FiniteSFTTrainer(SFTTrainer):
        def compute_loss(self, *args, **kwargs):
            result = super().compute_loss(*args, **kwargs)
            loss = result[0] if isinstance(result, tuple) else result
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite supervised training loss')
            return result

    collator = CompletionCollator(tokenizer.pad_token_id)
    generation = deepcopy(model.generation_config)
    before_adapter = parameter_fingerprints(model, trainable=True)
    before_base = parameter_fingerprints(model, trainable=False)
    dtypes = {n: p.dtype for n, p in model.named_parameters() if p.requires_grad}
    dataset = Dataset.from_list([{k: f[k] for k in ('input_ids', 'labels')} for f in features])
    args = SFTConfig(output_dir=str(output / 'trainer'), max_steps=config.steps if epochs is None else -1,
        num_train_epochs=epochs or 1,
        learning_rate=config.learning_rate, per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation, max_length=config.max_length,
        optim=config.optimizer, lr_scheduler_type='constant', weight_decay=0.0, warmup_steps=0,
        bf16=config.precision == 'bf16', fp16=False, use_cpu=config.device == 'cpu',
        # The shared loader already enables deterministic algorithms. TRL's
        # full_determinism would replace its CUDA BLAS workspace (:4096:8)
        # with :16:8, changing bf16 inference despite identical saved weights.
        seed=config.seed, data_seed=config.seed, full_determinism=False,
        gradient_checkpointing=False, packing=False, padding_free=False, use_liger_kernel=False,
        assistant_only_loss=False, completion_only_loss=False, dataset_kwargs={'skip_prepare_dataset': True},
        remove_unused_columns=False, dataloader_num_workers=0, dataloader_pin_memory=False,
        save_strategy='no', eval_strategy='no', report_to='none', logging_steps=1,
        logging_nan_inf_filter=False, disable_tqdm=True)
    trainer = FiniteSFTTrainer(model=model, args=args, train_dataset=dataset,
                               processing_class=tokenizer, data_collator=collator, callbacks=[GradientAudit()])
    probe = next(iter(trainer.get_train_dataloader()))
    for ids, labels, mask in zip(probe['input_ids'], probe['labels'], probe['attention_mask']):
        length = int(mask.sum())
        original = next(f for f in features if f['input_ids'] == ids[:length].tolist())
        if labels[:length].tolist() != original['labels'] or (labels[length:] != -100).any():
            raise RuntimeError('actual SFTTrainer batch corrupted completion labels')
    if {n: p.dtype for n, p in model.named_parameters() if p.requires_grad} != dtypes:
        raise RuntimeError('trainer changed declared adapter precision')
    if config.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    initial = teacher_forced_loss(model, features, collator)
    if config.device == 'cuda':
        torch.cuda.synchronize()
    started = perf_counter()
    trainer.train()
    if config.device == 'cuda':
        torch.cuda.synchronize()
    duration = perf_counter() - started
    model = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False)
    if {n: p.dtype for n, p in model.named_parameters() if p.requires_grad} != dtypes:
        raise RuntimeError('optimization changed declared adapter precision')
    final = teacher_forced_loss(model, features, collator)
    model.generation_config = generation
    after_adapter = parameter_fingerprints(model, trainable=True)
    after_base = parameter_fingerprints(model, trainable=False)
    if before_base != after_base:
        raise RuntimeError('frozen base parameters changed during LoRA optimization')
    changed = [name for name in before_adapter if before_adapter[name] != after_adapter[name]]
    expected_steps = config.steps if epochs is None else epochs * math.ceil(
        math.ceil(len(features) / config.batch_size) / config.gradient_accumulation)
    if trainer.state.global_step != expected_steps or not changed or (epochs is not None and len(epoch_records) != epochs):
        raise RuntimeError('optimizer steps or actual adapter-weight updates missing')
    result = dict(initial_loss=initial, final_loss=final, loss_improved=final < initial,
        loss_definition='target-token-weighted teacher-forced cross entropy, eval mode, same training examples',
        optimizer_steps=trainer.state.global_step, training_seconds=duration, steps=list(steps.values()),
        epochs=epoch_records,
        changed_adapter_tensors=len(changed), changed_adapter_names=changed,
        adapter_sha256_before=before_adapter, adapter_sha256_after=after_adapter,
        base_sha256_before=hashlib.sha256(json.dumps(before_base, sort_keys=True).encode()).hexdigest(),
        base_sha256_after=hashlib.sha256(json.dumps(after_base, sort_keys=True).encode()).hexdigest(),
        actual_trainer_batch_mask_verified=True,
        effective_trainer_config={name: getattr(args, name) for name in ('max_steps', 'num_train_epochs', 'learning_rate',
            'per_device_train_batch_size', 'gradient_accumulation_steps', 'max_length', 'lr_scheduler_type',
            'weight_decay', 'adam_beta1', 'adam_beta2', 'adam_epsilon', 'max_grad_norm', 'bf16', 'fp16',
            'full_determinism', 'gradient_checkpointing', 'packing', 'padding_free', 'assistant_only_loss',
            'completion_only_loss', 'remove_unused_columns', 'dataloader_num_workers', 'seed', 'data_seed')},
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if config.device == 'cuda' else None,
        peak_reserved_bytes=torch.cuda.max_memory_reserved() if config.device == 'cuda' else None)
    (output / 'training_metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result

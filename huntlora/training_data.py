"""Train-only subset selection and explicitly aligned native-completion labels."""
from dataclasses import dataclass
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from .corpus import _read
from .native import build_messages, render_input


def completion_labels(prompt_ids: list[int], supervised_ids: list[int], *, max_length: int) -> list[int]:
    if (not prompt_ids or len(supervised_ids) <= len(prompt_ids)
            or supervised_ids[:len(prompt_ids)] != prompt_ids or len(supervised_ids) > max_length):
        raise ValueError('empty, misaligned, or overflowing native completion; truncation is forbidden')
    return [-100] * len(prompt_ids) + supervised_ids[len(prompt_ids):]


@dataclass
class CompletionCollator:
    pad_token_id: int

    def __call__(self, features: list[dict]) -> dict:
        import torch
        if not features:
            raise ValueError('empty supervised batch')
        for feature in features:
            ids, targets = feature['input_ids'], feature['labels']
            if (not ids or len(ids) != len(targets) or all(v == -100 for v in targets)
                    or any(label != -100 and label != token for token, label in zip(ids, targets))):
                raise ValueError('empty or misaligned supervised labels')
        maximum = max(len(f['input_ids']) for f in features)
        ids, labels, attention = [], [], []
        for feature in features:
            length = len(feature['input_ids'])
            padding = maximum - length
            ids.append(feature['input_ids'] + [self.pad_token_id] * padding)
            labels.append(feature['labels'] + [-100] * padding)
            attention.append([1] * length + [0] * padding)
        return {key: torch.tensor(value, dtype=torch.long)
                for key, value in dict(input_ids=ids, labels=labels, attention_mask=attention).items()}


def select_training_subset(project_root: str | Path, dataset_path: str | Path, *, seed: int = 0,
                           count: int = 5, incident_ids: list[str] | None = None) -> dict:
    """Read only train records plus mechanical sidecars; never open other split records."""
    from jsonschema import Draft202012Validator, FormatChecker
    project = Path(project_root).resolve()
    root = project / dataset_path
    catalog = _read(root / 'configs/tools.json')
    if json.dumps(catalog, sort_keys=True) != json.dumps(_read(project / 'examples/tools.json'), sort_keys=True):
        raise ValueError('published/local canonical catalog mismatch')
    rows = _read(root / 'data/train.jsonl')
    membership = {r['incident_id']: r for r in _read(root / 'data/label_rationales.jsonl') if r['split'] == 'train'}
    assignments = _read(root / 'data/split_manifest.json')['family_to_split']
    by_id = {r['incident']['incident_id']: r for r in rows}
    if len(rows) != len(by_id) or len(rows) != 350 or set(by_id) != set(membership):
        raise ValueError('expected complete frozen training membership, not preview records')
    schema = Draft202012Validator(_read(root / 'configs/incident.schema.json'), format_checker=FormatChecker())
    for iid, record in by_id.items():
        schema.validate(record)
        info = membership[iid]
        if assignments.get(info['family_id']) != 'train' or info['expected_tool'] != record['expected_tool_call']['tool']:
            raise ValueError('inconsistent training split or preferred-call membership')
        build_messages(record, catalog, target=record['expected_tool_call'])
    if incident_ids is not None:
        if not incident_ids or len(incident_ids) != len(set(incident_ids)) or not set(incident_ids) <= set(by_id):
            raise ValueError('only unique existing training incident IDs are accepted')
        selected = [by_id[iid] for iid in sorted(incident_ids)]
    else:
        if type(count) is not int or not 2 <= count <= 5:
            raise ValueError('smoke selection requires two to five training incidents')
        rng = random.Random(seed)
        tools = [e['function']['name'] for e in catalog]
        chosen = tools if count == 5 else rng.sample(tools, count)
        selected = [rng.choice(sorted((r for r in rows if r['expected_tool_call']['tool'] == tool),
                    key=lambda r: r['incident']['incident_id'])) for tool in chosen]
        selected.sort(key=lambda r: r['incident']['incident_id'])
    paths = ['data/train.jsonl', 'data/label_rationales.jsonl', 'data/split_manifest.json',
             'configs/tools.json', 'configs/incident.schema.json']
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths}
    return dict(records=selected, catalog=catalog,
                provenance=dict(split='train', selection_seed=seed, source_sha256=hashes,
                    catalog_sha256=hashes['configs/tools.json'],
                    selected_incident_ids=[r['incident']['incident_id'] for r in selected],
                    per_tool=dict(Counter(r['expected_tool_call']['tool'] for r in selected))))


def encode_supervised(record: dict, catalog: list[dict], tokenizer, *, max_length: int = 1024) -> dict:
    """Mask the unchanged inference prefix; supervise one native call and its stop token."""
    prompt = render_input(record, catalog, tokenizer, max_input_tokens=max_length)
    full = render_input(record, catalog, tokenizer, target=record['expected_tool_call'], max_input_tokens=max_length)
    if not full['text'].startswith(prompt['text']):
        raise ValueError('native supervised text does not preserve the inference prefix')
    labels = completion_labels(prompt['input_ids'], full['input_ids'], max_length=max_length)
    target = full['input_ids'][len(prompt['input_ids']):]
    start, end, stop = [tokenizer.convert_tokens_to_ids(t) for t in
                        ('<start_function_call>', '<end_function_call>', '<start_function_response>')]
    if target[0] != start or target[-1] != stop or target.count(start) != 1 or target.count(end) != 1:
        raise ValueError('expected one complete native assistant target and native stop token')
    return dict(input_ids=full['input_ids'], labels=labels,
                prompt_tokens=len(prompt['input_ids']), target_tokens=len(target),
                incident_id=record['incident']['incident_id'])


def load_training_split(project_root: str | Path, dataset_path: str | Path) -> dict:
    """Reuse strict training membership checks, selecting every frozen training ID."""
    root = Path(project_root).resolve() / dataset_path
    ids = [r['incident']['incident_id'] for r in _read(root / 'data/train.jsonl')]
    return select_training_subset(project_root, dataset_path, incident_ids=ids)

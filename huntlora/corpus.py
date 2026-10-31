"""Audit frozen data without regenerating incidents or assigning splits."""
from collections import Counter
from copy import deepcopy
import json
import hashlib
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError


SPLITS = {'train': 350, 'validation': 75, 'test': 75}
INCIDENT_FIELDS = ('incident_id', 'name', 'description', 'hostname', 'severity',
                   'process_id', 'facts', 'observed_at', 'executable')


def build_model_input(record: dict, catalog: list[dict]) -> dict:
    """Project incident context and canonical tools independently of any target.

    No native messages or tokens are constructed here. The preferred call stays
    in the original record for a later supervised or evaluation boundary.
    """
    try:
        incident = {key: deepcopy(record['incident'][key]) for key in INCIDENT_FIELDS}
        names = record['available_tools']
    except (KeyError, TypeError) as exc:
        raise ValueError('missing incident context or available tools') from exc
    for key, value in incident.items():
        if key == 'facts':
            valid = isinstance(value, list) and all(isinstance(fact, str) for fact in value)
        elif key == 'process_id':
            valid = type(value) is int and value > 0
        else:
            valid = isinstance(value, str)
        if not valid:
            raise ValueError(f'incident field {key}: invalid context value')
    canonical = [entry['function']['name'] for entry in catalog]
    if (not isinstance(names, list) or not names or any(not isinstance(n, str) for n in names)
            or len(names) != len(set(names)) or not set(names) <= set(canonical)):
        raise ValueError('unknown, duplicate, or missing available tool references')
    tools = [deepcopy(entry) for entry in catalog if entry['function']['name'] in names]
    return {'incident': incident, 'tools': tools}


def _read(path: Path):
    try:
        content = path.read_bytes().decode('utf-8')
        if path.suffix == '.jsonl':
            return [json.loads(line) for line in content.splitlines()]
        return json.loads(content)
    except (OSError, ValueError) as exc:
        raise ValueError(f'{path}: missing or corrupt asset: {exc}') from exc


def audit_dataset(project_root: str | Path, dataset_path: str | Path = 'security-incident-dataset') -> dict:
    """Return a mechanical audit of the existing corpus; never write source files."""
    try:
        return _audit_dataset(project_root, dataset_path)
    except (KeyError, TypeError, AttributeError, SchemaError, OSError) as exc:
        raise ValueError(f'invalid corpus schema or label metadata: {exc}') from exc


def _audit_dataset(project_root: str | Path, dataset_path: str | Path) -> dict:
    root = Path(project_root).resolve() / dataset_path
    catalog = _read(root / 'configs/tools.json')
    published = _read(Path(project_root) / 'examples/tools.json')
    if json.dumps(catalog, sort_keys=True) != json.dumps(published, sort_keys=True):
        raise ValueError('published/local catalog mismatch')
    schema = _read(root / 'configs/incident.schema.json')
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError('invalid incident schema') from exc
    formats = FormatChecker()
    if 'date-time' not in formats.checkers:
        raise ValueError('date-time validation unavailable; install requirements.txt with jsonschema[format]')
    validator = Draft202012Validator(schema, format_checker=formats)
    parameters = {e['function']['name']: e['function']['parameters'] for e in catalog}
    rows = {split: _read(root / f'data/{split}.jsonl') for split in SPLITS}
    for split, expected in SPLITS.items():
        if len(rows[split]) != expected:
            raise ValueError(f'{split}: expected {expected} incidents; preview data cannot replace the frozen corpus')
        for record in rows[split]:
            try:
                validator.validate(record)
            except ValidationError as exc:
                raise ValueError(f'{split}: incident schema failure at {list(exc.path)}') from exc
            build_model_input(record, catalog)
            target = record['expected_tool_call']
            tool = target['tool']
            if tool not in parameters or tool not in record['available_tools']:
                raise ValueError(f'{split}: unknown or unavailable reference tool')
            try:
                Draft202012Validator(parameters[tool]).validate(target['arguments'])
            except ValidationError as exc:
                raise ValueError(f'{split}: invalid reference arguments') from exc
            expected_args = {key: record['incident'][key] for key in parameters[tool]['required']}
            if (target['arguments'] != expected_args
                    or any(type(target['arguments'][key]) is not type(value) for key, value in expected_args.items())):
                raise ValueError(f'{split}: reference arguments do not match incident')
    audit = _read(root / 'data/label_rationales.jsonl')
    membership = {r['incident_id']: r for r in audit}
    ids = [r['incident']['incident_id'] for records in rows.values() for r in records]
    if len(ids) != len(set(ids)) or len(audit) != 500 or len(membership) != 500 or set(membership) != set(ids):
        raise ValueError('audit membership must cover exactly 500 unique incidents')
    manifest = _read(root / 'data/split_manifest.json')
    family_source = root / 'scenarios/scenario_families.json'
    if manifest['scenario_sha256'] != hashlib.sha256(family_source.read_bytes()).hexdigest():
        raise ValueError('scenario source hash mismatch')
    family_rows = _read(family_source)
    definitions = {f['family_id']: f for f in family_rows}
    if len(family_rows) != len(definitions) or len(definitions) != 100:
        raise ValueError('expected 100 unique authoritative families')
    if set(definitions) != set(manifest['family_to_split']):
        raise ValueError('manifest family coverage mismatch')
    for family in definitions.values():
        if (set(family['alternatives']) != set(parameters) - {family['preferred_tool']}
                or not all(isinstance(v, str) and v for v in family['alternatives'].values())):
            raise ValueError('incomplete family alternative metadata')
    for split, records in rows.items():
        for record in records:
            info = membership[record['incident']['incident_id']]
            if info['split'] != split or manifest['family_to_split'].get(info['family_id']) != split:
                raise ValueError('family split mismatch or cross-split overlap')
            family = definitions.get(info['family_id'])
            if family is None or record['expected_tool_call']['tool'] != info['expected_tool'] or info['expected_tool'] != family['preferred_tool']:
                raise ValueError('family label metadata mismatch')
            for audit_key, family_key in (('investigative_question', 'primary_missing_information'),
                                          ('preferred_because', 'selection_rationale'), ('alternatives', 'alternatives')):
                if not info.get(audit_key) or info.get(audit_key) != family.get(family_key):
                    raise ValueError(f'{audit_key}: rationale metadata mismatch')
    families = Counter(row['family_id'] for row in audit)
    if len(families) != 100 or set(families.values()) != {5}:
        raise ValueError('expected 100 families with five variations per family')
    for fid in families:
        variants = [r['variation_index'] for r in audit if r['family_id'] == fid]
        if any(type(v) is not int for v in variants) or set(variants) != set(range(5)):
            raise ValueError(f'{fid}: expected variation indices 0 through 4')
    split_tools = {s: dict(Counter(r['expected_tool_call']['tool'] for r in records)) for s, records in rows.items()}
    per_tool = dict(Counter(r['expected_tool_call']['tool'] for records in rows.values() for r in records))
    split_families = dict(Counter(manifest['family_to_split'].values()))
    if per_tool != {t: 100 for t in parameters}:
        raise ValueError('overall tool counts mismatch')
    for split, counts in split_tools.items():
        if counts != {t: SPLITS[split] // 5 for t in parameters}:
            raise ValueError(f'{split}: per-tool counts mismatch')
    if split_families != {s: n // 5 for s, n in SPLITS.items()}:
        raise ValueError('split family counts mismatch')
    paths = [f'data/{s}.jsonl' for s in SPLITS] + ['data/label_rationales.jsonl', 'data/split_manifest.json',
            'scenarios/scenario_families.json', 'configs/tools.json', 'configs/incident.schema.json']
    source_hashes = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths}
    memberships = sorted((iid, info['family_id'], info['split'], info['variation_index']) for iid, info in membership.items())
    membership_hash = hashlib.sha256(json.dumps(memberships, separators=(',', ':')).encode()).hexdigest()
    return dict(status='passed', dataset_root=str(root.resolve()), source_sha256=source_hashes,
                membership_sha256=membership_hash, catalog_sha256=source_hashes['configs/tools.json'],
                validation=dict(schema='passed', label_metadata='passed', semantic_correctness='not_established'),
                counts=dict(incidents=sum(map(len, rows.values())), families=len(families),
                            splits={s: len(r) for s, r in rows.items()}, cross_split_families=0,
                            per_tool=per_tool, split_tools=split_tools, split_families=split_families))

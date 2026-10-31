"""Behavioral tests of the frozen-corpus public workflow."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

from huntlora.corpus import audit_dataset


PROJECT = Path(__file__).resolve().parents[1]


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        self.root = self.project / 'frozen'
        for directory in ('configs', 'data', 'scenarios'):
            (self.root / directory).mkdir(parents=True)
        (self.project / 'examples').mkdir()
        self.catalog = json.loads((PROJECT / 'examples/tools.json').read_text())
        self.write('examples/tools.json', self.catalog, project=True)
        self.write('configs/tools.json', self.catalog)
        schema = json.loads((PROJECT / 'tests/fixtures/incident.schema.json').read_text())
        self.write('configs/incident.schema.json', schema)
        self.families, self.audit, self.splits = [], [], {s: [] for s in ('train', 'validation', 'test')}
        assignments = {}
        for tool_index, entry in enumerate(self.catalog):
            tool = entry['function']['name']
            for index in range(20):
                fid = f'FAM-{tool_index * 20 + index + 1:03d}'
                split = 'train' if index < 14 else 'validation' if index < 17 else 'test'
                assignments[fid] = split
                family = dict(family_id=fid, preferred_tool=tool,
                              primary_missing_information='Synthetic question unresolved',
                              selection_rationale='Synthetic rationale',
                              alternatives={e['function']['name']: 'Synthetic alternative' for e in self.catalog
                                            if e['function']['name'] != tool},
                              variation_parameters=[{} for _ in range(5)])
                self.families.append(family)
                for variant in range(5):
                    iid = f'INC-{len(self.audit) + 1:03d}'
                    incident = dict(incident_id=iid, name='Synthetic fixture', description='Fixture evidence',
                                    hostname='FIXTURE-HOST', severity='low', process_id=1234,
                                    facts=['Observed fixture A.', 'Observed fixture B.', 'Synthetic question unresolved.'],
                                    observed_at='2026-01-01T00:00:00Z', executable='fixture.exe')
                    key = 'process_id' if tool_index < 3 else 'hostname'
                    self.splits[split].append(dict(incident=incident,
                        available_tools=[e['function']['name'] for e in self.catalog],
                        expected_tool_call=dict(tool=tool, arguments={key: incident[key]})))
                    self.audit.append(dict(incident_id=iid, family_id=fid, split=split,
                        expected_tool=tool, variation_index=variant,
                        investigative_question=family['primary_missing_information'],
                        preferred_because=family['selection_rationale'], alternatives=family['alternatives']))
        self.write('scenarios/scenario_families.json', self.families)
        self.write('data/split_manifest.json', dict(seed=731029, family_to_split=assignments,
            scenario_sha256=hashlib.sha256((self.root / 'scenarios/scenario_families.json').read_bytes()).hexdigest()))
        self.write('data/label_rationales.jsonl', self.audit)
        for split, records in self.splits.items():
            self.write(f'data/{split}.jsonl', records)

    def write(self, path, value, project=False):
        target = (self.project if project else self.root) / path
        content = ''.join(json.dumps(row) + '\n' for row in value) if path.endswith('.jsonl') else json.dumps(value)
        target.write_text(content, encoding='utf-8')

    def test_valid_frozen_corpus_produces_reproducible_read_only_audit(self):
        before = {p: p.read_bytes() for p in self.project.rglob('*') if p.is_file()}
        report = audit_dataset(self.project, 'frozen')
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['counts']['incidents'], 500)
        self.assertEqual(report['counts']['families'], 100)
        self.assertEqual(report['counts']['splits'], {'train': 350, 'validation': 75, 'test': 75})
        self.assertEqual(report['counts']['cross_split_families'], 0)
        self.assertEqual(report, audit_dataset(self.project, 'frozen'))
        self.assertEqual(before, {p: p.read_bytes() for p in self.project.rglob('*') if p.is_file()})

    def test_preview_and_incorrect_counts_are_rejected(self):
        self.write('data/train.jsonl', self.splits['train'][:5])
        with self.assertRaisesRegex(ValueError, 'train.*350'):
            audit_dataset(self.project, 'frozen')

    def test_missing_corrupt_and_blank_assets_fail_with_source_context(self):
        path = self.root / 'data/train.jsonl'
        for content in (None, '{broken}\n', '\n'):
            with self.subTest(content=content):
                if content is None:
                    path.unlink()
                else:
                    path.write_text(content)
                with self.assertRaisesRegex(ValueError, 'data[/\\\\]train.jsonl'):
                    audit_dataset(self.project, 'frozen')

    def test_catalog_drift_and_missing_catalog_are_rejected(self):
        self.catalog[0]['function']['description'] = 'Drifted definition'
        self.write('configs/tools.json', self.catalog)
        with self.assertRaisesRegex(ValueError, 'catalog.*mismatch'):
            audit_dataset(self.project, 'frozen')
        (self.root / 'configs/tools.json').unlink()
        with self.assertRaisesRegex(ValueError, 'tools.json'):
            audit_dataset(self.project, 'frozen')

    def test_family_overlap_and_missing_membership_fail(self):
        train, validation = self.splits['train'], self.splits['validation']
        train[0], validation[0] = validation[0], train[0]
        self.write('data/train.jsonl', train)
        self.write('data/validation.jsonl', validation)
        with self.assertRaisesRegex(ValueError, 'split|overlap'):
            audit_dataset(self.project, 'frozen')
        train[0], validation[0] = validation[0], train[0]
        self.write('data/train.jsonl', train)
        self.write('data/validation.jsonl', validation)
        self.write('data/label_rationales.jsonl', self.audit[1:])
        with self.assertRaisesRegex(ValueError, 'membership'):
            audit_dataset(self.project, 'frozen')

    def test_duplicate_incidents_and_wrong_family_variations_fail(self):
        self.splits['train'][1] = deepcopy(self.splits['train'][0])
        self.write('data/train.jsonl', self.splits['train'])
        with self.assertRaisesRegex(ValueError, 'unique|membership'):
            audit_dataset(self.project, 'frozen')
        self.splits['train'][1]['incident']['incident_id'] = 'INC-002'
        self.write('data/train.jsonl', self.splits['train'])
        self.audit[1]['variation_index'] = 0
        self.write('data/label_rationales.jsonl', self.audit)
        with self.assertRaisesRegex(ValueError, 'variation'):
            audit_dataset(self.project, 'frozen')

    def test_schema_and_reference_argument_failures_are_explicit(self):
        row = self.splits['train'][0]
        original = deepcopy(row)
        cases = [({'process_id': True}, 'arguments'), ({'process_id': '1234'}, 'arguments'),
                 ({'process_id': 9999}, 'arguments'), ({'process_id': 1234, 'extra': 1}, 'arguments')]
        for arguments, message in cases:
            with self.subTest(arguments=arguments):
                row['expected_tool_call']['arguments'] = arguments
                self.write('data/train.jsonl', self.splits['train'])
                with self.assertRaisesRegex(ValueError, message):
                    audit_dataset(self.project, 'frozen')
        self.splits['train'][0] = original
        original['incident']['process_id'] = False
        self.write('data/train.jsonl', self.splits['train'])
        with self.assertRaisesRegex(ValueError, 'schema'):
            audit_dataset(self.project, 'frozen')

    def test_inconsistent_label_metadata_and_family_source_are_rejected(self):
        self.audit[0]['expected_tool'] = 'get_windows_events'
        self.write('data/label_rationales.jsonl', self.audit)
        with self.assertRaisesRegex(ValueError, 'label'):
            audit_dataset(self.project, 'frozen')
        self.audit[0]['expected_tool'] = 'get_process_tree'
        self.audit[0]['preferred_because'] = 'Changed justification'
        self.write('data/label_rationales.jsonl', self.audit)
        with self.assertRaisesRegex(ValueError, 'metadata|rationale'):
            audit_dataset(self.project, 'frozen')
        self.audit[0]['preferred_because'] = 'Synthetic rationale'
        self.write('data/label_rationales.jsonl', self.audit)
        self.families[0]['selection_rationale'] = 'Drifted source'
        self.write('scenarios/scenario_families.json', self.families)
        with self.assertRaisesRegex(ValueError, 'scenario.*hash'):
            audit_dataset(self.project, 'frozen')

    def test_audit_reports_hashes_distribution_and_validation_status(self):
        report = audit_dataset(self.project, 'frozen')
        self.assertEqual(report['counts']['per_tool']['get_process_tree'], 100)
        self.assertEqual(report['counts']['split_tools']['validation']['get_windows_events'], 15)
        self.assertEqual(report['counts']['split_families'], {'train': 70, 'validation': 15, 'test': 15})
        self.assertEqual(report['validation'], {'schema': 'passed', 'label_metadata': 'passed',
                                               'semantic_correctness': 'not_established'})
        source = self.root / 'data/train.jsonl'
        self.assertEqual(report['source_sha256']['data/train.jsonl'], hashlib.sha256(source.read_bytes()).hexdigest())
        old_membership = report['membership_sha256']
        self.splits['train'][0]['incident']['description'] = 'Changed evidence'
        self.write('data/train.jsonl', self.splits['train'])
        changed = audit_dataset(self.project, 'frozen')
        self.assertNotEqual(changed['source_sha256'], report['source_sha256'])
        self.assertEqual(changed['membership_sha256'], old_membership)

    def test_skewed_tool_counts_fail_even_with_consistent_labels(self):
        family = self.families[0]
        family['preferred_tool'] = 'get_process_details'
        family['alternatives'] = {e['function']['name']: 'Synthetic alternative' for e in self.catalog
                                  if e['function']['name'] != 'get_process_details'}
        for r in self.splits['train'][:5]:
            r['expected_tool_call']['tool'] = 'get_process_details'
        for a in self.audit[:5]:
            a['expected_tool'] = 'get_process_details'
            a['alternatives'] = family['alternatives']
        self.write('data/train.jsonl', self.splits['train'])
        self.write('data/label_rationales.jsonl', self.audit)
        self.write('scenarios/scenario_families.json', self.families)
        manifest = json.loads((self.root / 'data/split_manifest.json').read_text())
        manifest['scenario_sha256'] = hashlib.sha256((self.root / 'scenarios/scenario_families.json').read_bytes()).hexdigest()
        self.write('data/split_manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'tool.*count|distribution'):
            audit_dataset(self.project, 'frozen')

    def test_model_input_is_allowlisted_and_independent_of_targets_and_metadata(self):
        from huntlora.corpus import build_model_input
        record = deepcopy(self.splits['train'][0])
        visible = build_model_input(record, self.catalog)
        self.assertEqual(visible, {'incident': record['incident'], 'tools': self.catalog})
        for key in ('expected_tool_call', 'rationale', 'family_id', 'split', 'evaluation'):
            record[key] = {'FORBIDDEN_SENTINEL': key}
            record['incident'][key] = {'FORBIDDEN_SENTINEL': key}
        record['available_tools'].reverse()
        changed = build_model_input(record, self.catalog)
        self.assertEqual(changed, visible)
        self.assertNotIn('FORBIDDEN_SENTINEL', json.dumps(changed))
        self.assertEqual(self.splits['train'][0]['expected_tool_call'],
                         {'tool': 'get_process_tree', 'arguments': {'process_id': 1234}})
        changed['incident']['facts'].append('Mutated output')
        changed['tools'][0]['function']['description'] = 'Mutated output'
        self.assertEqual(build_model_input(record, self.catalog), visible)

    def test_input_resolves_only_available_tools_and_rejects_unknown_references(self):
        from huntlora.corpus import build_model_input
        record = deepcopy(self.splits['train'][0])
        record['available_tools'] = ['get_windows_events', 'get_process_details']
        self.assertEqual(build_model_input(record, self.catalog)['tools'], [self.catalog[1], self.catalog[3]])
        for names in (['unknown_tool'], ['get_process_tree', 'get_process_tree'], [], 'get_process_tree'):
            with self.subTest(names=names):
                record['available_tools'] = names
                with self.assertRaisesRegex(ValueError, 'available|unknown'):
                    build_model_input(record, self.catalog)

    def test_input_rejects_nested_metadata_in_allowlisted_value_positions(self):
        from huntlora.corpus import build_model_input
        record = deepcopy(self.splits['train'][0])
        for key, value in (('description', {'rationale': 'SECRET'}), ('facts', [{'split': 'SECRET'}])):
            with self.subTest(key=key):
                changed = deepcopy(record)
                changed['incident'][key] = value
                with self.assertRaisesRegex(ValueError, 'incident'):
                    build_model_input(changed, self.catalog)

    def test_audit_rejects_unknown_available_tool_and_malformed_metadata(self):
        self.splits['train'][0]['available_tools'][1] = 'unknown_tool'
        self.write('data/train.jsonl', self.splits['train'])
        with self.assertRaisesRegex(ValueError, 'available|unknown'):
            audit_dataset(self.project, 'frozen')
        self.splits['train'][0]['available_tools'][1] = 'get_process_details'
        self.write('data/train.jsonl', self.splits['train'])
        self.write('data/label_rationales.jsonl', [None])
        with self.assertRaisesRegex(ValueError, 'metadata|membership'):
            audit_dataset(self.project, 'frozen')

    def test_cli_audits_and_inspects_only_permitted_input_and_fails_closed(self):
        command = [sys.executable, '-m', 'huntlora', '--project-root', str(self.project), '--dataset', 'frozen']
        result = subprocess.run(command + ['audit'], capture_output=True, text=True, cwd=PROJECT)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['counts']['incidents'], 500)
        result = subprocess.run(command + ['inspect', '--split', 'train', '--incident-id', 'INC-001'],
                                capture_output=True, text=True, cwd=PROJECT)
        self.assertEqual(result.returncode, 0, result.stderr)
        visible = json.loads(result.stdout)
        self.assertEqual(set(visible), {'incident', 'tools'})
        self.assertNotIn('expected_tool_call', result.stdout)
        (self.root / 'data/test.jsonl').unlink()
        result = subprocess.run(command + ['inspect', '--split', 'train', '--incident-id', 'INC-001'],
                                capture_output=True, text=True, cwd=PROJECT)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, '')
        self.assertIn('test.jsonl', result.stderr)

    def test_all_required_assets_and_authoritative_family_coverage_are_checked(self):
        paths = ['configs/tools.json', 'configs/incident.schema.json', 'scenarios/scenario_families.json',
                 'data/label_rationales.jsonl', 'data/split_manifest.json', 'data/validation.jsonl', 'data/test.jsonl']
        for name in paths:
            with self.subTest(missing=name):
                path = self.root / name
                original = path.read_bytes()
                path.unlink()
                with self.assertRaises(ValueError):
                    audit_dataset(self.project, 'frozen')
                path.write_bytes(original)
        manifest = json.loads((self.root / 'data/split_manifest.json').read_text())
        manifest['family_to_split']['EXTRA-FAMILY'] = 'train'
        self.write('data/split_manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'family|families'):
            audit_dataset(self.project, 'frozen')
        manifest['family_to_split'].pop('EXTRA-FAMILY')
        self.write('data/split_manifest.json', manifest)
        self.families.append(deepcopy(self.families[0]))
        self.write('scenarios/scenario_families.json', self.families)
        manifest['scenario_sha256'] = hashlib.sha256((self.root / 'scenarios/scenario_families.json').read_bytes()).hexdigest()
        self.write('data/split_manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'families|family'):
            audit_dataset(self.project, 'frozen')

    def test_incident_changes_affect_input_and_unavailable_reference_fails_audit(self):
        from huntlora.corpus import build_model_input
        row = self.splits['train'][0]
        before = build_model_input(row, self.catalog)
        row['incident']['facts'].append('Additional observed evidence.')
        self.assertNotEqual(build_model_input(row, self.catalog), before)
        row['expected_tool_call']['tool'] = 'unknown_tool'
        self.write('data/train.jsonl', self.splits['train'])
        with self.assertRaisesRegex(ValueError, 'unavailable|unknown'):
            audit_dataset(self.project, 'frozen')

    def test_incomplete_family_audit_metadata_is_not_reported_as_valid(self):
        family = self.families[0]
        family['alternatives'] = {'get_process_details': 'Only one alternative'}
        for rationale in self.audit[:5]:
            rationale['alternatives'] = family['alternatives']
        self.write('scenarios/scenario_families.json', self.families)
        self.write('data/label_rationales.jsonl', self.audit)
        manifest = json.loads((self.root / 'data/split_manifest.json').read_text())
        manifest['scenario_sha256'] = hashlib.sha256((self.root / 'scenarios/scenario_families.json').read_bytes()).hexdigest()
        self.write('data/split_manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'alternative|metadata'):
            audit_dataset(self.project, 'frozen')

    def test_reference_pid_requires_integer_type_without_float_coercion(self):
        self.splits['train'][0]['expected_tool_call']['arguments']['process_id'] = 1234.0
        self.write('data/train.jsonl', self.splits['train'])
        with self.assertRaisesRegex(ValueError, 'arguments'):
            audit_dataset(self.project, 'frozen')

    def test_catalog_comparison_distinguishes_boolean_from_numeric_schema_values(self):
        self.catalog[0]['function']['parameters']['properties']['process_id']['minimum'] = True
        self.write('configs/tools.json', self.catalog)
        with self.assertRaisesRegex(ValueError, 'catalog.*mismatch'):
            audit_dataset(self.project, 'frozen')

    def test_missing_datetime_validation_dependency_fails_explicitly(self):
        # Fault injection at the external dependency boundary in a fresh process.
        script = '''
import importlib.abc
import sys
class MissingDatetimeDependency(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == 'rfc3339_validator':
            raise ImportError('simulated unavailable dependency')
sys.meta_path.insert(0, MissingDatetimeDependency())
from huntlora.corpus import audit_dataset
try:
    audit_dataset(sys.argv[1], 'frozen')
except ValueError as exc:
    print(exc)
    sys.exit(1)
'''
        result = subprocess.run([sys.executable, '-c', script, str(self.project)],
                                capture_output=True, text=True, cwd=PROJECT)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('date-time validation unavailable', result.stdout)


if __name__ == '__main__':
    unittest.main()

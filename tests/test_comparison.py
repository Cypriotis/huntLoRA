"""Controlled comparisons through the public saved-run reporting boundary."""
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys

from huntlora.dry_run import ControlledSource, run_evaluation
from test_dry_run import TokenizerContract
from test_native import synthetic_record

PROJECT = Path(__file__).resolve().parents[1]
GOOD = '<start_function_call>call:get_process_tree{process_id:4520}<end_function_call>'
WRONG = '<start_function_call>call:get_process_details{process_id:4520}<end_function_call>'


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.catalog = PROJECT / 'examples/tools.json'
        self.records = []
        self.families = []
        for i in range(10):
            row = synthetic_record()
            row['incident']['incident_id'] = f'FIX-{i:03d}'
            self.records.append(row)
            self.families.append(dict(incident_id=f'FIX-{i:03d}', family_id=f'F-{i // 5}', split='validation'))
        self.records_path = self.root / 'records.jsonl'
        self.families_path = self.root / 'families.jsonl'
        for path, rows in ((self.records_path, self.records), (self.families_path, self.families)):
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')

    def runs(self, baseline, tuned):
        catalog = json.loads(self.catalog.read_text())
        for name, responses in (('base', baseline), ('tuned', tuned)):
            run_evaluation(self.records, catalog, TokenizerContract(),
                ControlledSource(responses, TokenizerContract()), self.root / name,
                provenance={'split': 'validation', 'fixture': True}, max_input_tokens=10000)

    def compare(self, **kwargs):
        from huntlora.comparison import compare_runs
        return compare_runs(self.root / 'base', self.root / 'tuned',
            records_path=self.records_path, family_metadata_path=self.families_path,
            catalog_path=self.catalog, output_dir=self.root / 'comparison', **kwargs)

    def test_paired_counts_recomputed_from_raw_records_and_all_artifacts_written(self):
        self.runs([GOOD, GOOD, WRONG, WRONG, 'missing'] * 2,
                  [GOOD, WRONG, GOOD, WRONG, GOOD] * 2)
        result = self.compare()
        self.assertEqual(result['paired_counts'], dict(both_correct=2, both_wrong=2, corrected=4, regressed=2))
        self.assertEqual(result['baseline']['counts']['complete_call_match'], 4)
        self.assertEqual(result['finetuned']['counts']['complete_call_match'], 6)
        self.assertEqual(result['differences_pp']['complete_call_accuracy'], 20)
        self.assertEqual(result['net_improvement'], 2)
        self.assertEqual(result['total_incidents'], 10)
        self.assertEqual(result['baseline']['counts']['argument_exact_match'], 8)
        output = self.root / 'comparison'
        self.assertEqual({p.name for p in output.iterdir()},
                         {'comparison.json', 'comparison.md', 'paired_outcomes.jsonl', 'uncertainty.json'})
        paired = [json.loads(line) for line in (output / 'paired_outcomes.jsonl').read_text().splitlines()]
        self.assertEqual(len(paired), 10)
        self.assertEqual(paired[1]['incident_id'], 'FIX-001')
        self.assertEqual(paired[1]['category'], 'regressed')
        self.assertEqual(paired[1]['baseline']['raw_text'], GOOD)
        self.assertEqual(paired[1]['finetuned']['raw_text'], WRONG)

    def test_rejects_missing_duplicate_reordered_and_incomplete_records_before_writing(self):
        self.runs([GOOD] * 10, [GOOD] * 10)
        path = self.root / 'tuned/predictions.jsonl'
        original = path.read_text()
        lines = original.splitlines()
        cases = [lines[:-1], lines + lines[:1], list(reversed(lines))]
        for changed in cases:
            with self.subTest(changed=len(changed)):
                path.write_text('\n'.join(changed) + '\n')
                with self.assertRaisesRegex(ValueError, 'coverage|duplicate|order'):
                    self.compare()
                self.assertFalse((self.root / 'comparison').exists())
        path.write_text(original)
        manifest = self.root / 'tuned/run.json'
        run = json.loads(manifest.read_text())
        run['status'] = 'failed'
        manifest.write_text(json.dumps(run))
        with self.assertRaisesRegex(ValueError, 'completed'):
            self.compare()

    def test_incompatible_provenance_and_altered_predictions_fail_closed(self):
        self.runs([GOOD] * 10, [GOOD] * 10)
        manifest = self.root / 'tuned/run.json'
        predictions = self.root / 'tuned/predictions.jsonl'
        original_run, original_predictions = manifest.read_text(), predictions.read_text()
        changes = [('configuration', 'template_sha256', 'changed'),
                   ('configuration', 'tokenizer_revision', 'changed'),
                   ('provenance', 'split', 'test')]
        for section, key, value in changes:
            run = json.loads(original_run)
            run[section][key] = value
            manifest.write_text(json.dumps(run))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'configuration|provenance|incompatible'):
                self.compare()
        manifest.write_text(original_run)
        for key, value in [('expected_tool_call', {'tool': 'get_process_tree', 'arguments': {'process_id': 99}}),
                           ('prompt_sha256', 'changed'), ('manually_repaired', True), ('configuration_id', 'changed')]:
            rows = [json.loads(line) for line in original_predictions.splitlines()]
            rows[0][key] = value
            predictions.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'label|prompt|repair|configuration'):
                self.compare()
        self.assertFalse((self.root / 'comparison').exists())

    def test_uncertainty_uses_exact_discordance_and_whole_families_reproducibly(self):
        # First family: five corrections; second family: five regressions.
        # Whole-family samples have effects -100, 0, +100 pp; individual
        # resampling would yield a narrower interval. Exact binomial p = 1.
        self.runs([WRONG] * 5 + [GOOD] * 5, [GOOD] * 5 + [WRONG] * 5)
        self.compare()
        uncertainty = json.loads((self.root / 'comparison/uncertainty.json').read_text())
        self.assertEqual(uncertainty['mcnemar']['p_value'], 1.0)
        self.assertEqual(uncertainty['mcnemar']['corrected'], 5)
        self.assertEqual(uncertainty['mcnemar']['regressed'], 5)
        self.assertEqual(uncertainty['confidence_interval_pp'], [-100.0, 100.0])
        self.assertEqual(uncertainty['family_count'], 2)
        self.assertEqual(uncertainty['replicates'], 10000)
        from huntlora.comparison import compare_runs
        compare_runs(self.root / 'base', self.root / 'tuned', records_path=self.records_path,
            family_metadata_path=self.families_path, catalog_path=self.catalog, output_dir=self.root / 'repeat')
        for name in ('comparison.json', 'comparison.md', 'uncertainty.json', 'paired_outcomes.jsonl'):
            self.assertEqual((self.root / 'comparison' / name).read_bytes(), (self.root / 'repeat' / name).read_bytes())

    def test_report_reproduces_counts_diagnostics_and_observed_examples(self):
        bad_argument = GOOD.replace('4520', '99')
        invalid = GOOD.replace('4520', '<escape>4520<escape>')
        multiple = GOOD + GOOD
        self.runs([WRONG, bad_argument, GOOD, 'missing', invalid] * 2,
                  [GOOD, GOOD, WRONG, 'missing', multiple] * 2)
        result = self.compare()
        report = (self.root / 'comparison/comparison.md').read_text()
        self.assertIn('Controlled fixture', report)
        self.assertIn('Complete-call (primary) | 2/10 (20.00%) | 4/10 (40.00%) | +20.00', report)
        self.assertIn('Corrected tool choice: FIX-000', report)
        self.assertIn('Corrected arguments: FIX-001', report)
        self.assertIn('Regression: FIX-002', report)
        self.assertIn('Both wrong: FIX-003', report)
        self.assertIn('INC-249', report)
        self.assertIn('No examples observed', report)
        self.assertEqual(result['error_flags']['baseline']['wrong_arguments'], 4)
        self.assertEqual(result['error_flags']['finetuned']['multiple_calls'], 2)
        self.assertEqual(result['error_flags']['baseline']['missing_call'], 2)

    def test_public_cli_writes_fixture_report_without_loading_a_model(self):
        self.runs([GOOD] * 10, ['missing'] * 10)
        project = self.root / 'project'
        project.mkdir()
        result = subprocess.run([sys.executable, '-m', 'huntlora', '--project-root', str(project),
            'compare', '--baseline', str(self.root / 'base'), '--finetuned', str(self.root / 'tuned'),
            '--records', str(self.records_path), '--families', str(self.families_path),
            '--catalog', str(self.catalog), '--output', 'artifacts/comparison'],
            cwd=PROJECT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((project / 'artifacts/comparison/comparison.json').read_text())
        self.assertEqual(report['differences_pp']['complete_call_accuracy'], -100)
        self.assertEqual(report['paired_counts']['regressed'], 10)

    def test_reference_effects_and_exact_binomial_cases_include_zero_discordance(self):
        root = self.root
        # Two-sided binomial tails, worked independently: 2/1024 and
        # 2*(1+10+45)/1024 = 0.109375 for 10:0 and 8:2 discordance.
        cases = [([GOOD] * 10, [GOOD] * 10, 10, 10, 0, 1.0),
                 ([WRONG] * 10, [WRONG] * 10, 0, 0, 0, 1.0),
                 ([WRONG] * 10, [GOOD] * 10, 0, 10, 100, 0.001953125),
                 ([GOOD] * 10, [WRONG] * 10, 10, 0, -100, 0.001953125),
                 ([WRONG] * 8 + [GOOD] * 2, [GOOD] * 8 + [WRONG] * 2, 2, 8, 60, 0.109375)]
        for index, (base, tuned, b_correct, t_correct, delta, p) in enumerate(cases):
            with self.subTest(case=index):
                self.root = root / str(index)
                self.runs(base, tuned)
                result = self.compare()
                uncertainty = json.loads((self.root / 'comparison/uncertainty.json').read_text())
                self.assertEqual(result['baseline']['counts']['complete_call_match'], b_correct)
                self.assertEqual(result['finetuned']['counts']['complete_call_match'], t_correct)
                self.assertEqual(result['differences_pp']['complete_call_accuracy'], delta)
                self.assertEqual(uncertainty['mcnemar']['p_value'], p)
                self.assertEqual(sum(result['paired_counts'].values()), 10)
                self.assertEqual(result['paired_counts']['corrected'] - result['paired_counts']['regressed'], t_correct - b_correct)
                self.assertEqual(result['differences_pp']['complete_call_accuracy'],
                                 100 * (result['paired_counts']['corrected'] - result['paired_counts']['regressed']) / 10)

    def test_missing_duplicate_and_partial_family_metadata_are_rejected(self):
        self.runs([GOOD] * 10, [GOOD] * 10)
        cases = [self.families[:-1], self.families + self.families[:1],
                 [{**row, 'family_id': 'extra'} if i == 0 else row for i, row in enumerate(self.families)]]
        for rows in cases:
            self.families_path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            with self.subTest(rows=len(rows)), self.assertRaisesRegex(ValueError, 'family'):
                self.compare()
        self.assertFalse((self.root / 'comparison').exists())

    def test_saved_scores_are_not_trusted_and_malformed_responses_keep_denominators(self):
        self.runs([GOOD] * 10, ['missing', GOOD + GOOD, GOOD.replace('get_process_tree', 'unsupported'),
                              GOOD[:-19], GOOD.replace('4520', '<escape>4520<escape>')] * 2)
        path = self.root / 'tuned/predictions.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row.update(complete_call_match=True, schema_valid=True, tool_choice_match=True, argument_exact_match=True)
        rows[3].update(truncated=True, generation_complete=False)
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        result = self.compare()
        self.assertEqual(result['finetuned']['counts']['complete_call_match'], 0)
        self.assertEqual(result['finetuned']['counts']['tool_choice_match'], 2)
        self.assertEqual(result['finetuned']['counts']['argument_exact_match'], 2)
        self.assertEqual(result['finetuned']['denominator'], 10)
        self.assertEqual(result['error_flags']['finetuned']['output_truncation'], 1)

    def test_corrupt_artifact_shapes_fail_with_a_clear_workflow_error(self):
        self.runs([GOOD] * 10, [GOOD] * 10)
        (self.root / 'tuned/run.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'invalid comparison artifact'):
            self.compare()

    def test_model_manifest_contract_checks_decoding_adapter_and_latency_conditions(self):
        # Simulated external model manifests over controlled outputs, never model results.
        self.runs([GOOD] * 10, [GOOD] * 10)
        (self.root / 'data').mkdir()
        (self.root / 'data/train.jsonl').write_bytes(b'')
        (self.root / 'data/validation.jsonl').write_bytes(self.records_path.read_bytes())
        from huntlora.dry_run import _identity
        import hashlib
        hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
                  [('data/validation.jsonl', self.records_path), ('data/label_rationales.jsonl', self.families_path)]}
        for name, kind, arm in [('base', 'pretrained_model', 'base'), ('tuned', 'adapter_model', 'adapter')]:
            path = self.root / name / 'run.json'
            run = json.loads(path.read_text())
            source = dict(actual_model_inference=True, model_arm=arm, adapter_sha256='a' * 64 if arm == 'adapter' else None,
                generation_config={'do_sample': False, 'max_new_tokens': 128}, seed=0, use_model_defaults=False,
                attention_implementation='eager', dtype='bfloat16', device='cuda:0', device_name='fixture GPU',
                device_memory_bytes=1, cuda_version='fixture', python='fixture', platform='fixture', timing='fixture generate',
                packages={p: 'fixture' for p in ('transformers', 'tokenizers', 'torch', 'jinja2', 'jsonschema')})
            provenance = dict(split='validation', audit={'source_sha256': hashes})
            run.update(source_kind=kind, source=source, provenance=provenance)
            run['configuration'].update(source_kind=kind, source=source, provenance=provenance)
            run['configuration_id'] = _identity(run['configuration'])
            path.write_text(json.dumps(run))
            predictions = self.root / name / 'predictions.jsonl'
            rows = [json.loads(line) for line in predictions.read_text().splitlines()]
            for row in rows:
                row['configuration_id'] = run['configuration_id']
            predictions.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        path = self.root / 'tuned/run.json'
        original = path.read_text()
        for key, value in [('adapter_sha256', None), ('seed', 99), ('dtype', 'float32')]:
            run = json.loads(original)
            run['source'][key] = value
            run['configuration']['source'][key] = value
            run['configuration_id'] = _identity(run['configuration'])
            path.write_text(json.dumps(run))
            predictions = self.root / 'tuned/predictions.jsonl'
            rows = [json.loads(line) for line in predictions.read_text().splitlines()]
            for row in rows:
                row['configuration_id'] = run['configuration_id']
            predictions.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'adapter|decoding'):
                self.compare(dataset_root=self.root)
        run = json.loads(original)
        run['source']['device_name'] = 'different fixture GPU'
        run['configuration']['source']['device_name'] = 'different fixture GPU'
        run['configuration_id'] = _identity(run['configuration'])
        path.write_text(json.dumps(run))
        for row in rows:
            row['configuration_id'] = run['configuration_id']
        predictions.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        result = self.compare(dataset_root=self.root)
        self.assertFalse(result['latency']['controlled_comparison'])
        self.assertEqual(result['total_incidents'], 10)

    def test_truncation_does_not_hide_independent_call_failures_or_invent_wrong_tools(self):
        invalid = GOOD.replace('4520', '<escape>4520<escape>')
        unknown = GOOD.replace('get_process_tree', 'unsupported')
        self.runs([GOOD] * 10, [invalid, unknown, GOOD, GOOD, GOOD] * 2)
        path = self.root / 'tuned/predictions.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row.update(truncated=True, generation_complete=False)
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        result = self.compare()
        flags = result['error_flags']['finetuned']
        self.assertEqual(flags['output_truncation'], 10)
        self.assertEqual(flags['schema_violation'], 2)
        self.assertEqual(flags['unsupported_tool'], 2)
        self.assertEqual(flags['wrong_tool'], 2)

    def test_generation_implementation_changes_reject_even_with_consistent_manifest_checksums(self):
        self.runs([GOOD] * 10, [GOOD] * 10)
        from huntlora.dry_run import _identity
        path = self.root / 'tuned/run.json'
        original = path.read_text()
        predictions = self.root / 'tuned/predictions.jsonl'
        rows = [json.loads(line) for line in predictions.read_text().splitlines()]
        for name in ('runtime.py', 'experiment.py'):
            run = json.loads(original)
            run['configuration']['implementation_sha256'][name] = 'changed'
            run['configuration_id'] = _identity(run['configuration'])
            path.write_text(json.dumps(run))
            for row in rows:
                row['configuration_id'] = run['configuration_id']
            predictions.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'implementation'):
                self.compare()

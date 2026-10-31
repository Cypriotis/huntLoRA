"""Public evaluation and reporting contracts using synthetic fixtures only."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
import importlib.util
import test_corpus

from test_native import synthetic_record
from test_dry_run import TokenizerContract


PROJECT = Path(__file__).resolve().parents[1]
TOOLS = ['get_process_tree', 'get_process_details', 'get_network_connections',
         'get_windows_events', 'get_persistence_entries']


def prediction(iid, expected, actual, *, tool=True, argument=True, valid=True, complete=True, latency=1.0, error=None):
    return dict(incident_id=iid, expected_tool_call={'tool': expected, 'arguments': {'process_id': 4520}},
        call=None if actual is None else {'tool': actual, 'arguments': {'process_id': 4520}},
        parsing_success=actual is not None, tool_choice_match=tool, argument_exact_match=argument,
        schema_valid=valid, complete_call_match=complete, latency_seconds=latency, error=error,
        parse_error=error if actual is None else None)


class MetricTests(unittest.TestCase):
    def test_all_records_contribute_to_independent_counts_rates_and_percentages(self):
        from huntlora.metrics import aggregate_metrics
        rows = [prediction('A', TOOLS[0], TOOLS[0]),
                prediction('B', TOOLS[0], TOOLS[1], tool=False, complete=False)]
        result = aggregate_metrics(rows, TOOLS)
        self.assertEqual(result['denominator'], 2)
        self.assertEqual(result['counts'], {'records': 2, 'tool_choice_match': 1,
            'argument_exact_match': 2, 'schema_valid': 2, 'complete_call_match': 1})
        self.assertEqual(result['rates']['complete_call_accuracy'], 0.5)
        self.assertEqual(result['percentages']['complete_call_accuracy'], 50.0)
        self.assertEqual(result['rates']['argument_exact_accuracy'], 1.0)

    def test_per_tool_counts_and_confusion_matrix_reconcile_including_invalid_outputs(self):
        from huntlora.metrics import aggregate_metrics
        rows = [prediction('A', TOOLS[0], TOOLS[0]),
                prediction('B', TOOLS[0], TOOLS[1], tool=False, complete=False),
                prediction('C', TOOLS[1], None, tool=False, argument=False, valid=False,
                           complete=False, error='multiple_calls')]
        result = aggregate_metrics(rows, TOOLS)
        self.assertEqual(result['per_tool'][TOOLS[0]]['denominator'], 2)
        self.assertEqual(result['per_tool'][TOOLS[0]]['percentages']['complete_call_accuracy'], 50.0)
        self.assertEqual(result['per_tool'][TOOLS[1]]['denominator'], 1)
        self.assertEqual(sum(r['denominator'] for r in result['per_tool'].values()), 3)
        self.assertEqual(result['confusion_matrix'][TOOLS[0]][TOOLS[0]], 1)
        self.assertEqual(result['confusion_matrix'][TOOLS[0]][TOOLS[1]], 1)
        self.assertEqual(result['confusion_matrix'][TOOLS[1]]['<invalid>'], 1)
        self.assertEqual(sum(sum(row.values()) for row in result['confusion_matrix'].values()), 3)

    def test_outcomes_are_mutually_exclusive_with_schema_and_parse_errors_preserved(self):
        from huntlora.metrics import aggregate_metrics
        rows = [prediction('A', TOOLS[0], TOOLS[1], tool=False, argument=False, complete=False),
                prediction('B', TOOLS[0], TOOLS[0], argument=False, complete=False),
                prediction('C', TOOLS[0], TOOLS[0], argument=False, valid=False, complete=False, error='schema_invalid'),
                prediction('D', TOOLS[0], None, tool=False, argument=False, valid=False, complete=False, error='no_call')]
        result = aggregate_metrics(rows, TOOLS)
        self.assertEqual(result['outcome_counts']['incorrect_tool'], 1)
        self.assertEqual(result['outcome_counts']['incorrect_arguments'], 1)
        self.assertEqual(result['outcome_counts']['schema_violation'], 1)
        self.assertEqual(result['outcome_counts']['missing_call'], 1)
        self.assertEqual(sum(result['outcome_counts'].values()), 4)
        self.assertEqual(result['outcome_percentages']['schema_violation'], 25.0)

    def test_latency_uses_median_and_declared_nearest_rank_p95_without_fabricating_fixture_times(self):
        from huntlora.metrics import aggregate_metrics
        rows = [prediction(str(i), TOOLS[0], TOOLS[0], latency=value) for i, value in enumerate([1, 2, 3, 9])]
        result = aggregate_metrics(rows, TOOLS)['latency_seconds']
        self.assertEqual(result, {'measured_records': 4, 'median': 2.5, 'p95': 9,
                                 'p95_method': 'nearest_rank_ceil_0.95_n'})
        rows[0]['latency_seconds'] = None
        fixture = aggregate_metrics(rows[:1], TOOLS)['latency_seconds']
        self.assertEqual(fixture['measured_records'], 0)
        self.assertIsNone(fixture['median'])
        self.assertIsNone(fixture['p95'])

    def test_empty_duplicate_unknown_expected_labels_and_invalid_latency_are_rejected(self):
        from huntlora.metrics import aggregate_metrics
        row = prediction('A', TOOLS[0], TOOLS[0])
        cases = [[], [row, deepcopy(row)], [prediction('B', 'unknown', TOOLS[0])],
                 [prediction('C', TOOLS[0], TOOLS[0], latency=-1)]]
        for rows in cases:
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    aggregate_metrics(rows, TOOLS)


class EvaluationRunnerTests(unittest.TestCase):
    def setUp(self):
        self.catalog = json.loads((PROJECT / 'examples/tools.json').read_text())
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / 'attempt'

    def test_shared_runner_orders_unique_incidents_and_retains_configuration_and_complete_artifacts(self):
        from huntlora.dry_run import ControlledSource, run_evaluation
        first, second = synthetic_record(), synthetic_record()
        first['incident']['incident_id'] = 'INC-002'
        second['incident']['incident_id'] = 'INC-001'
        source = ControlledSource(['no call', 'no call'], TokenizerContract())
        report = run_evaluation([first, second], self.catalog, TokenizerContract(), source, self.output,
                                provenance={'split': 'validation', 'fixture': True}, max_input_tokens=10000)
        self.assertEqual(report['selected_incident_ids'], ['INC-001', 'INC-002'])
        self.assertEqual(report['attempted_records'], 2)
        self.assertEqual(report['completed_records'], 2)
        self.assertTrue(report['started_at_utc'])
        self.assertTrue(report['completed_at_utc'])
        saved = [json.loads(line) for line in (self.output / 'predictions.jsonl').read_text().splitlines()]
        self.assertEqual([r['incident_id'] for r in saved], ['INC-001', 'INC-002'])
        self.assertEqual({r['configuration_id'] for r in saved}, {report['configuration_id']})
        self.assertTrue(all(r['catalog_sha256'] == report['configuration']['catalog_sha256'] for r in saved))
        self.assertTrue(all('expected_tool_call' not in r['prompt_text'] for r in saved))
        self.assertEqual(saved[0]['outcome'], 'missing_call')
        metrics = json.loads((self.output / 'metrics.json').read_text())
        self.assertEqual(metrics['denominator'], 2)
        self.assertIn('Complete-call', (self.output / 'report.md').read_text())

    def test_changed_configuration_stops_attempt_without_official_metrics(self):
        from huntlora.dry_run import ControlledSource, run_evaluation
        class ChangingExternalSource(ControlledSource):
            def predict(self, rendered):
                result = super().predict(rendered)
                self.metadata = {'generation': 'changed'}
                return result
        source = ChangingExternalSource(['no call'], TokenizerContract())
        with self.assertRaisesRegex(RuntimeError, 'configuration'):
            run_evaluation([synthetic_record()], self.catalog, TokenizerContract(), source,
                           self.output, provenance={}, max_input_tokens=10000)
        report = json.loads((self.output / 'run.json').read_text())
        self.assertEqual(report['status'], 'failed')
        self.assertFalse((self.output / 'metrics.json').exists())

    def test_template_change_invalidates_attempt_instead_of_mixing_prompts(self):
        from huntlora.dry_run import ControlledSource, run_evaluation
        tokenizer = TokenizerContract()
        class ChangingTemplateSource(ControlledSource):
            def predict(self, rendered):
                result = super().predict(rendered)
                self.tokenizer.chat_template = 'changed external template'
                return result
        first, second = synthetic_record(), synthetic_record()
        second['incident']['incident_id'] = 'INC-002'
        with self.assertRaisesRegex(RuntimeError, 'template'):
            run_evaluation([first, second], self.catalog, tokenizer,
                ChangingTemplateSource(['no call', 'no call'], tokenizer), self.output,
                provenance={}, max_input_tokens=10000)
        self.assertFalse((self.output / 'metrics.json').exists())

    def test_interruptions_keep_partial_results_and_restart_all_records_only_under_same_identity(self):
        from huntlora.dry_run import ControlledSource, run_evaluation
        class InterruptedExternalSource(ControlledSource):
            def predict(self, rendered):
                if self.position == 1:
                    raise KeyboardInterrupt('controlled interruption')
                return super().predict(rendered)
        first, second = synthetic_record(), synthetic_record()
        second['incident']['incident_id'] = 'INC-002'
        responses = ['no call', 'no call']
        with self.assertRaises(KeyboardInterrupt):
            run_evaluation([first, second], self.catalog, TokenizerContract(),
                InterruptedExternalSource(responses, TokenizerContract()), self.output,
                provenance={'split': 'validation'}, max_input_tokens=10000)
        failed = json.loads((self.output / 'run.json').read_text())
        self.assertEqual(failed['status'], 'failed')
        self.assertEqual(failed['attempted_records'], 2)
        self.assertEqual(failed['completed_records'], 1)
        self.assertFalse((self.output / 'metrics.json').exists())
        restarted = run_evaluation([first, second], self.catalog, TokenizerContract(),
            ControlledSource(responses, TokenizerContract()), self.output.parent / 'restart',
            provenance={'split': 'validation'}, max_input_tokens=10000, restart_from=self.output)
        self.assertEqual(restarted['completed_records'], 2)
        self.assertEqual(restarted['configuration_id'], failed['configuration_id'])
        with self.assertRaisesRegex(ValueError, 'restart'):
            run_evaluation([first, second], self.catalog, TokenizerContract(),
                ControlledSource(responses, TokenizerContract()), self.output.parent / 'incompatible',
                provenance={'split': 'validation'}, max_input_tokens=9000, restart_from=self.output)

    def test_full_75_record_fixture_is_processed_once_with_one_configuration_and_all_failures_counted(self):
        from huntlora.dry_run import ControlledSource, run_evaluation
        records = []
        for index in range(75):
            row = synthetic_record()
            row['incident']['incident_id'] = f'INC-{index + 1:03d}'
            tool = TOOLS[index // 15]
            key = 'process_id' if index < 45 else 'hostname'
            row['expected_tool_call'] = {'tool': tool, 'arguments': {key: row['incident'][key]}}
            records.append(row)
        raw = '<start_function_call>call:get_process_tree{process_id:4520}<end_function_call>'
        source = ControlledSource([raw] * 75, TokenizerContract())
        report = run_evaluation(list(reversed(records)), self.catalog, TokenizerContract(), source,
                               self.output, provenance={'fixture': True}, max_input_tokens=10000)
        self.assertEqual(source.position, 75)
        self.assertEqual(report['counts'], {'records': 75, 'tool_choice_match': 15,
            'argument_exact_match': 45, 'schema_valid': 75, 'complete_call_match': 15})
        saved = [json.loads(line) for line in (self.output / 'predictions.jsonl').read_text().splitlines()]
        self.assertEqual([r['incident_id'] for r in saved], [r['incident']['incident_id'] for r in records])
        self.assertEqual(len({r['configuration_id'] for r in saved}), 1)

    def test_validation_cli_fails_explicitly_on_missing_assets_and_never_creates_metrics(self):
        fixture = test_corpus.CorpusTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        output = fixture.project / 'artifacts/baseline/validation/blocked'
        result = subprocess.run([sys.executable, '-m', 'huntlora', '--project-root', str(fixture.project),
            '--dataset', 'frozen', 'validate', '--output', str(output), '--local-files-only'],
            capture_output=True, text=True, cwd=PROJECT)
        self.assertNotEqual(result.returncode, 0)
        manifest = json.loads((output / 'run.json').read_text())
        self.assertEqual(manifest['status'], 'blocked')
        self.assertEqual(manifest['split'], 'validation')
        self.assertFalse((output / 'metrics.json').exists())


class ModelLoadingTests(unittest.TestCase):
    def test_adapter_identity_must_match_pinned_base_before_loading_weights(self):
        from huntlora.runtime import load_model_source
        from huntlora.native import MODEL_ID, MODEL_REVISION
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'adapter_model.safetensors').write_bytes(b'external-asset-fixture')
            for model, revision in (('wrong/model', MODEL_REVISION), (MODEL_ID, 'wrong-revision')):
                with self.subTest(model=model, revision=revision):
                    (root / 'adapter_config.json').write_text(json.dumps(dict(base_model_name_or_path=model,
                        revision=revision, peft_type='LORA', task_type='CAUSAL_LM')))
                    with self.assertRaisesRegex(ValueError, 'adapter.*base'):
                        load_model_source(TokenizerContract(), root / 'missing-cache', device='cpu',
                                          local_files_only=True, adapter_path=root)

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('peft'),
                         'optional pinned inference/PEFT dependencies unavailable')
    def test_base_and_adapter_loading_share_the_same_greedy_prediction_path(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        import torch
        from transformers import GenerationConfig
        from huntlora.native import MODEL_ID, MODEL_REVISION, render_input
        from huntlora.runtime import load_model_source
        class ExternalTokenizer(TokenizerContract):
            pad_token_id, eos_token_id = 0, 62
        tokenizer = ExternalTokenizer()
        raw = '<start_function_call>call:get_process_tree{process_id:4520}<end_function_call><eos>'
        class ExternalTransformer:
            def __init__(self):
                self.generation_config = GenerationConfig(eos_token_id=62, do_sample=True)
                self.device = torch.device('cpu')
                self.dtype = torch.float32
                self.config = SimpleNamespace(max_position_embeddings=32768)
            def to(self, device):
                return self
            def eval(self):
                return self
            def generate(self, *, input_ids, attention_mask, generation_config, use_model_defaults, do_sample):
                if do_sample or use_model_defaults or generation_config.num_beams != 1:
                    raise RuntimeError('external model received nondeterministic settings')
                if not generation_config.disable_compile or generation_config.cache_implementation != 'dynamic':
                    raise RuntimeError('external model received incompatible cache settings')
                text = raw.replace('get_process_tree', 'get_process_details') if getattr(self, 'adapted', False) else raw
                return torch.cat([input_ids, torch.tensor([tokenizer.encode(text)])], dim=1)
        def external_adapter(model, path, *, is_trainable, autocast_adapter_dtype, local_files_only):
            if is_trainable or autocast_adapter_dtype or not local_files_only:
                raise RuntimeError('external adapter loader received changed inference conditions')
            model.adapted = True
            return model
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'adapter_config.json').write_text(json.dumps(dict(base_model_name_or_path=MODEL_ID,
                revision=MODEL_REVISION, peft_type='LORA', task_type='CAUSAL_LM')))
            (root / 'adapter_model.safetensors').write_bytes(b'external-asset-fixture')
            (root / 'base-snapshot').mkdir()
            with patch('huggingface_hub.snapshot_download', return_value=str(root / 'base-snapshot')), \
                 patch('transformers.AutoModelForCausalLM.from_pretrained', side_effect=lambda *a, **k: ExternalTransformer()), \
                 patch('peft.PeftModel.from_pretrained', side_effect=external_adapter):
                base = load_model_source(tokenizer, root, device='cpu', local_files_only=True)
                adapted = load_model_source(tokenizer, root, device='cpu', local_files_only=True, adapter_path=root)
                self.assertEqual(base.metadata['model_arm'], 'base')
                self.assertEqual(adapted.metadata['model_arm'], 'adapter')
                self.assertTrue(adapted.metadata['adapter_sha256'])
                catalog = json.loads((PROJECT / 'examples/tools.json').read_text())
                rendered = render_input(synthetic_record(), catalog, tokenizer, max_input_tokens=10000)
                self.assertEqual(base.predict(rendered)['raw_text'], raw)
                self.assertEqual(adapted.predict(rendered)['raw_text'], raw.replace('get_process_tree', 'get_process_details'))
                base.config.max_new_tokens = 2
                with self.assertRaisesRegex(RuntimeError, 'configuration'):
                    base.predict(rendered)

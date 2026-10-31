"""Native input contracts; asset integration is explicitly gated, never imitated."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
import os


PROJECT = Path(__file__).resolve().parents[1]


def synthetic_record():
    return dict(incident=dict(incident_id='INC-001', name='Synthetic fixture', description='Fixture evidence',
        hostname='FIXTURE-HOST', severity='low', process_id=4520,
        facts=['Observed A.', 'Observed B.', 'An investigative question remains unresolved.'],
        observed_at='2026-01-01T00:00:00Z', executable='fixture.exe'),
        available_tools=['get_process_tree', 'get_process_details', 'get_network_connections',
                         'get_windows_events', 'get_persistence_entries'],
        expected_tool_call={'tool': 'get_process_tree', 'arguments': {'process_id': 4520}})


class NativeInputTests(unittest.TestCase):
    def setUp(self):
        self.record = synthetic_record()
        self.catalog = json.loads((PROJECT / 'examples/tools.json').read_text())

    def test_inference_messages_contain_developer_and_allowlisted_user_context(self):
        from huntlora.native import build_messages
        messages, tools = build_messages(self.record, self.catalog)
        self.assertEqual(messages, [
            {'role': 'developer', 'content': 'You are a model that can do function calling with the following functions'},
            {'role': 'user', 'content': json.dumps(self.record['incident'], ensure_ascii=False, sort_keys=True)},
        ])
        self.assertEqual(tools, self.catalog)
        changed = deepcopy(self.record)
        for key in ('expected_tool_call', 'label_rationale', 'family_id', 'split', 'evaluation_results'):
            changed[key] = 'FORBIDDEN'
            changed['incident'][key] = 'FORBIDDEN'
        self.assertEqual(build_messages(changed, self.catalog), (messages, tools))

    def test_supervised_messages_add_exactly_one_explicit_native_target(self):
        from huntlora.native import build_messages
        target = {'tool': 'get_process_tree', 'arguments': {'process_id': 4520}}
        messages, tools = build_messages(self.record, self.catalog, target=target)
        self.assertEqual([m['role'] for m in messages], ['developer', 'user', 'assistant'])
        self.assertEqual(messages[-1], {'role': 'assistant', 'tool_calls': [
            {'type': 'function', 'function': {'name': 'get_process_tree', 'arguments': {'process_id': 4520}}}]})
        self.assertEqual(tools, self.catalog)
        messages[-1]['tool_calls'][0]['function']['arguments']['process_id'] = 999
        self.assertEqual(target['arguments']['process_id'], 4520)

    def test_supervised_target_must_be_supported_available_and_schema_valid(self):
        from huntlora.native import build_messages
        for target in ({'tool': 'unknown', 'arguments': {}},
                       {'tool': 'get_process_tree', 'arguments': {'process_id': '4520'}}):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, 'target'):
                    build_messages(self.record, self.catalog, target=target)


class NativeAssetIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get('HUNTLORA_NATIVE_TESTS') != '1':
            raise unittest.SkipTest('actual native assets unexecuted; set HUNTLORA_NATIVE_TESTS=1 after local model access setup')

    def test_actual_native_tokens_are_leak_free_and_supervised_target_uses_native_template(self):
        from huntlora.native import load_tokenizer, render_input
        tokenizer = load_tokenizer(PROJECT / '.cache/huggingface/hub', local_files_only=True)
        record = synthetic_record()
        catalog = json.loads((PROJECT / 'examples/tools.json').read_text())
        prompt = render_input(record, catalog, tokenizer, max_input_tokens=4096)
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        from huntlora.native import MODEL_ID, MODEL_REVISION
        original = hf_hub_download(MODEL_ID, 'tokenizer.json', revision=MODEL_REVISION,
                                  cache_dir=PROJECT / '.cache/huggingface/hub', local_files_only=True)
        self.assertEqual(Tokenizer.from_file(original).encode(prompt['text'], add_special_tokens=False).ids,
                         prompt['input_ids'])
        self.assertIn('<start_function_declaration>declaration:get_process_tree', prompt['text'])
        self.assertTrue(prompt['text'].endswith('<start_of_turn>model\n'))
        changed = deepcopy(record)
        for key in ('expected_tool_call', 'rationale', 'family_id', 'split', 'evaluation_results'):
            changed[key] = 'FORBIDDEN_SENTINEL'
            changed['incident'][key] = 'FORBIDDEN_SENTINEL'
        self.assertEqual(render_input(changed, catalog, tokenizer)['input_ids'], prompt['input_ids'])
        changed['incident']['facts'].append('A new observation.')
        self.assertNotEqual(render_input(changed, catalog, tokenizer)['input_ids'], prompt['input_ids'])
        changed_catalog = deepcopy(catalog)
        changed_catalog[0]['function']['description'] = 'A different definition'
        self.assertNotEqual(render_input(record, changed_catalog, tokenizer)['input_ids'], prompt['input_ids'])
        restricted = deepcopy(record)
        restricted['available_tools'] = ['get_process_tree']
        self.assertNotEqual(render_input(restricted, catalog, tokenizer)['input_ids'], prompt['input_ids'])
        with self.assertRaisesRegex(ValueError, 'overflow'):
            render_input(record, catalog, tokenizer, max_input_tokens=1)
        supervised = render_input(record, catalog, tokenizer, target=record['expected_tool_call'])
        self.assertIn('<start_function_call>call:get_process_tree{process_id:4520}<end_function_call>', supervised['text'])
        self.assertEqual(supervised['text'].count('<start_function_call>'), 1)


class RealModelIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('HUNTLORA_MODEL_TESTS') == '1',
                         'actual pretrained-model inference unexecuted; explicitly enable after access setup')
    def test_real_pretrained_prediction_passes_through_native_scored_workflow(self):
        from huntlora.native import load_tokenizer
        from huntlora.runtime import load_model_source
        from huntlora.dry_run import run_dry_run
        import tempfile
        tokenizer = load_tokenizer(PROJECT / '.cache/huggingface/hub', local_files_only=True)
        from unittest.mock import patch
        with patch('requests.sessions.Session.request', side_effect=RuntimeError('unexpected Hub probe during offline base loading')):
            source = load_model_source(tokenizer, PROJECT / '.cache/huggingface/hub', local_files_only=True)
        catalog = json.loads((PROJECT / 'examples/tools.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            second = synthetic_record()
            second['incident']['incident_id'] = 'INC-002'
            report = run_dry_run([synthetic_record(), second], catalog, tokenizer, source, Path(tmp) / 'actual',
                                provenance={'synthetic_integration_fixture': True})
            self.assertEqual(report['status'], 'completed')
            rows = [json.loads(line) for line in (Path(tmp) / 'actual/predictions.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual({r['configuration_id'] for r in rows}, {report['configuration_id']})
            for row in rows:
                self.assertGreater(row['generated_token_count'], 0)
                self.assertIsInstance(row['complete_call_match'], bool)
                self.assertGreater(row['latency_seconds'], 0)


if __name__ == '__main__':
    unittest.main()

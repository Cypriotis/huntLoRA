"""Independent native-output fixtures at the parser and scoring boundaries."""
import unittest
import json
from pathlib import Path

from huntlora.calls import parse_native_call


class NativeCallTests(unittest.TestCase):
    def test_complete_native_process_call_is_extracted_without_coercion(self):
        result = parse_native_call('<start_function_call>call:get_process_tree{process_id:4520}<end_function_call>')
        self.assertEqual(result, {'call': {'tool': 'get_process_tree', 'arguments': {'process_id': 4520}},
                                  'parse_error': None})

    def test_native_strings_and_wrong_argument_types_are_preserved(self):
        cases = [('hostname:<escape>WIN-001<escape>', {'hostname': 'WIN-001'}),
                 ('process_id:<escape>4520<escape>', {'process_id': '4520'}),
                 ('process_id:true', {'process_id': True}),
                 ('process_id:4520.0', {'process_id': 4520.0}),
                 ('', {}), ('process_id:4520,extra:<escape>x<escape>', {'process_id': 4520, 'extra': 'x'})]
        for body, expected in cases:
            with self.subTest(body=body):
                parsed = parse_native_call(f'<start_function_call>call:get_process_tree{{{body}}}<end_function_call>')
                self.assertIsNone(parsed['parse_error'])
                self.assertEqual(parsed['call']['arguments'], expected)
                for key in expected:
                    self.assertIs(type(parsed['call']['arguments'][key]), type(expected[key]))

    def test_non_single_complete_calls_have_specific_errors(self):
        call = '<start_function_call>call:get_process_tree{process_id:4520}<end_function_call>'
        cases = [('', 'no_call'), ('Just prose', 'no_call'), ('Here: ' + call, 'non_call_prose'),
                 (call + ' explanation', 'non_call_prose'), (call + call, 'multiple_calls'),
                 (call[:-len('<end_function_call>')], 'incomplete_call'),
                 ('<start_function_call>call:get_process_tree{process_id:1,process_id:2}<end_function_call>', 'malformed_call')]
        for raw, error in cases:
            with self.subTest(error=error, raw=raw):
                self.assertEqual(parse_native_call(raw), {'call': None, 'parse_error': error})

    def test_scoring_keeps_tool_argument_schema_and_complete_match_separate(self):
        from huntlora.calls import score_prediction
        catalog = json.loads((Path(__file__).resolve().parents[1] / 'examples/tools.json').read_text())
        expected = {'tool': 'get_process_tree', 'arguments': {'process_id': 4520}}
        available = [e['function']['name'] for e in catalog]
        cases = [
            ('get_process_tree', 'process_id:4520', (True, True, True, True), None),
            ('get_process_details', 'process_id:4520', (False, True, True, False), None),
            ('get_process_tree', 'process_id:999', (True, False, True, False), None),
            ('get_process_tree', 'process_id:<escape>4520<escape>', (True, False, False, False), 'schema_invalid'),
            ('get_process_tree', 'process_id:true', (True, False, False, False), 'schema_invalid'),
            ('get_process_tree', 'process_id:4520.0', (True, False, False, False), 'schema_invalid'),
            ('get_process_tree', '', (True, False, False, False), 'schema_invalid'),
            ('get_process_tree', 'process_id:4520,extra:1', (True, False, False, False), 'schema_invalid'),
            ('unsupported', 'process_id:4520', (False, True, False, False), 'unknown_tool'),
        ]
        for tool, body, metrics, error in cases:
            with self.subTest(tool=tool, body=body):
                raw = f'<start_function_call>call:{tool}{{{body}}}<end_function_call>'
                result = score_prediction(raw, expected, catalog, available)
                self.assertEqual(tuple(result[k] for k in ('tool_choice_match', 'argument_exact_match',
                                                          'schema_valid', 'complete_call_match')), metrics)
                self.assertEqual(result['error'], error)
                self.assertIsNotNone(result['call'])

    def test_host_arguments_unavailable_tools_and_malformed_predictions_are_scored(self):
        from huntlora.calls import score_prediction
        catalog = json.loads((Path(__file__).resolve().parents[1] / 'examples/tools.json').read_text())
        expected = {'tool': 'get_windows_events', 'arguments': {'hostname': 'WIN-001'}}
        raw = '<start_function_call>call:get_windows_events{hostname:<escape>WIN-002<escape>}<end_function_call>'
        scored = score_prediction(raw, expected, catalog, ['get_windows_events'])
        self.assertTrue(scored['tool_choice_match'])
        self.assertTrue(scored['schema_valid'])
        self.assertFalse(scored['argument_exact_match'])
        self.assertFalse(scored['complete_call_match'])
        self.assertEqual(score_prediction(raw, expected, catalog, ['get_process_tree'])['error'], 'unavailable_tool')
        for invalid in ('', 'prose', raw + raw, raw + ' extra', raw[:-5]):
            with self.subTest(invalid=invalid):
                scored = score_prediction(invalid, expected, catalog, ['get_windows_events'])
                self.assertFalse(scored['parsing_success'])
                self.assertFalse(scored['complete_call_match'])
                self.assertFalse(scored['argument_exact_match'])

    def test_native_terminal_framing_is_accepted_without_accepting_trailing_prose(self):
        call = '<start_function_call>call:get_process_tree{process_id:4520}<end_function_call>'
        for suffix in ('<start_function_response>', '<end_of_turn>', '<eos>', '<start_function_response><eos>'):
            with self.subTest(suffix=suffix):
                self.assertIsNone(parse_native_call(call + suffix)['parse_error'])
                self.assertIsNotNone(parse_native_call(call + suffix + ' prose')['parse_error'])


if __name__ == '__main__':
    unittest.main()

"""Controlled public-workflow contracts, distinct from native asset integration."""
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
import test_corpus

from test_native import synthetic_record


class TokenizerContract:
    """External SDK contract double; never evidence of FunctionGemma formatting."""
    chat_template = 'external-tokenizer-contract-only'

    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt, **kwargs):
        text = json.dumps({'messages': messages, 'tools': tools, 'generation': add_generation_prompt}, sort_keys=True)
        return list(text.encode()) if tokenize else text

    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()


class DryRunTests(unittest.TestCase):
    def test_controlled_native_outputs_are_retained_and_all_records_count(self):
        from huntlora.dry_run import ControlledSource, run_dry_run
        catalog = json.loads((Path(__file__).resolve().parents[1] / 'examples/tools.json').read_text())
        rows = [synthetic_record(), synthetic_record()]
        rows[1]['incident']['incident_id'] = 'INC-002'
        source = ControlledSource([
            '<start_function_call>call:get_process_tree{process_id:4520}<end_function_call>',
            'not a function call',
        ], TokenizerContract())
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'run'
            report = run_dry_run(rows, catalog, TokenizerContract(), source, output,
                                 provenance={'fixture': True}, max_input_tokens=10000)
            self.assertEqual(report['status'], 'completed')
            self.assertEqual(report['source_kind'], 'controlled_fixture')
            self.assertEqual(report['counts']['records'], 2)
            self.assertEqual(report['counts']['complete_call_match'], 1)
            self.assertEqual(report['metrics']['complete_call_accuracy'], 0.5)
            saved = [json.loads(line) for line in (output / 'predictions.jsonl').read_text().splitlines()]
            self.assertEqual(len(saved), 2)
            self.assertEqual(saved[1]['error'], 'no_call')
            self.assertEqual(saved[0]['raw_text'], source.responses[0])
            self.assertEqual(bytes(saved[0]['raw_token_ids']).decode(), source.responses[0])
            self.assertNotIn('expected_tool_call', saved[0]['prompt_text'])
            self.assertEqual(saved[0]['expected_tool_call'], rows[0]['expected_tool_call'])

    def test_infrastructure_failure_retains_partial_attempt_and_never_retries(self):
        from huntlora.dry_run import ControlledSource, run_dry_run
        catalog = json.loads((Path(__file__).resolve().parents[1] / 'examples/tools.json').read_text())
        source = ControlledSource(['no call'], TokenizerContract())
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'run'
            with self.assertRaisesRegex(RuntimeError, 'exhausted'):
                run_dry_run([synthetic_record(), synthetic_record()], catalog, TokenizerContract(), source,
                            output, provenance={'fixture': True}, max_input_tokens=10000)
            report = json.loads((output / 'run.json').read_text())
            self.assertEqual(report['status'], 'failed')
            self.assertEqual(report['completed_records'], 1)
            self.assertEqual(report['error_category'], 'infrastructure_failure')
            self.assertNotIn('metrics', report)
            with self.assertRaises(FileExistsError):
                run_dry_run([synthetic_record()], catalog, TokenizerContract(), source, output,
                            provenance={}, max_input_tokens=10000)

    def test_generation_budget_exhaustion_cannot_earn_complete_call_credit(self):
        from huntlora.dry_run import ControlledSource, run_dry_run
        class TruncatedModelOutput(ControlledSource):
            def predict(self, rendered):
                result = super().predict(rendered)
                result.update(truncated=True, generation_complete=False)
                return result
        catalog = json.loads((Path(__file__).resolve().parents[1] / 'examples/tools.json').read_text())
        raw = '<start_function_call>call:get_process_tree{process_id:4520}<end_function_call>'
        with tempfile.TemporaryDirectory() as tmp:
            report = run_dry_run([synthetic_record()], catalog, TokenizerContract(),
                TruncatedModelOutput([raw], TokenizerContract()), Path(tmp) / 'run',
                provenance={'fixture': True}, max_input_tokens=10000)
            self.assertEqual(report['counts']['complete_call_match'], 0)
            saved = json.loads((Path(tmp) / 'run/predictions.jsonl').read_text())
            self.assertEqual(saved['error'], 'generation_truncated')

    def test_cli_reports_missing_native_assets_as_blocked_without_fake_predictions(self):
        fixture = test_corpus.CorpusTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        output = fixture.project / 'artifacts/attempt'
        responses = fixture.project / 'responses.json'
        responses.write_text(json.dumps(['no call'] * 5))
        result = subprocess.run([sys.executable, '-m', 'huntlora', '--project-root', str(fixture.project),
            '--dataset', 'frozen', 'dry-run', '--source', 'fixture', '--responses', str(responses),
            '--output', str(output), '--local-files-only'], capture_output=True, text=True,
            cwd=Path(__file__).resolve().parents[1])
        self.assertNotEqual(result.returncode, 0)
        report = json.loads((output / 'run.json').read_text())
        self.assertEqual(report['status'], 'blocked')
        self.assertEqual(report['stage'], 'preflight')
        self.assertFalse((output / 'predictions.jsonl').exists())

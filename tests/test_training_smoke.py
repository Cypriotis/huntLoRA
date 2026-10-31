"""Public smoke workflow, including an explicitly opt-in real model experiment."""
import json
import os
from pathlib import Path
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]


class SmokeWorkflowTests(unittest.TestCase):
    def test_bad_training_data_records_failure_and_existing_run_is_never_overwritten(self):
        from huntlora.training_smoke import run_training_smoke
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'artifacts/failed-run'
            with self.assertRaises(RuntimeError):
                run_training_smoke(tmp, 'missing-training-dataset', output,
                                   cache_dir=PROJECT / '.cache/huggingface/hub')
            manifest = json.loads((output / 'run_manifest.json').read_text())
            self.assertEqual(manifest['status'], 'failed')
            self.assertEqual(manifest['error_category'], 'data_format_failure')
            self.assertNotIn('training', manifest)
            with self.assertRaises(FileExistsError):
                run_training_smoke(tmp, 'missing-training-dataset', output,
                                   cache_dir=PROJECT / '.cache/huggingface/hub')


@unittest.skipUnless(os.environ.get('HUNTLORA_LORA_TESTS') == '1', 'real LoRA training/reload integration unexecuted')
class RealLoraIntegrationTests(unittest.TestCase):
    def test_real_native_train_only_learning_and_fresh_process_reload(self):
        from huntlora.training_smoke import run_training_smoke
        run_id = os.environ['HUNTLORA_LORA_RUN_ID']
        result = run_training_smoke(PROJECT, 'security-incident-dataset',
            PROJECT / 'artifacts/training_smoke' / run_id, cache_dir=PROJECT / '.cache/huggingface/hub')
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(len(result['provenance']['selected_incident_ids']), 5)
        self.assertTrue(result['training']['loss_improved'])
        self.assertGreater(result['training']['changed_adapter_tensors'], 0)
        self.assertEqual(result['training']['optimizer_steps'], 10)
        self.assertTrue(result['reload']['fresh_process'])
        self.assertTrue(result['reload']['adapter_tensors_exact'])
        self.assertTrue(result['reload']['logits_match'])
        self.assertTrue(result['reload']['generation_match'])


if __name__ == '__main__':
    unittest.main()

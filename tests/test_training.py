"""Train-only construction, exact masks, and bounded learning contracts."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import os

from test_native import synthetic_record
import test_corpus


PROJECT = Path(__file__).resolve().parents[1]


class TrainingDataTests(unittest.TestCase):
    def test_completion_labels_ignore_exact_prompt_prefix_and_supervise_native_completion(self):
        from huntlora.training_data import completion_labels
        self.assertEqual(completion_labels([2, 10, 11], [2, 10, 11, 48, 21, 49, 50], max_length=10),
                         [-100, -100, -100, 48, 21, 49, 50])

    def test_empty_misaligned_or_overflowing_completion_fails_without_truncation(self):
        from huntlora.training_data import completion_labels
        for prompt, full, maximum in [([2, 10], [2, 10], 10), ([2, 10], [2, 11, 48], 10),
                                      ([2], [2, 48, 49, 50], 3), ([], [48, 49], 10)]:
            with self.subTest(prompt=prompt, full=full):
                with self.assertRaises(ValueError):
                    completion_labels(prompt, full, max_length=maximum)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch unavailable')
    def test_collation_right_pads_inputs_and_masks_only_padding_without_shifting_labels(self):
        from huntlora.training_data import CompletionCollator
        batch = CompletionCollator(pad_token_id=0)([
            {'input_ids': [2, 11, 48, 49, 50], 'labels': [-100, -100, 48, 49, 50]},
            {'input_ids': [2, 48, 49, 50], 'labels': [-100, 48, 49, 50]},
        ])
        self.assertEqual(batch['input_ids'].tolist(), [[2, 11, 48, 49, 50], [2, 48, 49, 50, 0]])
        self.assertEqual(batch['labels'].tolist(), [[-100, -100, 48, 49, 50], [-100, 48, 49, 50, -100]])
        self.assertEqual(batch['attention_mask'].tolist(), [[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch unavailable')
    def test_collation_rejects_empty_or_corrupted_supervised_labels(self):
        from huntlora.training_data import CompletionCollator
        for features in ([], [{'input_ids': [2, 48], 'labels': [-100, -100]}],
                         [{'input_ids': [2, 48], 'labels': [-100]}],
                         [{'input_ids': [2, 48], 'labels': [-100, 99]}]):
            with self.subTest(features=features):
                with self.assertRaises(ValueError):
                    CompletionCollator(0)(features)

    def test_subset_is_reproducible_train_only_and_does_not_read_validation_or_test_records(self):
        from huntlora.training_data import select_training_subset
        fixture = test_corpus.CorpusTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        for split in ('validation', 'test'):
            (fixture.root / f'data/{split}.jsonl').write_text('must not be read')
        selected = select_training_subset(fixture.project, 'frozen', seed=0, count=5)
        self.assertEqual(len(selected['records']), 5)
        self.assertEqual({r['expected_tool_call']['tool'] for r in selected['records']},
                         {e['function']['name'] for e in fixture.catalog})
        self.assertEqual(selected, select_training_subset(fixture.project, 'frozen', seed=0, count=5))
        self.assertEqual(selected['catalog'], fixture.catalog)
        validation_id = fixture.splits['validation'][0]['incident']['incident_id']
        test_id = fixture.splits['test'][0]['incident']['incident_id']
        for iid in (validation_id, test_id, 'INC-999'):
            with self.subTest(iid=iid):
                with self.assertRaisesRegex(ValueError, 'training'):
                    select_training_subset(fixture.project, 'frozen', incident_ids=[iid])


@unittest.skipUnless(importlib.util.find_spec('peft'), 'pinned training dependencies unavailable')
class LoraSetupTests(unittest.TestCase):
    def test_actual_peft_freezes_base_and_enables_only_requested_adapter_parameters(self):
        from transformers import AutoModelForCausalLM, Gemma3TextConfig
        from huntlora.training import SmokeConfig, attach_lora
        model = AutoModelForCausalLM.from_config(Gemma3TextConfig(vocab_size=64, hidden_size=32,
            intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            head_dim=16, max_position_embeddings=128, sliding_window=64))
        adapted, info = attach_lora(model, SmokeConfig(device='cpu', precision='float32', rank=2, alpha=4))
        names = [n for n, p in adapted.named_parameters() if p.requires_grad]
        self.assertTrue(names)
        self.assertTrue(all('lora_' in n and ('.q_proj.' in n or '.v_proj.' in n) for n in names))
        self.assertGreater(info['trainable_parameters'], 0)
        self.assertLess(info['trainable_percentage'], 100)
        with self.assertRaisesRegex(ValueError, 'target'):
            attach_lora(model, SmokeConfig(device='cpu', precision='float32', target_modules=('nonexistent',)))

    def test_invalid_or_unbounded_smoke_configuration_is_rejected(self):
        from huntlora.training import SmokeConfig
        for kwargs in ({'rank': 0}, {'dropout': 1.0}, {'learning_rate': float('nan')},
                       {'steps': 0}, {'steps': 100}, {'subset_size': 50}, {'optimizer': 'unsupported'},
                       {'batch_size': 0}, {'max_length': 0}, {'precision': 'float16'}, {'device': 'auto'},
                       {'seed': -1}, {'logits_atol': float('nan')}, {'target_modules': ('',)}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    SmokeConfig(**kwargs)


@unittest.skipUnless(importlib.util.find_spec('trl'), 'pinned TRL unavailable')
class TrainerExecutionTests(unittest.TestCase):
    def test_real_trainer_preserves_labels_and_updates_only_adapters_on_tiny_architecture_fixture(self):
        from transformers import AutoModelForCausalLM, Gemma3TextConfig, PreTrainedTokenizerFast
        from tokenizers import Tokenizer, models
        from huntlora.training import SmokeConfig, attach_lora, train_adapter
        import torch
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(Gemma3TextConfig(vocab_size=64, hidden_size=32,
            intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            head_dim=16, max_position_embeddings=128, sliding_window=64))
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({'<pad>': 0, '<eos>': 1, '<unk>': 2})),
                                           pad_token='<pad>', eos_token='<eos>', unk_token='<unk>')
        config = SmokeConfig(device='cpu', precision='float32', rank=2, alpha=4, steps=2, max_length=128, batch_size=2)
        model, _ = attach_lora(model, config)
        features = [{'input_ids': [2, 10, 11, 12, 13, 1], 'labels': [-100, -100, -100, 12, 13, 1]},
                    {'input_ids': [2, 20, 21, 22, 1], 'labels': [-100, -100, 21, 22, 1]}]
        with tempfile.TemporaryDirectory() as tmp:
            from unittest.mock import patch
            with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
                result = train_adapter(model, tokenizer, features, config, Path(tmp))
                self.assertEqual(os.environ['CUBLAS_WORKSPACE_CONFIG'], ':4096:8',
                                 'TRL must preserve shared inference CUDA workspace conditions')
            self.assertEqual(result['optimizer_steps'], 2)
            self.assertTrue(result['actual_trainer_batch_mask_verified'])
            self.assertGreater(result['changed_adapter_tensors'], 0)
            self.assertEqual(result['base_sha256_before'], result['base_sha256_after'])
            self.assertTrue(all(row['gradient_norm'] > 0 for row in result['steps']))
            self.assertTrue(result['initial_loss'] > 0 and result['final_loss'] > 0)

    def test_nonfinite_loss_is_an_explicit_failure_not_a_successful_learning_metric(self):
        from types import SimpleNamespace
        from huntlora.training import teacher_forced_loss
        from huntlora.training_data import CompletionCollator
        import torch
        class BrokenExternalForward:
            device = torch.device('cpu')
            def eval(self):
                pass
            def __call__(self, **kwargs):
                return SimpleNamespace(loss=torch.tensor(float('nan')))
        with self.assertRaisesRegex(FloatingPointError, 'nonfinite'):
            teacher_forced_loss(BrokenExternalForward(),
                [{'input_ids': [2, 48], 'labels': [-100, 48]}], CompletionCollator(0))


@unittest.skipUnless(os.environ.get('HUNTLORA_TRAINING_TESTS') == '1', 'real native training-mask integration unexecuted')
class NativeTrainingIntegrationTests(unittest.TestCase):
    def test_actual_native_completion_masks_prompt_and_stops_at_native_eos(self):
        from huntlora.native import load_tokenizer
        from huntlora.training_data import encode_supervised
        tokenizer = load_tokenizer(PROJECT / '.cache/huggingface/hub', local_files_only=True)
        catalog = json.loads((PROJECT / 'examples/tools.json').read_text())
        record = synthetic_record()
        encoded = encode_supervised(record, catalog, tokenizer, max_length=1024)
        start = encoded['prompt_tokens']
        self.assertEqual(encoded['labels'][:start], [-100] * start)
        self.assertEqual(encoded['labels'][start:], encoded['input_ids'][start:])
        self.assertEqual(tokenizer.decode(encoded['labels'][start:], skip_special_tokens=False),
                         '<start_function_call>call:get_process_tree{process_id:4520}<end_function_call><start_function_response>')
        altered = deepcopy(record)
        for key in ('family_id', 'split', 'rationale', 'evaluation'):
            altered[key] = 'FORBIDDEN_SENTINEL'
            altered['incident'][key] = 'FORBIDDEN_SENTINEL'
        self.assertEqual(encode_supervised(altered, catalog, tokenizer), encoded)
        with self.assertRaisesRegex(ValueError, 'overflow'):
            encode_supervised(record, catalog, tokenizer, max_length=1)


if __name__ == '__main__':
    unittest.main()

"""Persistence comparison rejects missing, nonfinite, or changed evidence."""
import unittest
import importlib.util
import tempfile
from copy import deepcopy
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch unavailable')
class PersistenceTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('peft'), 'optional pinned PEFT unavailable')
    def test_real_peft_adapter_only_save_and_load_preserves_tensors_and_base_binding(self):
        from transformers import AutoModelForCausalLM, Gemma3TextConfig
        from peft import PeftModel
        from huntlora.persistence import save_adapter, verify_adapter_tensors
        from huntlora.training import SmokeConfig, attach_lora
        from huntlora.native import MODEL_ID, MODEL_REVISION
        import json
        import torch
        base = AutoModelForCausalLM.from_config(Gemma3TextConfig(vocab_size=64, hidden_size=32,
            intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            head_dim=16, max_position_embeddings=128, sliding_window=64))
        fresh = deepcopy(base)
        adapted, _ = attach_lora(base, SmokeConfig(device='cpu', precision='float32'))
        with torch.no_grad():
            for name, parameter in adapted.named_parameters():
                if 'lora_B' in name:
                    parameter.fill_(0.1)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'adapter'
            save_adapter(adapted, directory)
            config = json.loads((directory / 'adapter_config.json').read_text())
            self.assertEqual(config['base_model_name_or_path'], MODEL_ID)
            self.assertEqual(config['revision'], MODEL_REVISION)
            self.assertFalse((directory / 'model.safetensors').exists())
            reloaded = PeftModel.from_pretrained(fresh, directory, autocast_adapter_dtype=False)
            self.assertGreater(verify_adapter_tensors(reloaded, directory)['adapter_tensor_count'], 0)
            with torch.no_grad():
                next(p for n, p in reloaded.named_parameters() if 'lora_B' in n).add_(1)
            with self.assertRaisesRegex(ValueError, 'tensors'):
                verify_adapter_tensors(reloaded, directory)

    def test_declared_tolerance_and_exact_generation(self):
        import torch
        from huntlora.persistence import compare_behavior
        before = torch.tensor([1.0, 2.0, 3.0])
        result = compare_behavior(before, before + 0.001, [[48, 49, 50]], [[48, 49, 50]],
                                  atol=0.05, rtol=0.02)
        self.assertTrue(result['logits_match'])
        self.assertTrue(result['generation_match'])
        for logits, tokens in [(before + 1, [[48, 49, 50]]),
                               (before, [[48, 49]]),
                               (torch.tensor([float('nan'), 2, 3]), [[48, 49, 50]]),
                               (before[:2], [[48, 49, 50]])]:
            with self.subTest(logits=logits, tokens=tokens), self.assertRaises(ValueError):
                compare_behavior(before, logits, [[48, 49, 50]], tokens, atol=0.05, rtol=0.02)
        with self.assertRaises(ValueError):
            compare_behavior(before, before, [], [], atol=0.05, rtol=0.02)


if __name__ == '__main__':
    unittest.main()

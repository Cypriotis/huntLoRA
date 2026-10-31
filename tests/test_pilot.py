"""Public bounded experiment configuration and selection contracts."""
from copy import deepcopy
import tempfile
from pathlib import Path
import unittest
import importlib.util
import json


class PilotPlanTests(unittest.TestCase):
    def test_full_training_selection_does_not_open_other_splits(self):
        from huntlora.training_data import load_training_split
        import test_corpus
        fixture = test_corpus.CorpusTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        for split in ('validation', 'test'):
            (fixture.root / f'data/{split}.jsonl').unlink()
        data = load_training_split(fixture.project, 'frozen')
        self.assertEqual(len(data['records']), 350)
        self.assertEqual(data['provenance']['selected_incident_ids'],
                         sorted(r['incident']['incident_id'] for r in fixture.splits['train']))

    def test_freeze_rejects_missing_prerequisites_and_retains_failed_attempt(self):
        from huntlora.pilot import freeze_experiment
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'artifacts/pilot/attempt'
            with self.assertRaises((OSError, ValueError)):
                freeze_experiment(Path(tmp), 'missing', root, Path(tmp)/'base', Path(tmp)/'smoke')
            self.assertEqual(__import__('json').loads((root/'experiment_manifest.json').read_text())['status'], 'failed')
            with self.assertRaises(FileExistsError):
                freeze_experiment(Path(tmp), 'missing', root, Path(tmp)/'base', Path(tmp)/'smoke')

    def test_missing_checkpoint_cannot_qualify_for_selection(self):
        from huntlora.pilot import checkpoint_result, experiment_settings
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises((OSError, ValueError)):
                checkpoint_result(experiment_settings(), Path(tmp))

    def test_plan_is_ordered_bounded_and_immutable_by_checksum(self):
        from huntlora.pilot import experiment_settings, configuration_checksum, validate_settings
        plan = experiment_settings()
        self.assertEqual([c['id'] for c in plan['candidates']], ['A', 'B', 'C'])
        self.assertEqual([(c['rank'], c['learning_rate']) for c in plan['candidates']],
                         [(8, 0.0001), (8, 0.0002), (16, 0.0001)])
        self.assertEqual(configuration_checksum(plan), configuration_checksum(deepcopy(plan)))
        for candidates in ([*plan['candidates'], dict(id='D', rank=16, learning_rate=0.0002)],
                           [plan['candidates'][0], plan['candidates'][0]]):
            invalid = deepcopy(plan)
            invalid['candidates'] = candidates
            with self.assertRaises(ValueError):
                validate_settings(invalid)

    def test_selection_uses_all_tie_breakers_and_ignores_loss_and_input_order(self):
        from huntlora.pilot import select_checkpoint, experiment_settings
        plan = experiment_settings()
        rows = [dict(configuration_id=c, epoch=e, correct=n, denominator=75,
                     optimizer_steps=s, trainable_parameters=p, status='completed',
                     validation_loss=loss)
                for c, e, n, s, p, loss in [('A', 1, 50, 350, 100, 0.01),
                    ('A', 2, 60, 700, 100, 0.001), ('A', 3, 59, 1050, 100, 0.0001),
                    ('B', 1, 60, 350, 100, 100), ('B', 2, 60, 700, 100, 0.001),
                    ('B', 3, 60, 1050, 100, 0.001), ('C', 1, 60, 350, 200, 0),
                    ('C', 2, 60, 700, 200, 0), ('C', 3, 60, 1050, 200, 0)]]
        self.assertEqual(select_checkpoint(plan, rows)['configuration_id'], 'B')
        rows[0]['correct'] = 60
        for ordered in (rows, list(reversed(rows))):
            winner = select_checkpoint(plan, ordered)
            self.assertEqual((winner['configuration_id'], winner['epoch']), ('A', 1))
        for changes in ({'status': 'failed'}, {'denominator': 74}, {'correct': 76},
                        {'optimizer_steps': True}, {'configuration_id': 'unknown'}):
            invalid = deepcopy(rows)
            invalid[0].update(changes)
            with self.assertRaises(ValueError):
                select_checkpoint(plan, invalid)
        with self.assertRaises(ValueError):
            select_checkpoint(plan, rows[:-1])


class CheckpointWorkflowTests(unittest.TestCase):
    """Controlled external model outputs, not experimental measurements."""
    def setUp(self):
        import test_corpus
        from huntlora.pilot import experiment_settings, configuration_checksum, write_json, adapter_hashes
        from huntlora.dry_run import ControlledSource, run_evaluation
        from test_dry_run import TokenizerContract
        from huntlora.native import MODEL_ID, MODEL_REVISION
        import hashlib
        fixture = test_corpus.CorpusTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.plan = experiment_settings()
        self.plan['epochs'] = 2
        self.plan['candidates'] = self.plan['candidates'][:1]
        self.plan['dataset_path'] = str(fixture.root)
        records = sorted(fixture.splits['validation'], key=lambda r: r['incident']['incident_id'])
        self.plan['validation_incident_ids'] = [r['incident']['incident_id'] for r in records]
        self.root = fixture.project/'artifacts/pilot'
        self.results = []
        for epoch in (1, 2):
            directory = self.root/f'epoch_{epoch}'
            adapter = directory/'adapter'
            adapter.mkdir(parents=True)
            write_json(adapter/'adapter_config.json', dict(r=8, lora_alpha=16,
                base_model_name_or_path=MODEL_ID, revision=MODEL_REVISION))
            (adapter/'adapter_model.safetensors').write_bytes(f'controlled checkpoint {epoch}'.encode())
            hashes = adapter_hashes(adapter)
            write_json(directory/'checkpoint.json', dict(configuration_id='A', epoch=epoch, optimizer_steps=350*epoch,
                training_loss=0.2, parameters=dict(trainable_parameters=100), adapter_sha256=hashes,
                experiment_sha256=configuration_checksum(self.plan)))
            tokenizer = TokenizerContract()
            source = ControlledSource(['malformed output']*75, tokenizer)
            # Stub the external loaded-model boundary; never used as measured training evidence.
            source.kind = 'adapter_model'
            source.metadata = dict(actual_model_inference=True,
                adapter_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest())
            run_evaluation(records, fixture.catalog, tokenizer, source, directory/'validation',
                           provenance=dict(split='validation'), dataset_root=fixture.root)
            from huntlora.pilot import checkpoint_result
            self.results.append(checkpoint_result(self.plan, directory))

    def test_malformed_predictions_count_as_failures_and_export_preserves_earlier_winner(self):
        from huntlora.pilot import export_selected_adapter
        winner = export_selected_adapter(self.plan, self.results, self.root/'selected_adapter')
        self.assertEqual((winner['epoch'], winner['correct'], winner['denominator']), (1, 0, 75))
        self.assertEqual((self.root/'selected_adapter/adapter_model.safetensors').read_bytes(), b'controlled checkpoint 1')
        with self.assertRaises(FileExistsError):
            export_selected_adapter(self.plan, self.results, self.root/'selected_adapter')

    def test_incomplete_evaluation_or_modified_checkpoint_cannot_be_exported(self):
        from huntlora.pilot import export_selected_adapter, read_json, write_json
        path = self.root/'epoch_1/validation/run.json'
        run = read_json(path)
        run['status'] = 'failed'
        write_json(path, run)
        with self.assertRaises(ValueError):
            export_selected_adapter(self.plan, self.results, self.root/'selected_adapter')

        run['status'] = 'completed'
        write_json(path, run)
        (self.root/'epoch_1/adapter/adapter_model.safetensors').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            export_selected_adapter(self.plan, self.results, self.root/'selected_adapter')

    def test_missing_losing_checkpoint_invalidates_full_candidate_comparison(self):
        from huntlora.pilot import export_selected_adapter
        (self.root/'epoch_2/adapter/adapter_model.safetensors').unlink()
        with self.assertRaises((OSError, ValueError)):
            export_selected_adapter(self.plan, self.results, self.root/'selected_adapter')

    def test_test_split_evidence_cannot_qualify_at_public_export_boundary(self):
        from huntlora.pilot import export_selected_adapter, read_json, write_json
        path = self.root/'epoch_2/validation/run.json'
        run = read_json(path)
        run['provenance']['split'] = 'test'
        write_json(path, run)
        with self.assertRaises(ValueError):
            export_selected_adapter(self.plan, self.results, self.root/'selected_adapter')

    def test_orchestrator_runs_fixed_order_and_preserves_completed_evidence_on_worker_failure(self):
        from huntlora.pilot import (run_pilot, read_json, write_json, configuration_checksum,
                                   experiment_settings, adapter_hashes)
        from unittest.mock import patch
        from types import SimpleNamespace
        import shutil
        self.plan['candidates'] = experiment_settings()['candidates']
        self.plan.update(project_root=str(self.root.parents[1]), prerequisites_sha256={},
                         implementation_sha256={}, dependencies={}, source_sha256={})
        write_json(self.root/'experiment_config.json', self.plan)
        write_json(self.root/'experiment_manifest.json', dict(status='frozen', results=[],
            configuration_sha256=configuration_checksum(self.plan)))
        attempts = []

        def external_process(command, **kwargs):
            # Only the OS process boundary is stubbed; real orchestration, persisted
            # checkpoints, shared evaluation outputs, integrity checks and selection run.
            target = command[-1]
            attempts.append(target)
            if target == 'C':
                return SimpleNamespace(returncode=1)
            directory = self.root/'configurations'/target
            directory.mkdir(parents=True)
            candidate = next(c for c in self.plan['candidates'] if c['id'] == target)
            for epoch in (1, 2):
                destination = directory/f'epoch_{epoch}'
                shutil.copytree(self.root/f'epoch_{epoch}', destination)
                record = read_json(destination/'checkpoint.json')
                record.update(configuration_id=target, experiment_sha256=configuration_checksum(self.plan))
                config = read_json(destination/'adapter/adapter_config.json')
                config.update(r=candidate['rank'], lora_alpha=2*candidate['rank'])
                write_json(destination/'adapter/adapter_config.json', config)
                record['adapter_sha256'] = adapter_hashes(destination/'adapter')
                write_json(destination/'checkpoint.json', record)
            write_json(directory/'run_manifest.json', dict(status='completed'))
            return SimpleNamespace(returncode=0)

        with patch('subprocess.run', side_effect=external_process):
            with self.assertRaises(RuntimeError):
                run_pilot(self.root)
        manifest = read_json(self.root/'experiment_manifest.json')
        self.assertEqual(attempts, ['A', 'B', 'C'])
        self.assertEqual((manifest['status'], manifest['attempted_configurations'],
                          manifest['completed_configurations']), ('failed', 3, 2))
        self.assertEqual(len(manifest['results']), 4)
        self.assertFalse((self.root/'selected_adapter').exists())


@unittest.skipUnless(importlib.util.find_spec('trl'), 'pinned training dependencies unavailable')
class EpochTrainingTests(unittest.TestCase):
    def test_real_trainer_emits_every_full_epoch_with_cumulative_steps_and_preserves_base(self):
        from transformers import AutoModelForCausalLM, Gemma3TextConfig, PreTrainedTokenizerFast
        from tokenizers import Tokenizer, models
        from huntlora.training import SmokeConfig, attach_lora, train_adapter
        model = AutoModelForCausalLM.from_config(Gemma3TextConfig(vocab_size=64, hidden_size=32,
            intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            head_dim=16, max_position_embeddings=128, sliding_window=64))
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({'<pad>': 0, '<eos>': 1, '<unk>': 2})),
                                           pad_token='<pad>', eos_token='<eos>', unk_token='<unk>')
        config = SmokeConfig(device='cpu', precision='float32', rank=2, alpha=4, max_length=128, batch_size=2)
        model, _ = attach_lora(model, config)
        features = [{'input_ids': [2, 10+i, 12, 1], 'labels': [-100, -100, 12, 1]} for i in range(3)]
        epochs = []
        with tempfile.TemporaryDirectory() as tmp:
            result = train_adapter(model, tokenizer, features, config, Path(tmp), epochs=2,
                on_epoch=lambda model, record: epochs.append(record))
        self.assertEqual([(r['epoch'], r['optimizer_steps']) for r in epochs], [(1, 2), (2, 4)])
        self.assertTrue(all(r['training_loss'] > 0 for r in epochs))
        self.assertEqual(result['base_sha256_before'], result['base_sha256_after'])
        self.assertEqual(result['optimizer_steps'], 4)


if __name__ == '__main__':
    unittest.main()

"""Protocol-lock public boundaries; all incident records here are synthetic."""
import tempfile
from pathlib import Path
import unittest
import json
import subprocess
from copy import deepcopy
import shutil
import hashlib

from test_native import synthetic_record
from test_dry_run import TokenizerContract


class ManifestTests(unittest.TestCase):
    def test_canonical_encoding_and_required_identity(self):
        from huntlora.freeze import serialize_manifest, validate_manifest
        self.assertEqual(serialize_manifest({'b': 2, 'a': 1}), b'{"a":1,"b":2}\n')
        self.assertEqual(serialize_manifest({'a': 1, 'b': 2}), serialize_manifest({'b': 2, 'a': 1}))
        with self.assertRaisesRegex(ValueError, 'manifest'):
            validate_manifest({'schema_version': 1})


class FrozenFixture(unittest.TestCase):
    def setUp(self):
        from huntlora.pilot import experiment_settings
        from huntlora.native import MODEL_ID, MODEL_REVISION, DEVELOPER_INSTRUCTION
        from huntlora.corpus import INCIDENT_FIELDS
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        project = Path(__file__).resolve().parents[1]
        shutil.copytree(project / 'huntlora', self.root / 'huntlora', ignore=shutil.ignore_patterns('__pycache__'))
        for args in (['init', '-q'], ['add', 'huntlora'],
                     ['-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'fixture']):
            subprocess.run(['git', '-C', str(self.root), *args], check=True, capture_output=True)
        commit = subprocess.check_output(['git', '-C', str(self.root), 'rev-parse', 'HEAD'], text=True).strip()
        self.dataset = self.root / 'corpus'
        (self.dataset / 'data').mkdir(parents=True)
        (self.dataset / 'configs').mkdir()
        self.catalog = json.loads((project / 'examples/tools.json').read_text())
        (self.dataset / 'configs/tools.json').write_text(json.dumps(self.catalog))
        self.record = synthetic_record()
        self.record['incident']['incident_id'] = 'FIX-TEST'
        for name, content in (('test', b'opaque synthetic held-out bytes; never parse during freeze'),
                              ('train', b''), ('validation', b'')):
            (self.dataset / f'data/{name}.jsonl').write_bytes(content)
        (self.dataset / 'data/split_manifest.json').write_text('{"fixture":true}')
        self.adapter = self.root / 'adapter'
        self.adapter.mkdir()
        config = dict(base_model_name_or_path=MODEL_ID, revision=MODEL_REVISION, r=8,
                      lora_alpha=16, lora_dropout=0, target_modules=['q_proj', 'v_proj'])
        (self.adapter / 'adapter_config.json').write_text(json.dumps(config))
        (self.adapter / 'adapter_model.safetensors').write_bytes(b'independently constructed fixture adapter')
        def sha(p):
            return hashlib.sha256(p.read_bytes()).hexdigest()
        hashes = {p.name: sha(p) for p in self.adapter.iterdir()}
        plan = experiment_settings()
        plan.update(epochs=1, candidates=plan['candidates'][:1])
        winner = dict(configuration_id='A', epoch=1, correct=0, denominator=75,
                      optimizer_steps=350, trainable_parameters=100, status='completed',
                      adapter_sha256=hashes)
        audit = dict(source_sha256={p.relative_to(self.dataset).as_posix(): sha(p)
                                   for p in self.dataset.rglob('*') if p.is_file()},
                     membership_sha256='a'*64, catalog_sha256=sha(self.dataset / 'configs/tools.json'),
                     counts={'incidents': 500, 'splits': {'train': 350, 'validation': 75, 'test': 75}})
        self.source = dict(model_arm='base', adapter_sha256=None, generation_config={'do_sample': False, 'max_new_tokens': 128},
                           dtype='torch.bfloat16', device='cuda:0', actual_model_inference=True,
                           packages={'jsonschema': 'fixture'}, seed=0, use_model_defaults=False,
                           attention_implementation='eager', timing='fixture generate only', python='fixture', platform='fixture')
        self.manifest = dict(schema_version=1, state='frozen', experiment_id='fixture-lock',
            frozen_at_utc='2026-01-01T00:00:00+00:00', project_root=str(self.root), git_commit=commit,
            model=dict(model_id=MODEL_ID, revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION),
            dataset=dict(root=str(self.dataset), audit=audit),
            adapter=dict(path=str(self.adapter), sha256=hashes, configuration=config, winner=winner),
            inference=dict(source=self.source, max_input_tokens=4096,
                template_sha256=hashlib.sha256(TokenizerContract().chat_template.encode()).hexdigest(),
                developer_instruction=DEVELOPER_INSTRUCTION, incident_fields=list(INCIDENT_FIELDS),
                tokenization={'truncation': False, 'add_generation_prompt': True}),
            selection=dict(plan=plan, results=[winner], winner=winner, recorded_winner=winner),
            artifacts={str(p): sha(p) for base in (self.dataset, self.adapter) for p in base.rglob('*') if p.is_file()},
            implementation_sha256={p.name: sha(p) for p in (self.root / 'huntlora').glob('*.py')},
            software={'jsonschema': __import__('importlib.metadata').metadata.version('jsonschema')},
            metrics=dict(primary='complete_call_accuracy', diagnostics=['tool_choice_accuracy', 'argument_exact_accuracy', 'schema_valid_rate', 'per_tool'],
                implementation='Issue #5', latency='fixture generate only', training_seed=0,
                paired_outcomes=['both_correct', 'both_wrong', 'corrected', 'regressed'],
                uncertainty=dict(method='family percentile bootstrap; exact McNemar exploratory', seed=731029,
                    replicates=10000, interval=[0.025, 0.975], quantile='linear (B-1)*q', family_size=5)),
            test_exposure={'prior_attempts': [], 'disclosure': None},
            failure_policy='preserve failed attempts; full restart only')
        self.output = self.root / 'artifacts/freeze/fixture-lock'

    def test_freeze_is_read_only_verifiable_and_cannot_be_overwritten(self):
        from huntlora.freeze import write_freeze, verify_freeze
        path = write_freeze(self.manifest, self.output)
        original = path.read_bytes()
        self.assertEqual(verify_freeze(path)['status'], 'READY')
        with self.assertRaises(FileExistsError):
            write_freeze(self.manifest, self.output)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(set(p.name for p in self.output.iterdir()),
                         {'freeze_manifest.json', 'freeze_integrity.json', 'selection_verification.json', 'readiness_report.md'})

    def test_changed_or_missing_artifact_blocks_readiness_with_exact_path(self):
        from huntlora.freeze import write_freeze, verify_freeze
        path = write_freeze(self.manifest, self.output)
        weight = self.adapter / 'adapter_model.safetensors'
        for action in (lambda: weight.write_bytes(b'changed'), weight.unlink):
            action()
            report = verify_freeze(path)
            self.assertEqual(report['status'], 'BLOCKED')
            self.assertTrue(any(str(weight) in c.get('error', '') for c in report['checks']))

    def request(self):
        from huntlora.native import MODEL_ID, MODEL_REVISION
        return dict(experiment_id='fixture-lock', model_id=MODEL_ID, model_revision=MODEL_REVISION,
                    tokenizer_revision=MODEL_REVISION, split='test', records_path=str(self.dataset / 'data/test.jsonl'),
                    catalog_path=str(self.dataset / 'configs/tools.json'), adapter_path=None,
                    source=deepcopy(self.source), max_input_tokens=4096,
                    template_sha256=self.manifest['inference']['template_sha256'])

    def test_valid_request_passes_without_parsing_opaque_test_bytes_and_conflicts_fail(self):
        from huntlora.freeze import write_freeze, preflight_test
        path = write_freeze(self.manifest, self.output)
        self.assertEqual(preflight_test(path, self.request())['status'], 'READY')
        tuned = self.request()
        tuned['adapter_path'] = str(self.adapter)
        tuned['source'].update(model_arm='adapter', adapter_sha256=hashlib.sha256(
            json.dumps(self.manifest['adapter']['sha256'], sort_keys=True).encode()).hexdigest())
        self.assertEqual(preflight_test(path, tuned)['status'], 'READY')
        changes = dict(experiment_id='other', model_revision='main', tokenizer_revision='main',
            split='validation', records_path=str(self.dataset / 'data/validation.jsonl'),
            catalog_path='other.json', adapter_path='other', max_input_tokens=2048, template_sha256='b'*64)
        for key, value in changes.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                preflight_test(path, self.request() | {key: value})
        changed = self.request()
        changed['source']['generation_config']['max_new_tokens'] = 64
        with self.assertRaisesRegex(ValueError, 'inference'):
            preflight_test(path, changed)

    def test_selection_cannot_reference_a_different_adapter_or_use_loss(self):
        from huntlora.freeze import verify_selection
        from huntlora.pilot import experiment_settings
        plan = experiment_settings()
        plan['epochs'] = 1
        rows = [dict(configuration_id=c, epoch=1, correct=10, denominator=75, optimizer_steps=s,
                     trainable_parameters=p, validation_loss=loss, status='completed')
                for c, s, p, loss in [('A', 700, 100, 0), ('B', 350, 100, 100), ('C', 350, 200, 0)]]
        self.assertEqual(verify_selection(plan, rows, rows[1])['configuration_id'], 'B')
        rows[0]['optimizer_steps'] = 350
        self.assertEqual(verify_selection(plan, rows, rows[0])['configuration_id'], 'A')
        with self.assertRaisesRegex(ValueError, 'selection'):
            verify_selection(plan, rows, rows[1])

    def test_dirty_code_corrupt_lock_and_invalid_revision_are_blocked(self):
        from huntlora.freeze import write_freeze, verify_freeze, validate_manifest
        path = write_freeze(self.manifest, self.output)
        (self.root / 'huntlora/native.py').write_text('# changed prompt')
        report = verify_freeze(path)
        self.assertEqual(report['status'], 'BLOCKED')
        self.assertTrue(any('uncommitted' in c.get('error', '') for c in report['checks']))
        path.write_bytes(path.read_bytes() + b' ')
        self.assertEqual(verify_freeze(path)['status'], 'BLOCKED')
        invalid = deepcopy(self.manifest)
        invalid['model']['revision'] = 'main'
        with self.assertRaises(ValueError):
            validate_manifest(invalid)

    def test_official_attempts_allow_identical_full_restart_but_never_replace_completion(self):
        from huntlora.freeze import write_freeze
        from huntlora.attempts import begin_attempt, finish_attempt, verify_official_attempt
        path = write_freeze(self.manifest, self.output)
        first_output = self.root / 'first'
        first = begin_attempt(path, 'base', first_output, 'settings-1')
        finish_attempt(first, 'failed')
        with self.assertRaises(ValueError):
            verify_official_attempt(first, first_output)
        with self.assertRaisesRegex(ValueError, 'restart'):
            begin_attempt(path, 'base', self.root / 'changed', 'settings-2', restart_from=first_output)
        second_output = self.root / 'second'
        second = begin_attempt(path, 'base', second_output, 'settings-1', restart_from=first_output)
        finish_attempt(second, 'completed')
        verify_official_attempt(second, second_output)
        with self.assertRaisesRegex(ValueError, 'completed'):
            begin_attempt(path, 'base', self.root / 'third', 'settings-1', restart_from=second_output)
        with self.assertRaises(FileExistsError):
            finish_attempt(second, 'failed')

    def test_shared_runner_records_one_failed_model_output_and_forbids_a_second_completed_arm(self):
        from huntlora.freeze import write_freeze
        from huntlora.dry_run import ControlledSource, run_evaluation
        rows = []
        for index in range(75):
            row = deepcopy(self.record)
            row['incident']['incident_id'] = f'FIX-TEST-{index:03d}'
            rows.append(row)
        test_path = self.dataset / 'data/test.jsonl'
        test_path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        digest = hashlib.sha256(test_path.read_bytes()).hexdigest()
        self.manifest['artifacts'][str(test_path)] = digest
        self.manifest['dataset']['audit']['source_sha256']['data/test.jsonl'] = digest
        self.manifest['inference']['max_input_tokens'] = 10000
        path = write_freeze(self.manifest, self.output)
        def source():
            value = ControlledSource(['malformed output'] * 75, TokenizerContract())
            value.kind = 'pretrained_model'
            value.metadata = deepcopy(self.source)
            return value
        kwargs = dict(provenance={'split': 'test', 'audit': self.manifest['dataset']['audit']},
                      freeze_manifest=path, experiment_id='fixture-lock', records_path=test_path, max_input_tokens=10000)
        output = self.root / 'official-fixture'
        result = run_evaluation(rows, self.catalog, TokenizerContract(), source(), output, **kwargs)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['counts']['complete_call_match'], 0)
        self.assertEqual(result['completed_records'], 75)
        with self.assertRaisesRegex(ValueError, 'completed'):
            run_evaluation(rows, self.catalog, TokenizerContract(), source(), self.root / 'rerun', **kwargs)

    def test_interrupted_attempt_is_preserved_and_can_only_restart_in_full(self):
        from huntlora.freeze import write_freeze
        from huntlora.attempts import begin_attempt, finish_attempt, verify_official_attempt
        path = write_freeze(self.manifest, self.output)
        first = begin_attempt(path, 'adapter', self.root / 'interrupted', 'same-settings')
        second = begin_attempt(path, 'adapter', self.root / 'restart', 'same-settings', restart_from=self.root / 'interrupted')
        with self.assertRaises(ValueError):
            verify_official_attempt(first, self.root / 'interrupted')
        self.assertEqual(json.loads((first / 'outcome.json').read_text())['status'], 'interrupted')
        with self.assertRaises(FileExistsError):
            finish_attempt(first, 'completed')
        finish_attempt(second, 'completed')

    def test_comparison_rejects_missing_lock_before_opening_predictions_or_records(self):
        from huntlora.comparison import compare_runs
        for arm in ('base', 'tuned'):
            folder = self.root / arm
            folder.mkdir()
            (folder / 'run.json').write_text(json.dumps({'source_kind': 'controlled_fixture', 'provenance': {'split': 'test'}}))
        with self.assertRaisesRegex(ValueError, 'freeze'):
            compare_runs(self.root / 'base', self.root / 'tuned', records_path=self.dataset / 'data/test.jsonl',
                         catalog_path='missing', family_metadata_path='missing', output_dir=self.root / 'comparison')
        self.assertFalse((self.root / 'comparison').exists())

    def test_misleading_fixture_split_does_not_allow_known_heldout_file_or_copy(self):
        from huntlora.comparison import compare_runs
        for arm in ('base', 'tuned'):
            folder = self.root / arm
            folder.mkdir()
            (folder / 'run.json').write_text(json.dumps({'source_kind': 'controlled_fixture',
                'evidence_kind': 'controlled_fixture', 'provenance': {'split': 'validation'}}))
        copied = self.root / 'renamed.jsonl'
        copied.write_bytes((self.dataset / 'data/test.jsonl').read_bytes())
        for records_path in (self.dataset / 'data/test.jsonl', copied):
            with self.subTest(path=records_path), self.assertRaisesRegex(ValueError, 'freeze'):
                compare_runs(self.root / 'base', self.root / 'tuned', records_path=records_path,
                    catalog_path='missing', family_metadata_path='missing', output_dir=self.root / 'comparison',
                    dataset_root=self.dataset)

    def test_verify_cli_missing_manifest_is_read_only_and_blocked(self):
        project = Path(__file__).resolve().parents[1]
        result = subprocess.run([__import__('sys').executable, '-m', 'huntlora.freeze', 'verify', '--manifest',
                                 str(self.root / 'missing/freeze_manifest.json')], cwd=project, text=True, capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn('BLOCKED', result.stdout)
        self.assertFalse((self.root / 'missing').exists())

    def test_missing_software_and_partial_nested_settings_block_readiness(self):
        from huntlora.freeze import write_freeze
        for changes in ({'software': {'huntlora_nonexistent_package': '1'}},
                        {'metrics': {'primary': 'complete_call_accuracy'}},
                        {'inference': self.manifest['inference'] | {'max_input_tokens': '4096'}}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'BLOCKED'):
                write_freeze(self.manifest | changes, self.output)
        self.assertFalse(self.output.exists())

    def test_equivalent_protocol_with_new_identity_cannot_repeat_completed_arm(self):
        from huntlora.freeze import write_freeze, prior_test_attempts
        from huntlora.attempts import begin_attempt, finish_attempt
        path = write_freeze(self.manifest, self.output)
        first = begin_attempt(path, 'base', self.root / 'first', 'same-settings')
        finish_attempt(first, 'completed')
        changed_identity = self.manifest | {'experiment_id': 'renamed-lock'}
        with self.assertRaisesRegex(ValueError, 'exposure'):
            write_freeze(changed_identity, self.output.parent / 'renamed-lock')
        changed_identity['test_exposure'] = dict(prior_attempts=prior_test_attempts(self.root),
                                                 disclosure='Synthetic fixture exposure only')
        # Low-level publication is immutable too; attempt protection is content-bound.
        renamed = write_freeze(changed_identity, self.output.parent / 'renamed-lock')
        with self.assertRaisesRegex(ValueError, 'completed'):
            begin_attempt(renamed, 'base', self.root / 'second', 'same-settings')

    def test_attempt_lock_is_released_when_reserving_process_is_terminated(self):
        from huntlora.freeze import write_freeze, protocol_identity
        from huntlora.attempts import begin_attempt
        path = write_freeze(self.manifest, self.output)
        root = self.root / 'artifacts/test_attempts' / protocol_identity(self.manifest) / 'base'
        root.mkdir(parents=True)
        # A real child process acquires the OS lock and exits abruptly; no model.
        code = ('from pathlib import Path; import os; from huntlora.attempts import attempt_lock; '
                f'root=Path({str(root)!r}); '
                '\nwith attempt_lock(root): os._exit(0)')
        subprocess.run([__import__('sys').executable, '-c', code], check=True)
        attempt = begin_attempt(path, 'base', self.root / 'after-crash', 'same-settings')
        self.assertTrue((attempt / 'attempt.json').exists())


class TestAccessTests(unittest.TestCase):
    def test_test_run_without_lock_stops_before_predicting_or_creating_output(self):
        from huntlora.dry_run import ControlledSource, run_evaluation
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'attempt'
            source = ControlledSource([], TokenizerContract())
            with self.assertRaisesRegex(ValueError, 'freeze'):
                run_evaluation([synthetic_record()], [], TokenizerContract(), source,
                               output, provenance={'split': 'test'})
            self.assertEqual(source.position, 0)
            self.assertFalse(output.exists())

    def test_misleading_validation_name_does_not_allow_unrecognized_model_records(self):
        from huntlora.dry_run import ControlledSource, run_evaluation
        with tempfile.TemporaryDirectory() as tmp:
            source = ControlledSource([], TokenizerContract())
            source.kind = 'pretrained_model'
            source.metadata = {'actual_model_inference': True}
            output = Path(tmp) / 'attempt'
            (Path(tmp) / 'data').mkdir()
            for split in ('train', 'validation'):
                (Path(tmp) / f'data/{split}.jsonl').write_bytes(b'')
            with self.assertRaisesRegex(ValueError, 'freeze|development'):
                run_evaluation([synthetic_record()], [], TokenizerContract(), source, output,
                               provenance={'split': 'validation'}, dataset_root=tmp)
            self.assertEqual(source.position, 0)
            self.assertFalse(output.exists())

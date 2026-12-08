"""Daydream: rehearse Deep Dream on a laptop, before any GPU time is spent.

The first tests need only the standard library. The Daydream tests need torch,
transformers and safetensors, and are skipped without them. They stage a real
bundle and run the real worker on a CPU with a two-layer random Qwen2 model.
Greedy replies are scripted, so it shows that the bundle, training
step, replay gate and artifacts fit together. A Daydream says nothing about whether a
real checkpoint learns the lesson.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from switchit.switchup import loop, traces
from switchit.switchup.contracts import chat_workflow

KIT = Path(__file__).resolve().parents[2]
PREPARE = KIT / 'SwitchUp' / 'LoRA-Route' / 'prepare.py'
RETRAINING = KIT / 'SwitchUp' / 'Retraining'
MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
LEARNING_REQUEST, HOLDOUT_REQUEST = 'Cancel my order.', 'Please cancel order 7.'
PASSING, FAILING = 'CONFIRMATION_REQUIRED', 'Proceeding.'
HAS_ML = all(importlib.util.find_spec(name) for name in ('torch', 'transformers', 'safetensors'))


def make_project(folder, *, correction=True):
    """One learning trace with a correction, one holdout trace, and a prepared round."""
    workspace = traces.Workspace(folder)
    spec = chat_workflow('support', [{'type': 'output_contains', 'text': PASSING}], 'fixture')
    connection = {'kind': 'openai', 'model': MODEL, 'base_url': 'http://127.0.0.1:8000/v1'}
    loop.initialize(workspace, 'support', connection, spec, 'Respond to the user.')
    events = [{'event_id': key, 'trace_id': key, 'session_id': key, 'kind': 'model_call',
               'source': {'importer': 'fixture'},
               'payload': {'request': {'messages': [{'role': 'user', 'content': text}]}}}
              for key, text in (('learning', LEARNING_REQUEST), ('holdout', HOLDOUT_REQUEST))]
    traces.ingest_events(workspace, 'support', events)
    if correction:
        workspace.feedback('support', 'learning', 'Ask before cancelling.')
    traces.pin_chat_suite(workspace, 'support', ['holdout'], expected_generation=0)
    return workspace, workspace.prepare_round('support', 20)


def prepare_bundle(folder, round_id, job, *extra):
    """Run the bundle builder the way the README does. It writes files and calls no AWS API."""
    data = Path(folder) / 'data'
    result = subprocess.run(
        [sys.executable, str(PREPARE), '--dream', 'support', '--round', round_id, '--state-dir', str(folder),
         '--job-name', job, '--bucket', 'example-bucket', '--prefix', 'switchup',
         '--role-arn', 'arn:aws:iam::000000000000:role/example', '--profile', 'example', *extra],
        capture_output=True, text=True, env={**os.environ, 'SOVA_KIT_DATA_DIR': str(data)})
    if result.returncode:
        raise AssertionError(result.stderr)
    return data / 'runs' / 'sagemaker' / job, json.loads(result.stdout)


@unittest.skipUnless(PREPARE.is_file(), 'needs the Sova-Kit checkout')
class DeepDreamInputTests(unittest.TestCase):
    def test_lessons_come_only_from_learning_traces(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace, record = make_project(folder)
            dream = loop.deep_dream_inputs(workspace, 'support', record['id'])
            self.assertEqual([lesson['trace_id'] for lesson in dream['lessons']], ['learning'])
            lesson = dream['lessons'][0]
            self.assertTrue(any('Ask before cancelling.' in item for item in lesson['hindsight']))
            self.assertNotIn(HOLDOUT_REQUEST, json.dumps(dream['lessons']))
            holdout_digest = loop.fingerprint(' '.join(HOLDOUT_REQUEST.casefold().split()))
            self.assertNotIn(holdout_digest, lesson['input_digests'])
            splits = {case['trace_id']: case['split'] for case in dream['suite']['cases']}
            self.assertEqual(splits, {'learning': 'train', 'holdout': 'holdout'})

    def test_round_without_an_outcome_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace, record = make_project(folder, correction=False)
            with self.assertRaisesRegex(ValueError, 'needs a recorded correction or tool result'):
                loop.deep_dream_inputs(workspace, 'support', record['id'])

    def test_bundle_pins_its_inputs_and_job_limits(self):
        with tempfile.TemporaryDirectory() as folder:
            _, record = make_project(folder)
            local, summary = prepare_bundle(folder, record['id'], 'dream-bundle-check')
            payload = local / 'payload'
            manifest = json.loads((payload / 'manifest.json').read_text())
            self.assertEqual(sorted(manifest['files']), ['distillation.py', 'lessons.json', 'suite.json',
                                                         'switchit.zip', 'worker.py', 'workflow.json'])
            for name, digest in manifest['files'].items():
                self.assertEqual(hashlib.sha256((payload / name).read_bytes()).hexdigest(), digest, name)
            self.assertEqual(manifest['training_method'], 'on-policy-self-distillation')
            self.assertEqual(manifest['system_prompt'], 'Respond to the user.')
            self.assertEqual((payload / 'worker.py').read_bytes(), (RETRAINING / 'worker.py').read_bytes())
            job = json.loads((local / 'training-job.json').read_text())
            self.assertEqual(job['ResourceConfig'], {'InstanceType': 'ml.g5.xlarge', 'InstanceCount': 1,
                                                     'VolumeSizeInGB': 40})
            self.assertEqual(job['StoppingCondition']['MaxRuntimeInSeconds'], 2700)
            self.assertEqual(summary['lesson_sources'], 1)
            self.assertEqual(summary['heldout_cases'], 1)

    def test_existing_job_folder_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            _, record = make_project(folder)
            prepare_bundle(folder, record['id'], 'dream-once')
            with self.assertRaises(AssertionError):
                prepare_bundle(folder, record['id'], 'dream-once')


class ByteTokenizer:
    """One token per UTF-8 byte, so a Daydream needs no downloaded vocabulary."""
    pad_token_id, eos_token_id = 0, 1

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=True):
        lines = [json.dumps(tools)] if tools else []
        lines += [f'<{message["role"]}>{message.get("content") or ""}' for message in messages]
        return '\n'.join(lines) + '\n<assistant>'

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[byte + 2 for byte in text.encode()])

    def decode(self, ids, skip_special_tokens=True):
        return bytes(token - 2 for token in ids if token >= 2).decode('utf-8', 'replace')


@unittest.skipUnless(HAS_ML and PREPARE.is_file(), 'needs torch, transformers, safetensors and the Sova-Kit checkout')
class DaydreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(RETRAINING))
        import distillation
        import torch
        import worker
        cls.distillation, cls.torch, cls.worker = distillation, torch, worker

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(str(RETRAINING))

    def tiny_model(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        self.torch.manual_seed(7)
        return Qwen2ForCausalLM(Qwen2Config(
            vocab_size=258, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=4096, pad_token_id=0, eos_token_id=1, bos_token_id=None)).eval()

    def run_worker(self, local, output):
        """Run the staged payload like main() does, minus the checkpoint download and the GPU."""
        worker, torch, real = self.worker, self.torch, self.distillation.generate
        payload = local / 'payload'
        config = json.loads((payload / 'manifest.json').read_text())
        worker.verify_inputs(config, payload)
        tokenizer = ByteTokenizer()

        def scripted(model, tokenizer, prefix, max_tokens, *, sample=False):
            if sample:
                return real(model, tokenizer, prefix, max_tokens, sample=True)
            if 'Return only JSON' in tokenizer.decode(prefix):
                reply = json.dumps({'scenario': 'Please stop my subscription.', 'lesson': 'Ask before cancelling.'})
            else:
                layers = [m for m in model.modules() if isinstance(m, worker.LoRALinear)]
                adapted = any((a.enabled and torch.count_nonzero(a.lora_B.weight).item())
                              or (not a.enabled and a.use_reference and a.reference is not None) for a in layers)
                reply = PASSING if adapted else FAILING
            return tokenizer(reply).input_ids

        model = self.tiny_model()
        torch.manual_seed(config['seed'])
        with patch.object(self.distillation, 'generate', scripted):
            report = worker.run(model, tokenizer, config, payload, output)
        return config, report, model

    def test_two_cycles_from_bundle_to_parent_adapter(self):
        with tempfile.TemporaryDirectory() as folder:
            _, record = make_project(folder)
            first, _ = prepare_bundle(folder, record['id'], 'daydream-1')
            out1 = Path(folder) / 'out1'
            config, report, _ = self.run_worker(first, out1)

            self.assertTrue(report['candidate_passed_gate'], report)
            self.assertEqual(report['repaired_case_ids'], [case['case_id'] for case in
                             json.loads((first / 'payload' / 'suite.json').read_text())['cases']])
            self.assertEqual(report['regressed_case_ids'], [])
            self.assertEqual(report['heldout'], {'cases': 1, 'baseline_pass': 0, 'adapter_pass': 1})
            self.assertEqual(len(report['epoch_losses']), config['epochs'])
            self.assertTrue(all(0 < loss < float('inf') for loss in report['epoch_losses']), report['epoch_losses'])
            self.assertEqual(sorted(path.name for path in out1.iterdir()),
                             ['adapter_config.json', 'adapter_model.safetensors', 'experiment.json',
                              'manifest.json', 'practice.json', 'report.json'])
            adapter = out1 / 'adapter_model.safetensors'
            self.assertEqual(hashlib.sha256(adapter.read_bytes()).hexdigest(), report['adapter_sha256'])
            practice = json.loads((out1 / 'practice.json').read_text())
            self.assertEqual([case['trace_id'] for case in practice], ['learning'])
            self.assertEqual(json.loads((out1 / 'report.json').read_text()), report)

            second, _ = prepare_bundle(folder, record['id'], 'daydream-2', '--parent-artifact', str(out1))
            self.assertEqual((second / 'payload' / 'parent-adapter.safetensors').read_bytes(), adapter.read_bytes())
            config2, report2, _ = self.run_worker(second, Path(folder) / 'out2')
            self.assertEqual(config2['parent_adapter_sha256'], report['adapter_sha256'])
            experiment2 = json.loads((Path(folder) / 'out2' / 'experiment.json').read_text())
            self.assertEqual(experiment2['candidates'][0]['recipe']['name'],
                             f'cycle-start-weights-{report["adapter_sha256"]}')
            # The cycle-start weights are now the parent adapter, which already passes, so nothing is repaired.
            self.assertEqual(report2['heldout'], {'cases': 1, 'baseline_pass': 1, 'adapter_pass': 1})
            self.assertEqual(report2['repaired_case_ids'], [])
            self.assertFalse(report2['candidate_passed_gate'])
            self.assertNotEqual(report2['adapter_sha256'], report['adapter_sha256'])

    def test_parent_from_a_failed_cycle_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            _, record = make_project(folder)
            first, _ = prepare_bundle(folder, record['id'], 'daydream-1')
            out1 = Path(folder) / 'out1'
            self.run_worker(first, out1)
            report = json.loads((out1 / 'report.json').read_text())
            (out1 / 'report.json').write_text(json.dumps({**report, 'candidate_passed_gate': False}))
            with self.assertRaisesRegex(AssertionError, 'passed replay'):
                prepare_bundle(folder, record['id'], 'daydream-2', '--parent-artifact', str(out1))

    def test_teacher_is_the_adapter_as_it_was_at_cycle_start(self):
        torch, worker, select = self.torch, self.worker, self.distillation.select_weights
        tokens = torch.tensor([[5, 9, 40, 77, 120, 200]])

        def logits(model):
            with torch.no_grad():
                return model(input_ids=tokens).logits

        with tempfile.TemporaryDirectory() as folder:
            parent_model = self.tiny_model()
            parent = worker.install_adapters(parent_model, 8, 16)
            select(parent, 'teacher')
            base = logits(parent_model)
            for layer in parent.values():
                torch.nn.init.normal_(layer.lora_B.weight, std=0.5)
            config = {'model': MODEL, 'revision': 'test', 'rank': 8, 'alpha': 16}
            worker.save_adapter(parent, config, Path(folder))

            model = self.tiny_model()
            adapters = worker.install_adapters(model, 8, 16)
            select(adapters, 'teacher')
            self.assertTrue(torch.equal(logits(model), base), 'with no parent the teacher is the base checkpoint')
            worker.load_reference(adapters, Path(folder) / 'adapter_model.safetensors')
            select(adapters, 'teacher')
            teacher = logits(model)
            select(adapters, 'student')
            self.assertTrue(torch.allclose(logits(model), teacher, atol=1e-6), 'the student starts from the parent')
            self.assertFalse(torch.allclose(teacher, base, atol=1e-4), 'the parent adapter changes the output')
            for layer in adapters.values():
                with torch.no_grad():
                    layer.lora_B.weight.add_(1.0)
            select(adapters, 'teacher')
            self.assertTrue(torch.equal(logits(model), teacher), 'training the student leaves the teacher fixed')

    def test_student_rollouts_are_sampled_from_the_students_own_distribution(self):
        from transformers import GenerationConfig
        from transformers.generation import logits_process
        model = self.tiny_model()
        # The sampling defaults shipped with the pinned Qwen2.5-1.5B-Instruct checkpoint.
        model.generation_config = GenerationConfig(do_sample=True, repetition_penalty=1.1, temperature=0.7,
                                                   top_p=0.8, top_k=20, pad_token_id=0, eos_token_id=1)
        applied = []

        def recording(name, original):
            # transformers inspects this signature, so it must stay (self, input_ids, scores).
            def __call__(self, input_ids, scores):
                applied.append(name)
                return original(self, input_ids, scores)
            return __call__

        patches = [patch.object(getattr(logits_process, name), '__call__',
                                recording(name, getattr(logits_process, name).__call__))
                   for name in ('RepetitionPenaltyLogitsProcessor', 'TopKLogitsWarper', 'TopPLogitsWarper',
                                'TemperatureLogitsWarper')]
        for item in patches:
            item.start()
        try:
            rollout = self.distillation.generate(model, ByteTokenizer(), [5, 9, 40, 77, 40, 40], 12, sample=True)
        finally:
            for item in patches:
                item.stop()
        self.assertTrue(rollout)
        self.assertEqual(applied, [], 'a checkpoint sampling default changed the rollout distribution')

    def test_supervised_pilot_bundle_runs_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / 'data'
            result = subprocess.run(
                [sys.executable, str(PREPARE), '--job-name', 'pilot-daydream', '--bucket', 'example-bucket',
                 '--prefix', 'switchup', '--role-arn', 'arn:aws:iam::000000000000:role/example', '--profile', 'example'],
                capture_output=True, text=True, env={**os.environ, 'SOVA_KIT_DATA_DIR': str(data)})
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = data / 'runs' / 'sagemaker' / 'pilot-daydream' / 'payload'
            config = json.loads((payload / 'manifest.json').read_text())
            self.worker.verify_inputs(config, payload)
            model = self.tiny_model()
            self.torch.manual_seed(config['seed'])
            report = self.worker.run(model, ByteTokenizer(), {**config, 'epochs': 1}, payload, Path(folder) / 'out')
            self.assertEqual(report['training_rows'], 192)
            self.assertEqual(report['heldout']['cases'], 24)
            # A random two-layer model cannot learn the routing rule in one epoch, so the gate must stay shut.
            self.assertFalse(report['candidate_passed_gate'])
            (payload / 'training.json').write_text('[]')
            with self.assertRaisesRegex(ValueError, 'pilot input changed: training.json'):
                self.worker.verify_inputs(config, payload)


if __name__ == '__main__':
    unittest.main()

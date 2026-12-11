"""Track B repair: pure helpers always; tiny random Qwen3 checks on explicit opt-in."""
import json
import os
from pathlib import Path
import random
import tempfile
import unittest

from kvverify.data import Example
try:
    from kvverify import doc_repair as D
except ModuleNotFoundError:  # torch is optional for the offline suite
    D = None


def article(doc, questions, length=420, seed=0):
    rng = random.Random(seed)
    words = ['ship', 'river', 'lamp', 'stone', 'quiet', 'north', 'glass', 'field', 'ember', 'tide']
    text = ' '.join(rng.choice(words) for _ in range(length//5))
    return [Example(f'{doc}:q{q}', doc, text, f'What is item {q}?',
                    {'A': 'alpha', 'B': 'beta', 'C': 'gamma', 'D': 'delta'}, 'ABCD'[q % 4], 'calibration')
            for q in range(questions)]


@unittest.skipIf(D is None, 'torch is not installed')
class PureHelperTests(unittest.TestCase):
    def test_article_split_is_document_disjoint_and_seeded(self):
        rows = [e for d in range(10) for e in article(f'doc-{d}', 3, seed=d)]
        train, valid = D.split_by_article(rows, 3, 19)
        self.assertEqual(len({e.document_id for e in valid}), 3)
        self.assertFalse({e.document_id for e in train} & {e.document_id for e in valid})
        self.assertEqual(D.split_by_article(rows, 3, 19), (train, valid))
        with self.assertRaises(ValueError):
            D.split_by_article(rows, 10, 19)

    def test_sampler_visits_every_question_before_repeating(self):
        rows = [e for d in range(2) for e in article(f'doc-{d}', 5, seed=d)]
        sampler = D.ArticleQuestionSampler(rows, 19)
        seen = {}
        for _ in range(40):
            picks = sampler.next(2)
            self.assertEqual(len({p.document_id for p in picks}), 1)
            self.assertEqual(len({p.id for p in picks}), len(picks))
            for p in picks:
                seen[p.id] = seen.get(p.id, 0)+1
        self.assertEqual(len(seen), 10)
        usage = sampler.consumption()
        self.assertEqual(usage['distinct_questions_used'], 10)
        self.assertEqual(usage['question_draws'], 80)
        self.assertLessEqual(max(seen.values())-min(seen.values()), 10)

    def test_pick_per_article(self):
        rows = [e for d in range(4) for e in article(f'doc-{d}', 5, seed=d)]
        chosen = D.pick_per_article(rows, 2, 19)
        self.assertEqual(len(chosen), 8)
        self.assertEqual(chosen, D.pick_per_article(rows, 2, 19))

    def test_cluster_bootstrap_and_paired_rows(self):
        rows = [{'document_id': f'd{i//2}', 'variant': v, 'id': str(i), 'decision_correct': c}
                for i in range(40) for v, c in (('native', i % 2 == 0), ('new', i % 4 == 0))]
        native = D.bootstrap([r for r in rows if r['variant'] == 'native'], lambda r: float(r['decision_correct']))
        self.assertAlmostEqual(native['estimate'], .5)
        self.assertEqual(native['clusters'], 20)
        diff = D.bootstrap(D.paired_rows(rows, 'new'), lambda r: r['difference'])
        self.assertAlmostEqual(diff['estimate'], -.25)
        self.assertLessEqual(diff['ci95'][0], diff['estimate'])
        self.assertGreaterEqual(diff['ci95'][1], diff['estimate'])


class CharTokenizer:
    is_fast = True
    special_tokens_map = {'eos_token': '\x7f'}

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        value = {'input_ids': [ord(c) % 127 for c in text]}
        if return_offsets_mapping:
            value['offset_mapping'] = [(i, i+1) for i in range(len(text))]
        return value

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(chr(i) for i in ids if not (skip_special_tokens and i == 127))

    def get_vocab(self):
        return {chr(i): i for i in range(128)}

    def apply_chat_template(self, messages, **kwargs):
        return 'user:\n'+messages[0]['content']+'\nassistant:\n'


@unittest.skipUnless(os.environ.get('KVVERIFY_TORCH_SMOKE') == '1', 'Explicit tiny CPU smoke opt-in')
class TinyModelTests(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from kvverify.hf_backend import DenseRuntime
        torch.manual_seed(7)
        torch.set_num_threads(2)
        self.torch = torch

        def model(layers):
            c = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=48, num_hidden_layers=layers,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                            max_position_embeddings=4096, attention_dropout=0., use_sliding_window=False,
                            eos_token_id=127, rope_theta=10000.)
            c._attn_implementation = 'sdpa'
            return Qwen3ForCausalLM(c).float().eval().requires_grad_(False)
        self.source, self.target = model(3), model(4)
        self.runtime = DenseRuntime(self.source, self.target, CharTokenizer())
        self.same = DenseRuntime(self.target, self.target, CharTokenizer())

    def identity(self, runtime):
        from kvverify.affine_cache import AffineCacheMapper
        h, d, layers = runtime.target_geometry
        m = AffineCacheMapper({'source_geometry': list(runtime.source_geometry), 'target_geometry': [h, d, layers],
                               'source_layers': list(range(layers)), 'head_mixing': True})
        with self.torch.no_grad():
            m.weight.copy_(self.torch.eye(h*d).repeat(2, layers, 1, 1))
            m.bias.zero_()
        return m.eval()

    def test_identity_map_with_native_prefix_reproduces_native_cache_and_logits(self):
        torch = self.torch
        r = self.same
        e = article('doc-x', 1, length=700)[0]
        item = D.prepare(r, e)
        self.assertGreater(len(item['prefix']), D.NATIVE_PREFIX)
        rows = D.legacy(D.forward(r.target, item['prefix']).past_key_values)
        head = D.legacy(D.forward(r.target, item['prefix'][:D.NATIVE_PREFIX]).past_key_values)
        mapped = D.map_document(self.identity(r), rows, r.source, r.target, start=D.NATIVE_PREFIX, native_rows=head)
        for (a, b), (c, d) in zip(mapped, rows):
            self.assertLess(float((a-c).abs().max()), 1e-4)
            self.assertLess(float((b-d).abs().max()), 1e-6)
        mappers = {'ident': self.identity(r)}
        _, logits, timing = D.cold_first(r, 'ident', item, mappers)
        _, native, _ = D.cold_first(r, 'native', item, mappers)
        self.assertLess(D.kl_full(native, logits), 1e-6)
        self.assertEqual(timing['imported_tokens'], len(item['prefix'])-D.NATIVE_PREFIX)
        self.assertEqual(timing['native_prefix_tokens'], D.NATIVE_PREFIX)
        self.assertEqual(timing['target_tokens'], len(item['suffix'])+D.NATIVE_PREFIX)
        self.assertGreaterEqual(timing['ttft_ms'], timing['source_prefill_ms']+timing['map_ms']+timing['target_ms'])
        _, split, _ = D.cold_first(r, 'native_split', item, mappers)
        self.assertLess(D.kl_full(native, split), 1e-6)

    def test_zero_map_changes_logits(self):
        r = self.same
        item = D.prepare(r, article('doc-z', 1, length=700)[0])
        m = self.identity(r)
        with self.torch.no_grad():
            m.weight.zero_()
        _, logits, _ = D.cold_first(r, 'zero', item, {'zero': m})
        _, native, _ = D.cold_first(r, 'native', item, {})
        self.assertGreater(D.kl_full(native, logits), 1e-6)

    def test_moments_error_formula_and_recovery(self):
        torch = self.torch
        r = self.runtime
        candidates = D.candidate_layers([0, 1, 1, 2], 3)
        train = D.RidgeMoments(r.target_geometry, candidates, 3, 'cpu')
        valid = D.RidgeMoments(r.target_geometry, candidates, 3, 'cpu')
        e1, e2 = article('a', 1, 700, 1)[0], article('b', 1, 700, 2)[0]
        for moments, e in ((train, e1), (valid, e2)):
            prefix = D.prepare(r, e)['prefix']
            s = D.legacy(D.forward(r.source, prefix).past_key_values)
            t = D.legacy(D.forward(r.target, prefix).past_key_values)
            moments.update(s, t, r.source, r.target, list(range(D.NATIVE_PREFIX, len(prefix))))
        w, b = train.solve(0, 1, 0, 1e-3)
        analytic = valid.error(0, 1, 0, w, b)
        # direct computation on the validation tokens
        prefix = D.prepare(r, e2)['prefix']
        s = D.legacy(D.forward(r.source, prefix).past_key_values)
        t = D.legacy(D.forward(r.target, prefix).past_key_values)
        from kvverify.hf_backend import unrotate
        idx = torch.arange(D.NATIVE_PREFIX, len(prefix))
        x = unrotate(s[candidates[0][1]][0], r.source, True).index_select(-2, idx)[0].transpose(0, 1).reshape(len(idx), -1).double()
        y = unrotate(t[1][0], r.target, True).index_select(-2, idx)[0].transpose(0, 1).reshape(len(idx), -1).double()
        direct = float(((y-x@w-b)**2).sum()/((y-y.mean(0))**2).sum())
        self.assertAlmostEqual(analytic, direct, places=6)
        mapper, report = D.assemble(train, valid, 1e-3, {'calibration_ids': []}, r.target_geometry, r.source_geometry)
        self.assertEqual(len(report['layers']), 4)
        self.assertLessEqual(report['mean_heldout_kv_error_selected'], report['mean_heldout_kv_error_aligned']+1e-12)
        self.assertEqual(mapper.manifest['native_prefix_policy'], str(D.NATIVE_PREFIX))

    def test_distillation_reaches_mapper_only(self):
        r = self.runtime
        from kvverify.affine_cache import AffineCacheMapper
        h, d, layers = r.target_geometry
        m = AffineCacheMapper({'source_geometry': list(r.source_geometry), 'target_geometry': [h, d, layers],
                               'source_layers': [0, 1, 1, 2], 'head_mixing': True})
        with self.torch.no_grad():
            m.weight.copy_(self.torch.eye(h*d).repeat(2, layers, 1, 1)*.5)
            m.bias.zero_()
        m.requires_grad_(True)
        optimizer = self.torch.optim.Adam(m.parameters(), lr=1e-3)
        rows = article('doc-t', 3, 700, 3)
        items = [D.prepare(r, e) for e in rows]
        before = m.weight.detach().clone()
        record = D.train_step(r, m, optimizer, items)
        self.assertGreater(record['grad_norm'], 0)
        self.assertGreater(float((m.weight-before).abs().max()), 0)
        self.assertTrue(all(p.grad is None for p in r.target.parameters()))
        self.assertTrue(all(not p.requires_grad for p in r.source.parameters()))

    def test_layerwise_gradient_equals_one_shot_gradient(self):
        torch = self.torch
        r = self.runtime
        from kvverify.affine_cache import AffineCacheMapper
        h, d, layers = r.target_geometry
        m = AffineCacheMapper({'source_geometry': list(r.source_geometry), 'target_geometry': [h, d, layers],
                               'source_layers': [0, 1, 1, 2], 'head_mixing': True})
        g = torch.Generator().manual_seed(5)
        with torch.no_grad():
            m.weight.copy_(torch.eye(h*d).repeat(2, layers, 1, 1)*.7+torch.randn(m.weight.shape, generator=g)*.02)
            m.bias.copy_(torch.randn(m.bias.shape, generator=g)*.01)
        m.requires_grad_(True)
        items = [D.prepare(r, e) for e in article('doc-g', 3, 700, 4)]
        loss, _ = D.accumulate_gradient(r, m, items)
        staged = [p.grad.detach().clone() for p in m.parameters()]
        m.zero_grad(set_to_none=True)
        # Reference: one graph over the whole mapping and every question.
        prefix = items[0]['prefix']
        with torch.inference_mode():
            source = D.legacy(D.forward(r.source, prefix).past_key_values)
        native, teachers = D.teacher_logprobs(r, prefix, [i['suffix'] for i in items])
        source = [(k.clone(), v.clone()) for k, v in source]
        native = [(k[:, :, :D.NATIVE_PREFIX].clone(), v[:, :, :D.NATIVE_PREFIX].clone()) for k, v in native]
        rows = D.map_document(m, source, r.source, r.target, start=D.NATIVE_PREFIX, native_rows=native)
        losses = [D.distillation_loss(D.forward(r.target, i['suffix'], D.make_cache(rows), all_logits=True,
                                                grad=True).logits[0], t.clone())[0]
                  for i, t in zip(items, teachers)]
        reference = torch.stack(losses).mean()
        reference.backward()
        self.assertAlmostEqual(loss, float(reference), places=5)
        for a, b in zip(staged, (p.grad for p in m.parameters())):
            self.assertTrue(torch.allclose(a, b, rtol=1e-4, atol=1e-6), float((a-b).abs().max()))

    def test_repair_pipeline_end_to_end_tiny(self):
        import cloud.track_b_worker as W
        from kvverify.hf_backend import RidgeMapper
        from kvverify.train_mapper import NeuralMapper
        r = self.runtime
        train = [e for d in range(6) for e in article(f'quality:{d}', 4, 600, d)]
        dev = [Example(f'dev:{i}', f'dev-doc:{i}', e.context+' dev', e.question, e.choices, e.answer, 'eval')
               for i, e in enumerate(article('devsrc', 4, 650, 99))]
        cnli = [Example(f'cnli:{i}', 'cnli-doc', 'contract '*80, f'Hypothesis {i}?',
                        {'A': 'Entailment', 'B': 'Contradiction', 'C': 'NotMentioned'}, 'C', 'eval') for i in range(3)]
        old_cal = article('old-doc', 2, 300, 50)
        ridge = r.fit(old_cal, prefix_tokens=64)
        neural = NeuralMapper.from_ridge(ridge, r.target, rank=2)
        neural.manifest['weights_sha256'] = 'tiny'
        ridge.manifest['weights_sha256'] = 'tiny'
        config = {'seed': 19, 'validation_articles': 2, 'validation_per_article': 2, 'max_prompt_tokens': 4000,
                  'max_eval_prompt_tokens': 4000, 'calibration_max_prefix_tokens': 4000,
                  'calibration_positions_per_article': 64, 'alphas': [1e-3, 1e-1], 'learning_rate': 1e-3,
                  'questions_per_step': 2, 'train_steps': 3, 'validate_every': 2, 'train_max_seconds': 60,
                  'reserve_eval_seconds': 0, 'reserve_tail_seconds': 0, 'freegen_tokens': 3,
                  'native_gate': {'min_accuracy': 0., 'min_split_agreement': .9},
                  'mapped_arms': ['old_ridge', 'old_neural', 'ridge', 'new'],
                  'timing_arms': ['native', 'source', 'old_neural', 'ridge', 'new'], 'timing_repeats': 2,
                  'success_bar': {'candidate': 'new', 'quality_margin': -.03, 'speedup_above': 1.,
                                  'metric': 'decision_correct'}}
        with tempfile.TemporaryDirectory() as tmp:
            W.OUT = Path(tmp)
            W.CONFIG = {}
            verdict = W.repair_pipeline(r, config, train, dev, cnli,
                                        {'old_ridge': ridge, 'old_neural': neural.eval()})
            self.assertIn(verdict['overall'], ('pass', 'fail'))
            quality = json.loads((Path(tmp)/'quality/summary.json').read_text())
            for arm in ['native', 'native_split', 'source', 'old_ridge', 'old_neural', 'ridge', 'new']:
                self.assertEqual(quality[arm]['planned'], 4, arm)
                self.assertEqual(quality[arm]['errors'], 0, arm)
            self.assertEqual(quality['native_split']['native_decision_agreement'], 1.)
            timing = json.loads((Path(tmp)/'timing/summary.json').read_text())
            self.assertEqual(timing['new']['items'], 4)
            self.assertIn('median_paired_speedup_vs_native', timing['new'])
            training = json.loads((Path(tmp)/'training/summary.json').read_text())
            self.assertEqual(training['completed_updates'], 3)
            self.assertGreater(training['question_consumption']['distinct_questions_used'], 1)
            frozen = json.loads((Path(tmp)/'frozen-selection.json').read_text())
            self.assertIn('new_weights_sha256', frozen)
            cn = json.loads((Path(tmp)/'contractnli/summary.json').read_text())
            self.assertEqual(cn['items_evaluated'], 3)
            selection = json.loads((Path(tmp)/'ridge-selection.json').read_text())
            self.assertEqual(len(selection['candidates']), 2)
            rows = [json.loads(x) for x in (Path(tmp)/'quality/quality-rows.jsonl').read_text().splitlines()]
            self.assertTrue(all(x['status'] == 'ok' for x in rows))
            new_rows = [x for x in rows if x['variant'] == 'new']
            self.assertTrue(all(x['native_prefix_tokens'] == D.NATIVE_PREFIX for x in new_rows))
            old_rows = [x for x in rows if x['variant'] == 'old_neural']
            self.assertTrue(all(x['native_prefix_tokens'] == 0 and x['imported_tokens'] == x['document_prefix_tokens'] for x in old_rows))


if __name__ == '__main__':
    unittest.main()


class LedgerAndBundleTests(unittest.TestCase):
    def test_ledger_rule_counts_running_worst_case_and_finished_estimates(self):
        from cloud import track_b_submit as S
        data = {'stop_at_usd': 45, 'jobs': [
            {'track': 'A', 'job_name': 'a1', 'status': 'running', 'worst_case_usd': 10, 'estimated_usd': None},
            {'track': 'B', 'job_name': 'b1', 'status': 'completed', 'worst_case_usd': 4, 'estimated_usd': 1.0}]}
        self.assertAlmostEqual(S.committed(data), 11.0)
        check = S.check_budget(data, 5.)
        self.assertAlmostEqual(check['global_after_launch_usd'], 16.)
        self.assertAlmostEqual(check['track_b_worst_case_after_launch_usd'], 9.)
        with self.assertRaisesRegex(RuntimeError, 'Ledger rule'):
            S.check_budget(data, 34.5)
        with self.assertRaisesRegex(RuntimeError, 'Track B'):
            S.check_budget({'stop_at_usd': 100, 'jobs': data['jobs']}, 21.5)

    def test_request_is_bounded_spot_training_job(self):
        from cloud import track_b_submit as S
        request = S.build_request('sova-kvb-probe-x', 'ml.g5.2xlarge', 3600, True)
        self.assertEqual(request['StoppingCondition']['MaxRuntimeInSeconds'], 3600)
        self.assertGreaterEqual(request['StoppingCondition']['MaxWaitTimeInSeconds'], 3600)
        self.assertTrue(request['EnableManagedSpotTraining'])
        self.assertIn('@sha256:', request['AlgorithmSpecification']['TrainingImage'])
        self.assertIn('us-east-1', request['AlgorithmSpecification']['TrainingImage'])
        config = S.config_for('repair', 7200, {})
        self.assertEqual(config['success_bar']['quality_margin'], -.03)
        self.assertEqual(config['success_bar']['speedup_above'], 1.0)


@unittest.skipUnless(os.environ.get('KVVERIFY_TORCH_SMOKE') == '1', 'Explicit tiny CPU smoke opt-in')
class ProbeSummaryTests(unittest.TestCase):
    def test_probe_summary_from_real_tiny_probe(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from kvverify.boundary_probe import run_probe
        from kvverify.hf_backend import DenseRuntime
        import cloud.track_b_worker as W
        torch.manual_seed(3)
        def model():
            c = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                            max_position_embeddings=4096, attention_dropout=0., use_sliding_window=False,
                            eos_token_id=127)
            c._attn_implementation = 'sdpa'
            return Qwen3ForCausalLM(c).float().eval().requires_grad_(False)
        r = DenseRuntime(model(), model(), CharTokenizer())
        cal = article('cal', 2, 300, 5)
        r.mapper = r.fit(cal, prefix_tokens=64)
        dev = [Example(f'dev:{d}:{q}', f'dev-doc:{d}', f'context {d} '*20, f'Q{q}?',
                       {'A': 'x', 'B': 'y', 'C': 'z'}, 'A', 'eval') for d in range(4) for q in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            for seed in (19, 20):
                run_probe(r, dev, Path(tmp)/'probe/old_ridge'/f'seed-{seed}', tails=(1, 8, 32), max_examples=4, seed=seed)
            summary = W.summarize_probe(Path(tmp)/'probe')
        arms = summary['old_ridge']['arms']
        self.assertEqual(set(arms), {'native', 'oracle_suffix_1', 'oracle_suffix_8', 'oracle_suffix_32',
                                     'transfer_suffix_1', 'transfer_suffix_8', 'transfer_suffix_32'})
        self.assertEqual(arms['oracle_suffix_8']['oracle_matches_native'], 8)
        self.assertEqual(arms['transfer_suffix_8']['ok'], 8)
        self.assertEqual(summary['old_ridge']['paired_kl']['suffix_1_minus_8_kl']['pairs'], 8)

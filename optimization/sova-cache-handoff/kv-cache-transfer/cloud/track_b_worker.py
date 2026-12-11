"""Track B worker: boundary probe (phase=probe) or repair+evaluation (phase=repair).

Runs inside one SageMaker training job. Writes everything under /opt/ml/model
and mirrors small files to s3://$KV_BUCKET/$KV_PREFIX/live/ as it goes.
The pipelines take an already-loaded runtime so tiny CPU tests can drive them.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(os.environ.get('KV_OUT', '/opt/ml/model'))
STARTED = time.monotonic()
UPLOADED = {}
CONFIG = {}
LIVE_LIMIT_BYTES = 64*1024*1024


def write(name, data):
    path = OUT/name
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True)+'\n')
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def upload(force=False):
    if not os.environ.get('KV_BUCKET'):
        return
    import boto3
    from botocore.config import Config
    client = boto3.client('s3', config=Config(connect_timeout=10, read_timeout=60, retries={'max_attempts': 3}))
    for path in sorted(OUT.rglob('*')):
        if not path.is_file() or path.name.endswith('.tmp') or '/checkpoints/' in path.as_posix():
            continue
        if path.stat().st_size > LIVE_LIMIT_BYTES and not force:
            continue
        stamp = (path.stat().st_size, path.stat().st_mtime_ns)
        if UPLOADED.get(str(path)) == stamp:
            continue
        client.upload_file(str(path), os.environ['KV_BUCKET'],
                           os.environ['KV_PREFIX']+'/live/'+path.relative_to(OUT).as_posix())
        UPLOADED[str(path)] = stamp


def notice(progress):
    elapsed = time.monotonic()-STARTED
    torch = sys.modules.get('torch')
    memory = {}
    if torch is not None and torch.cuda.is_available():
        memory = {'gpu_allocated_mib': torch.cuda.memory_allocated()/2**20,
                  'gpu_peak_mib': torch.cuda.max_memory_allocated()/2**20}
    write('progress.json', {**progress, **memory, 'elapsed_worker_seconds': elapsed})
    print('PROGRESS '+json.dumps(progress, default=str), flush=True)
    try:
        upload()
    except Exception:
        traceback.print_exc()
    if CONFIG and elapsed > CONFIG.get('worker_timeout_seconds', 1e12)-90:
        raise TimeoutError('Reserved final upload time reached; partial evidence retained')


def remaining():
    return CONFIG.get('worker_timeout_seconds', 1e12)-(time.monotonic()-STARTED)


def verify_files(root, expected):
    """expected: {relative path: sha256}; refuse anything that does not match."""
    for relative, digest in expected.items():
        path = Path(root)/relative
        if not path.is_file() or sha(path) != digest:
            raise ValueError('Frozen input mismatch: '+relative)


def download_models(config):
    from huggingface_hub import snapshot_download
    return [snapshot_download(spec['repo'], revision=spec['revision'], token=False,
                              allow_patterns=['*.json', '*.safetensors', 'merges.txt', 'vocab.json'],
                              max_workers=4)
            for spec in config['models']]


def load_jsonl(path, split):
    from kvverify.data import load_examples
    return load_examples(path, split)


# ================================================================ probe ===

def summarize_probe(root):
    rows = []
    for path in sorted(Path(root).rglob('traces.jsonl')):
        mapper = path.parent.parent.name
        seed = path.parent.name
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append({**json.loads(line), 'mapper': mapper, 'seed': seed})
    result = {}
    for mapper in sorted({r['mapper'] for r in rows}):
        arms = {}
        for arm in sorted({r['arm'] for r in rows if r['mapper'] == mapper}):
            group = [r for r in rows if r['mapper'] == mapper and r['arm'] == arm]
            ok = [r for r in group if r['status'] == 'ok']
            kls = [r['native_to_candidate_kl_nats'] for r in ok if 'native_to_candidate_kl_nats' in r]
            arms[arm] = {
                'attempts': len(group), 'ok': len(ok),
                'errors': sum(r['status'] == 'error' for r in group),
                'blocked_by_oracle_gate': sum(r.get('blocked_by_oracle_gate') is True for r in group),
                'decision_correct': sum(r.get('decision_correct') is True for r in group),
                'native_decision_agreement': sum(r.get('native_decision_agreement') is True for r in ok),
                'native_first_token_agreement': sum(r.get('native_first_token_agreement') is True for r in ok),
                'oracle_matches_native': sum(r.get('oracle_matches_native') is True for r in ok),
                'median_native_kl': statistics.median(kls) if kls else None,
                'mean_native_kl': statistics.fmean(kls) if kls else None,
                'median_option_mass': statistics.median(r['option_probability_mass'] for r in ok) if ok and 'option_probability_mass' in ok[0] else None,
                'median_prompt_tokens': statistics.median(r['prompt_tokens'] for r in ok) if ok else None}
        paired = {}
        for low, high in (('1', '8'), ('1', '32'), ('8', '32')):
            a = {(r['seed'], r['id']): r for r in rows if r['mapper'] == mapper and r['arm'] == 'transfer_suffix_'+low and r['status'] == 'ok'}
            b = {(r['seed'], r['id']): r for r in rows if r['mapper'] == mapper and r['arm'] == 'transfer_suffix_'+high and r['status'] == 'ok'}
            keys = sorted(set(a) & set(b))
            if keys:
                deltas = [a[k]['native_to_candidate_kl_nats']-b[k]['native_to_candidate_kl_nats'] for k in keys]
                paired[f'suffix_{low}_minus_{high}_kl'] = {
                    'pairs': len(keys), 'median': statistics.median(deltas), 'mean': statistics.fmean(deltas),
                    'longer_suffix_lower_kl': sum(d > 0 for d in deltas)}
        result[mapper] = {'arms': arms, 'paired_kl': paired}
    return result


def probe_pipeline(config, paths, prepared_dir, old_dir):
    import torch
    from kvverify.boundary_probe import run_probe
    from kvverify.hf_backend import DenseRuntime, RidgeMapper
    from kvverify.train_mapper import NeuralMapper, train_mapper

    manifest = json.loads((Path(prepared_dir)/'manifest.json').read_text())
    splits = {name: load_jsonl(Path(prepared_dir)/manifest['splits'][name]['file'], manifest['splits'][name]['record_split'])
              for name in ('train', 'mapper_validation', 'dev')}
    names = config['old_mappers']
    # Old-recipe reproduction in the original FP16 runtime.
    if config.get('reproduce_old_recipe'):
        notice({'phase': 'reproduce_old_recipe_fp16'})
        runtime = DenseRuntime.from_local(*paths, device='cuda:0', dtype='float16')
        runtime.prompt_token_limit = 8192
        write('model-identities-fp16.json', runtime.identities)
        ridge = RidgeMapper.load(Path(old_dir)/names['old_ridge'], runtime.identities['source']['sha256'],
                                 runtime.identities['target']['sha256'], runtime.tokenizer_sha256).to('cuda:0')
        runtime.mapper = ridge
        train_mapper(runtime, splits['train'], splits['mapper_validation'], OUT/'old-repro',
                     steps=400, prefix_tokens=1024, tail_tokens=8, rank=16, checkpoint_every=50,
                     callback=notice, max_seconds=min(1200, max(60, remaining()-1500)), seed=19)
        del runtime, ridge
        torch.cuda.empty_cache()
    notice({'phase': 'fp32_probe_runtime'})
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = DenseRuntime.from_local(*paths, device='cuda:0', dtype='float32')
    runtime.prompt_token_limit = 8192
    write('model-identities.json', runtime.identities)
    ids = runtime.identities['source']['sha256'], runtime.identities['target']['sha256'], runtime.tokenizer_sha256
    mappers = {'old_ridge': RidgeMapper.load(Path(old_dir)/names['old_ridge'], *ids),
               'old_neural_saved': NeuralMapper.load(Path(old_dir)/names['old_neural_saved'], *ids)}
    if (OUT/'old-repro/best/manifest.json').is_file():
        mappers['old_neural_repro'] = NeuralMapper.load(OUT/'old-repro/best', *ids)
    for name, mapper in mappers.items():
        mapper.to('cuda:0')
        if hasattr(mapper, 'eval'):
            mapper.eval()
        runtime.mapper = mapper
        for seed in config['probe_seeds']:
            notice({'phase': 'boundary_probe', 'mapper': name, 'seed': seed})
            run_probe(runtime, splits['dev'], OUT/'probe'/name/f'seed-{seed}', tails=tuple(config['tails']),
                      max_examples=16, seed=seed)
        runtime.mapper = None
        mapper.to('cpu')
        torch.cuda.empty_cache()
    summary = summarize_probe(OUT/'probe')
    write('probe-summary.json', summary)
    return summary


# =============================================================== repair ===

class Ledger:
    def __init__(self, name):
        self.path = OUT/name
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, row):
        with self.path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False, default=float)+'\n')


def _decision(runtime, logits, example):
    from kvverify.quality import option_token_ids, score_option_logits
    return score_option_logits(logits, option_token_ids(runtime.tokenizer, example.choices), example.answer)


def quality_pass(runtime, items, arms, mappers, ledger, *, freegen_tokens, phase, seed=19,
                 reference=None, timed_label='single_cold_pass'):
    """Every arm on every item; failures are rows, never dropped.

    If 'native' is among the arms it runs first for each item and its logits
    are the KL/agreement reference; otherwise `reference` maps id -> (logits, decision).
    Returns (rows, {id: (native logits on CPU, native decision)}).
    """
    import torch
    from kvverify import doc_repair as D
    from kvverify.quality import generation_metrics
    rows, rng, natives = [], random.Random(seed), {}
    for index, item in enumerate(items):
        e = item['example']
        rest = [a for a in arms if a != 'native']
        rng.shuffle(rest)
        order = (['native'] if 'native' in arms else [])+rest
        ref = (reference or {}).get(e.id)
        for arm in order:
            row = {'phase': phase, 'variant': arm, 'id': e.id, 'document_id': e.document_id,
                   'gold_answer': e.answer, 'prompt_tokens': len(item['full']),
                   'document_prefix_tokens': len(item['prefix']), 'native_query_tokens': len(item['suffix']),
                   'prompt_hash': item['prompt_hash'], 'timing_scope': timed_label}
            try:
                cache, logits, timing = D.cold_first(runtime, arm, item, mappers)
                decision = _decision(runtime, logits, e)
                row.update(status='ok', **timing, **decision, first_token_id=int(logits.argmax()))
                vector = logits.float().cpu()
                if arm == 'native':
                    ref = (vector, decision['decision_answer'])
                    natives[e.id] = ref
                elif ref is not None:
                    row['native_kl'] = D.kl_full(ref[0], vector)
                    row['native_first_token_agreement'] = int(ref[0].argmax()) == int(vector.argmax())
                    row['native_decision_agreement'] = decision['decision_answer'] == ref[1]
                if freegen_tokens and arm != 'native_split':
                    model = runtime.source if arm == 'source' else runtime.target
                    text, generated, finish = D.greedy_continue(runtime, model, cache, int(logits.argmax()), freegen_tokens)
                    row.update(answer=text, generated_token_ids=generated,
                               **generation_metrics(text, e.answer, e.choices, finish))
                del cache, logits
            except Exception as exc:
                row.update(status='error', decision_correct=False, error_type=type(exc).__name__, error=str(exc)[:2000])
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            rows.append(row)
            ledger.add(row)
        if (index+1) % 10 == 0 or index+1 == len(items):
            notice({'phase': phase, 'processed_items': index+1, 'planned_items': len(items)})
    return rows, natives


def timing_pass(runtime, items, arms, mappers, ledger, *, repeats, warmup_item):
    from kvverify import doc_repair as D
    for _ in range(2):
        for arm in arms:
            D.cold_first(runtime, arm, warmup_item, mappers)
    rows = []
    for index, item in enumerate(items):
        for repeat in range(repeats):
            shift = (index+repeat) % len(arms)
            for arm in arms[shift:]+arms[:shift]:
                row = {'phase': 'timing', 'variant': arm, 'id': item['example'].id,
                       'document_id': item['example'].document_id, 'repeat': repeat,
                       'prompt_tokens': len(item['full'])}
                try:
                    cache, logits, timing = D.cold_first(runtime, arm, item, mappers)
                    row.update(status='ok', **timing)
                    del cache, logits
                except Exception as exc:
                    row.update(status='error', error_type=type(exc).__name__, error=str(exc)[:2000])
                rows.append(row)
                ledger.add(row)
        if (index+1) % 10 == 0:
            notice({'phase': 'timing', 'processed_items': index+1, 'planned_items': len(items)})
    return rows


def summarize_quality(rows, arms, *, reference='native', metrics=('decision_correct',)):
    from kvverify import doc_repair as D
    out = {}
    for arm in arms:
        group = [r for r in rows if r['variant'] == arm]
        if not group:
            continue
        ok = [r for r in group if r['status'] == 'ok']
        stats = {'planned': len(group), 'ok': len(ok), 'errors': len(group)-len(ok),
                 'fallbacks': sum(r.get('fallback') is True for r in ok)}
        for metric in metrics:
            stats[metric] = D.bootstrap(group, lambda r: float(r.get(metric) is True))
            if arm != reference:
                paired = D.paired_rows(rows, arm, reference, metric)
                stats[metric+'_minus_'+reference] = D.bootstrap(paired, lambda r: r['difference'])
        if arm != reference:
            stats['native_decision_agreement'] = sum(r.get('native_decision_agreement') is True for r in ok)/len(group)
            kls = [r['native_kl'] for r in ok if 'native_kl' in r]
            stats['median_native_kl'] = statistics.median(kls) if kls else None
            stats['mean_native_kl'] = statistics.fmean(kls) if kls else None
        stats['median_option_mass'] = statistics.median(r['option_probability_mass'] for r in ok) if ok else None
        stats['predicted'] = {k: sum(r.get('decision_answer') == k for r in ok) for k in sorted({r.get('decision_answer') for r in ok if r.get('decision_answer')})}
        out[arm] = stats
    return out


def summarize_timing(rows, arms, *, reference='native'):
    out = {}
    per = {}
    for r in rows:
        if r['status'] == 'ok':
            per.setdefault((r['variant'], r['id']), []).append(r)
    ids = sorted({r['id'] for r in rows})
    for arm in arms:
        medians = {i: statistics.median(x['ttft_ms'] for x in per[(arm, i)]) for i in ids if (arm, i) in per}
        if not medians:
            continue
        values = sorted(medians.values())
        stats = {'items': len(medians), 'errors': sum(r['status'] != 'ok' for r in rows if r['variant'] == arm),
                 'median_ttft_ms': statistics.median(values),
                 'p95_ttft_ms': values[min(len(values)-1, int(round(.95*(len(values)-1))))]}
        for part in ('source_prefill_ms', 'native_prefix_ms', 'map_ms', 'target_ms'):
            stats['median_'+part] = statistics.median(statistics.median(x[part] for x in per[(arm, i)]) for i in medians)
        if arm != reference:
            ref = {i: statistics.median(x['ttft_ms'] for x in per[(reference, i)]) for i in ids if (reference, i) in per}
            speedups = sorted(ref[i]/medians[i] for i in medians if i in ref)
            stats['median_paired_speedup_vs_native'] = statistics.median(speedups) if speedups else None
            stats['speedup_p10_p90'] = [speedups[int(.1*(len(speedups)-1))], speedups[int(.9*(len(speedups)-1))]] if speedups else None
            stats['items_faster_than_native'] = sum(s > 1 for s in speedups)
        out[arm] = stats
    return out


def evaluate_bar(bar, quality, timing):
    candidate = bar['candidate']
    diff = quality[candidate]['decision_correct_minus_native']
    speed = timing.get(candidate, {}).get('median_paired_speedup_vs_native')
    quality_pass = diff['estimate'] >= bar['quality_margin']
    speed_pass = speed is not None and speed > bar['speedup_above']
    return {'bar': bar, 'candidate': candidate,
            'quality_difference_pp': 100*diff['estimate'], 'quality_difference_ci95_pp': [100*x for x in diff['ci95']],
            'quality_pass_point_estimate': quality_pass,
            'readme_ci_criterion_pass': diff['ci95'][0] >= bar['quality_margin'],
            'median_paired_speedup': speed, 'speed_pass': speed_pass,
            'overall': 'pass' if quality_pass and speed_pass else 'fail'}


def repair_pipeline(runtime, config, train_examples, dev_examples, cnli_dev, old_mappers, warm_items=None):
    """Steps 2-5. Selection never sees dev data; the bar is fixed in config."""
    import torch
    from kvverify import doc_repair as D
    from kvverify.data import assert_disjoint, json_digest
    torch.manual_seed(config['seed'])
    bar = config['success_bar']
    write('declared-protocol.json', {'protocol': D.PROTOCOL, 'success_bar': bar, 'config': config,
                                     'written_before_any_dev_inference': True})
    upload()
    train, valid = D.split_by_article(train_examples, config['validation_articles'], config['seed'])
    assert_disjoint(train+valid, dev_examples)
    assert_disjoint(train+valid, cnli_dev)
    limit = config['max_prompt_tokens']

    cache = {}
    def item(e):
        if e.id not in cache:
            cache[e.id] = D.prepare(runtime, e)
        return cache[e.id]

    # ---- held-out validation items (2 per article) and ridge calibration ----
    notice({'phase': 'prepare_validation'})
    val_items = [item(e) for e in D.pick_per_article(valid, config['validation_per_article'], config['seed'])]
    val_items = [i for i in val_items if len(i['full']) <= limit and len(i['prefix']) > D.NATIVE_PREFIX+16]
    teachers = D.validation_teachers(runtime, val_items)
    geometry = runtime.target_geometry
    source_geometry = runtime.source_geometry
    aligned = [round(t*(source_geometry[2]-1)/max(1, geometry[2]-1)) for t in range(geometry[2])]
    candidates = D.candidate_layers(aligned, source_geometry[2])
    device = next(runtime.target.parameters()).device
    moments = {'train': D.RidgeMoments(geometry, candidates, source_geometry[2], device),
               'validation': D.RidgeMoments(geometry, candidates, source_geometry[2], device)}
    rng = random.Random(config['seed'])
    for split, examples in (('train', train), ('validation', valid)):
        documents = sorted({e.document_id for e in examples})
        for count, document in enumerate(documents):
            first = min((e for e in examples if e.document_id == document), key=lambda e: e.id)
            prefix = item(first)['prefix']
            prefix = prefix[:config['calibration_max_prefix_tokens']]
            span = list(range(D.NATIVE_PREFIX, len(prefix)))
            if not span:
                continue
            positions = sorted(rng.sample(span, min(config['calibration_positions_per_article'], len(span))))
            with torch.inference_mode():
                source = D.legacy(D.forward(runtime.source, prefix).past_key_values)
                target = D.legacy(D.forward(runtime.target, prefix).past_key_values)
            moments[split].update(source, target, runtime.source, runtime.target, positions)
            del source, target
            if (count+1) % 20 == 0:
                notice({'phase': 'ridge_moments', 'split': split, 'articles': count+1, 'of': len(documents)})
    registry = {'source_sha256': runtime.identities['source']['sha256'],
                'target_sha256': runtime.identities['target']['sha256'],
                'tokenizer_sha256': runtime.tokenizer_sha256,
                'calibration_ids': sorted(e.id for e in train+valid),
                'calibration_documents': sorted({e.document_id for e in train+valid}),
                'calibration_context_hashes': sorted({e.context_hash for e in train+valid}),
                'training_documents': sorted({e.document_id for e in train}),
                'mapper_validation_documents': sorted({e.document_id for e in valid})}
    # ---- step 4: ridge alpha x predictive layers, functional selection ----
    ridge_report = []
    best = None
    for alpha in config['alphas']:
        mapper, report = D.assemble(moments['train'], moments['validation'], alpha, registry, geometry, source_geometry)
        mapper = mapper.to(device)
        report['validation'] = D.validate(runtime, mapper, val_items, teachers)
        ridge_report.append(report)
        notice({'phase': 'ridge_candidate', 'alpha': alpha, **report['validation'],
                'layers_moved_from_aligned': report['layers_moved_from_aligned']})
        if best is None or report['validation']['mean_answer_kl'] < best[1]['validation']['mean_answer_kl']:
            best = (mapper, report)
        else:
            del mapper
    # Same-alpha aligned-only control (layer choice ablation) at the selected alpha.
    alpha = best[1]['alpha']
    aligned_only = D.AffineCacheMapper({**best[0].manifest, 'source_layers': candidates[0],
                                        'source_layer_groups': [[s] for s in candidates[0]],
                                        'layer_selection': 'depth aligned only (ablation)'})
    with torch.no_grad():
        for layer in range(geometry[2]):
            for side in range(2):
                w, b = moments['train'].solve(0, layer, side, alpha)
                aligned_only.weight[side, layer].copy_(w.float())
                aligned_only.bias[side, layer].copy_(b.float())
    aligned_only = aligned_only.to(device).eval().requires_grad_(False)
    ablation = D.validate(runtime, aligned_only, val_items, teachers)
    del aligned_only, moments
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    write('ridge-selection.json', {'candidates': ridge_report, 'selected_alpha': alpha,
                                   'selection_rule': 'lowest mean full-vocabulary answer-position KL to native on held-out QuALITY-train articles',
                                   'aligned_only_ablation_at_selected_alpha': ablation})
    ridge = best[0]
    ridge.manifest.update(mapper_role='ridge_baseline')
    ridge.save(OUT/'mappers/ridge')

    # ---- steps 2+3: question-diverse, boundary-aligned distillation ----
    new = D.AffineCacheMapper(dict(ridge.manifest)).to(device)
    with torch.no_grad():
        new.weight.copy_(ridge.weight)
        new.bias.copy_(ridge.bias)
    new.requires_grad_(True)
    optimizer = torch.optim.Adam(new.parameters(), lr=config['learning_rate'])
    train_ok = [e for e in train]
    sampler = D.ArticleQuestionSampler(train_ok, config['seed'])
    history = [{'step': 0, **best[1]['validation']}]
    selected = {'step': 0, 'kl': best[1]['validation']['mean_answer_kl'],
                'state': {k: v.detach().clone() for k, v in new.state_dict().items()}}
    deadline = time.monotonic()+min(config['train_max_seconds'], max(0, remaining()-config['reserve_eval_seconds']))
    step, skipped = 0, 0
    excluded = {'prepare_error': 0, 'over_length_or_short': 0}
    log = Ledger('training/steps.jsonl')
    while step < config['train_steps'] and time.monotonic() < deadline:
        picks = sampler.next(config['questions_per_step'])
        items = []
        for e in picks:
            try:
                prepared = item(e)
            except Exception:
                excluded['prepare_error'] += 1
                continue
            if len(prepared['full']) > limit or len(prepared['prefix']) <= D.NATIVE_PREFIX+16:
                excluded['over_length_or_short'] += 1
                continue
            items.append(prepared)
        if not items or any(i['prefix'] != items[0]['prefix'] for i in items):
            skipped += 1
            items = [i for i in items if i['prefix'] == items[0]['prefix']] if items else []
            if not items:
                continue
        step += 1
        record = D.train_step(runtime, new, optimizer, items)
        log.add({'step': step, 'document_id': items[0]['example'].document_id,
                 'question_ids': [i['example'].id for i in items], **record})
        if step % config['validate_every'] == 0 or step == config['train_steps']:
            result = D.validate(runtime, new, val_items, teachers)
            history.append({'step': step, **result})
            notice({'phase': 'distillation', 'step': step, **result, 'last_loss': record['loss']})
            if result['mean_answer_kl'] < selected['kl']:
                selected = {'step': step, 'kl': result['mean_answer_kl'],
                            'state': {k: v.detach().clone() for k, v in new.state_dict().items()}}
    if history[-1]['step'] != step and step > 0:
        result = D.validate(runtime, new, val_items, teachers)
        history.append({'step': step, **result})
        if result['mean_answer_kl'] < selected['kl']:
            selected = {'step': step, 'kl': result['mean_answer_kl'],
                        'state': {k: v.detach().clone() for k, v in new.state_dict().items()}}
    new.load_state_dict(selected['state'])
    new.requires_grad_(False).eval()
    del optimizer, selected['state']
    new.manifest.update(mapper_role='new_mapper', trained_steps=step, selected_step=selected['step'],
        method='question_diverse_answer_boundary_distilled_all_head_affine',
        training_objective='mean full-vocabulary KL(native||mapped) over native query positions + answer-position KL; teacher = native target; no gold labels',
        boundary='document prefix mapped (first 256 native), whole query native; identical at inference',
        learning_rate=config['learning_rate'], questions_per_step=config['questions_per_step'])
    new.save(OUT/'mappers/new')
    consumption = sampler.consumption()
    write('training/summary.json', {'history': history, 'selected_step': selected['step'],
        'completed_updates': step, 'skipped_steps': skipped, 'excluded_question_draws': excluded,
        'question_consumption': consumption,
        'selection_rule': 'lowest mean answer-position KL on held-out validation (step 0 = selected ridge)'})
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ---- freeze before any dev inference ----
    frozen = {'ridge_weights_sha256': json.loads((OUT/'mappers/ridge/manifest.json').read_text())['weights_sha256'],
              'new_weights_sha256': json.loads((OUT/'mappers/new/manifest.json').read_text())['weights_sha256'],
              'old_mappers': {k: v.manifest.get('weights_sha256') for k, v in old_mappers.items()},
              'success_bar': bar, 'frozen_at_worker_seconds': time.monotonic()-STARTED}
    write('frozen-selection.json', frozen)
    upload()

    mappers = {**old_mappers, 'ridge': ridge, 'new': new}
    for m in mappers.values():
        m.to(device)
    # ---- step 5a: native sanity on frozen QuALITY dev ----
    dev_items = [item(e) for e in dev_examples]
    over = [i['example'].id for i in dev_items if len(i['full']) > config['max_eval_prompt_tokens']]
    if over:
        raise ValueError('Frozen dev items exceed the declared evaluation limit: '+','.join(over))
    ledger = Ledger('quality/quality-rows.jsonl')
    base_rows, natives = quality_pass(runtime, dev_items, ['native', 'native_split', 'source'], mappers, ledger,
                                      freegen_tokens=config['freegen_tokens'], phase='quality_native')
    native_acc = statistics.fmean(r.get('decision_correct') is True for r in base_rows if r['variant'] == 'native')
    split_agree = statistics.fmean(r.get('native_first_token_agreement') is True for r in base_rows if r['variant'] == 'native_split')
    sanity = {'native_accuracy': native_acc, 'native_split_first_token_agreement': split_agree,
              'native_errors': sum(r['status'] != 'ok' for r in base_rows if r['variant'] == 'native'),
              'gate': config['native_gate'],
              'passed': native_acc >= config['native_gate']['min_accuracy'] and split_agree >= config['native_gate']['min_split_agreement']}
    write('quality/native-sanity.json', sanity)
    notice({'phase': 'native_sanity', **sanity})
    if not sanity['passed']:
        raise RuntimeError('Native baseline sanity gate failed; mapped arms not evaluated')
    mapped_rows, _ = quality_pass(runtime, dev_items, config['mapped_arms'], mappers, ledger,
                                  freegen_tokens=config['freegen_tokens'], phase='quality_mapped', reference=natives)
    rows = base_rows+mapped_rows
    arms = ['native', 'native_split', 'source']+config['mapped_arms']
    quality = summarize_quality(rows, arms, metrics=('decision_correct', 'free_generation_strict_correct', 'free_generation_format_valid'))
    write('quality/summary.json', quality)
    # ---- step 5b: timing ----
    timing_rows = []
    if remaining() > config['reserve_tail_seconds']:
        tl = Ledger('timing/timing-rows.jsonl')
        warm = warm_items[0] if warm_items else val_items[0]
        timing_rows = timing_pass(runtime, dev_items, config['timing_arms'], mappers, tl,
                                  repeats=config['timing_repeats'], warmup_item=warm)
    timing = summarize_timing(timing_rows, config['timing_arms'])
    write('timing/summary.json', timing)
    verdict = evaluate_bar(bar, quality, timing) if timing else {'overall': 'incomplete_no_timing'}
    write('verdict.json', verdict)
    notice({'phase': 'verdict', **{k: v for k, v in verdict.items() if k != 'bar'}})
    # ---- ContractNLI regression (development data, decision only) ----
    if cnli_dev and remaining() > config['reserve_tail_seconds']:
        cl = Ledger('contractnli/rows.jsonl')
        cnli_items = []
        for e in cnli_dev:
            try:
                prepared = item(e)
            except Exception:
                continue
            if len(prepared['full']) <= limit:
                cnli_items.append(prepared)
        crows, _ = quality_pass(runtime, cnli_items, ['native', 'source']+config['mapped_arms'], mappers, cl,
                             freegen_tokens=0, phase='contractnli_regression')
        write('contractnli/summary.json', {'items_evaluated': len(cnli_items), 'items_available': len(cnli_dev),
            'arms': summarize_quality(crows, ['native', 'source']+config['mapped_arms'])})
    write('worker-status.json', {'status': 'completed', 'elapsed_worker_seconds': time.monotonic()-STARTED})
    return verdict


def main():
    global CONFIG
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    CONFIG = json.loads(Path(os.environ.get('KV_CONFIG', ROOT/'cloud/track-b-config.json')).read_text())
    write('worker-config.json', CONFIG)
    torch.manual_seed(CONFIG['seed'])
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    verify_files(ROOT, CONFIG['input_sha256'])
    write('environment.json', {'torch': torch.__version__, 'cuda': torch.version.cuda,
                               'gpu': torch.cuda.get_device_name(0),
                               'gpu_bytes': torch.cuda.get_device_properties(0).total_memory})
    notice({'phase': 'downloading_models'})
    paths = download_models(CONFIG)
    if CONFIG['phase'] == 'probe':
        probe_pipeline(CONFIG, paths, ROOT/'inputs/prepared-v1', ROOT/'inputs/old')
    elif CONFIG['phase'] == 'repair':
        from kvverify.hf_backend import DenseRuntime, RidgeMapper
        from kvverify.train_mapper import NeuralMapper
        torch.backends.cuda.matmul.allow_tf32 = True
        runtime = DenseRuntime.from_local(*paths, device='cuda:0', dtype='bfloat16')
        runtime.prompt_token_limit = CONFIG['max_eval_prompt_tokens']
        write('model-identities.json', runtime.identities)
        ids = runtime.identities['source']['sha256'], runtime.identities['target']['sha256'], runtime.tokenizer_sha256
        old = {'old_ridge': RidgeMapper.load(ROOT/'inputs/old'/CONFIG['old_mappers']['old_ridge'], *ids),
               'old_neural': NeuralMapper.load(ROOT/'inputs/old'/CONFIG['old_mappers']['old_neural'], *ids).eval()}
        quality_dir = ROOT/'inputs/quality'
        train_examples = load_jsonl(quality_dir/'train.jsonl', 'calibration')
        dev_examples = load_jsonl(quality_dir/'dev-100.jsonl', 'eval')
        cnli = ROOT/'inputs/prepared-v1'
        manifest = json.loads((cnli/'manifest.json').read_text())
        cnli_dev = load_jsonl(cnli/manifest['splits']['dev']['file'], 'eval')
        repair_pipeline(runtime, CONFIG, train_examples, dev_examples, cnli_dev, old)
    else:
        raise ValueError('Unknown phase')
    write('worker-status.json', {'status': 'completed', 'elapsed_worker_seconds': time.monotonic()-STARTED})
    notice({'phase': 'completed'})
    upload(force=True)


def terminate(signum, frame):
    raise TimeoutError('Worker received termination signal; exporting partial evidence')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, terminate)
    try:
        main()
    except BaseException:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT/'failure.txt').write_text(traceback.format_exc())
        write('worker-status.json', {'status': 'failed', 'elapsed_worker_seconds': time.monotonic()-STARTED})
        try:
            upload(force=True)
        except Exception:
            traceback.print_exc()
        raise

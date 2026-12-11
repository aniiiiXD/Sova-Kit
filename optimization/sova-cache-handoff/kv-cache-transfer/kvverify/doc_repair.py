"""Track B repair: document-prefix transfer with a native query.

Library only. No downloads, model loading or cloud calls happen here; the
worker in cloud/track_b_worker.py supplies a loaded DenseRuntime.

Deployment boundary used everywhere in this module (training, selection,
evaluation and timing):

    prompt = [document prefix | native query suffix]
    target cache = [native target K/V for the first NATIVE_PREFIX positions |
                    mapped source K/V for the rest of the document prefix]
    the target then reads the whole query suffix itself.

The source model always reads the complete document prefix. Every native
token the target computes is charged to cold TTFT.
"""
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch

from .affine_cache import AffineCacheMapper
from .data import assert_disjoint, json_digest
from .hf_backend import legacy, unrotate
from .qa_training import split_document_prompt
from .quality import generation_metrics, option_token_ids, score_option_logits

NATIVE_PREFIX = 256
LAYER_OFFSETS = (0, -2, 2)
PROTOCOL = 'track-b-doc-transfer-native-query-v1'


# ---------------------------------------------------------------- data ----

def split_by_article(examples, validation_articles, seed):
    """Document-disjoint train/validation split chosen before any model output."""
    documents = sorted({e.document_id for e in examples})
    if type(validation_articles) is not int or not 0 < validation_articles < len(documents):
        raise ValueError('Validation must hold out some, but not all, articles')
    held = set(random.Random(seed).sample(documents, validation_articles))
    train = [e for e in examples if e.document_id not in held]
    valid = [e for e in examples if e.document_id in held]
    assert_disjoint(train, valid)
    return train, valid


def pick_per_article(examples, per_article, seed):
    """Seeded fixed number of questions per article (all if fewer)."""
    groups = {}
    for e in sorted(examples, key=lambda x: x.id):
        groups.setdefault(e.document_id, []).append(e)
    rng = random.Random(seed)
    chosen = []
    for document in sorted(groups):
        pool = groups[document]
        chosen.extend(rng.sample(pool, min(per_article, len(pool))))
    return chosen


class ArticleQuestionSampler:
    """Uniform article, then questions from that article's full pool.

    Each article's questions are consumed in a shuffled cycle, so every
    question type is visited before any repeats. Consumption is recorded.
    """
    def __init__(self, examples, seed):
        self.rng = random.Random(seed)
        self.pools = {}
        for e in sorted(examples, key=lambda x: x.id):
            self.pools.setdefault(e.document_id, []).append(e)
        if not self.pools:
            raise ValueError('Empty training pool')
        self.documents = sorted(self.pools)
        self.queues = {d: [] for d in self.documents}
        self.counts = {}

    def _next_question(self, document):
        if not self.queues[document]:
            queue = list(self.pools[document])
            self.rng.shuffle(queue)
            self.queues[document] = queue
        return self.queues[document].pop()

    def next(self, k):
        document = self.rng.choice(self.documents)
        k = min(k, len(self.pools[document]))
        picked, seen = [], set()
        while len(picked) < k:
            e = self._next_question(document)
            if e.id in seen:
                continue
            seen.add(e.id)
            picked.append(e)
            self.counts[e.id] = self.counts.get(e.id, 0)+1
        return picked

    def consumption(self):
        by_article = {}
        for identifier, count in self.counts.items():
            document = next(d for d, pool in self.pools.items() if any(e.id == identifier for e in pool))
            by_article.setdefault(document, 0)
            by_article[document] += count
        return {'question_draws': sum(self.counts.values()),
                'distinct_questions_used': len(self.counts),
                'questions_available': sum(len(p) for p in self.pools.values()),
                'articles_used': len(by_article), 'articles_available': len(self.documents),
                'max_draws_of_one_question': max(self.counts.values()) if self.counts else 0}


def prepare(runtime, example):
    full, prefix, suffix = split_document_prompt(runtime, example)
    return {'example': example, 'full': full, 'prefix': prefix, 'suffix': suffix,
            'prompt_hash': json_digest(full)}


# ------------------------------------------------------------- forward ----

def forward(model, ids, cache=None, *, all_logits=False, grad=False):
    device = next(model.parameters()).device
    offset = cache.get_seq_length() if cache is not None else 0
    x = torch.tensor([ids], dtype=torch.long, device=device)
    positions = torch.arange(offset, offset+len(ids), device=device)
    context = torch.enable_grad() if grad else torch.inference_mode()
    with context:
        return model(input_ids=x, past_key_values=cache, use_cache=True,
                     attention_mask=torch.ones((1, offset+len(ids)), dtype=torch.long, device=device),
                     position_ids=positions[None], cache_position=positions,
                     logits_to_keep=0 if all_logits else 1, return_dict=True)


def make_cache(rows):
    from transformers import DynamicCache
    return DynamicCache.from_legacy_cache(tuple((k, v) for k, v in rows))


def _tables(model, start, count, device):
    positions = torch.arange(start, start+count, device=device)[None]
    sample = torch.zeros(1, 1, 1, device=device, dtype=torch.float32)
    cos, sin = model.model.rotary_emb(sample, positions)
    return cos.unsqueeze(1).float(), sin.unsqueeze(1).float()


def _rotate(value, tables, inverse=False):
    cos, sin = tables
    first, second = value.chunk(2, dim=-1)
    half = torch.cat((-second, first), dim=-1)
    return value*cos + half*sin*(-1 if inverse else 1)


def map_document(mapper, source_rows, source_model, target_model, *, start=NATIVE_PREFIX,
                 native_rows=None, only_layers=None):
    """Mapped target K/V for positions [start, P), prepended with native rows [0, start).

    Differentiable in the mapper parameters when grad mode is enabled. Source
    rows are treated as constants. ``only_layers`` restricts work to those target
    layers (other entries are None), for layer-wise gradient recomputation. RoPE is removed at original source positions
    and reapplied at the same target positions.
    """
    heads, dim, layers = mapper.manifest['target_geometry']
    width = heads*dim
    total = source_rows[0][0].shape[-2]
    count = total-start
    if count < 1 or (start > 0 and native_rows is None):
        raise ValueError('Mapped span must be nonempty and native rows are required for start>0')
    device = mapper.weight.device
    dtype = next(target_model.parameters()).dtype
    source_tables = _tables(source_model, start, count, device)
    target_tables = _tables(target_model, start, count, device)
    result, cached = [], {}
    wanted = None if only_layers is None else set(only_layers)
    for layer, source_layer in enumerate(mapper.manifest['source_layers']):
        if wanted is not None and layer not in wanted:
            result.append(None)
            continue
        if source_layer not in cached:
            cached.clear()
            k, v = source_rows[source_layer]
            k = k[:, :, start:].detach().to(device).float()
            v = v[:, :, start:].detach().to(device).float()
            if torch.is_grad_enabled() and not torch.is_inference_mode_enabled():
                k, v = k.clone(), v.clone()  # inference tensors cannot be saved for backward
            k = _rotate(k, source_tables, inverse=True)
            cached[source_layer] = (k.transpose(1, 2).reshape(count, width),
                                    v.transpose(1, 2).reshape(count, width))
        xk, xv = cached[source_layer]
        yk = xk@mapper.weight[0, layer]+mapper.bias[0, layer]
        yv = xv@mapper.weight[1, layer]+mapper.bias[1, layer]
        yk = _rotate(yk.reshape(1, count, heads, dim).transpose(1, 2), target_tables)
        yv = yv.reshape(1, count, heads, dim).transpose(1, 2)
        pair = []
        for side, mapped in enumerate((yk, yv)):
            mapped = mapped.to(dtype)
            if start:
                native = native_rows[layer][side][:, :, :start].detach().to(dtype)
                if torch.is_grad_enabled() and not torch.is_inference_mode_enabled():
                    native = native.clone()
                mapped = torch.cat((native, mapped), dim=-2)
            pair.append(mapped.contiguous())
        result.append(tuple(pair))
    return result


# ------------------------------------------------------- ridge moments ----

def candidate_layers(aligned, source_count, offsets=LAYER_OFFSETS):
    return [[min(max(a+o, 0), source_count-1) for a in aligned] for o in offsets]


class RidgeMoments:
    """FP64 sufficient statistics shared by every ridge candidate.

    Source second moments depend only on the source layer; cross moments are
    stored per (candidate, target layer). Separate instances hold training and
    held-out validation statistics; validation error is computed analytically.
    """
    def __init__(self, geometry, candidates, source_layers, device):
        heads, dim, layers = geometry
        self.width, self.layers, self.candidates = heads*dim, layers, candidates
        self.source_layers = source_layers
        w, c = self.width, len(candidates)
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)
        self.n = 0
        self.sx, self.xx = z(2, source_layers, w), z(2, source_layers, w, w)
        self.sy, self.yy = z(2, layers, w), z(2, layers)
        self.xy = z(2, c, layers, w, w)

    @torch.inference_mode(False)
    @torch.no_grad()
    def update(self, source_rows, target_rows, source_model, target_model, positions):
        index = torch.as_tensor(positions, dtype=torch.long, device=source_rows[0][0].device)
        if index.ndim != 1 or index.numel() < 1 or index.unique().numel() != index.numel():
            raise ValueError('Distinct calibration positions required')
        count = index.numel()
        def flat(rows, layer, side, model):
            value = rows[layer][side]
            # Undo RoPE at the ORIGINAL positions before subsampling.
            value = unrotate(value, model, True) if side == 0 else value.float()
            return value.index_select(-2, index)[0].transpose(0, 1).reshape(count, self.width).double()
        for side in range(2):
            ys = [flat(target_rows, t, side, target_model) for t in range(self.layers)]
            for t, y in enumerate(ys):
                self.sy[side, t] += y.sum(0)
                self.yy[side, t] += y.square().sum()
            needed = sorted({c[t] for c in self.candidates for t in range(self.layers)})
            for s in needed:
                x = flat(source_rows, s, side, source_model)
                self.sx[side, s] += x.sum(0)
                self.xx[side, s] += x.T@x
                for ci, layers in enumerate(self.candidates):
                    for t in range(self.layers):
                        if layers[t] == s:
                            self.xy[side, ci, t] += x.T@ys[t]
        self.n += count

    @torch.no_grad()
    def solve(self, candidate, layer, side, alpha):
        s = self.candidates[candidate][layer]
        mx, my = self.sx[side, s]/self.n, self.sy[side, layer]/self.n
        cov = self.xx[side, s]/self.n-mx[:, None]*mx[None, :]
        cross = self.xy[side, candidate, layer]/self.n-mx[:, None]*my[None, :]
        eye = torch.eye(self.width, dtype=torch.float64, device=cov.device)
        weight = torch.linalg.solve(cov+alpha*eye, cross)
        bias = my-mx@weight
        if not (torch.isfinite(weight).all() and torch.isfinite(bias).all()):
            raise ValueError('Nonfinite ridge solution')
        return weight, bias

    @torch.no_grad()
    def error(self, candidate, layer, side, weight, bias):
        """Held-out normalized squared error: sum||y-xW-b||^2 / sum||y-mean||^2."""
        s = self.candidates[candidate][layer]
        n = self.n
        xx, xy, sx = self.xx[side, s], self.xy[side, candidate, layer], self.sx[side, s]
        sy, yy = self.sy[side, layer], self.yy[side, layer]
        fit = (yy-2*((weight*xy).sum()+bias@sy)+((xx@weight)*weight).sum()
               + 2*bias@(sx@weight)+n*bias@bias)
        total = yy-sy@sy/n
        return float(fit/total)


def assemble(train, validation, alpha, manifest, geometry, source_geometry):
    """Predictive layer choice: per target layer, the candidate with the lowest
    held-out K+V normalized error at this alpha. Returns (mapper, report)."""
    heads, dim, layers = geometry
    report, choices, solved = [], [], {}
    for layer in range(layers):
        scores = []
        for c in range(len(train.candidates)):
            pair, errs = [], []
            for side in range(2):
                w, b = train.solve(c, layer, side, alpha)
                pair.append((w, b))
                errs.append(validation.error(c, layer, side, w, b))
            solved[c, layer] = pair
            scores.append(errs)
        best = min(range(len(scores)), key=lambda c: scores[c][0]+scores[c][1])
        choices.append(best)
        report.append({'target_layer': layer, 'candidate_source_layers': [cand[layer] for cand in train.candidates],
                       'heldout_normalized_error_k_v': scores, 'chosen_candidate': best,
                       'chosen_source_layer': train.candidates[best][layer]})
    source_layers = [train.candidates[c][t] for t, c in enumerate(choices)]
    meta = {**manifest, 'source_geometry': list(source_geometry), 'target_geometry': list(geometry),
            'source_layers': source_layers, 'source_layer_groups': [[s] for s in source_layers],
            'head_mixing': True, 'key_rms_normalization': False, 'alpha': alpha,
            'regularization': 'Centered XTX/n + alpha*I (normalized units); raw-sum lambda = n*alpha',
            'raw_sum_lambda_equivalent': train.n*alpha, 'calibration_tokens': train.n,
            'layer_selection': 'Per target layer, lowest held-out normalized K+V error among aligned, -2, +2 source layers',
            'method': 'centered_all_head_affine_ridge_predictive_layers', 'trained_steps': 0,
            'native_prefix_policy': str(NATIVE_PREFIX)}
    mapper = AffineCacheMapper(meta)
    with torch.no_grad():
        for layer, c in enumerate(choices):
            for side, (w, b) in enumerate(solved[c, layer]):
                mapper.weight[side, layer].copy_(w.float())
                mapper.bias[side, layer].copy_(b.float())
    aligned_error = statistics.fmean(sum(r['heldout_normalized_error_k_v'][0]) for r in report)
    chosen_error = statistics.fmean(sum(r['heldout_normalized_error_k_v'][r['chosen_candidate']]) for r in report)
    return mapper.eval().requires_grad_(False), {'alpha': alpha, 'layers': report,
        'mean_heldout_kv_error_aligned': aligned_error, 'mean_heldout_kv_error_selected': chosen_error,
        'layers_moved_from_aligned': sum(c != 0 for c in choices)}


# -------------------------------------------------------- cold paths ------

def kl_full(reference_logits, candidate_logits):
    p = torch.log_softmax(reference_logits.float(), -1)
    q = torch.log_softmax(candidate_logits.float().to(p.device), -1)
    return max(0., float((p.exp()*(p-q)).sum()))


def cold_first(runtime, arm, item, mappers, *, native_prefix=NATIVE_PREFIX):
    """One synchronized cold execution through first-token logits.

    arm: native | native_split | source | <mapper name>. Returns
    (cache, logits, timing). Timing covers every model/mapping operation on
    the path, from token IDs on host to first-token selection.
    """
    full, prefix, suffix = item['full'], item['prefix'], item['suffix']
    times = {'source_prefill_ms': 0., 'native_prefix_ms': 0., 'map_ms': 0., 'target_ms': 0.}
    tokens = {'source_tokens': 0, 'target_tokens': 0, 'imported_tokens': 0}
    fallback = False
    runtime.sync()
    started = time.perf_counter()
    if arm in ('native', 'source'):
        model = runtime.target if arm == 'native' else runtime.source
        out, times['target_ms'] = runtime.timed(lambda: forward(model, full))
        tokens['source_tokens' if arm == 'source' else 'target_tokens'] = len(full)
    elif arm == 'native_split':
        cache, times['native_prefix_ms'] = runtime.timed(lambda: forward(runtime.target, prefix).past_key_values)
        out, times['target_ms'] = runtime.timed(lambda: forward(runtime.target, suffix, cache))
        tokens['target_tokens'] = len(full)
    else:
        mapper = mappers[arm]
        kind = 'doc_affine' if isinstance(mapper, AffineCacheMapper) else 'legacy_full'
        start = native_prefix if kind == 'doc_affine' else 0
        if len(prefix) <= start:
            fallback = True
            out, times['target_ms'] = runtime.timed(lambda: forward(runtime.target, full))
            tokens['target_tokens'] = len(full)
        else:
            source, times['source_prefill_ms'] = runtime.timed(
                lambda: legacy(forward(runtime.source, prefix).past_key_values))
            native_rows = None
            if start:
                native_rows, times['native_prefix_ms'] = runtime.timed(
                    lambda: legacy(forward(runtime.target, prefix[:start]).past_key_values))
            def mapped():
                with torch.inference_mode():
                    if kind == 'doc_affine':
                        return make_cache(map_document(mapper, source, runtime.source, runtime.target,
                                                       start=start, native_rows=native_rows))
                    return mapper.apply(make_cache(source), runtime.source, runtime.target)
            cache, times['map_ms'] = runtime.timed(mapped)
            if cache.get_seq_length() != len(prefix):
                raise ValueError('Imported cache length differs from the document prefix')
            del source, native_rows
            out, times['target_ms'] = runtime.timed(lambda: forward(runtime.target, suffix, cache))
            tokens.update(source_tokens=len(prefix), target_tokens=len(suffix)+start,
                          imported_tokens=len(prefix)-start, native_prefix_tokens=start)
    runtime.sync()
    total = (time.perf_counter()-started)*1000
    logits = out.logits[0, -1]
    return out.past_key_values, logits, {'native_prefix_tokens': 0, **times, **tokens,
                                         'ttft_ms': total, 'fallback': fallback}


def greedy_continue(runtime, model, cache, first_token, max_new_tokens):
    eos = model.config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    generated = [first_token]
    for _ in range(max_new_tokens-1):
        if generated[-1] in eos:
            break
        out = forward(model, [generated[-1]], cache)
        cache = out.past_key_values
        generated.append(int(out.logits[0, -1].argmax()))
    finish = 'eos' if generated[-1] in eos else 'length'
    text = runtime.tokenizer.decode(generated, skip_special_tokens=True).strip()
    return text, generated, finish


# ------------------------------------------------------------ training ----

def teacher_logprobs(runtime, prefix, suffixes):
    """Native target: one document cache, then each native query suffix."""
    with torch.inference_mode():
        native = legacy(forward(runtime.target, prefix).past_key_values)
        result = []
        for suffix in suffixes:
            cache = make_cache([(k, v) for k, v in native])
            logits = forward(runtime.target, suffix, cache, all_logits=True).logits[0]
            result.append(torch.log_softmax(logits.float(), -1))
            del cache
    return native, result


def distillation_loss(student_logits, teacher_logp, answer_weight=1.):
    """Mean full-vocabulary KL(native || mapped) over every native query
    position, plus extra weight on the answer position (last)."""
    q = torch.log_softmax(student_logits.float(), -1)
    kl = (teacher_logp.exp()*(teacher_logp-q)).sum(-1)
    return kl.mean()+answer_weight*kl[-1], float(kl[-1].detach())


def accumulate_gradient(runtime, mapper, items):
    """Add d(mean distillation loss)/d(mapper) to mapper .grad; return (loss, answer KLs).

    Exact gradient in two stages so the mapping graph for a whole ~8K-token
    document is never held at once (a one-shot backward ran out of 24 GB):
    1) map without grad, treat the cache rows as leaves, run each question's
       forward/backward separately and accumulate d(loss)/d(rows);
    2) recompute the mapping one layer at a time with grad and push the
       stored row gradients into the mapper parameters.
    """
    prefix = items[0]['prefix']
    if any(i['prefix'] != prefix for i in items):
        raise ValueError('Questions in one step must share the exact document prefix')
    for model in (runtime.source, runtime.target):  # base models stay frozen; no 1.7B grads
        model.requires_grad_(False)
    with torch.inference_mode():
        source = legacy(forward(runtime.source, prefix).past_key_values)
    native, teachers = teacher_logprobs(runtime, prefix, [i['suffix'] for i in items])
    source = [(k.clone(), v.clone()) for k, v in source]
    native = [(k[:, :, :NATIVE_PREFIX].clone(), v[:, :, :NATIVE_PREFIX].clone()) for k, v in native]
    teachers = [t.clone() for t in teachers]
    with torch.no_grad():
        mapped = map_document(mapper, source, runtime.source, runtime.target,
                              start=NATIVE_PREFIX, native_rows=native)
    leaves = [tuple(t.detach().requires_grad_(True) for t in pair) for pair in mapped]
    del mapped
    total, answer_kls = 0., []
    for item, teacher in zip(items, teachers):
        out = forward(runtime.target, item['suffix'], make_cache(leaves), all_logits=True, grad=True)
        loss, answer_kl = distillation_loss(out.logits[0], teacher)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite distillation loss')
        (loss/len(items)).backward()
        total += float(loss.detach())/len(items)
        answer_kls.append(answer_kl)
        del out, loss
    for layer, pair in enumerate(leaves):
        if pair[0].grad is None and pair[1].grad is None:
            continue
        rows = map_document(mapper, source, runtime.source, runtime.target, start=NATIVE_PREFIX,
                            native_rows=native, only_layers=[layer])[layer]
        grads = [t.grad if t.grad is not None else torch.zeros_like(t) for t in pair]
        torch.autograd.backward(list(rows), grads)
        del rows, grads
    return total, answer_kls


def train_step(runtime, mapper, optimizer, items, *, max_norm=1.):
    optimizer.zero_grad(set_to_none=True)
    mapper.train()
    loss, answer_kls = accumulate_gradient(runtime, mapper, items)
    norm = float(torch.nn.utils.clip_grad_norm_(mapper.parameters(), max_norm))
    if not math.isfinite(norm):
        raise ValueError('Nonfinite mapper gradient')
    optimizer.step()
    mapper.eval()
    return {'loss': loss, 'answer_kl': statistics.fmean(answer_kls), 'grad_norm': norm}


def validation_teachers(runtime, items):
    """Native full-prompt answer logits per validation item, stored on CPU."""
    result = {}
    for item in items:
        with torch.inference_mode():
            logits = forward(runtime.target, item['full']).logits[0, -1].float().cpu()
        result[item['example'].id] = logits
    return result


def validate(runtime, mapper, items, teachers):
    groups = {}
    for item in items:
        groups.setdefault(json_digest(item['prefix']), []).append(item)
    kls, agree, correct = [], 0, 0
    with torch.inference_mode():
        for group in groups.values():
            prefix = group[0]['prefix']
            source = legacy(forward(runtime.source, prefix).past_key_values)
            native = legacy(forward(runtime.target, prefix[:NATIVE_PREFIX]).past_key_values)
            rows = map_document(mapper, source, runtime.source, runtime.target,
                                start=NATIVE_PREFIX, native_rows=native)
            for item in group:
                logits = forward(runtime.target, item['suffix'], make_cache(rows)).logits[0, -1].float().cpu()
                reference = teachers[item['example'].id]
                kls.append(kl_full(reference, logits))
                tokens = option_token_ids(runtime.tokenizer, item['example'].choices)
                mine = score_option_logits(logits, tokens, item['example'].answer)
                theirs = score_option_logits(reference, tokens, item['example'].answer)
                agree += mine['decision_answer'] == theirs['decision_answer']
                correct += mine['decision_correct']
            del source, native, rows
    n = len(items)
    return {'mean_answer_kl': statistics.fmean(kls), 'median_answer_kl': statistics.median(kls),
            'native_decision_agreement': agree/n, 'decision_accuracy': correct/n, 'items': n}


# ---------------------------------------------------------- statistics ----

def bootstrap(rows, value, *, cluster='document_id', resamples=10000, seed=19):
    """Percentile CI of a mean, resampling whole clusters with replacement."""
    groups = {}
    for row in rows:
        groups.setdefault(row[cluster], []).append(value(row))
    keys = sorted(groups)
    if not keys:
        return None
    sums = [sum(groups[k]) for k in keys]
    counts = [len(groups[k]) for k in keys]
    rng = random.Random(seed)
    estimates = []
    for _ in range(resamples):
        picks = [rng.randrange(len(keys)) for _ in keys]
        estimates.append(sum(sums[i] for i in picks)/sum(counts[i] for i in picks))
    estimates.sort()
    point = sum(sums)/sum(counts)
    return {'estimate': point, 'ci95': [estimates[int(.025*resamples)], estimates[int(.975*resamples)-1]],
            'clusters': len(keys), 'items': sum(counts), 'resamples': resamples}


def paired_rows(rows, arm, reference='native', metric='decision_correct'):
    by = {(r['variant'], r['id']): r for r in rows}
    result = []
    for (variant, identifier), row in by.items():
        if variant != arm:
            continue
        other = by[(reference, identifier)]
        result.append({'document_id': row['document_id'],
                       'difference': float(row.get(metric) is True)-float(other.get(metric) is True)})
    return result


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def dumps(value):
    return json.dumps(value, indent=2, allow_nan=False, sort_keys=True)+'\n'

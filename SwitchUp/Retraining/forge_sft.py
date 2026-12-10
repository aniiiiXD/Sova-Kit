"""Forge SFT: train a clan's disciple on its train kata, then gate it on the clan's shuriken drills.

The worker dispatches here when the manifest's training_method is 'forge-sft' and passes
itself in, so the adapter layers, checkpoint save and artifact writing are the worker's
own. Loss is on the assistant turns the dataset marks (replies and tool calls) only.

The gate is paired: every drill is replayed greedily with the adapter off (the same base
weights) and on, both are scored against the sensei's recorded action with Shuriken's
scorer, and the adapter passes only when the low end of the 95% range of its per-case
gain is above zero over at least `min_gate_cases` drills. Torch is imported only inside
the functions that need it, so encoding, reply parsing and the gate statistics can be
checked on a laptop without it.
"""
import json
import random
import re
from time import monotonic

from switchit import bench
from switchit.contracts import require
from switchit.providers import to_openai_messages, to_openai_tools

BOOTSTRAP_ROUNDS = 2000
_CALL = re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>', re.DOTALL)


def chat(messages):
    """Canonical messages as the chat template expects them (Qwen wants argument objects)."""
    converted = to_openai_messages(messages)
    for message in converted:
        for call in message.get('tool_calls') or []:
            try:
                call['function']['arguments'] = json.loads(call['function']['arguments'])
            except (TypeError, ValueError):
                pass
    while len(converted) > 1 and converted[0]['role'] == converted[1]['role'] == 'system':
        converted[0]['content'] += '\n\n' + converted.pop(1)['content']
    return converted


def render(tokenizer, messages, tools, generation):
    return tokenizer.apply_chat_template(chat(messages), tools=to_openai_tools(tools) or None,
                                         tokenize=False, add_generation_prompt=generation)


def encode_example(tokenizer, example, tools, max_tokens):
    """(input ids, labels) with labels only on the marked assistant turns, or None.

    Each turn's span is the text its message adds after the generation prompt, so the
    disciple learns exactly what it would have to generate there, end marker included.
    None when the template re-renders history (the spans would not line up) or when no
    marked turn fits in max_tokens."""
    messages, targets = example['messages'], sorted(example['targets'])
    if not targets:
        return None
    full = render(tokenizer, messages[:targets[-1] + 1], tools, False)
    segments, cursor = [], 0
    for index in targets:
        prompt = render(tokenizer, messages[:index], tools, True)
        done = render(tokenizer, messages[:index + 1], tools, False)
        if not (done.startswith(prompt) and full.startswith(done) and len(prompt) >= cursor):
            return None
        segments += [(full[cursor:len(prompt)], False), (full[len(prompt):len(done)], True)]
        cursor = len(done)
    ids, labels = [], []
    for text, learn in segments:
        if text:
            piece = tokenizer(text, add_special_tokens=False).input_ids
            ids += piece
            labels += piece if learn else [-100] * len(piece)
    ids, labels = ids[:max_tokens], labels[:max_tokens]
    if all(label == -100 for label in labels[1:]):
        return None
    return ids, labels


def encode_all(tokenizer, rows, tools, max_tokens):
    encoded, skipped = [], 0
    for row in rows:
        pair = encode_example(tokenizer, row, tools, max_tokens)
        if pair is None:
            skipped += 1
        else:
            encoded.append(pair)
    return encoded, skipped


def parse_reply(text):
    """A generated reply as the scorer reads it: text, plus any <tool_call> JSON blocks."""
    calls = []
    for raw in _CALL.findall(text):
        try:
            call = json.loads(raw)
        except ValueError:
            continue
        if isinstance(call, dict) and isinstance(call.get('name'), str):
            arguments = call.get('arguments')
            calls.append({'name': call['name'], 'arguments': arguments if isinstance(arguments, dict) else {}})
    return {'text': _CALL.sub('', text).strip(), 'tool_calls': calls}


def _bootstrap(values, seed):
    pick = random.Random(seed).choices
    return sorted(sum(pick(values, k=len(values))) / len(values) for _ in range(BOOTSTRAP_ROUNDS))


def paired_gate(base, adapter, seed, min_cases):
    """Gate the adapter on drills both sides scored: the gain's 95% range must sit above zero."""
    shared = sorted(set(base) & set(adapter))
    gains = [adapter[case]['score'] - base[case]['score'] for case in shared]
    means = _bootstrap(gains, seed) if gains else []
    low = round(means[int(0.025 * (len(means) - 1))], 4) if means else None
    high = round(means[int(0.975 * (len(means) - 1))], 4) if means else None
    enough = len(shared) >= min_cases
    return {
        'candidate_passed_gate': bool(enough and low is not None and low > 0),
        'cases': len(shared), 'min_cases': min_cases, 'enough_cases': enough,
        'mean_gain': round(sum(gains) / len(gains), 4) if gains else None, 'gain_low': low, 'gain_high': high,
        'repaired_case_ids': [c for c in shared if not base[c]['same_action'] and adapter[c]['same_action']],
        'regressed_case_ids': [c for c in shared if base[c]['same_action'] and not adapter[c]['same_action']],
        'base': bench.summarize([base[c] for c in shared]),
        'adapter': bench.summarize([adapter[c] for c in shared]),
    }


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def _loss(model, pair):
    import torch
    ids, labels = pair
    inputs = torch.tensor([ids], device=model.device)
    return model(input_ids=inputs, labels=torch.tensor([labels], device=model.device), use_cache=False).loss


def train(model, encoded, validation, config):
    """Per-example loss on the marked turns, accumulated over batch_size examples per step."""
    import torch
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config['learning_rate'], weight_decay=0)
    rng, order = random.Random(config['seed']), list(range(len(encoded)))
    step, losses, held = config['batch_size'], [], []
    for epoch in range(config['epochs']):
        model.train()
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for position, index in enumerate(order, 1):
            loss = _loss(model, encoded[index])
            require(torch.isfinite(loss).item(), 'training loss became non-finite')
            (loss / step).backward()
            total += loss.detach().item()
            if position % step == 0 or position == len(order):
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        losses.append(total / len(order))
        model.eval()
        with torch.no_grad():
            held.append(sum(_loss(model, pair).item() for pair in validation) / len(validation) if validation else None)
        print(f'epoch={epoch + 1} mean_loss={losses[-1]:.4f} validation_loss={held[-1]}', flush=True)
    return losses, held


def replay_case(model, tokenizer, adapters, tools, case, config, use_adapter):
    """One drill, greedy, with the adapter on or off; None when the context does not fit."""
    import torch
    for adapter in adapters.values():
        adapter.enabled, adapter.use_reference = use_adapter, False
    prompt = render(tokenizer, case['messages'], tools, True)
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    if len(ids) + config['replay_tokens'] > config['replay_context_tokens']:
        return None
    started = monotonic()
    tokens = torch.tensor([ids], device=model.device)
    with torch.inference_mode():
        output = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens), do_sample=False,
                                max_new_tokens=config['replay_tokens'], pad_token_id=tokenizer.pad_token_id)
    generated = output[0, len(ids):]
    reply = parse_reply(tokenizer.decode(generated, skip_special_tokens=True))
    scored = bench.score_action(case['expected'], reply)
    return {**scored, 'input_tokens': len(ids), 'output_tokens': len(generated),
            'latency_ms': round((monotonic() - started) * 1000), 'actual': {**reply, 'text': reply['text'][:600]}}


def _mean(lines, key):
    values = [line[key] for line in lines]
    return round(sum(values) / len(values), 1) if values else None


def run(model, tokenizer, config, source, output, worker):
    """Train the adapter, save it, replay the drills paired and write the artifacts."""
    import torch
    output.mkdir(parents=True, exist_ok=True)
    adapters = worker.install_adapters(model, config['rank'], config['alpha'])
    frozen = {name: p._version for name, p in model.named_parameters() if not p.requires_grad}
    dataset = json.loads((source / 'forge-dataset.json').read_text())
    require(dataset['dataset_digest'] == config['dataset_digest'], 'Forge dataset differs from the manifest')
    tools = dataset['tools']
    encoded, skipped = encode_all(tokenizer, _read_jsonl(source / 'forge-train.jsonl'), tools,
                                  config['max_context_tokens'])
    validation, _ = encode_all(tokenizer, _read_jsonl(source / 'forge-validation.jsonl'), tools,
                               config['max_context_tokens'])
    require(encoded, 'no training example could be encoded with this chat template')
    losses, held = train(model, encoded, validation, config)
    if frozen != {name: p._version for name, p in model.named_parameters() if not p.requires_grad}:
        raise ValueError('the base model changed during adapter training')
    adapter_digest = worker.save_adapter(adapters, config, output)

    drills = json.loads((source / 'drills.json').read_text())
    require(drills['digest'] == config['drills_digest'], 'shuriken drills differ from the manifest')
    lines, results, too_long = [], {'base': {}, 'adapter': {}}, 0
    model.eval()
    for case in drills['cases']:
        base = replay_case(model, tokenizer, adapters, drills['tools'], case, config, False)
        if base is None:
            too_long += 1
            continue
        tuned = replay_case(model, tokenizer, adapters, drills['tools'], case, config, True)
        results['base'][case['case_id']], results['adapter'][case['case_id']] = base, tuned
        lines.append({'case_id': case['case_id'], 'base': base, 'adapter': tuned})
    gate = paired_gate(results['base'], results['adapter'], config['drills_digest'], config['min_gate_cases'])
    report = {**gate, 'clan': config['clan'], 'model': config['model'], 'revision': config['revision'],
              'adapter_sha256': adapter_digest, 'training_method': 'forge-sft',
              'training_examples': len(encoded), 'validation_examples': len(validation),
              'examples_skipped_by_template': skipped, 'epoch_losses': losses, 'validation_losses': held,
              'drills': len(drills['cases']), 'drills_too_long': too_long,
              'latency_ms': {side: _mean(list(results[side].values()), 'latency_ms') for side in results},
              'output_tokens': {side: _mean(list(results[side].values()), 'output_tokens') for side in results},
              'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
              'peak_gpu_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
              'next': 'serve the adapter (e.g. vLLM --enable-lora), register it (switchit.api.register_endpoint) '
                      'and compare it against the reference under the bar (switchit.api.compare_models)'}
    worker._write(output / 'replay.json', lines)
    worker._write(output / 'manifest.json', config)
    worker._write(output / 'report.json', report)
    return report

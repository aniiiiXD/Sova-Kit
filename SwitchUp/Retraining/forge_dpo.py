"""Forge DPO: preference training for a clan's disciple, then the same drill gate as SFT.

The worker dispatches here when the manifest's training_method is 'forge-dpo' and passes
itself in, so the adapter layers, checkpoint save and artifact writing are the worker's own.

Each pair from switchit.api.best_of_n is the conversation two tries shared (the prompt), then
the winning try's next message (chosen) and a failed try's (rejected). DPO
(arXiv 2305.18290) moves the policy towards the chosen reply and away from the rejected one,
measured against a frozen reference. The reference here is the same base weights with the
LoRA layers switched off (the switch forge_sft.replay_case uses), so no second model is
loaded. The loss per pair is

    -log sigmoid(beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)))

where each term is the summed log-probability of the final assistant message's tokens only.
Reference log-probabilities are computed once, before training, under no_grad.

The gate is forge_sft's: every drill replayed with the adapter off and on, scored against
the sensei's recorded action, passing only when the low end of the 95% range of the gain
is above zero. Torch is imported only inside the functions that need it, so encoding and
the loss arithmetic can be checked on a laptop without it.
"""
import hashlib
import json
import math
import random

import forge_sft
from forge_sft import render
from switchit.contracts import require


# ---------------------------------------------------------------------------
# Pairs into token ids (no torch)
# ---------------------------------------------------------------------------


def pair_messages(pair):
    """(chosen messages, rejected messages): the shared prompt, then one assistant message each."""
    prompt = list(pair.get('prompt') or [])
    chosen, rejected = pair.get('chosen'), pair.get('rejected')
    require(prompt, f"pair {pair.get('pair_id')} has no prompt")
    require(all(isinstance(side, dict) and side.get('role') == 'assistant' for side in (chosen, rejected)),
            f"pair {pair.get('pair_id')} needs one assistant message on each side")
    return prompt + [chosen], prompt + [rejected]


def _encode_reply(tokenizer, messages, tools, max_tokens):
    """(ids, labels) with labels only on the text the final message adds after the generation prompt."""
    prompt = render(tokenizer, messages[:-1], tools, True)
    done = render(tokenizer, messages, tools, False)
    if not done.startswith(prompt) or len(done) == len(prompt):
        return None
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    reply_ids = tokenizer(done[len(prompt):], add_special_tokens=False).input_ids
    if not prompt_ids or not reply_ids or len(prompt_ids) + len(reply_ids) > max_tokens:
        return None
    return prompt_ids + reply_ids, [-100] * len(prompt_ids) + reply_ids


def encode_pair(tokenizer, pair, tools, max_tokens):
    """((chosen ids, labels), (rejected ids, labels)), or None.

    The labels cover exactly what the model would have to generate for the final assistant
    message, end marker included; every prompt token is -100. None when the template
    re-renders history (the span would not line up) or when either side does not fit in
    max_tokens: nothing is cut, so a pair is learned whole or not at all."""
    sides = [_encode_reply(tokenizer, messages, tools, max_tokens) for messages in pair_messages(pair)]
    if None in sides:
        return None
    return sides[0], sides[1]


def encode_all(tokenizer, pairs, tools, max_tokens):
    encoded, skipped = [], 0
    for pair in pairs:
        sides = encode_pair(tokenizer, pair, tools, max_tokens)
        if sides is None:
            skipped += 1
        else:
            encoded.append(sides)
    return encoded, skipped


# ---------------------------------------------------------------------------
# The loss in plain Python: the reference the torch code is checked against
# ---------------------------------------------------------------------------


def _log_softmax_at(row, index):
    top = max(row)
    return row[index] - top - math.log(sum(math.exp(value - top) for value in row))


def sequence_logprob_reference(logit_rows, labels):
    """Summed log-probability of the labelled tokens. logit_rows[t] are the logits a causal
    model gives after reading token t, so they predict token t + 1; -100 labels are skipped."""
    require(len(logit_rows) == len(labels), 'one row of logits per token')
    return sum(_log_softmax_at(logit_rows[t - 1], labels[t]) for t in range(1, len(labels)) if labels[t] != -100)


def reward_margin(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta):
    return beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected))


def dpo_loss_reference(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta):
    """-log(sigmoid(margin)), written so a large margin of either sign stays finite."""
    z = reward_margin(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta)
    return math.log1p(math.exp(-z)) if z >= 0 else -z + math.log1p(math.exp(z))


def preference_summary(policy, reference, beta):
    """Mean loss, mean reward margin, the share with a positive margin, and the share where
    the model gives the chosen reply a higher log-probability than the rejected one."""
    count = len(policy)
    if not count:
        return {'pairs': 0, 'mean_loss': None, 'mean_reward_margin': None, 'reward_accuracy': None,
                'prefers_chosen': None}
    rows = list(zip(policy, reference))
    margins = [reward_margin(pc, pr, rc, rr, beta) for (pc, pr), (rc, rr) in rows]
    losses = [dpo_loss_reference(pc, pr, rc, rr, beta) for (pc, pr), (rc, rr) in rows]
    return {'pairs': count, 'mean_loss': round(sum(losses) / count, 4),
            'mean_reward_margin': round(sum(margins) / count, 4),
            'reward_accuracy': round(sum(margin > 0 for margin in margins) / count, 4),
            'prefers_chosen': round(sum(pc > pr for pc, pr in policy) / count, 4)}


# ---------------------------------------------------------------------------
# Torch
# ---------------------------------------------------------------------------


def logprob_from_logits(logits, labels):
    """Torch twin of sequence_logprob_reference: logits [tokens, vocab], labels [tokens]."""
    import torch
    target = torch.as_tensor(labels, device=logits.device)[1:]
    positions = (target != -100).nonzero().squeeze(-1)
    rows = logits[:-1].index_select(0, positions).float()
    picked = target.index_select(0, positions)
    return torch.log_softmax(rows, dim=-1).gather(-1, picked.unsqueeze(-1)).sum()


def sequence_logprob(model, side):
    import torch
    ids, labels = side
    inputs = torch.tensor([ids], device=model.device)
    return logprob_from_logits(model(input_ids=inputs, use_cache=False).logits[0], labels)


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta):
    import torch
    margin = beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected))
    return -torch.nn.functional.logsigmoid(margin)


def set_adapters(adapters, enabled):
    """The switch forge_sft.replay_case uses: off means exactly the base weights."""
    for adapter in adapters.values():
        adapter.enabled, adapter.use_reference = enabled, False


def logprobs(model, adapters, encoded, use_adapter):
    """(chosen, rejected) log-probabilities per pair, without gradients."""
    import torch
    set_adapters(adapters, use_adapter)
    model.eval()
    with torch.no_grad():
        values = [(sequence_logprob(model, chosen).item(), sequence_logprob(model, rejected).item())
                  for chosen, rejected in encoded]
    set_adapters(adapters, True)
    return values


def train(model, adapters, encoded, reference, validation, validation_reference, config):
    """DPO over the train pairs, batch_size pairs per optimizer step; per-epoch train and validation loss."""
    import torch
    beta, step = config['beta'], config['batch_size']
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config['learning_rate'], weight_decay=0)
    rng, order = random.Random(config['seed']), list(range(len(encoded)))
    losses, held = [], []
    for epoch in range(config['epochs']):
        set_adapters(adapters, True)
        model.train()
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for position, index in enumerate(order, 1):
            chosen, rejected = encoded[index]
            ref_chosen, ref_rejected = reference[index]
            loss = dpo_loss(sequence_logprob(model, chosen), sequence_logprob(model, rejected),
                            ref_chosen, ref_rejected, beta)
            require(torch.isfinite(loss).item(), 'training loss became non-finite')
            (loss / step).backward()
            total += loss.detach().item()
            if position % step == 0 or position == len(order):
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        losses.append(total / len(order))
        held.append(preference_summary(logprobs(model, adapters, validation, True), validation_reference,
                                       beta)['mean_loss'] if validation else None)
        print(f'epoch={epoch + 1} mean_loss={losses[-1]:.4f} validation_loss={held[-1]}', flush=True)
    model.eval()
    return losses, held


def _drill_gate(model, tokenizer, adapters, source, config):
    """forge_sft's paired replay on the clan's drills: adapter off, then on, case by case."""
    drills = json.loads((source / 'drills.json').read_text())
    require(drills['digest'] == config['drills_digest'], 'shuriken drills differ from the manifest')
    lines, results, too_long = [], {'base': {}, 'adapter': {}}, 0
    model.eval()
    for case in drills['cases']:
        base = forge_sft.replay_case(model, tokenizer, adapters, drills['tools'], case, config, False)
        if base is None:
            too_long += 1
            continue
        tuned = forge_sft.replay_case(model, tokenizer, adapters, drills['tools'], case, config, True)
        results['base'][case['case_id']], results['adapter'][case['case_id']] = base, tuned
        lines.append({'case_id': case['case_id'], 'base': base, 'adapter': tuned})
    gate = forge_sft.paired_gate(results['base'], results['adapter'], config['drills_digest'],
                                 config['min_gate_cases'])
    return gate, lines, results, len(drills['cases']), too_long


def run(model, tokenizer, config, source, output, worker):
    """Train the adapter on the pairs, save it, replay the drills paired and write the artifacts."""
    import torch
    output.mkdir(parents=True, exist_ok=True)
    adapters = worker.install_adapters(model, config['rank'], config['alpha'])
    frozen = {name: p._version for name, p in model.named_parameters() if not p.requires_grad}
    dataset = json.loads((source / 'forge-dataset.json').read_text())
    require(dataset['dataset_digest'] == config['dataset_digest'], 'Forge dataset differs from the manifest')
    pairs_path = source / 'forge-pairs.jsonl'
    require(hashlib.sha256(pairs_path.read_bytes()).hexdigest() == dataset['files'].get('pairs.jsonl'),
            'preference pairs differ from the dataset manifest')
    rows = forge_sft._read_jsonl(pairs_path)
    tools, beta, limit = dataset['tools'], config['beta'], config['max_context_tokens']
    encoded, skipped = encode_all(tokenizer, [r for r in rows if r.get('split') == 'train'], tools, limit)
    validation, skipped_validation = encode_all(tokenizer, [r for r in rows if r.get('split') == 'validation'],
                                                tools, limit)
    require(encoded, 'no train preference pair could be encoded with this chat template')

    reference = logprobs(model, adapters, encoded, False)
    validation_reference = logprobs(model, adapters, validation, False)
    # The adapter starts at zero (lora_B is zero-initialised), so before training the policy is the reference.
    before = {'train': preference_summary(reference, reference, beta),
              'validation': preference_summary(validation_reference, validation_reference, beta)}
    losses, held = train(model, adapters, encoded, reference, validation, validation_reference, config)
    after = {'train': preference_summary(logprobs(model, adapters, encoded, True), reference, beta),
             'validation': preference_summary(logprobs(model, adapters, validation, True), validation_reference,
                                              beta)}
    if frozen != {name: p._version for name, p in model.named_parameters() if not p.requires_grad}:
        raise ValueError('the base model changed during adapter training')
    adapter_digest = worker.save_adapter(adapters, config, output)

    gate, lines, results, drill_count, too_long = _drill_gate(model, tokenizer, adapters, source, config)
    report = {**gate, 'clan': config['clan'], 'model': config['model'], 'revision': config['revision'],
              'adapter_sha256': adapter_digest, 'training_method': 'forge-dpo', 'beta': beta,
              'pairs_used': {'train': len(encoded), 'validation': len(validation)},
              'pairs_skipped': {'train': skipped, 'validation': skipped_validation,
                                'reason': 'the chat template re-renders history, or a side does not fit '
                                          'max_context_tokens'},
              'preference': {'before': before, 'after': after,
                             'before_basis': 'the adapter starts at zero, so before training the policy '
                                             'is the reference'},
              'epoch_losses': losses, 'validation_losses': held,
              'drills': drill_count, 'drills_too_long': too_long,
              'latency_ms': {side: forge_sft._mean(list(results[side].values()), 'latency_ms') for side in results},
              'output_tokens': {side: forge_sft._mean(list(results[side].values()), 'output_tokens')
                                for side in results},
              'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
              'peak_gpu_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
              'next': 'serve the adapter (e.g. vLLM --enable-lora), register it (switchit.api.register_endpoint) '
                      'and compare it against the reference under the bar (switchit.api.compare_models)'}
    worker._write(output / 'replay.json', lines)
    worker._write(output / 'manifest.json', config)
    worker._write(output / 'report.json', report)
    return report

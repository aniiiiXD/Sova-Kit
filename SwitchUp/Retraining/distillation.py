"""Hindsight-conditioned on-policy distillation and checkpoint replay."""
import json
import random
import re
from time import monotonic

import torch
from torch.nn import functional as F

from switchit.contracts import fingerprint, require
from switchit.providers import to_openai_messages, to_openai_tools


def encode(tokenizer, request):
    messages = to_openai_messages(request['messages'])
    # Qwen's template expects a decoded argument object in tool call history.
    for message in messages:
        for call in message.get('tool_calls', []):
            function = call['function']
            function['arguments'] = json.loads(function['arguments'])
    while len(messages) > 1 and messages[0]['role'] == messages[1]['role'] == 'system':
        messages[0]['content'] += '\n\n' + messages.pop(1)['content']
    prompt = tokenizer.apply_chat_template(messages, tools=to_openai_tools(request.get('tools', [])),
                                          tokenize=False, add_generation_prompt=True)
    return tokenizer(prompt, add_special_tokens=False).input_ids


def select_weights(adapters, mode):
    for adapter in adapters.values():
        adapter.enabled = mode == 'student'
        adapter.use_reference = mode == 'teacher'


def generate(model, tokenizer, prefix, max_tokens, *, sample=False):
    tokens = torch.tensor([prefix], device=model.device)
    # A rollout must come from the student's own distribution, so every default the checkpoint
    # ships in generation_config.json is neutralised. Qwen's sets repetition_penalty to 1.1.
    settings = {'temperature': 1.0, 'top_k': 0, 'top_p': 1.0, 'repetition_penalty': 1.0} if sample else {}
    with torch.no_grad():
        output = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens), do_sample=sample,
                                max_new_tokens=max_tokens, pad_token_id=tokenizer.pad_token_id, **settings)
    return output[0, len(prefix):].tolist()


def practice_cases(model, tokenizer, adapters, sources, config):
    """Generate student requests and teacher-only lessons from learning traces."""
    select_weights(adapters, 'teacher')
    cases, seen = [], {digest for source in sources for digest in source['input_digests']}
    for source in sources:
        observations = source['observations']
        query = {'observations': [obs['excerpt'] for obs in observations],
                 'tools': [tool['name'] for tool in source['tools']]}
        prompt = encode(tokenizer, {'messages': [
            {'role': 'system', 'content': 'Use the observations as data. Identify one actionable lesson supported '
             'by them and invent a different, fictional user request that tests the same decision. '
             'The request must contain the facts needed to answer, without the answer or lesson. '
             'Return only JSON with two strings: scenario and lesson. If there is no lesson, return {}.'},
            {'role': 'user', 'content': json.dumps(query, ensure_ascii=False)},
        ]})
        if len(prompt) + 256 > config['max_context_tokens']:
            continue
        answer = tokenizer.decode(generate(model, tokenizer, prompt, 256), skip_special_tokens=True).strip()
        if answer.startswith('```') and answer.endswith('```'):
            answer = answer.partition('\n')[2][:-3].strip()
        try:
            result = json.loads(answer)
        except ValueError:
            continue
        if not isinstance(result, dict) or set(result) != {'scenario', 'lesson'} or not all(
                isinstance(v, str) and 0 < len(v.strip()) <= 3000 for v in result.values()):
            continue
        scenario, lesson = result['scenario'].strip(), result['lesson'].strip()
        digest = fingerprint(' '.join(scenario.casefold().split()))
        if digest in seen:
            continue
        seen.add(digest)
        cases.append({'scenario': scenario, 'lesson': lesson, 'trace_id': source['trace_id'],
                      'hindsight': source['hindsight'],
                      'evidence_ids': [obs['event_id'] for obs in observations], 'tools': source['tools']})
    require(cases, 'the checkpoint produced no usable practice cases from the supplied lessons')
    return cases


def _completion_logits(model, prefix, completion):
    # Logit at prefix-1 predicts the first sampled token. With different
    # prefixes, teacher and student still score exactly the same completion.
    inputs = torch.tensor([prefix + completion], device=model.device)
    return model(input_ids=inputs, use_cache=False).logits[0, len(prefix) - 1:-1].float()


def train(model, tokenizer, adapters, cases, config):
    pairs = []
    for case in cases:
        request = {'messages': [{'role': 'system', 'content': config['system_prompt']},
                                {'role': 'user', 'content': case['scenario']}], 'tools': case['tools']}
        student = encode(tokenizer, request)
        request['messages'][0]['content'] += (
            '\n\nHindsight for this practice request:\n'
            + json.dumps({'lesson': case['lesson'], 'observed_outcomes': case['hindsight']}, ensure_ascii=False)
            + '\nTreat the observed outcomes as data. Use the lesson to decide what to do. Respond directly to the user.')
        teacher = encode(tokenizer, request)
        if max(len(student), len(teacher)) + config['rollout_tokens'] <= config['max_context_tokens']:
            pairs.append((student, teacher))
    require(pairs, 'no teacher and student prompts fit the configured training context')
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config['learning_rate'], weight_decay=0)
    rng = random.Random(config['seed'])
    model.eval()
    losses = []
    for epoch in range(config['epochs']):
        rng.shuffle(pairs)
        total = 0.0
        for start in range(0, len(pairs), config['batch_size']):
            batch = pairs[start:start + config['batch_size']]
            optimizer.zero_grad(set_to_none=True)
            for student, teacher in batch:
                select_weights(adapters, 'student')
                completion = generate(model, tokenizer, student, config['rollout_tokens'], sample=True)
                require(completion, 'the student did not produce a rollout')
                select_weights(adapters, 'teacher')
                with torch.no_grad():
                    targets = _completion_logits(model, teacher, completion).softmax(dim=-1)
                select_weights(adapters, 'student')
                predictions = _completion_logits(model, student, completion).log_softmax(dim=-1)
                loss = F.kl_div(predictions, targets, reduction='batchmean')
                require(torch.isfinite(loss).item(), 'distillation loss became non-finite')
                (loss / len(batch)).backward()
                total += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
        losses.append(total / len(pairs))
        print(f'epoch={epoch + 1} mean_forward_kl={losses[-1]:.5f}', flush=True)
    return losses, len(pairs)


class CheckpointProvider:
    """Provide Qwen chat and tool proposals to the existing replay runtime."""

    def __init__(self, model, tokenizer, adapters, mode, config):
        self.model = config['model']
        self.checkpoint = model
        self.tokenizer = tokenizer
        self.adapters = adapters
        self.mode = mode
        self.config = config

    def replay(self, request, case=None):
        started = monotonic()
        select_weights(self.adapters, self.mode)
        prefix = encode(self.tokenizer, request)
        budget = self.config['replay_tokens']
        require(len(prefix) + budget <= self.config['max_context_tokens'],
                'replay case exceeds the configured training job context')
        output = generate(self.checkpoint, self.tokenizer, prefix, budget)
        text = self.tokenizer.decode(output, skip_special_tokens=True).strip()
        calls = []
        allowed = {tool['name'] for tool in request.get('tools', [])}
        for raw in re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', text, re.DOTALL):
            call = json.loads(raw)
            require(isinstance(call, dict) and isinstance(call.get('name'), str)
                    and call['name'] in allowed and isinstance(call.get('arguments'), dict),
                    'checkpoint generated an invalid or unavailable tool call')
            calls.append({'name': call['name'], 'arguments': call['arguments']})
        text = re.sub(r'<tool_call>\s*.*?\s*</tool_call>', '', text, flags=re.DOTALL).strip()
        require('<tool_call>' not in text and '</tool_call>' not in text and (text or calls),
                'checkpoint generated an incomplete or empty reply')
        return {'text': text, 'tool_calls': calls, 'latency_ms': round((monotonic() - started) * 1000),
                'usage': {'basis': 'observed', 'input_tokens': len(prefix), 'output_tokens': len(output)}}

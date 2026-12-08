"""Importers against the shapes real agent sessions have, not tidy hand-made ones.

Each fixture copies the structure of a real Claude Code or Codex file from
December 2026: the record order, the repeated lines, and the usage fields.
"""

import json
from pathlib import Path
import tempfile
import unittest

from switchit.importers.claude_code import import_claude_code
from switchit.importers.codex import import_codex
from switchit.normalization import make_call
from switchit.trajectories import build_trajectory


def usage(input_tokens, cached, output_tokens):
    return {'input_tokens': input_tokens, 'cached_input_tokens': cached, 'cache_write_input_tokens': 0,
            'output_tokens': output_tokens, 'reasoning_output_tokens': 0,
            'total_tokens': input_tokens + output_tokens}


def token_count(total, last):
    return {'type': 'event_msg', 'payload': {'type': 'token_count', 'info': {
        'total_token_usage': total, 'last_token_usage': last, 'model_context_window': 258400}}}


def item(payload):
    return {'type': 'response_item', 'payload': payload}


def codex_rollout(with_usage_records=False, with_last=True):
    """Three model requests. Usage follows each request's outputs, the running
    total grows, and one report is repeated, as Codex does."""
    requests = [usage(31494, 0, 199), usage(32819, 30464, 118), usage(32986, 32512, 92)]
    totals, running = [], {}
    for request in requests:
        running = {key: running.get(key, 0) + value for key, value in request.items()}
        totals.append(dict(running))
    report = lambda n: token_count(totals[n], requests[n] if with_last else None)
    record = lambda n: {'type': 'token_usage_record', 'payload': {
        'response_id': f'resp_{n}', 'usage': requests[n], 'thread_token_usage': totals[n]}}
    lines = [
        {'type': 'session_meta', 'payload': {'id': 'thread-1', 'base_instructions': {'text': 'You are Codex.'}}},
        {'type': 'turn_context', 'payload': {'turn_id': 't1', 'model': 'gpt-5.6-terra'}},
        item({'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'Schedule the weekday task'}]}),
        item({'type': 'reasoning', 'summary': []}),
        item({'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Checking the scheduler.'}]}),
        item({'type': 'custom_tool_call', 'call_id': 'c1', 'name': 'apply_patch', 'input': '*** Begin Patch'}),
        *([record(0)] if with_usage_records else []),
        item({'type': 'custom_tool_call_output', 'call_id': 'c1', 'output': 'Done'}),
        report(0),
        report(0),  # Codex repeats a report when only rate limits changed
        item({'type': 'reasoning', 'summary': []}),
        item({'type': 'function_call', 'call_id': 'c2', 'name': 'shell', 'arguments': '{"command": ["ls"]}'}),
        *([record(1)] if with_usage_records else []),
        item({'type': 'function_call_output', 'call_id': 'c2', 'output': 'tasks.json'}),
        report(1),
        item({'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Scheduled.'}]}),
        *([record(2)] if with_usage_records else []),
        report(2),
    ]
    return lines, requests, totals[-1]


def claude_session():
    """One reply written as four lines (thinking, text, two tool uses) with a
    tool result between them, each line repeating the reply's id and usage."""
    reply_usage = {'input_tokens': 2, 'cache_read_input_tokens': 23419,
                   'cache_creation_input_tokens': 28385, 'output_tokens': 515}
    base = {'sessionId': 'session-1', 'requestId': 'req_1'}
    def part(uuid, block, stop='tool_use'):
        return {**base, 'type': 'assistant', 'uuid': uuid, 'timestamp': '2026-12-06T10:00:05Z',
                'message': {'id': 'msg_1', 'role': 'assistant', 'model': 'claude-fable-5-2',
                            'stop_reason': stop, 'content': [block], 'usage': reply_usage}}
    return [
        {**base, 'type': 'user', 'uuid': 'u0', 'timestamp': '2026-12-06T10:00:00Z',
         'message': {'role': 'user', 'content': 'Analyze the folder'}},
        part('a1', {'type': 'thinking', 'thinking': 'Look at the tree first.'}),
        part('a2', {'type': 'text', 'text': 'Reading the folder.'}),
        part('a3', {'type': 'tool_use', 'id': 'toolu_1', 'name': 'Bash', 'input': {'command': 'ls'}}),
        {**base, 'type': 'user', 'uuid': 'u1', 'message': {'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': 'toolu_1', 'content': 'README.md'}]}},
        part('a4', {'type': 'tool_use', 'id': 'toolu_2', 'name': 'Read', 'input': {'file_path': 'README.md'}}),
        {**base, 'type': 'user', 'uuid': 'u2', 'message': {'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': 'toolu_2', 'content': '# Kit'}]}},
        {**base, 'type': 'assistant', 'uuid': 'a5', 'message': {
            'id': 'msg_2', 'role': 'assistant', 'model': 'claude-fable-5-2', 'stop_reason': 'end_turn',
            'content': [{'type': 'text', 'text': 'It is a kit.'}],
            'usage': {'input_tokens': 1, 'cache_read_input_tokens': 51804,
                      'cache_creation_input_tokens': 300, 'output_tokens': 40}}},
    ], reply_usage


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, name, records):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(map(json.dumps, records)) + '\n')
        return path

    def calls(self, importer, kind, path):
        return [make_call(raw, kind, str(path)) for raw in importer(path)]


class CodexUsageTests(Fixture):
    def check(self, calls, requests, total):
        with_usage = [c for c in calls if c['usage']['input_tokens'] is not None]
        self.assertEqual(len(with_usage), len(requests), 'one usage per model request')
        self.assertEqual(sum(c['usage']['input_tokens'] for c in calls if c['usage']['input_tokens']),
                         total['input_tokens'])
        self.assertEqual(sum(c['usage']['output_tokens'] for c in calls if c['usage']['output_tokens']),
                         total['output_tokens'])
        return with_usage

    def test_each_request_counts_once_and_never_the_running_total(self):
        lines, requests, total = codex_rollout()
        calls = self.calls(import_codex, 'codex', self.write('rollout.jsonl', lines))
        with_usage = self.check(calls, requests, total)
        first = with_usage[0]
        self.assertEqual(first['response']['text'], 'Checking the scheduler.')
        self.assertEqual(first['model'], 'gpt-5.6-terra')
        self.assertEqual(first['usage']['input_tokens'], 31494)
        second = with_usage[1]
        self.assertEqual(second['response']['tool_calls'][0]['name'], 'shell')
        self.assertEqual(second['usage']['cache_read_input_tokens'], 30464)

    def test_usage_records_and_token_counts_are_not_both_counted(self):
        lines, requests, total = codex_rollout(with_usage_records=True)
        self.check(self.calls(import_codex, 'codex', self.write('rollout.jsonl', lines)), requests, total)

    def test_rollouts_with_only_running_totals_use_the_difference(self):
        lines, requests, total = codex_rollout(with_last=False)
        with_usage = self.check(self.calls(import_codex, 'codex', self.write('rollout.jsonl', lines)), requests, total)
        self.assertEqual([c['usage']['input_tokens'] for c in with_usage], [r['input_tokens'] for r in requests])


class ClaudeCodeTests(Fixture):
    def test_one_reply_written_as_several_lines_is_one_call(self):
        records, reply_usage = claude_session()
        calls = self.calls(import_claude_code, 'claude-code', self.write('session-1.jsonl', records))
        replies = [c for c in calls if c['model'] == 'claude-fable-5-2']
        self.assertEqual(len(replies), 2)
        self.assertEqual(len({c['call_id'] for c in calls}), len(calls), 'call ids are unique')
        first = replies[0]
        self.assertEqual([t['name'] for t in first['response']['tool_calls']], ['Bash', 'Read'])
        self.assertIn('Reading the folder.', first['response']['text'])
        results = [c['request']['messages'][0] for c in calls if c['model'] == 'tool-result']
        self.assertEqual([(r['name'], r['tool_call_id']) for r in results], [('Bash', 'toolu_1'), ('Read', 'toolu_2')])

    def test_input_counts_the_prompt_cache_and_each_reply_once(self):
        records, reply_usage = claude_session()
        calls = self.calls(import_claude_code, 'claude-code', self.write('session-1.jsonl', records))
        first = [c for c in calls if c['model'] == 'claude-fable-5-2'][0]
        self.assertEqual(first['usage']['input_tokens'], 2 + 23419 + 28385)
        self.assertEqual(first['usage']['cache_read_input_tokens'], 23419)
        self.assertEqual(first['usage']['cache_write_input_tokens'], 28385)
        self.assertEqual(sum(c['usage']['output_tokens'] or 0 for c in calls), 515 + 40)

    def test_a_real_shaped_session_becomes_one_trajectory(self):
        records, _ = claude_session()
        path = self.write('claude/session-1.jsonl', records)
        calls = sorted(self.calls(import_claude_code, 'agents', path), key=lambda c: (c['call_index'], c['call_id']))
        self.assertEqual(len({c['call_id'] for c in calls}), len(calls))
        trajectory = build_trajectory(calls)
        self.assertEqual(trajectory['counts']['tool_calls'], 2)
        self.assertEqual(trajectory['steps'][0]['role'], 'user')

    def test_image_and_tool_reference_results_are_kept_as_labels(self):
        records = [
            {"type": "assistant", "uuid": "a1", "sessionId": "s", "timestamp": "2026-12-01T10:00:00Z",
             "message": {"id": "msg_1", "role": "assistant", "model": "claude-x", "content": [
                 {"type": "tool_use", "id": "toolu_img", "name": "Read", "input": {"file_path": "shot.png"}},
                 {"type": "tool_use", "id": "toolu_ts", "name": "ToolSearch", "input": {"query": "notebook"}}],
                 "usage": {"input_tokens": 5, "output_tokens": 2}}},
            {"type": "user", "uuid": "u1", "sessionId": "s", "timestamp": "2026-12-01T10:00:01Z",
             "message": {"role": "user", "content": [
                 {"type": "tool_result", "tool_use_id": "toolu_img",
                  "content": [{"type": "image", "source": {"type": "base64", "data": "iVBORw0KGgo="}}]},
                 {"type": "tool_result", "tool_use_id": "toolu_ts",
                  "content": [{"type": "tool_reference", "tool_name": "NotebookEdit"}]}]}},
        ]
        path = self.write('claude/session-img.jsonl', records)
        results = {c['request']['messages'][0]['tool_call_id']: c['request']['messages'][0]['content']
                   for c in self.calls(import_claude_code, 'agents', path) if c['model'] == 'tool-result'}
        self.assertEqual(results, {'toolu_img': '[image]', 'toolu_ts': '[tool NotebookEdit]'})

if __name__ == '__main__':
    unittest.main()

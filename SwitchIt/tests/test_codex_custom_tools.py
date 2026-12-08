"""Sanitized Codex custom-tool records preserve freeform source semantics."""
import json
from pathlib import Path
import tempfile
import unittest

from switchit.importers.codex import import_codex
from switchit.normalization import make_call, normalize_tool_call
from switchit.trajectories import build_trajectory

FIXTURE = Path(__file__).parent / 'fixtures/codex-custom-tools.jsonl'


class CodexCustomToolTests(unittest.TestCase):
    def test_native_freeform_input_call_identity_and_output_blocks_survive(self):
        raw = import_codex(FIXTURE)
        self.assertEqual(len(raw), 4)
        calls = [make_call(row, 'codex', str(FIXTURE)) for row in raw]
        custom = next(c for c in calls if c['model'] == 'custom-tool-call')
        tool = custom['response']['tool_calls'][0]
        original = json.loads(FIXTURE.read_text().splitlines()[2])['payload']['input']
        self.assertEqual(tool['type'], 'custom')
        self.assertEqual(tool['input_format'], 'freeform')
        self.assertEqual(tool['input'], original)
        self.assertEqual(tool['arguments'], {'_custom_input': original})
        self.assertEqual(tool['id'], 'call-custom-1')
        self.assertEqual(custom['source_record_id'], 'ctc-synthetic')
        result = next(c for c in calls if c['model'] == 'tool-result')
        original_output = json.loads(FIXTURE.read_text().splitlines()[3])['payload']['output']
        message = result['request']['messages'][0]
        self.assertEqual(result['provider'], 'openai')
        self.assertEqual(message['tool_call_id'], 'call-custom-1')
        self.assertEqual(message['content'], original_output)
        self.assertEqual(message['content_blocks'], original_output)
        self.assertEqual(message['output_format'], 'content_blocks')
        steps = build_trajectory(calls)['steps']
        call_step = next(step for step in steps if step['role'] == 'assistant' and step['tool_calls'])
        self.assertEqual(call_step['tool_calls'][0]['input'], original)
        result_step = next(step for step in steps if step['role'] == 'tool')
        self.assertEqual(result_step['tool_call_id'], 'call-custom-1')
        self.assertEqual(steps.index(result_step), steps.index(call_step) + 1)

    def test_custom_json_looking_input_remains_freeform_and_secrets_are_redacted(self):
        text = '{"command":"echo safe"}\n// api_key=sk-abcdefghijklmnop1234\nnext();\n'
        normalized = normalize_tool_call({'type': 'custom', 'name': 'custom', 'input': text, 'call_id': 'c'})
        self.assertIsInstance(normalized['input'], str)
        self.assertEqual(normalized['arguments'], {'_custom_input': normalized['input']})
        self.assertIn('\n// api_key=[REDACTED]\nnext();\n', normalized['input'])
        self.assertNotIn('abcdefghijklmnop', normalized['input'])
        function = normalize_tool_call({'name': 'lookup', 'arguments': '{"account":"A"}'})
        self.assertEqual(function['arguments'], {'account': 'A'})
        self.assertNotIn('type', function)

    def test_missing_custom_input_and_identity_stay_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'unknown.jsonl'
            path.write_text(json.dumps({'type':'response_item','payload':{'type':'custom_tool_call','name':'exec'}})+'\n')
            calls = [make_call(c, 'codex', str(path)) for c in import_codex(path)]
            tool = calls[0]['response']['tool_calls'][0]
            self.assertEqual(tool['input_format'], 'unknown')
            self.assertIsNone(tool['input'])
            self.assertNotIn('id', tool)


if __name__ == '__main__':
    unittest.main()

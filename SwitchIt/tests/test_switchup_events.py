"""SwitchUp records captured model calls as evidence events; they come from the same calls."""
import json
import unittest

from switchit.contracts import ContractError
from switchit.switchup.events import events_from_calls, normalize_event, tool_pairs
from switchit.normalization import make_call
from tests.workflow_support import event


class EventTests(unittest.TestCase):
    def test_normalization_is_idempotent_and_preserves_relationships(self):
        record = event('child', parent_id='parent', tool_call_id='tool-7', payload={'text': 'email me user@example.com'})
        self.assertEqual(normalize_event(record), record)
        self.assertNotIn('user@example.com', json.dumps(record))
        self.assertEqual(record['parent_id'], 'parent')

    def test_invalid_events_are_rejected(self):
        for updates in ({'kind': 'invented'}, {'trace_id': ''}, {'index': -1}, {'source': {}}):
            with self.subTest(updates=updates), self.assertRaises(ContractError):
                normalize_event({**event('e'), **updates})

    def test_missing_and_truncated_evidence_is_explicit(self):
        record = event('large', payload={'text': 'x'*10000})
        self.assertIn('timestamp_missing', record['uncertainty'])
        self.assertIn('payload_truncated', record['uncertainty'])

    def test_canonical_bridge_preserves_tool_ids_and_history_deduplication(self):
        raw = {'trace_id': 't', 'call_id': 'c', 'parentSpanId': 'root', 'timestamp': '2026-01-01',
               'request': {'messages': [{'role': 'tool', 'tool_call_id': 'tool-1', 'content': 'done'}]},
               'response': {'tool_calls': [{'id': 'tool-1', 'name': 'lookup', 'arguments': {}}]}}
        call = make_call(raw, 'fixture', 'fixture.jsonl')
        later = make_call({**raw, 'call_id': 'c2', 'response': {}}, 'fixture', 'fixture.jsonl')
        records = events_from_calls([call, later])
        self.assertEqual(sum(e['kind'] == 'tool_result' for e in records), 1)
        tool = next(e for e in records if e['kind'] == 'tool_call')
        self.assertEqual(tool['tool_call_id'], 'tool-1')
        self.assertEqual(tool['parent_span_id'], 'root')


class ToolPairTests(unittest.TestCase):
    def test_calls_pair_with_one_result_by_identity_not_name(self):
        events = [event('call-1', 'tool_call', index=1, tool_call_id='t1', payload={'name': 'lookup'}),
                  event('result-1', 'tool_result', index=2, tool_call_id='t1', payload={'content': 'ok'}),
                  event('call-2', 'tool_call', index=3, tool_call_id='t2', payload={'name': 'lookup'}),
                  event('result-x', 'tool_result', index=4, tool_call_id='other', payload={'content': 'stray'}),
                  event('call-3', 'tool_call', index=5, tool_call_id='t3', payload={'name': 'send'}),
                  event('result-3', 'tool_result', index=6, tool_call_id='t3', payload={'error': 'denied'})]
        pairs, issues = tool_pairs(events)
        self.assertEqual([(c['event_id'], r['event_id']) for c, r in pairs], [('call-1', 'result-1')])
        self.assertEqual({i['event_id']: i['reason'] for i in issues},
                         {'result-x': 'result_without_one_call', 'call-2': 'missing_or_ambiguous_result',
                          'call-3': 'failed_or_truncated_result'})


class MetadataBoundaryTests(unittest.TestCase):
    def test_new_event_schema_versions_are_not_silently_downgraded(self):
        with self.assertRaises(ContractError):
            normalize_event({**event('x'), 'event_version': 99})

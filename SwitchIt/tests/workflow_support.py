"""Synthetic, credential-free evidence shared by the SwitchUp gate tests."""
from copy import deepcopy
import json
from pathlib import Path

from switchit.switchup.events import normalize_event

FIXTURE = json.loads((Path(__file__).parent / 'fixtures' / 'gate-workflow.json').read_text())


def event(eid, kind='model_call', trace='trace-a', index=0, **fields):
    return normalize_event({'event_id': eid, 'trace_id': trace, 'session_id': trace, 'index': index,
                            'kind': kind, 'source': {'importer': 'synthetic', 'location': 'fixture'}, **fields})


def gate_fixture():
    """A reviewed lookup workflow and its train/holdout suite (look up an account, answer 'active')."""
    return deepcopy(FIXTURE['workflow']), deepcopy(FIXTURE['suite'])

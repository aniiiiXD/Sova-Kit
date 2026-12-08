"""Exact argument/occurrence fixtures; never reuse a result by tool name alone."""
from copy import deepcopy
from collections import defaultdict
from switchit.contracts import fingerprint, require, version


class FixtureSession:
    def __init__(self, document, trace_id=None):
        version(document, 'fixtures_version')
        self.fixtures = deepcopy([f for f in document['fixtures'] if trace_id is None or f['trace_id'] == trace_id])
        require(len({f['fixture_id'] for f in self.fixtures}) == len(self.fixtures), 'duplicate fixture IDs')
        self.counts = defaultdict(int)
        self.used = []

    def resolve(self, name, arguments):
        key = (name, fingerprint(arguments))
        occurrence = self.counts[key]
        self.counts[key] += 1
        matches = [f for f in self.fixtures if f['name'] == name and f['arguments'] == arguments
                   and f['occurrence'] == occurrence and f['fixture_id'] not in self.used]
        if len(matches) != 1:
            return {'status': 'missing' if not matches else 'ambiguous', 'result': None}
        fixture = matches[0]
        self.used.append(fixture['fixture_id'])
        return {'status': 'matched', 'result': deepcopy(fixture['result']), 'fixture_id': fixture['fixture_id']}

"""The reviewed workflow specs SwitchUp replays, and the exact-match tool fixtures replay uses."""
from copy import deepcopy
import unittest

from switchit.contracts import ContractError
from switchit.fixtures import FixtureSession
from switchit.switchup.workflow_builder import validate_workflow, workflow_revision
from tests.workflow_support import gate_fixture


def fixtures(*entries):
    return {'fixtures_version': 1, 'issues': [], 'fixtures': [
        {'fixture_id': f'f{index}', 'trace_id': trace, 'name': 'lookup', 'arguments': arguments,
         'occurrence': occurrence, 'result': result}
        for index, (trace, arguments, occurrence, result) in enumerate(entries)]}


class SpecTests(unittest.TestCase):
    def test_reviewed_spec_validates_and_detects_mutation(self):
        spec, _ = gate_fixture()
        self.assertEqual(validate_workflow(spec, require_reviewed=True), spec)
        changed = deepcopy(spec)
        changed['name'] = 'changed'
        with self.assertRaises(ContractError):
            validate_workflow(changed)

    def test_cycles_and_dangling_dependencies_are_rejected(self):
        spec, _ = gate_fixture()
        for dependency in ('missing', spec['steps'][0]['id']):
            changed = deepcopy(spec)
            changed['steps'][0]['depends_on'] = [dependency]
            changed['revision'] = workflow_revision(changed)
            with self.assertRaises(ContractError):
                validate_workflow(changed)

    def test_branch_contract_is_validated(self):
        spec, _ = gate_fixture()
        spec['steps'][-1]['when'] = {'path': 'inputs.enabled', 'equals': True}
        spec['revision'] = workflow_revision(spec)
        self.assertEqual(validate_workflow(spec), spec)
        spec['steps'][-1]['when'] = {'python': 'arbitrary code'}
        spec['revision'] = workflow_revision(spec)
        with self.assertRaises(ContractError):
            validate_workflow(spec)

    def test_final_answer_depends_on_the_tool_step(self):
        spec, _ = gate_fixture()
        tool = next(step for step in spec['steps'] if step['kind'] == 'tool')
        self.assertIn(tool['id'], spec['steps'][-1]['depends_on'])


class FixtureSessionTests(unittest.TestCase):
    def test_exact_arguments_and_consumption(self):
        session = FixtureSession(fixtures(('trace-a', {'account': 'A'}, 0, 'active')), 'trace-a')
        self.assertEqual(session.resolve('lookup', {'account': 'B'})['status'], 'missing')
        self.assertEqual(session.resolve('lookup', {'account': 'A'})['result'], 'active')
        self.assertEqual(session.resolve('lookup', {'account': 'A'})['status'], 'missing')

    def test_repeated_arguments_match_each_occurrence(self):
        session = FixtureSession(fixtures(('t', {}, 0, 'value-0'), ('t', {}, 1, 'value-1')))
        self.assertEqual(session.resolve('lookup', {})['result'], 'value-0')
        self.assertEqual(session.resolve('lookup', {})['result'], 'value-1')

    def test_cross_trace_results_are_ambiguous_without_scope(self):
        document = fixtures(('trace-a', {'account': 'A'}, 0, 'active'), ('trace-b', {'account': 'A'}, 0, 'active'))
        self.assertEqual(FixtureSession(document).resolve('lookup', {'account': 'A'})['status'], 'ambiguous')
        self.assertEqual(FixtureSession(document, 'trace-b').resolve('lookup', {'account': 'A'})['status'], 'matched')


if __name__ == '__main__':
    unittest.main()

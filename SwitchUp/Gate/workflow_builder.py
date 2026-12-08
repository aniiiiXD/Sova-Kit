"""Validate and version the reviewed workflow specs that SwitchUp replays."""
from switchit.contracts import fingerprint, require, topological_order, version
from switchit.switchup.tool_simulation import validate_tool_simulation


def validate_workflow(spec, require_reviewed=False):
    version(spec, 'workflow_version')
    require(isinstance(spec.get('workflow_id'), str) and bool(spec['workflow_id']), 'workflow_id is required')
    require(isinstance(spec.get('inputs'), dict) and isinstance(spec.get('outputs'), list), 'inputs/outputs must be declared')
    require(spec.get('status') in ('draft', 'reviewed'), 'invalid workflow status')
    steps = spec.get('steps')
    require(isinstance(steps, list) and steps, 'workflow must contain steps')
    if 'tool_proposals_as_output' in spec:
        require(spec['tool_proposals_as_output'] is True and len(steps) == 1 and steps[0].get('kind') == 'model',
                'tool_proposals_as_output requires a single model step')
    for step in steps:
        require(isinstance(step.get('id'), str) and bool(step['id']), 'step ID is required')
        require(step.get('kind') in ('model', 'tool', 'artifact', 'approval', 'handoff'), 'invalid step kind')
        require(isinstance(step.get('depends_on'), list), 'depends_on must be a list')
        if step['kind'] == 'tool':
            require(isinstance(step.get('tool'), str) and bool(step['tool']), 'tool step requires a name')
            if 'requires_proposal' in step:
                require(isinstance(step['requires_proposal'], bool), 'requires_proposal must be a boolean')
        if step.get('when') is not None:
            when = step['when']
            require(isinstance(when, dict) and {'path', 'equals'} <= set(when) <= {'path', 'equals', 'on_missing'},
                    'branch condition needs path and equals, with optional on_missing')
            require(isinstance(when['path'], str), 'branch path must be a string')
            require(when.get('on_missing', 'uncertain') in ('uncertain', 'skip'), 'branch on_missing must be uncertain or skip')
    topological_order([s['id'] for s in steps], [(dep, s['id']) for s in steps for dep in s['depends_on']])
    require(isinstance(spec.get('allowed_tools'), list), 'allowed_tools must be explicit')
    require(all(s['tool'] in spec['allowed_tools'] for s in steps if s['kind'] == 'tool'), 'tool steps exceed workflow scope')
    if 'tool_simulation' in spec:
        validate_tool_simulation(spec['tool_simulation'], spec['allowed_tools'])
    require(isinstance(spec.get('success_checks'), list), 'success_checks must be a list')
    for check in spec['success_checks']:
        require(isinstance(check, dict) and isinstance(check.get('type'), str), 'invalid success check')
    if require_reviewed or spec['status'] == 'reviewed':
        require(spec['status'] == 'reviewed', 'workflow needs explicit review')
        require(any(c.get('required', True) and c.get('type') != 'no_error' for c in spec['success_checks']),
                'at least one required outcome check is necessary')
        require(bool(spec.get('reviewed_by')), 'review attribution is required')
    require(spec.get('revision') == workflow_revision(spec), 'workflow revision does not match content')
    return spec


def workflow_revision(spec):
    return fingerprint({key: value for key, value in spec.items() if key != 'revision'})

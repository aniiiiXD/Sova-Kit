"""Evidence-gated configuration activation and rollback; never undo business effects."""
from statistics import mean
from switchit.contracts import fingerprint, require, version
from switchit.switchup.recipes import validate_recipe
from switchit.switchup.workflow_evaluation import case_checks, evaluate_workflow


def validate_selection(experiment):
    version(experiment, 'experiment_version')
    require(experiment['experiment_id'] == fingerprint({k:v for k,v in experiment.items() if k != 'experiment_id'}), 'experiment content changed')
    require(experiment['checks_digest'] == fingerprint(experiment['checks']), 'evaluation criteria changed')
    chosen = experiment.get('selected_recipe')
    require(chosen, 'no accepted configuration; retain the baseline')
    candidates = [e for e in experiment['candidates'] if e['recipe']['recipe_id'] == chosen]
    require(len(candidates) == 1, 'selection does not identify exactly one recipe')
    candidate = candidates[0]
    validate_recipe(candidate['recipe'])
    require(candidate['recipe']['workflow_revision'] == experiment['workflow_revision'], 'workflow revision mismatch')
    require(candidate['eligible'] and not candidate['errors'], 'candidate is not eligible')
    require([t['case_id'] for t in candidate['trials']] == experiment['case_ids'], 'incomplete evaluation coverage')
    if experiment['require_holdout']:
        require({t['split'] for t in candidate['trials']} == {'train', 'holdout'}, 'holdout evaluation missing')
    require(experiment['case_ids'] and len(set(experiment['case_ids'])) == len(experiment['case_ids']), 'invalid case coverage')
    expected = experiment.get('expected_checks', {})
    require(isinstance(expected, dict) and set(expected) <= set(experiment['case_ids']), 'invalid case-specific expectations')
    if expected:
        require(experiment.get('expected_checks_digest') == fingerprint(expected), 'case-specific expectations changed')
    observed_scores = [trial['run']['metrics'].get(experiment['objective']) for trial in candidate['trials']]
    require(all(value is not None for value in observed_scores) and mean(observed_scores) == candidate['score'], 'selection score does not match run measurements')
    for trial in candidate['trials']:
        require(trial['run']['workflow_id'] == experiment['workflow_id'] and trial['run']['workflow_revision'] == experiment['workflow_revision'], 'run belongs to a different workflow')
        require(trial['run']['case_id'] == trial['case_id'], 'run belongs to a different case')
        require(trial['run']['runtime']['runtime_id'] == candidate['recipe']['runtime'] and trial['run']['runtime']['version'] == candidate['recipe']['runtime_version'], 'run used a different runtime')
        require(trial['run']['recipe_digest'] == fingerprint(candidate['recipe']), 'run evaluated a different recipe')
        checks = case_checks(experiment['checks'], {'expected_checks': expected.get(trial['case_id'], [])})
        evaluation = evaluate_workflow(checks, trial['run'])
        require(evaluation == trial['evaluation'] and evaluation['verdict'] == 'pass', 'evaluation evidence failed verification')
    return candidate['recipe']

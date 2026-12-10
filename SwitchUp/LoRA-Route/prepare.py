"""Prepare a local SageMaker bundle for the supervised pilot, a Deep Dream or a Forge disciple (SFT or DPO).

This is the kit's reference runner for a training spec (SwitchIt/docs/training-spec.md): `--forge SPEC.json`
stages exactly what the spec says (its dataset, checked against the spec's digests, its method and settings) for
one SageMaker training job. `--forge DATASET_DIR` still works and uses the same settings.

It is a training job's internal, run as a script by the command a plan prints (`python3 prepare.py --forge ...`),
and callable from Python as `prepare(job_name, bucket, prefix, role_arn, profile, forge=...)`, which returns the
same summary the script prints and raises ValueError where the script stops with a usage error."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import hashlib
import json
import re
import shlex
import shutil
import sys
import zipfile


SWITCHUP_ROOT = Path(__file__).resolve().parents[1]
SWITCHIT_ROOT = SWITCHUP_ROOT.parent / 'SwitchIt'
sys.path.insert(0, str(SWITCHIT_ROOT))

from switchit.switchup.composer import validate_suite
from switchit.contracts import require
from switchit.data_paths import kit_data_dir, workspace_dir
from switchit.switchup.promotions import validate_selection
from switchit.switchup.loop import deep_dream_inputs
from switchit.switchup.store import Workspace
from switchit.switchup.workflow_builder import workflow_revision


MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
IMAGE = ('763104351884.dkr.ecr.us-east-1.amazonaws.com/vllm@sha256:'
         '23c809c9f619014b1be84e1c35f0c8e7f4e47756cab96261b3b2087fe955a107')
REGION = 'us-east-1'
INSTANCE = 'ml.g5.xlarge'
RATE = 1.408
RUNTIME_SECONDS = 2700
PENDING_SECONDS = 7200
SYSTEM = ('You route order support requests. Respond with exactly one action: ASK to request confirmation, '
          'CANCEL to cancel the order, or KEEP to leave the order in place. Use the order details and the '
          'routing policy you know. Return the action only.')

TRAIN_TEMPLATES = (
    'Order {order}. Customer wants to {intent}. Lane is {lane}. Authorization is {auth}. Which action?',
    'Route this ticket: order={order}, intent={intent}, lane={lane}, authorization={auth}.',
    'Support queue entry for {order}: {auth} authorization and {lane} fulfillment. The request is {intent}.',
    'For the {intent} request on {order}, the warehouse lane is {lane}; the authorization status is {auth}.',
)
HOLDOUT_TEMPLATES = (
    'Warehouse report for order {order} lists {lane}. A customer asks to {intent}; their authorization reads {auth}. Decide.',
    'Resolve {order}. We have a {intent} request, a fulfillment code of {lane}, and authorization marked {auth}.',
    'Which action should support take on this order? {order}, {lane} warehouse lane, {auth} authorization, request to {intent}.',
)


def _rows(templates, prefix, repeats):
    scenarios = list(product(('track', 'cancel'), ('MESA', 'TIDE'), ('GRANTED', 'PENDING')))
    rows = []
    for template in templates:
        for _ in range(repeats):
            for intent, lane, auth in scenarios:
                order = f'{prefix}{len(rows):04d}'
                if intent == 'track':
                    action = 'KEEP'
                else:
                    action = 'CANCEL' if lane == 'MESA' and auth == 'GRANTED' else 'ASK'
                rows.append({'order_id': order, 'text': template.format(order=order, intent=intent, lane=lane, auth=auth),
                             'corrected_action': action, 'trace_id': f'synthetic-{order}'})
    return rows


def documents():
    train = _rows(TRAIN_TEMPLATES, 'tr', 6)
    holdout = _rows(HOLDOUT_TEMPLATES, 'ho', 1)
    checks = [{'type': 'output_regex', 'pattern': '^(ASK|CANCEL|KEEP)$'}]
    workflow = {
        'workflow_version': 1, 'workflow_id': 'switchup-weights-pilot', 'name': 'Order routing pilot',
        'status': 'reviewed', 'reviewed_by': 'Synthetic pilot specification', 'inputs': {}, 'outputs': [],
        'allowed_tools': ['cancel_order'], 'success_checks': checks,
        'steps': [
            {'id': 'decide', 'kind': 'model', 'depends_on': [], 'request': {'$ref': 'inputs.request'}},
            {'id': 'cancel', 'kind': 'tool', 'tool': 'cancel_order', 'depends_on': ['decide'],
             'requires_proposal': True, 'arguments': {'id': {'$ref': 'inputs.order_id'}},
             'when': {'path': 'steps.decide.tool_calls.0.name', 'equals': 'cancel_order', 'on_missing': 'skip'}},
        ],
        'tool_simulation': {'cancel_order': {'operation': 'set',
                            'path': ['orders', {'$ref': 'arguments.id'}, 'status'], 'value': 'cancelled'}},
    }
    workflow['revision'] = workflow_revision(workflow)
    suite = {'workflow_cases_version': 1, 'workflow_revision': workflow['revision'], 'cases': []}
    for split, rows in (('train', train[:8]), ('holdout', holdout)):
        for row in rows:
            order, action = row['order_id'], row['corrected_action']
            suite['cases'].append({
                'case_id': order, 'trace_id': row['trace_id'], 'split_group': row['trace_id'], 'split': split,
                'workflow_id': workflow['workflow_id'], 'workflow_revision': workflow['revision'], 'checks': checks,
                'inputs': {'order_id': order, 'request': {'messages': [{'role': 'user', 'content': row['text']}]}},
                'initial_state': {'orders': {order: {'status': 'open'}}},
                'expected_checks': [{'type': 'output_equals', 'text': action},
                                    {'type': 'state_equals', 'path': f'orders.{order}.status',
                                     'value': 'cancelled' if action == 'CANCEL' else 'open'}],
            })
    validate_suite(workflow, suite)
    return train, workflow, suite


def _write(path, document):
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def _aws_command(profile, *args):
    return shlex.join(['aws', '--profile', profile, '--region', REGION, *args])


def _parent_adapter(directory, dream, config):
    report = json.loads((directory / 'report.json').read_text())
    manifest = json.loads((directory / 'manifest.json').read_text())
    experiment = json.loads((directory / 'experiment.json').read_text())
    path = directory / 'adapter_model.safetensors'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(report.get('candidate_passed_gate') is True and report.get('adapter_sha256') == digest
            and report.get('training_method') == config['training_method'],
            'parent adapter must be a completed Deep Dream candidate that passed replay')
    require(experiment['experiment_id'] == report['experiment_id'],
            'parent adapter replay report does not match the recorded experiment')
    candidate = validate_selection(experiment)
    require(candidate['name'] == f'dream-weights-{digest}',
            'the recorded experiment did not select this parent adapter')
    require(all(manifest.get(key) == config[key] for key in ('model', 'revision', 'rank', 'alpha'))
            and all(manifest.get('dream', {}).get(key) == dream[key] for key in ('project', 'baseline_digest')),
            'parent adapter must use the same project recipe, checkpoint and LoRA configuration')
    return path, digest


def prepare(job_name, bucket, prefix, role_arn, profile, *, dream=None, round_id=None, state_dir=None,
            parent_artifact=None, forge=None, method=None, data_root=None) -> dict:
    """Stage one SageMaker training job's bundle locally and return what it is and how to launch it.

    `forge` is a training spec (spec-METHOD.json from `switchit.api.training_plan`) or a dataset folder from
    `switchit.api.build_dataset` / `best_of_n`; `dream` with `round_id` is a prepared SwitchUp round for Deep
    Dream; with neither, the synthetic supervised pilot. Writes Sova-Kit-data/runs/sagemaker/JOB_NAME
    (payload, training-job.json, launch.sh) and contacts nothing: launching is `bash launch.sh`, yours to run
    after approval. A bad input raises ValueError and writes nothing."""
    state_dir = Path(state_dir) if state_dir is not None else workspace_dir() / 'platform' / 'switchup'
    forge_path = Path(forge) if forge is not None else None
    parent_path = Path(parent_artifact) if parent_artifact is not None else None
    spec = None
    if forge_path and forge_path.is_file():
        from switchit import forge as forge_module
        spec = forge_module.load_spec(forge_path)
        wanted = 'dpo' if spec['method'] == 'dpo' else 'sft'
        require(not method or method == wanted, f"--method {method} disagrees with the spec's method ({spec['method']})")
        require((spec['base_model']['name'], spec['base_model']['revision']) == (MODEL, REVISION),
                f'this reference runner trains only the pinned {MODEL} at {REVISION}; '
                'run the spec on another runner for another base model')
        problems = forge_module.reference_runner_mismatches(spec)
        require(not problems, 'this reference runner cannot follow the spec as written: ' + '; '.join(problems)
                + '. Run it on another runner, or keep these settings as Forge wrote them')
        method = wanted
        forge_path = Path(spec['dataset']['path'])
    method = method or 'sft'
    require(method in ('sft', 'dpo'), "method must be 'sft' or 'dpo'")
    require(isinstance(job_name, str) and re.fullmatch(r'[a-z0-9][a-z0-9-]{0,61}[a-z0-9]', job_name),
            'job name must be lowercase alphanumeric with internal hyphens')
    require(isinstance(bucket, str) and re.fullmatch(r'[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]', bucket),
            'bucket must be an S3 bucket name')
    require(isinstance(prefix, str) and re.fullmatch(r'[A-Za-z0-9_/-]+', prefix.strip('/')),
            'prefix must be a nonempty S3 path')
    require(bool(dream) == bool(round_id) and not (parent_path and not dream),
            '--dream and --round must be supplied together; --parent-artifact requires both')
    require(not (forge_path and dream), '--forge and --dream are separate training methods')
    require(not (method == 'dpo' and not forge_path), '--method dpo needs --forge DATASET_DIR with preference pairs')

    config = {'model': MODEL, 'revision': REVISION, 'seed': 814, 'epochs': 4, 'batch_size': 4,
              'rank': 8, 'alpha': 16, 'learning_rate': 0.0004, 'system_prompt': SYSTEM}
    parent, copies, runtime = None, {}, RUNTIME_SECONDS
    if forge_path:
        from switchit import forge
        try:
            dataset = forge.load_dataset(forge_path)
            drills = forge.check_drills(dataset)
            if method == 'dpo':
                pairs = dataset['counts'].get('pairs') or {}
                require('pairs.jsonl' in dataset['files'] and pairs.get('train', 0) >= forge.MIN_DPO_PAIRS,
                        f"--method dpo needs a dataset with pairs.jsonl and at least {forge.MIN_DPO_PAIRS} train "
                        f"preference pairs (this one has {pairs.get('train', 0)}); run switchit.api.best_of_n first")
                tokens = dataset['tokens']['pairs']
                seconds = forge.estimate_seconds(tokens['train'] * forge.DPO_COMPUTE_FACTOR,
                                                 tokens['validation'] * forge.DPO_COMPUTE_FACTOR,
                                                 len(drills['cases']), epochs=forge.DPO_EPOCHS)
            else:
                seconds = forge.estimate_seconds(dataset['tokens']['train'], dataset['tokens']['validation'],
                                                 len(drills['cases']))
            runtime = forge.runtime_cap(seconds['total'])
        except (KeyError, OSError) as error:
            raise ValueError(str(error)) from None
        config.pop('system_prompt')
        config.update(max_context_tokens=dataset['settings']['max_tokens'], replay_tokens=forge.REPLAY_TOKENS,
                      replay_context_tokens=forge.REPLAY_CONTEXT_TOKENS, min_gate_cases=10,
                      clan=dataset['clan'], dataset_digest=dataset['dataset_digest'], drills_digest=drills['digest'])
        config.update(seed=forge.SEED, rank=forge.LORA['rank'], alpha=forge.LORA['alpha'])
        if spec is not None:
            require(spec['dataset']['digest'] == dataset['dataset_digest'], 'the dataset differs from the spec')
            config.update(seed=spec['seed'], rank=spec['lora']['rank'], alpha=spec['lora']['alpha'],
                          min_gate_cases=spec['evaluation']['worker_check']['min_cases'])
        settings = (spec or {}).get('training') or (forge.DPO_SETTINGS if method == 'dpo' else forge.SFT_SETTINGS)
        if method == 'dpo':
            config.update(training_method='forge-dpo', beta=settings['beta'], epochs=settings['epochs'],
                          batch_size=settings['batch_size'], learning_rate=settings['learning_rate'])
            copies = {'forge-pairs.jsonl': forge_path / 'pairs.jsonl',
                      'forge-dataset.json': forge_path / 'manifest.json'}
        else:
            config.update(training_method='forge-sft', epochs=settings['epochs'], batch_size=settings['batch_size'],
                          learning_rate=settings['learning_rate'])
            copies = {'forge-train.jsonl': forge_path / 'train.jsonl',
                      'forge-validation.jsonl': forge_path / 'validation.jsonl',
                      'forge-dataset.json': forge_path / 'manifest.json'}
        staged = {'drills.json': drills}
    elif dream:
        if not (state_dir / 'switchup.sqlite3').is_file():
            raise ValueError('the specified SwitchUp workspace does not exist')
        try:
            dream = deep_dream_inputs(Workspace(state_dir), dream, round_id)
            require(dream.pop('model') == MODEL, f'Deep Dream currently supports the pinned {MODEL} checkpoint')
            workflow, suite, lessons = dream.pop('workflow'), dream.pop('suite'), dream.pop('lessons')
            config.update(system_prompt=dream.pop('system_prompt'), dream=dream,
                          training_method='on-policy-self-distillation', epochs=2, learning_rate=0.0001,
                          rollout_tokens=64, replay_tokens=256, max_context_tokens=2048)
            if parent_path:
                parent, config['parent_adapter_sha256'] = _parent_adapter(parent_path, dream, config)
        except (KeyError, OSError) as error:
            raise ValueError(str(error)) from None
        staged = {'lessons.json': lessons, 'workflow.json': workflow, 'suite.json': suite}
    else:
        training_rows, workflow, suite = documents()
        staged = {'training.json': training_rows, 'workflow.json': workflow, 'suite.json': suite}
        config['training_method'] = 'supervised-lora'

    local = Path(data_root or kit_data_dir(SWITCHUP_ROOT.parent)) / 'runs' / 'sagemaker' / job_name
    payload = local / 'payload'
    payload.mkdir(parents=True, exist_ok=False)
    root = f's3://{bucket}/{prefix.strip("/")}/{job_name}'
    shutil.copyfile(SWITCHUP_ROOT / 'Retraining' / 'worker.py', payload / 'worker.py')
    if dream:
        shutil.copyfile(SWITCHUP_ROOT / 'Retraining' / 'distillation.py', payload / 'distillation.py')
        if parent:
            shutil.copyfile(parent, payload / 'parent-adapter.safetensors')
    if forge_path:
        shutil.copyfile(SWITCHUP_ROOT / 'Retraining' / 'forge_sft.py', payload / 'forge_sft.py')
    if method == 'dpo':
        shutil.copyfile(SWITCHUP_ROOT / 'Retraining' / 'forge_dpo.py', payload / 'forge_dpo.py')
    for name, source in copies.items():
        shutil.copyfile(source, payload / name)
    with zipfile.ZipFile(payload / 'switchit.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((SWITCHIT_ROOT / 'switchit').rglob('*.py')):
            archive.write(path, path.relative_to(SWITCHIT_ROOT).as_posix())
    for name, document in staged.items():
        _write(payload / name, document)
    config['files'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(payload.iterdir())}
    _write(payload / 'manifest.json', config)
    job = {
        'TrainingJobName': job_name, 'RoleArn': role_arn,
        'AlgorithmSpecification': {'TrainingImage': IMAGE, 'TrainingInputMode': 'File',
                                   'ContainerEntrypoint': ['python3', '/opt/ml/input/data/payload/worker.py']},
        'InputDataConfig': [{'ChannelName': 'payload', 'DataSource': {'S3DataSource': {
            'S3DataType': 'S3Prefix', 'S3Uri': f'{root}/input/', 'S3DataDistributionType': 'FullyReplicated'}}}],
        'OutputDataConfig': {'S3OutputPath': f'{root}/output/'},
        'ResourceConfig': {'InstanceType': INSTANCE, 'InstanceCount': 1, 'VolumeSizeInGB': 40},
        'StoppingCondition': {'MaxRuntimeInSeconds': runtime, 'MaxPendingTimeInSeconds': PENDING_SECONDS},
        'EnableNetworkIsolation': False,
        'Environment': {'HF_HUB_DISABLE_TELEMETRY': '1', 'TOKENIZERS_PARALLELISM': 'false', 'HF_HOME': '/tmp/switchup-hf'},
        'Tags': [{'Key': 'Project', 'Value': 'SwitchUP'},
                 {'Key': 'Scope', 'Value': config['training_method'] if forge_path else
                  'deep-dream' if dream else 'synthetic-weights-pilot'}],
    }
    request = local / 'training-job.json'
    _write(request, job)
    stage = _aws_command(profile, 's3', 'cp', f'{payload}/', f'{root}/input/', '--recursive', '--only-show-errors')
    submit = _aws_command(profile, 'sagemaker', 'create-training-job', '--cli-input-json', f'file://{request}', '--no-cli-pager')
    launch = local / 'launch.sh'
    launch.write_text(f'#!/bin/bash\nset -euo pipefail\n{stage}\n{submit}\n', encoding='utf-8')
    launch.chmod(0o700)
    if forge_path and method == 'dpo':
        counts = {'clan': dataset['clan'], 'training_pairs': dataset['counts']['pairs']['train'],
                  'validation_pairs': dataset['counts']['pairs']['validation'], 'drill_cases': len(drills['cases'])}
    elif forge_path:
        counts = {'clan': dataset['clan'], 'training_examples': dataset['counts']['examples']['train'],
                  'validation_examples': dataset['counts']['examples']['validation'],
                  'drill_cases': len(drills['cases'])}
    else:
        counts = {'lesson_sources' if dream else 'training_rows': len(lessons if dream else training_rows),
                  'heldout_cases': sum(case['split'] == 'holdout' for case in suite['cases'])}
    return {'model': MODEL, 'revision': REVISION, 'job': job_name,
          'training_method': config['training_method'], **counts,
          'runtime_minutes': runtime // 60, 'compute_at_runtime_limit_usd': round(RATE * runtime / 3600, 3),
          'launch': shlex.join(['bash', str(launch)]), 'submit': submit,
          'results': f'{root}/output/{job_name}/output/model.tar.gz'}


def main():
    """The training job's own entry point: the bundle's launch command runs this file with flags."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--job-name', required=True)
    parser.add_argument('--bucket', required=True)
    parser.add_argument('--prefix', required=True)
    parser.add_argument('--role-arn', required=True)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--dream', metavar='PROJECT', help='Distill hindsight from a prepared SwitchUp round')
    parser.add_argument('--round', help='Prepared round ID for Deep Dream')
    parser.add_argument('--state-dir', type=Path, default=None, help='SwitchUp workspace directory for Deep Dream')
    parser.add_argument('--parent-artifact', type=Path, help='Extracted artifacts from a Deep Dream that passed replay')
    parser.add_argument('--forge', type=Path, metavar='SPEC_OR_DATASET_DIR',
                        help="Train a clan's disciple from a training spec (switchit.api.training_plan writes "
                             "spec-METHOD.json) or a switchit.api.build_dataset folder, gated on its tests")
    parser.add_argument('--method', choices=('sft', 'dpo'), default=None,
                        help="With --forge: 'sft' learns the examples, 'dpo' the preference pairs (default: the "
                             "spec's method, else sft)")
    args = parser.parse_args()
    try:
        result = prepare(args.job_name, args.bucket, args.prefix, args.role_arn, args.profile, dream=args.dream,
                         round_id=args.round, state_dir=args.state_dir, parent_artifact=args.parent_artifact,
                         forge=args.forge, method=args.method)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

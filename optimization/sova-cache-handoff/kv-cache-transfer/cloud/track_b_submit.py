"""Track B jobs: plan, submit, status and collect, with the shared GPU ledger.

    python3 -m cloud.track_b_submit plan   --phase probe
    python3 -m cloud.track_b_submit submit --phase probe --max-runtime 3600
    python3 -m cloud.track_b_submit status --job NAME
    python3 -m cloud.track_b_submit collect --job NAME

Only `submit` creates anything (one S3 bundle and one SageMaker training job).
Ledger rule (shared with another agent): finished estimated_usd + running
worst_case_usd + the new job's worst case must stay <= stop_at_usd; worst case
is MaxRuntime/3600 * on-demand price even on spot. Track B's own worst-case
total is capped separately.
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import subprocess
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MAIN_DATA = Path('/Users/anixd/Documents/self/Sova-Kit/optimization/sova-cache-handoff/kv-cache-transfer')
PROFILE, REGION = 'passkarwado', 'us-east-1'
# The account number is not stored in this public repository: it comes from
# SOVA_AWS_ACCOUNT or, if unset, from STS for the profile at run time.
ACCOUNT = os.environ.get('SOVA_AWS_ACCOUNT', '')
BUCKET = f'sagemaker-us-east-1-{ACCOUNT}'
PREFIX = 'sova-kv-b'
ROLE = f'arn:aws:iam::{ACCOUNT}:role/sova-sagemaker-exec'


def resolve_account():
    global ACCOUNT, BUCKET, ROLE
    if not ACCOUNT:
        ACCOUNT = json.loads(aws('sts', 'get-caller-identity'))['Account']
    BUCKET = f'sagemaker-us-east-1-{ACCOUNT}'
    ROLE = f'arn:aws:iam::{ACCOUNT}:role/sova-sagemaker-exec'
IMAGE = ('763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training@sha256:'
         '263daec9f68067640794b4e82c24752c96f869dc5aa67eb6878c03893325eb54')
LEDGER = Path('/Users/anixd/.claude/jobs/471ba31e/tmp/gpu-ledger.json')
TRACK = 'B'
TRACK_CAP_USD = 25.0
MAX_RUNTIME = 3*3600
INSTANCES = ('ml.g5.xlarge', 'ml.g5.2xlarge')
PRICE_URL = 'https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonSageMaker/current/us-east-1/index.json'
MODELS = [{'repo': 'Qwen/Qwen3-0.6B', 'revision': 'c1899de289a04d12100db370d81485cdf75e47ca'},
          {'repo': 'Qwen/Qwen3-1.7B', 'revision': '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'}]
ENTRY = ('mkdir -p /opt/ml/kvverify && tar -xzf /opt/ml/input/data/code/bundle.tar.gz -C /opt/ml/kvverify '
         '&& exec bash /opt/ml/kvverify/cloud/track_b_bootstrap.sh')

OLD_RIDGE = MAIN_DATA/'reports/sova-kv-full-20261118-131018-22a9/collected/ridge'
OLD_NEURAL_SAVED = MAIN_DATA/'reports/sova-kv-full-20261118-131018-22a9/collected/training/checkpoints/step-000050'
PREPARED = MAIN_DATA/'datasets/prepared-v1'
REFERENCE = MAIN_DATA/'datasets/reference-benchmarks-v1'


def aws(*args):
    return subprocess.run(['aws', '--profile', PROFILE, '--region', REGION, *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def on_demand_price(instance):
    with urllib.request.urlopen(PRICE_URL, timeout=60) as response:
        data = json.load(response)
    found = []
    for key, product in data['products'].items():
        a = product['attributes']
        if a.get('instanceType') == instance+'-Training' and a.get('component') == 'Training':
            for term in data['terms']['OnDemand'][key].values():
                for dim in term['priceDimensions'].values():
                    if dim['unit'] == 'Hrs':
                        found.append(float(dim['pricePerUnit']['USD']))
    if len(set(found)) != 1:
        raise RuntimeError('Expected one public on-demand training price for '+instance)
    return found[0]


# ------------------------------------------------------------- ledger -----

def read_ledger():
    return json.loads(LEDGER.read_text())


def write_ledger(data):
    temporary = LEDGER.with_name(LEDGER.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data, indent=2)+'\n')
    temporary.replace(LEDGER)


def committed(data):
    total = 0.
    for job in data['jobs']:
        if job.get('status') in ('running', 'launching', None) or job.get('estimated_usd') is None:
            total += float(job['worst_case_usd'])
        else:
            total += float(job['estimated_usd'])
    return total


def check_budget(data, worst_case):
    total = committed(data)+worst_case
    mine = sum(float(j['worst_case_usd']) for j in data['jobs'] if j.get('track') == TRACK)+worst_case
    if total > float(data['stop_at_usd']):
        raise RuntimeError(f'Ledger rule refuses launch: {total:.2f} > {data["stop_at_usd"]}')
    if mine > TRACK_CAP_USD:
        raise RuntimeError(f'Track B worst-case cap refuses launch: {mine:.2f} > {TRACK_CAP_USD}')
    return {'global_after_launch_usd': total, 'track_b_worst_case_after_launch_usd': mine}


# ------------------------------------------------------------- bundle -----

def config_for(phase, runtime, extra):
    base = {'phase': phase, 'models': MODELS, 'seed': 19, 'max_runtime_seconds': runtime,
            'worker_timeout_seconds': runtime-240}
    if phase == 'probe':
        base.update(tails=[1, 8, 32], probe_seeds=[19, 20, 21], reproduce_old_recipe=True,
                    old_mappers={'old_ridge': 'old-ridge', 'old_neural_saved': 'old-neural-saved'})
    else:
        base.update(
            validation_articles=30, validation_per_article=2, max_prompt_tokens=8192,
            max_eval_prompt_tokens=9000, calibration_max_prefix_tokens=8192,
            calibration_positions_per_article=1024, alphas=[1e-3, 1e-2, 1e-1],
            learning_rate=1e-5, questions_per_step=4, train_steps=400, validate_every=50,
            train_max_seconds=1800, reserve_eval_seconds=3000, reserve_tail_seconds=420,
            freegen_tokens=32, native_gate={'min_accuracy': .40, 'min_split_agreement': .95},
            mapped_arms=['old_ridge', 'old_neural', 'ridge', 'new'],
            timing_arms=['native', 'source', 'old_neural', 'ridge', 'new'], timing_repeats=3,
            old_mappers={'old_ridge': 'old-ridge', 'old_neural': 'old-neural'},
            success_bar={'candidate': 'new', 'metric': 'decision_correct', 'quality_margin': -.03,
                         'speedup_above': 1.0,
                         'definition': 'QuALITY dev-100 constrained-choice accuracy: new minus native >= -3.0 pp (point estimate); '
                                       'and median per-item paired cold TTFT speedup (native / new, each the median of 3 repeats) > 1.0, '
                                       'end to end: source prefill + map + native 256-token prefix + native query + first token. '
                                       'README CI criterion (lower 95% bound >= -3 pp) reported alongside.'})
    base.update(extra)
    return base


def files_for(phase, old_neural):
    files = {}
    for path in sorted((ROOT/'kvverify').glob('*.py')):
        files['kvverify/'+path.name] = path
    for name in ('track_b_worker.py', 'track_b_bootstrap.sh'):
        files['cloud/'+name] = ROOT/'cloud'/name
    files['cloud/__init__.py'] = ROOT/'cloud/__init__.py' if (ROOT/'cloud/__init__.py').exists() else None
    files = {k: v for k, v in files.items() if v is not None}
    manifest = json.loads((PREPARED/'manifest.json').read_text())
    files['inputs/prepared-v1/manifest.json'] = PREPARED/'manifest.json'
    for split in ('train', 'mapper_validation', 'dev'):
        name = manifest['splits'][split]['file']
        if sha(PREPARED/name) != manifest['files'][name]['sha256']:
            raise ValueError('ContractNLI prepared file hash mismatch: '+name)
        files['inputs/prepared-v1/'+name] = PREPARED/name
    files['inputs/old/old-ridge/manifest.json'] = OLD_RIDGE/'manifest.json'
    files['inputs/old/old-ridge/weights.safetensors'] = OLD_RIDGE/'weights.safetensors'
    if phase == 'probe':
        files['inputs/old/old-neural-saved/manifest.json'] = OLD_NEURAL_SAVED/'manifest.json'
        files['inputs/old/old-neural-saved/weights.safetensors'] = OLD_NEURAL_SAVED/'weights.safetensors'
    else:
        reference = json.loads((REFERENCE/'manifest.json').read_text())
        if reference.get('official_test_accessed') is not False:
            raise ValueError('Reference manifest must record that official test was never read')
        files['inputs/quality/reference-manifest.json'] = REFERENCE/'manifest.json'
        for name in ('train.jsonl', 'dev-100.jsonl'):
            relative = 'processed/quality/'+name
            if sha(REFERENCE/relative) != reference['processed'][relative]['sha256']:
                raise ValueError('QuALITY frozen file hash mismatch: '+name)
            files['inputs/quality/'+name] = REFERENCE/relative
        old = Path(old_neural)
        files['inputs/old/old-neural/manifest.json'] = old/'manifest.json'
        files['inputs/old/old-neural/weights.safetensors'] = old/'weights.safetensors'
    for name, path in files.items():
        if 'test' in Path(name).name.lower() and name.startswith('inputs/'):
            raise ValueError('Refusing a test-named input file: '+name)
    return files


def make_bundle(destination, files, config):
    payload = {name: Path(path).read_bytes() for name, path in files.items()}
    payload['cloud/track-b-config.json'] = (json.dumps(config, indent=2, sort_keys=True)+'\n').encode()
    with destination.open('wb') as stream:
        with gzip.GzipFile(fileobj=stream, mode='wb', filename='', mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w') as archive:
                for name, value in sorted(payload.items()):
                    info = tarfile.TarInfo(name)
                    info.size, info.mtime, info.mode = len(value), 0, 0o644
                    archive.addfile(info, io.BytesIO(value))
    return {name: hashlib.sha256(value).hexdigest() for name, value in sorted(payload.items())}


def build_request(job, instance, runtime, spot):
    prefix = f'{PREFIX}/{job}'
    stopping = {'MaxRuntimeInSeconds': runtime}
    if spot:
        stopping['MaxWaitTimeInSeconds'] = runtime+3600
    return {'TrainingJobName': job, 'RoleArn': ROLE,
            'AlgorithmSpecification': {'TrainingImage': IMAGE, 'TrainingInputMode': 'File',
                                       'ContainerEntrypoint': ['bash', '-c', ENTRY]},
            'ResourceConfig': {'InstanceType': instance, 'InstanceCount': 1, 'VolumeSizeInGB': 60},
            'InputDataConfig': [{'ChannelName': 'code', 'DataSource': {'S3DataSource': {
                'S3Uri': f's3://{BUCKET}/{prefix}/input/', 'S3DataType': 'S3Prefix'}}}],
            'OutputDataConfig': {'S3OutputPath': f's3://{BUCKET}/{prefix}/output/'},
            'CheckpointConfig': {'S3Uri': f's3://{BUCKET}/{prefix}/checkpoints/', 'LocalPath': '/opt/ml/checkpoints'},
            'StoppingCondition': stopping,
            'EnableManagedSpotTraining': bool(spot),
            'Environment': {'KV_BUCKET': BUCKET, 'KV_PREFIX': prefix,
                            'KV_CONFIG': '/opt/ml/kvverify/cloud/track-b-config.json',
                            'KV_WORKER_TIMEOUT': str(runtime-180)},
            'Tags': [{'Key': 'Project', 'Value': 'sova-kv-transfer'}, {'Key': 'Track', 'Value': 'B'}]}


def submit(args):
    if not 600 <= args.max_runtime <= MAX_RUNTIME:
        raise ValueError('MaxRuntime must be 600..10800 seconds')
    if args.instance not in INSTANCES:
        raise ValueError('Instance not allowed for track B')
    price = on_demand_price(args.instance)
    worst = args.max_runtime/3600*price
    job = f'sova-kvb-{args.phase}-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+secrets.token_hex(2)
    config = config_for(args.phase, args.max_runtime, {})
    files = files_for(args.phase, args.old_neural)
    hashes = {name: sha(path) for name, path in files.items()}
    config['input_sha256'] = {name: digest for name, digest in hashes.items() if name.startswith('inputs/')}
    request = build_request(job, args.instance, args.max_runtime, not args.on_demand)
    report = ROOT/'reports'/job
    receipt = {'job_name': job, 'phase': args.phase, 'region': REGION, 'profile': PROFILE,
               'instance': args.instance, 'on_demand_usd_per_hour': price, 'price_source': PRICE_URL,
               'max_runtime_seconds': args.max_runtime, 'worst_case_usd': worst,
               'spot': not args.on_demand, 'request': request, 'config': config, 'file_sha256': hashes}
    if not args.submit:
        print(json.dumps({k: v for k, v in receipt.items() if k not in ('file_sha256',)}, indent=2)[:6000])
        print('Plan only; nothing submitted.')
        return
    if json.loads(aws('sts', 'get-caller-identity'))['Account'] != ACCOUNT:
        raise RuntimeError('Unexpected AWS account')
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp)/'bundle.tar.gz'
        make_bundle(bundle, files, config)
        receipt['bundle_sha256'] = sha(bundle)
        receipt['bundle_bytes'] = bundle.stat().st_size
        aws('s3', 'cp', str(bundle), f's3://{BUCKET}/{PREFIX}/{job}/input/bundle.tar.gz', '--only-show-errors')
        # Read the shared ledger right before launch and write our entry at launch.
        ledger = read_ledger()
        receipt['ledger_check'] = check_budget(ledger, worst)
        entry = {'track': TRACK, 'job_name': job, 'instance': args.instance, 'region': REGION,
                 'max_runtime_seconds': args.max_runtime, 'worst_case_usd': round(worst, 4),
                 'on_demand_usd_per_hour': price, 'spot': not args.on_demand, 'status': 'running',
                 'launched_at': datetime.now(timezone.utc).isoformat(), 'billed_seconds': None,
                 'estimated_usd': None}
        ledger['jobs'].append(entry)
        write_ledger(ledger)
        request_file = Path(tmp)/'request.json'
        request_file.write_text(json.dumps(request))
        try:
            result = json.loads(aws('sagemaker', 'create-training-job', '--cli-input-json', 'file://'+str(request_file)))
        except subprocess.CalledProcessError as exc:
            ledger = read_ledger()
            for row in ledger['jobs']:
                if row['job_name'] == job:
                    row.update(status='submission_failed', estimated_usd=0.0, billed_seconds=0,
                               error=exc.stderr.strip()[:500])
            write_ledger(ledger)
            raise
    receipt['job_arn'] = result['TrainingJobArn']
    report.mkdir(parents=True, exist_ok=False)
    (report/'submission.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps({'job': job, 'arn': result['TrainingJobArn'], 'worst_case_usd': worst,
                      'ledger': receipt['ledger_check']}, indent=2))


def describe(job):
    return json.loads(aws('sagemaker', 'describe-training-job', '--training-job-name', job))


def status(args):
    d = describe(args.job)
    keys = ('TrainingJobStatus', 'SecondaryStatus', 'FailureReason', 'BillableTimeInSeconds',
            'TrainingTimeInSeconds', 'TrainingStartTime', 'TrainingEndTime')
    view = {k: d.get(k) for k in keys}
    try:
        view['progress'] = json.loads(aws('s3', 'cp', f's3://{BUCKET}/{PREFIX}/{args.job}/live/progress.json', '-'))
    except subprocess.CalledProcessError:
        view['progress'] = None
    print(json.dumps(view, indent=2, default=str))
    if d['TrainingJobStatus'] in ('Completed', 'Failed', 'Stopped'):
        finalize_ledger(args.job, d)


def finalize_ledger(job, d):
    ledger = read_ledger()
    for row in ledger['jobs']:
        if row['job_name'] == job and row.get('status') == 'running':
            billable = int(d.get('BillableTimeInSeconds') or 0)
            row.update(status=d['TrainingJobStatus'].lower(), billed_seconds=billable,
                       training_seconds=int(d.get('TrainingTimeInSeconds') or 0),
                       estimated_usd=round(billable/3600*float(row['on_demand_usd_per_hour']), 4),
                       estimate_note='Billable seconds x on-demand rate (conservative for spot).',
                       ended_at=datetime.now(timezone.utc).isoformat())
    write_ledger(ledger)


def collect(args):
    d = describe(args.job)
    target = ROOT/'reports'/args.job/'collected'
    target.mkdir(parents=True, exist_ok=True)
    aws('s3', 'sync', f's3://{BUCKET}/{PREFIX}/{args.job}/live/', str(target), '--only-show-errors',
        '--exclude', '*.safetensors', '--exclude', 'probe/*/seed-*/logits/*')
    keep = {k: d.get(k) for k in ('TrainingJobStatus', 'SecondaryStatus', 'FailureReason',
                                    'BillableTimeInSeconds', 'TrainingTimeInSeconds',
                                    'TrainingStartTime', 'TrainingEndTime', 'SecondaryStatusTransitions')}
    (ROOT/'reports'/args.job/'aws-final.json').write_text(json.dumps(keep, indent=2, default=str)+'\n')
    if d['TrainingJobStatus'] in ('Completed', 'Failed', 'Stopped'):
        finalize_ledger(args.job, d)
    print(json.dumps({k: keep[k] for k in ('TrainingJobStatus', 'FailureReason', 'BillableTimeInSeconds')}, default=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('plan', 'submit'):
        p = sub.add_parser(name)
        p.add_argument('--phase', choices=('probe', 'repair'), required=True)
        p.add_argument('--instance', default='ml.g5.2xlarge')
        p.add_argument('--max-runtime', type=int, default=3600)
        p.add_argument('--on-demand', action='store_true')
        p.add_argument('--old-neural', default=str(OLD_NEURAL_SAVED))
        p.set_defaults(submit=name == 'submit', func=submit)
    for name, func in (('status', status), ('collect', collect)):
        p = sub.add_parser(name)
        p.add_argument('--job', required=True)
        p.set_defaults(func=func)
    args = parser.parse_args()
    resolve_account()
    args.func(args)


if __name__ == '__main__':
    main()

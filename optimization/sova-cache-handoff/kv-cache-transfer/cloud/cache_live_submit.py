"""Package and launch one live Cache Handoff benchmark job. No launch without --submit.

Runs one managed-spot SageMaker training job in us-east-1 with the AWS vLLM
0.34.0 image pinned by digest. On a multi-GPU instance the source, receiver and
exporter servers each get their own GPU. Before launching it reads the shared
GPU ledger, applies its rule, and records the job; `--finish JOB` writes the
billed seconds back after the job ends. The AWS account comes from the
profile at run time and is never written into the repository.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PROFILE, REGION = "passkarwado", "us-east-1"
# The AWS account comes from SOVA_AWS_ACCOUNT, or from STS for the profile at run time, so it is never committed.
ACCOUNT = os.environ.get("SOVA_AWS_ACCOUNT", "")
BUCKET = f"sagemaker-us-east-1-{ACCOUNT or '<account>'}"
PREFIX = "sova-cache-live"
ROLE = f"arn:aws:iam::{ACCOUNT or '<account>'}:role/sova-sagemaker-exec"
# vllm:0.34.0-gpu-py312-cu130-ubuntu24.04-sagemaker-v1.3 (VLLM_IMAGE_TAG=vllm/vllm-openai:v0.34.0)
IMAGE = ("763104351884.dkr.ecr.us-east-1.amazonaws.com/vllm@sha256:"
         "bd27dd6df04b666e870a97d20776be554fa276bcdea02dfc136e746dcc66dbdc")
MODELS = {
    "qwen3-1.7b": {"repo": "Qwen/Qwen3-1.7B", "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"},
    "qwen3-8b": {"repo": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218"},
}
PRICE_URL = ("https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonSageMaker/current/"
             "us-east-1/index.json")
INSTANCES = {  # instance: GPUs
    "ml.g5.xlarge": 1, "ml.g6.xlarge": 1, "ml.g5.12xlarge": 4, "ml.g6.12xlarge": 4,
}
SAGEMAKER_CLI_MODEL = ROOT / "artifacts" / "aws-cli-model"
TRACK = "A"
# Frozen QuALITY dev split shared with track B (never the official test split).
QUALITY_REFERENCE = Path("/Users/anixd/Documents/self/Sova-Kit/optimization/sova-cache-handoff/kv-cache-transfer/"
                         "datasets/reference-benchmarks-v1")
QUALITY_FILE = "processed/quality/dev-100.jsonl"


def quality_file():
    manifest = json.loads((QUALITY_REFERENCE / "manifest.json").read_text())
    if manifest.get("official_test_accessed") is not False:
        raise ValueError("Reference manifest must record that the official test split was never read")
    path = QUALITY_REFERENCE / QUALITY_FILE
    if sha(path) != manifest["processed"][QUALITY_FILE]["sha256"]:
        raise ValueError("QuALITY dev file does not match its manifest")
    return path


def redact(text, account_id):
    return text.replace(account_id, "<account>") if account_id else text


def aws(*args):
    return subprocess.run(["aws", "--profile", PROFILE, "--region", REGION, *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def on_demand_price(instance):
    with urllib.request.urlopen(PRICE_URL, timeout=60) as response:
        data = json.load(response)
    found = []
    for sku, product in data["products"].items():
        attributes = product["attributes"]
        if attributes.get("usagetype") == f"USE1-Train:{instance}":
            for term in data["terms"]["OnDemand"][sku].values():
                for dimension in term["priceDimensions"].values():
                    found.append({"usd_per_hour": float(dimension["pricePerUnit"]["USD"]), "sku": sku,
                                  "effective_date": term["effectiveDate"], "source": PRICE_URL})
    if len(found) != 1:
        raise RuntimeError(f"Expected one public training price for {instance}, found {len(found)}")
    return found[0]


def ledger_total(ledger):
    """Finished jobs count at estimated cost, running jobs at worst case."""
    total = 0.0
    for job in ledger["jobs"]:
        finished = job.get("estimated_usd") is not None and job.get("billed_seconds") is not None
        total += float(job["estimated_usd"] if finished else job.get("worst_case_usd") or 0)
    return total


def own_worst_case(ledger):
    return sum(float(job.get("worst_case_usd") or 0) for job in ledger["jobs"] if job.get("track") == TRACK)


def bundle(path, config):
    files = {p.relative_to(ROOT).as_posix(): p for p in sorted((ROOT / "kvverify").glob("*.py"))}
    for name in ("cache_live_worker.py", "cache_live_bootstrap.sh"):
        files[f"cloud/{name}"] = ROOT / "cloud" / name
    if config.get("accuracy"):
        files["cloud/quality-dev-100.jsonl"] = quality_file()
    with tempfile.TemporaryDirectory() as temporary:
        frozen = Path(temporary) / "cache-live-config.json"
        frozen.write_text(json.dumps(config, indent=2) + "\n")
        files["cloud/cache-live-config.json"] = frozen
        hashes = {name: sha(source) for name, source in files.items()}
        with tarfile.open(path, "w:gz") as archive:
            for name, source in files.items():
                archive.add(source, arcname=name, recursive=False)
    return hashes


def submit(args):
    gpus = INSTANCES[args.instance]
    phases = []
    for item in args.phases:
        transfer, _, graphs = item.partition(":")
        phases.append({"name": transfer + ("-graphs" if graphs == "graphs" else ""), "transfer": transfer,
                       "eager": graphs != "graphs"})
    config = {"model": MODELS[args.model], "prefix_tokens": args.prefix_tokens,
              "max_model_len": args.max_model_lens[0], "max_model_lens": args.max_model_lens,
              "max_tokens": 64, "warmup_reps": 3, "timed_reps": args.reps, "fallback_checks": True,
              "phases": phases, "units": ["cold", "handoff", "apc", "fresh_pair"] if gpus > 1 else None,
              "deadline_reserve_seconds": 420,
              "accuracy": ({"dataset": "QuALITY dev-100 (frozen, reference-benchmarks-v1)", "n": args.accuracy_n,
                            "max_tokens": 8, "scoring": "free_generation_strict_correct"}
                           if args.accuracy_n else None)}
    if gpus > 1:
        config.update(gpus={"source": 0, "receiver": 1, "exporter": 2}, microbench_gpu=3,
                      source_memory=args.gpu_memory, receiver_memory=args.gpu_memory)
    else:
        config.update(source_memory=0.50, receiver_memory=0.38)
    job = "sova-cache-live-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    account_id = ACCOUNT
    s3 = f"s3://{BUCKET}/{PREFIX}/{job}"
    request = {
        "TrainingJobName": job, "RoleArn": ROLE,
        "AlgorithmSpecification": {
            "TrainingImage": IMAGE, "TrainingInputMode": "File",
            "ContainerEntrypoint": ["bash", "-c", "mkdir -p /opt/ml/sova && tar -xzf "
                                    "/opt/ml/input/data/code/bundle.tar.gz -C /opt/ml/sova && "
                                    "exec bash /opt/ml/sova/cloud/cache_live_bootstrap.sh"]},
        "ResourceConfig": {"InstanceType": args.instance, "InstanceCount": 1, "VolumeSizeInGB": args.volume_gb},
        "InputDataConfig": [{"ChannelName": "code", "DataSource": {"S3DataSource": {
            "S3Uri": f"{s3}/input/", "S3DataType": "S3Prefix"}}}],
        "OutputDataConfig": {"S3OutputPath": f"{s3}/output/"},
        "CheckpointConfig": {"S3Uri": f"{s3}/results/", "LocalPath": "/opt/ml/checkpoints"},
        "StoppingCondition": {"MaxRuntimeInSeconds": args.max_runtime,
                              "MaxWaitTimeInSeconds": args.max_runtime + args.max_wait_extra},
        "EnableManagedSpotTraining": True,
        "Environment": {"SOVA_WORKER_TIMEOUT": str(args.max_runtime - 120), "SOVA_INSTANCE": args.instance,
                        "SOVA_MAX_RUNTIME": str(args.max_runtime)},
        "Tags": [{"Key": "Project", "Value": "sova-cache-handoff"}, {"Key": "Track", "Value": TRACK}],
    }
    price = on_demand_price(args.instance)
    worst = round(args.max_runtime / 3600 * price["usd_per_hour"], 4)
    output = ROOT / "reports" / job
    with tempfile.TemporaryDirectory() as temporary:
        archive = Path(temporary) / "bundle.tar.gz"
        hashes = bundle(archive, config)
        receipt = {"status": "prepared", "job_name": job, "region": REGION, "profile": PROFILE,
                   "image": IMAGE, "model": MODELS[args.model], "config": config, "request": request,
                   "price": price,
                   "worst_case_usd": worst, "s3_prefix": s3 + "/", "file_sha256": hashes,
                   "bundle_sha256": sha(archive)}
        if not args.submit:
            print(redact(json.dumps(receipt, indent=2), account_id))
            return
        # Read the shared ledger right before launch and apply its rule.
        ledger_path = Path(args.ledger)
        ledger = json.loads(ledger_path.read_text())
        total = ledger_total(ledger)
        if total + worst > float(ledger["stop_at_usd"]):
            raise RuntimeError(f"Ledger rule: {total:.2f} + {worst:.2f} exceeds {ledger['stop_at_usd']}")
        if own_worst_case(ledger) + worst > args.track_cap:
            raise RuntimeError(f"Track {TRACK} worst case would pass ${args.track_cap}")
        output.mkdir(parents=True, exist_ok=False)
        aws("s3", "cp", str(archive), f"{s3}/input/bundle.tar.gz", "--only-show-errors")
        spec = Path(temporary) / "request.json"
        spec.write_text(json.dumps(request))
        ledger = json.loads(ledger_path.read_text())  # re-read: the other agent may have written
        if ledger_total(ledger) + worst > float(ledger["stop_at_usd"]):
            raise RuntimeError("Ledger changed and the rule no longer allows this launch")
        ledger["jobs"].append({"track": TRACK, "job_name": job, "instance": args.instance,
                               "max_runtime_seconds": args.max_runtime, "spot": True,
                               "usd_per_hour_on_demand": price["usd_per_hour"], "worst_case_usd": worst,
                               "status": "running", "launched_at": datetime.now(timezone.utc).isoformat(),
                               "billed_seconds": None, "estimated_usd": None})
        temp = ledger_path.with_suffix(".tmp-trackA")
        temp.write_text(json.dumps(ledger, indent=2) + "\n")
        os.replace(temp, ledger_path)
        environment = dict(os.environ, AWS_DATA_PATH=str(SAGEMAKER_CLI_MODEL))
        try:
            result = subprocess.run(["aws", "--profile", PROFILE, "--region", REGION, "sagemaker",
                                     "create-training-job", "--cli-input-json", f"file://{spec}"],
                                    check=True, capture_output=True, text=True, env=environment)
            receipt.update(status="submitted", job_arn=json.loads(result.stdout)["TrainingJobArn"])
        except subprocess.CalledProcessError as error:
            receipt.update(status="submission_failed", error=error.stderr.strip())
            finish(job, ledger_path, failed_launch=True)
            raise
        finally:
            (output / "submission.json").write_text(redact(json.dumps(receipt, indent=2), account_id) + "\n")
    print(redact(json.dumps({k: receipt.get(k) for k in ("status", "job_name", "worst_case_usd", "s3_prefix")},
                            indent=2), account_id))


def finish(job, ledger_path, *, failed_launch=False):
    """Write billed seconds and estimated cost into the shared ledger."""
    ledger = json.loads(Path(ledger_path).read_text())
    entry = next(item for item in ledger["jobs"] if item["job_name"] == job)
    if failed_launch:
        entry.update(status="finished", billed_seconds=0, estimated_usd=0.0, note="launch failed")
    else:
        state = json.loads(aws("sagemaker", "describe-training-job", "--training-job-name", job))
        if state["TrainingJobStatus"] == "InProgress":
            raise RuntimeError("Job is still running")
        billed = state.get("BillableTimeInSeconds") or 0
        entry.update(status="finished", sagemaker_status=state["TrainingJobStatus"], billed_seconds=billed,
                     training_seconds=state.get("TrainingTimeInSeconds"),
                     estimated_usd=round(billed / 3600 * entry["usd_per_hour_on_demand"], 4),
                     estimate_note="billed spot seconds at the on-demand rate, an upper estimate",
                     finished_at=datetime.now(timezone.utc).isoformat())
    temp = Path(ledger_path).with_suffix(".tmp-trackA")
    temp.write_text(json.dumps(ledger, indent=2) + "\n")
    os.replace(temp, ledger_path)
    return entry


def resolve_account():
    """Fill ACCOUNT, BUCKET and ROLE from SOVA_AWS_ACCOUNT or STS before anything touches AWS."""
    global ACCOUNT, BUCKET, ROLE
    if not ACCOUNT:
        ACCOUNT = json.loads(aws("sts", "get-caller-identity"))["Account"]
    BUCKET = f"sagemaker-us-east-1-{ACCOUNT}"
    ROLE = f"arn:aws:iam::{ACCOUNT}:role/sova-sagemaker-exec"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--instance", choices=INSTANCES, default="ml.g5.xlarge")
    parser.add_argument("--max-runtime", type=int, default=3300)
    parser.add_argument("--max-wait-extra", type=int, default=1800)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--model", choices=sorted(MODELS), default="qwen3-1.7b")
    parser.add_argument("--prefix-tokens", type=int, nargs="+", default=[8192, 16384])
    parser.add_argument("--max-model-lens", type=int, nargs="+", default=[17408],
                        help="tried in order; contexts that do not fit the one that starts are dropped")
    parser.add_argument("--phases", nargs="+", default=["layered"],
                        help="transfer[:graphs], e.g. layered or layered:graphs")
    parser.add_argument("--gpu-memory", type=float, default=0.92)
    parser.add_argument("--accuracy-n", type=int, default=0,
                        help="QuALITY dev questions answered cold and through a handoff (0 = none)")
    parser.add_argument("--volume-gb", type=int, default=60)
    parser.add_argument("--track-cap", type=float, default=20.0)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--finish", metavar="JOB")
    args = parser.parse_args()
    if args.max_runtime > 3600 or args.reps < 20:
        raise SystemExit("Runtime is capped at 3600 s and the protocol needs at least 20 timed reps")
    if args.submit or args.finish:
        resolve_account()
    if args.finish:
        print(json.dumps(finish(args.finish, args.ledger), indent=2))
    else:
        submit(args)


if __name__ == "__main__":
    main()

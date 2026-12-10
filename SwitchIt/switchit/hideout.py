"""Hideout: one way to host: Amazon SageMaker. Plan an endpoint there, then use it like any other endpoint.

Your own model can run anywhere that serves OpenAI chat completions (see `switchit.endpoints` and
docs/training-spec.md); this module is the Amazon option.

`hideout plan` writes a reviewable bundle and contacts nothing: no AWS call, no credentials read. The bundle
holds the request JSON for a Model, an EndpointConfig and an Endpoint for an OpenAI-chat-compatible LMI or
vLLM container, a `deploy.sh` that refuses to run unless `HIDEOUT_APPROVED=yes`, a `teardown.sh`, a cost
estimate and a README. You read it, approve the exact commands and cost, and run `deploy.sh` yourself.

`hideout status` only prints the `aws` command that would ask for the endpoint's state.

Once the endpoint is up, `hideout status --name NAME --register` records it in the endpoint registry (no AWS
call), so `endpoint:NAME` is a duel student and, after it earns its belt, a katana route that Perch `--strike`
answers from your endpoint. `sagemaker:NAME` still works as a student too.

Nothing here guesses a container image, reads a secret, or starts anything that bills.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import stat
from pathlib import Path

from switchit.contracts import ContractError
from switchit.storage import atomic_write_json
from switchit._run_utils import utc_now_iso

HIDEOUT_VERSION = 1
DEFAULT_INSTANCE = "ml.g5.xlarge"
DEFAULT_REGION = "us-east-1"
APPROVAL_VARIABLE = "HIDEOUT_APPROVED"
ROLE_VARIABLE = "HIDEOUT_ROLE_ARN"
IMAGES_URL = "https://github.com/aws/deep-learning-containers/blob/master/available_images.md"
PRICING_URL = "https://aws.amazon.com/sagemaker/ai/pricing/"
PRICING_FEED_URL = "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonSageMaker/current/us-east-1/index.json"

# On-demand dollars per instance-hour for real-time inference in us-east-1, as last written into this file.
# Only ml.g5.xlarge is the figure the kit's own compute policy already uses; the rest are from memory and are
# here to give an order of magnitude. Prices change: check current AWS pricing before approving anything.
PRICES_USD_PER_HOUR = {
    "ml.g4dn.xlarge": 0.736,
    "ml.g5.xlarge": 1.408,
    "ml.g5.2xlarge": 1.515,
    "ml.g5.4xlarge": 2.03,
    "ml.g5.12xlarge": 7.09,
}
HOURS_PER_MONTH = 730

_NAME = re.compile(r"^[A-Za-z0-9](-*[A-Za-z0-9]){0,62}$")
_REGION = re.compile(r"^[a-z]{2}(-[a-z0-9]+)+-\d$")
_INSTANCE = re.compile(r"^ml\.[a-z0-9]+\.[a-z0-9]+$")
_PROFILE = re.compile(r"^[A-Za-z0-9_.@-]+$")
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SECRET_WORDS = ("TOKEN", "KEY", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL")
_SECRET_VALUE = re.compile(r"^(hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16})$")
_ROLE_ARN = re.compile(r"^arn:aws[a-z-]*:iam::\d{12}:role/[\w+=,.@/-]+$")
_ADAPTER_URI = re.compile(r"^s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]/\S+$")


def bundle_root(root=None) -> Path:
    """`runs/hideout` under the kit's data folder (or `root`); the working folder's `.switchit` if there is none."""
    if root is not None:
        return Path(root)
    from switchit.data_paths import kit_data_dir

    data = kit_data_dir()
    return (data if data is not None else Path(".switchit")) / "runs" / "hideout"


def _check_name(name) -> str:
    if not isinstance(name, str) or not _NAME.match(name):
        raise ContractError(
            f"{name!r} is not a usable name: use letters, digits and hyphens, starting with a letter or digit "
            "(at most 63 characters), the way SageMaker names resources.")
    return name


def parse_env(pairs) -> dict:
    """`K=V` pairs into a dict; refuses a name or value that looks like a secret, because the bundle is plain text."""
    env = {}
    for pair in pairs or []:
        name, separator, value = str(pair).partition("=")
        if not separator or not _ENV_NAME.match(name):
            raise ContractError(f"--env wants NAME=VALUE with a plain name, not {pair!r}")
        upper = name.upper()
        if any(word in upper for word in _SECRET_WORDS):
            raise ContractError(
                f"--env {name}: this name looks like a secret (it contains one of "
                f"{', '.join(_SECRET_WORDS)}). A hideout bundle is plain text and is never given secrets; "
                "for a gated model, put the credential where the container reads it from AWS, not here.")
        if _SECRET_VALUE.match(value):
            raise ContractError(f"--env {name}: the value looks like an access token or key; it is not written to the bundle.")
        env[name] = value
    return env


def estimate(instance: str, region: str, count: int = 1) -> dict:
    """What the instance costs while the endpoint exists. An instance not in the table gets no estimate."""
    hourly = PRICES_USD_PER_HOUR.get(instance)
    base = {"basis": "A rough table, not a quote. Check current AWS pricing before approving.",
            "pricing_url": PRICING_URL, "price_feed_url": PRICING_FEED_URL}
    if hourly is None:
        return {**base, "instance": instance, "known": False,
                "note": f"No price on file for {instance}; look it up at {PRICING_URL}."}
    hourly = round(hourly * count, 3)
    note = "us-east-1 on-demand price per instance-hour; the endpoint bills until it is deleted."
    if region != "us-east-1":
        note += f" {region} is priced differently; this is the us-east-1 figure."
    return {**base, "instance": instance, "known": True, "instances": count, "usd_per_hour": hourly,
            "usd_per_day": round(hourly * 24, 2), "usd_per_30_days": round(hourly * HOURS_PER_MONTH, 2), "note": note}


# ---------------------------------------------------------------------------
# The request documents
# ---------------------------------------------------------------------------


def _tags(name: str) -> list:
    return [{"Key": "Project", "Value": "SovaKit"}, {"Key": "Hideout", "Value": name}]


def build_documents(name, model, instance, image, env, adapter=None, role_arn=None) -> dict:
    """The JSON request bodies, by file name. `ExecutionRoleArn` is left out when no role was given."""
    role = {"ExecutionRoleArn": role_arn} if role_arn else {}
    variant = {"VariantName": "AllTraffic", "InstanceType": instance, "InitialInstanceCount": 1,
               "ContainerStartupHealthCheckTimeoutInSeconds": 900, "ModelDataDownloadTimeoutInSeconds": 900}
    documents = {}
    if adapter is None:
        documents["model.json"] = {"ModelName": name, **role,
                                   "PrimaryContainer": {"Image": image, "Environment": env}, "Tags": _tags(name)}
        documents["endpoint-config.json"] = {"EndpointConfigName": name,
                                             "ProductionVariants": [{**variant, "ModelName": name}], "Tags": _tags(name)}
    else:
        # Inference components: the endpoint holds the instance, the components hold the models.
        documents["endpoint-config.json"] = {
            "EndpointConfigName": name, **role,
            "ProductionVariants": [{**variant, "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"}}],
            "Tags": _tags(name)}
        documents["inference-component-base.json"] = {
            "InferenceComponentName": f"{name}-base", "EndpointName": name, "VariantName": "AllTraffic",
            "Specification": {"Container": {"Image": image, "Environment": env},
                              "ComputeResourceRequirements": {"NumberOfAcceleratorDevicesRequired": 1,
                                                              "MinMemoryRequiredInMb": 1024}},
            "RuntimeConfig": {"CopyCount": 1}, "Tags": _tags(name)}
        documents["inference-component-adapter.json"] = {
            "InferenceComponentName": f"{name}-adapter", "EndpointName": name, "VariantName": "AllTraffic",
            "Specification": {"BaseInferenceComponentName": f"{name}-base",
                              "Container": {"ArtifactUrl": adapter}},
            "Tags": _tags(name)}
    documents["endpoint.json"] = {"EndpointName": name, "EndpointConfigName": name, "Tags": _tags(name)}
    return documents


def _aws(region: str, profile, *words) -> str:
    parts = ["aws", "sagemaker", *words, "--region", region]
    if profile:
        parts += ["--profile", profile]
    return " ".join(shlex.quote(part) for part in parts)


def _role_flag(role_arn) -> str:
    return "" if role_arn else f' --execution-role-arn "${{{ROLE_VARIABLE}}}"'


def deploy_script(name, region, profile, role_arn, adapter, cost: dict) -> str:
    price = (f"about \\${cost['usd_per_hour']}/hour (\\${cost['usd_per_day']}/day) on {cost['instance']}"
             if cost.get("known") else f"at a price not on file for {cost['instance']}")
    lines = [
        "#!/bin/bash",
        f"# Hideout deploy for {name}. Creates billable SageMaker resources in {region}.",
        "set -euo pipefail",
        'cd "$(dirname "$0")"',
        f'if [ "${{{APPROVAL_VARIABLE}:-}}" != "yes" ]; then',
        f'  echo "Refusing to deploy {name}: this creates a SageMaker endpoint that bills {price} until you run teardown.sh." >&2',
        '  echo "Read README.md and the JSON files here, get approval for these exact commands, then run:" >&2',
        f'  echo "  {APPROVAL_VARIABLE}=yes bash $0" >&2',
        "  exit 1",
        "fi",
    ]
    if not role_arn:
        lines += [f'if [ -z "${{{ROLE_VARIABLE}:-}}" ]; then',
                  f'  echo "Set {ROLE_VARIABLE} to the ARN of an existing SageMaker execution role." >&2', "  exit 1", "fi"]
    role = _role_flag(role_arn)
    cli = lambda *words: _aws(region, profile, *words) + " --no-cli-pager"  # noqa: E731
    if adapter is None:
        lines += [cli("create-model", "--cli-input-json", "file://model.json") + role,
                  cli("create-endpoint-config", "--cli-input-json", "file://endpoint-config.json"),
                  cli("create-endpoint", "--cli-input-json", "file://endpoint.json"),
                  _aws(region, profile, "wait", "endpoint-in-service", "--endpoint-name", name)]
    else:
        lines += [
            "wait_component() {  # poll until an inference component is InService",
            "  for _ in $(seq 1 90); do",
            "    state=$(" + _aws(region, profile, "describe-inference-component", "--inference-component-name", "PLACEHOLDER",
                             "--query", "InferenceComponentStatus", "--output", "text").replace("PLACEHOLDER", '"$1"') + ")",
            '    [ "$state" = "InService" ] && return 0',
            '    [ "$state" = "Failed" ] && { echo "component $1 failed" >&2; return 1; }',
            "    sleep 20",
            "  done",
            '  echo "component $1 was not InService in time" >&2; return 1',
            "}",
            cli("create-endpoint-config", "--cli-input-json", "file://endpoint-config.json") + role,
            cli("create-endpoint", "--cli-input-json", "file://endpoint.json"),
            _aws(region, profile, "wait", "endpoint-in-service", "--endpoint-name", name),
            cli("create-inference-component", "--cli-input-json", "file://inference-component-base.json"),
            f'wait_component "{name}-base"',
            cli("create-inference-component", "--cli-input-json", "file://inference-component-adapter.json"),
            f'wait_component "{name}-adapter"',
        ]
    lines.append(f'echo "{name} is up. Register it: sova hideout status --name {name} --register; '
                 f'then try it: sova duel --student endpoint:{name} --remote ..."')
    return "\n".join(lines) + "\n"


def teardown_script(name, region, profile, adapter) -> str:
    cli = lambda *words: _aws(region, profile, *words) + " --no-cli-pager"  # noqa: E731
    lines = ["#!/bin/bash", f"# Hideout teardown for {name}: deletes what deploy.sh created, so billing stops.",
             "set -uo pipefail", 'cd "$(dirname "$0")"',
             'gone() { echo "(already gone or could not be deleted: $1)" >&2; }']
    if adapter is not None:
        for component in (f"{name}-adapter", f"{name}-base"):
            lines.append(cli("delete-inference-component", "--inference-component-name", component)
                         + f' || gone "{component}"')
        # The endpoint cannot be deleted while a component is still on it: wait until the base one is gone.
        probe = _aws(region, profile, "describe-inference-component", "--inference-component-name", f"{name}-base")
        lines.append(f"for _ in $(seq 1 60); do {probe} >/dev/null 2>&1 || break; sleep 10; done")
    lines.append(cli("delete-endpoint", "--endpoint-name", name) + f' || gone "endpoint {name}"')
    lines.append(cli("delete-endpoint-config", "--endpoint-config-name", name) + f' || gone "endpoint config {name}"')
    if adapter is None:
        lines.append(cli("delete-model", "--model-name", name) + f' || gone "model {name}"')
    lines.append(f'echo "Asked AWS to delete {name}. Check: {status_command(name, region, profile)}"')
    return "\n".join(lines) + "\n"


def status_command(name: str, region: str, profile=None) -> str:
    """The `aws` command that reports an endpoint's state. Printed, never run."""
    return _aws(region, profile, "describe-endpoint", "--endpoint-name", name,
                "--query", "{Status:EndpointStatus,Failure:FailureReason}", "--no-cli-pager")


def _readme(manifest: dict) -> str:
    name, cost, adapter = manifest["name"], manifest["estimate"], manifest["adapter"]
    files = ["- `hideout.json`: what was planned, with the cost estimate",
             "- `deploy.sh`: creates the resources; refuses unless `HIDEOUT_APPROVED=yes`",
             "- `teardown.sh`: deletes them, so billing stops"]
    files += [f"- `{file}`: the request body for one AWS call" for file in manifest["files"] if file.endswith(".json") and file != "hideout.json"]
    price = (f"${cost['usd_per_hour']}/hour, about ${cost['usd_per_day']}/day, ${cost['usd_per_30_days']} per 30 days"
             if cost["known"] else f"no price on file for {cost['instance']}")
    target = f"sagemaker:{name}" if adapter is None else f"sagemaker:{name}/{name}-adapter"
    text = [f"# Hideout: {name}", "",
            f"Hosts `{manifest['model']}` on one `{manifest['instance']}` in `{manifest['region']}`, behind a SageMaker "
            f"real-time endpoint named `{name}`. Planned {manifest['created']}. This folder was written without "
            "contacting AWS: no call was made and no credentials were read.", "",
            "## What is here", ""] + files + ["",
            "## Cost", "",
            f"Estimate: {price}. {cost['note']} It is a rough table, not a quote: check current AWS pricing "
            f"({cost['pricing_url']}) before approving. The endpoint bills the whole time it exists, idle or not.", "",
            "## Before you run anything", "",
            f"The container image `{manifest['image']}` was given by you and is not checked here. Confirm it is an "
            f"LMI or vLLM image that serves OpenAI-style chat completions and exists in `{manifest['region']}` "
            f"(AWS lists available images at {IMAGES_URL}). Review `Environment` in the JSON: it holds only what you "
            "passed with `--env`, and nothing secret.", "",
            "Deploying creates billable resources, so it needs your explicit approval of the exact commands, the "
            "instance, the region and the cost above. Then:", "",
            "```sh", f"{APPROVAL_VARIABLE}=yes bash {manifest['bundle']}/deploy.sh", "```", ""]
    if not manifest["role_arn_in_bundle"]:
        text += [f"`deploy.sh` also needs `{ROLE_VARIABLE}`: the ARN of an existing SageMaker execution role "
                 "(it is not stored here).", ""]
    text += ["## Use it", "",
             f"Credentials come from `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` (and `AWS_SESSION_TOKEN`) and "
             f"`AWS_REGION={manifest['region']}` in the environment, never from files in this folder.", "",
             "```sh", f"sova hideout status --name {name} --register   # records it as endpoint:{name}; no AWS call",
             f"sova duel --student endpoint:{name} --sensei KIND:MODEL --prices prices.json --remote"
             f"   # or --student {target}",
             "sova katana promote --clan CLAN      # only if the student earned the belt",
             "sova perch --strike                  # calls in that clan are answered by your endpoint", "```", "",
             "If the endpoint fails, Perch sends the call to the model the client asked for and says so in the "
             "mission log.", "",
             "## Check and tear down", "", "```sh", manifest["status_command"], f"bash {manifest['bundle']}/teardown.sh", "```", ""]
    if adapter is not None:
        text += ["## The LoRA adapter part is unverified", "",
                 f"`--adapter {adapter}` is served as an inference component on top of a base component "
                 f"(`{name}-base`, then `{name}-adapter`). That wiring (the request bodies, `OPTION_ENABLE_LORA`, "
                 "and the `X-Amzn-SageMaker-Inference-Component` header the adapter sends) was written from "
                 "AWS's documentation and has **not been run against live AWS**. Read each "
                 "`inference-component-*.json` against the current API reference before approving, and expect to "
                 "adjust the container's `OPTION_*` settings for the image you chose.", ""]
    text += ["## What was not checked", "",
             "The wire format against a real endpoint, the container image, and the instance price table have not "
             "been verified against live AWS.", ""]
    return "\n".join(text)


# ---------------------------------------------------------------------------
# Plan and status
# ---------------------------------------------------------------------------


def _write_script(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(stat.S_IRWXU)


def plan(model, name, image, instance=DEFAULT_INSTANCE, region=None, adapter=None, env=None,
         role_arn=None, profile=None, root=None, now=None) -> dict:
    """Write the bundle for hosting `model` as endpoint `name`; return the manifest. No AWS call, no credentials."""
    _check_name(name)
    if not isinstance(model, str) or not model.strip() or any(c.isspace() for c in model):
        raise ContractError("--model is the Hugging Face model id to host, e.g. Qwen/Qwen2.5-1.5B-Instruct")
    if not image or not str(image).strip():
        raise ContractError(
            "--image is required and is never guessed: the container image decides what serves your model. "
            f"AWS lists the images it publishes at {IMAGES_URL}; pick an LMI or vLLM image for your region and pass its URI.")
    image = str(image).strip()
    if any(c.isspace() for c in image):
        raise ContractError(f"--image {image!r} is not an image URI")
    if not _INSTANCE.match(instance or ""):
        raise ContractError(f"--instance {instance!r} should look like ml.g5.xlarge")
    region = region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or DEFAULT_REGION
    if not _REGION.match(region):
        raise ContractError(f"--region {region!r} does not look like an AWS region name")
    if adapter is not None and not _ADAPTER_URI.match(adapter):
        raise ContractError(f"--adapter {adapter!r} should be an S3 location such as s3://bucket/path/model.tar.gz")
    if role_arn is not None and not _ROLE_ARN.match(role_arn):
        raise ContractError(f"--role-arn {role_arn!r} is not an IAM role ARN")
    if profile is not None and not _PROFILE.match(profile):
        raise ContractError(f"--profile {profile!r} is not a usable profile name")
    environment = {"HF_MODEL_ID": model, **({"OPTION_ENABLE_LORA": "true"} if adapter else {}), **parse_env(env)}

    folder = bundle_root(root) / name
    if folder.exists():
        raise ContractError(f"{folder} already exists; choose another --name or remove it. Nothing was changed.")
    cost = estimate(instance, region)
    documents = build_documents(name, model, instance, image, environment, adapter, role_arn)
    manifest = {
        "hideout_version": HIDEOUT_VERSION, "name": name, "model": model, "image": image, "instance": instance,
        "region": region, "adapter": adapter, "environment": environment, "profile": profile,
        "role_arn_in_bundle": bool(role_arn), "created": now or utc_now_iso(), "bundle": str(folder),
        "estimate": cost, "status_command": status_command(name, region, profile),
        "student": f"sagemaker:{name}" if adapter is None else f"sagemaker:{name}/{name}-adapter",
        "unverified": ["wire format against a live endpoint", "container image", "instance price table"]
        + (["inference-component LoRA serving"] if adapter else []),
        "files": [],
    }
    folder.mkdir(parents=True)
    for file, document in documents.items():
        atomic_write_json(folder / file, document)
    _write_script(folder / "deploy.sh", deploy_script(name, region, profile, role_arn, adapter, cost))
    _write_script(folder / "teardown.sh", teardown_script(name, region, profile, adapter))
    manifest["files"] = sorted([*documents, "hideout.json", "deploy.sh", "teardown.sh", "README.md"])
    (folder / "README.md").write_text(_readme(manifest), encoding="utf-8")
    atomic_write_json(folder / "hideout.json", manifest)
    return manifest


def status(name, region=None, profile=None, root=None) -> dict:
    """The command that reports `name`'s state, using the planned bundle's region and profile when it exists. Not run."""
    _check_name(name)
    manifest_path = bundle_root(root) / name / "hideout.json"
    planned = None
    if manifest_path.is_file():
        try:
            planned = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            planned = None
    region = region or (planned or {}).get("region") or os.environ.get("AWS_REGION") \
        or os.environ.get("AWS_DEFAULT_REGION") or DEFAULT_REGION
    profile = profile or (planned or {}).get("profile")
    if not _REGION.match(region):
        raise ContractError(f"--region {region!r} does not look like an AWS region name")
    if profile is not None and not _PROFILE.match(profile):
        raise ContractError(f"--profile {profile!r} is not a usable profile name")
    return {"name": name, "region": region, "planned": planned is not None,
            "command": status_command(name, region, profile)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def cmd_plan(args) -> int:
    manifest = plan(args.model, args.name, args.image, instance=args.instance, region=args.region,
                    adapter=args.adapter, env=args.env, role_arn=args.role_arn, profile=args.profile, root=args.out)
    cost = manifest["estimate"]
    print(f"Hideout planned: {manifest['bundle']}")
    print("  Nothing was sent to AWS and no credentials were read.")
    if cost["known"]:
        print(f"  Estimate: ${cost['usd_per_hour']}/hour, ${cost['usd_per_day']}/day on {cost['instance']} "
              f"({cost['note']} Check current AWS pricing: {cost['pricing_url']})")
    else:
        print(f"  Estimate: none. {cost['note']}")
    if manifest["adapter"]:
        print("  The LoRA adapter serving is unverified against live AWS; see README.md.")
    print(f"  Review it, then (after you approve the commands and cost): {APPROVAL_VARIABLE}=yes bash {manifest['bundle']}/deploy.sh")
    print(f"  Then try it as a student: sova duel --student {manifest['student']} --remote ...")
    print(f"  Or register it after deploy (no AWS call): sova hideout status --name {manifest['name']} --register, "
          f"then use endpoint:{manifest['name']}")
    return 0


def register_endpoint(name, region=None, root=None, state_dir=None, replace=False, force=False) -> dict:
    """Record a deployed Hideout endpoint in the endpoint registry as a sagemaker-kind endpoint named `name`.

    Reads the planned bundle (its region, and the inference component if it serves an adapter) when there is
    one. Makes no AWS call and reads no credential: whether the endpoint is up is for `status` to show."""
    from switchit import endpoints
    _check_name(name)
    manifest_path = bundle_root(root) / name / "hideout.json"
    planned = None
    if manifest_path.is_file():
        try:
            planned = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            planned = None
    target = ((planned or {}).get("student") or f"sagemaker:{name}").split(":", 1)[1]
    region = region or (planned or {}).get("region")
    record = endpoints.make_record(name, kind="sagemaker", sagemaker_endpoint=target, region=region)
    path = endpoints.add(record, state_dir, replace=replace, force=force)
    return {"record": record, "registry": str(path), "planned": planned is not None}


def cmd_status(args) -> int:
    found = status(args.name, region=args.region, profile=args.profile, root=args.out)
    print(found["command"])
    print("(printed, not run: this command talks to AWS with your credentials)")
    if args.register:
        made = register_endpoint(args.name, region=args.region or found["region"], root=args.out,
                                 state_dir=args.state_dir, replace=args.replace, force=args.force)
        print(f"Registered endpoint:{args.name} (SageMaker {made['record']['sagemaker']['endpoint']} in "
              f"{made['record']['sagemaker']['region'] or 'the AWS_REGION region'}) in {made['registry']}; "
              "no AWS call was made.")
        print(f"  Try it: sova endpoint check --name {args.name} --remote, then "
              f"sova duel --student endpoint:{args.name} --remote ...")
    return 0


def register(subparsers) -> None:
    hideout = subparsers.add_parser("hideout", help="Hideout: one way to host: Amazon SageMaker (plan an endpoint, "
                                                    "then register it as endpoint:NAME)")
    actions = hideout.add_subparsers(dest="hideout_command", required=True)
    sub = actions.add_parser("plan", help="Write the endpoint bundle and cost estimate; contacts nothing")
    sub.add_argument("--model", required=True, help="Hugging Face model id to host")
    sub.add_argument("--name", required=True, help="Name for the model, endpoint config and endpoint")
    sub.add_argument("--instance", default=DEFAULT_INSTANCE, help="SageMaker instance type (default: %(default)s)")
    sub.add_argument("--image", default=None,
                     help="Container image URI of an LMI or vLLM image. Required; never guessed. "
                          f"AWS lists its images at {IMAGES_URL}")
    sub.add_argument("--region", default=None, help=f"AWS region (default: AWS_REGION, else {DEFAULT_REGION})")
    sub.add_argument("--adapter", default=None, help="s3://.../model.tar.gz LoRA adapter, served as an inference component (unverified)")
    sub.add_argument("--env", action="append", metavar="K=V",
                     help="Container environment variable (repeatable). Secret-looking names are refused")
    sub.add_argument("--role-arn", default=None, help="Existing SageMaker execution role ARN (else deploy.sh reads "
                                                       f"{ROLE_VARIABLE})")
    sub.add_argument("--profile", default=None, help="AWS CLI profile for the generated commands")
    sub.add_argument("--out", default=None, help="Folder to hold bundles (default: Sova-Kit-data/runs/hideout)")
    sub.set_defaults(func=cmd_plan)
    sub = actions.add_parser("status", help="Print the aws command that shows an endpoint's state; does not run it. "
                                            "--register records it as endpoint:NAME")
    sub.add_argument("--name", required=True)
    sub.add_argument("--region", default=None)
    sub.add_argument("--profile", default=None)
    sub.add_argument("--out", default=None, help="Folder that holds bundles")
    sub.add_argument("--register", action="store_true",
                     help="After deploy: record it in the endpoint registry as endpoint:NAME (no AWS call)")
    sub.add_argument("--replace", action="store_true", help="With --register: overwrite an endpoint of that name")
    sub.add_argument("--force", action="store_true",
                     help="With --replace: even when a route uses the name (its calls fall back until re-promoted)")
    sub.add_argument("--state-dir", default=None, help="Where endpoints.json is (default: the workspace)")
    sub.set_defaults(func=cmd_status)

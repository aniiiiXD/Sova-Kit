# SwitchUp LoRA Route on SageMaker

Both weights paths train a rank-8 LoRA on the pinned Qwen2.5-1.5B-Instruct checkpoint. The default supervised pilot uses 192 synthetic order-routing corrections, 24 held-out cases, and eight training regression cases. A synthetic `cancel_order` changes a copied order state, and each case checks the action and resulting state.

The worker saves and reloads the adapter before replay. Both versions receive identical instructions at replay time. The report records the adapter checksum, repaired and regressed cases, and whether the candidate cleared the gate. SwitchUp's connected request route activates instruction revisions. Weights runs produce an adapter and replay report for review and serving.

## Deep Dream from traces

Deep Dream adapts Songe's hindsight learning to a SwitchUp project. The frozen checkpoint generates fictional practice requests using only evidence reserved for learning. Each training step samples a fresh response from the student, then scores those same response positions under the frozen teacher with the observed outcome and lesson in context. The student updates its adapter to match the teacher's token distributions. The pinned workflow suite is used for replay after training. [Songe design](https://github.com/sous-labs/songe/blob/main/DESIGN.md)

Connect the project to the pinned Qwen model, pin its replay cases, and call `switchit.api.prepare_update("PROJECT")` to get a round ID (its `id`). The round needs at least one recorded correction or tool receipt with an outcome. Then pass that project and round to the existing bundle builder. Set the shell variables to your existing AWS and SwitchUp settings.

```sh
python3 SwitchUp/LoRA-Route/prepare.py \
  --dream "$SWITCHUP_PROJECT" --round "$SWITCHUP_ROUND" \
  --job-name "$SAGEMAKER_JOB" --bucket "$SAGEMAKER_BUCKET" \
  --prefix "$SAGEMAKER_PREFIX" --role-arn "$SAGEMAKER_ROLE_ARN" \
  --profile "$AWS_PROFILE"
```

Use `--state-dir` if the project uses a separate SwitchUp workspace (the `state_dir` you gave the API). Review `payload/lessons.json` and the pinned replay inputs before staging the bundle to S3. The first cycle starts from the base weights. Pass `--parent-artifact` with the extracted output of a Deep Dream that passed replay to continue from its adapter. The frozen teacher and baseline then use that adapter as it was at the start of the new cycle. Keep a held-out suite that exercises previous behavior when evaluating later cycles.

Daydream before asking for compute. A Daydream is a laptop rehearsal of Deep Dream. From `SwitchIt`, run `python -m unittest tests.test_deep_dream -v`. With `torch`, `transformers` and `safetensors` installed, the tests build a real bundle and run the worker on a CPU with a two-layer random model, through two cycles and the parent-adapter check. Greedy replies are scripted, so a Daydream checks that the bundle, training step, replay gate and artifacts fit together. It does not show that the real checkpoint learns. Without those packages only the bundle and evidence-partition tests run.

Deep Dream outputs also include `practice.json`, which links each generated scenario back to its evidence. The worker replays model steps and tool proposals through the same fixture-backed runner SwitchUp uses for instruction edits. The candidate must repair a baseline failure and pass every required check.

## Forge: a disciple for one Dojo clan

`prepare.py --forge SPEC_OR_DATASET_DIR` stages a dataset built by `api.build_dataset`. This is the reference runner for the portable training spec ([training-spec.md](../../SwitchIt/docs/training-spec.md)): given a `spec.json` from `api.training_plan` or `api.new_round`, it checks every file digest and takes the method, seed, LoRA rank and alpha, and the training numbers from the spec, and refuses a spec whose built-in settings (LoRA target modules, dropout, bias, optimizer) differ from what the worker does. The dataset holds one clan's train kata, already checked against the sealed kata and the clan's shuriken drills. The worker dispatches to [forge_sft.py](../Retraining/forge_sft.py), which trains a rank-8 LoRA with loss on the assistant turns only. It then replays each drill greedily with the adapter off and on, and scores both with Shuriken's scorer. The adapter passes only when the low end of the 95% range of its per-case gain is above zero. The bundle refuses a dataset whose files or drills changed after it was built. The duration cap comes from the dataset size and is in the plan `api.training_plan(category, "sft")` returns beforehand. Options and costs: [retraining deep dive](../../SwitchIt/docs/retraining-deep-dive.md).

## Launch bundle

From Sova-Kit, prepare a local bundle with `python3 SwitchUp/LoRA-Route/prepare.py`. Supply an existing Virginia profile, bucket, execution role ARN, and an unused SageMaker job name. `--prefix` defines the path inside the bucket. The bundle is written to `Sova-Kit-data/runs/sagemaker/<job-name>/` alongside the kit and includes the [retraining worker](../Retraining/worker.py). Set `SOVA_KIT_DATA_DIR` to use a different data root. The generated `training-job.json` pins the existing AWS image digest, model revision, and job limits. `launch.sh` stages the selected inputs and replay code, then submits one training job.

The job writes `adapter_model.safetensors`, `adapter_config.json`, `report.json`, `experiment.json`, and the input manifest into SageMaker's S3 `model.tar.gz` output. Preserve the job description with the report to record billable time.

## Compute policy

The laptop builds the bundle, uploads small input files, and reads job metadata. One Virginia `ml.g5.xlarge` does the training and paired replay. The request limits runtime to 45 minutes and capacity wait to two hours, the minimum accelerated capacity-wait setting accepted by the AWS CLI. SageMaker releases the training instance at termination. The launch bundle uses the existing S3 bucket with a job-specific prefix for input and retained results.

At $1.408 per hour, 45 minutes is $1.056 of instance time. Allow roughly $1–$2 for the first run including small storage, logs, and setup or output overhead. Queue time and time billed by AWS can differ from the runtime setting. One launch and any retry each require approval of the exact command, machine, duration, cost estimate, and output under the user's ask-before-compute skill. [AWS training time limit](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_StoppingCondition.html) · [AWS Virginia pricing](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonSageMaker/current/us-east-1/index.json) · [Pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)

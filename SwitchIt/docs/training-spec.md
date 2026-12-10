# The training spec (`spec.json`)

Written 11 December 2026. Spec version **1**.

`sova forge plan` and `sova forge round new` write a **training spec** next to the plan. It is one JSON file that says everything a training run needs and nothing about where it runs: the data (with digests), the base model, the method, the hyperparameters and LoRA settings, what to hand back, how the result is judged, and what the data is guaranteed not to contain. Any GPU or provider can run it. The kit never launches it.

- `sova forge plan --clan CLAN --method sft` writes `forge/<clan>/spec-sft.json` (and `plan-sft.json`).
- `sova forge round new --clan CLAN --method sft` writes `rounds/<id>/spec.json` (and `plan.json`).

The plan is about cost and approval. With `--runner sagemaker` it also holds one way to run the spec: Amazon SageMaker through the reference runner in `SwitchUp/LoRA-Route/prepare.py`. The default is `--runner none`, which means you run the spec yourself.

## What is in it

| Key | What it holds |
| --- | --- |
| `spec_version`, `kind` | `1`, `"sova-training-spec"`. A reader should refuse other values. |
| `clan`, `method` | The clan, and `sft`, `distill`, `dpo` or `deepdream`. `distill` trains exactly like `sft`, on a teacher's answers. |
| `runnable`, `requires` | `false` with a list of what is missing when the data is not there yet (no teacher data, too few pairs, `deepdream`). Do not run a spec that is not runnable. |
| `base_model` | `name` and `revision` on Hugging Face (pinned), `dtype` (`bfloat16`) and the chat template to use (the base model's own, with the tools list). |
| `seed` | One seed for data order, LoRA initialisation and sampling (`814`). |
| `lora` | `rank` 8, `alpha` 16, `dropout` 0, `target_modules` `q_proj` and `v_proj`, `bias` none. |
| `training` | `objective` (`sft` or `dpo`), the loss in words, `epochs`, `batch_size`, `learning_rate`, `optimizer`, `max_tokens`. DPO adds `beta` and how a pair that does not fit is skipped. |
| `dataset` | `path`, `digest`, `built_by`, and every file with its `sha256`, `role`, `format` and row counts; the `tools` the clan uses (JSON Schema parameters); the token budget and estimates. |
| `output` | What to hand back: a PEFT LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`), or the adapter merged into the base weights. Plus a `serve` example and the `sova endpoint add` line to run next. |
| `evaluation` | The drills (`path`, `digest`, `cases`), the replay settings (greedy, 256 new tokens, 16,384-token context), the scorer, and the gate rule. |
| `leakage` | The guarantees the dataset was built under, and the counts of the check that was run (`leaks` is always 0, since a leaking dataset is refused). |
| `teacher` | For `distill`: who wrote the answers and what they cost. |

Paths are absolute on the machine that wrote the spec. If you copy the folder elsewhere, keep the files together and check each `sha256` after the copy; the digests are what matter, not the paths.

### Data formats

**`sova-chat-v1`** (`train.jsonl`, `validation.jsonl`): one JSON object per line.

```json
{"example_id": "fb289c94ffee3", "trajectory_id": "tb", "session_id": "s2", "group": "g-s2",
 "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."},
              {"role": "assistant", "content": "", "tool_calls": [{"id": "tb-0", "name": "bash", "arguments": {"command": "pytest -q"}}]},
              {"role": "tool", "name": "bash", "tool_call_id": "tb-0", "content": "1 failed: test_parse"}, "..."],
 "targets": [2, 4, 6, 8], "tokens_estimate": 266}
```

`targets` are the indexes of the assistant messages to learn. Every other message is context with no loss. Tool calls carry their `arguments` as an object; render them with the base model's chat template and the spec's `dataset.tools`.

**`sova-pairs-v1`** (`pairs.jsonl`, for `dpo`): one pair per line with `prompt` (a message list), `chosen` and `rejected` (one assistant message each) and a `split` of `train` or `validation`. Only the final message of each side is learned.

**`sova-drills-v1`** (the drills file): `cases`, each with `case_id`, `messages` (the conversation so far) and `expected` (`kind` `tool` or `text`, `text`, `tool_calls`), and the clan's `tools`. These are for evaluation only.

## Run it on your own GPU

You need one GPU with about 24 GB (an A10G, L4, RTX 4090 or better) for the pinned 1.5B model. Any trainer works: TRL, Axolotl, Unsloth, LLaMA-Factory or your own loop. What matters is that it follows the spec.

1. **Check the data.** Compute `sha256` of every file under `dataset.files` and compare it with the spec. Refuse to train if any differ.
2. **Load the base model** at the exact `revision` in `dtype`, and add LoRA with the spec's `lora` settings.
3. **Build the rows.** Render each row's `messages` with the base model's chat template and the tools list. Put labels only on the tokens of the messages listed in `targets` (their text, tool calls and end marker), with -100 everywhere else. Cut nothing: a row over `max_tokens` was already cut by Forge.
4. **Train** for `training.epochs` with `batch_size`, `learning_rate` and `optimizer` as given, seeded with `seed`. For `dpo`, use the reference log-probabilities of the same model with the LoRA layers switched off, and `beta`.
5. **Save** the adapter as PEFT safetensors (or merge it into the base weights).

The kit's own runner does exactly this in `SwitchUp/Retraining/forge_sft.py` and `forge_dpo.py`, and stages it with:

```sh
python3 SwitchUp/LoRA-Route/prepare.py --forge rounds/<id>/spec.json --job-name forge-sft-1 \
  --bucket BUCKET --prefix PREFIX --role-arn ROLE --profile PROFILE   # SageMaker; nothing runs until you approve launch.sh
```

`prepare.py --forge` reads the spec: it checks every file digest, refuses a spec that is not runnable or whose base model differs from the one it pins, and takes the method, seed, LoRA settings and training settings from it. The worker scripts run on any machine with PyTorch and PEFT; only the staging around them is SageMaker-specific.

## Serve the result

Any server that speaks OpenAI chat completions and turns the model's tool calls into OpenAI `tool_calls` will do. With vLLM:

```sh
vllm serve Qwen/Qwen2.5-1.5B-Instruct --revision <base_model.revision> \
  --enable-lora --lora-modules disciple=/path/to/adapter --max-lora-rank 8 \
  --enable-auto-tool-choice --tool-call-parser hermes --port 8000
```

Then name it once. The kit stores the address and the **name** of the environment variable that holds the key, never the key:

```sh
export MY_GPU_KEY=...                        # only if your server wants one
sova endpoint add --name my-disciple --base-url http://127.0.0.1:8000/v1 --model disciple --key-env MY_GPU_KEY
sova endpoint check --name my-disciple       # offline: is the record valid, is the variable set?
sova endpoint check --name my-disciple --remote   # one tiny made-up request; prints status and latency only
```

Plain `http` is accepted only for this machine (`127.0.0.1`, `localhost`, `::1`); a server elsewhere needs `https`, or `--allow-http` if you accept that risk on your own network.

## Judge it, from anywhere

The gate is the same wherever the model runs: a paired replay on the clan's drills. Each drill is sent with temperature 0 and at most 256 new tokens, and scored with `switchit.bench.score_action`. A drill is paired when both the base model and the trained model answered it. The statistic is the mean per-case gain (trained minus base). The 95% range comes from 2,000 bootstrap resamples seeded with the drills digest. The run **passes only when the 2.5th percentile is above zero**, over at least 10 paired drills.

```sh
sova forge round evaluate --round ID --endpoint my-disciple --base-endpoint my-base --remote [--max-usd 2 --prices prices.json]
sova forge round results --round ID --evaluated
```

`round evaluate` sends the round's drills to your endpoint (and to the base, served the same way without the adapter) and writes `rounds/<id>/evaluate/<endpoint>/candidate.json`, `base.json` and `replay.json`. Instead of `--base-endpoint`, `--base-results FILE` reuses a base side you already have (a `replay.json` or a list of scored results). `round results --evaluated` runs the same comparison as for the reference runner's `replay.json`, and `round.json` and the report record which endpoint was evaluated. Then duel the endpoint against your sensei: `sova duel --student endpoint:my-disciple --remote ...`.

## Use it

`endpoint:NAME` works wherever a model goes: `duel --student`, `kumite --student`, `recheck`, `forge bestofn --student`, `forge distill --teacher`, `replay --target`. `sova katana promote --clan CLAN --endpoint NAME` routes a clan to it once it has earned the belt, and `sova perch --strike` answers that clan's calls from it, reading the key from the variable at call time, never forwarding the client's key, and falling back to the model the client asked for on any failure.

## What the spec does not promise

- The time and cost estimates in the plan are for the reference runner's machine and are guesses until a first run.
- How a given server parses tool calls is the server's business; `--tool-call-parser hermes` is what vLLM uses for the Qwen 2.5 family. Check a few drills by hand with `sova endpoint check --remote` and a small `round evaluate --max-cases 5` before a full run.
- A trainer that renders the chat template differently from the base model's own will train on different tokens than the gate replays.

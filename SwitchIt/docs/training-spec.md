# The training spec (`spec.json`)

Written 11 December 2026. Spec version **1**.

`api.training_plan` and `api.new_round` write a **training spec** next to the plan. It is one JSON file that says everything a training run needs and nothing about where it runs: the data (with digests), the base model, the method, the hyperparameters and LoRA settings, what to hand back, how the result is judged, and what the data is guaranteed not to contain. Any GPU or provider can run it. The kit never launches it.

- `api.training_plan("CLAN", "sft")` writes `forge/<clan>/spec-sft.json` (and `plan-sft.json`).
- `api.new_round("CLAN", "sft")` writes `rounds/<id>/spec.json` (and `plan.json`).

The plan is about cost and approval. With `runner="sagemaker"` it also holds one way to run the spec: Amazon SageMaker through the reference runner in `SwitchUp/LoRA-Route/prepare.py`. The default is `runner="none"`, which means you run the spec yourself.

## What is in it

| Key | What it holds |
| --- | --- |
| `spec_version`, `kind` | `1`, `"sova-training-spec"`. A reader should refuse other values. |
| `clan`, `method` | The clan, and `sft`, `distill`, `dpo` or `deepdream`. `distill` trains exactly like `sft`, on a teacher's answers. |
| `runnable`, `requires` | `false` with a list of what is missing when the data is not there yet (no teacher data, too few pairs, `deepdream`). Do not run a spec that is not runnable. |
| `base_model` | `name` and `revision` on Hugging Face (pinned), `dtype` (`bfloat16`) and the chat template to use (the base model's own, with the tools list). |
| `seed` | One seed for data order, LoRA initialisation and sampling (`814`). |
| `lora` | `rank` 8, `alpha` 16, `dropout` 0, `target_modules` `q_proj` and `v_proj`, `bias` none. |
| `training` | `objective` (`sft` or `dpo`), the loss in words, `epochs`, `batch_size`, `learning_rate`, `optimizer`, `max_tokens`, and `rules`: how the reference runner renders, cuts and skips rows (below). DPO adds `beta`. |
| `dataset` | `path`, `digest`, `built_by`, and every file with its `sha256`, `role`, `format` and row counts; the `tools` the clan uses (JSON Schema parameters); the token budget and estimates. |
| `output` | What to hand back: a PEFT LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`), or the adapter merged into the base weights. Plus a `serve` example and the `api.register_endpoint(...)` call to make next. |
| `evaluation` | The drills (`path`, `digest`, `cases`), the replay settings (greedy, 256 new tokens, 16,384-token context), the scorer, `gate` (the check that keeps or discards the round, `decides: true`) and `worker_check` (the reference runner's own quick check, `decides: false`). |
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
3. **Build the rows** as `training.rules` says, so you train on the tokens the gate replays:
   - Merge leading consecutive system messages into one, joined by a blank line (in replay too), then render `messages` with the base model's chat template and the tools list, tool-call arguments as objects.
   - Put labels only on the tokens each marked message (`targets`) adds after the generation prompt (its text, tool calls and end marker), with -100 everywhere else.
   - Skip a row whose template re-renders earlier turns so these spans do not line up.
   - Cut the token ids at `max_tokens`. Forge kept rows under an estimate of it, so the cut only bites when the estimate was low; skip a row with no learned token left.
   - DPO: learn only the final message of each side, and skip a pair whose prompt plus either reply does not fit `max_tokens`, never cut it.
4. **Train** for `training.epochs` with `batch_size`, `learning_rate` and `optimizer` as given, seeded with `seed`. For `dpo`, use the reference log-probabilities of the same model with the LoRA layers switched off, and `beta`.
5. **Save** the adapter as PEFT safetensors (or merge it into the base weights).

The kit's own runner does exactly this in `SwitchUp/Retraining/forge_sft.py` and `forge_dpo.py`, and stages it with:

```sh
python3 SwitchUp/LoRA-Route/prepare.py --forge rounds/<id>/spec.json --job-name forge-sft-1 \
  --bucket BUCKET --prefix PREFIX --role-arn ROLE --profile PROFILE   # SageMaker; nothing runs until you approve launch.sh
```

`prepare.py --forge` reads the spec: it checks every file digest, and takes the method, seed, LoRA rank and alpha, and the epochs, batch size and learning rate from it. Some settings are built into the worker (LoRA on `q_proj` and `v_proj`, dropout 0, no bias, AdamW with weight decay 0 and gradient clip 1.0), so it refuses a spec that asks for others, as well as a spec that is not runnable or whose base model differs from the one it pins. The worker scripts run on any machine with PyTorch and PEFT; only the staging around them is SageMaker-specific.

## Serve the result

Any server that speaks OpenAI chat completions and turns the model's tool calls into OpenAI `tool_calls` will do. With vLLM:

```sh
vllm serve Qwen/Qwen2.5-1.5B-Instruct --revision <base_model.revision> \
  --enable-lora --lora-modules disciple=/path/to/adapter --max-lora-rank 8 \
  --enable-auto-tool-choice --tool-call-parser hermes --port 8000
```

Then name it once. The kit stores the address and the **name** of the environment variable that holds the key, never the key:

```python
# MY_GPU_KEY is set in the environment, only if your server wants one
from switchit import api

api.register_endpoint("my-disciple", base_url="http://127.0.0.1:8000/v1", model="disciple", key_env="MY_GPU_KEY")
api.check_endpoint("my-disciple")               # offline: is the record valid, is the variable set?
api.check_endpoint("my-disciple", remote=True)  # one tiny made-up request; returns status and latency only
```

Plain `http` is accepted only for this machine (the name `localhost`, or a loopback address such as `127.0.0.1` or `::1`); a server elsewhere needs `https`, or `allow_http=True` if you accept that risk on your own network. `key_env` must be a variable of the endpoint's own: another provider's (`OPENAI_API_KEY`, `AWS_SECRET_ACCESS_KEY`...) is refused unless `allow_provider_key=True`. A redirect from the server is never followed, so the key only ever goes to the address you named.

## Judge it, from anywhere

Wherever the model runs, the round is kept or discarded by **`api.round_results`**: a paired replay of the trained model and the base on the clan's drills, judged by `switchit.grading.compare_results` (the spec's `evaluation.gate`). Each drill is sent with temperature 0 and at most 256 new tokens and scored with `switchit.bench.score_action`. A tool drill passes at a score of 0.5 or more; a text drill passes when its score above the 0.5 any reply earns is at least half of what is left. With the defaults the round is kept only when all of these hold:

- at least 30 paired drills;
- more drills repaired (base failed, trained passed) than regressed;
- exact McNemar p ≤ 0.05;
- the 95% range of the pass-rate gain (paired bootstrap) is above zero, and so is the 95% range of the score gain;
- none of the drills the base passed regressed (when the base passed none, this check does not apply).

`min_cases`, `alpha`, `pass_threshold`, `max_regression_set_regressions` and `mode="noninferior"` with `margin` change these.

The reference runner also computes its own quick check (`evaluation.worker_check`: the mean score gain's 95% range above zero over at least 10 drills) and writes it to its `report.json`. That check is advisory; it does not decide the round.

```python
api.evaluate_round(round_id, "my-disciple", base_endpoint="my-base", remote=True, max_usd=2, prices="prices.json")
api.round_results(round_id, evaluated=True)      # {"passed": True | False, "verdict": ..., ...}
```

`evaluate_round` sends the round's drills to your endpoint (and to the base, served the same way without the adapter) and writes `rounds/<id>/evaluate/<endpoint>/candidate.json`, `base.json` and `replay.json`. Instead of `base_endpoint`, `base_results=FILE` reuses a base side you already have (a `replay.json` or a list of scored results).

- A drill whose prompt (estimated, since the kit has no tokenizer) plus 256 tokens does not fit 16,384 tokens is skipped on both sides and never sent, as the worker skips it.
- A drill where either side errored (an HTTP error, a timeout, a refused context) is left out of the pairing. It is never counted as a fail for that side.
- An evaluation that left drills out for errors, or stopped early (`max_cases`, which takes the first N drills, or the `max_usd` cap) is **partial**. `round_results(round_id, evaluated=True)` refuses it unless `allow_partial=True`.

`round_results(round_id, evaluated=True)` runs the same comparison as for the reference runner's `replay.json`. `round.json`, the gate's inputs and the report record the endpoint and its fingerprint, how many drills were evaluated, paired, errored and skipped, and whether the run was partial. Then compare the endpoint with your sensei: `api.compare_models(["endpoint:my-disciple"], reference="KIND:MODEL", remote=True, ...)`.

## Use it

`endpoint:NAME` works wherever a model goes: `api.compare_models` and `api.run_whole_tasks` candidates, `api.recheck`, the `api.best_of_n` student, the `api.distill` teacher, `api.replay_cases(target=...)`. `api.promote_route("CLAN", endpoint="NAME")` routes a clan to it once it has earned the belt, and `api.start_relay(live=True)` answers that clan's calls from it, reading the key from the variable at call time, never forwarding the client's key, and falling back to the model the client asked for on any failure.

A duel records the endpoint's fingerprint (kind, address, model, SageMaker name and region, key variable), and the route keeps it. If the record changes after that, `promote_route` refuses the old duel, and Perch sends that clan's calls to the client's model until you compare and promote again. `register_endpoint(replace=True)` and `remove_endpoint` refuse a name a route uses, unless `force=True`.

## What the spec does not promise

- The time and cost estimates in the plan are for the reference runner's machine and are guesses until a first run.
- How a given server parses tool calls is the server's business; `--tool-call-parser hermes` is what vLLM uses for the Qwen 2.5 family. Check a few drills by hand with `api.check_endpoint(name, remote=True)` and a small `api.evaluate_round(..., max_cases=5)` before a full run.
- A trainer that renders the chat template differently from the base model's own will train on different tokens than the gate replays.

# Retraining deep dive: raising a disciple for one clan

Written 10 December 2026 for Forge (the training functions in `switchit.api`). This note covers how to train a small model of your own (a **disciple**) on one clan's kata so it can take over that clan's calls from your **sensei** (the model you use now). It explains which training method fits which situation, which base model to start from, how to clean the data, how to keep the sealed kata sealed, how to judge the result, and what it costs. It ends with a recommended first experiment and a staged plan.

**Where it runs.** Forge writes a portable training spec (`spec.json`, see [training-spec.md](training-spec.md)) that any GPU or provider can run, and evaluates the served result at any OpenAI-chat-compatible endpoint (`api.register_endpoint`, `api.evaluate_round`). Amazon SageMaker is one runner (`runner="sagemaker"`); its prices are the ones used below.

Numbers marked **(uncertain)** are planning guesses or come from papers on other tasks. Your own first run is the measurement that counts.

## 1. What you have per clan

Each clan (a Roost category) has:

- **Train kata**: whole sessions from `trajectories/train.jsonl`. Each one has system and user turns, the sensei's replies and tool calls, and the tool results. These are the only rows Forge learns from.
- **Sealed kata**: `trajectories/holdout.jsonl`. They are split off by session and opening request, so a retried task never ends up on both sides.
- **Shuriken drills**: decision points cut from the clan's sealed kata. Each drill holds the conversation up to that point and the action the sensei actually took.
- **Profile**: the clan's tokens, time, finished rate and tool failures (`api.list_job_types()`).

Forge turns one clan's train kata into chat examples. Each example is the whole conversation in the same message shape a drill uses (`bench.request_of`), plus the indexes of the assistant turns to learn from. So the disciple trains on exactly the kind of request it will later be tested on.

**How much data.** FireAct fine-tuned Llama-2-7B on 500 GPT-4 agent trajectories and reported a 77% gain on HotpotQA ([FireAct, 2310.05915](https://arxiv.org/abs/2310.05915)). SWE-Gym trained coding agents on trajectories sampled from 2,438 real Python tasks and reported up to 19% absolute gains in resolve rate on SWE-Bench Verified and Lite ([SWE-Gym, 2412.21139](https://arxiv.org/abs/2412.21139)). Those results are for other tasks. As a rule of thumb, try a clan once it has about **100 or more finished train kata**, and expect to need several hundred for a strong result **(uncertain)**. Below about 30 kata, routing to a cheaper API model through `duel` is likely the better use of your time.

## 2. Methods, and when each one wins

| Method | What it learns from | Wins when | Needs | In Sova Kit |
| --- | --- | --- | --- | --- |
| **SFT / LoRA behaviour cloning** | The sensei's recorded actions in finished kata | The sensei is already good at the clan, and you want its behaviour at lower cost | Kata only | `api.training_plan(category, "sft")` (runnable) |
| **Distillation from a stronger sensei** | The teacher's token distributions on student or teacher text | You have an open-weights teacher whose probabilities you can read | An open-weights sensei on the same GPU | `api.training_plan(category, "distill")` stages SFT on the teacher's answers from `api.distill` (runnable, gated like sft); token-level GKD is not built |
| **On-policy / self-distillation (Deep Dream)** | Student rollouts scored by a teacher that is given hindsight | You have corrections and outcomes, not just demonstrations | A SwitchUp project with a recorded correction | `prepare.py --dream` (existing) |
| **DPO / KTO from corrections** | Pairs (preferred vs rejected) or single good/bad labels | You have corrections or thumbs-up/down data on actions | Labelled actions | DPO on best-of-N pairs: `api.training_plan(category, "dpo")` (runnable); KTO not built |
| **RL with verifiable rewards (GRPO / RLVR)** | Reward from a checker: tests pass, state matches | The outcome can be checked automatically and replayed in a sandbox | An executable environment | Not built |

**SFT with LoRA.** This is plain behaviour cloning. Loss is applied only to the assistant turns (replies and tool calls), never to user text or tool results. TRL's `SFTTrainer` does the same with `assistant_only_loss=True` on conversational data, and it takes a `tools` list per example ([TRL SFT docs](https://huggingface.co/docs/trl/sft_trainer)). The kata were written by your sensei, so SFT on them is already sequence-level distillation from the sensei.

LoRA trains small low-rank adapters and leaves the base weights frozen. Compared with full fine-tuning, LoRA learns less of the new domain but forgets less of what the base model already knew ([LoRA Learns Less and Forgets Less, 2405.09673](https://arxiv.org/abs/2405.09673)). That trade suits a disciple serving one clan, with other clans still routed elsewhere. QLoRA trains adapters over a 4-bit quantised base model and was able to fine-tune a 65B model on one 48 GB GPU ([QLoRA, 2305.14314](https://arxiv.org/abs/2305.14314)). Use it when a 7B base does not fit in bf16.

**Distillation (GKD).** Generalised Knowledge Distillation trains the student on its own samples, with the teacher's token-level distributions as the target. This fixes the mismatch between training on teacher text and generating your own text at inference time ([GKD, 2306.13649](https://arxiv.org/abs/2306.13649)). It needs the teacher's full distributions. API models return at most a few top log-probabilities, so this only works with an open-weights sensei, for example Qwen2.5-7B teaching Qwen2.5-1.5B.

**On-policy self-distillation (Deep Dream).** This already exists in `SwitchUp/Retraining/distillation.py`. The student samples a response, and a frozen copy of the student that has seen the lesson and the observed outcome scores those same tokens. The student then moves toward that copy's distribution. It learns from corrections, not demonstrations, and it does not read Dojo kata yet. It gates on a SwitchUp project's pinned suite.

**DPO and KTO.** DPO learns from preference pairs (one better and one worse action in the same context) without a separate reward model ([DPO, 2305.18290](https://arxiv.org/abs/2305.18290)). KTO needs only single actions labelled desirable or undesirable ([KTO, 2402.01306](https://arxiv.org/abs/2402.01306)). That fits Sova Kit's data well: a correction marks the recorded action as bad and supplies a better one, and a failed tool result marks an action as bad. Run either one after SFT, starting from the SFT adapter.

**DPO in Forge.** `api.training_plan(category, "dpo")` trains on the pairs `api.best_of_n` writes: the conversation two of the student's tries shared, then the winner's next message (chosen) and a failed try's (rejected). `Retraining/forge_dpo.py` puts labels on the final reply of each side only, computes the reference log-probabilities once with the LoRA layers switched off (the same base weights, so no second model), and minimises `-log sigmoid(beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)))` with `beta` 0.1, 2 epochs, learning rate 5e-5 and one pair per step. A pair that does not fit the token budget is skipped whole, never cut. It needs at least 20 train pairs. The gate is the same paired drill replay as SFT, and the report adds the mean reward margin and the share of pairs where the disciple prefers the chosen reply, before and after. Two gaps: it starts from the base model, not from an SFT adapter as recommended above, and the time estimate (3 × the pairs' tokens at the SFT rate) is a guess until a first run measures it.

**RL with verifiable rewards.** GRPO drops the value model and instead compares a group of sampled answers to the same prompt ([DeepSeekMath, 2402.03300](https://arxiv.org/abs/2402.03300)). Tülu 3 applied RL with verifiable rewards (RLVR) after SFT and DPO, on tasks whose answers can be checked ([Tülu 3, 2411.15124](https://arxiv.org/abs/2411.15124)). For coding clans, the reward would be "the tests pass in a sandbox". That needs an executable environment, which Sova Kit does not have: replay never runs tools. It is the strongest method and the most expensive, so it comes last.

## 3. Choosing a base model for tool calling

| Family | Sizes | Licence | Tool calls in the template |
| --- | --- | --- | --- |
| Qwen2.5-Instruct | 0.5B, 1.5B, 3B, 7B, 14B, 32B, 72B | Apache 2.0, except 3B (Qwen Research) and 72B (Qwen licence) ([Qwen2.5 blog](https://qwenlm.github.io/blog/qwen2.5-llm/), [report 2412.15115](https://arxiv.org/abs/2412.15115)) | Tools as JSON schemas in the system turn; calls as `<tool_call>{json}</tool_call>`; results as `tool` messages |
| Qwen3 | 0.6B, 1.7B, 4B, 8B, 14B, 32B dense; 30B-A3B, 235B-A22B MoE | Apache 2.0 ([Qwen3 report 2505.09388](https://arxiv.org/abs/2505.09388)) | Hermes-style `<tool_call>` / `<tool_response>` ([Qwen docs](https://qwen.readthedocs.io/en/latest/getting_started/concepts.html)); the thinking template rewrites earlier turns |
| Llama 3.2 | 1B, 3B | Llama 3.2 Community Licence (read its use policy and user-count clause) **(check the licence text)** | JSON tool calls; template differs from Qwen's |

The pinned starting point is **Qwen2.5-1.5B-Instruct**. It is Apache 2.0, it is already pinned to a revision in `prepare.py`, its template handles tools, and it fits on one A10G with room for 4k-token training examples. The next step up is **Qwen2.5-7B-Instruct** (Apache 2.0) with QLoRA, or **Qwen3-4B/8B** (Apache 2.0). Avoid Qwen2.5-3B unless its research licence fits your use.

**Templates matter.** Forge learns each assistant turn as exactly the text its message adds after the generation prompt, end marker included. It refuses examples where the template re-renders earlier turns, because the learned spans would no longer line up with what the model generates. Qwen3's thinking template, which strips reasoning from earlier turns, is the usual cause. The worker counts these as `examples_skipped_by_template`. Serve the disciple with the same template it was trained with.

## 4. Selecting and cleaning the data

Forge applies these steps, in this order:

1. **One clan's train kata only.** Clan membership comes from `taxonomy.json` (Roost), with the kata's own `category` field as the fallback.
2. **Finished only** (`finished_only=True`, recommended). Keep kata whose last step is a reply with text and no error. This is the same `finished` signal Roost uses. Unfinished sessions often end with the sensei stuck or interrupted.
3. **Learnable turns only.** Learn an assistant turn only if it comes after a user request and every tool call it made got a result. A call left unanswered stays out, so the disciple never learns an action without its call.
4. **Dedupe by decision.** Each assistant turn has a digest of the whole conversation so far plus the action, ignoring ids, case and spacing. A repeated decision is learned once. This catches copied sessions and forks that replay their parent's history. Exact and prefix duplicates are the cheap part of what dedup research recommends; near-duplicates (MinHash) are the next step ([Deduplicating Training Data, 2107.06499](https://arxiv.org/abs/2107.06499)).
5. **Context budget** (`max_tokens`, default 4096, estimated as characters ÷ 3.5 plus the tool list). Over budget, the example is cut after the last assistant turn that fits. If not even the first turn fits, the kata is set aside. The worker checks again with the real tokenizer.
6. **Tool schemas** are inferred from argument shapes, the same way Shuriken does it. The manifest lists tools that appear in the drills but never in the train kata. A disciple cannot learn a tool it has never seen called.
7. **Redaction.** Import already redacts. Forge scrubs secrets once more (keys, `password=`, emails) without touching whitespace, because code layout is part of the evidence.
8. **Validation split by session group.** About 10% of whole groups are held back for validation loss. Tune on these, never on the drills.

The manifest records the digest of every source kata (used or set aside, and why), the digests of the source files, the token estimates and the drills the dataset was checked against.

## 5. Leakage into the sealed kata and drills

The drills decide whether a disciple earns its belt, so it must never see them. Forge refuses and writes nothing if any train kata of the clan:

- shares a trajectory or **session** with the sealed holdout or a drill,
- shares an **opening request** with one (compared ignoring case and spacing), or
- contains a **decision point** (conversation so far plus action) found anywhere in the sealed holdout or the clan's drills.

The trajectory split already enforces the first two. Forge checks again because the files can drift apart, for example when `build_trajectories` is re-run with another seed but the old drills are kept. `training_plan` and `prepare.py --forge` refuse a dataset whose drills were rebuilt after it was checked.

What Forge cannot catch:

- **Near-duplicate tasks** worded differently.
- **The same repository** worked on in both splits. This is shared domain, which is usually fine, but it flatters scores.
- **Pretraining contamination** of the base model.
- **Adaptive overfitting**: every time you look at the drill score and change something, the drills leak a little. Use the validation split for tuning, and treat the drill gate as one look per candidate. If you have iterated many times, re-split with a new seed before you trust a final number.

## 6. The eval gate

A disciple has to clear these gates, in order:

1. **Paired replay on the clan's shuriken drills, inside the training job** (`forge_sft.py`). Every drill is replayed greedily with the adapter off (the same base weights) and with it on. Both outputs are scored against the sensei's recorded action by Shuriken's scorer. The gate passes only when the low end of the 95% bootstrap range of the per-case gain is above zero, over at least 10 drills. Drills too long for the replay context (16k tokens) are left out for both sides and counted. The report lists repaired and regressed drills, latency and output tokens.
2. **Duel against the sensei under the belt.** Serve the adapter (for example vLLM with LoRA enabled), then run `api.compare_models(["vllm:..."], reference="...", remote=True)`. Under the belt rules, the student's low-end score must clear the belt, it must come within `max_gap` of the sensei, it must not cost more, and it needs at least 30 drills.
3. **Regression set.** Re-run the disciple on other clans' drills, and on its validation split, to see what it forgot. LoRA forgets less, but not nothing.
4. **Whole-task testing.** Next-action matching is lexical and checks one step at a time. Before routing real work, watch the clan (`api.start_relay(watch=True)`) and read the route log (`api.route_log()`). A sandboxed whole-task replay, where the disciple actually runs tools to the end, is the missing piece. It is also what RLVR would need.
5. **Cost and latency.** Self-hosting cost per drill (instance hours ÷ drills per hour) against the sensei's recorded cost. Report p50 and p95 latency per drill from the serving setup, not from the training job.

## 7. Cost on SageMaker

These are the reference runner's numbers. On your own GPU or another provider, the same estimate of hours applies to that machine's rate.

**Prices.** On-demand SageMaker Training rates in us-east-1, from the [AWS Price List](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonSageMaker/current/us-east-1/index.csv) published 9 December 2026 (see also [SageMaker AI pricing](https://aws.amazon.com/sagemaker-ai/pricing/)):

| Instance | GPU | $/hour |
| --- | --- | --- |
| ml.g6.xlarge | 1 × L4, 24 GB | 1.127 |
| ml.g5.xlarge | 1 × A10G, 24 GB | 1.408 |
| ml.g5.2xlarge | 1 × A10G, 24 GB | 1.515 |
| ml.g6e.xlarge | 1 × L40S, 48 GB | 2.61 |
| ml.g5.12xlarge | 4 × A10G | 7.09 |
| ml.p4d.24xlarge | 8 × A100 40 GB | 25.25 |
| ml.p5.48xlarge | 8 × H100 | 63.30 |

**Planning assumptions** (all uncertain; `api.training_plan` returns them):

- 2,500 training tokens per second for a rank-8 LoRA on a 1.5B model in bf16 on one A10G.
- 30 tokens per second for unbatched greedy decoding.
- 10 minutes of setup.
- 2 epochs.
- Two replays of each drill, at up to 256 new tokens each.
- Duration cap: 1.5 × the estimate, rounded up to a quarter hour, between 45 minutes and 4 hours.

**Example.** 150 kata × 3,000 tokens = 450k tokens. Two epochs take about 6 minutes. Replaying 60 drills twice takes about 17 minutes. Total is about 33 minutes, capped at 60 minutes, for about $0.77 expected and $1.41 at the cap.

| Option | Instance | Rough time | Rough cost |
| --- | --- | --- | --- |
| SFT LoRA, 1.5B (`sft`) | ml.g5.xlarge | 30–60 min | $0.70–1.40 |
| Deep Dream, 1.5B (existing) | ml.g5.xlarge | ≤ 45 min cap | ≤ $1.06 |
| DPO/KTO LoRA, 1.5B after SFT | ml.g5.xlarge | ~2 × SFT **(uncertain)** | $1.50–3 |
| SFT QLoRA, 7B | ml.g5.xlarge or ml.g6e.xlarge | 2–4 h **(uncertain)** | $3–11 |
| GKD distillation, 7B sensei → 1.5B | ml.g6e.xlarge | ~4 × SFT **(guess)** | $3–8 |
| GRPO/RLVR, 1.5B, sandboxed tasks | ml.g6e.xlarge to ml.g5.12xlarge | 5–20 h **(very uncertain)** | $15–150, plus sandbox compute |
| Full fine-tune, 7B | ml.p4d.24xlarge | 1–3 h | $25–75 |

Every launch needs your approval of the exact command, instance, duration cap and cost (the ask-before-compute rule in `SwitchUp/LoRA-Route/README.md`). Forge only prints plans.

## 8. Recommended first experiment

**SFT a rank-8 LoRA on the pinned Qwen2.5-1.5B-Instruct for your largest clan with at least 100 finished train kata, on one ml.g5.xlarge with a cap of 60 minutes or less (about $1.41 at most). The worker's own check passes if the paired score gain's low end is above zero; the round is kept or discarded by `api.round_results` (McNemar, pass-rate gain, regression set; see [training-spec.md](training-spec.md)). Then compare it with the reference model (`api.compare_models`, `api.run_whole_tasks`).**

```sh
python3 -c 'from switchit import api; api.build_dataset("CLAN", finished_only=True, max_tokens=4096)'
python3 -c 'from switchit import api; print(api.training_plan("CLAN", "sft", runner="sagemaker"))'
                                         # spec-sft.json, plus the command, instance, cap and cost; launches nothing
python3 SwitchUp/LoRA-Route/prepare.py --forge <forge>/spec-sft.json --job-name forge-sft-... \
  --bucket "$SAGEMAKER_BUCKET" --prefix "$SAGEMAKER_PREFIX" --role-arn "$SAGEMAKER_ROLE_ARN" --profile "$AWS_PROFILE"
# review payload/, approve, then: bash <kit-data>/runs/sagemaker/<job>/launch.sh
# or: train spec-sft.json on your own GPU, serve it, then api.evaluate_round(round_id, "NAME", remote=True)
```

Even if the adapter does not pass, the run tells you four things: how the base model scores on the clan (the adapter-off side of the paired replay), whether SFT moves the score, what the real throughput is, and what it really cost. Feed those back into the planning assumptions above.

## 9. Staged plan

1. **Stage 0, local, free.** Build the dataset, read the manifest (set-aside reasons, tools only in drills, token sizes) and the plan. Check bundle staging with `prepare.py --forge` into a temporary `SOVA_KIT_DATA_DIR`.
2. **Stage 1, SFT 1.5B.** One approved run, as in section 8. Decide using the gate report and a duel.
3. **Stage 2, scale the base.** If stage 1 improves but does not reach the belt, try Qwen2.5-7B or Qwen3-8B with QLoRA, more kata, or `max_tokens=8192`. Keep the drills fixed so the comparison stays paired.
4. **Stage 3, learn from corrections.** Add KTO (single good/bad labels from corrections and failed tool results) or DPO (correction pairs), starting from the stage 1 or 2 adapter.
5. **Stage 4, on-policy.** Connect Deep Dream or GKD to clan kata, so the disciple learns from its own mistakes against a teacher.
6. **Stage 5, verifiable rewards.** Once a sandbox can replay whole tasks and check them (tests pass, state matches), run GRPO/RLVR on the clan's tasks.

Promote with `api.promote_route` only after that comparison passes an approved bar (`api.approve_bar`). Watch in shadow first.

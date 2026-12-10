# Grading: how Sova Kit tests its own trajectories, clans and retraining

Written in plain language. Each section says what is checked, how, and whether it can run offline today. `api.grade_job_types` and `api.retrain_gate` (code in [grading.py](../switchit/grading.py), tests in [test_grading.py](../tests/test_grading.py)) automates what is marked **offline, automated**.

The rule behind all of it: a test needs an answer key that was fixed before the thing under test ran. For trajectories and clans the key is a planted corpus whose kinds of work are known. For retraining it is a frozen held-out suite. On real data there is no key, so only structure, stability and agreement are measured, and only counts and scores are printed, never content.

## 1. Trajectory building

A trajectory is one trace's calls turned into ordered steps. What must be true:

| Check | How | Status |
| --- | --- | --- |
| Order: steps follow call order whatever order the calls arrived in | Planted corpus delivered shuffled, reversed and sorted by id must give the same steps as the key | offline, automated |
| Tool call/result pairing: each result answers a call made earlier in that trajectory; no call left unanswered, no orphan result | Planted key lists the call ids; `check_trajectories` counts orphans and unanswered calls on any store | offline, automated (also on real data, counts only) |
| No repeats: a proxy that resends the whole history adds each step once | Existing tests in `test_trajectories.py`; `repeated_steps` count in grading | offline, automated |
| Timestamps never go backwards inside a trajectory | `out_of_order` count | offline, automated |
| Counts (`steps`, `tool_calls`, `tool_results`) agree with the steps | `count_mismatch` count | offline, automated |
| Session boundaries: a trace keeps its own session id; two sessions are never merged | Planted key (`wrong_session`) | offline, automated |
| Forks and copies: a fork shares its root's session but is its own trajectory with its own steps; a copied session is dropped at import, not double counted | Fork check in the planted corpus; copy dropping is covered by `test_trajectories.py` | offline, automated |
| Every agent format is read faithfully | Importer fixtures per agent | offline, automated for the shapes in `tests/fixtures`; **needs real sessions** for formats and agent versions not yet seen |

## 2. The split (train and sealed holdout)

The holdout is sealed: nothing in it may be learned from or tuned on.

| Check | How | Status |
| --- | --- | --- |
| No session on both sides | `split_leaks`: sessions seen on both sides must be 0 | offline, automated |
| No split group on both sides (groups join forks and same-opening sessions) | same | offline, automated |
| No identical opening request on both sides (case and spacing ignored) | same | offline, automated |
| No near-duplicate on both sides | Opening requests sharing at least 80% of their words, or one being the other plus a word at the end, join one split group; `check_separation` refuses a split that has one on both sides, and `split_leaks` counts them with the same function | offline, automated; limits below |
| Stratification: every clan gives holdout about its share, and none is empty when it has two or more groups | Existing tests in `test_roost.py` and `test_trajectories.py` | offline, automated |
| Stable: same seed and data, same split; other seed, other split | Existing tests | offline, automated |
| Holdout big enough to mean something | Report warns under 30 held-back trajectories | offline, automated |

### Near-duplicate retries

**What leaked.** The split used to join sessions only when their opening request was identical once case and spacing were ignored. A retry worded a little differently (an added "Thanks.") was not joined and could land on the other side, so the model could be trained on a task and then graded on the same task. Grading counted it but the split did not stop it. On the planted corpus at 30 sessions per kind, seeds 0 to 11 (the `api.grade_job_types(planted=True)` split), near-duplicate retries crossed the split in 11 of the 12 runs (an earlier, looser count over mixed seeds and sizes said 10 of 12). Exact retries never crossed.

**The rule now.** Sessions join one group when they share a session, when their opening requests are identical (case and spacing ignored), or when their opening requests are near duplicates. Two openings are near duplicates when they share at least 80% of their words (`NEAR_DUPLICATE = 0.8`: words in both divided by words in either), or when one is the other with one word added at the end (`NEAR_TAIL_WORDS = 1`; "Fix flaky parser" and "Fix flaky parser. Thanks." share only 3 of 4 words). The words are read the way Roost reads them: tagged blocks such as `<environment_context>` and `<user_instructions>` are removed first, only the first 4000 characters count, and the same word splitter is used. The detector lives in `trajectories.py`; the split, `check_separation` and grading's `split_leaks` all call it, so the split cannot produce what grading would flag. It reads only the opening request, so it works on step-less summaries too. Its answer does not depend on input order. Re-measured: 0 of 12 runs have a near-duplicate pair across the split, and every planted near retry over 84 corpora (seeds 0 to 11, seven sizes from 6 to 30 sessions per kind) shares a group with its first try. `summary.json` now reports `near_duplicates`: how many pairs were found, how many groups the rule joined, and the size of the largest group.

**Limits.**
- Single linkage: if A is near B and B is near C, all three join even when A and C are not alike. A long chain can make one big group. Nothing is capped. `largest_group` in the summary shows it. If only one group is left, nothing can be held out.
- Short requests are ignored. Openings under 3 words ("continue", "go on") never join anything. Numbers are not words, so openings that differ only in a number ("issue #12" and "issue #40") count as the same ask.
- Short requests with a tail. A 3-word request plus one word overlaps 3 of 4 words (0.75), under 0.8; on the planted corpus that is 4 of 337 planted near retries over the 84 corpora, and one of them (12 per kind, seed 3) used to land on the other side of its first try. The tail rule joins these. It counts only a word added at the end: a word put in the middle ("fix flaky parser" and "fix flaky lexer parser") does not join, or one short generic opening would join every longer ask holding its words. A retry that adds a word in front, or two words at the end, of a 3-word request is still missed.
- Context blocks. Codex can put its `<environment_context>` (folder, approval and sandbox settings, shell) in the first user message. Read as words, two sessions in different folders differ by about one word, so every Codex session would chain into one group and nothing could be held out. The block is removed before comparing. If the first user message is only context blocks, it has no words and joins nothing by this rule; a retry asked in the next message is not seen. The exact-request rule still compares the whole message, blocks included, so sessions in one folder that open with only the same block do share a group.
- Candidate cap. Candidates come from each opening's 3 rarest words, and at most 300 openings are taken per word. Very common openings beyond that, or very long openings that share none of their rare words, can be missed. The cap is deterministic.

**Existing stores.** The split changes: groups merge, so some trajectories move between train and holdout (`trajectories_version` is now 2). Re-run `api.build_trajectories`, then `api.make_tests`, then `api.build_dataset`, with the same seed, so the drills and datasets come from the new split. Do not mix files from the old split with files from the new one.

## 3. Clans (Roost)

Planted corpus (`planted_corpus`, deterministic by seed): five kinds of coding work (tests, docs, deploy, frontend, data), each with its own words, its own mix of actions and its own file types, with deliberate overlap (python in tests and data, shell in most). It adds noise (10% of words and file types borrowed from another kind), vague requests (5% use only generic words), retries (half exact repeats in other case and spacing, half with a changed ending), forks (same session, new trace), two agents with different tool names, and calls that arrive shuffled.

| Check | How | Status |
| --- | --- | --- |
| Recovery of the planted kinds | Purity, NMI and ARI of the clans against the planted kinds; per kind: how many clans it was spread over and the best clan's precision and recall | offline, automated |
| Stability over seeds | Same data, several seeds; mean and minimum ARI between each pair of groupings | offline, automated (works on real data) |
| Stability over resamples | Random 80% of the trajectories; ARI against the grouping of all of them on the shared ones | offline, automated (works on real data) |
| Sensitivity to k | Force 2 to 10 clans with Roost's own k-means and compare with the number Roost chose | offline, automated (planted only, needs the key) |
| Naming | Does a clan's automatic name use a word or file type its kind was planted with | offline, automated (planted only) |
| Classifier accuracy and unsure rate | Taxonomy built on the train side only; held-back trajectories sorted twice, with the whole session and with the first request only (what a router sees before any tool runs). Each train clan takes the label most of its members have. An unsure answer counts as a miss in `accuracy`; `answered_accuracy` leaves unsure ones out | offline, automated |
| Drift | Planted: a later corpus where docs loses part of its vocabulary and a sixth kind appears; the unsure rate on familiar versus new work. Real data: the newest 20% (by timestamp) sorted with a taxonomy of the older 80% | offline, automated |
| Do the clans mean something to a person | Review names and sampled members, rename, merge | **not automated**: needs a human on real data |
| Do the clans separate cost and outcome | Spread of cost and outcome between clans is larger than within (`roost.profile`) | **not automated**; needs real data |
| Do clans stay put as new work arrives, month on month | Keep each month's taxonomy and compare member overlap, as `keep_names` does | **not automated**; needs months of real data |

Reading the numbers. Purity alone rewards many small clans, so read it beside NMI and ARI. When there is no answer key (real data), the clans of all the data stand in as labels for the classifier check, which then measures agreement, not truth.

**Known fragility: k near a tie.** When two kinds of work are close, Roost's choice of k can flip on tiny float differences (Python 3.12 made `sum()` of floats more exact, so 3.10 and 3.12+ can disagree on the same data). The usual result is two kinds merged into one clan. The classifier, built from the train side only, then scores lower for that seed and refuses new work less often. The tests therefore ask most seeds to meet the bar and every seed to clear a lower floor, and `api.grade_job_types` reports per-seed numbers so a merge shows up.

## 4. Retraining

Retraining (a LoRA adapter; see `SwitchUp/LoRA-Route/README.md`, worker in `SwitchUp/Retraining/worker.py`) is graded by comparing the adapter with the base model on the same cases. The method, and what `api.retrain_gate` checks from two results files:

| Rule | Why | Status |
| --- | --- | --- |
| Frozen held-out suite, fixed (and its digest recorded) before training starts | Otherwise cases can be picked, or training can drift toward them | method; digests are checked, the freezing time is **not automated** |
| Paired: base and adapter run on identical starting states, same instructions, same fixtures | Removes case difficulty from the comparison | method in the worker's paired replay; `retrain` requires the same case ids in both files |
| Every case answered by both | A crash is not a pass or a fail | automated (`every_case_answered`) |
| Regression set: old behaviour that already worked, marked `suite: regression`, must not break | Retraining can repair one thing and break another | automated (`regression_set_holds`; having none fails the gate). With `api.round_results(round_id, replay=...)` the set is the drills the base passed; when the base passed none, no drill can regress, so `regression_set_present` is marked not applicable (the report says so, and that behaviour outside the drills is not covered) and the other checks decide |
| Minimum sample size: 30 paired cases by default | Under that, one case swings the result | automated (`enough_cases`) |
| Exact McNemar test on the discordant pairs (repaired against regressed), two-sided, alpha 0.05 | The right test for paired pass/fail | automated |
| Paired bootstrap interval (5000 resamples, fixed seed) of the pass-rate difference; also of the score difference when every case has a score | Size of the gain, not only whether there is one | automated |
| Train/eval leakage: digests of the training data (case text, case and spacing ignored) must not include any evaluation case | A model that saw the test proves nothing | automated with `train_digests`; it fails if asked and the candidate file has no digests. The worker's `replay.json` has none, so `api.round_results(replay=...)` gives each drill the `grading.digest` of its opening request, from the drills named in the round's manifest (refused up front if they are gone or changed); give training digests the same way |
| Cost and latency: candidate over base, optional limits | A cheaper model must be cheaper; a slower one must say so | automated when `cost_usd` and `latency_ms` are in the files and limits are given |
| Real training and replay | Model loading, the adapter actually serving | **needs GPUs** (one SageMaker `ml.g5.xlarge`); not run here |

**What a pass is.** Mode `improve` (default): more cases repaired than regressed, McNemar p at most 0.05, the low end of the 95% interval above zero, nothing regressed in the regression suite, at least 30 paired cases, the same cases in both files, no leakage, and any cost and latency limits met. Mode `noninferior` (a smaller or cheaper candidate that should be as good): the low end of the interval stays above minus a margin (0.05 by default), other rules the same. The exit code is 1 on a fail, with the reasons printed. At 50 to 60 cases the interval is wide: with a margin of 0.05 only a candidate that changed almost nothing passes, so choose the margin and the sample size together.

Results files: a JSON list of per-case records, an object with `cases` or `results`, an object of id to record, or JSON lines. A record has `case_id` (or `id`) and `passed`, or `verdict`/`outcome` of pass or fail, or a `score` (a pass at `pass_threshold`, 0.5 by default); optional `suite`, `digest`, `cost_usd`, `latency_ms`.

## Running it

```python
from switchit import api

api.grade_job_types(planted=True)       # planted corpus: recovery, stability, split, classifier, drift
api.grade_job_types()                   # your store (state_dir=): counts and scores only
api.retrain_gate("base.json", "adapter.json", train_digests="d.json", mode="noninferior")
```

Measured on the planted corpus (30 sessions per kind, about 190 traces): purity at least 0.989, NMI at least 0.968, ARI at least 0.971 over seeds 0 to 2. At 16 sessions per kind Roost sometimes merged two kinds into one clan (purity about 0.8 in three of six seeds): with about 100 trajectories, expect that. A new kind of work was refused ("unsure") in about a quarter to three quarters of cases, not always, so the unsure rate is a drift hint, not a detector.

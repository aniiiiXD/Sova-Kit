"""Collect a live Cache Handoff job and summarize it. Launches nothing.

Downloads results to reports/<job>/raw/ (ignored by git) and writes the small
summary.json and RESULTS.md that are committed.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PROFILE, REGION = "passkarwado", "us-east-1"
ARMS = ("cold", "handoff", "apc", "source_plain", "source_export", "handoff_fresh")


def aws(*args):
    return subprocess.run(["aws", "--profile", PROFILE, "--region", REGION, *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * q
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"n": len(values), "median": round(quantile(values, 0.5), 2), "p90": round(quantile(values, 0.9), 2),
            "min": round(min(values), 2), "max": round(max(values), 2), "mean": round(statistics.fmean(values), 2)}


def divergence(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return None if len(left) == len(right) else min(len(left), len(right))


def compare(candidate, reference):
    index = divergence(candidate["token_ids"], reference["token_ids"])
    margin = None
    if index is not None and index < len(reference.get("margins") or []):
        margin = reference["margins"][index]
    return {"identical": index is None, "first_divergence": index,
            "reference_top2_margin_at_divergence": margin}


def summarize(raw):
    attempts = sorted(path for path in raw.glob("attempt-*") if path.is_dir())
    if not attempts:
        raise SystemExit("No attempt directory in the results")
    attempt = attempts[-1]
    rows = []
    for path in sorted(attempt.glob("traces-*.jsonl")):
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    phases = {path.stem.removeprefix("phase-"): json.loads(path.read_text())
              for path in attempt.glob("phase-*.json")}
    timed = [row for row in rows if not row.get("warmup") and row["arm"] in ARMS]
    by = defaultdict(list)
    for row in timed:
        by[(row["phase"], row["length"], row["arm"])].append(row)

    speed = {}
    for (phase, length, arm), items in sorted(by.items()):
        statuses = defaultdict(int)
        for item in items:
            statuses[(item.get("sova") or {}).get("status", "none")] += 1
        speed.setdefault(phase, {}).setdefault(str(length), {})[arm] = {
            "ttft_ms": stats([item["ttft_ms"] for item in items]),
            "total_ms": stats([item["total_ms"] for item in items]),
            "sova_status": dict(statuses),
            "cached_tokens": stats([item.get("cached_tokens") for item in items]),
        }

    # Per-rep paired comparisons and output identity.
    paired, identity = {}, {}
    index = {(row["phase"], row["length"], row["arm"], row["rep"]): row for row in timed}
    for phase in sorted({row["phase"] for row in timed}):
        for length in sorted({row["length"] for row in timed if row["phase"] == phase}):
            reps = sorted({row["rep"] for row in timed if row["phase"] == phase and row["length"] == length})
            diffs = defaultdict(list)
            checks = defaultdict(list)
            for rep in reps:
                get = lambda arm: index.get((phase, length, arm, rep))  # noqa: E731
                cold, handoff, apc = get("cold"), get("handoff"), get("apc")
                export, fresh = get("source_export"), get("handoff_fresh")
                if cold and handoff:
                    diffs["handoff_minus_cold_ttft"].append(handoff["ttft_ms"] - cold["ttft_ms"])
                    diffs["cold_over_handoff_ttft"].append(cold["ttft_ms"] / handoff["ttft_ms"])
                    checks["handoff_vs_cold"].append(compare(handoff, cold))
                if apc and handoff:
                    diffs["handoff_minus_apc_ttft"].append(handoff["ttft_ms"] - apc["ttft_ms"])
                if apc and cold:
                    checks["apc_vs_cold"].append(compare(apc, cold))
                if export and fresh:
                    checks["handoff_fresh_vs_source_export"].append(compare(fresh, export))
            paired.setdefault(phase, {})[str(length)] = {name: stats(values) for name, values in diffs.items()}
            identity.setdefault(phase, {})[str(length)] = {
                name: {"pairs": len(items), "identical": sum(item["identical"] for item in items),
                       "divergences": [item for item in items if not item["identical"]]}
                for name, items in checks.items()}

    # Cold output must reproduce across server restarts (phases).
    cross = {}
    phase_names = sorted({row["phase"] for row in timed})
    if len(phase_names) > 1:
        first, second = phase_names[:2]
        for length in sorted({row["length"] for row in timed}):
            items = [compare(index[(second, length, "cold", rep)], index[(first, length, "cold", rep)])
                     for rep in sorted({row["rep"] for row in timed})
                     if (first, length, "cold", rep) in index and (second, length, "cold", rep) in index]
            cross[str(length)] = {"pairs": len(items), "identical": sum(item["identical"] for item in items),
                                  "divergences": [item for item in items if not item["identical"]]}

    transfers = {}
    for phase, result in phases.items():
        for side in ("source_log", "receiver_log"):
            log = result.get(side) or {}
            groups = defaultdict(list)
            for item in log.get("transfers", []):
                kind = "warm" if item["handoff_id"].startswith("warm") else (
                    "fresh" if item["handoff_id"].startswith("fresh") else "check")
                groups[f"{item['op']}_{item['tokens']}_{kind}"].append(item["ms"])
            transfers.setdefault(phase, {})[side] = {
                "ms": {name: stats(values) for name, values in sorted(groups.items())},
                "failures": log.get("failures"), "misses_logged": log.get("misses_logged")}

    checks = {phase: result.get("checks") for phase, result in phases.items()}
    meta = {phase: {k: result.get(k) for k in ("ok", "error", "source_startup_s", "receiver_startup_s",
                                                "corpus_tokens")} for phase, result in phases.items()}
    environment = json.loads((attempt / "environment.json").read_text())
    return {"attempt": attempt.name, "environment": {k: environment.get(k) for k in
                                                     ("nvidia_smi", "packages", "cpu_count", "cuda_compat",
                                                      "instance", "config")},
            "phases": meta, "speed": speed, "paired": paired, "output_identity": identity,
            "cold_across_restarts": cross, "fallback_checks": checks, "transfer_logs": transfers}


def markdown(job, summary, billing):
    lines = [f"# Live Cache Handoff run {job}", ""]
    env = summary["environment"]
    lines += [f"- Instance: {env.get('instance')}; GPU: {env.get('nvidia_smi', '').splitlines()[-1]}",
              f"- Packages: {json.dumps(env.get('packages'))}",
              f"- Billing: {json.dumps(billing)}", ""]
    for phase, lengths in summary["speed"].items():
        lines += [f"## Phase `{phase}`", "", "| Prefix | Arm | n | TTFT median ms | TTFT p90 ms | Total median ms "
                  "| Total p90 ms | SOVA status |", "|---|---|---|---|---|---|---|---|"]
        for length, arms in lengths.items():
            for arm in ARMS:
                if arm in arms:
                    item = arms[arm]
                    lines.append(f"| {length} | {arm} | {item['ttft_ms']['n']} | {item['ttft_ms']['median']} | "
                                 f"{item['ttft_ms']['p90']} | {item['total_ms']['median']} | "
                                 f"{item['total_ms']['p90']} | {json.dumps(item['sova_status'])} |")
        lines += ["", "Paired per rep:", ""]
        for length, values in summary["paired"].get(phase, {}).items():
            for name, item in values.items():
                if item:
                    lines.append(f"- {length}: {name} median {item['median']}, p90 {item['p90']}")
        lines += ["", "Output identity (64 greedy tokens):", ""]
        for length, values in summary["output_identity"].get(phase, {}).items():
            for name, item in values.items():
                lines.append(f"- {length}: {name} {item['identical']}/{item['pairs']} identical")
        lines.append("")
    if summary["cold_across_restarts"]:
        lines += ["Cold output across server restarts:", ""]
        for length, item in summary["cold_across_restarts"].items():
            lines.append(f"- {length}: {item['identical']}/{item['pairs']} identical")
        lines.append("")
    lines += ["## Fallback checks", ""]
    for phase, lengths in (summary["fallback_checks"] or {}).items():
        for length, cases in (lengths or {}).items():
            for case in cases:
                lines.append(f"- {phase} {length} {case['case']}: sova={json.dumps(case.get('sova'))} "
                             f"passed={case.get('passed')} matches_cold={case.get('matches_cold')}")
    lines += ["", "## Connector transfer times (from server logs, CUDA-synchronized)", ""]
    for phase, sides in summary["transfer_logs"].items():
        for side, item in sides.items():
            for name, value in item["ms"].items():
                if value:
                    lines.append(f"- {phase} {side} {name}: median {value['median']} ms, p90 {value['p90']} ms "
                                 f"(n={value['n']})")
            lines.append(f"- {phase} {side}: failures={item['failures']} misses_logged={item['misses_logged']}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    report = ROOT / "reports" / args.job
    raw = report / "raw"
    receipt = json.loads((report / "submission.json").read_text())
    if not args.skip_download:
        aws("s3", "sync", receipt["s3_prefix"] + "results/", str(raw), "--only-show-errors")
    state = json.loads(aws("sagemaker", "describe-training-job", "--training-job-name", args.job))
    billing = {"status": state["TrainingJobStatus"], "secondary": state.get("SecondaryStatus"),
               "billable_seconds": state.get("BillableTimeInSeconds"),
               "training_seconds": state.get("TrainingTimeInSeconds"),
               "failure": state.get("FailureReason")}
    summary = summarize(raw)
    summary.update(job=args.job, billing=billing, s3_prefix=receipt["s3_prefix"])
    (report / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (report / "RESULTS.md").write_text(markdown(args.job, summary, billing))
    print((report / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()

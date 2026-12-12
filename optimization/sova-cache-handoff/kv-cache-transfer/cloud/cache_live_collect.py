"""Collect a live Cache Handoff job and summarize it. Launches nothing.

Downloads results to reports/<job>/raw/ (ignored by git) and writes the small
summary.json and RESULTS.md that are committed.
"""
import argparse
from collections import defaultdict
import json
import os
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


def tps(row):
    """Decode tokens per second after the first token: (tokens - 1) / (total - TTFT)."""
    tokens = len(row.get("token_ids") or [])
    decode_ms = row.get("total_ms", 0) - row.get("ttft_ms", 0)
    return (tokens - 1) / (decode_ms / 1000) if tokens > 1 and decode_ms > 0 else None


def accuracy_summary(rows):
    """Strict-letter QuALITY accuracy, cold vs handoff, on the same questions."""
    by = defaultdict(dict)
    for row in rows:
        if row.get("arm") in ("acc_cold", "acc_handoff"):
            by[row["question_id"]][row["arm"]] = row
    pairs = [arms for arms in by.values() if len(arms) == 2]
    if not pairs:
        return None
    n = len(pairs)
    cold = sum(arms["acc_cold"]["correct"] for arms in pairs)
    hand = sum(arms["acc_handoff"]["correct"] for arms in pairs)
    hits = sum((arms["acc_handoff"].get("sova") or {}).get("status") == "hit" for arms in pairs)
    return {"questions": n, "cold_correct": cold, "handoff_correct": hand,
            "cold_accuracy_pct": round(100 * cold / n, 1), "handoff_accuracy_pct": round(100 * hand / n, 1),
            "handoff_hits": hits,
            "identical_answers": sum(arms["acc_handoff"]["same_as_cold"] for arms in pairs),
            "cold_only_correct": sum(arms["acc_cold"]["correct"] and not arms["acc_handoff"]["correct"]
                                     for arms in pairs),
            "handoff_only_correct": sum(arms["acc_handoff"]["correct"] and not arms["acc_cold"]["correct"]
                                        for arms in pairs),
            "cold_format_valid": sum(arms["acc_cold"]["format_valid"] for arms in pairs),
            "handoff_format_valid": sum(arms["acc_handoff"]["format_valid"] for arms in pairs),
            "prefix_tokens_median": quantile([arms["acc_handoff"]["prefix_tokens"] for arms in pairs], 0.5),
            "cold_ttft_ms": stats([arms["acc_cold"]["ttft_ms"] for arms in pairs]),
            "handoff_ttft_ms": stats([arms["acc_handoff"]["ttft_ms"] for arms in pairs]),
            "skipped": sum(row.get("arm") == "acc_skipped" for row in rows)}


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


def best_units(attempts):
    """The most complete copy of each (phase, context) unit across attempts."""
    best = {}
    for attempt in attempts:
        for path in sorted((attempt / "units").glob("*.json")):
            unit = json.loads(path.read_text())
            rank = (unit.get("complete", False), unit.get("timed_done", 0), unit.get("checks") is not None,
                    unit.get("updated", 0))
            if unit["name"] not in best or rank > best[unit["name"]][0]:
                best[unit["name"]] = (rank, unit)
    units = [unit for _, unit in best.values()]
    fingerprints = {unit.get("fingerprint") for unit in units}
    if len(fingerprints) > 1:
        raise SystemExit(f"Units from different runs in one result folder: {sorted(fingerprints)}")
    return sorted(units, key=lambda unit: (unit["phase"], unit["length"]))


def merge_attempts(attempts):
    """Rows and per-phase results merged from every attempt-* folder.

    Restart-safe runs store one file per (phase, context) unit. Older runs
    only have traces and phase files, which are read from the last attempt.
    """
    phase_files = defaultdict(list)
    for attempt in attempts:
        for path in sorted(attempt.glob("phase-*.json")):
            phase_files[path.stem.removeprefix("phase-")].append(json.loads(path.read_text()))
    units = best_units(attempts)
    if not units:
        attempt = attempts[-1]
        rows = []
        for path in sorted(attempt.glob("traces-*.jsonl")):
            rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
        phases = {path.stem.removeprefix("phase-"): json.loads(path.read_text())
                  for path in attempt.glob("phase-*.json")}
        return rows, phases
    rows, phases = [], {}
    for unit in units:
        phase, length = unit["phase"], str(unit["length"])
        rows.extend(unit["rows"])
        if unit.get("kind") == "accuracy":
            continue
        files = phase_files.get(phase, [])
        latest = files[-1] if files else {}
        merged = phases.setdefault(phase, {
            "ok": True, "transfer": latest.get("transfer"), "eager": latest.get("eager"),
            "notes": [note for item in files for note in item.get("notes", [])],
            "error": "; ".join(item["error"] for item in files if item.get("error")) or None,
            "corpus_tokens": latest.get("corpus_tokens"), "max_model_len": {}, "prefix_tokens": [],
            "timed_reps": {}, "artifact_bytes": {}, "checks": {}, "microbench": {}, "attempts": {},
            "source_startup_s": latest.get("source_startup_s"),
            "receiver_startup_s": latest.get("receiver_startup_s"),
            "exporter_startup_s": latest.get("exporter_startup_s")})
        merged["ok"] = merged["ok"] and unit.get("complete", False)
        merged["prefix_tokens"].append(unit["length"])
        merged["max_model_len"][length] = unit.get("max_model_len")
        merged["timed_reps"][length] = unit.get("timed_done", 0)
        merged["artifact_bytes"][length] = unit.get("artifact_bytes")
        merged["attempts"][length] = unit.get("attempts", [])
        if unit.get("checks") is not None:
            merged["checks"][length] = unit["checks"]
        merged["microbench"].update(unit.get("microbench") or {})
        for logs in (unit.get("logs") or {}).values():
            for side, log in logs.items():
                target = merged.setdefault(side, {"transfers": [], "failures": 0, "misses_logged": 0})
                target["transfers"].extend(log.get("transfers", []))
                target["failures"] += log.get("failures") or 0
                target["misses_logged"] += log.get("misses_logged") or 0
    return rows, phases


def summarize(raw):
    attempts = sorted(path for path in raw.glob("attempt-*") if path.is_dir())
    if not attempts:
        raise SystemExit("No attempt directory in the results")
    attempt = [path for path in attempts if (path / "environment.json").exists()][-1]
    rows, phases = merge_attempts(attempts)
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
            "tps": stats([tps(item) for item in items]),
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
        sizes = result.get("artifact_bytes") or {}
        for side in ("source_log", "receiver_log", "exporter_log"):
            log = result.get(side)
            if log is None:
                continue
            groups, hashes = defaultdict(list), defaultdict(list)
            for item in log.get("transfers", []):
                kind = "warm" if item["handoff_id"].startswith("warm") else (
                    "fresh" if item["handoff_id"].startswith("fresh") else "check")
                name = f"{item['op']}_{item['tokens']}_{kind}"
                groups[name].append(item["ms"])
                if item.get("hash_ms") is not None:
                    hashes[name].append(item["hash_ms"])
            rates = {}
            for name, values in groups.items():
                size = sizes.get(name.split("_")[1])
                if size and values:
                    rates[name] = round(size / (quantile(values, 0.5) / 1000) / 1e9, 2)
            transfers.setdefault(phase, {})[side] = {
                "ms": {name: stats(values) for name, values in sorted(groups.items())},
                "hash_thread_ms": {name: stats(values) for name, values in sorted(hashes.items())},
                "median_gb_per_s": rates,
                "failures": log.get("failures"), "misses_logged": log.get("misses_logged")}

    # Headline per context: cold vs handoff, the prefix-cache comparison and total time.
    headline = {}
    for phase, lengths in speed.items():
        for length, arms in lengths.items():
            cold, handoff = arms.get("cold"), arms.get("handoff")
            if not (cold and handoff and cold["ttft_ms"] and handoff["ttft_ms"]):
                continue
            apc_rows = by.get((phase, int(length), "apc"), [])
            hits = [row["ttft_ms"] for row in apc_rows if (row.get("cached_tokens") or 0) >= int(length)]
            c, h = cold["ttft_ms"]["median"], handoff["ttft_ms"]["median"]
            ratio = (paired.get(phase, {}).get(length) or {}).get("cold_over_handoff_ttft")
            headline.setdefault(phase, {})[length] = {
                "cold_ttft_median_ms": c, "handoff_ttft_median_ms": h,
                "ttft_saved_pct": round(100 * (c - h) / c, 1), "speedup_median_ratio": round(c / h, 2),
                "speedup_paired_median": ratio and ratio["median"],
                "apc_ttft_median_ms": arms.get("apc", {}).get("ttft_ms", {}).get("median") if arms.get("apc") else None,
                "apc_hits": len(hits), "apc_requests": len(apc_rows),
                "apc_hit_ttft_median_ms": round(quantile(hits, 0.5), 2) if hits else None,
                "fresh_handoff_ttft_median_ms": (arms.get("handoff_fresh") or {}).get("ttft_ms", {}).get("median"),
                "source_export_ttft_median_ms": (arms.get("source_export") or {}).get("ttft_ms", {}).get("median"),
                "cold_ttft_p90_ms": cold["ttft_ms"]["p90"], "handoff_ttft_p90_ms": handoff["ttft_ms"]["p90"],
                "cold_tps": cold.get("tps"), "handoff_tps": handoff.get("tps"),
                "cold_total_median_ms": cold["total_ms"]["median"],
                "handoff_total_median_ms": handoff["total_ms"]["median"],
                "artifact_bytes": (phases.get(phase, {}).get("artifact_bytes") or {}).get(length)}

    checks = {phase: result.get("checks") for phase, result in phases.items()}
    meta = {phase: {k: result.get(k) for k in ("ok", "error", "source_startup_s", "receiver_startup_s",
                                                "exporter_startup_s", "corpus_tokens", "transfer", "eager",
                                                "max_model_len", "prefix_tokens", "timed_reps", "notes",
                                                "artifact_bytes", "microbench", "attempts")}
            for phase, result in phases.items()}
    environment = json.loads((attempt / "environment.json").read_text())
    return {"attempt": attempt.name, "attempts": [path.name for path in attempts], "environment": {k: environment.get(k) for k in
                                                     ("nvidia_smi", "gpu_topology", "packages", "cpu_count",
                                                      "cuda_compat", "instance", "config", "gpu_count")},
            "phases": meta, "headline": headline, "speed": speed,
            "accuracy": {phase: accuracy_summary([row for row in rows if row.get("phase") == phase])
                         for phase in sorted({row.get("phase") for row in rows if row.get("phase")})}, "paired": paired, "output_identity": identity,
            "cold_across_restarts": cross, "fallback_checks": checks, "transfer_logs": transfers}


def markdown(job, summary, billing):
    lines = [f"# Live Cache Handoff run {job}", ""]
    env = summary["environment"]
    lines += [f"- Instance: {env.get('instance')}; GPU: {env.get('nvidia_smi', '').splitlines()[-1]}",
              f"- Packages: {json.dumps(env.get('packages'))}",
              f"- Billing: {json.dumps(billing)}", ""]
    for phase, item in summary["phases"].items():
        lines.append(f"- Phase `{phase}`: ok={item.get('ok')} transfer={item.get('transfer')} "
                     f"eager={item.get('eager')} max_model_len={item.get('max_model_len')} "
                     f"contexts={item.get('prefix_tokens')} timed_reps={json.dumps(item.get('timed_reps'))}")
        for note in item.get("notes") or []:
            lines.append(f"  - note: {note[:300]}")
        if item.get("error"):
            lines.append(f"  - error: {item['error'][:300]}")
    lines.append("")
    for phase, lengths in summary.get("headline", {}).items():
        identity = summary["output_identity"].get(phase, {})
        lines += [f"## Accuracy, TTFT, TPS `{phase}`", "",
                  "TTFT and TPS are median / p90 over the timed reps. TPS = (generated tokens - 1) / "
                  "(total time - TTFT), 64 greedy tokens with ignore_eos. Identity is the 64-token output of the "
                  "handoff compared with cold on the same prompt.", "",
                  "| Context | Cold TTFT ms | Handoff TTFT ms | Cold TPS | Handoff TPS | Identical to cold |",
                  "|---|---|---|---|---|---|"]
        for length, h in lengths.items():
            ident = identity.get(length, {}).get("handoff_vs_cold") or {}
            ct, ht = h.get("cold_tps") or {}, h.get("handoff_tps") or {}
            lines.append(f"| {length} | {h['cold_ttft_median_ms']} / {h.get('cold_ttft_p90_ms')} | "
                         f"{h['handoff_ttft_median_ms']} / {h.get('handoff_ttft_p90_ms')} | "
                         f"{ct.get('median')} / {ct.get('p90')} | {ht.get('median')} / {ht.get('p90')} | "
                         f"{ident.get('identical')}/{ident.get('pairs')} |")
        acc = (summary.get("accuracy") or {}).get(phase)
        lines.append("")
        if acc:
            lines += [f"Task accuracy (QuALITY dev, strict single-letter answer, greedy, same {acc['questions']} "
                      f"questions): cold {acc['cold_correct']}/{acc['questions']} ({acc['cold_accuracy_pct']}%), "
                      f"handoff {acc['handoff_correct']}/{acc['questions']} ({acc['handoff_accuracy_pct']}%); "
                      f"handoff hits {acc['handoff_hits']}/{acc['questions']}, identical answers "
                      f"{acc['identical_answers']}/{acc['questions']}, cold-only correct {acc['cold_only_correct']}, "
                      f"handoff-only correct {acc['handoff_only_correct']}; median shared prefix "
                      f"{acc['prefix_tokens_median']} tokens.", ""]
        else:
            lines += ["Task accuracy: not measured in this run (no accuracy arm).", ""]
        lines += [f"## Headline `{phase}`", "", "| Context | Cold TTFT | Handoff TTFT | Saved | Speed-up "
                  "(paired) | APC TTFT (hits/requests, hit-only median) | Fresh handoff | Source export | "
                  "Cold total | Handoff total | Artifact |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for length, h in lengths.items():
            size = h["artifact_bytes"]
            lines.append(
                f"| {length} | {h['cold_ttft_median_ms']} | {h['handoff_ttft_median_ms']} | {h['ttft_saved_pct']}% | "
                f"{h['speedup_median_ratio']}x ({h['speedup_paired_median']}x) | {h['apc_ttft_median_ms']} "
                f"({h['apc_hits']}/{h['apc_requests']}, {h['apc_hit_ttft_median_ms']}) | "
                f"{h['fresh_handoff_ttft_median_ms']} | {h['source_export_ttft_median_ms']} | "
                f"{h['cold_total_median_ms']} | {h['handoff_total_median_ms']} | "
                f"{round(size / 1e9, 2) if size else None} GB |")
        lines.append("")
    for phase, item in summary["phases"].items():
        bench = item.get("microbench") or {}
        if bench and "error" not in bench:
            lines += [f"## Transfer microbench `{phase}` (one idle GPU, warm page cache, median ms / GB/s)", "",
                      "| Context | Bytes | pread | pread+checksum | H2D only | load verified | load unverified "
                      "| checksum cost |", "|---|---|---|---|---|---|---|---|"]
            for length, b in bench.items():
                if "median_ms" not in b:
                    lines.append(f"| {length} | error: {b.get('error')} |")
                    continue
                m, r = b["median_ms"], b["median_gb_per_s"]
                cell = lambda k: f"{m[k]:.1f} / {r[k]:.1f}"  # noqa: E731
                lines.append(f"| {length} | {b['bytes']} | {cell('pread')} | {cell('pread_hash')} | {cell('h2d')} | "
                             f"{cell('load_verify')} | {cell('load_noverify')} | "
                             f"{b['checksum_overhead_ms']:.1f} ms |")
            lines.append("")
        elif bench:
            lines += [f"Microbench `{phase}` failed: {bench.get('error')}", ""]
    for phase, lengths in summary["speed"].items():
        lines += [f"## Phase `{phase}`", "", "| Prefix | Arm | n | TTFT median ms | TTFT p90 ms | Total median ms "
                  "| Total p90 ms | TPS median | TPS p90 | SOVA status |", "|---|---|---|---|---|---|---|---|---|---|"]
        for length, arms in lengths.items():
            for arm in ARMS:
                if arm in arms and not arms[arm]["ttft_ms"]:
                    continue
                if arm in arms:
                    item = arms[arm]
                    lines.append(f"| {length} | {arm} | {item['ttft_ms']['n']} | {item['ttft_ms']['median']} | "
                                 f"{item['ttft_ms']['p90']} | {item['total_ms']['median']} | "
                                 f"{item['total_ms']['p90']} | {(item.get('tps') or {}).get('median')} | "
                                 f"{(item.get('tps') or {}).get('p90')} | {json.dumps(item['sova_status'])} |")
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
                    hashed = (item.get("hash_thread_ms") or {}).get(name)
                    rate = (item.get("median_gb_per_s") or {}).get(name)
                    lines.append(f"- {phase} {side} {name}: median {value['median']} ms, p90 {value['p90']} ms "
                                 f"(n={value['n']})" + (f", {rate} GB/s" if rate else "")
                                 + (f", checksum thread time median {hashed['median']} ms" if hashed else ""))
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
    account_id = (os.environ.get("SOVA_AWS_ACCOUNT")
                  or json.loads(aws("sts", "get-caller-identity"))["Account"])
    if not args.skip_download:
        prefix = receipt["s3_prefix"].replace("<account>", account_id)
        aws("s3", "sync", prefix + "results/", str(raw), "--only-show-errors")
    state = json.loads(aws("sagemaker", "describe-training-job", "--training-job-name", args.job))
    billing = {"status": state["TrainingJobStatus"], "secondary": state.get("SecondaryStatus"),
               "billable_seconds": state.get("BillableTimeInSeconds"),
               "training_seconds": state.get("TrainingTimeInSeconds"),
               "failure": state.get("FailureReason")}
    summary = summarize(raw)
    summary.update(job=args.job, billing=billing, s3_prefix=receipt["s3_prefix"])
    # Committed files never carry the account number.
    redact = lambda text: text.replace(account_id, "<account>")  # noqa: E731
    (report / "summary.json").write_text(redact(json.dumps(summary, indent=2)) + "\n")
    (report / "RESULTS.md").write_text(redact(markdown(args.job, summary, billing)))
    print((report / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()

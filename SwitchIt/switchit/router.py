"""Glide: pick the model for a category of work, accept routes from evidence, roll them back.

Nothing routes on its own. A route is written only by `route_accept`, only from a trial result that
passed a bar the user reviewed, and it records where that evidence is so it can be checked later. A
call whose category is unknown, or has no route, keeps the model the client asked for.

`Router` is what Perch holds: it sorts a request with a classifier, applies `choose`, writes one line
to the Glide log (never message text) and says which model to send. It must never break a call, so
`decide` swallows every failure and keeps the original model.
"""
from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path

from . import bar as barmod
from . import routelog
from ._run_utils import utc_now_iso
from .contracts import ContractError, require, version
from .storage import atomic_write_json

ROUTES_VERSION = 1
REASONS = ("route", "no_route", "unsure", "same_model", "other_provider", "error")
TRIAL_VERSION = 1
# A route to a model you host applies on whichever provider the call arrived on: "endpoint" is any endpoint in
# the registry (switchit.endpoints, `endpoint:NAME`); "sagemaker" is kept for routes written before it.
HOSTED_PROVIDERS = ("endpoint", "sagemaker")
_BAR_NUMBERS = ("min_score", "max_cost_usd", "max_cost_ratio", "max_gap", "min_cases")


def _empty() -> dict:
    return {"routes_version": ROUTES_VERSION, "routes": {}, "history": []}


def load_routes(path) -> dict:
    """Read routes.json; a missing file is an empty document, anything unreadable is a ContractError."""
    path = Path(path)
    if not path.exists():
        return _empty()
    try:
        routes = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ContractError(f"cannot read the routes at {path}: {error}") from error
    version(routes, "routes_version", ROUTES_VERSION)
    require(isinstance(routes.get("routes", {}), dict), "routes.routes must be an object")
    require(isinstance(routes.get("history", []), list), "routes.history must be a list")
    routes.setdefault("routes", {})
    routes.setdefault("history", [])
    return routes


def save_routes(routes: dict, path) -> None:
    """Write routes.json atomically, after checking it is a routes document."""
    version(routes, "routes_version", ROUTES_VERSION)
    require(isinstance(routes.get("routes"), dict), "routes.routes must be an object")
    require(isinstance(routes.get("history"), list), "routes.history must be a list")
    atomic_write_json(path, routes)


def _kept(original_model, reason: str, route=None) -> dict:
    return {"model": original_model, "reason": reason, "routed": False, "route": route}


def is_hosted(provider) -> bool:
    """True for a route to a model you host, which Perch answers itself instead of renaming the model."""
    return provider in HOSTED_PROVIDERS


def hosted_target(route_provider: str, model: str) -> str:
    """What Perch's hosted builder is given: `endpoint:NAME`, or a bare SageMaker name for an older route."""
    return f"endpoint:{model}" if route_provider == "endpoint" else model


def choose(category, original_model: str, routes: dict, provider: str = None) -> dict:
    """The model to use for a category and why; the first of five rules that applies.

    An unknown category (None, or one with no route) always keeps `original_model`. A route only
    applies on the provider it was tried on, because v1 cannot translate a request between APIs; a route
    to a model you host (`HOSTED_PROVIDERS`) is the exception, because Perch sends it OpenAI-shaped."""
    if category is None:
        return _kept(original_model, "unsure")
    route = ((routes or {}).get("routes") or {}).get(category)
    if not isinstance(route, dict) or not isinstance(route.get("model"), str) or not route["model"]:
        return _kept(original_model, "no_route")
    if (provider is not None and route.get("provider") is not None and route["provider"] != provider
            and not is_hosted(route["provider"])):
        return _kept(original_model, "other_provider", route)
    if route["model"] == original_model:
        return _kept(original_model, "same_model", route)
    return {"model": route["model"], "reason": "route", "routed": True, "route": route}


def _read_json(path, what: str) -> dict:
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as error:
        raise ContractError(f"cannot read {what} at {path}: {error}") from error
    except ValueError as error:
        raise ContractError(f"{what} at {path} is not valid JSON: {error}") from error
    require(isinstance(document, dict), f"{what} at {path} must be an object")
    return document


def _load_results(path) -> dict:
    """The trial results, checked just enough to route from: plain JSON, version 1, a category."""
    results = _read_json(path, "the trial results")
    require(results.get("trial_version") == TRIAL_VERSION,
            f"the trial results at {path} are not trial version {TRIAL_VERSION}; run the trial again")
    require(isinstance(results.get("category"), str) and results["category"],
            f"the trial results at {path} name no category")
    require(isinstance(results.get("candidates"), list), f"the trial results at {path} list no candidates")
    return results


def _chosen_row(results: dict, candidate) -> dict:
    """The row to route to: the named candidate, else the trial's pick; refuses a row that did not pass."""
    category = results["category"]
    name = candidate or results.get("pick")
    require(name, f"no candidate passed the bar for {category!r}; "
                  "name a candidate that did, or run the trial with a lower bar or other models")
    rows = [row for row in results["candidates"] if isinstance(row, dict) and row.get("candidate") == name]
    require(rows, f"candidate {name!r} is not in the trial results for {category!r}")
    row = rows[0]
    require(row.get("complete") is True, f"candidate {name!r} did not finish every case; run the trial again")
    require(row.get("passed") is True, f"candidate {name!r} did not pass the bar in the trial")
    require(isinstance(row.get("model"), str) and row["model"], f"candidate {name!r} has no model in the trial results")
    return row


def _check_tests_unchanged(results: dict) -> None:
    """Refuse when the test file the trial used has been rebuilt since; a missing file cannot be checked."""
    tests = results.get("tests") or {}
    file = tests.get("file")
    if not file or not Path(file).exists():
        return
    current = _read_json(file, "the test file").get("digest")
    require(current == tests.get("digest"), "the tests changed since the trial; run it again")


def _evidence(results_path, results: dict, row: dict, rule: dict) -> dict:
    return {"results": os.path.abspath(results_path),
            "tests_digest": (results.get("tests") or {}).get("digest"),
            "score": row.get("score"), "score_low": row.get("score_low"), "cases": row.get("cases"),
            "reference": results.get("reference"), "gap_high": row.get("gap_high"),
            "cost_usd": row.get("cost_usd"), "cost_ratio": row.get("cost_ratio"),
            "endpoint_fingerprint": row.get("endpoint_fingerprint"),
            "bar": {name: rule[name] for name in _BAR_NUMBERS}}


def route_accept(routes_path, results_path, bar: dict, candidate: str = None, now: str = None,
                 endpoint_fingerprint=None) -> dict:
    """Write a route from a trial result that passed the user's reviewed bar; return the new entry.

    Every check runs before anything is written, so a refusal leaves routes.json as it was. The bar
    is judged again here because it may have been raised since the trial ran."""
    results = _load_results(results_path)
    category = results["category"]
    rule = barmod.resolve(bar, category)
    require(rule["reviewed"], f"the bar for {category!r} is still a draft; review it and set reviewed "
                              "(switchit bar --approve) before accepting a route")
    row = _chosen_row(results, candidate)
    if row.get("provider") == "endpoint":
        # The route is bound to the endpoint record the duel measured; `endpoint_fingerprint(name)` gives the
        # record's fingerprint now, so a record changed since the duel is refused here too.
        require(row.get("endpoint_fingerprint"),
                f"the duel row for {row['candidate']!r} does not say which endpoint record it measured; "
                "duel it again, then promote")
        if endpoint_fingerprint is not None:
            now_print = endpoint_fingerprint(row["model"])
            require(now_print == row["endpoint_fingerprint"],
                    f"endpoint:{row['model']} has changed since the duel (address, model or key name): its record "
                    f"is {now_print}, the duel measured {row['endpoint_fingerprint']}. Duel it again, then promote")
    judged = barmod.judge(rule, row)
    require(judged["passed"], f"candidate {row['candidate']!r} does not meet the bar for {category!r} "
                              f"now: {', '.join(judged['reasons'])}")
    _check_tests_unchanged(results)
    routes = load_routes(routes_path)
    time = now or utc_now_iso()
    evidence = _evidence(results_path, results, row, rule)
    entry = {"model": row["model"], "provider": row.get("provider"), "candidate": row["candidate"],
             "accepted_at": time, "evidence": evidence, "previous": routes["routes"].get(category)}
    if row.get("endpoint_fingerprint"):
        entry["endpoint_fingerprint"] = row["endpoint_fingerprint"]
    routes["routes"][category] = entry
    routes["history"].append({"time": time, "action": "accept", "category": category,
                              "model": entry["model"], "evidence": evidence["results"]})
    save_routes(routes, routes_path)
    return copy.deepcopy(entry)


def rollback(routes_path, category: str, now: str = None, evidence: dict = None,
             action: str = "rollback") -> dict | None:
    """Put back the route a category had before its current one; remove the route when there was none.

    `evidence` (what showed the route should go, e.g. a live re-check report) and `action` (e.g.
    "demote") are kept in the history line. Returns the restored entry, or None when the category now
    uses the model the client asked for."""
    require(isinstance(action, str) and action, "action must be a non-empty string")
    require(evidence is None or isinstance(evidence, dict), "evidence must be an object")
    routes = load_routes(routes_path)
    current = routes["routes"].get(category)
    require(isinstance(current, dict), f"there is no route for {category!r} to roll back")
    restored = current.get("previous")
    if restored is None:
        del routes["routes"][category]
    else:
        routes["routes"][category] = restored
    line = {"time": now or utc_now_iso(), "action": action, "category": category,
            "model": restored.get("model") if restored else None, "removed": current.get("model")}
    if evidence is not None:
        line["evidence"] = copy.deepcopy(evidence)
    routes["history"].append(line)
    save_routes(routes, routes_path)
    return copy.deepcopy(restored)


class Router:
    """Sorts each request, chooses a model, logs the choice and says which model to send.

    In `watch` mode the choice is only logged and `send_model` stays the original; in `live` mode
    `send_model` is the chosen model. routes.json is read again whenever its modification time or
    size changes, so accepting or rolling back takes effect without restarting Perch."""

    def __init__(self, classifier, routes_path, log=None, mode: str = "watch"):
        require(mode in routelog.MODES, f"mode must be one of {list(routelog.MODES)}: {mode!r}")
        self.classifier = classifier
        self.routes_path = Path(routes_path)
        self.log = log
        self.mode = mode
        self.decisions = 0
        self._lock = threading.Lock()
        self._routes = _empty()
        self._stamp = object()
        self._refresh()

    def _signature(self):
        try:
            stat = self.routes_path.stat()
        except OSError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def _refresh(self) -> dict:
        """The current routes: read again when the file changed, the last good ones when it will not load."""
        with self._lock:
            stamp = self._signature()
            if stamp != self._stamp:
                self._stamp = stamp
                try:
                    self._routes = load_routes(self.routes_path)
                except (ContractError, OSError):
                    pass
            return self._routes

    def _write_log(self, decision: dict, detail, provider, trace_id) -> None:
        if self.log is None:
            return
        try:
            self.log.write(mode=self.mode, category=decision["category"], confidence=decision["confidence"],
                           original_model=decision["original_model"], chosen_model=decision["chosen_model"],
                           reason=decision["reason"], detail=detail, provider=provider, trace_id=trace_id)
        except Exception:
            pass

    def _decision(self, found: dict, chosen: dict, original_model) -> dict:
        model = chosen["model"]
        decision = {"mode": self.mode, "category": found.get("category"), "confidence": found.get("confidence"),
                    "original_model": original_model, "chosen_model": model,
                    "send_model": model if self.mode == "live" else original_model,
                    "reason": chosen["reason"], "detail": found.get("reason")}
        hosted = (chosen.get("route") or {}).get("provider")
        if chosen["reason"] == "route" and is_hosted(hosted):
            decision["hosted"] = hosted  # Perch calls this endpoint itself instead of changing the model name
            decision["hosted_target"] = hosted_target(hosted, model)
            if hosted == "endpoint":  # Perch answers only from the record the route was promoted to
                decision["hosted_fingerprint"] = (chosen.get("route") or {}).get("endpoint_fingerprint")
        return decision

    def note_fallback(self, decision: dict, provider, trace_id, detail: str) -> None:
        """Log that a hosted route failed and the call went to the model the client asked for."""
        failed = {**decision, "chosen_model": decision["original_model"], "reason": "error"}
        self._write_log(failed, detail, provider, trace_id)

    def decide(self, messages: list, original_model: str, provider: str = None, trace_id: str = None) -> dict:
        """Classify, choose, log, and return the decision; any failure keeps the original model."""
        with self._lock:
            self.decisions += 1
        try:
            found = self.classifier.classify(messages)
            chosen = choose(found.get("category"), original_model, self._refresh(), provider)
            decision = self._decision(found, chosen, original_model)
            detail = decision["detail"] if isinstance(decision["detail"], str) else None
        except Exception as error:
            decision = self._decision({}, _kept(original_model, "error"), original_model)
            decision["detail"] = type(error).__name__
            detail = decision["detail"]
        self._write_log(decision, detail, provider, trace_id)
        return decision

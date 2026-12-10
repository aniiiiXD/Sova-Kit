"""The bar: what a cheaper model must meet, per category of work, before it may be routed to.

`bar.json` holds one rule per category: the lowest score, the highest cost, and how close the model
must come to the one you use now (the reference, re-run on the same tests). A rule drafted from
the profile is `reviewed: false` and routes nothing; only a person (through `set_rule`) marks it
reviewed. `judge` ignores that flag so a draft can still grade a trial; the router is the one that
refuses to accept a route under an unreviewed rule.

Two optional fields grade whole tasks from Kumite (`kumite.py`) rather than single steps:
`min_success` (the low end of the task success rate's 95% range) and `max_success_gap` (how far below
the sensei's success rate a student may finish, the high end of its range). They are unset by default
and kept out of DEFAULTS; once a belt sets either, whatever decided the successes must also be
calibrated: the Shinpan judge for the rollouts it decided, the Verifier for the ones it decided.

Prices use the `prices` format (a dict or a JSON file): {"model": {"input": dollars per million, "output": ...}}.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from .contracts import ContractError, require, version
from .storage import atomic_write_json

BAR_VERSION = 1
DEFAULTS = {"min_score": 0.8, "max_cost_usd": None, "max_cost_ratio": 1.0, "max_gap": 0.05,
            "min_cases": 30, "pick": "cheapest"}
REASONS = ("too_few_cases", "score_below_bar", "no_reference", "gap_above_bar", "no_cost_limit",
           "cost_unknown", "cost_above_bar", "cost_ratio_unknown", "cost_ratio_above_bar")
SUCCESS_FIELDS = ("min_success", "max_success_gap")
SUCCESS_REASONS = ("success_below_belt", "success_gap_above_belt", "judge_not_calibrated",
                   "verifier_not_calibrated")

NOTE = ("Your bar: what a model must meet before a category may be routed to it. "
        "A draft routes nothing; set reviewed to true when a rule is yours.")
DRAFT_RATIO = 1.0
RULE_FIELDS = ("min_score", "max_cost_usd", "max_cost_ratio", "max_gap", "min_cases", "note") + SUCCESS_FIELDS
PICKS = ("cheapest",)
_TOP_KEYS = ("bar_version", "note", "defaults", "categories")
_ENTRY_KEYS = ("min_score", "max_cost_usd", "max_cost_ratio", "max_gap", "min_cases", "pick",
               "reviewed", "drafted_from", "note") + SUCCESS_FIELDS


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_field(name: str, value, where: str) -> None:
    """Check one rule field; `where` names the place in the error message."""
    label = f"{where}{name}"
    if name == "min_score":
        require(_number(value) and 0 <= value <= 1, f"{label} must be a number from 0 to 1")
    elif name == "max_cost_usd":
        require(value is None or (_number(value) and value >= 0),
                f"{label} must be null or a number of dollars, 0 or more")
    elif name == "max_cost_ratio":
        require(value is None or (_number(value) and value > 0),
                f"{label} must be null or a number above 0")
    elif name in ("max_gap",) + SUCCESS_FIELDS:
        require(value is None or (_number(value) and 0 <= value <= 1),
                f"{label} must be null or a number from 0 to 1")
    elif name == "min_cases":
        require(isinstance(value, int) and not isinstance(value, bool) and value >= 1,
                f"{label} must be a whole number, 1 or more")
    elif name == "pick":
        require(value in PICKS, f"{label} must be one of {list(PICKS)}")
    elif name == "reviewed":
        require(isinstance(value, bool), f"{label} must be true or false")
    elif name == "note":
        require(isinstance(value, str), f"{label} must be text")
    elif name == "drafted_from":
        require(isinstance(value, dict), f"{label} must be an object")


def _check_keys(block, allowed, where: str) -> None:
    unknown = sorted(str(key) for key in block if key not in allowed)
    require(not unknown, f"{where}: unknown key {', '.join(unknown)} (allowed: {', '.join(allowed)})")


def validate(bar: dict) -> dict:
    """Return `bar` when it is a well-formed bar, else raise ContractError naming the problem.

    Unknown keys are errors so that a typo such as `min_scor` is caught rather than ignored."""
    version(bar, "bar_version", BAR_VERSION)
    _check_keys(bar, _TOP_KEYS, "bar")
    if "note" in bar:
        _check_field("note", bar["note"], "bar.")
    defaults = bar.get("defaults", {})
    require(isinstance(defaults, dict), "bar.defaults must be an object")
    _check_keys(defaults, tuple(DEFAULTS) + SUCCESS_FIELDS, "bar.defaults")
    for name, value in defaults.items():
        _check_field(name, value, "bar.defaults.")
    categories = bar.get("categories", {})
    require(isinstance(categories, dict), "bar.categories must be an object")
    for category, entry in categories.items():
        require(isinstance(entry, dict), f"bar.categories[{category!r}] must be an object")
        _check_keys(entry, _ENTRY_KEYS, f"bar.categories[{category!r}]")
        for name, value in entry.items():
            _check_field(name, value, f"bar.categories[{category!r}].")
    return bar


def load(path) -> dict | None:
    """Read and validate the bar; None when the file does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        bar = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ContractError(f"cannot read the bar at {path}: {error}") from error
    return validate(bar)


def save(bar: dict, path) -> None:
    """Validate, then write the bar atomically; an invalid bar leaves no file behind."""
    validate(bar)
    atomic_write_json(path, bar)


def _defaults_of(bar: dict | None) -> dict:
    kept = (bar or {}).get("defaults") or {}
    rule = {key: kept.get(key, value) for key, value in DEFAULTS.items()}
    rule.update({key: kept[key] for key in SUCCESS_FIELDS if kept.get(key) is not None})
    return rule


def _drafted_from(stats: dict) -> dict:
    by_model = stats.get("by_model")
    return {
        "trajectories": stats.get("trajectories"),
        "main_model": next(iter(by_model), None) if isinstance(by_model, dict) and by_model else None,
        "median_tokens": stats.get("median_tokens"),
        "median_cost_usd": stats.get("median_cost_usd"),
        "finished_rate": stats.get("finished_rate"),
    }


def _draft_entry(stats: dict, defaults: dict) -> dict:
    """One category's unreviewed rule: the default score, close to the reference, not dearer than now."""
    drafted = _drafted_from(stats)
    return {
        "min_score": defaults["min_score"],
        "max_cost_ratio": defaults["max_cost_ratio"] if defaults["max_cost_ratio"] is not None else DRAFT_RATIO,
        "max_gap": defaults["max_gap"],
        "reviewed": False,
        "drafted_from": drafted,
    }


def draft(profile: dict, previous: dict = None) -> dict:
    """Draft a bar from a profile (`taxonomy["categories"]`); nothing in it is reviewed.

    With `previous`: its defaults and note are kept, reviewed entries are kept untouched (even for a
    category that has left the profile), unreviewed entries are drafted again and the ones for
    vanished categories are dropped."""
    require(isinstance(profile, dict), "profile must be an object")
    if previous is not None:
        validate(previous)
    defaults = _defaults_of(previous)
    old = (previous or {}).get("categories", {})
    categories = {}
    for category, stats in profile.items():
        require(isinstance(stats, dict), f"profile[{category!r}] must be an object")
        kept = old.get(category)
        if kept is not None and kept.get("reviewed") is True:
            categories[category] = copy.deepcopy(kept)
        else:
            categories[category] = _draft_entry(stats, defaults)
    for category, entry in old.items():
        if category not in categories and entry.get("reviewed") is True:
            categories[category] = copy.deepcopy(entry)
    note = (previous or {}).get("note", NOTE)
    return validate({"bar_version": BAR_VERSION, "note": note, "defaults": defaults, "categories": categories})


def resolve(bar: dict, category: str) -> dict:
    """The rule for a category: the defaults overlaid by its entry; unreviewed when it has none."""
    rule = _defaults_of(bar)
    entry = (bar.get("categories") or {}).get(category) or {}
    for name in ("min_score", "max_cost_usd", "max_cost_ratio", "max_gap", "min_cases", "pick"):
        if name in entry:
            rule[name] = entry[name]
    for name in SUCCESS_FIELDS:  # only present when set, so a belt without them resolves as before
        if name in entry:
            rule[name] = entry[name]
        if rule.get(name) is None:
            rule.pop(name, None)
    return {"category": category, **rule, "reviewed": entry.get("reviewed") is True}


def judge(rule: dict, measured: dict) -> dict:
    """Grade a measured result against a rule: `passed`, and every `reasons` it failed, in REASONS order.

    `measured` has `score`, `cases`, and optionally `score_low` (the low end of the score's 95%
    range; used in place of `score` when present), `gap_high` (the high end of how far it scores
    below the reference on the same cases), `cost_usd` and `cost_ratio`. A limit left null in the
    rule is not checked, except that a rule must limit cost somehow: the point is a cheaper model.
    A limit that is set but whose number is missing fails, never passes. `reviewed` is not looked
    at: a draft can grade a trial. The optional Kumite fields add `success_reasons` after REASONS."""
    reasons = []
    cases = measured.get("cases") or 0
    low = measured.get("score_low")
    score = round((low if low is not None else measured.get("score")) or 0.0, 4)
    cost, ratio = measured.get("cost_usd"), measured.get("cost_ratio")
    if cases < rule["min_cases"]:
        reasons.append("too_few_cases")
    if score < rule["min_score"]:
        reasons.append("score_below_bar")
    if rule.get("max_gap") is not None:
        gap = measured.get("gap_high")
        if gap is None:
            reasons.append("no_reference")
        elif round(gap, 4) > rule["max_gap"]:
            reasons.append("gap_above_bar")
    if rule.get("max_cost_usd") is None and rule.get("max_cost_ratio") is None:
        reasons.append("no_cost_limit")
    if rule.get("max_cost_usd") is not None:
        if cost is None:
            reasons.append("cost_unknown")
        elif cost > rule["max_cost_usd"]:
            reasons.append("cost_above_bar")
    if rule.get("max_cost_ratio") is not None:
        if ratio is None:
            reasons.append("cost_ratio_unknown")
        elif ratio > rule["max_cost_ratio"]:
            reasons.append("cost_ratio_above_bar")
    reasons.extend(success_reasons(rule, measured))
    return {"passed": not reasons, "reasons": reasons}


def success_reasons(rule: dict, measured: dict) -> list:
    """The Kumite part of `judge`, in SUCCESS_REASONS order; empty when the rule sets neither field.

    `measured` may carry `success_low` (the low end of the task success rate's 95% range),
    `success_gap_high` (the high end of how far below the sensei it finishes tasks), `judge_calibrated`,
    `verifier_calibrated` and `decided_by` ({"judge": n, "verifier": m}, how many verdicts each gave).
    Each source that decided a verdict must be calibrated; without `decided_by` the judge must be. A
    missing number fails, never passes, and so does an uncalibrated source."""
    if all(rule.get(name) is None for name in SUCCESS_FIELDS):
        return []
    reasons = []
    if rule.get("min_success") is not None:
        low = measured.get("success_low")
        if low is None or round(low, 4) < rule["min_success"]:
            reasons.append("success_below_belt")
    if rule.get("max_success_gap") is not None:
        gap = measured.get("success_gap_high")
        if gap is None or round(gap, 4) > rule["max_success_gap"]:
            reasons.append("success_gap_above_belt")
    decided = measured.get("decided_by")
    if not isinstance(decided, dict) or not any(decided.values()):
        decided = {"judge": 1}
    if decided.get("judge") and measured.get("judge_calibrated") is not True:
        reasons.append("judge_not_calibrated")
    if decided.get("verifier") and measured.get("verifier_calibrated") is not True:
        reasons.append("verifier_not_calibrated")
    return reasons


def _pick_order(row: dict):
    cost = row.get("cost_usd")
    return (cost is None, cost if cost is not None else 0.0, -(row.get("score") or 0.0), str(row.get("candidate")))


def pick(rule: dict, rows: list) -> str | None:
    """Among passing rows the cheapest (no cost sorts last), then highest score, then smallest name."""
    passing = [row for row in rows if row.get("passed") is True]
    return min(passing, key=_pick_order)["candidate"] if passing else None


def set_rule(bar: dict, category: str, reviewed: bool = True, **fields) -> dict:
    """Set rule fields on a category's entry (creating it) and its `reviewed` flag; return the bar.

    This is the only way code marks a rule reviewed. The change is checked before it is applied, so a
    bad value leaves the bar as it was."""
    validate(bar)
    unknown = sorted(set(fields) - set(RULE_FIELDS))
    require(not unknown, f"cannot set {', '.join(unknown)} (allowed: {', '.join(RULE_FIELDS)})")
    require(isinstance(category, str) and category, "category must be a non-empty string")
    entry = dict((bar.get("categories") or {}).get(category) or {})
    entry.update(fields)
    entry["reviewed"] = reviewed
    trial = {**bar, "categories": {**(bar.get("categories") or {}), category: entry}}
    validate(trial)
    bar.setdefault("categories", {})[category] = entry
    return bar


def price_for(model, prices: dict) -> dict | None:
    """The price for a model: its exact key, else the longest key that is a prefix of its name."""
    if not prices or not model:
        return None
    if model in prices:
        return prices[model]
    matches = [name for name in prices if isinstance(name, str) and model.startswith(name)]
    return prices[max(matches, key=len)] if matches else None


def cost_usd(input_tokens, output_tokens, price) -> float | None:
    """Dollars for a call at `price`; a missing price side counts 0, and None when nothing is known."""
    if price is None or (input_tokens is None and output_tokens is None):
        return None
    return ((input_tokens or 0) / 1e6 * (price.get("input") or 0)
            + (output_tokens or 0) / 1e6 * (price.get("output") or 0))


def load_prices(path) -> dict:
    """Read a prices file, {"model": {"input": n, "output": n}}; ContractError when it is anything else."""
    try:
        prices = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ContractError(f"cannot read prices at {path}: {error}") from error
    return check_prices(prices)


def check_prices(prices) -> dict:
    """Prices as given in code, {"model": {"input": n, "output": n}}; ContractError when anything else."""
    require(isinstance(prices, dict) and all(isinstance(value, dict) for value in prices.values()),
            'prices must look like {"model": {"input": dollars per million, "output": dollars per million}}')
    for model, price in prices.items():
        for side in ("input", "output"):
            require(side not in price or (_number(price[side]) and price[side] >= 0),
                    f"prices[{model!r}].{side} must be a number of dollars, 0 or more")
    return prices

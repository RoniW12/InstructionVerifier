"""Safety-weighted teach-back score (proposal, backup slide 7), computed from per-field labels.

  weights  category base weight, split equally among the category's fields that the instruction
           contains, renormalised over the categories present
  credit   correct 1, partial 0.5, omitted 0, changed -0.5 (a wrong belief is worse than none)
  S        100 * clip(sum w * credit, 0, 1)
  caps     a critical field changed => S <= 40; a critical field omitted/partial => S <= 84
  bands    S >= 85 understood, 50-84 clarify, < 50 re-teach

`added` is not in the proposal. Here an added rule is a wrong belief on an extra component of its
category (credit of `changed`, weight of one more component in that category). Caps look only at the
instruction's own fields: an invented rule lowers S but does not by itself cap it.
Proposal check (worked example, backup slide 6): dose D, timing D, duration C, warning signs O -> 57.
"""
from __future__ import annotations

import random

from . import load_eval_cfg

_CFG = None


def cfg() -> dict:
    global _CFG
    if _CFG is None:
        _CFG = load_eval_cfg()["score"]
    return _CFG


def weights(fields_present: list[str], c: dict | None = None) -> dict[str, float]:
    """Field -> weight for the instruction's fields (sums to 1)."""
    c = c or cfg()
    cat_of, base = c["field_category"], c["category_weights"]
    by_cat: dict[str, list[str]] = {}
    for f in fields_present:
        by_cat.setdefault(cat_of[f], []).append(f)
    z = sum(base[k] for k in by_cat)
    return {f: base[k] / z / len(fs) for k, fs in by_cat.items() for f in fs} if z else {}


def score(labels: dict[str, str], c: dict | None = None) -> dict:
    """labels: field -> label for one patient text (absent fields left out)."""
    c = c or cfg()
    present = [f for f, l in labels.items() if l not in ("added", "absent", None)]
    added = [f for f, l in labels.items() if l == "added"]
    w = weights(present, c)
    credit = c["credit"]
    raw = sum(w[f] * credit[labels[f]] for f in present)
    if added:
        cat_of, base = c["field_category"], c["category_weights"]
        z = sum(base[k] for k in {cat_of[f] for f in present}) or 1.0
        for f in added:
            n_cat = sum(1 for g in present if cat_of[g] == cat_of[f]) + 1
            raw += base[cat_of[f]] / z / n_cat * credit[c["added_counts_as"]]
    s = 100 * min(1.0, max(0.0, raw))
    crit = set(c["critical_fields"])
    capped = None
    if any(labels[f] == "changed" for f in present if f in crit):
        s, capped = min(s, c["cap_critical_wrong"]), "critical_wrong"
    elif any(labels[f] in ("omitted", "partial") for f in present if f in crit):
        s, capped = min(s, c["cap_critical_unsure"]), "critical_unsure"
    return {"score": round(s, 2), "raw": round(raw, 4), "band": band(s, c), "capped": capped,
            "must_check": sorted(f for f in present if f in crit and labels[f] != "correct")}


def band(s: float, c: dict | None = None) -> str:
    b = (c or cfg())["bands"]
    return "understood" if s >= b["understood"] else "clarify" if s >= b["clarify"] else "re-teach"


BANDS = ["re-teach", "clarify", "understood"]


def perturbed(c: dict, rng: random.Random, spread: float = 0.2) -> dict:
    """A copy of the score config with each category weight scaled by U(1-spread, 1+spread)."""
    c2 = dict(c)
    c2["category_weights"] = {k: v * rng.uniform(1 - spread, 1 + spread) for k, v in c["category_weights"].items()}
    t = sum(c2["category_weights"].values())
    c2["category_weights"] = {k: v / t for k, v in c2["category_weights"].items()}
    return c2

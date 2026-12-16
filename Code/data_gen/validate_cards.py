"""Check drug cards before the full run: schema, allowed tags, and that the sampler and every edit operator work.

python -m data_gen.validate_cards            # all cards in Data/cards
python -m data_gen.validate_cards --only naproxen
Writes Results/card_check.json and prints one line per card. Exit code 1 if any card fails.
"""
from __future__ import annotations

import argparse
import json
import random
import sys

from .common import DATA, ROOT, load_card, load_cfg, load_drugs
from .edit_ops import add, blur, change, sample_spec, sample_styles
from .sample_records import sample_record
from .schema import ACTIONS, ADMIN, AGENTS, FIELDS, FOOD, MISSED, RULES, render


def _tags_ok(card: dict) -> list[str]:
    """Each optional field is {"value": ..., "source": ...}; tags must come from the schema vocabularies."""
    bad = []
    def val(f):
        e = card.get(f)
        if e is None:
            return None
        if not isinstance(e, dict) or "value" not in e:
            bad.append(f"{f}: expected {{'value': ..., 'source': ...}}")
            return None
        if not e.get("source"):
            bad.append(f"{f}: no source")
        return e["value"]
    def chk(vals, allowed, what):
        for v in vals:
            if v not in allowed:
                bad.append(f"{what}: unknown tag {v!r}")
    if (v := val("food_timing")):
        chk(v.get("tags", []), FOOD, "food_timing")
    if (v := val("administration")):
        chk(v.get("tags", []), ADMIN, "administration")
    if (v := val("interactions")):
        for it in v.get("items", []):
            chk([it.get("agent")], AGENTS, "interaction agent"); chk([it.get("rule")], RULES, "interaction rule")
    if (v := val("warning_signs")):
        for g in v.get("groups", []):
            chk([g.get("action")], ACTIONS, "warning action")
            if not g.get("symptoms"):
                bad.append("warning_signs: a group without symptoms")
    if (v := val("missed_dose")):
        chk([v.get("tag")], MISSED, "missed_dose")
    val("max_daily")
    return bad


def check(drug: dict, cfg: dict) -> dict:
    out = {"drug": drug["key"], "errors": [], "warnings": []}
    path = DATA / "cards" / f"{drug['key']}.json"
    if not path.exists():
        out["errors"].append("no card"); return out
    try:
        card = load_card(drug["key"])
    except Exception as e:
        out["errors"].append(f"unreadable: {e}"); return out
    out["status"] = card.get("status")
    if not card.get("regimens"):
        out["errors"].append("no regimens"); return out
    for i, reg in enumerate(card["regimens"]):
        for k in ("strength", "dose_amount", "frequency", "durations"):
            if not reg.get(k):
                out["errors"].append(f"regimen {i} missing {k}")
    out["errors"] += _tags_ok(card)
    if out["errors"]:
        return out
    rng = random.Random(1)
    try:
        for idx in range(12):
            r = sample_record(card, drug, idx, cfg, rng)
            for f in FIELDS:
                v = r["fields"][f]
                if v is not None:
                    render(f, v)
                for _ in range(3):
                    res = add(f, r, card, rng) if v is None else (change(f, v, card, rng), blur(f, v, card, rng))
            for v_i, style in enumerate(sample_styles(4, rng)):
                sample_spec(r, card, cfg, rng, v_i, style)
    except Exception as e:
        out["errors"].append(f"sampler/operators fail: {type(e).__name__}: {e}")
    filled = [f for f in ("food_timing", "administration", "interactions", "warning_signs", "missed_dose", "max_daily") if card.get(f)]
    if len(filled) < 3:
        out["warnings"].append(f"only {len(filled)} optional fields: {filled}")
    srcless = sum(1 for reg in card["regimens"] if not reg.get("source"))
    if srcless:
        out["warnings"].append(f"{srcless} regimens without a source")
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); args = ap.parse_args()
    cfg = load_cfg()
    res = [check(d, cfg) for d in load_drugs() if not args.only or d["key"] in args.only]
    for r in res:
        state = "FAIL" if r["errors"] else "ok  "
        print(f"{state} {r['drug']:<24} {r.get('status') or '-':<8} " + "; ".join(r["errors"] + r["warnings"])[:300])
    (ROOT / "Results").mkdir(exist_ok=True)
    json.dump(res, open(ROOT / "Results" / "card_check.json", "w"), indent=1)
    n_bad = sum(bool(r["errors"]) for r in res)
    print(f"\n{len(res) - n_bad}/{len(res)} cards pass")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()

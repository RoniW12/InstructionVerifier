"""E0 - word overlap. No model: per-field cue words plus token coverage of the doctor's component.

  python -m teachback.baselines.e0_overlap                    # tune on train, predict val + tests
  python -m teachback.baselines.e0_overlap --splits test_seen

Rule for a field the doctor gave (component c, patient text t):
  coverage  share of c's content tokens (numbers count double) that appear in t
  cue       t contains a word typical of the field ("tablet", "times a day", "alcohol", ...)
  coverage >= hi                                   -> correct
  cue and a flip word (avoid -> "fine") or a number in c missing while the field's numbers differ -> changed
  coverage >= mid, or cue                          -> partial
  otherwise                                        -> omitted
For a field the doctor did not give: cue -> added, else absent.
hi and mid are tuned on train for macro-F1; nothing is fitted on val or test.
"""
from __future__ import annotations

import argparse
import itertools
import re

from ..data import load_rows
from ..metrics import macro_f1
from data_gen.schema import LABELS
from . import write_preds

NUM_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
             "nine": "9", "ten": "10", "twelve": "12", "fourteen": "14", "twenty": "20", "thirty": "30",
             "once": "1", "twice": "2", "single": "1", "half": "0.5", "a couple": "2"}
STOP = set("""a an the to of and or for with in on at it its is are be you your i my me take taking taken
it's that this as if by from do does not no any all each every per time times day days dose doses""".split())

CUES = {
    "strength": r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|milligrams?|micrograms?|units?)\b|\bstrength\b|\bstrong\b",
    "dose_amount": r"\b(?:\d+|one|two|three|half|a|an|some|few)\s+(?:tablets?|pills?|capsules?|caps|tabs?|puffs?|drops?)\b",
    "frequency": r"times? (?:a|per) day|\bdaily\b|every \w+ hours?|\bonce\b|\btwice\b|\bhours?\b|as needed|when i need|regularly",
    "food_timing": r"\bfood\b|\bmeals?\b|\beat(?:ing)?\b|breakfast|dinner|lunch|empty stomach|\bmilk\b|\bdairy\b|bedtime|in the morning",
    "duration": r"\bdays?\b|\bweeks?\b|\bmonths?\b|\buntil\b|\bfinish|\bcourse\b|long term|keep taking|for a while|for some time|stop",
    "administration": r"swallow|\bchew|\bcrush|\bwhole\b|glass of water|upright|lie down|dissolve|applesauce|sprinkle|open the capsule",
    "interactions": r"alcohol|\bdrinks?\b|\bbeer\b|\bwine\b|antacid|grapefruit|coffee|caffeine|aspirin|ibuprofen|nsaid|blood thinner|careful with",
    "warning_signs": r"if i (?:get|have|notice|start)|call (?:the |my )?doctor|emergency|\b911\b|\ber\b|rash|swelling|bleed|warning|signs?\b",
    "missed_dose": r"\bmiss(?:ed)?\b|forg[eo]t|\bskip|double",
    "max_daily": r"no more than|\bmax(?:imum)?\b|\blimit\b|at most|in 24 hours|too many|not more than",
}
FLIP = r"\b(?:fine|okay|ok|no problem|it's alright|is alright|can have|allowed|can chew|can crush|wait and see|wait it out|extra dose|double)\b"
NEG = r"\b(?:avoid|do not|don't|not|no|never|stop)\b"


def norm(t: str) -> str:
    t = t.lower().replace("-", " ")
    for w, d in sorted(NUM_WORDS.items(), key=lambda x: -len(x[0])):
        t = re.sub(rf"\b{w}\b", d, t)
    return t


def toks(t: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+|\d+(?:\.\d+)?", norm(t)) if w not in STOP]


def _stem(w):
    return re.sub(r"(ing|ed|es|s)$", "", w) if len(w) > 4 else w


def coverage(comp: str, text: str) -> float:
    c = toks(comp)
    if not c:
        return 0.0
    t = {_stem(w) for w in toks(text)}
    wts = [2.0 if w[0].isdigit() else 1.0 for w in c]
    return sum(wt for w, wt in zip(c, wts) if _stem(w) in t) / sum(wts)


def features(r: dict) -> dict:
    text, comp, f = norm(r["patient_text"]), r["component"], r["field"]
    cue = bool(re.search(CUES[f], text))
    nums_c = set(re.findall(r"\d+(?:\.\d+)?", norm(comp)))
    nums_t = set(re.findall(r"\d+(?:\.\d+)?", text))
    flip = bool(re.search(NEG, norm(comp))) and bool(re.search(FLIP, text)) if f in ("interactions", "administration", "warning_signs", "missed_dose") else False
    num_mismatch = f in ("strength", "dose_amount", "frequency", "duration", "max_daily") and cue and nums_c and not nums_c <= nums_t
    return {"cue": cue, "cov": coverage(comp, r["patient_text"]) if comp else 0.0, "flip": flip, "num_mismatch": bool(num_mismatch)}


def decide(r: dict, ft: dict, hi: float, mid: float) -> str:
    if not r["component"]:
        return "added" if ft["cue"] else "absent"
    if ft["cov"] >= hi and not ft["flip"]:
        return "correct"
    if ft["flip"] or ft["num_mismatch"]:
        return "changed"
    if ft["cov"] >= mid or ft["cue"]:
        return "partial"
    return "omitted"


def tune(rows: list[dict]) -> tuple[float, float]:
    feats = [features(r) for r in rows]
    main = [(r, f) for r, f in zip(rows, feats) if not r["absent_row"]]
    best = (-1, None)
    for hi, mid in itertools.product([0.5, 0.6, 0.7, 0.8, 0.9], [0.1, 0.2, 0.3, 0.4]):
        if mid >= hi:
            continue
        m = macro_f1([r["label"] for r, _ in main], [decide(r, f, hi, mid) for r, f in main], LABELS)
        best = max(best, (m, (hi, mid)), key=lambda x: x[0])
    print(f"[e0] tuned on train: hi={best[1][0]} mid={best[1][1]} (train macro-F1 {best[0]:.3f})")
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test_seen", "test_heldout"])
    ap.add_argument("--exp", default="e0")
    a = ap.parse_args()
    hi, mid = tune(load_rows("train"))
    for split in a.splits:
        rows = load_rows(split)
        preds = []
        for r in rows:
            ft = features(r)
            preds.append({"pair_id": r["pair_id"], "field": r["field"], "pred": decide(r, ft, hi, mid),
                          "features": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ft.items()}})
        write_preds(a.exp, split, preds)


if __name__ == "__main__":
    main()

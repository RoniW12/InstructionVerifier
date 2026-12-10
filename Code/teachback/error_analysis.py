"""Error analysis for one experiment: errors grouped by likely cause, with counts and real examples.

  python -m teachback.error_analysis --exp e0 --split test_seen
  python -m teachback.error_analysis --exp e2 --split test_seen --examples 3

Writes Results/eval/<exp>/errors_<split>.md (tables + examples) and Visuals/errors_by_operator_<exp>_<split>.png.
Causes are assigned from the data's own metadata (op, operator, noise), not guessed from the text:
  meaning change missed    gold changed, operator alters meaning without new numbers (food_swap, wrong_action ...)
  numeric change missed    gold changed by a numeric operator (x10, count, times_per_day ...)
  vagueness missed         gold partial (vague, subset, some_symptoms, no_action ...)
  false mention            gold omitted, predicted as said (words borrowed from another field or number)
  paraphrase missed        gold correct, predicted omitted/partial (same meaning, different words)
  false alarm              gold correct, predicted changed/added
  invented rule missed     gold added, predicted absent
  other
Examples are drawn at random with a fixed seed (no cherry-picking) and always include a success.
"""
from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict

from data_gen.common import read_jsonl
from . import EVAL_DIR, PRED_DIR
from .data import attach, load_rows
from .report import VISUALS

NUMERIC = {"x10", "div10", "other_strength", "count", "times_per_day", "interval", "shorter", "longer",
           "double_limit", "double_up", "restructure"}


def cause(r: dict) -> str | None:
    g, p = r["label"], r["pred"]
    if g == p:
        return None
    if g == "changed":
        return "numeric change missed" if r.get("operator") in NUMERIC else "meaning change missed"
    if g == "partial":
        return "vagueness missed"
    if g == "omitted":
        return "false mention"
    if g == "correct":
        return "false alarm" if p in ("changed", "added") else "paraphrase missed"
    if g == "added":
        return "invented rule missed"
    return "other"


def run(exp: str, split: str, k: int = 2, seed: int = 0) -> str:
    rows = attach(load_rows(split), read_jsonl(PRED_DIR / exp / f"{split}.jsonl"))
    main = [r for r in rows if not r["absent_row"] and r["pred"] is not None]
    errs = [dict(r, cause=cause(r)) for r in main if r["label"] != r["pred"]]
    by = defaultdict(list)
    for r in errs:
        by[r["cause"]].append(r)
    rng = random.Random(seed)
    md = [f"# Error analysis: {exp} on {split}", "",
          f"{len(main)} rows, {len(errs)} errors ({len(errs) / len(main):.1%}).", "",
          "| Cause | Errors | Share of errors | Most common gold -> pred | Top operators |", "|---|---|---|---|---|"]
    for c, rs in sorted(by.items(), key=lambda x: -len(x[1])):
        gp = Counter(f"{r['label']} -> {r['pred']}" for r in rs).most_common(2)
        ops = Counter(r.get("operator") or r["op"] for r in rs).most_common(3)
        md.append(f"| {c} | {len(rs)} | {len(rs) / len(errs):.0%} | {', '.join(f'{a} ({n})' for a, n in gp)} | "
                  f"{', '.join(f'{a} ({n})' for a, n in ops)} |")
    md += ["", "## Miss rate by operator (gold changed / partial / added)", "", "| Gold | Operator | n | Missed |", "|---|---|---|---|"]
    op_rates = []
    for g in ("changed", "partial", "added"):
        rs = [r for r in main if r["label"] == g]
        n = Counter(r.get("operator") for r in rs)
        m = Counter(r.get("operator") for r in rs if r["pred"] != g)
        for o, c in n.most_common():
            if c >= 8:
                md.append(f"| {g} | {o} | {c} | {m[o] / c:.0%} |")
                op_rates.append((f"{g}:{o}", m[o] / c, c))
    md += ["", "## Accuracy by noise", "", "| Noise | n | Accuracy |", "|---|---|---|"]
    for nz in sorted({x for r in main for x in r["noise"]}) + ["(none)"]:
        rs = [r for r in main if (nz in r["noise"]) or (nz == "(none)" and not r["noise"])]
        md.append(f"| {nz} | {len(rs)} | {sum(r['label'] == r['pred'] for r in rs) / len(rs):.1%} |")
    md += ["", "## Examples (random, seed fixed)", ""]
    for c, rs in sorted(by.items(), key=lambda x: -len(x[1])):
        md.append(f"### {c}")
        for r in rng.sample(rs, min(k, len(rs))):
            md.append(_example(r))
    ok = [r for r in main if r["label"] == r["pred"] and r["label"] in ("changed", "partial")]
    if ok:
        md.append("### success (for contrast)")
        md += [_example(r) for r in rng.sample(ok, min(k, len(ok)))]
    out = EVAL_DIR / exp / f"errors_{split}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    _figure(op_rates, exp, split)
    print(f"-> {out}")
    return "\n".join(md)


def _example(r: dict) -> str:
    return (f"- **{r['field']}** · doctor: `{r['component'] or '(none)'}` · gold **{r['label']}** "
            f"({r.get('operator') or r['op']}) · predicted **{r['pred']}** · noise {r['noise'] or '-'}\n"
            f"  > {r['patient_text']}\n")


def _figure(op_rates, exp, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    VISUALS.mkdir(exist_ok=True)
    op_rates = sorted(op_rates, key=lambda x: x[1])
    color = {"changed": "#c0504d", "partial": "#c9a227", "added": "#5b7fb8"}
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(op_rates) + 1))
    ax.barh(range(len(op_rates)), [x[1] for x in op_rates], color=[color[x[0].split(":")[0]] for x in op_rates])
    ax.set_yticks(range(len(op_rates)), [f"{x[0]}  (n={x[2]})" for x in op_rates], fontsize=8)
    ax.set_xlim(0, 1), ax.set_xlabel("share missed")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"{exp}: missed errors by operator ({split})")
    plt.tight_layout(), plt.savefig(VISUALS / f"errors_by_operator_{exp}_{split}.png", dpi=180), plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, nargs="+")
    ap.add_argument("--split", default="test_seen")
    ap.add_argument("--examples", type=int, default=2)
    a = ap.parse_args()
    for e in a.exp:
        run(e, a.split, a.examples)


if __name__ == "__main__":
    main()

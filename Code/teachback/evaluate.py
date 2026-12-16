"""Score one experiment's predictions on one or more splits.

  python -m teachback.evaluate --exp e0 --splits val test_seen test_heldout
  python -m teachback.evaluate --exp e3a_s13 --splits test_seen --sensitivity

Reads   Results/predictions/<exp>/<split>.jsonl   (one line per row: pair_id, field, pred[, probs])
Writes  Results/eval/<exp>/<split>.json            (all metrics; see metrics.py)
`--rows-dir` points at another rows folder (the human set: Data/human/rows).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_gen.common import read_jsonl
from . import EVAL_DIR, PRED_DIR, load_eval_cfg
from .data import attach, load_rows
from .metrics import (bootstrap_macro_f1, classification, pair_scores, robustness, safety, score_agreement,
                      slices, weight_sensitivity)


def evaluate(rows: list[dict], sensitivity: bool = False, boot: int = 300) -> dict:
    ps = pair_scores(rows)
    out = {"classification": classification(rows), "safety": safety(rows, load_eval_cfg()),
           "score": score_agreement(ps), "robustness": robustness(ps), "slices": slices(rows)}
    if boot:
        out["classification"]["macro_f1_ci95"] = bootstrap_macro_f1(rows, n=boot)
    if sensitivity:
        out["weight_sensitivity"] = weight_sensitivity(ps)
    return out


def run(exp: str, splits: list[str], sensitivity=False, rows_dir=None, boot=300) -> dict:
    res = {}
    for split in splits:
        pf = PRED_DIR / exp / f"{split}.jsonl"
        preds = read_jsonl(pf)
        if not preds:
            print(f"[{exp}/{split}] no predictions at {pf}, skipped")
            continue
        rows = attach(load_rows(split, rows_dir=Path(rows_dir) if rows_dir else None), preds)
        res[split] = evaluate(rows, sensitivity, boot)
        res[split]["exp"], res[split]["split"] = exp, split
        out = EVAL_DIR / exp / f"{split}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res[split], indent=1), encoding="utf-8")
        c, s, sc = res[split]["classification"], res[split]["safety"], res[split]["score"]
        print(f"[{exp}/{split}] macro-F1 {c['macro_f1']:.3f} {c.get('macro_f1_ci95', '')}  per-component {c['macro_f1_per_component']:.3f}"
              f"  dangerous miss {s['dangerous_miss_rate']:.3f} (n={s['dangerous_n']})"
              f"  omission miss {s['omission_miss_rate']:.3f}  over-flag {s['over_flag_rate']:.3f}"
              f"  score spearman {sc.get('spearman', float('nan')):.3f} QWK {sc.get('qwk_bands', float('nan')):.3f}"
              f"  coverage {c['coverage']:.2f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, nargs="+")
    ap.add_argument("--splits", nargs="+", default=["val", "test_seen", "test_heldout"])
    ap.add_argument("--sensitivity", action="store_true", help="weight sensitivity (+-20%% category weights)")
    ap.add_argument("--rows-dir", default=None)
    ap.add_argument("--boot", type=int, default=300, help="bootstrap resamples for the macro-F1 interval (0 = off)")
    a = ap.parse_args()
    for e in a.exp:
        run(e, a.splits, a.sensitivity, a.rows_dir, a.boot)


if __name__ == "__main__":
    main()

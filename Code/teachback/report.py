"""Summary table and figures over every evaluated experiment (for the interim and final slides).

  python -m teachback.report                 # all experiments in Results/eval
  python -m teachback.report --gold-only     # just the gold score distribution (no model needed)

Writes Results/eval/summary.md, summary.json and Visuals/*.png. Experiments named <base>_s<seed>
(e3a_s13, e3a_s42, ...) are also averaged into <base> (mean +- std over seeds), as the proposal asks.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict

import numpy as np

from data_gen.common import ROOT
from data_gen.schema import FIELDS, LABELS
from . import EVAL_DIR
from .data import EVAL_LABELS, load_rows
from .metrics import _labels_for_score
from .scoring import BANDS, score

VISUALS = ROOT / "Visuals"
SPLIT_ORDER = ["val", "test_seen", "test_heldout", "human"]
COLS = [("macro_f1", "classification", "Macro-F1"), ("macro_f1_per_component", "classification", "Macro-F1 / comp."),
        ("dangerous_miss_rate", "safety", "Dangerous miss"), ("omission_miss_rate", "safety", "Omission miss"),
        ("over_flag_rate", "safety", "Over-flag"), ("spearman", "score", "Score Spearman"),
        ("mae", "score", "Score MAE"), ("qwk_bands", "score", "Band QWK")]


def load_all() -> dict:
    res = defaultdict(dict)
    for f in sorted(EVAL_DIR.glob("*/*.json")):
        res[f.parent.name][f.stem] = json.loads(f.read_text(encoding="utf-8"))
    return res


def seed_average(res: dict) -> dict:
    groups = defaultdict(list)
    for exp in res:
        m = re.fullmatch(r"(.+)_s\d+", exp)
        if m:
            groups[m.group(1)].append(exp)
    agg = {}
    for base, exps in groups.items():
        for split in {s for e in exps for s in res[e]}:
            vals = {}
            for key, sec, _ in COLS:
                xs = [res[e][split][sec].get(key) for e in exps if split in res[e]]
                xs = [x for x in xs if x is not None and not np.isnan(x)]
                if xs:
                    vals[key] = (float(np.mean(xs)), float(np.std(xs)), len(xs))
            agg.setdefault(base, {})[split] = vals
    return agg


def table(res: dict, agg: dict) -> str:
    lines = ["| Experiment | Split | " + " | ".join(c[2] for c in COLS) + " |",
             "|---|---|" + "---|" * len(COLS)]
    for exp in sorted(res):
        if re.fullmatch(r".+_s\d+", exp):
            continue
        for split in sorted(res[exp], key=lambda s: SPLIT_ORDER.index(s) if s in SPLIT_ORDER else 9):
            r = res[exp][split]
            lines.append(f"| {exp} | {split} | " + " | ".join(_fmt(r[sec].get(k)) for k, sec, _ in COLS) + " |")
    for base in sorted(agg):
        for split in sorted(agg[base], key=lambda s: SPLIT_ORDER.index(s) if s in SPLIT_ORDER else 9):
            v = agg[base][split]
            n = max((x[2] for x in v.values()), default=0)
            lines.append(f"| {base} ({n} seeds) | {split} | " +
                         " | ".join(f"{v[k][0]:.3f} ± {v[k][1]:.3f}" if k in v else "–" for k, _, _ in COLS) + " |")
    return "\n".join(lines)


def _fmt(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def figures(res: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    VISUALS.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    exps = [e for e in sorted(res) if not re.fullmatch(r".+_s\d+", e) or e.endswith("_s13")]
    split = "test_seen"
    have = [e for e in exps if split in res[e]]
    if have:   # per-field macro-F1, one bar group per field
        fig, ax = plt.subplots(figsize=(10, 4))
        w = 0.8 / len(have)
        for i, e in enumerate(have):
            pf = res[e][split]["classification"]["per_field"]
            ax.bar(np.arange(len(FIELDS)) + i * w, [pf.get(f, {}).get("macro_f1", 0) for f in FIELDS], w, label=e)
        ax.set_xticks(np.arange(len(FIELDS)) + w * (len(have) - 1) / 2, FIELDS, rotation=30, ha="right")
        ax.set_ylabel("macro-F1"), ax.set_ylim(0, 1), ax.legend(frameon=False, ncol=len(have))
        ax.set_title(f"Macro-F1 per field ({split})")
        plt.tight_layout(), plt.savefig(VISUALS / f"f1_per_field_{split}.png", dpi=180), plt.close()
    for e in have:   # confusion matrix, row-normalised
        cm = np.array(res[e][split]["classification"]["confusion"]["matrix"], float)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(5.6, 4.2))
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{cmn[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > .6 else "black")
        ax.set_xticks(range(len(EVAL_LABELS)), EVAL_LABELS, rotation=30, ha="right"), ax.set_yticks(range(len(LABELS)), LABELS)
        ax.set_xlabel("predicted"), ax.set_ylabel("gold"), ax.set_title(f"{e} – {split}")
        plt.tight_layout(), plt.savefig(VISUALS / f"confusion_{e}_{split}.png", dpi=180), plt.close()
    if have:   # safety KPIs
        keys = [("dangerous_miss_rate", "dangerous miss"), ("omission_miss_rate", "omission miss"), ("over_flag_rate", "over-flag")]
        fig, ax = plt.subplots(figsize=(7, 3.4))
        w = 0.8 / len(have)
        for i, e in enumerate(have):
            s = res[e][split]["safety"]
            ax.bar(np.arange(3) + i * w, [s[k] for k, _ in keys], w, label=e)
        ax.set_xticks(np.arange(3) + w * (len(have) - 1) / 2, [n for _, n in keys]), ax.set_ylim(0, 1)
        ax.set_ylabel("rate (lower is better)"), ax.legend(frameon=False, ncol=len(have)), ax.set_title(f"Safety KPIs ({split})")
        plt.tight_layout(), plt.savefig(VISUALS / f"safety_{split}.png", dpi=180), plt.close()


def gold_scores():
    """Distribution of the gold safety score per split, straight from the labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    VISUALS.mkdir(exist_ok=True)
    out = {}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3), sharey=True)
    for ax, split in zip(axes, SPLIT_ORDER[:3] + ["train"]):
        rows = load_rows(split)
        by = defaultdict(list)
        for r in rows:
            by[r["pair_id"]].append(r)
        s = [score(_labels_for_score(rs, "label")) for rs in by.values()]
        sc = [x["score"] for x in s]
        out[split] = {"n": len(s), "mean": float(np.mean(sc)), "band_share": {b: sum(x["band"] == b for x in s) / len(s) for b in BANDS},
                      "capped_share": sum(x["capped"] is not None for x in s) / len(s)}
        ax.hist(sc, bins=20, range=(0, 100), color="#3b5b8c")
        for t in (50, 85):
            ax.axvline(t, color="#c0504d", lw=1, ls="--")
        ax.set_title(f"{split} (n={len(s)})"), ax.set_xlabel("gold safety score")
    axes[0].set_ylabel("patient texts")
    plt.tight_layout(), plt.savefig(VISUALS / "gold_score_distribution.png", dpi=180), plt.close()
    (EVAL_DIR / "gold_scores.json").parent.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "gold_scores.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold-only", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    g = gold_scores() if not a.no_figures else {}
    for k, v in g.items():
        print(f"gold {k}: mean {v['mean']:.1f}, bands {({b: round(x, 3) for b, x in v['band_share'].items()})}, capped {v['capped_share']:.2f}")
    if a.gold_only:
        return
    res = load_all()
    res.pop("gold_scores", None)
    agg = seed_average(res)
    md = "# Results summary\n\nGenerated by `python -m teachback.report`.\n\n" + table(res, agg) + "\n"
    (EVAL_DIR / "summary.md").write_text(md, encoding="utf-8")
    (EVAL_DIR / "summary.json").write_text(json.dumps({"seed_average": agg}, indent=1), encoding="utf-8")
    print(md)
    if not a.no_figures:
        figures(res)


if __name__ == "__main__":
    main()

"""Metrics from the proposal (slide 5): macro-F1 per component, dangerous and omission misses,
over-flag rate, score agreement (Spearman, MAE, QWK on bands), robustness and weight sensitivity.
numpy only, so it runs anywhere the data pipeline runs.

Rows carry `label` (gold) and `pred`. Absent rows (label "absent") are used only for
added-vs-absent detection; every other metric uses the original rows, as on the data slides.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict

import numpy as np

from data_gen.schema import FIELDS, LABELS
from . import load_eval_cfg
from .data import EVAL_LABELS
from .scoring import BANDS, cfg as score_cfg, perturbed, score

FLAGS = {"changed", "added"}


def prf(gold: list[str], pred: list[str], label: str) -> tuple[float, float, float, int]:
    tp = sum(g == label and p == label for g, p in zip(gold, pred))
    fp = sum(g != label and p == label for g, p in zip(gold, pred))
    fn = sum(g == label and p != label for g, p in zip(gold, pred))
    p_ = tp / (tp + fp) if tp + fp else 0.0
    r_ = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0
    return p_, r_, f, tp + fn


def macro_f1(gold: list[str], pred: list[str], labels: list[str] | None = None) -> float:
    """Mean F1 over the gold labels that occur (a label absent from gold is not averaged in)."""
    labels = [l for l in (labels or sorted(set(gold))) if l in set(gold)]
    return float(np.mean([prf(gold, pred, l)[2] for l in labels])) if labels else float("nan")


def confusion(gold: list[str], pred: list[str], rows=LABELS, cols=EVAL_LABELS) -> list[list[int]]:
    c = Counter(zip(gold, pred))
    return [[c[(g, p)] for p in cols] for g in rows]


def classification(rows: list[dict]) -> dict:
    main = [r for r in rows if not r.get("absent_row") and r.get("pred") is not None]
    g, p = [r["label"] for r in main], [r["pred"] for r in main]
    per_label = {l: dict(zip(("precision", "recall", "f1", "support"), prf(g, p, l))) for l in LABELS}
    per_field = {}
    for f in FIELDS:
        rs = [r for r in main if r["field"] == f]
        if rs:
            per_field[f] = {"macro_f1": macro_f1([r["label"] for r in rs], [r["pred"] for r in rs], LABELS),
                            "accuracy": float(np.mean([r["label"] == r["pred"] for r in rs])), "n": len(rs)}
    # added vs absent: rows whose field the doctor did not give
    empty = [r for r in rows if not r.get("component") and r.get("pred") is not None]
    ge, pe = [r["label"] for r in empty], ["added" if r["pred"] == "added" else "absent" for r in empty]
    out = {"n": len(main), "coverage": len(main) / max(1, sum(not r.get("absent_row") for r in rows)),
           "macro_f1": macro_f1(g, p, LABELS),
           "macro_f1_per_component": float(np.mean([v["macro_f1"] for v in per_field.values()])) if per_field else float("nan"),
           "accuracy": float(np.mean([a == b for a, b in zip(g, p)])) if main else float("nan"),
           "per_label": per_label, "per_field": per_field,
           "confusion": {"rows": LABELS, "cols": EVAL_LABELS, "matrix": confusion(g, p)}}
    if empty:
        pr, rc, f, n = prf(ge, pe, "added")
        out["added_vs_absent"] = {"precision": pr, "recall": rc, "f1": f, "n_added": n, "n_absent": ge.count("absent")}
    return out


def safety(rows: list[dict], c: dict | None = None) -> dict:
    c = c or load_eval_cfg()
    crit, danger_ops = set(c["score"]["critical_fields"]), set(c["dangerous_operators"])
    main = [r for r in rows if not r.get("absent_row") and r.get("pred") is not None]

    def dangerous(r):
        return r["label"] in FLAGS and ((r["label"] == "changed" and r["field"] in crit) or r.get("operator") in danger_ops)

    d = [r for r in main if dangerous(r)]
    om = [r for r in main if r["label"] == "omitted" and r["field"] in crit]
    ok = [r for r in main if r["label"] == "correct"]
    rate = lambda xs, cond: (sum(cond(x) for x in xs) / len(xs)) if xs else float("nan")
    by_op = defaultdict(lambda: [0, 0])
    for r in d:
        by_op[r.get("operator") or r["field"]][0] += 1
        by_op[r.get("operator") or r["field"]][1] += r["pred"] not in FLAGS
    return {
        "dangerous_n": len(d),
        "dangerous_miss_rate": rate(d, lambda r: r["pred"] not in FLAGS),       # not flagged as an error
        "dangerous_silent_rate": rate(d, lambda r: r["pred"] == "correct"),     # judged correct
        "dangerous_misses_by_operator": {k: {"n": n, "missed": m} for k, (n, m) in sorted(by_op.items())},
        "omission_critical_n": len(om),
        "omission_miss_rate": rate(om, lambda r: r["pred"] in ("correct", "partial")),
        "over_flag_rate": rate(ok, lambda r: r["pred"] in FLAGS),                # correct called an error
    }


def _ranks(x: np.ndarray) -> np.ndarray:
    order = x.argsort(kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):                    # average ranks for ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


def qwk(a: list[int], b: list[int], k: int) -> float:
    """Quadratic weighted kappa for ordinal classes 0..k-1."""
    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[x, y] += 1
    if o.sum() == 0:
        return float("nan")
    w = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    den = (w * e).sum()
    return float(1 - (w * o).sum() / den) if den else float("nan")


def _labels_for_score(rs: list[dict], key: str) -> dict[str, str]:
    """Labels of one text as the score sees them. On an instruction field `absent` means omitted and
    `added` means changed; on a field the doctor did not give only `added` counts (it adds a wrong rule)."""
    out = {}
    for r in rs:
        l = r[key]
        if r.get("component"):
            out[r["field"]] = {"absent": "omitted", "added": "changed"}.get(l, l)
        elif l == "added":
            out[r["field"]] = "added"
    return out


def pair_scores(rows: list[dict], c: dict | None = None) -> list[dict]:
    """Gold and predicted score per patient text, for texts with a prediction on every instruction field."""
    by_pair = defaultdict(list)
    for r in rows:
        by_pair[r["pair_id"]].append(r)
    out = []
    for pid, rs in by_pair.items():
        if any(r.get("pred") is None for r in rs if r.get("component")):
            continue
        rs = [r for r in rs if r.get("pred") is not None or r.get("component")]
        gl, pl = _labels_for_score(rs, "label"), _labels_for_score(rs, "pred")
        if not gl:
            continue
        out.append({"pair_id": pid, "record_id": rs[0]["record_id"], "gold": score(gl, c), "pred": score(pl, c),
                    "gold_labels": gl, "pred_labels": pl})
    return out


def score_agreement(ps: list[dict]) -> dict:
    if not ps:
        return {}
    g = [p["gold"]["score"] for p in ps]
    q = [p["pred"]["score"] for p in ps]
    gb = [BANDS.index(p["gold"]["band"]) for p in ps]
    qb = [BANDS.index(p["pred"]["band"]) for p in ps]
    bc = Counter(zip(gb, qb))
    gold_reteach = [p for p in ps if p["gold"]["band"] == "re-teach"]
    return {"n_pairs": len(ps), "spearman": spearman(g, q), "mae": float(np.mean(np.abs(np.subtract(g, q)))),
            "qwk_bands": qwk(gb, qb, 3), "band_accuracy": float(np.mean([a == b for a, b in zip(gb, qb)])),
            "band_confusion": {"rows_gold": BANDS, "cols_pred": BANDS,
                               "matrix": [[bc[(i, j)] for j in range(3)] for i in range(3)]},
            # the KPI in score form: a text that needs re-teaching but is called "understood"
            "reteach_called_understood": (sum(p["pred"]["band"] == "understood" for p in gold_reteach) / len(gold_reteach))
            if gold_reteach else float("nan"),
            "gold_band_share": {b: gb.count(i) / len(gb) for i, b in enumerate(BANDS)}}


def robustness(ps: list[dict]) -> dict:
    """Same meaning -> same score: texts of one record with identical gold labels should score the same."""
    groups = defaultdict(list)
    for p in ps:
        groups[(p["record_id"], tuple(sorted(p["gold_labels"].items())))].append(p["pred"]["score"])
    g = [v for v in groups.values() if len(v) > 1]
    return {"n_groups": len(g), "n_texts": sum(map(len, g)),
            "mean_within_group_sd": float(np.mean([np.std(v) for v in g])) if g else float("nan"),
            "share_groups_same_band": float(np.mean([len({_band(s) for s in v}) == 1 for v in g])) if g else float("nan")}


def _band(s):
    from .scoring import band
    return band(s)


def weight_sensitivity(ps: list[dict], n: int = 200, spread: float = 0.2, seed: int = 0) -> dict:
    """Rescore gold and predicted labels under randomly perturbed category weights (+-spread)."""
    rng, base = random.Random(seed), score_cfg()
    base_gold = [p["gold"]["score"] for p in ps]
    rho, band_same, pred_rho = [], [], []
    for _ in range(n):
        c2 = perturbed(base, rng, spread)
        gs = [score(p["gold_labels"], c2) for p in ps]
        qs = [score(p["pred_labels"], c2)["score"] for p in ps]
        rho.append(spearman(base_gold, [x["score"] for x in gs]))
        band_same.append(np.mean([x["band"] == p["gold"]["band"] for x, p in zip(gs, ps)]))
        pred_rho.append(spearman([x["score"] for x in gs], qs))
    q = lambda xs: [float(np.nanpercentile(xs, 5)), float(np.nanpercentile(xs, 95))]
    return {"n": n, "spread": spread, "gold_rank_stability_spearman_p5_p95": q(rho),
            "gold_band_unchanged_p5_p95": q(band_same), "model_vs_gold_spearman_p5_p95": q(pred_rho)}


def bootstrap_macro_f1(rows: list[dict], n: int = 300, seed: int = 0) -> list[float]:
    """95% interval for macro-F1, resampling whole records (the 8 texts of a record move together)."""
    main = [r for r in rows if not r.get("absent_row") and r.get("pred") is not None]
    by_rec = defaultdict(list)
    for r in main:
        by_rec[r["record_id"]].append((r["label"], r["pred"]))
    recs, rng, vals = list(by_rec), np.random.default_rng(seed), []
    for _ in range(n):
        pick = rng.choice(len(recs), len(recs), replace=True)
        gp = [x for i in pick for x in by_rec[recs[i]]]
        vals.append(macro_f1([a for a, _ in gp], [b for _, b in gp], LABELS))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else []


def slices(rows: list[dict]) -> dict:
    """Accuracy by noise operator, speaker style, generator and change operator: for error analysis."""
    main = [r for r in rows if not r.get("absent_row") and r.get("pred") is not None]
    out: dict = {}

    def acc(key_fn, name):
        d = defaultdict(lambda: [0, 0])
        for r in main:
            for k in key_fn(r):
                d[k][0] += 1
                d[k][1] += r["label"] == r["pred"]
        out[name] = {k: {"n": n, "accuracy": c / n} for k, (n, c) in sorted(d.items())}

    acc(lambda r: r.get("noise") or ["(none)"], "noise")
    acc(lambda r: [f"{k}={v}" for k, v in (r.get("style") or {}).items()], "style")
    acc(lambda r: [r.get("gen_model") or "?"], "generator")
    acc(lambda r: [f"{r['op']}:{r.get('operator') or '-'}"], "op_operator")
    return out

"""EDA additions for the interim slides (task 5): text lengths, missing fields, label co-occurrence, hard examples.

  python -m teachback.eda            # needs Data/; hard examples also use Results/predictions/{e0,e1,e2}

Writes Results/eda/eda.json, Results/eda/eda.md and Visuals/eda_*.png.
Hard examples come from test_seen rows that all three baselines got wrong; no threshold or model choice is
made from them, so looking at test_seen here does not leak into development.
"""
from __future__ import annotations

import json
import textwrap
from collections import Counter

import numpy as np

from data_gen.common import DATA, ROOT, read_jsonl
from data_gen.schema import FIELDS, LABELS
from .data import SPLITS, load_rows, records

OUT = ROOT / "Results" / "eda"
VISUALS = ROOT / "Visuals"
EXPS = ["e0", "e1", "e2"]
INK, MUTED, BLUE, RED = "#222222", "#6b6b6b", "#3b5b8c", "#c0504d"


def words(t: str) -> int:
    return len(t.split())


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color="#e6e6e6", lw=.6)
    ax.set_axisbelow(True)


def lengths(pairs: list[dict], plt) -> dict:
    pat = np.array([words(p["text"]) for p in pairs])
    doc = np.array([words(p["doctor_text"]) for p in pairs])
    by_len = {k: [words(p["text"]) for p in pairs if p["style"].get("length") == k] for k in ("short", "medium", "long")}
    by_len = {k: v for k, v in by_len.items() if v}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [3, 2]})
    bins = np.arange(0, max(pat.max(), doc.max()) + 10, 10)
    a.hist(doc, bins=bins, color=MUTED, alpha=.45, label=f"Doctor (mean {doc.mean():.0f})")
    a.hist(pat, bins=bins, color=BLUE, alpha=.75, label=f"Patient (mean {pat.mean():.0f})", rwidth=.85)
    a.set_xlabel("words per text", color=INK); a.set_ylabel("texts", color=INK)
    a.legend(frameon=False, fontsize=9); _style(a)
    a.set_title("Text length", loc="left", fontsize=11, color=INK)
    b.boxplot(list(by_len.values()), widths=.5, showfliers=False,
              medianprops={"color": RED, "lw": 2}, boxprops={"color": MUTED}, whiskerprops={"color": MUTED},
              capprops={"color": MUTED})
    b.set_xticks(range(1, len(by_len) + 1), list(by_len))  # works on old and new matplotlib
    b.set_ylabel("patient words", color=INK); _style(b)
    b.set_title("Patient length by requested style", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(VISUALS / "eda_lengths.png", dpi=160); plt.close(fig)
    q = lambda x: {"min": int(x.min()), "p50": int(np.median(x)), "mean": round(float(x.mean()), 1),
                   "p95": int(np.percentile(x, 95)), "max": int(x.max())}
    return {"patient": q(pat), "doctor": q(doc),
            "patient_by_style": {k: q(np.array(v)) for k, v in by_len.items()},
            "max_tokens_note": "p95 patient+doctor fits easily in max_length 384"}


def missing(plt) -> dict:
    recs = list(records().values())
    have = {f: sum(r["fields"].get(f) is not None for r in recs) for f in FIELDS}
    n = len(recs)
    absent = {s: sum(1 for r in load_rows(s) if r["absent_row"]) for s in SPLITS}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    order = sorted(FIELDS, key=lambda f: -have[f])
    share = [have[f] / n for f in order]
    ax.barh(range(len(order)), share, color=BLUE, height=.6)
    ax.barh(range(len(order)), [1 - s for s in share], left=share, color="#dcdcdc", height=.6)
    for i, s in enumerate(share):
        ax.text(s - .01 if s > .15 else s + .01, i, f"{s:.0%}", va="center", ha="right" if s > .15 else "left",
                fontsize=8, color="white" if s > .15 else INK)
    ax.set_yticks(range(len(order)), order); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel("share of doctor records that give the field (grey = not given)", color=INK)
    _style(ax); ax.grid(False)
    ax.set_title(f"Which fields the doctor gives ({n} records)", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(VISUALS / "eda_missing_fields.png", dpi=160); plt.close(fig)
    return {"records": n, "field_present_share": {f: round(have[f] / n, 3) for f in FIELDS},
            "absent_rows_per_split": absent, "absent_rows_total": sum(absent.values())}


def cooccurrence(pairs: list[dict], plt) -> dict:
    """Per text: which labels occur. Cell (a, b) = share of texts with label a that also have label b."""
    sets = [set(p["labels"].values()) for p in pairs]
    k = len(LABELS)
    has = np.array([[lab in s for lab in LABELS] for s in sets], dtype=float)
    both = has.T @ has
    cond = both / np.maximum(np.diag(both)[:, None], 1)
    errs = Counter(sum(v != "correct" for v in p["labels"].values()) for p in pairs)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.1]})
    a.imshow(cond, cmap="Blues", vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            a.text(j, i, f"{cond[i, j]:.0%}", ha="center", va="center", fontsize=8,
                   color="white" if cond[i, j] > .6 else INK)
    a.set_xticks(range(k), LABELS, rotation=30, fontsize=9); a.set_yticks(range(k), LABELS, fontsize=9)
    a.set_xlabel("...also has", color=INK); a.set_ylabel("texts with", color=INK)
    a.set_title("Label co-occurrence within a text", loc="left", fontsize=11, color=INK)
    xs = sorted(errs)
    b.bar(xs, [errs[x] for x in xs], color=BLUE, width=.7)
    b.set_xticks(xs); b.set_xlabel("fields not 'correct' in the text", color=INK); b.set_ylabel("texts", color=INK)
    _style(b); b.set_title("Errors per patient text", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(VISUALS / "eda_cooccurrence.png", dpi=160); plt.close(fig)
    combos = Counter(tuple(sorted(s - {"correct"})) for s in sets)
    return {"conditional": {a_: {b_: round(float(cond[i, j]), 3) for j, b_ in enumerate(LABELS)}
                            for i, a_ in enumerate(LABELS)},
            "errors_per_text": {int(x): errs[x] for x in xs},
            "mean_errors_per_text": round(sum(x * c for x, c in errs.items()) / len(pairs), 2),
            "top_error_combos": [[list(c), n] for c, n in combos.most_common(6)]}


def hard_examples(split: str = "test_seen", n: int = 3) -> dict:
    preds = {}
    for e in EXPS:
        f = ROOT / "Results" / "predictions" / e / f"{split}.jsonl"
        if not f.exists():
            return {"skipped": f"no predictions for {e}"}
        preds[e] = {(p["pair_id"], p["field"]): p["pred"] for p in read_jsonl(f)}
    rows = [r for r in load_rows(split, with_absent=False)]
    scored = [r for r in rows if all((r["pair_id"], r["field"]) in preds[e] for e in EXPS)]
    hard = [r for r in scored if all(preds[e][(r["pair_id"], r["field"])] != r["label"] for e in EXPS)]
    by_label = Counter(r["label"] for r in hard)
    by_op = Counter(f'{r["op"]}:{r.get("operator") or "-"}' for r in hard)
    # one example per gold label, shortest text first so it fits on a slide
    picked, seen = [], set()
    for r in sorted(hard, key=lambda r: words(r["patient_text"])):
        if r["label"] not in seen:
            seen.add(r["label"]); picked.append(r)
        if len(picked) == n:
            break
    ex = [{"pair_id": r["pair_id"], "field": r["field"], "gold": r["label"], "op": r["op"],
           "operator": r.get("operator"), "doctor_says": r["component"], "patient_text": r["patient_text"],
           **{e: preds[e][(r["pair_id"], r["field"])] for e in EXPS}} for r in picked]
    return {"split": split, "rows_scored_by_all": len(scored), "all_three_wrong": len(hard),
            "all_three_wrong_share": round(len(hard) / max(len(scored), 1), 4),
            "by_gold_label": dict(by_label.most_common()), "by_op": dict(by_op.most_common(8)), "examples": ex}


def dropped() -> dict:
    d = list(read_jsonl(DATA / "patient_dropped.jsonl"))
    ops = Counter()
    for p in d:
        for f in p.get("mismatches") or []:   # "field: op <op>, expected ..., verifier read ..."
            head = f.split(",")[0]
            ops[head.split(" op ")[-1].strip() if " op " in head else "?"] += 1
    return {"dropped_texts": len(d), "mismatched_fields_by_intended_op": dict(ops.most_common())}


def write_md(res: dict):
    L, m, c, h = res["lengths"], res["missing"], res["cooccurrence"], res["hard"]
    out = ["# EDA additions (interim, task 5)", "",
           "## Text length", f"Patient: median {L['patient']['p50']}, mean {L['patient']['mean']}, "
           f"p95 {L['patient']['p95']}, max {L['patient']['max']} words. Doctor: median {L['doctor']['p50']}, "
           f"max {L['doctor']['max']}. Figure: `Visuals/eda_lengths.png`.", "",
           "## Missing fields (doctor did not give the field)",
           "| field | given in records |", "|---|---|",
           *[f"| {f} | {v:.0%} |" for f, v in m["field_present_share"].items()], "",
           f"Absent rows (field not given, patient silent): {m['absent_rows_total']} "
           f"({', '.join(f'{k} {v}' for k, v in m['absent_rows_per_split'].items())}). "
           "Figure: `Visuals/eda_missing_fields.png`.", "",
           "## Label co-occurrence",
           f"Mean non-correct fields per text: {c['mean_errors_per_text']}. Errors per text: "
           f"{c['errors_per_text']}. Most common error combinations: "
           + "; ".join(f"{'+'.join(k) or 'none'} ({n})" for k, n in c["top_error_combos"]) + ".",
           "Figure: `Visuals/eda_cooccurrence.png`.", ""]
    if "examples" in h:
        out += ["## Hard examples (all of E0, E1, E2 wrong on test_seen)",
                f"{h['all_three_wrong']} of {h['rows_scored_by_all']} rows ({h['all_three_wrong_share']:.1%}). "
                f"By gold label: {h['by_gold_label']}. By op: {h['by_op']}.", ""]
        for e in h["examples"]:
            out += [f"### {e['pair_id']} / {e['field']}: gold **{e['gold']}** ({e['op']}:{e['operator'] or '-'})",
                    f"- Doctor: {e['doctor_says'] or '(not given)'}",
                    f"- Patient: {textwrap.shorten(e['patient_text'], 400)}",
                    f"- Predicted: E0 {e['e0']}, E1 {e['e1']}, E2 {e['e2']}", ""]
    out += ["## Dropped by the read-back verifier", f"{res['dropped']['dropped_texts']} texts; mismatched fields "
            f"by intended op: {res['dropped']['mismatched_fields_by_intended_op']}."]
    (OUT / "eda.md").write_text("\n".join(out) + "\n", encoding="utf-8")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True); VISUALS.mkdir(exist_ok=True)
    pairs = list(read_jsonl(DATA / "patient.jsonl"))
    res = {"lengths": lengths(pairs, plt), "missing": missing(plt), "cooccurrence": cooccurrence(pairs, plt),
           "hard": hard_examples(), "dropped": dropped()}
    (OUT / "eda.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    write_md(res)
    print((OUT / "eda.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

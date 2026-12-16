"""Inter-annotator agreement, adjudication, and the human test set.

  python -m human_set.agreement --a Data/human/annotator_A.xlsx --b Data/human/annotator_B.xlsx
  python -m human_set.agreement --a Data/human/synthetic_A.xlsx --b Data/human/synthetic_B.xlsx --synthetic
  python -m human_set.agreement --a ... --b ... --adjudicated Data/human/disagreements.csv

Writes Results/human_agreement[_synthetic].json, Data/human/disagreements.csv (fill `final`), and with
--adjudicated the human test set as Data/human/rows/human.jsonl (rows format, split "human").
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter

import numpy as np

from data_gen.common import ROOT, write_jsonl
from data_gen.schema import FIELD_NAMES, FIELDS
from teachback.data import EVAL_LABELS, pairs, records
from .make_kit import HUMAN, read_xlsx


def kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two raters over the same items."""
    if not a:
        return float("nan")
    po = np.mean([x == y for x, y in zip(a, b)])
    ca, cb, n = Counter(a), Counter(b), len(a)
    pe = sum(ca[l] * cb[l] for l in set(a) | set(b)) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def load(path) -> dict[tuple, dict]:
    out = {}
    for r in read_xlsx(path):
        lab = (r.get("label") or "").strip().lower()
        out[(r["text_id"], r["field"])] = dict(r, label=lab if lab in EVAL_LABELS else "")
    return out


def report(a: dict, b: dict, spec: dict | None = None) -> dict:
    keys = sorted(k for k in a if k in b and a[k]["label"] and b[k]["label"])
    la, lb = [a[k]["label"] for k in keys], [b[k]["label"] for k in keys]
    given = [i for i, k in enumerate(keys) if a[k]["component"] != "(not in the instruction)"]
    out = {"n_rows": len(keys), "unlabelled_rows": len(set(a) | set(b)) - len(keys),
           "kappa": kappa(la, lb), "kappa_given_fields": kappa([la[i] for i in given], [lb[i] for i in given]),
           "raw_agreement": float(np.mean([x == y for x, y in zip(la, lb)])) if keys else float("nan"),
           "per_field": {f: kappa([la[i] for i, k in enumerate(keys) if k[1] == f], [lb[i] for i, k in enumerate(keys) if k[1] == f])
                         for f in FIELDS},
           "confusion_A_rows_B_cols": {"labels": EVAL_LABELS,
                                       "matrix": [[sum(x == r and y == c for x, y in zip(la, lb)) for c in EVAL_LABELS] for r in EVAL_LABELS]}}
    if spec:
        for who, lab in (("A", la), ("B", lb)):
            sp = [spec.get(k, "absent") for k in keys]
            out[f"kappa_{who}_vs_spec"] = kappa(lab, sp)
            out[f"agreement_{who}_vs_spec"] = float(np.mean([x == y for x, y in zip(lab, sp)]))
    return out


def spec_labels() -> dict[tuple, str]:
    out = {}
    for p in pairs().values():
        for f in FIELDS:
            out[(p["pair_id"], f)] = p["labels"].get(f, "absent")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--synthetic", action="store_true", help="also compare each annotator with the spec labels")
    ap.add_argument("--adjudicated", default=None, help="disagreements.csv with the `final` column filled")
    x = ap.parse_args()
    a, b = load(x.a), load(x.b)
    rep = report(a, b, spec_labels() if x.synthetic else None)
    name = "human_agreement_synthetic" if x.synthetic else "human_agreement"
    (ROOT / "Results" / f"{name}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("per_field", "confusion_A_rows_B_cols")}, indent=1))
    print("per-field kappa:", {f: round(v, 3) for f, v in rep["per_field"].items() if v == v})
    dis = [k for k in sorted(a) if k in b and a[k]["label"] != b[k]["label"]]
    if not x.adjudicated:
        with open(HUMAN / ("disagreements_synthetic.csv" if x.synthetic else "disagreements.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["text_id", "field", "component", "patient_text", "A", "B", "notes_A", "notes_B", "final"])
            for k in dis:
                w.writerow([k[0], k[1], a[k]["component"], a[k]["patient_text"], a[k]["label"], b[k]["label"],
                            a[k].get("notes") or "", b[k].get("notes") or "", ""])
        print(f"{len(dis)} disagreements -> {f.name} (fill `final`, then rerun with --adjudicated)")
        return
    final = {(r["text_id"], r["field"]): r["final"].strip().lower() for r in csv.DictReader(open(x.adjudicated, encoding="utf-8"))}
    missing = [k for k in dis if final.get(k) not in EVAL_LABELS]
    if missing:
        raise SystemExit(f"{len(missing)} disagreements have no valid `final` label, e.g. {missing[:3]}")
    rows = []
    for k in sorted(a):
        if k not in b:
            continue
        lab = a[k]["label"] if a[k]["label"] == b[k]["label"] else final[k]
        if not lab:
            continue
        rec = records()[a[k]["record_id"]]
        rows.append({"pair_id": k[0], "record_id": rec["record_id"], "drug": rec["drug"], "split": "human", "field": k[1],
                     "doctor_text": next((p["doctor_text"] for p in pairs().values() if p["record_id"] == rec["record_id"]), ""),
                     "patient_text": a[k]["patient_text"], "label": lab, "op": "human", "operator": None, "noise": [],
                     "style": {}, "gen_model": "human"})
    write_jsonl(HUMAN / "rows" / "human.jsonl", rows)
    print(f"{len(rows)} rows ({len({r['pair_id'] for r in rows})} texts) -> {HUMAN / 'rows' / 'human.jsonl'}")


if __name__ == "__main__":
    main()

"""Evaluation rows shared by every experiment (E0-E3) and by the human set.

A row is one (patient text, field) decision. On top of Data/rows/*.jsonl this adds:
  component  the doctor's value for the field in plain English (schema.render), "" if the doctor gave none
  absent     rows: fields the doctor did not give and the patient did not mention (label "absent").

Why "absent": build_rows.py writes a row for an empty field only when the patient invented a rule
there, so in Data/rows every row with an empty component is "added". A model that sees the
component would get "added" for free. Adding the absent rows (the verifier confirmed each of them as
not_mentioned) makes "added" a real decision: did the patient bring up a field the doctor never gave?
Metrics on the original five labels are reported on the original rows, so numbers stay comparable
with the data slides; added-vs-absent is reported separately.
"""
from __future__ import annotations

from functools import lru_cache

from data_gen.common import DATA, read_jsonl
from data_gen.schema import FIELD_NAMES, FIELDS, LABELS, render

SPLITS = ["train", "val", "test_seen", "test_heldout"]
EVAL_LABELS = LABELS + ["absent"]                 # what models predict
ROW_KEYS = ("pair_id", "field")


@lru_cache(maxsize=None)
def records() -> dict:
    return {r["record_id"]: r for r in read_jsonl(DATA / "records.jsonl")}


@lru_cache(maxsize=None)
def pairs() -> dict:
    return {p["pair_id"]: p for p in read_jsonl(DATA / "patient.jsonl")}


def component(record: dict, field: str) -> str:
    v = record["fields"].get(field)
    return render(field, v) if v is not None else ""


def load_rows(split: str, with_absent: bool = True, rows_dir=None) -> list[dict]:
    """Rows of one split, each with `component` and `field_name`; plus absent rows if asked."""
    base = read_jsonl((rows_dir or DATA / "rows") / f"{split}.jsonl")
    recs = records()
    out = []
    for r in base:
        rec = recs[r["record_id"]]
        # the human set stores its absent rows in the file itself
        out.append(dict(r, component=component(rec, r["field"]), field_name=FIELD_NAMES[r["field"]],
                        absent_row=r["label"] == "absent"))
    if with_absent:
        out += absent_rows(split, {(r["pair_id"], r["field"]) for r in base})
    return out


def absent_rows(split: str, seen: set | None = None) -> list[dict]:
    """Fields with no doctor value that the patient did not bring up (no op in the spec)."""
    recs, out = records(), []
    for p in pairs().values():
        if p["split"] != split:
            continue
        rec = recs[p["record_id"]]
        for f in FIELDS:
            if rec["fields"].get(f) is None and f not in p["ops"] and (p["pair_id"], f) not in (seen or set()):
                out.append({"pair_id": p["pair_id"], "record_id": p["record_id"], "drug": p["drug"], "split": split,
                            "field": f, "doctor_text": p["doctor_text"], "patient_text": p["text"],
                            "label": "absent", "op": "absent", "operator": None, "noise": p["noise"],
                            "style": p["style"], "gen_model": p.get("gen_model"), "component": "",
                            "field_name": FIELD_NAMES[f], "absent_row": True})
    return out


def pair_labels(rows: list[dict], key: str = "label") -> dict[str, dict[str, str]]:
    """pair_id -> {field: label} (absent rows are skipped: they carry no score)."""
    out: dict[str, dict[str, str]] = {}
    for r in rows:
        if r.get(key) and r.get(key) != "absent":
            out.setdefault(r["pair_id"], {})[r["field"]] = r[key]
    return out


def attach(rows: list[dict], preds: list[dict]) -> list[dict]:
    """Copy predictions (pair_id, field, pred[, probs]) onto rows; rows without one get pred=None."""
    idx = {(p["pair_id"], p["field"]): p for p in preds}
    out = []
    for r in rows:
        p = idx.get((r["pair_id"], r["field"]))
        out.append(dict(r, pred=p["pred"] if p else None, probs=p.get("probs") if p else None))
    return out

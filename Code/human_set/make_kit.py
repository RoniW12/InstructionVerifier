"""Human set kit (see human_set/GUIDELINES.md).

  python -m human_set.make_kit cards                 # Data/human/roleplay_cards.xlsx (150 cards, empty patient_text)
  python -m human_set.make_kit annotate              # annotator_A/B.xlsx from Data/human/responses.xlsx
                                                     # + synthetic_A/B.xlsx (50 synthetic test_seen texts, labels hidden)
Fixed seed: rerunning gives the same cards and the same synthetic sample.
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict

from data_gen.common import DATA
from data_gen.schema import FIELD_NAMES, FIELDS
from teachback.data import EVAL_LABELS, component, pairs, records

HUMAN = DATA / "human"
SEED = 20261209
PERSONAS = [
    "careful adult who wants to get it right",
    "busy parent who only half listened",
    "older adult who mixes up numbers",
    "caregiver repeating it for a family member",
    "non-native English speaker, simple words",
    "confident patient who thinks they already know this medicine",
    "anxious patient who asks a question back",
    "tired patient being discharged late at night",
]


def doctor_texts() -> dict[str, str]:
    """record_id -> the reviewed doctor text (same for every version of a record)."""
    out = {}
    for p in pairs().values():
        out.setdefault(p["record_id"], p["doctor_text"])
    return out


def make_cards(n_records: int = 50, per_record: int = 3) -> list[dict]:
    rng, docs = random.Random(SEED), doctor_texts()
    by_drug = defaultdict(list)
    for rid, r in sorted(records().items()):
        if r["split"] in ("test_seen", "test_heldout") and rid in docs:
            by_drug[r["drug"]].append(rid)
    for v in by_drug.values():
        rng.shuffle(v)
    picked, i = [], 0
    while len(picked) < n_records:                 # round robin over the test drugs
        for d in sorted(by_drug):
            if i < len(by_drug[d]) and len(picked) < n_records:
                picked.append(by_drug[d][i])
        i += 1
    cards = []
    for rid in sorted(picked):
        r = records()[rid]
        for k, persona in enumerate(rng.sample(PERSONAS, per_record)):
            cards.append({"card_id": f"{rid}-h{k}", "record_id": rid, "drug": r["drug"], "split": r["split"],
                          "doctor_text": docs[rid], "persona": persona, "role_player": "", "patient_text": ""})
    return cards


def _sheet(ws, header, rows, widths):
    from openpyxl.styles import Alignment, Font, PatternFill
    ws.append(header)
    for c in ws[1]:
        c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="16325C")
    for r in rows:
        ws.append([r.get(h, "") for h in header])
    for col, w in zip("ABCDEFGHIJKLMN", widths):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"


def write_cards(cards):
    from openpyxl import Workbook
    HUMAN.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    _sheet(wb.active, ["card_id", "drug", "persona", "doctor_text", "role_player", "patient_text", "record_id", "split"],
           cards, [22, 14, 30, 70, 14, 70, 18, 12])
    wb.active.title = "cards"
    wb.save(HUMAN / "roleplay_cards.xlsx")
    print(f"{len(cards)} cards -> {HUMAN / 'roleplay_cards.xlsx'}")


def annotation_rows(texts: list[dict]) -> list[dict]:
    """texts: text_id, record_id, patient_text -> one row per field (all 10, incl. empty ones)."""
    out = []
    for t in texts:
        rec = records()[t["record_id"]]
        for f in FIELDS:
            out.append({"text_id": t["text_id"], "record_id": t["record_id"], "field": f, "field_name": FIELD_NAMES[f],
                        "component": component(rec, f) or "(not in the instruction)",
                        "patient_text": t["patient_text"], "label": "", "notes": ""})
    return out


def write_annotation(path, rows):
    from openpyxl import Workbook
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = "annotate"
    _sheet(ws, ["text_id", "field", "component", "patient_text", "label", "notes", "record_id"], rows, [20, 15, 45, 70, 12, 30, 18])
    dv = DataValidation(type="list", formula1='"' + ",".join(EVAL_LABELS) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"E2:E{len(rows) + 1}")
    wb.save(path)
    print(f"{len(rows)} rows -> {path}")


def read_xlsx(path) -> list[dict]:
    from openpyxl import load_workbook
    ws = load_workbook(path, read_only=True).active
    it = ws.iter_rows(values_only=True)
    head = [str(h) for h in next(it)]
    return [dict(zip(head, r)) for r in it if any(v not in (None, "") for v in r)]


def synthetic_sample(n: int = 50) -> list[dict]:
    rng = random.Random(SEED + 1)
    ps = sorted((p for p in pairs().values() if p["split"] == "test_seen"), key=lambda p: p["pair_id"])
    return [{"text_id": p["pair_id"], "record_id": p["record_id"], "patient_text": p["text"]} for p in rng.sample(ps, n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cards", "annotate"])
    ap.add_argument("--responses", default=str(HUMAN / "responses.xlsx"))
    ap.add_argument("--synthetic-n", type=int, default=50)
    a = ap.parse_args()
    if a.step == "cards":
        write_cards(make_cards())
        return
    texts = []
    try:
        for r in read_xlsx(a.responses):
            if (r.get("patient_text") or "").strip():
                texts.append({"text_id": r["card_id"], "record_id": r["record_id"], "patient_text": r["patient_text"].strip()})
    except FileNotFoundError:
        print(f"no {a.responses} yet: only the synthetic sheets are written")
    rng = random.Random(SEED + 2)
    for name, tx in (("annotator", texts), ("synthetic", synthetic_sample(a.synthetic_n))):
        if not tx:
            continue
        tx = sorted(tx, key=lambda t: t["text_id"])
        rng.shuffle(tx)                    # same order for A and B, mixed drugs
        rows = annotation_rows(tx)
        for who in "AB":
            write_annotation(HUMAN / f"{name}_{who}.xlsx", rows)


if __name__ == "__main__":
    main()

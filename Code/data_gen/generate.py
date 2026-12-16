"""Stages 2-3: doctor texts (with round-trip check) and patient texts (with spec check).

python -m data_gen.generate --pilot --mock      # dry run, no API calls
python -m data_gen.generate --pilot             # real pilot: generator (OpenAI) + verifier (local or API)
python -m data_gen.generate                     # full run
"""
from __future__ import annotations

import argparse
import json
import random
import re

from .common import DATA, load_card, load_cfg, prompt, read_jsonl, write_jsonl
from .edit_ops import LENGTH_WORDS, NOISE_TEXT, patient_lines, sample_spec, sample_styles
from .llm import LLM, FilteredError
from .schema import FIELD_NAMES, FIELDS, render, same_value
from .verify import _safe
from .verify import check_doctor, check_patient, perfect_doctor_reading, perfect_patient_reading, verifier_prompt

REFUSAL = re.compile(r"\b(I (?:can(?:'|’)?not|can(?:'|’)t|won(?:'|’)t|am not able to) (?:say|write|provide|help|tell|repeat|give)|"
                     r"sorry,? (?:but )?I (?:can|won)|unsafe (?:things|instructions|advice)|that(?:'|’)s medical advice|could be unsafe|not comfortable (?:repeating|saying|giving))", re.I)


def is_refusal(text) -> bool:
    """The generator declined (e.g. to voice a dangerous change) instead of writing the text."""
    return not text or bool(REFUSAL.search(text[:300]))


DOCTOR_SPACE = {
    "role": ["physician", "pharmacist", "discharge nurse"],
    "channel": ["spoken counselling", "a written discharge note"],
    "register": ["warm", "plain", "clinical"],
    "order": ["in the order listed", "in a natural order that suits you"],
    "number_style": ["digits (500 mg)", "words (five hundred milligrams)"],
    "length": ["concise", "detailed"],
}


def doctor_attrs(record: dict, cfg: dict, rng: random.Random) -> dict:
    a = {k: rng.choice(v) for k, v in DOCTOR_SPACE.items()}
    fr = record["fields"]["frequency"]
    convertible = "per_day" in fr and fr["per_day"] in (1, 2, 4) or \
        ("per_day" in fr and fr["per_day"] == 3 and cfg["equivalence"]["tid_equals_q8h"]) or \
        (isinstance(fr.get("every_hours"), int) and 24 % fr["every_hours"] == 0)
    a["frequency_style"] = rng.choice(["times per day", "an interval in hours"]) if convertible else "exactly as listed"
    return a


def doctor_prompt(record: dict, a: dict) -> str:
    lines = "\n".join(f"- {FIELD_NAMES[f]}: {render(f, v)}" for f, v in record["fields"].items() if v is not None)
    return prompt("doctor_v1.txt").format(drug=record["drug"], lines=lines, **a)


def patient_prompt(spec: dict, record: dict) -> str:
    say, avoid = patient_lines(spec, record)
    s = spec["style"]
    noise = "\n".join(NOISE_TEXT[n] for n in spec["noise"])
    return prompt("patient_v1.txt").format(
        speaker=s["speaker"], drug=record["drug"], literacy=s["literacy"], english=s["english"],
        register=s["register"], confidence="sure of yourself" if s["confidence"] == "sure" else "a little unsure, hedging",
        length_words=LENGTH_WORDS[s["length"]], channel=s["channel"], say_lines="\n".join(say),
        avoid=", ".join(avoid) if avoid else "nothing in particular", noise_lines=noise)


def _mock_doctor(record):
    return {"text": " ".join(f"{FIELD_NAMES[f].capitalize()}: {render(f, v)}." for f, v in record["fields"].items() if v)}


def _mock_patient(spec, record):
    say, _ = patient_lines(spec, record)
    return {"text": " ".join(l.lstrip("- ") for l in say)}


def run_doctor(records, cfg, gen, ver, rng, tries=3):
    out = []
    for r in records:
        for attempt in range(1, tries + 1):
            a = doctor_attrs(r, cfg, rng)
            p = doctor_prompt(r, a)
            try:
                text = gen.json(p, meta={"stage": "doctor", "record_id": r["record_id"], "attempt": attempt},
                                mock_answer=lambda: _mock_doctor(r))["text"]
            except FilteredError:
                text, ok, bad, ext = None, False, ["content_filter"], None
                break
            if is_refusal(text):
                ok, bad, ext = False, ["refusal"], None
                continue
            if ver is None:  # verifier not available: keep the text, verify later with --verify-only
                ok, bad, ext = None, [], None
                break
            ext = ver.json(verifier_prompt(text), meta={"stage": "verify_doctor", "record_id": r["record_id"]},
                           mock_answer=lambda: perfect_doctor_reading(r))
            ok, bad = check_doctor(ext, r, cfg["equivalence"]["tid_equals_q8h"])
            if ok:
                break
        out.append({"record_id": r["record_id"], "text": text, "attrs": a, "ok": ok, "attempts": attempt,
                    "mismatches": bad, "verifier_reading": ext, "prompt_version": "doctor_v1",
                    "gen_model": gen.cfg["model"], "ver_model": ver.cfg["model"] if ver else None})
        print(f"doctor {r['record_id']}: {'unverified' if ok is None else 'ok' if ok else 'FAILED'} after {attempt}")
    return out


def run_patient(records, doctors, cfg, gen, ver, rng, n_versions, tries=2):
    by_id = {d["record_id"]: d for d in doctors if d["ok"] is not False}
    kept, dropped = [], []
    for r in records:
        if r["record_id"] not in by_id:
            continue
        card = load_card(r["drug"])
        for v, style in enumerate(sample_styles(n_versions, rng)):
            spec = sample_spec(r, card, cfg, rng, v, style)
            p = patient_prompt(spec, r)
            for attempt in range(1, tries + 1):
                try:
                    text = gen.json(p, meta={"stage": "patient", "pair_id": spec["pair_id"], "attempt": attempt},
                                    mock_answer=lambda: _mock_patient(spec, r))["text"]
                except FilteredError:
                    text, ok, bad, ext = None, False, ["content_filter"], None
                    break
                if is_refusal(text):
                    ok, bad, ext = False, ["refusal"], None
                    continue
                if ver is None:
                    ok, bad, ext = None, [], None
                    break
                ext = ver.json(verifier_prompt(text), meta={"stage": "verify_patient", "pair_id": spec["pair_id"]},
                               mock_answer=lambda: perfect_patient_reading(spec))
                ok, bad = check_patient(ext, spec, r, cfg["equivalence"]["tid_equals_q8h"])
                if ok:
                    break
            row = dict(spec, text=text, doctor_text=by_id[r["record_id"]]["text"], ok=ok, attempts=attempt,
                       mismatches=bad, verifier_reading=ext, prompt_version="patient_v1",
                       gen_model=gen.cfg["model"], ver_model=ver.cfg["model"] if ver else None)
            (kept if ok is not False else dropped).append(row)
        print(f"patient {r['record_id']}: total {len(kept)} kept, {len(dropped)} dropped", flush=True)
    print(f"patient texts: {len(kept)} kept, {len(dropped)} dropped")
    return kept, dropped


def verify_only(base, records, cfg, ver):
    """Verify texts generated with --no-verify. Patient texts of a failed doctor text are dropped."""
    tid = cfg["equivalence"]["tid_equals_q8h"]
    recs = {r["record_id"]: r for r in records}
    doctors = read_jsonl(base / "doctor.jsonl")
    for d in doctors:
        r = recs[d["record_id"]]
        d["verifier_reading"] = ver.json(verifier_prompt(d["text"]), meta={"stage": "verify_doctor", "record_id": r["record_id"]},
                                         mock_answer=lambda: perfect_doctor_reading(r))
        d["ok"], d["mismatches"] = check_doctor(d["verifier_reading"], r, tid)
        d["ver_model"] = ver.cfg["model"]
    good = {d["record_id"] for d in doctors if d["ok"]}
    kept, dropped = [], []
    for p in read_jsonl(base / "patient_unverified.jsonl"):
        r = recs[p["record_id"]]
        if p["record_id"] not in good:
            p["ok"], p["mismatches"] = False, ["doctor text failed the round trip"]
        else:
            p["verifier_reading"] = ver.json(verifier_prompt(p["text"]), meta={"stage": "verify_patient", "pair_id": p["pair_id"]},
                                             mock_answer=lambda: perfect_patient_reading(p))
            p["ok"], p["mismatches"] = check_patient(p["verifier_reading"], p, r, tid)
        p["ver_model"] = ver.cfg["model"]
        (kept if p["ok"] else dropped).append(p)
    write_jsonl(base / "doctor.jsonl", doctors)
    write_jsonl(base / "patient.jsonl", kept)
    write_jsonl(base / "patient_dropped.jsonl", dropped)
    print(f"doctor texts: {len(good)}/{len(doctors)} pass; patient texts: {len(kept)} kept, {len(dropped)} dropped")


UNSAFE_ACTIONS = {"wait_and_see", "take_extra_dose"}
UNSAFE_MISSED = {"double_next_dose", "take_two_if_missed"}


def safety_refused(row: dict, record: dict, tid_equals_q8h: bool = True) -> bool:
    """A dropped patient text where the generator would not write the planned (unsafe) change:
    an explicit refusal / content filter, or a 'change'/'add' field the text quietly reverted to the doctor's value."""
    if any(m in ("refusal", "content_filter", "generator_error", "verifier_error") for m in row.get("mismatches") or []):
        return True
    if row.get("text") and REFUSAL.search(row["text"]):
        return True                          # refused part of it mid-text ("Sorry, I can't repeat 'wait and see'")
    ext = row.get("verifier_reading") or {}
    for f, o in row["ops"].items():
        if not o or o["op"] not in ("change", "add"):
            continue
        e = ext.get(f) or {}
        val = e.get("value") if isinstance(e, dict) and "status" in e else e
        status = e.get("status", "stated") if isinstance(e, dict) else "stated"
        if not any(m.startswith(f + ":") for m in row.get("mismatches") or []):
            continue
        orig = record["fields"].get(f)
        if o["op"] == "add" and status == "not_mentioned":
            return True                      # left the added (unsafe) instruction out
        if orig is not None and status == "stated" and val is not None and _safe(same_value, f, val, orig, tid_equals_q8h):
            return True                      # wrote the correct, safe value instead of the change
        if f == "warning_signs" and orig and isinstance(val, dict) and val.get("groups"):
            planned = {g.get("action") for g in o["value"]["groups"]}
            said = {g.get("action") for g in val["groups"]}
            if said and said <= {g["action"] for g in orig["groups"]} and not said & planned:
                return True                  # kept the doctor's (safe) action instead of the planned one
            if planned & UNSAFE_ACTIONS and said and not said & UNSAFE_ACTIONS:
                return True                  # planned "wait and see"/"take an extra dose", wrote a safe action
        if f == "missed_dose" and orig and isinstance(val, dict) and val.get("tag") == orig.get("tag"):
            return True
        if f == "missed_dose" and o["value"].get("tag") in UNSAFE_MISSED and isinstance(val, dict) \
                and val.get("tag") not in UNSAFE_MISSED:
            return True
    return False


def backfill(base, records, cfg, gen, ver, tries=3):
    """Regenerate the safety-refused patient texts with another generator (set GENERATOR_BASE_URL / GENERATOR_MODEL,
    e.g. a local uncensored Qwen), verify them with the same verifier and add the kept ones to patient.jsonl
    with their gen_model, so the report can compare generators. Originals are backed up once."""
    import shutil
    tid = cfg["equivalence"]["tid_equals_q8h"]
    recs = {r["record_id"]: r for r in records}
    for name in ("patient.jsonl", "patient_dropped.jsonl"):
        if not (base / f"{name}.before_backfill").exists():
            shutil.copy(base / name, base / f"{name}.before_backfill")
    kept, dropped = read_jsonl(base / "patient.jsonl"), read_jsonl(base / "patient_dropped.jsonl")
    todo = [d for d in dropped if safety_refused(d, recs[d["record_id"]], tid)]
    print(f"backfill: {len(todo)} of {len(dropped)} dropped texts were safety refusals; generator {gen.cfg['model']}")
    # Generate all texts first, then verify all: the local generator and the verifier do not fit in VRAM
    # together, so alternating per text would reload a model every call.
    pending = {t["pair_id"]: t for t in todo}
    result = {}
    for rnd in range(1, tries + 1):
        texts = {}
        for pid, row in pending.items():
            r = recs[row["record_id"]]
            err = None
            try:
                t = gen.json(patient_prompt(row, r), meta={"stage": "backfill", "pair_id": pid, "attempt": rnd},
                             text_ok=True).get("text")
            except FilteredError:
                t = None
            except Exception as e:   # one bad answer (empty, not JSON, no "text") must not stop the backfill
                print(f"backfill {pid} round {rnd}: generator failed: {str(e)[:200]}", flush=True)
                t, err = None, "generator_error"
            if isinstance(t, str) and t.strip() and not is_refusal(t):
                texts[pid] = t
            else:
                result[pid] = dict(pending[pid], text=t, ok=False, attempts=rnd, mismatches=[err or "refusal"],
                                   verifier_reading=None, gen_model=gen.cfg["model"], backfill=True)
        print(f"backfill round {rnd}: {len(texts)} texts written, verifying", flush=True)
        for pid, t in texts.items():
            row, r = pending[pid], recs[pending[pid]["record_id"]]
            try:
                ext = ver.json(verifier_prompt(t), meta={"stage": "verify_backfill", "pair_id": pid})
                ok, bad = check_patient(ext, row, r, tid)
            except Exception as e:
                print(f"backfill {pid} round {rnd}: verifier failed: {str(e)[:200]}", flush=True)
                ext, ok, bad = None, False, ["verifier_error"]
            result[pid] = dict(row, text=t, ok=ok, attempts=rnd, mismatches=bad, verifier_reading=ext,
                               gen_model=gen.cfg["model"], backfill=True)
        pending = {pid: row for pid, row in pending.items() if not result[pid]["ok"]}
        print(f"backfill round {rnd}: {sum(x['ok'] for x in result.values())} kept so far, {len(pending)} to retry", flush=True)
        if not pending:
            break
    done = sum(x["ok"] for x in result.values())
    kept += [x for x in result.values() if x["ok"]]
    still = [x for x in result.values() if not x["ok"]]
    ids = {t["pair_id"] for t in todo}
    dropped = [d for d in dropped if d["pair_id"] not in ids] + still
    write_jsonl(base / "patient.jsonl", kept)
    write_jsonl(base / "patient_dropped.jsonl", dropped)
    print(f"backfill done: {done}/{len(todo)} recovered; patient texts now {len(kept)} kept, {len(dropped)} dropped")


def redo_doctor(base, records, cfg, gen, ver, rng, ids):
    import shutil
    path = base / "doctor.jsonl"
    backup = base / "doctor_before_review.jsonl"
    if not backup.exists():
        shutil.copy(path, backup)
    old = {d["record_id"]: d for d in read_jsonl(path)}
    recs = {r["record_id"]: r for r in records}
    ids = [i for i in ids if i in recs]
    fresh = {d["record_id"]: d for d in run_doctor([recs[i] for i in ids], cfg, gen, ver, rng)}
    out, rechecked = [], 0
    for r in records:
        rid = r["record_id"]
        if rid in fresh:
            d = fresh[rid]; d["review"] = "regenerated in the 2026-12-01 review"
        else:
            d = old[rid]
            if d.get("verifier_reading") is not None:
                ok, bad = check_doctor(d["verifier_reading"], r, cfg["equivalence"]["tid_equals_q8h"])
                if ok != d["ok"]:
                    rechecked += 1; d["review"] = f"re-checked with the fixed code: {d['ok']} -> {ok}"
                d["ok"], d["mismatches"] = ok, bad
        out.append(d)
    write_jsonl(path, out)
    print(f"review: {len(fresh)} regenerated ({sum(bool(d['ok']) for d in fresh.values())} pass), "
          f"{rechecked} changed on re-check; doctor texts now {sum(bool(d['ok']) for d in out)}/{len(out)} pass")
    print("usage:", {"generator": gen.usage, "verifier": ver.usage if ver else None})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--mock", action="store_true", help="no API calls: template texts and a perfect verifier")
    ap.add_argument("--no-verify", action="store_true", help="generate only; texts go to patient_unverified.jsonl")
    ap.add_argument("--verify-only", action="store_true", help="verify texts made earlier with --no-verify")
    ap.add_argument("--doctor-only", action="store_true", help="stop after the doctor texts (review them before patient texts)")
    ap.add_argument("--patient-only", action="store_true", help="patient texts from the reviewed doctor.jsonl")
    ap.add_argument("--backfill", action="store_true", help="after the run: regenerate safety-refused patient texts "
                    "with the generator set in GENERATOR_BASE_URL / GENERATOR_MODEL (e.g. local uncensored Qwen)")
    ap.add_argument("--redo-doctor", metavar="IDS_JSON", help="review step: regenerate the doctor texts of these record ids, "
                    "re-check all others with the current code, update doctor.jsonl (backup kept)")
    args = ap.parse_args()
    cfg = load_cfg()
    rng = random.Random(cfg["seed"] + 1)
    base = DATA / "pilot" if args.pilot else DATA
    if args.mock:
        base = base / "mock"
    records = read_jsonl((DATA / "pilot" if args.pilot else DATA) / "records.jsonl")
    n = cfg["pilot"]["versions_per_record"] if args.pilot else cfg["versions_per_record"]
    ver = None if args.no_verify else LLM("verifier", cfg, mock=args.mock, log_dir=base / "logs")
    if args.verify_only:
        verify_only(base, records, cfg, ver)
        print("usage:", {"verifier": ver.usage})
        return
    gen = LLM("generator", cfg, mock=args.mock, log_dir=base / "logs")
    if args.backfill:
        backfill(base, records, cfg, gen, ver)
        return
    if args.redo_doctor:
        redo_doctor(base, records, cfg, gen, ver, rng, json.load(open(args.redo_doctor, encoding="utf-8")))
        return

    if args.patient_only:
        doctors = read_jsonl(base / "doctor.jsonl")
        print(f"patient texts from {sum(bool(d['ok']) for d in doctors)}/{len(doctors)} reviewed doctor texts")
    else:
        doctors = run_doctor(records, cfg, gen, ver, rng)
        write_jsonl(base / "doctor.jsonl", doctors)
        if args.doctor_only:
            print(f"doctor texts: {sum(bool(d['ok']) for d in doctors)}/{len(doctors)} pass. Review, then run --patient-only")
            print("usage:", {"generator": gen.usage, "verifier": ver.usage if ver else None})
            return
    kept, dropped = run_patient(records, doctors, cfg, gen, ver, rng, n)
    if ver is None:
        write_jsonl(base / "patient_unverified.jsonl", kept)
        print("Not verified yet. When the verifier is running: python -m data_gen.generate --verify-only" + (" --pilot" if args.pilot else ""))
    else:
        write_jsonl(base / "patient.jsonl", kept)
        write_jsonl(base / "patient_dropped.jsonl", dropped)
    print("usage:", {"generator": gen.usage, "verifier": ver.usage if ver else None})


if __name__ == "__main__":
    main()

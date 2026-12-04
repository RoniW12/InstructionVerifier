"""Stage 1a': draft a drug card from saved label sections with the generator model.

python -m data_gen.build_cards                  # every drug with a label and no card yet
python -m data_gen.build_cards --only naproxen

Cards are drafts: both of you check every value and source before records are sampled.
The 5 pilot cards were drafted by hand from the same sections and are already in Data/cards.
"""
from __future__ import annotations

import argparse
import json

from .common import DATA, load_cfg, load_drugs, prompt
from .llm import LLM, FilteredError
from .schema import ACTIONS, ADMIN, AGENTS, FOOD, MISSED, RULES

OPTIONAL = ("food_timing", "administration", "interactions", "warning_signs", "missed_dose", "max_daily")

CARD_FORMAT = json.dumps(json.load(open(DATA / "cards" / "omeprazole.json", encoding="utf-8")), indent=1)
KEEP = {"dosage_and_administration": 9000, "dosage_forms_and_strengths": 1500, "how_supplied": 1500,
        "spl_medguide": 7000, "patient_medication_information": 7000, "information_for_patients": 5000,
        "spl_patient_package_insert": 5000, "boxed_warning": 2000, "warnings_and_cautions": 3000,
        "warnings": 3000, "drug_interactions": 2500}


def card_prompt(label: dict, drug: dict) -> str:
    sections = "\n\n".join(f"## {k}\n{label[k][:n]}" for k, n in KEEP.items() if label.get(k))
    return prompt("card_v1.txt").format(
        drug=drug["key"], card_format=CARD_FORMAT, sections=sections,
        food_tags=", ".join(FOOD), admin_tags=", ".join(ADMIN), agents=", ".join(AGENTS),
        rules=", ".join(RULES), actions=", ".join(ACTIONS), missed_tags=", ".join(MISSED))


def clean(card: dict) -> list[str]:
    """Drop what the schema can't use instead of failing the whole card; return notes on what was dropped.

    Interactions with drugs outside the agent vocabulary, unknown tags, groups without symptoms and
    optional fields without a source are removed. Regimen problems are not touched (they fail the card)."""
    notes = []
    kinds = {"days", "weeks", "ongoing", "as_short_as_possible", "until_feel_better"}
    regs = []
    for r in card.get("regimens") or []:
        durs = [x for x in (r.get("durations") or []) if isinstance(x, dict) and x.get("kind") in kinds
                and (x["kind"] not in ("days", "weeks") or isinstance(x.get("n"), int))]
        if len(durs) < len(r.get("durations") or []):
            notes.append(f"regimen {r.get('name')!r}: removed durations the schema can't express (months/hours)")
        if durs:
            r["durations"] = durs; regs.append(r)
        elif r.get("durations"):
            notes.append(f"regimen {r.get('name')!r} dropped: no usable duration")
        else:
            regs.append(r)   # missing durations entirely: leave it so the check asks the model to fix it
    card["regimens"] = regs
    def drop(f, why):
        card[f] = None; notes.append(f"{f} dropped: {why}")
    for f in OPTIONAL:
        e = card.get(f)
        if e is None:
            continue
        if isinstance(e, dict) and e.get("value") is None:
            card[f] = None; continue          # not stated in the label
        if not isinstance(e, dict) or not isinstance(e.get("value"), dict):
            drop(f, "bad shape"); continue
        if not e.get("source"):
            e["source"] = "CHECK: no source given"; notes.append(f"{f}: no source, marked CHECK")
        v = e["value"]
        if f in ("food_timing", "administration"):
            allowed = FOOD if f == "food_timing" else ADMIN
            bad = [t for t in v.get("tags", []) if t not in allowed]
            v["tags"] = [t for t in v.get("tags", []) if t in allowed]
            if bad: notes.append(f"{f}: removed tags {bad}")
            if not v["tags"]: drop(f, "no known tags")
        elif f == "interactions":
            items = v.get("items", [])
            v["items"] = [i for i in items if i.get("agent") in AGENTS and i.get("rule") in RULES]
            if len(v["items"]) < len(items):
                notes.append(f"interactions: removed {len(items) - len(v['items'])} items outside the vocabulary")
            if not v["items"]: drop(f, "no items in the vocabulary")
        elif f == "warning_signs":
            groups = v.get("groups", [])
            v["groups"] = [g for g in groups if g.get("symptoms") and g.get("action") in ACTIONS]
            if len(v["groups"]) < len(groups): notes.append(f"warning_signs: removed {len(groups) - len(v['groups'])} groups")
            if not v["groups"]: drop(f, "no valid groups")
        elif f == "missed_dose":
            if v.get("tag") not in MISSED: drop(f, f"unknown tag {v.get('tag')!r}")
    return notes


def _check(card: dict, drug: dict, cfg: dict) -> list[str]:
    """Validate a drafted card in place (same checks as validate_cards) without saving it."""
    from . import validate_cards as V
    orig = V.load_card
    V.load_card = lambda key: card
    try:
        tmp = DATA / "cards" / f"{drug['key']}.json"
        existed = tmp.exists()
        if not existed:
            tmp.write_text("{}", encoding="utf-8")   # check() wants the file to exist
        return V.check(drug, cfg)["errors"]
    finally:
        V.load_card = orig
        if not existed:
            tmp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    cfg = load_cfg()
    gen = LLM("generator", cfg)
    failed_dir = DATA / "cards" / "_failed"
    for d in load_drugs():
        if args.only and d["key"] not in args.only:
            continue
        lab_path, card_path = DATA / "raw" / "labels" / f"{d['key']}.json", DATA / "cards" / f"{d['key']}.json"
        if card_path.exists() or not lab_path.exists():
            continue
        label = json.load(open(lab_path, encoding="utf-8"))
        base = card_prompt(label, d)
        p, errors, card, notes = base, [], None, []
        for attempt in range(1, 4):
            try:
                card = gen.json(p, meta={"stage": "card", "drug": d["key"], "attempt": attempt}, temperature=0)
            except FilteredError:
                errors = ["content_filter"]
                break
            card.update({"drug": d["key"], "class": d["class"], "status": "draft",
                         "label": {"set_id": label["set_id"], "effective_time": label["effective_time"],
                                   "generic_name": label["generic_name"]}})
            notes = clean(card)
            errors = _check(card, d, cfg)
            if not errors:
                break
            p = base + "\n\nYour previous card had these problems:\n- " + "\n- ".join(errors) + \
                "\nFix them and return the full corrected card as JSON."
        if errors:
            failed_dir.mkdir(parents=True, exist_ok=True)
            json.dump({"card": card, "errors": errors}, open(failed_dir / f"{d['key']}.json", "w", encoding="utf-8"),
                      indent=1, ensure_ascii=False)
            print(f"card FAILED: {d['key']}: {'; '.join(errors)[:200]}")
            continue
        if notes:
            card["cleanup"] = notes
        json.dump(card, open(card_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(f"card drafted: {d['key']} (attempt {attempt}){'; ' + '; '.join(notes) if notes else ''}"[:400])


if __name__ == "__main__":
    main()

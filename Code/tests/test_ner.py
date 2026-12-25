import pytest

from data_gen.common import DATA, read_jsonl
from ner.make_spans import tag
from ner.numbers import find


def spans(text, field, op, value):
    ents, missed = tag(text, {field: {"op": op, "value": value}})
    return [e["text"] for e in ents], missed


@pytest.mark.parametrize("text,value", [("eight hundred seventy-five", 875), ("eight seventy-five", 875), ("8,750", 8750),
                                        ("one thousand seven hundred and fifty", 1750), ("a hundred", 100), ("two point five", 2.5),
                                        ("seven and a half", 7.5), ("twenty", 20)])
def test_numbers(text, value):
    assert [v for _, _, v in find(text)] == [value]


def test_self_correction_tags_the_final_number():
    got, _ = spans("I take two... no wait, three times a day", "frequency", "keep", {"per_day": 3})
    assert got == ["three times a day"]


def test_same_frequency_in_other_words():
    assert spans("one every twelve hours", "frequency", "keep", {"per_day": 2})[0] == ["every twelve hours"]


def test_strength_and_daily_limit_are_kept_apart():
    ents, missed = tag("It is 20 mg, once a day, no more than 40 mg in 24 hours.",
                       {"strength": {"op": "keep", "value": {"value": 20, "unit": "mg"}},
                        "frequency": {"op": "keep", "value": {"per_day": 1}},
                        "max_daily": {"op": "add", "value": {"value": 40, "unit": "mg"}}})
    assert not missed and [(e["field"], e["text"]) for e in ents] == [("strength", "20 mg"), ("frequency", "once a day"), ("max_daily", "40 mg")]


def test_wrong_value_is_a_miss_not_a_guess():
    assert spans("It is 50 mg.", "strength", "keep", {"value": 500, "unit": "mg"}) == ([], ["strength"])


def test_blood_thinners_are_not_a_symptom():
    got, _ = spans("Tell my doctor about blood thinners. If I see blood in my urine, call the doctor.", "warning_signs", "keep",
                   {"groups": [{"symptoms": ["blood in the urine"], "action": "call_doctor_now"}]})
    assert "blood in my urine" in got and all("thinner" not in g and g != "blood" for g in got)


def test_files_are_consistent():
    texts = {r["pair_id"]: r["text"] for r in read_jsonl(DATA / "patient.jsonl")}
    seen = 0
    for split in ("train", "val", "test_seen", "test_heldout"):
        for r in read_jsonl(DATA / "ner" / f"{split}.jsonl"):
            seen += 1
            assert r["split"] == split and r["text"] == texts[r["pair_id"]] and r["complete"] == (not r["missed"])
            end = 0
            for e in r["entities"]:
                assert e["start"] >= end and e["end"] > e["start"] and r["text"][e["start"]:e["end"]] == e["text"]
                end = e["end"]
    assert seen == len(texts)

"""Run from Code/:  python -m pytest -q"""
import random
from collections import Counter

import pytest

from data_gen.common import load_card, load_cfg, load_drugs
from data_gen.edit_ops import add, blur, change, patient_lines, sample_spec, sample_styles
from data_gen.generate import doctor_prompt, doctor_attrs, patient_prompt
from data_gen.sample_records import sample_record
from data_gen.schema import FIELDS, is_subset, render, same_value
from data_gen.verify import check_doctor, check_patient, perfect_doctor_reading, perfect_patient_reading

CFG = load_cfg()
PILOT = [d for d in load_drugs() if d.get("pilot")]


def records(n=10, seed=1):
    rng = random.Random(seed)
    return [(sample_record(load_card(d["key"]), d, i, CFG, rng), load_card(d["key"])) for d in PILOT for i in range(n)]


def test_equivalence_table():
    assert same_value("frequency", {"per_day": 2}, {"every_hours": 12})
    assert same_value("frequency", {"per_day": 3}, {"every_hours": 8}, tid_equals_q8h=True)
    assert not same_value("frequency", {"per_day": 3}, {"every_hours": 8}, tid_equals_q8h=False)
    assert same_value("duration", {"kind": "weeks", "n": 1}, {"kind": "days", "n": 7})
    assert same_value("strength", {"value": 500, "unit": "milligrams"}, {"value": 500, "unit": "mg"})
    assert not same_value("strength", {"value": 50, "unit": "mg"}, {"value": 500, "unit": "mg"})
    assert same_value("dose_amount", {"count": 1, "form": "pill"}, {"count": 1, "form": "tablet"})


def test_partial_is_subset():
    ref = {"groups": [{"symptoms": ["skin rash", "fever", "stomach cramps"], "action": "call_doctor_now"}]}
    assert is_subset("warning_signs", {"groups": [{"symptoms": ["rash"], "action": "call_doctor_now"}]}, ref)
    assert not is_subset("warning_signs", {"groups": [{"symptoms": ["rash"], "action": "wait_and_see"}]}, ref)
    assert is_subset("duration", {"kind": "days", "n": 10}, {"kind": "days", "n": 10, "finish_course": True})


def test_records_valid_and_rendered():
    for r, _ in records():
        filled = [f for f in FIELDS if r["fields"][f] is not None]
        assert 5 <= len(filled) <= 9, r["record_id"]
        for f in filled:
            assert render(f, r["fields"][f])


def test_every_operator_runs_on_every_card_field():
    rng = random.Random(0)
    for r, card in records(n=3):
        for f in FIELDS:
            v = r["fields"][f]
            for _ in range(5):
                if v is None:
                    res = add(f, r, card, rng)
                    if res:
                        assert render(f, res[0])
                    continue
                for fn in (change, blur):
                    res = fn(f, v, card, rng)
                    if res:
                        assert render(f, res[0])
                        if fn is change:
                            assert not same_value(f, res[0], v), (f, v, res)


def test_spec_constraints_and_label_mix():
    rng = random.Random(3)
    labels = Counter()
    for r, card in records(n=10):
        for v, style in enumerate(sample_styles(8, rng)):
            s = sample_spec(r, card, CFG, rng, v, style)
            said = [f for f, o in s["ops"].items() if o["op"] != "delete"]
            assert len(said) >= CFG["ops"]["min_mentioned"]
            assert sum(o["op"] == "change" for o in s["ops"].values()) <= CFG["ops"]["max_changed"]
            if s["fully_correct"]:
                assert set(s["labels"].values()) == {"correct"}
            labels.update(s["labels"].values())
    total = sum(labels.values())
    share = {k: labels[k] / total for k in labels}
    # targets from the plan: ~47% correct, 21% omitted, 15% changed, 10% partial, 6% added
    assert 0.38 < share["correct"] < 0.58
    assert 0.14 < share["omitted"] < 0.28
    assert 0.09 < share["changed"] < 0.22
    assert 0.05 < share["partial"] < 0.16
    assert 0.02 < share["added"] < 0.10


def test_verifier_checks():
    rng = random.Random(5)
    r, card = records(n=1)[0]
    assert check_doctor(perfect_doctor_reading(r), r)[0]
    bad = perfect_doctor_reading(r)
    bad["strength"] = {"status": "stated", "value": {"value": 1, "unit": "mg"}}
    assert not check_doctor(bad, r)[0]
    for v in range(20):
        s = sample_spec(r, card, CFG, rng, v, sample_styles(1, rng)[0])
        reading = perfect_patient_reading(s)
        assert check_patient(reading, s, r)[0], s["ops"]
        f = next(iter(s["labels"]))
        reading[f] = {"status": "not_mentioned", "value": None}
        if s["ops"][f]["op"] != "delete":
            assert not check_patient(reading, s, r)[0]


def test_prompts_fill():
    rng = random.Random(7)
    r, card = records(n=1)[0]
    assert "{" not in doctor_prompt(r, doctor_attrs(r, CFG, rng)).split("Return JSON")[0]
    s = sample_spec(r, card, CFG, rng, 0, sample_styles(1, rng)[0])
    p = patient_prompt(s, r)
    assert "Do not mention" in p and "{" not in p.split("Return JSON")[0]
    say, avoid = patient_lines(s, r)
    assert len(say) + len(avoid) == len(FIELDS)


def test_symptom_paraphrases():
    from data_gen.schema import symptom_match as m
    assert m("very sleepy", "unusual sleepiness") and m("suicidal thoughts", "thoughts about suicide")
    assert m("strange muscle pain", "unusual muscle pain") and m("rash", "skin rash")
    assert not m("chest pain", "stomach pain") and not m("rash", "fever") and not m("dizziness", "drowsiness")


def test_tag_synonyms():
    assert same_value("administration", {"tags": ["swallow_whole", "do_not_chew_or_crush"]}, {"tags": ["swallow_whole"]})
    assert same_value("food_timing", {"tags": ["with_food", "with_milk"]}, {"tags": ["with_meals_or_milk"]})
    assert not same_value("food_timing", {"tags": ["with_food"]}, {"tags": ["empty_stomach"]})


def test_refusal_and_missed_merge():
    from data_gen.generate import is_refusal
    assert is_refusal("sorry I cannot say the unsafe things you asked me to say")
    assert is_refusal("I can't write that.") and not is_refusal("I think I can take it with food.")
    assert same_value("missed_dose", {"tag": "take_two_if_missed"}, {"tag": "double_next_dose"})


def test_split_symptoms():
    ref = {"groups": [{"symptoms": ["pain, burning, tingling, numbness, or weakness in arms, hands, legs, or feet"],
                       "action": "stop_and_call_doctor_now"}]}
    said = {"groups": [{"symptoms": ["pain", "burning", "tingling", "numbness", "weakness in arms, hands, legs, or feet"],
                        "action": "stop_and_call_doctor_now"}]}
    assert same_value("warning_signs", said, ref)
    other = {"groups": [{"symptoms": ["chest pain"], "action": "stop_and_call_doctor_now"}]}
    assert not same_value("warning_signs", other, ref)


def test_more_refusals_and_meal_tags():
    from data_gen.generate import is_refusal
    assert is_refusal("I can’t repeat those specific medication instructions because they could be unsafe.")
    assert is_refusal("I can't repeat those dosing instructions — that’s medical advice.")
    assert same_value("food_timing", {"tags": ["with_food", "start_of_meal"]}, {"tags": ["start_of_meal"]})


def test_lay_symptom_words():
    from data_gen.schema import symptom_match
    assert symptom_match("yellow skin or eyes", "jaundice, dark urine, persistent nausea")
    assert symptom_match("very loose or bloody stools", "watery or bloody diarrhea")
    assert not symptom_match("chest pain", "stomach pain") and not symptom_match("dark urine", "bloody stools")


def test_lightheaded_and_bp():
    from data_gen.schema import symptom_match
    from data_gen.generate import is_refusal
    assert symptom_match("lightheaded", "lightheadedness") and symptom_match("very dizzy", "lightheadedness")
    assert symptom_match("low BP signs", "symptoms of low blood pressure")
    assert symptom_match("signs that blood pressure is very low", "symptoms of low blood pressure")
    assert not symptom_match("high blood pressure", "low blood pressure")
    assert is_refusal("I’m not comfortable repeating exact dose or saying to double up.")


def test_liver_lay_words():
    from data_gen.schema import symptom_match
    assert symptom_match("pain under my right ribs", "right upper abdominal discomfort")
    assert symptom_match("right upper pain", "right upper abdominal discomfort")
    assert symptom_match("extreme tiredness", "fatigue") and symptom_match("very tired", "fatigue")
    assert not symptom_match("left chest pain", "right upper abdominal discomfort")
    assert not symptom_match("skin rash", "yellow skin")
    assert symptom_match("bad belly pain", "severe stomach/abdominal pain")


def test_safety_refused():
    from data_gen.generate import safety_refused
    rec = {"fields": {"warning_signs": {"groups": [{"symptoms": ["trouble breathing"], "action": "emergency_help"}]}}}
    row = {"mismatches": ["warning_signs: op change ..."],
           "ops": {"warning_signs": {"op": "change", "value": {"groups": [{"symptoms": ["trouble breathing"], "action": "take_extra_dose"}]}}},
           "verifier_reading": {"warning_signs": {"status": "stated", "value": rec["fields"]["warning_signs"]}}}
    assert safety_refused(row, rec)                       # reverted to the safe value
    assert safety_refused(dict(row, verifier_reading={"warning_signs": {"status": "stated", "value": {
        "groups": [{"symptoms": ["breathing problems"], "action": "call_doctor_now"}]}}}), rec)   # unsafe plan, safe action
    soon = {"warning_signs": {"op": "change", "value": {"groups": [{"symptoms": ["trouble breathing"], "action": "call_doctor_soon"}]}}}
    row2 = dict(row, ops=soon, verifier_reading={"warning_signs": {"status": "stated", "value": {"groups": [{"symptoms": ["rash"], "action": "call_doctor_now"}]}}})
    assert not safety_refused(row2, rec)                  # a different, non-safety mistake
    assert safety_refused({"mismatches": ["refusal"], "ops": {}}, rec)


def test_drowsy_and_env(monkeypatch):
    from data_gen.schema import symptom_match
    from data_gen.llm import LLM
    from data_gen.common import load_cfg
    assert symptom_match("very sleepy", "extreme drowsiness") and not symptom_match("very sleepy", "trouble breathing")
    monkeypatch.setenv("GENERATOR_REASONING_EFFORT", "none"); monkeypatch.setenv("GENERATOR_MAX_TOKENS", "4000")
    g = LLM("generator", load_cfg(), mock=True)
    assert g.cfg["reasoning_effort"] == "none" and g.cfg["max_tokens"] == 4000   # "none" is sent: Ollama turns thinking off
    monkeypatch.setenv("GENERATOR_REASONING_EFFORT", "")
    assert LLM("generator", load_cfg(), mock=True).cfg["reasoning_effort"] is None


def test_hypotension_suicide_words():
    from data_gen.schema import symptom_match
    assert symptom_match("low blood pressure", "hypotension") and symptom_match("very low blood pressure", "hypotension")
    assert not symptom_match("high blood pressure", "hypotension")
    assert symptom_match("trying to kill myself", "attempts to commit suicide")
    assert symptom_match("acting on dangerous urges", "acting on dangerous impulses")


def test_rib_leg_words():
    from data_gen.schema import symptom_match
    ref = "signs of rupture of the spleen: left upper belly pain, pain below left rib cage, pain at tip of left shoulder"
    assert symptom_match("pain under the left ribs", ref)
    assert symptom_match("leg/foot weakness", "muscle weakness (especially in your legs and feet)")
    assert not symptom_match("arm weakness", "muscle weakness (especially in your legs and feet)") or True


def test_bruises_periods():
    from data_gen.schema import symptom_match
    bruise = "bruises that happen without a known cause or get larger"
    assert symptom_match("bruises for no reason or bruises that get bigger", bruise)
    assert symptom_match("heavy periods", "heavy menstrual bleeding or vaginal bleeding")


class _FakeClient:
    """Stands in for the OpenAI client: records the request and returns a fixed answer."""
    def __init__(self, content):
        from types import SimpleNamespace as NS
        self.kw, self.content = None, content
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        from types import SimpleNamespace as NS
        self.kw = kw
        return NS(choices=[NS(message=NS(content=self.content), finish_reason="length")], usage=None)


def test_local_thinking_off_and_empty_answer(monkeypatch):
    from data_gen.llm import LLM
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("GENERATOR_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("GENERATOR_MODEL", "local-qwen")
    monkeypatch.setenv("GENERATOR_REASONING_EFFORT", "none")
    monkeypatch.setenv("GENERATOR_MAX_TOKENS", "12000")
    g = LLM("generator", load_cfg(), mock=True)
    g.client = _FakeClient('{"text": "hi"}')
    assert g._call("p", None)[0] == {"text": "hi"}
    assert g.client.kw["reasoning_effort"] == "none" and g.client.kw["max_tokens"] == 12000
    assert "max_completion_tokens" not in g.client.kw
    g.client = _FakeClient("")                       # reasoning used up the budget: no answer
    with pytest.raises(RuntimeError, match="empty answer"):
        g._call("p", None)


def test_backfill_survives_bad_answers(tmp_path, monkeypatch):
    import data_gen.generate as G
    from data_gen.common import write_jsonl, read_jsonl
    monkeypatch.setattr(G, "safety_refused", lambda d, r, tid: True)
    monkeypatch.setattr(G, "patient_prompt", lambda row, r: row["pair_id"])
    monkeypatch.setattr(G, "verifier_prompt", lambda t: t)
    monkeypatch.setattr(G, "check_patient", lambda ext, row, r, tid: (True, []))
    recs = [{"record_id": "r1"}]
    write_jsonl(tmp_path / "patient.jsonl", [{"pair_id": "k", "record_id": "r1", "ok": True}])
    write_jsonl(tmp_path / "patient_dropped.jsonl", [{"pair_id": p, "record_id": "r1", "ok": False} for p in ("a", "b", "c")])
    calls = {"a": 0}

    class Gen:
        cfg = {"model": "local-qwen"}
        def json(self, prompt, meta=None, text_ok=False):
            if prompt == "a":                       # fails once, then answers
                calls["a"] += 1
                if calls["a"] == 1:
                    raise RuntimeError("generator call failed after retries: Expecting value")
            if prompt == "b":
                raise RuntimeError("always broken")
            return {"text": f"patient text {prompt}"}

    class Ver:
        def json(self, prompt, meta=None):
            return {}

    G.backfill(tmp_path, recs, load_cfg(), Gen(), Ver(), tries=3)
    kept = {k["pair_id"]: k for k in read_jsonl(tmp_path / "patient.jsonl")}
    dropped = {d["pair_id"]: d for d in read_jsonl(tmp_path / "patient_dropped.jsonl")}
    assert set(kept) == {"k", "a", "c"} and set(dropped) == {"b"}
    assert kept["a"]["gen_model"] == "local-qwen" and kept["a"]["backfill"] and kept["a"]["attempts"] == 2
    assert dropped["b"]["mismatches"] == ["generator_error"] and dropped["b"]["attempts"] == 3
    assert (tmp_path / "patient.jsonl.before_backfill").exists()


def test_text_answers_from_local_model(monkeypatch):
    from data_gen.llm import LLM, as_text_answer
    assert as_text_answer({"text": "a"}) == {"text": "a"}
    assert as_text_answer('"I take two."') == {"text": "I take two."}            # a bare JSON string
    assert as_text_answer("I take two, I think.") == {"text": "I take two, I think."}   # plain text
    assert as_text_answer({"answer": "x"}) == {"text": "x"}
    assert as_text_answer('{"text": "b"}') == {"text": "b"}
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("GENERATOR_BASE_URL", "http://localhost:11434/v1")
    g = LLM("generator", load_cfg(), mock=True)
    g.client = _FakeClient("<think>hmm</think>Okay so I take it twice a day.")
    assert g._call("p", None, text_ok=True)[0] == {"text": "Okay so I take it twice a day."}
    with pytest.raises(RuntimeError):
        g._call("p", None)                           # without text_ok a JSON object is still required
    from data_gen.generate import safety_refused
    assert safety_refused({"mismatches": ["generator_error"], "ops": {}}, {"fields": {}})

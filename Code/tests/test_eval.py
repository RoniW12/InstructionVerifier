"""Safety score, metrics, baselines and the human kit. Run from Code/:  python -m pytest -q
No model, API key or GPU needed (E2/E3 import torch only when run)."""
import random
from collections import Counter

import pytest

from data_gen.common import PROMPTS
from data_gen.schema import FIELDS
from teachback.baselines import e0_overlap, e1_judge
from teachback.data import attach, load_rows
from teachback.evaluate import evaluate
from teachback.metrics import macro_f1, qwk, spearman
from teachback.scoring import score
from human_set.agreement import kappa
from human_set.make_kit import make_cards


# ---------------------------------------------------------------- score: the proposal's worked examples

def test_score_proposal_example():
    s = score({"dose_amount": "correct", "frequency": "correct", "duration": "changed", "warning_signs": "omitted"})
    assert s["score"] == pytest.approx(57.14, abs=0.01) and s["band"] == "clarify"
    assert s["must_check"] == ["warning_signs"]


def test_score_caps():
    seven = {"dose_amount": "changed", "frequency": "correct", "duration": "correct", "administration": "correct",
             "interactions": "correct", "warning_signs": "correct", "missed_dose": "correct"}
    s = score(seven)
    assert s["raw"] == pytest.approx(0.625) and s["score"] == 40 and s["band"] == "re-teach"
    s = score({**{k: "correct" for k in seven}, "interactions": "omitted"})
    assert s["score"] <= 84 and s["capped"] == "critical_unsure"
    assert score({k: "correct" for k in seven}) == {"score": 100, "raw": 1.0, "band": "understood", "capped": None, "must_check": []}


def test_score_added_lowers_but_does_not_cap():
    base = {"dose_amount": "correct", "frequency": "correct"}
    s = score({**base, "interactions": "added"})
    assert s["score"] < 100 and s["capped"] is None


# ---------------------------------------------------------------- data and metrics

@pytest.fixture(scope="module")
def seen():
    return load_rows("test_seen")


def test_absent_rows_make_added_a_real_decision(seen):
    empty = [r for r in seen if not r["component"]]
    assert {r["label"] for r in empty} == {"added", "absent"}
    assert len({(r["pair_id"], r["field"]) for r in seen}) == len(seen)          # no duplicate rows
    assert all(r["absent_row"] == (r["label"] == "absent") for r in seen)


def test_oracle_is_perfect(seen):
    r = evaluate(attach(seen, [{"pair_id": x["pair_id"], "field": x["field"], "pred": x["label"]} for x in seen]), boot=0)
    assert r["classification"]["macro_f1"] == 1.0 and r["classification"]["added_vs_absent"]["f1"] == 1.0
    assert r["safety"]["dangerous_miss_rate"] == 0 and r["safety"]["over_flag_rate"] == 0
    assert r["score"]["spearman"] == pytest.approx(1.0) and r["score"]["mae"] == 0


def test_metric_helpers():
    assert macro_f1(["a", "b"], ["a", "b"]) == 1.0
    assert qwk([0, 1, 2], [0, 1, 2], 3) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert kappa(["x", "y", "x", "y"], ["x", "y", "x", "y"]) == 1.0
    assert kappa(["x", "x", "y", "y"], ["x", "y", "x", "y"]) == pytest.approx(0.0)


# ---------------------------------------------------------------- baselines

def test_e0_rules():
    r = {"field": "dose_amount", "component": "1 tablet", "patient_text": "I take one tablet each time.", "absent_row": False}
    assert e0_overlap.decide(r, e0_overlap.features(r), 0.6, 0.3) == "correct"
    r = dict(r, patient_text="I take it with food in the morning.")
    assert e0_overlap.decide(r, e0_overlap.features(r), 0.6, 0.3) == "omitted"
    r = {"field": "interactions", "component": "avoid alcohol", "patient_text": "A glass of wine is fine with it.", "absent_row": False}
    assert e0_overlap.decide(r, e0_overlap.features(r), 0.6, 0.3) == "changed"
    r = {"field": "interactions", "component": "", "patient_text": "No coffee with it.", "absent_row": False}
    assert e0_overlap.decide(r, e0_overlap.features(r), 0.6, 0.3) == "added"


def test_e1_prompt_and_cleaning(seen):
    pairs = e1_judge.by_pair(seen)
    pid = sorted(pairs)[0]
    p = (PROMPTS / "judge_v1.txt").read_text(encoding="utf-8").format(
        examples="EX", components=e1_judge.components_block(pairs[pid]), patient=pairs[pid][0]["patient_text"])
    assert all(f"- {f} (" in p for f in FIELDS) and '{"labels"' in p
    assert e1_judge.clean("Changed", True) == "changed" and e1_judge.clean("absent", True) == "omitted"
    assert e1_judge.clean("correct", False) == "added" and e1_judge.clean(None, False) == "absent"
    a, b = e1_judge.subset(pairs, 30), e1_judge.subset(pairs, 30)
    assert a == b and len(a) == 30 and len({pairs[x][0]["drug"] for x in a}) == len({r["drug"] for r in seen})


# ---------------------------------------------------------------- human kit

def test_roleplay_cards():
    cards = make_cards()
    assert len(cards) == 150 and len({c["card_id"] for c in cards}) == 150
    assert {c["split"] for c in cards} == {"test_seen", "test_heldout"}
    assert max(Counter(c["record_id"] for c in cards).values()) == 3

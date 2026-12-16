"""Record schema, tag vocabulary, value rendering and comparison.

A record has 10 labelled fields. Each filled field holds a small dict (see FIELD_DOCS).
Lists use fixed tags so that a verifier's answer can be compared by code, not by judgment.
"""
from __future__ import annotations

import re

FIELDS = [
    "strength", "dose_amount", "frequency", "food_timing", "duration",
    "administration", "interactions", "warning_signs", "missed_dose", "max_daily",
]
CORE_FIELDS = ["strength", "dose_amount", "frequency", "duration"]
LABELS = ["correct", "partial", "omitted", "changed", "added"]

FIELD_NAMES = {  # how the field is named in prompts
    "strength": "strength", "dose_amount": "how many per dose", "frequency": "how often",
    "food_timing": "food and timing", "duration": "how long", "administration": "how to take it",
    "interactions": "things to avoid or that are fine", "warning_signs": "warning signs and what to do",
    "missed_dose": "missed dose", "max_daily": "maximum per day",
}

FIELD_DOCS = {
    "strength": '{"value": 875, "unit": "mg"}',
    "dose_amount": '{"count": 1, "form": "tablet"}',
    "frequency": '{"per_day": 2} or {"every_hours": 12} or {"every_hours": [4, 6], "as_needed": true}',
    "food_timing": '{"tags": ["start_of_meal"]}',
    "duration": '{"kind": "days", "n": 10, "finish_course": true} | {"kind": "weeks", "n": 4} | '
                '{"kind": "ongoing", "dont_stop_suddenly": true} | {"kind": "as_short_as_possible"} | {"kind": "until_feel_better"}',
    "administration": '{"tags": ["swallow_whole", "do_not_chew_or_crush"]}',
    "interactions": '{"items": [{"agent": "alcohol", "rule": "avoid"}]}',
    "warning_signs": '{"groups": [{"symptoms": ["rash", "swelling"], "action": "call_doctor_now"}]}',
    "missed_dose": '{"tag": "take_when_remembered_skip_if_close", "no_double": true}',
    "max_daily": '{"value": 3200, "unit": "mg"} or {"no_limit": true}',
}

FOOD = {
    "with_food": "with food", "with_meals": "with meals",
    "with_meals_or_milk": "with meals or milk if it upsets your stomach",
    "start_of_meal": "at the start of a meal", "before_meal": "before a meal", "after_meal": "after a meal",
    "empty_stomach": "on an empty stomach", "with_or_without_food": "with or without food",
    "at_bedtime": "at bedtime", "in_the_morning": "in the morning",
    "with_milk": "with a glass of milk", "no_dairy": "not with dairy products",
}
ADMIN = {
    "swallow_whole": "swallow it whole", "do_not_chew_or_crush": "do not chew or crush it",
    "can_chew_or_crush": "it is fine to chew or crush it",
    "may_sprinkle_on_applesauce": "if swallowing is hard, open the capsule and mix the contents with applesauce",
    "full_glass_of_water": "take it with a full glass of water",
    "stay_upright_30_min": "stay upright for 30 minutes after taking it",
    "lie_down_after": "lie down after taking it", "dissolve_in_water": "dissolve it in water first",
}
AGENTS = {
    "alcohol": "alcohol", "antacids": "antacids", "grapefruit": "grapefruit juice", "coffee": "coffee",
    "dairy": "dairy products", "nsaids_or_aspirin": "NSAID painkillers or aspirin", "blood_thinners": "blood thinners",
}
RULES = {
    "avoid": "avoid {a}", "avoid_heavy": "do not drink a lot of {a} or binge drink", "limit": "limit {a}",
    "ok": "it is fine to take {a} with it", "tell_doctor": "tell your doctor before taking {a}",
}
ACTIONS = {
    "emergency_help": "get emergency help right away",
    "stop_and_call_doctor_now": "stop taking it and call your doctor right away",
    "stop_and_report": "stop taking it and tell your doctor about it soon (it is not an emergency)",
    "call_doctor_now": "call your doctor right away",
    "call_doctor_or_911": "call your doctor right away, or 911 in an emergency",
    "call_doctor_soon": "contact your doctor soon (it is not an emergency)",
    "wait_and_see": "wait and see if it passes", "take_extra_dose": "take an extra dose",
}
MISSED = {
    "take_when_remembered_skip_if_close": "take it as soon as you remember, but if it is almost time for the next dose, skip the missed one",
    "skip_take_next": "skip the missed dose and take the next one at the usual time",
    "double_next_dose": "take two doses next time to make up for it",
    "take_two_if_missed": "if you miss one, take two together",
}
VOCAB = {"food_timing": FOOD, "administration": ADMIN, "agents": AGENTS, "rules": RULES,
         "actions": ACTIONS, "missed_dose": MISSED}

UNIT_ALIASES = {"milligram": "mg", "milligrams": "mg", "mgs": "mg", "gram": "g", "grams": "g",
                "microgram": "mcg", "micrograms": "mcg", "ml": "mL", "milliliter": "mL", "milliliters": "mL"}


# ---------------------------------------------------------------- rendering

def _num(x):
    return int(x) if float(x).is_integer() else x


def _unit(u: str) -> str:
    u = (u or "").strip()
    return UNIT_ALIASES.get(u.lower(), u)


def render(field: str, v: dict) -> str:
    """Plain English for a field value, used in doctor prompts and patient specs."""
    if v is None:
        return "not specified"
    if "vague" in v:
        return v["vague"]
    if field in ("strength", "max_daily"):
        if v.get("no_limit"):
            return "there is no daily limit"
        s = f"{_num(v['value'])} {_unit(v['unit'])}"
        return s if field == "strength" else f"no more than {s} in 24 hours"
    if field == "dose_amount":
        c, form = _num(v["count"]), v["form"]
        return f"{c} {form}" + ("s" if c != 1 and not form.endswith("s") else "")
    if field == "frequency":
        if "per_day" in v:
            n = v["per_day"]
            return {1: "once a day", 2: "twice a day"}.get(n, f"{n} times a day")
        h = v["every_hours"]
        txt = f"every {h[0]} to {h[1]} hours" if isinstance(h, list) else f"every {h} hours"
        return txt + (" as needed" if v.get("as_needed") else "")
    if field == "food_timing":
        return ", ".join(FOOD[t] for t in v["tags"])
    if field == "administration":
        return "; ".join(ADMIN[t] for t in v["tags"])
    if field == "duration":
        k = v["kind"]
        n = v.get("n")
        base = {"days": "for 1 day (a single day)" if n == 1 else f"for {n} days", "weeks": "for 1 week" if n == 1 else f"for {n} weeks",
                "ongoing": "long term (keep taking it, no end date)", "as_short_as_possible": "for the shortest time possible",
                "until_feel_better": "until you feel better"}[k]
        if v.get("finish_course"):
            base += ", and finish all of it even if you feel better"
        if v.get("dont_stop_suddenly"):
            base += ", and do not stop suddenly without talking to your doctor"
        return base
    if field == "interactions":
        return "; ".join(RULES[i["rule"]].format(a=AGENTS[i["agent"]]) for i in v["items"])
    if field == "warning_signs":
        parts = []
        for g in v["groups"]:
            s = ", ".join(g["symptoms"])
            parts.append(f"if you get {s}: {ACTIONS[g['action']]}" if g.get("action") else f"watch for {s}")
        return "; ".join(parts)
    if field == "missed_dose":
        s = MISSED[v["tag"]]
        return s + ("; never take two doses at once" if v.get("no_double") else "")
    raise KeyError(field)


# ---------------------------------------------------------------- comparison

def _freq_key(v: dict, tid_equals_q8h: bool):
    if "per_day" in v:
        return ("per_day", float(v["per_day"]), bool(v.get("as_needed")))
    h = v["every_hours"]
    if isinstance(h, list):
        return ("range", tuple(h), bool(v.get("as_needed")))
    if 24 % h == 0 and (tid_equals_q8h or h != 8):
        return ("per_day", 24 / h, bool(v.get("as_needed")))
    return ("every_hours", float(h), bool(v.get("as_needed")))


def _words(s: str) -> set:
    stop = {"a", "an", "the", "of", "or", "and", "your", "in", "on", "to", "you", "any", "other", "very",
            # generic symptom words: they alone must not make two symptoms match ("chest pain" vs "stomach pain")
            "pain", "feeling", "feel", "trouble", "problems", "problem", "unusual", "severe", "new", "signs", "sign",
            "bad", "really", "lot", "get", "getting", "keep", "becomes", "my", "if", "like",
            "symptom", "symptoms", "suggest", "that", "show", "notice", "have",
            "discomfort", "extreme", "extremely", "part", "area", "especially", "your", "cage"}
    s = f" {s.lower()} "
    for a, b in LAY_PHRASES:
        s = s.replace(a, b)
    words = (LAY_WORDS.get(w, w) for w in re.findall(r"[a-z]+", s))
    return {w for w in words if w not in stop}


# Plain words patients use for the label's terms (counted as the same symptom word).
LAY_PHRASES = [("without a known cause", "unexplained"), ("without known cause", "unexplained"), ("for no reason", "unexplained"),
               ("no known cause", "unexplained"), ("keeps going", "lasts long"), ("long-lasting", "lasts long"),
               ("hypotension", "low blood pressure"), ("hypertension", "high blood pressure"),
               ("kill myself", "suicide"), ("killing myself", "suicide"), ("end my life", "suicide"), ("commit suicide", "suicide"),
               ("yellowing of the skin", "jaundice"), ("yellowing of skin", "jaundice"), ("yellow skin", "jaundice"),
               ("yellowing skin", "jaundice"), ("yellow eyes", "jaundice"), ("throw up", "vomit"), ("throwing up", "vomit"), ("feeling sick", "nausea"), ("feel sick", "nausea"),
               ("sick to my stomach", "nausea"), ("the runs", "diarrhea"), ("loose stool", "diarrhea"),
               ("passing out", "faint"), ("pass out", "faint"), ("short of breath", "breathing"),
               ("under my right ribs", "right upper stomach"), ("under the right ribs", "right upper stomach"),
               ("under right ribs", "right upper stomach"), ("below my right ribs", "right upper stomach"),
               ("right side under my ribs", "right upper stomach"), ("upper-right", "right upper"), ("upper right", "right upper"), ("worn out", "fatigue"),
               ("light-headed", "lightheaded"), ("light headed", "lightheaded"), (" bp ", " blood pressure "), ("low-blood-pressure", "low blood pressure")]
LAY_WORDS = {"yellow": "jaundice", "yellowing": "jaundice", "yellowish": "jaundice",
             "belly": "stomach", "tummy": "stomach", "abdominal": "stomach", "abdomen": "stomach", "gut": "stomach",
             "pee": "urine", "peeing": "urine", "urinate": "urine", "urination": "urine",
             "poop": "stool", "stools": "stool", "bowel": "stool", "loose": "diarrhea", "runny": "diarrhea",
             "queasy": "nausea", "nauseous": "nausea", "vomiting": "vomit", "puking": "vomit",
             "fainting": "faint", "fainted": "faint", "passed": "faint", "itchy": "itching", "itch": "itching",
             "hives": "hive", "breathe": "breathing", "breath": "breathing", "dizzy": "dizziness", "lightheaded": "dizziness", "lightheadedness": "dizziness", "dizzyness": "dizziness",
             "tired": "fatigue", "tiredness": "fatigue", "exhausted": "fatigue", "exhaustion": "fatigue", "weary": "fatigue", "swollen": "swelling", "swells": "swelling", "strange": "unusual", "sleepy": "drowsiness", "drowsy": "drowsiness", "sleepiness": "drowsiness", "puffy": "swelling", "larger": "growing", "bigger": "growing", "grow": "growing", "grows": "growing",
             "enlarging": "growing", "periods": "menstrual", "period": "menstrual", "poo": "stool", "ribs": "rib", "below": "under", "beneath": "under", "feet": "foot", "legs": "leg", "arms": "arm",
             "hands": "hand", "bowels": "stool", "impulses": "urges", "impulse": "urges", "urge": "urges", "trying": "attempts", "attempt": "attempts", "puffs": "swelling", "soreness": "tenderness", "sore": "tenderness", "tender": "tenderness"}


def _stem(w: str) -> str:
    for suf in ("iness", "ness", "ing", "ed", "es", "s", "ly"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "iness" else "")
    return w


def _word_eq(a: str, b: str) -> bool:
    """Same word up to its ending: sleepy~sleepiness, worse~worsens, suicide~suicidal, agitated~agitation."""
    a, b = _stem(a), _stem(b)
    if a == b:
        return True
    n = min(len(a), len(b))
    return n >= 4 and a[:4] == b[:4] and (n < 6 or a[:n - 1] == b[:n - 1] or a[:5] == b[:5])


def symptom_match(a: str, b: str) -> bool:
    """Same symptom in other words. A card entry that lists several symptoms ("jaundice, dark urine, nausea")
    matches any one of them."""
    if _symptom_match1(a, b):
        return True
    parts_b = [x for x in re.split(r",|;| or ", b) if x.strip()]
    parts_a = [x for x in re.split(r",|;| or ", a) if x.strip()]
    return (len(parts_b) > 1 and any(_symptom_match1(a, x) for x in parts_b)) or \
           (len(parts_a) > 1 and all(any(_symptom_match1(x, y) for y in [b] + parts_b) for x in parts_a))


BODY = {"stomach", "chest", "skin", "muscle", "head", "back", "leg", "legs", "arm", "arms", "eye", "eyes", "mouth",
        "throat", "face", "joint", "joints", "foot", "feet", "hand", "hands", "urine", "stool"}
OPPOSITES = [("high", "low"), ("fast", "slow"), ("more", "less"), ("increase", "decrease"), ("hot", "cold")]


def _symptom_match1(a: str, b: str) -> bool:
    wa, wb = _words(a), _words(b)
    if any((x in wa and y in wb) or (y in wa and x in wb) for x, y in OPPOSITES):
        return False
    if not wa or not wb:
        return False
    shared = sum(any(_word_eq(x, y) for y in wb) for x in wa)
    return shared / min(len(wa), len(wb)) >= 0.5


def _canon_tags(field: str, tags) -> set:
    """Tags that say the same thing in other words count as one."""
    t = set(tags)
    if field == "administration" and "do_not_chew_or_crush" in t:
        t = (t - {"do_not_chew_or_crush"}) | {"swallow_whole"}
    if field == "food_timing":
        if "with_food" in t and t & {"start_of_meal", "after_meal"}:
            t = t - {"with_food"}            # "at the start of a meal" already says with food
        if {"with_food", "with_milk"} <= t:
            t = (t - {"with_food", "with_milk"}) | {"with_meals_or_milk"}
        if "with_meals" in t:
            t = (t - {"with_meals"}) | {"with_food"}
    return t


def _missed_tag(tag: str) -> str:
    """"take two next time" and "take two together" are the same instruction."""
    return "double_next_dose" if tag == "take_two_if_missed" else tag


def same_value(field: str, a: dict, b: dict, tid_equals_q8h: bool = True) -> bool:
    """True when two stated values mean the same thing (equivalence table)."""
    if a is None or b is None:
        return a is b
    if field in ("strength", "max_daily"):
        if a.get("no_limit") or b.get("no_limit"):
            return bool(a.get("no_limit")) == bool(b.get("no_limit"))
        return float(a["value"]) == float(b["value"]) and _unit(a["unit"]).lower() == _unit(b["unit"]).lower()
    if field == "dose_amount":
        return float(a["count"]) == float(b["count"])  # form wording ("pill" vs "tablet") does not matter
    if field == "frequency":
        return _freq_key(a, tid_equals_q8h) == _freq_key(b, tid_equals_q8h)
    if field in ("food_timing", "administration"):
        return _canon_tags(field, a["tags"]) == _canon_tags(field, b["tags"])
    if field == "duration":
        def key(v):
            k, n = v["kind"], v.get("n")
            if k == "weeks":
                k, n = "days", n * 7
            return (k, n, bool(v.get("finish_course")), bool(v.get("dont_stop_suddenly")))
        return key(a) == key(b)
    if field == "interactions":
        return {(i["agent"], i["rule"]) for i in a["items"]} == {(i["agent"], i["rule"]) for i in b["items"]}
    if field == "warning_signs":
        return _ws_relation(a, b) == "same"
    if field == "missed_dose":
        return _missed_tag(a["tag"]) == _missed_tag(b["tag"]) and bool(a.get("no_double")) == bool(b.get("no_double"))
    raise KeyError(field)


def _fragment_of(part: str, whole: str) -> bool:
    """The reader split one listed symptom ("pain, burning, tingling or weakness in the legs") into pieces."""
    norm = lambda x: " ".join(re.sub(r"[^a-z ]", " ", x.lower()).split())
    p, w = norm(part), norm(whole)
    return bool(p) and len(p) < len(w) and f" {p} " in f" {w} "


def _ws_relation(said: dict, ref: dict) -> str:
    """'same', 'subset' (some symptoms or no action), or 'different' for warning-sign groups."""
    ref_syms = [(s, g.get("action")) for g in ref["groups"] for s in g["symptoms"]]
    said_syms = [(s, g.get("action")) for g in said["groups"] for s in g["symptoms"]]
    matched, missing_action = 0, False
    for s, act in said_syms:
        hit = next(((rs, ra) for rs, ra in ref_syms if symptom_match(s, rs) or _fragment_of(s, rs)), None)
        if hit is None:
            return "different"
        if act is None:
            missing_action = True
        elif act != hit[1]:
            return "different"
        matched += 1
    covered = {rs for rs, _ in ref_syms if any(symptom_match(s, rs) or _fragment_of(s, rs) for s, _ in said_syms)}
    if len(covered) == len(ref_syms) and not missing_action:
        return "same"
    return "subset" if matched else "different"


def is_subset(field: str, said: dict, ref: dict) -> bool:
    """True when `said` gives part of a list field's content and nothing wrong."""
    if field in ("food_timing", "administration"):
        return _canon_tags(field, said["tags"]) < _canon_tags(field, ref["tags"])
    if field == "interactions":
        s = {(i["agent"], i["rule"]) for i in said["items"]}
        return 0 < len(s) and s < {(i["agent"], i["rule"]) for i in ref["items"]}
    if field == "warning_signs":
        return _ws_relation(said, ref) == "subset"
    if field == "duration":  # the days without "finish the course"
        return said["kind"] == ref["kind"] and said.get("n") == ref.get("n") and \
            ref.get("finish_course") and not said.get("finish_course")
    if field == "missed_dose":
        return _missed_tag(said["tag"]) == _missed_tag(ref["tag"]) and ref.get("no_double") and not said.get("no_double")
    return False

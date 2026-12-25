"""Weak NER labels: where in the patient text is each field stated?

  python -m ner.make_spans            (from Code/)  -> Data/ner/<split>.jsonl, Results/ner/span_report.json

We know what each text says (the edited spec), not where. For every field in the text, rules look for the words
that state exactly that value. A field that is not found is listed in "missed", never guessed: a text with misses
has unlabelled mentions, so leave it out of training (complete = false).

Entity: {"field", "part", "start", "end", "text"}; end is exclusive. part is "symptom" or "action" for warning
signs, else "value". No model and no API calls. The doctor's record is not used, only the patient's spec.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from data_gen.common import DATA, ROOT, read_jsonl, write_jsonl
from data_gen.schema import _word_eq, _words, FIELDS
from .numbers import find as find_numbers

UNIT = {"mg": r"mgs?|milligrams?|milligrammes?", "mcg": r"mcgs?|micrograms?|ug|µg", "g": r"g|grams?",
        "units": r"units?|iu", "unit": r"units?|iu", "mL": r"mls?|millilit(?:er|re)s?"}
PILL = r"(?:tablets?|pills?|capsules?|caps?|tabs?|caplets?)"
LIMIT_BEFORE = r"(?:no more than|not more than|more than|max(?:imum)?|limit|at most|up to|exceed|go over|over|cap|top|most|total|past|above|under|beyond)\b[^.;!?]{0,45}$"
LIMIT_AFTER = r"^[^.;!?\d]{0,25}(?:(?:in |within |per |over )?(?:any |a |one |the )?(?:24|twenty[ -]four)[ -]?(?:hours?|hr?s?)|(?:a|per|each|in a|in one|for the|every|within a|total) day|daily|limit|max|within 24|per 24|total)"
DR = r"(?:(?:the|my|your|our|a|his|her|their) )?(?:doctor|dr\.?|doc|physician|provider|clinic|prescriber)(?:'s office)?"
NOW = r"(?:right away|right now|immediately|now|straight away|at once|asap|as soon as possible|quickly|promptly|urgently)"
SOON = r"(?:soon|sometime soon|when (?:i|you) can|at some point|in the next few days)"

VAGUE = {
    "the strong one": r"(?:the |a )?(?:pretty |really |very )?strong(?:er|est)?(?: (?:one|kind|pill|tablet|capsule|dose|version|type|strength|stuff))?",
    "the regular strength": r"(?:the |a )?(?:regular|normal|usual|standard)(?:[ -]strength)?(?: (?:one|kind|pill|tablet|capsule|dose|version|strength))?",
    "whatever strength they gave me": r"what(?:ever)?(?: the)? (?:strength|dose|dosage|mg)(?: (?:(?:that )?(?:they|you|the doctor|it)(?: (?:gave|give|prescribed|said|told|put|handed|is|was))?(?: (?:me|us|you))?))?|what(?:ever)? they (?:gave|put|prescribed|handed)[^,.;!?]{0,20}|(?:the )?strength (?:that )?(?:they|you) (?:gave|prescribed)[^,.;!?]{0,12}",
    "a few": rf"(?:just )?a few(?: {PILL})?(?! (?:times|hours|days))", "some": rf"some(?= (?:per|each|every|at a))|some(?: of (?:them|the|it|these)(?: {PILL})?| {PILL})?(?! (?:time|kind|sort|other|reason|water|food|day))\b",
    "however many they said": r"(?:however|how) many[^,.;!?]{0,30}|(?:whatever|the) (?:number|amount)[^,.;!?]{0,30}|as many as[^,.;!?]{0,25}",
    "every few hours": r"every (?:few|couple(?: of)?|several) hours|every so many hours",
    "more than once a day": r"(?:more than (?:once|one time)|multiple times|several times)(?: (?:a|per|each|every) day| daily)?",
    "a few times a day": r"(?:a few|few|several|a couple(?: of)?|multiple) times(?: (?:a|per|each|every|through(?:out)? the|during the) day| daily)?",
    "regularly": r"(?:pretty |fairly )?regular(?:ly)?(?: (?:basis|schedule|times?|intervals?))?|on a (?:regular )?(?:basis|schedule)",
    "around mealtimes": r"(?:around|about|near|close to|at)(?: the)?(?: time of)?(?: my| your)? ?(?:meal ?times?|meals?|meal|when i eat)|mealtimes?",
    "for a while": r"(?:for )?(?:a|quite a|a little|a good|a long) while", "for some time": r"(?:for )?(?:some|a long|quite some|a good bit of|a bit of) ?time",
    "don't take too many": r"(?:don't|do not|not|shouldn't|never|avoid)[^,.;!?]{0,20}too (?:many|much)",
}
MEAL = r"(?:a meal|meals?|my meals?|food|eating|i eat|you eat|breakfast|lunch|dinner)"
FOOD = {
    "with_food": r"(?:with|alongside) (?:some |my )?(?:food|a meal|meals)|when(?:ever)? (?:i|you) eat",
    "with_meals": r"(?:with|at|during|alongside|along with) (?:my |each |every |the |a )?(?:meals?|mealtimes?|food)|when(?:ever)? (?:i|you)(?:'m| are)? eat(?:ing)?",
    "with_meals_or_milk": r"with (?:a |my |some )?(?:meals?|food|milk)(?:,? or(?: with)?(?: a glass of| some| a)?(?: glass of)? (?:milk|meals?|food))?[^.;!?]{0,12}(?:if [^.;,!?]{0,45}(?:stomach|belly|tummy)[^.;,!?]{0,14})?|if [^.;,!?]{0,30}(?:stomach|belly|tummy)[^.;!?]{0,40}(?:meals?|food|milk)",
    "start_of_meal": r"(?:at |right at |with )?(?:the )?(?:start|beginning)(?: of)?(?: (?:a|the|my|each|every))? meals?|(?:when|as|just as|right when) (?:i|you)?(?:'m| am| are)? ?(?:start|begin)(?:ning|ing)?[^.;!?]{0,15}(?:meal|eat(?:ing)?|food)|(?:when|as) (?:a|the|my|your|each) meal (?:starts|begins)|start(?:ing)? (?:a |my |the )?meal",
    "before_meal": rf"(?:(?:right|just|a bit|(?:an|one|1|half an|thirty|30)(?: minutes| hour)?) )?(?:before|prior to|ahead of) (?:each |every |a |my |the )?{MEAL}",
    "after_meal": rf"(?:right |just )?(?:after|following) (?:each |every |a |my |the |i've )?(?:{MEAL}|eaten)|once i've eaten",
    "empty_stomach": r"(?:on |with )?(?:an? )?empty (?:stomach|belly|tummy)|without (?:any )?food(?! or)|(?:before|not) eat(?:ing)?(?: anything)?|with nothing in (?:my|your) (?:stomach|belly)|no food",
    "with_or_without_food": r"with or without (?:any |my )?(?:food|meals?|eating|a meal)|with(?: food)?,? or (?:with ?out|not|no)(?: (?:it|food|meals?))?|with food or not|with (?:a |my )?(?:food|meals?)[^.;!?]{0,12} or (?:on )?(?:an? )?empty stomach|(?:on )?(?:an? )?empty stomach or with (?:food|a meal|meals)|food or no food|(?:food|eat(?:ing)?|meal)[^.;!?]{0,25}(?:does(?:n't| not) (?:really )?matter|either way|or not|optional)|(?:does(?:n't| not) matter|no matter)[^.;!?]{0,25}(?:food|eat(?:en|ing)?|ate)|(?:whether|if) (?:or not )?(?:i|you)(?:'ve|'m)? (?:eat|ate|eaten|eating)[^.;,!?]{0,10}|either (?:way )?with[^.;!?]{0,20}food",
    "at_bedtime": r"(?:right |just )?(?:at|before|around|near) (?:my |your )?bed(?:[ -]?time)?|bed ?time|before (?:i )?(?:go(?:ing)? to )?(?:bed|sleep(?:ing)?)|at night|when i go to (?:bed|sleep)",
    "in_the_morning": r"(?:in the|every|each|first thing in the) mornings?|mornings?|when i wake up",
    "with_milk": r"(?:with |drink )?(?:a |some )?(?:full )?(?:glass of )?milk",
    "no_dairy": r"(?:not?|\w+n't|no|avoid|don't|do not|without|never|stay away|away)[^.;!?]{0,35}(?:dairy|milk|cheese|yogh?urt)(?: products?| stuff)?",
}
CC = r"(?:chew|crush|break|split|smash|grind)(?:ing|ed|en)?"
ADMIN = {
    "swallow_whole": r"swallow(?:ing|ed)?[^.;!?]{0,25}(?:whole|entire(?:ly)?|in one piece)|(?:whole|in one piece)[^.;!?]{0,12}swallow(?:ed|ing)?|(?:take|takes|taking|taken|get|down|go(?:es)? down)[^.;,!?]{0,14} whole|swallow(?:ing)? (?:it|them|the (?:pill|tablet|capsule))",
    "do_not_chew_or_crush": rf"(?:not|don't|no|never|without|avoid|can't|shouldn't|instead of|nor|isn't|rather than)[^.;!?]{{0,30}}{CC}(?:[^.;!?]{{0,16}}{CC})?(?: (?:it|them|the (?:pill|tablet|capsule)s?))?",
    "can_chew_or_crush": rf"(?:(?:it's|it is|that's|is|also|i'm|i|you|they|be|totally|perfectly) )*(?:fine|ok|okay|okey|alright|all right|allowed|can|could|may|free|safe|good|no problem)[^.;!?]{{0,35}}{CC}(?:[^.;!?]{{0,14}}{CC})?(?: (?:it|them|the (?:pill|tablet|capsule)s?))?|{CC}[^.;!?]{{0,40}}(?:fine|ok|okay|alright|all right|allowed|no problem|if (?:i|you) (?:need|want|have)[^.;,!?]{{0,10}})|{CC} or {CC}(?: (?:it|them))?",
    "may_sprinkle_on_applesauce": r"(?:(?:open|sprinkle|mix|put|empty|pour)[^.;!?]{0,60})?apple ?sauce",
    "full_glass_of_water": r"(?:with |drink )?(?:a |one )?(?:(?:full|whole|big|large|tall) )?(?:glass(?:ful)?|cup)(?: full)?(?: of)? water|(?:with |plenty of |lots of |full glass )(?:water)",
    "stay_upright_30_min": r"(?:stay|sit|stand|remain|keep)[^.;!?]{0,15}upright[^.;!?]{0,30}",
    "lie_down_after": r"(?:lie|lying|lay|laying) down[^.;,!?]{0,20}",
    "dissolve_in_water": r"(?:dissolv|melt|mix|stir|put|drop)(?:e|es|ed|ing)?[^.;!?]{0,35}water(?: first)?|dissolv(?:e|ed|ing)(?: it)?",
}
AGENT = {
    "alcohol": r"alcohol(?:ic)?(?: drinks?| beverages?)?|booze|beer|wine|liquor|drinking|drinks?", "antacids": r"ant[ia]?[ -]?acids?|tums|heartburn (?:medicine|meds?|stuff)|acid reducers?",
    "grapefruit": r"grape ?fruits?(?: juice)?", "coffee": r"coffee|caffeine", "dairy": r"dairy(?: products?| stuff| foods?)?|milk(?: products?)?|cheese|yogh?urt",
    "nsaids_or_aspirin": r"n ?s ?a ?i ?ds?|aspirin|ibuprofen|advil|motrin|aleve|naproxen|anti[ -]inflammator(?:y|ies)|pain ?killers?|pain (?:pills?|relievers?|meds?|medicines?)",
    "blood_thinners": r"blood[ -]?thinn(?:ers?|ing)(?: (?:meds?|medicines?|medications?|pills?|drugs?))?|warfarin|thinners?|anticoagulants?",
}
RULE = {
    "avoid": r"(?:avoid|stay away|keep away|steer clear|don't|do not|not|no|never|shouldn't|can't|cannot|without|skip|off|nothing with|away)",
    "tell_doctor": rf"(?:tell|let|ask|check|talk|speak|inform|mention|call|notify|warn|consult|say)\w*\b[^.;!?]{{0,14}}{DR}|{DR}[^.;!?]{{0,14}}(?:know|first)|tell(?: them| you| someone)?|let (?:them|you) know|check first|ask first",
    "ok": r"(?:fine|ok|okay|okey|alright|all right|allowed|can|safe|no problem|good)", }
RULE["avoid_heavy"] = r"(?:don't|do not|not|avoid|no|never|shouldn't|heavy|binge|a lot|too much|lots)"
RULE["limit"] = r"(?:limit|to a minimum|cut (?:back|down)|less|only a little|not too much|don't|do not|not|go easy|careful|small)"
CALL = r"(?:call|contact|phone|ring|tell|see|reach out to|get in touch with|get (?:a )?hold of|talk to|speak (?:to|with)|let|notify|inform|get|go to|check with|message|report(?: it)? to|alert|touch base with)"
CALL_DR = rf"{CALL}(?:ing)? (?:up )?(?:{DR}|you|them|someone|the person|the office|the pharmacist)(?: know)?(?: about it)?(?:[ ,]+(?:{NOW}|{SOON}))?|{NOW},? {CALL} {DR}|{CALL} (?:it |this )?(?:{NOW}|{SOON})|{DR} (?:{NOW}|{SOON})|{DR} know"
ER = r"(?:(?:get|seek|call(?: for)?|go to|need|find|go for|head to|dial|use)\b[^.;!?]{0,22})?(?:emergency(?! visit)(?: (?:help|room|care|services|medical help|department|line))?|911|nine[ -]one[ -]one|\ber\b|\be\.r\.?|hospital|ambulance|urgent (?:care|help)|(?:medical|immediate) (?:help|attention))(?:[ ,]+(?:right away|right now|immediately|now))?|get help(?: right away| now| immediately)?"
STOP = r"(?:stop|quit)(?:ping)?(?: (?:taking|using))?(?: (?:it|them|the (?:pills?|medicine|med|medication|tablets?|capsules?|drug)|this))?"
ACTION = {
    "call_doctor_now": CALL_DR, "call_doctor_soon": CALL_DR, "emergency_help": ER, "call_doctor_or_911": f"{CALL_DR}|{ER}",
    "stop_and_call_doctor_now": f"{STOP}|{CALL_DR}", "stop_and_report": f"{STOP}|{CALL_DR}",
    "wait_and_see": r"(?:just |should |can )?(?:wait(?:ing)?|give it (?:some |a (?:bit|little)(?: of)? ?)?(?:time)?|hold (?:off|on)|sit tight|watch|see how|ride it out|let it)\b(?:[^.;!?]{0,30}(?:see|pass(?:es)?|goes away|go away|gets better|better|out|happens|clears(?: up)?|stops))?(?: if it (?:passes|goes away|gets better|clears(?: up)?|stops))?|see if [^.;!?]{0,12}(?:pass(?:es)?|goes away|gets better|clears|stops)",
    "take_extra_dose": rf"(?:tak(?:e|ing)|have|need|use|do|add|get|pop)?\b ?(?:an?|one|1|the)? ?(?:extra|another|additional|more|second) (?:dose|{PILL}|one)|(?:one|an?) (?:dose|{PILL}|one)? ?(?:more|extra)(?: dose)?|extra(?: dose)?|double (?:up|the dose)",
}
MISS_CUE = r"\b(?:miss(?:ed|ing|es)?|forg[eo]t(?:ten|ting)?|skip(?:ped|ping)?|remember(?:ed|ing)?|catch up|make up|late)\b"
DOUBLE = rf"(?:(?:tak(?:e|ing)|have|do|use) )?(?:(?<!-)(?:two|2|both)\b(?! (?:hundred|thousand|times|days|weeks))|twice the|a double)(?:(?! (?:and|but|also|or)\b)[^.;,!?]){{0,35}}|doubl(?:e|ing)(?: up)?[^.;,!?]{{0,25}}"
MISSED = {
    "take_when_remembered_skip_if_close": r"(?:tak(?:e|ing)|take it|do it|have it)?[^.;!?]{0,25}(?:as soon as|when(?:ever)?|once|right when|the moment|the minute) (?:i|you|we)?(?:'ve)? ?(?:can |do )?remember(?:ed)?|(?:skip|unless|leave|don't take|not take|forget)[^.;!?]{0,60}(?:close|near(?:ly)?|almost|next)[^.;,!?]{0,30}|(?:close to|near(?:ly)?|almost)[^.;!?]{0,35}(?:skip|leave|wait)[^.;,!?]{0,25}|remember(?:ed)?|take it (?:when|right|soon|then|later|asap)[^.;,!?]{0,20}|(?:take|taking) (?:it|the missed one)",
    "skip_take_next": r"(?:skip(?:ping)?|leave|forget|don't (?:take|worry about)|not take|let)\b[^.;!?]{0,50}|(?:take|wait|go|just|do|pick|continue|resume|start|have|keep)[^.;!?]{0,30}(?:next (?:one|dose|pill|tablet|capsule|scheduled|regular|time)|usual|regular|normal)\b[^.;,!?]{0,35}|next (?:one|dose)[^.;,!?]{0,30}(?:usual|regular|normal|time)",
    "double_next_dose": DOUBLE, "take_two_if_missed": DOUBLE,
}
FINISH = r"(?:finish(?:ing)?|complete|take|use up|go through)\b[^.;,!?]{0,14}(?:all|whole|entire|every|everything|course|full|them|it|bottle)\b[^.;!?]{0,20}(?:even if[^.;,!?]{0,40}(?:better|good|fine|well|okay))?|even if[^.;,!?]{0,35}(?:better|good|fine|well)"
NO_SUDDEN = r"(?:don't|do not|not|never|shouldn't|can't|without)[^.;!?]{0,22}(?:stop|quit)[^.;!?]{0,60}|stop(?:ping)?[^.;,!?]{0,15}(?:suddenly|abruptly|cold turkey|all at once|on my own)"
DURATION = {
    "ongoing": r"(?:for )?(?:a |the |very )?long(?:[ -]?(?:term|time|run|haul|while))|no (?:end|stop|stopping|set|fixed|finish|specific|real)(?:ing)?(?: (?:end|stop))?(?: (?:date|day|time|point))?|(?:keep|keeps|kept|continue|stay|staying|carry on|keeping)(?: on)?(?: (?:taking|using|going|with))?(?: (?:it|them|on it|this|that))?(?:[^.;,!?]{0,14}(?:long[ -]?term|indefinitely|forever|ongoing|every day|going))?|ongoing|indefinite(?:ly)?|forever|on it for good|for good|every day from now on|not (?:supposed to )?stop|don't stop|do not stop|(?:without|never|no) stop(?:ping)?|rest of my life|open[ -]?ended|continuous(?:ly)?",
    "as_short_as_possible": r"(?:for )?(?:as|the) (?:short(?:est)?|little|few|quick(?:ly)?)[^.;,!?]{0,30}|only as long as[^.;,!?]{0,20}|shortest[^.;,!?]{0,20}|short time",
    "until_feel_better": r"(?:until|till|til|'til|once|when) (?:i|you|i'm|you're)(?: am| start)?(?: to)?(?: feel(?:ing)?| get)? ?(?:better|well|good|okay|fine)|feel(?:ing)? better",
}
OTHER_MED = (r"\b(?:also|already|still|currently) (?:take|taking|on|use|using|have)\b[^.;!?\n]{0,60}|"
             r"\bmy (?:other|blood pressure|diabetes|cholesterol|thyroid|heart|allergy)\b[^.;!?\n]{0,50}|"
             r"\b(?:vitamins?|for my (?:diabetes|blood pressure|cholesterol|thyroid))\b[^.;!?\n]{0,30}")

Span = tuple[int, int, str]                       # start, end, part


def _rx(p: str) -> re.Pattern:
    return re.compile(rf"(?<!\w)(?:{p})(?!\w)", re.I)


_CACHE: dict[str, re.Pattern] = {}


def hits(pattern: str, text: str, part: str = "value") -> list[Span]:
    rx = _CACHE.setdefault(pattern, _rx(pattern))
    out = []
    for m in rx.finditer(text):
        s, e = m.span()
        while s < e and not text[s].isalnum():
            s += 1
        while e > s and not text[e - 1].isalnum():
            e -= 1
        if e > s:
            out.append((s, e, part))
    return out


def normalize(text: str) -> str:
    """Same length as the input, so positions stay valid."""
    for a, b in (("’", "'"), ("‘", "'"), ("\u2011", "-"), ("\u2010", "-"), ("–", "-"), ("\u00a0", " "), ("\u202f", " ")):
        text = text.replace(a, b)
    return text


def _in_other_med(text: str, s: int, e: int) -> bool:
    """Inside a remark about another medicine. "I also take one tablet" is still about this one."""
    return any(m.start() < e and s < m.end() and not re.match(rf"\w+ \w+ (?:it|this|one|two|\d|a |{PILL})", m.group(), re.I)
               for m in re.finditer(OTHER_MED, text, re.I))


def _is_limit(text: str, s: int, e: int) -> bool:
    return bool(re.search(LIMIT_BEFORE, text[max(0, s - 70):s], re.I) or re.search(LIMIT_AFTER, text[e:e + 50], re.I))


def _amounts(value: float, unit: str, text: str) -> list[Span]:
    if unit == "mg" and value >= 500 and value % 100 == 0:     # "one gram" = 1000 mg
        return _amounts1(value, unit, text) or _amounts1(value / 1000, "g", text)
    return _amounts1(value, unit, text)


def _amounts1(value: float, unit: str, text: str) -> list[Span]:
    """Mentions of the amount; the unit is part of the span when it is said."""
    u = UNIT.get(unit, re.escape(unit))
    out = []
    for s, e, v in find_numbers(text):
        if abs(v - value) > 1e-6:
            continue
        m = re.match(rf"[ -]*(?:{u})\b", text[e:], re.I)
        if m:
            out.append((s, e + m.end(), "value"))
        elif value > 10 and not re.match(rf"[ -]*(?:days?|weeks?|hours?|times|minutes|{PILL})", text[e:], re.I):
            out.append((s, e, "value"))
    return out


def strength(v, text):
    if "vague" in v:
        return hits(VAGUE[v["vague"]], text)
    m = _amounts(v["value"], v["unit"], text)
    return [x for x in m if not _is_limit(text, x[0], x[1])] or m[:1]


def max_daily(v, text):
    if "vague" in v:
        return hits(VAGUE[v["vague"]], text)
    if v.get("no_limit"):
        return hits(r"(?:no|isn't(?: any| a)?|not (?:a|any)|without(?: a| any)?)[^.;,!?]{0,18}(?:limit|max(?:imum)?|cap)|as (?:many|much) as (?:i|you) (?:want|need|like)", text)
    m = _amounts(v["value"], v["unit"], text)
    return [x for x in m if _is_limit(text, x[0], x[1])] or m[-1:]


def dose_amount(v, text):
    if "vague" in v:
        return hits(VAGUE[v["vague"]], text)
    n = v["count"]
    word = {0.5: "half(?: an?)?|0\\.5|1/2", 1: "one|1|a single|single|just one|an?"}.get(n)
    if word is None:
        word = "|".join(re.escape(text[s:e]) for s, e, x in find_numbers(text) if x == n) or "(?!)"
        if n == 2:
            word += "|a couple(?: of)?"
    strict = word.replace("|an?", "")
    out = hits(rf"(?:{word})(?: (?:of (?:the|these|those|them)|whole|single|full|small|little|\w+-?\w*))? {PILL}", text)
    out += hits(rf"(?:{strict}) \d[\d,.]*[ -]?(?:mg|milligrams?|mcg)[ -]{PILL}|(?:{strict}){PILL}", text)
    # "take one every 12 hours", "two each time", "one at a time", "two per dose"
    out += hits(rf"(?:{strict})(?= (?:of (?:them|these|those)|each|every|per|at a time|at once|at the same time|together|(?:in|for) (?:a|each|every|one) dose|by mouth|when|with|before|after|once|twice|three times|(?:a|per) dose|in the morning|at bed))", text)
    out += hits(rf"(?<=take )(?:{strict})(?! (?:times?|hours?|days?|weeks?|next|extra|more|if|together|doses?))", text)
    out = [x for x in out if not re.match(r"[^.;!?]{0,25}(?:next time|if (?:i|you) (?:miss|forg)|extra)", text[x[1]:], re.I)]
    return out


def frequency(v, text):
    if "vague" in v:
        return hits(VAGUE[v["vague"]], text)
    pats, per_day, hours = [], v.get("per_day"), v.get("every_hours") or v.get("interval_hours")
    if per_day and not hours and 24 % per_day == 0:
        hours = 24 / per_day
    if hours and not per_day and not isinstance(hours, list) and 24 % hours == 0:
        per_day = 24 / hours
    day = r"(?:(?:a|per|each|every|in a|in one|the|through(?:out)? the|during the|an?) ?day|daily|in 24 hours)"
    nums = find_numbers(text)
    lit = lambda n: "|".join(sorted({re.escape(text[s:e]) for s, e, x in nums if x == n}, key=len, reverse=True)) or "(?!)"
    if per_day:
        pats.append(rf"(?:{lit(per_day)}) (?:times?|doses?|x)(?:[ -]{day})?|(?:{lit(per_day)})x(?:[ -]{day})?")
        if per_day == 1:
            pats += [rf"(?:just |only )?once(?: {day})?(?! (?:i|you|it)\b)", r"(?:one|1)[ -](?:time[ -])?(?:a|per|each|every)[ -]day", r"(?:every|each)(?: single)? (?:day|morning|night|evening)|daily|(?:a|per) day|nightly"]
        if per_day == 2:
            pats += [rf"twice(?: {day})?", rf"(?:two|2|a couple(?: of)?) times {day}", r"(?:in the )?morning and (?:at |in the )?(?:night|evening|bedtime)", r"\bbid\b"]
        if per_day == 3:
            pats += [rf"thrice(?: {day})?", r"\btid\b"]
        pats.append(rf"(?:{lit(per_day)}) {day}")
    if isinstance(hours, list):
        pats.append(rf"every (?:{lit(hours[0])})[ -]*(?:to|or|-)[ -]*(?:{lit(hours[1])})[ -]?h(?:ou)?rs?|(?:{lit(hours[0])})[ -]*(?:to|or|-)[ -]*(?:{lit(hours[1])})[ -]hours?")
    elif hours:
        pats.append(rf"(?:every |each |about every )?(?:{lit(hours)})[ -]?h(?:ou)?rs?(?: apart)?|(?:every|each) (?:{lit(hours)})\b(?! (?:days?|weeks?))")
    out = [h for p in pats for h in hits(p, text)]
    if hours and not isinstance(hours, list):
        out += hits(rf"q ?{hours:g} ?h(?:rs?|ours?)?", text)
    out = [x for x in out if not re.search(r"(?:mg|milligrams?|mcg|micrograms?|units?|grams?)(?: total)? ?$", text[max(0, x[0] - 14):x[0]], re.I)]
    # "no more than 20 mg in 24 hours" is a limit, not "once a day"
    out = [x for x in out if not (re.match(r"(?:24|twenty)", text[x[0]:x[1]], re.I) and re.search(r"\b(?:in|within|per|over|any|a|one)\s*(?:a |any |the )?$", text[:x[0]], re.I))]
    strong = [x for x in out if not re.fullmatch(r"(?:a|per|every|each)(?: single)? day|daily", text[x[0]:x[1]], re.I)]
    out = strong or out
    if v.get("as_needed") and out:
        out += hits(r"(?:only )?(?:as|if|when(?:ever)?)(?: (?:i|you))?(?: really)? need(?:ed)?(?: (?:it|to))?|when it hurts|for pain", text)
    return out


def duration(v, text):
    if "vague" in v:
        return hits(VAGUE[v["vague"]], text)
    k, out = v["kind"], []
    if k in ("days", "weeks"):
        n = v["n"]
        days = n * (7 if k == "weeks" else 1)
        for s, e, x in find_numbers(text):
            m = re.match(r"(?:[ -](?:full|whole|straight|more|total|single))?[ -]?(day|week|month|d(?![a-z])|wk)s?\b", text[e:], re.I)
            if m and x * {"day": 1, "week": 7, "month": 30, "d": 1, "wk": 7}[m.group(1).lower()] in (days, 28 if days == 30 else days):
                out.append((s, e + m.end(), "value"))
        extra = {1: r"(?:a|just the|only) ?(?:single |one )?day\b(?<!per day)|one day|today only|just (?:for )?today", 7: r"(?:a|the|one)(?: (?:full|whole|single))? week", 14: r"a couple(?: of)? weeks|a fortnight", 28: r"(?:a|one)(?: full| whole)? month", 30: r"(?:a|one)(?: full| whole)? month"}.get(days)
        if extra and (days != 1 or not out):
            found = hits(extra, text)
            if days == 1:
                found = [x for x in found if not re.search(r"(?:once|twice|times?|daily) ?$", text[max(0, x[0] - 8):x[0]], re.I)]
            out += found
    else:
        out = hits(DURATION[k], text)
    if out and v.get("finish_course"):
        out += hits(FINISH, text)
    if out and v.get("dont_stop_suddenly"):
        out += hits(NO_SUDDEN, text)
    return out


def _tags(table):
    def f(v, text):
        if "vague" in v:
            return hits(VAGUE[v["vague"]], text)
        out = []
        for t in v["tags"]:
            h = hits(table[t], text)
            if t == "can_chew_or_crush":
                h = [x for x in h if not re.search(r"\b(?:not|don't|never|without|shouldn't|isn't)\b", text[x[0]:x[1]], re.I)]
            if not h:
                return []                          # every tag must be found, or the field counts as missed
            out += h
        return out
    return f


def _clause(text: str, s: int, e: int) -> tuple[int, int]:
    left = max(text.rfind(c, 0, s) for c in ".;!?") + 1
    rights = [i for i in (text.find(c, e) for c in ".;!?") if i >= 0]
    return left, min(rights, default=len(text))


def interactions(v, text):
    if "vague" in v:
        agent = AGENT[v["vague"].removeprefix("be careful with ").replace(" ", "_")]
        return hits(rf"(?:(?:be |being )?(?:careful|caution|cautious|watch(?: out)?|mindful|care)[^.;!?]{{0,40}})?(?:{agent})(?:[^.;!?]{{0,25}}careful)?", text)
    out = []
    for item in v["items"]:
        best = []
        agent = AGENT[item["agent"]]
        if item["agent"] == "dairy" and "dairy" in text.lower():
            agent = r"dairy(?: products?| stuff| foods?)?"       # else "with food or milk" would match
        for s, e, _ in hits(agent, text):
            lo, hi = _clause(text, s, e)
            rules = [(lo + a, lo + b) for a, b, _ in hits(RULE[item["rule"]], text[lo:hi]) if lo + b <= s or lo + a >= e]
            if rules:                              # from the nearest rule word to the agent
                a, b = min(rules, key=lambda r: min(abs(s - r[1]), abs(r[0] - e)))
                if min(abs(s - b), abs(a - e)) <= 110:
                    best.append((min(a, s), max(b, e), "value"))
        if not best:
            return []
        out += best
    return out


def _symptom_spans(symptom: str, text: str) -> list[Span]:
    """Runs of words that carry the symptom's content words (lay wording included)."""
    want = _words(symptom)
    # "with a glass of water", "empty stomach", "if it upsets my stomach" are not symptoms
    text = re.sub(r"\b(?:(?:in|of|with|glass|full)(?: some)? water|blood[ -]?thinn\w+|empty (?:stomach|belly|tummy)|(?:nice|coffee|lunch) break|(?:upsets?|bothers?|hurts?|irritates?) (?:my|your|the) (?:stomach|belly|tummy)|(?:red|yellow|white) (?:pill|tablet|capsule))\b",
                  lambda m: "_" * len(m.group()), text, flags=re.I)
    toks = [(m.start(), m.end(), _words(m.group())) for m in re.finditer(r"[A-Za-z]+(?:'[a-z]+)?", text)]
    ok = [i for i, (_, _, w) in enumerate(toks) if any(_word_eq(a, b) for a in w for b in want)]
    # phrases such as "throwing up" only match as two words
    for i in range(len(toks) - 1):
        pair = _words(text[toks[i][0]:toks[i + 1][1]]) - toks[i][2] - toks[i + 1][2]
        if any(_word_eq(a, b) for a in pair for b in want):
            ok += [i, i + 1]
    out, run = [], []
    for i in sorted(set(ok)):
        if run and (i - run[-1] > 4 or re.search(r"[.;!?]", text[toks[run[-1]][1]:toks[i][0]])):
            out.append(run)
            run = []
        run.append(i)
    if run:
        out.append(run)
    need = max(1, min(2, len(want)))
    spans = []
    for r in out:
        got = {b for i in r for b in want for a in toks[i][2] if _word_eq(a, b)}
        if len(got) >= need or (len(want) <= 3 and got):
            a, b = toks[r[0]][0], toks[r[-1]][1]
            left = re.search(r"(?:(?:new|bad|severe|worse|worsening|trouble|difficulty|hard time|problems?|pain|unusual|very|frequent|sudden|slow|slower)(?: (?:with|in|or|and|my|the))* )+$", text[:a], re.I)
            right = re.match(r" (?:pains?|problems?|troubles?|issues?|aches?|attack|infections?|thoughts)\b", text[b:], re.I)
            spans.append((left.start() if left else a, b + (right.end() if right else 0), "symptom"))
    return spans


def warning_signs(v, text):
    out = []
    for g in v["groups"]:
        found = [s for sym in g["symptoms"] for s in _symptom_spans(sym, text)]
        if not found:
            return []
        out += found
        if g.get("action"):
            acts = [a for a in hits(ACTION[g["action"]], text, "action")
                    if not re.search(r"\bno,? *$", text[:a[0]], re.I)]          # "two... no wait, three"
            lo, hi = min(x[0] for x in found), max(x[1] for x in found)
            # "tell my doctor before I take blood thinners" is an interaction, not a warning-sign action
            acts = [a for a in acts if not re.match(rf"[^.;!?]{{0,12}}\b(?:before|if (?:i'm|i am|you're|you are)|about|first)\b[^.;!?]{{0,45}}(?:{AGENT['blood_thinners']}|{AGENT['nsaids_or_aspirin']}|{AGENT['alcohol']}|{AGENT['antacids']})", text[a[1]:], re.I)
                    or re.match(STOP, text[a[0]:a[1]], re.I)]
            acts = [a for a in acts if lo - 160 <= a[0] <= hi + 160]
            if not acts:
                return []
            out += acts
    return out


def missed_dose(v, text):
    cues = [m.start() for m in re.finditer(MISS_CUE, text, re.I)]
    if not cues:
        return []
    found = hits(MISSED[v["tag"]], text)
    if v["tag"] in ("double_next_dose", "take_two_if_missed"):
        # after the cue ("if I miss one, take two"), or right before it ("take two if I miss one")
        out = [x for x in found if any(0 <= x[0] - c <= 150 for c in cues)] or \
              [x for x in found if any(0 < c - x[0] <= 50 and not re.search(r"[.;!?]", text[x[0]:c]) for c in cues)]
    else:
        out = [x for x in found if any(-70 <= x[0] - c <= 150 for c in cues)]
    if out and v.get("no_double"):
        out += hits(r"(?:don't|do not|not|never|no|without|shouldn't|avoid)[^.;!?]{0,22}(?:doubl(?:e|ing)(?: up| dose| doses)?|two(?: doses| at once| together| pills)?\b(?! (?:hundred|thousand))|2\b|both|extra)[^.;,!?]{0,14}", text)
    return out


FINDERS = {"strength": strength, "dose_amount": dose_amount, "frequency": frequency, "food_timing": _tags(FOOD),
           "duration": duration, "administration": _tags(ADMIN), "interactions": interactions,
           "warning_signs": warning_signs, "missed_dose": missed_dose, "max_daily": max_daily}
# When two fields claim the same words, the more specific one keeps them.
PRIORITY = ["warning_signs", "missed_dose", "max_daily", "interactions", "strength", "administration", "food_timing",
            "dose_amount", "frequency", "duration"]


def _merge(spans: list[Span]) -> list[Span]:
    out: list[Span] = []
    for s, e, p in sorted(set(spans)):
        if out and s < out[-1][1] and p == out[-1][2]:
            out[-1] = (out[-1][0], max(e, out[-1][1]), p)
        elif out and s < out[-1][1]:
            if e > out[-1][1]:
                out.append((out[-1][1], e, p))
        else:
            out.append((s, e, p))
    return out


def tag(text: str, ops: dict) -> tuple[list[dict], list[str]]:
    """Entities and the stated fields that were not found."""
    t = normalize(text)
    said = {f: o["value"] for f, o in ops.items() if o["op"] != "delete" and o["value"]}
    taken: list[tuple[int, int]] = []
    ents, missed = [], []
    for f in PRIORITY:
        if f not in said:
            continue
        spans = _merge(FINDERS[f](said[f], t))
        if f in ("strength", "dose_amount", "frequency"):
            spans = [x for x in spans if not _in_other_med(t, x[0], x[1])]
        spans = [x for x in spans if not any(x[0] < b and a < x[1] for a, b in taken)]
        parts = {x[2] for x in spans}
        if not spans or (f == "warning_signs" and "symptom" not in parts):
            missed.append(f)
            continue
        for s, e, p in spans:
            s += len(t[s:e]) - len(t[s:e].lstrip(" ,-"))
            e -= len(t[s:e]) - len(t[s:e].rstrip(" ,-"))
            taken.append((s, e))
            ents.append({"field": f, "part": p, "start": s, "end": e, "text": text[s:e]})
    return sorted(ents, key=lambda x: x["start"]), missed


def bracketed(r: dict) -> str:
    out, p = "", 0
    for e in r["entities"]:
        name = e["field"] + (":" + e["part"] if e["part"] != "value" else "")
        out += r["text"][p:e["start"]] + f"**[{e['text']}]**`{name}`"
        p = e["end"]
    return (out + r["text"][p:]).replace("\n", " ")


def write_review(rows: list[dict], n: int, path: Path) -> None:
    """A fixed random sample to check by hand: are the brackets on the right words, and is anything missing?"""
    pick = random.Random(13).sample(sorted(rows, key=lambda r: r["pair_id"]), min(n, len(rows)))
    body = [f"## {i}. {r['pair_id']} ({r['split']})\n\n{bracketed(r)}\n\nNot found: {', '.join(r['missed']) or 'none'}\n\nWrong or missing tags: \n"
            for i, r in enumerate(pick, 1)]
    path.write_text("# Span check by hand\n\nFor each text, write any wrong or missing tag on the last line.\n\n" + "\n".join(body), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA / "ner"))
    ap.add_argument("--review", type=int, default=100, help="texts in the hand-check sheet")
    a = ap.parse_args()
    by_split, stated, found, by_op = defaultdict(list), Counter(), Counter(), defaultdict(Counter)
    for r in read_jsonl(DATA / "patient.jsonl"):
        ents, missed = tag(r["text"], r["ops"])
        for f, o in r["ops"].items():
            if o["op"] == "delete" or not o["value"]:
                continue
            stated[f] += 1
            found[f] += f not in missed
            by_op[o["op"]]["stated"] += 1
            by_op[o["op"]]["found"] += f not in missed
        by_split[r["split"]].append({"pair_id": r["pair_id"], "record_id": r["record_id"], "drug": r["drug"], "split": r["split"],
                                     "text": r["text"], "entities": ents, "missed": missed, "complete": not missed})
    for s, rows in by_split.items():
        write_jsonl(Path(a.out) / f"{s}.jsonl", rows)
    n = sum(map(len, by_split.values()))
    rep = {"texts": n, "complete_texts": sum(r["complete"] for v in by_split.values() for r in v),
           "stated_fields": sum(stated.values()), "found_fields": sum(found.values()),
           "found_by_field": {f: {"stated": stated[f], "found": found[f], "rate": round(found[f] / stated[f], 4)} for f in FIELDS},
           "found_by_op": {k: {**c, "rate": round(c["found"] / c["stated"], 4)} for k, c in by_op.items()},
           "splits": {s: {"texts": len(v), "complete": sum(r["complete"] for r in v)} for s, v in by_split.items()}}
    p = ROOT / "Results" / "ner" / "span_report.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    write_review([r for v in by_split.values() for r in v], a.review, p.parent / "review_sample.md")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

"""Find numbers written as digits or words, with their character positions."""
from __future__ import annotations

import re

UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
SMALL = {**UNITS, **TENS}
WORD = "|".join(sorted([*SMALL, "hundred", "thousand"], key=len, reverse=True))
NUM_RE = re.compile(
    rf"\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?|"
    rf"\b(?:(?:a|half a)[ -](?=hundred|thousand))?(?:{WORD})"
    rf"(?:[ -]+(?:and[ -]+(?=(?:{WORD})\b))?(?:{WORD}))*(?:[ -]+point(?:[ -]+(?:{WORD}))+|[ -]+and a half)?\b", re.I)


def _whole(words: list[str]) -> float:
    total = cur = 0
    last = None
    for w in words:
        if w == "thousand":
            total, cur = total + max(cur, 1) * 1000, 0
        elif w == "hundred":
            cur = max(cur, 1) * 100
        else:
            v = SMALL[w]
            # "eight seventy five" = 875, "seventeen fifty" = 1750
            if last in SMALL and v >= 10 and 0 < cur < 100:
                cur = cur * 100 + v
            else:
                cur += v
        last = w
    return total + cur


def parse(s: str) -> float:
    s = s.lower()
    if s[0].isdigit():
        return float(s.replace(",", ""))
    w = [x for x in re.split(r"[ -]+", s) if x]
    if w[:2] == ["half", "a"]:
        return 0.5 * _whole(w[2:])
    if w[-3:] == ["and", "a", "half"]:
        return _whole([x for x in w[:-3] if x != "and"]) + 0.5
    w = [x for x in w if x not in ("a", "and")]
    if "point" in w:
        i = w.index("point")
        return float(f"{int(_whole(w[:i]))}." + "".join(str(int(_whole([x]))) for x in w[i + 1:]))
    return float(_whole(w))


def find(text: str) -> list[tuple[int, int, float]]:
    return [(m.start(), m.end(), parse(m.group())) for m in NUM_RE.finditer(text)]

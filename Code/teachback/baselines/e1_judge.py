"""E1 - LLM judge (Gemini, a third model family): rubric + few-shot, one call per patient text.

  python -m teachback.baselines.e1_judge --splits val --limit 300      # a subset first (cost check)
  python -m teachback.baselines.e1_judge --splits val test_seen test_heldout
  python -m teachback.baselines.e1_judge --mock --limit 20             # no API, tests the plumbing
  python -m teachback.baselines.e1_judge --splits val --limit 300 --sleep 7   # free tier: stay under its rate limit

Needs GEMINI_API_KEY in .env (Google AI Studio). Model and endpoint: configs/eval.yaml -> judge
(override with JUDGE_MODEL / JUDGE_BASE_URL). Calls are logged to Data/logs/judge.jsonl and reused on
a rerun, so an interrupted run resumes for free. --limit picks whole texts, spread over drugs, with a
fixed seed, so the same subset is used every time.
"""
from __future__ import annotations

import argparse
import random
import time
from collections import defaultdict

from data_gen.common import PROMPTS
from data_gen.llm import LLM, FilteredError
from data_gen.schema import FIELD_NAMES, FIELDS
from .. import load_eval_cfg
from ..data import EVAL_LABELS, load_rows
from . import write_preds

ALLOWED_GIVEN = {"correct", "partial", "omitted", "changed"}
ALLOWED_EMPTY = {"added", "absent"}


def components_block(rs: list[dict]) -> str:
    by = {r["field"]: r for r in rs}
    lines = []
    for f in FIELDS:
        comp = by[f]["component"] if f in by else ""
        lines.append(f"- {f} ({FIELD_NAMES[f]}): {comp or '(not in the instruction)'}")
    return "\n".join(lines)


def by_pair(rows: list[dict]) -> dict[str, list[dict]]:
    d = defaultdict(list)
    for r in rows:
        d[r["pair_id"]].append(r)
    return d


def pick_examples(train: dict[str, list[dict]], k: int = 2) -> list[list[dict]]:
    """Fixed few-shot examples from train: texts that show many different labels, short ones first."""
    cands = sorted(train.values(), key=lambda rs: (-len({r["label"] for r in rs}), len(rs[0]["patient_text"]), rs[0]["pair_id"]))
    out, drugs = [], set()
    for rs in cands:
        if rs[0]["drug"] in drugs or len(rs[0]["patient_text"].split()) > 90:
            continue
        out.append(rs)
        drugs.add(rs[0]["drug"])
        if len(out) == k:
            break
    return out


def examples_block(exs: list[list[dict]]) -> str:
    parts = []
    for i, rs in enumerate(exs, 1):
        labels = {r["field"]: r["label"] for r in rs}
        full = ", ".join(f'"{f}": "{labels.get(f, "absent")}"' for f in FIELDS)
        parts.append(f"Example {i}.\nInstruction parts:\n{components_block(rs)}\n\nPatient's teach-back:\n"
                     f'"""{rs[0]["patient_text"]}"""\n\nAnswer: {{"labels": {{{full}}}}}')
    return "\n\n".join(parts)


def subset(pairs: dict[str, list[dict]], limit: int | None, seed: int = 7) -> list[str]:
    ids = sorted(pairs)
    if not limit or limit >= len(ids):
        return ids
    by_drug = defaultdict(list)
    for pid in ids:
        by_drug[pairs[pid][0]["drug"]].append(pid)
    rng = random.Random(seed)
    for v in by_drug.values():
        rng.shuffle(v)
    out, i = [], 0
    while len(out) < limit:          # round robin over drugs
        for d in sorted(by_drug):
            if i < len(by_drug[d]) and len(out) < limit:
                out.append(by_drug[d][i])
        i += 1
    return sorted(out)


def clean(label, given: bool) -> str:
    """Map an off-list answer to the closest allowed label (counted in the run summary)."""
    l = str(label or "").strip().lower()
    allowed = ALLOWED_GIVEN if given else ALLOWED_EMPTY
    if l in allowed:
        return l
    if given:
        return {"absent": "omitted", "added": "changed", "not_mentioned": "omitted", "wrong": "changed",
                "vague": "partial"}.get(l, "omitted")
    return "added" if l in ("changed", "correct", "partial") else "absent"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test_seen", "test_heldout"])
    ap.add_argument("--limit", type=int, default=None, help="patient texts per split (spread over drugs)")
    ap.add_argument("--exp", default="e1")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="seconds to wait after each new API call (free tier: about 6-7 for 10 requests a minute)")
    a = ap.parse_args()
    cfg = load_eval_cfg()
    llm = LLM("judge", {"models": {"judge": cfg["judge"]}}, mock=a.mock)
    template = (PROMPTS / "judge_v1.txt").read_text(encoding="utf-8")
    exs = pick_examples(by_pair(load_rows("train")))
    ex_block = examples_block(exs)
    print(f"[e1] model {llm.cfg['model']}; few-shot from {[rs[0]['pair_id'] for rs in exs]}")
    rng = random.Random(0)
    for split in a.splits:
        pairs = by_pair(load_rows(split))
        preds, off_list, failed = [], 0, 0
        for n, pid in enumerate(subset(pairs, a.limit), 1):
            rs = pairs[pid]
            prompt = template.format(examples=ex_block, components=components_block(rs), patient=rs[0]["patient_text"])
            mock = lambda: {"labels": {r["field"]: rng.choice(EVAL_LABELS) for r in rs}}
            calls_before = llm.usage["calls"]
            try:
                out = llm.json(prompt, meta={"pair_id": pid, "split": split, "prompt_version": "judge_v1"}, mock_answer=mock)
            except (FilteredError, RuntimeError) as e:
                failed += 1
                print(f"  {pid}: {str(e)[:120]}")
                continue
            if a.sleep and not a.mock and llm.usage["calls"] > calls_before:   # cached answers need no wait
                time.sleep(a.sleep)
            labels = (out or {}).get("labels") or out or {}
            for r in rs:
                raw = labels.get(r["field"])
                lab = clean(raw, bool(r["component"]))
                off_list += lab != str(raw or "").strip().lower()
                preds.append({"pair_id": pid, "field": r["field"], "pred": lab, "raw": raw})
            if n % 50 == 0:
                print(f"  {split}: {n} texts, usage {llm.usage}")
        write_preds(a.exp, split, preds)
        print(f"[e1/{split}] off-list answers mapped: {off_list}; failed texts: {failed}; usage {llm.usage}")


if __name__ == "__main__":
    main()

"""E2 - zero-shot NLI (no fine-tuning). Premise: the patient's words. Two hypotheses per row:
  value    "The patient said: <component>."                  -> entailment / contradiction
  mention  a fixed sentence per field ("The patient says how often to take the medicine.")

  given field:   P(entail value) >= t_e -> correct; P(contradict value) >= t_c -> changed;
                 P(entail mention) >= t_m -> partial; else omitted
  empty field:   P(entail mention) >= t_m -> added; else absent

  python -m teachback.baselines.e2_nli                       # scores train sample + val/tests, tunes, predicts
  python -m teachback.baselines.e2_nli --retune              # reuse cached scores, only re-pick thresholds
  python -m teachback.baselines.e2_nli --mock --limit 200    # no model download (tests the plumbing)

The model is never trained; only the three thresholds are picked, on a train sample (--tune-rows).
Needs: pip install torch transformers. Runs on CPU (about 20-40 min for all splits with the base
model); a GPU (CUDA or Apple MPS) is used when available. NLI scores are cached in Results/predictions/e2/scores_<split>.jsonl.
"""
from __future__ import annotations

import argparse
import itertools
import os
import random

from data_gen.common import read_jsonl, write_jsonl
from data_gen.schema import LABELS
from .. import PRED_DIR, load_eval_cfg
from ..data import load_rows
from ..metrics import macro_f1
from . import write_preds

MENTION = {
    "strength": "The patient mentions the strength of the medicine, such as how many milligrams.",
    "dose_amount": "The patient says how many pills or tablets to take each time.",
    "frequency": "The patient says how often to take the medicine.",
    "food_timing": "The patient says whether to take the medicine with food or at a certain time of day.",
    "duration": "The patient says how long to keep taking the medicine.",
    "administration": "The patient says how to swallow or prepare the medicine.",
    "interactions": "The patient mentions something to avoid, or something that is fine to take with the medicine.",
    "warning_signs": "The patient mentions symptoms to watch for and what to do about them.",
    "missed_dose": "The patient says what to do if a dose is missed.",
    "max_daily": "The patient mentions a maximum amount to take per day.",
}


def value_hyp(r: dict) -> str:
    return f"The patient said: {r['component']}."


class NLI:
    def __init__(self, name: str, batch_size: int = 32, mock: bool = False):
        self.mock, self.bs = mock, batch_size
        if mock:
            self.rng = random.Random(0)
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        # NLI_DEVICE=cpu forces the CPU (e.g. if an Apple-GPU op is missing)
        mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        self.dev = os.environ.get("NLI_DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if mps else "cpu")
        print(f"[e2] device {self.dev}")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.dev).eval()
        id2 = {i: l.lower() for i, l in self.model.config.id2label.items()}
        self.idx = {k: next(i for i, l in id2.items() if l.startswith(k)) for k in ("entail", "neutral", "contra")}

    def __call__(self, premises: list[str], hyps: list[str]) -> list[dict]:
        if self.mock:
            out = []
            for _ in premises:
                a = [self.rng.random() for _ in range(3)]
                s = sum(a)
                out.append({"e": a[0] / s, "n": a[1] / s, "c": a[2] / s})
            return out
        out = []
        for i in range(0, len(premises), self.bs):
            enc = self.tok(premises[i:i + self.bs], hyps[i:i + self.bs], truncation="only_first", max_length=512,
                           padding=True, return_tensors="pt").to(self.dev)
            with self.torch.no_grad():
                p = self.model(**enc).logits.softmax(-1).cpu().tolist()
            out += [{"e": x[self.idx["entail"]], "n": x[self.idx["neutral"]], "c": x[self.idx["contra"]]} for x in p]
            if (i // self.bs) % 20 == 0:
                print(f"    {i + len(p)}/{len(premises)}")
        return out


def score_rows(nli: NLI, rows: list[dict]) -> list[dict]:
    given = [r for r in rows if r["component"]]
    v = nli([r["patient_text"] for r in given], [value_hyp(r) for r in given])
    m = nli([r["patient_text"] for r in rows], [MENTION[r["field"]] for r in rows])
    vi = {(r["pair_id"], r["field"]): s for r, s in zip(given, v)}
    return [{"pair_id": r["pair_id"], "field": r["field"], "value": vi.get((r["pair_id"], r["field"])), "mention": s}
            for r, s in zip(rows, m)]


def decide(r: dict, s: dict, te: float, tc: float, tm: float) -> str:
    if not r["component"]:
        return "added" if s["mention"]["e"] >= tm else "absent"
    if s["value"]["e"] >= te:
        return "correct"
    if s["value"]["c"] >= tc:
        return "changed"
    return "partial" if s["mention"]["e"] >= tm else "omitted"


def tune(rows, scores):
    idx = {(s["pair_id"], s["field"]): s for s in scores}
    rs = [(r, idx[(r["pair_id"], r["field"])]) for r in rows if (r["pair_id"], r["field"]) in idx]
    grid = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    best = (-1.0, (0.5, 0.5, 0.5))
    for te, tc, tm in itertools.product(grid, grid, grid):
        main = [(r, s) for r, s in rs if not r["absent_row"]]
        f = macro_f1([r["label"] for r, _ in main], [decide(r, s, te, tc, tm) for r, s in main], LABELS)
        if f > best[0]:
            best = (f, (te, tc, tm))
    print(f"[e2] thresholds t_e={best[1][0]} t_c={best[1][1]} t_m={best[1][2]} (train-sample macro-F1 {best[0]:.3f})")
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test_seen", "test_heldout"])
    ap.add_argument("--tune-rows", type=int, default=3000, help="train rows used to pick the thresholds")
    ap.add_argument("--limit", type=int, default=None, help="rows per split (quick runs)")
    ap.add_argument("--retune", action="store_true", help="use cached NLI scores")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--exp", default="e2")
    a = ap.parse_args()
    cfg = load_eval_cfg()["nli"]
    nli = None if a.retune else NLI(cfg["model"], cfg["batch_size"], a.mock)
    cache = PRED_DIR / a.exp

    def scored(split, rows):
        f = cache / f"scores_{split}.jsonl"
        if a.retune:
            return read_jsonl(f)
        print(f"[e2] scoring {split}: {len(rows)} rows")
        s = score_rows(nli, rows)
        write_jsonl(f, s)
        return s

    train = load_rows("train")
    random.Random(1).shuffle(train)
    train = train[:a.tune_rows]
    te, tc, tm = tune(train, scored("train", train))
    for split in a.splits:
        rows = load_rows(split)[:a.limit] if a.limit else load_rows(split)
        sc = {(s["pair_id"], s["field"]): s for s in scored(split, rows)}
        preds = [{"pair_id": r["pair_id"], "field": r["field"], "pred": decide(r, sc[(r["pair_id"], r["field"])], te, tc, tm),
                  "probs": sc[(r["pair_id"], r["field"])]} for r in rows if (r["pair_id"], r["field"]) in sc]
        write_preds(a.exp, split, preds)


if __name__ == "__main__":
    main()

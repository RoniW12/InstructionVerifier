"""Off-the-shelf baselines: E0 word overlap, E1 LLM judge, E2 zero-shot NLI."""
from __future__ import annotations

from data_gen.common import write_jsonl
from .. import PRED_DIR


def write_preds(exp: str, split: str, preds: list[dict]) -> None:
    """One line per row: pair_id, field, pred (+ probs or a short reason when the method has one)."""
    write_jsonl(PRED_DIR / exp / f"{split}.jsonl", preds)
    print(f"[{exp}/{split}] {len(preds)} predictions -> {PRED_DIR / exp / f'{split}.jsonl'}")

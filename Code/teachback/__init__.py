"""TeachBack models and evaluation: safety score, metrics, baselines E0-E2, fine-tuning E3a/E3b."""
from __future__ import annotations

from pathlib import Path

import yaml

from data_gen.common import CODE, ROOT

RESULTS = ROOT / "Results"
PRED_DIR = RESULTS / "predictions"
EVAL_DIR = RESULTS / "eval"


def load_eval_cfg(path: Path | None = None) -> dict:
    return yaml.safe_load(open(path or CODE / "configs" / "eval.yaml", encoding="utf-8"))

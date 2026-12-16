"""E3a / E3b - fine-tuned cross-encoders: one decision per (field + component, patient text).

  python -m teachback.finetune --exp e3a                      # DeBERTa-v3 from an NLI checkpoint, 3 seeds
  python -m teachback.finetune --exp e3b                      # ModernBERT-base, 3 seeds
  python -m teachback.finetune --exp e3a --seeds 13 --epochs 1 --train-limit 2000   # a quick check
  python -m teachback.evaluate --exp e3a_s13 e3a_s42 e3a_s2026 && python -m teachback.report

Input   text_a = "<field name>: <doctor's component>"  (or "<field name>: not in the instruction")
        text_b = the patient's words
        --with-doctor adds the doctor's full text to text_a (longer inputs, slower)
Labels  correct / partial / omitted / changed / added / absent (absent rows: see data.py)
Training  class-weighted cross-entropy (inverse frequency on train), linear warm-up and decay,
          early stopping on val macro-F1 (original five labels), best checkpoint kept.
Output  Results/predictions/<exp>_s<seed>/<split>.jsonl with class probabilities,
        Results/models/<exp>_s<seed>/ (weights are git-ignored), train log with per-epoch val scores.
Needs   pip install torch transformers accelerate (a GPU is strongly recommended; Apple MPS is used if present, E3_DEVICE overrides: ~20-40 min per seed
        for the base models on one consumer GPU; CPU works for --train-limit runs only).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter

from data_gen.common import ROOT
from data_gen.schema import LABELS
from . import load_eval_cfg
from .baselines import write_preds
from .data import EVAL_LABELS, load_rows
from .metrics import macro_f1

L2I = {l: i for i, l in enumerate(EVAL_LABELS)}
MODELS_DIR = ROOT / "Results" / "models"


def text_a(r: dict, with_doctor: bool = False) -> str:
    a = f"{r['field_name']}: {r['component'] or 'not in the instruction'}"
    return a + (f" | doctor said: {r['doctor_text']}" if with_doctor else "")


def class_weights(rows: list[dict]) -> list[float]:
    n = Counter(r["label"] for r in rows)
    tot = sum(n.values())
    return [tot / (len(EVAL_LABELS) * max(1, n[l])) for l in EVAL_LABELS]


def set_seed(seed: int):
    import numpy as np
    import torch
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode(tok, rows, max_len, with_doctor):
    return tok([text_a(r, with_doctor) for r in rows], [r["patient_text"] for r in rows],
               truncation="longest_first", max_length=max_len)


def batches(enc, labels, idx, bs, tok, dev):
    import torch
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        feats = [{k: enc[k][j] for k in enc.keys()} for j in b]
        out = tok.pad(feats, return_tensors="pt")
        out = {k: v.to(dev) for k, v in out.items()}
        y = torch.tensor([labels[j] for j in b], device=dev) if labels is not None else None
        yield out, y


def predict(model, tok, rows, cfg, with_doctor, dev):
    import torch
    enc = encode(tok, rows, cfg["max_length"], with_doctor)
    order = sorted(range(len(rows)), key=lambda i: len(enc["input_ids"][i]))   # length-sorted: less padding
    probs, bs = [None] * len(rows), cfg["batch_size"] * 2
    model.eval()
    with torch.no_grad():
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            x, _ = next(batches(enc, None, b, bs, tok, dev))
            p = model(**x).logits.float().softmax(-1).cpu().tolist()
            for j, pj in zip(b, p):
                probs[j] = pj
    return probs


def to_pred(r, p):
    # a field the doctor gave can only be correct/partial/omitted/changed; an empty one added/absent
    allowed = ("added", "absent") if not r["component"] else ("correct", "partial", "omitted", "changed")
    lab = max(allowed, key=lambda l: p[L2I[l]])
    return {"pair_id": r["pair_id"], "field": r["field"], "pred": lab,
            "probs": {l: round(p[L2I[l]], 4) for l in EVAL_LABELS}}


def val_f1(rows, probs):
    main = [(r, p) for r, p in zip(rows, probs) if not r["absent_row"]]
    return macro_f1([r["label"] for r, _ in main], [to_pred(r, p)["pred"] for r, p in main], LABELS)


def train_one(exp: str, model_name: str, seed: int, cfg: dict, a) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    set_seed(seed)
    mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    dev = os.environ.get("E3_DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if mps else "cpu")
    print(f"[{exp}_s{seed}] device={dev} train={a.train_limit or 'all'}", flush=True)
    run = f"{exp}_s{seed}"
    out_dir = MODELS_DIR / run
    out_dir.mkdir(parents=True, exist_ok=True)
    train, val = load_rows("train"), load_rows("val")
    if a.train_limit:
        random.Random(seed).shuffle(train)
        train = train[:a.train_limit]
    if a.val_limit:
        val = val[:a.val_limit]
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(EVAL_LABELS), id2label=dict(enumerate(EVAL_LABELS)), label2id=L2I,
        ignore_mismatched_sizes=True).float().to(dev)          # NLI checkpoint: 3-way head replaced by a 6-way one
    enc = encode(tok, train, cfg["max_length"], a.with_doctor)
    y = [L2I[r["label"]] for r in train]
    w = torch.tensor(class_weights(train), device=dev) if cfg.get("class_weights") == "balanced" else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = math.ceil(len(train) / cfg["batch_size"]) * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * steps), steps)
    use_amp = dev == "cuda" and not a.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    log, best, bad = [], -1.0, 0
    n_batches = math.ceil(len(train) / cfg["batch_size"])
    for ep in range(cfg["epochs"]):
        model.train()
        idx = list(range(len(train)))
        random.Random(seed * 100 + ep).shuffle(idx)
        t0, tot, nb = time.time(), 0.0, 0
        for x, yb in batches(enc, y, idx, cfg["batch_size"], tok, dev):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(**x).logits.float(), yb)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt), scaler.update(), sched.step()
            tot, nb = tot + loss.item(), nb + 1
            if nb % 100 == 0:                 # progress, so a slow device shows early
                per = (time.time() - t0) / nb
                print(f"[{run}] epoch {ep + 1}: batch {nb}/{n_batches}  loss {tot / nb:.4f}  "
                      f"{per:.2f}s/batch  ~{per * (n_batches - nb) / 60:.0f} min left in epoch", flush=True)
                if dev == "mps":
                    torch.mps.empty_cache()
        f1 = val_f1(val, predict(model, tok, val, cfg, a.with_doctor, dev))
        log.append({"epoch": ep + 1, "train_loss": tot / max(1, nb), "val_macro_f1": f1, "seconds": round(time.time() - t0)})
        print(f"[{run}] epoch {ep + 1}: loss {tot / max(1, nb):.4f}  val macro-F1 {f1:.4f}  ({log[-1]['seconds']}s)", flush=True)
        if f1 > best:
            best, bad = f1, 0
            model.save_pretrained(out_dir), tok.save_pretrained(out_dir)
        else:
            bad += 1
            if bad >= cfg["early_stopping_patience"]:
                print(f"[{run}] early stop (best val macro-F1 {best:.4f})", flush=True)
                break
    (out_dir / "train_log.json").write_text(json.dumps({"model": model_name, "seed": seed, "cfg": cfg,
                                                        "train_rows": len(train), "log": log, "best_val_macro_f1": best}, indent=1))
    model = AutoModelForSequenceClassification.from_pretrained(out_dir).float().to(dev)
    for split in a.splits:
        rows = load_rows(split)
        write_preds(run, split, [to_pred(r, p) for r, p in zip(rows, predict(model, tok, rows, cfg, a.with_doctor, dev))])
    return {"run": run, "best_val_macro_f1": best}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="e3a or e3b (model from configs/eval.yaml), or any name with --model")
    ap.add_argument("--model", default=None, help="Hugging Face id or a local folder")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--splits", nargs="+", default=["val", "test_seen", "test_heldout"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--val-limit", type=int, default=None)
    ap.add_argument("--with-doctor", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    a = ap.parse_args()
    full = load_eval_cfg()["finetune"]
    cfg = {k: v for k, v in full.items() if k not in ("models", "seeds")}
    for k in ("epochs", "batch_size", "max_length", "lr"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    model_name = a.model or full["models"].get(a.exp)
    if not model_name:
        raise SystemExit(f"no model for --exp {a.exp}: pass --model")
    res = [train_one(a.exp, model_name, s, cfg, a) for s in (a.seeds or full["seeds"])]
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

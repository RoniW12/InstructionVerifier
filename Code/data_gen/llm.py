"""Thin client for any OpenAI-compatible endpoint (OpenAI, or llama.cpp's llama-server locally).

Every call is logged to Data/logs/<role>.jsonl with the prompt, the reply and token usage,
so every generated row can be traced and the dataset rebuilt.
`mock=True` returns a caller-supplied answer instead of calling a model (dry runs, tests).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time

from .common import DATA, append_jsonl, read_jsonl


class FilteredError(RuntimeError):
    """The provider's content filter refused the prompt (e.g. Azure on self-harm warnings). Not retried."""


class LLM:
    def __init__(self, role: str, cfg: dict, mock: bool = False, log_dir=None):
        self.role, self.cfg, self.mock = role, dict(cfg["models"][role]), mock
        # Environment overrides, e.g. VERIFIER_BASE_URL=http://localhost:11434/v1 VERIFIER_MODEL=qwen3.6
        for k in ("base_url", "model"):
            v = os.environ.get(f"{role.upper()}_{k.upper()}")
            if v:
                self.cfg[k] = v
        # ...and for switching the generator to a local model: GENERATOR_REASONING_EFFORT=none, GENERATOR_MAX_TOKENS=4000
        for k, conv in (("reasoning_effort", str), ("temperature", float), ("max_tokens", int)):
            v = os.environ.get(f"{role.upper()}_{k.upper()}")
            if v is not None:
                # "none" is kept for reasoning_effort: Ollama reads reasoning_effort="none" as "thinking off"
                # (an empty value or "null" removes the setting).
                if v.lower() in ("", "null") or (v.lower() == "none" and k != "reasoning_effort"):
                    self.cfg[k] = None
                else:
                    self.cfg[k] = conv(v)
        self.log = (log_dir or DATA / "logs") / f"{role}.jsonl"
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0}
        # Resume: answers already in the log for the same model and prompt are reused, in order,
        # so a crashed or repeated run does not pay for (or wait on) the same call twice.
        self.cache, self.cache_used = {}, {}
        if not mock:
            for e in read_jsonl(self.log):
                if not e.get("mock") and e.get("model") == self.cfg["model"] and e.get("response") is not None:
                    self.cache.setdefault(e["prompt_sha"], []).append(e["response"])
        self.client = None
        if not mock:
            from openai import OpenAI  # imported here so tests run without the package
            key = os.environ.get(self.cfg.get("api_key_env") or "OPENAI_API_KEY", "not-needed")
            self.client = OpenAI(api_key=key, base_url=self.cfg.get("base_url"))

    def json(self, prompt: str, meta: dict | None = None, mock_answer=None, temperature=None, text_ok=False) -> dict:
        """text_ok: the answer is a single text; a reply that is a bare string or plain text (not a JSON object)
        is accepted as {"text": ...}. Local models in JSON mode often answer that way."""
        t0 = time.time()
        sha = hashlib.sha1(prompt.encode()).hexdigest()[:12]
        hits, used = self.cache.get(sha, []), self.cache_used.get(sha, 0)
        if not self.mock and used < len(hits):
            self.cache_used[sha] = used + 1
            self.usage["cached"] += 1
            return as_text_answer(hits[used]) if text_ok else hits[used]
        if self.mock:
            out, usage = (mock_answer() if callable(mock_answer) else mock_answer), {}
        else:
            out, usage = self._call(prompt, self.cfg.get("temperature") if temperature is None else temperature, text_ok)
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
        self.usage["completion_tokens"] += usage.get("completion_tokens", 0)
        append_jsonl(self.log, {"ts": round(t0, 2), "role": self.role, "model": self.cfg["model"], "mock": self.mock,
                                "prompt_sha": sha, "meta": meta or {},
                                "seconds": round(time.time() - t0, 2), "usage": usage, "prompt": prompt, "response": out})
        return out

    def _call(self, prompt: str, temperature, text_ok=False) -> tuple[dict, dict]:
        last = None
        for attempt in range(4):
            try:
                content = prompt + (self.cfg.get("prompt_suffix") or "")   # e.g. " /no_think" for Qwen3
                kw = dict(model=self.cfg["model"], messages=[{"role": "user", "content": content}],
                          response_format={"type": "json_object"})
                # Reasoning models (GPT-5 family) reject a custom temperature: set temperature: null in gen.yaml.
                if self.cfg.get("temperature") is not None and temperature is not None:
                    kw["temperature"] = temperature
                if self.cfg.get("reasoning_effort"):
                    kw["reasoning_effort"] = self.cfg["reasoning_effort"]
                if self.cfg.get("max_tokens"):   # stops runaway answers (local models in JSON mode can loop)
                    local = "localhost" in (self.cfg.get("base_url") or "") or "127.0.0.1" in (self.cfg.get("base_url") or "")
                    key = "max_completion_tokens" if self.cfg.get("reasoning_effort") and not local else "max_tokens"
                    kw[key] = self.cfg["max_tokens"]
                r = self.client.chat.completions.create(**kw)
                text = r.choices[0].message.content
                if not (text or "").strip():
                    # A thinking model can spend all of max_tokens on its reasoning and return no answer.
                    raise ValueError(f"empty answer (finish_reason={r.choices[0].finish_reason}; "
                                     "the reasoning may have used up max_tokens)")
                usage = {"prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens} if r.usage else {}
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                if text_ok:
                    return as_text_answer(text), usage
                return parse_json(text), usage
            except Exception as e:  # network errors, rate limits, bad JSON
                if "content management policy" in str(e) or "content_filter" in str(e):
                    raise FilteredError(str(e)[:300]) from e
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"{self.role} call failed after retries: {last}")


def as_text_answer(reply) -> dict:
    """{"text": ...} from a reply that is a JSON object with "text", a JSON string, or plain text."""
    if isinstance(reply, dict):
        if isinstance(reply.get("text"), str):
            return reply
        strs = [v for v in reply.values() if isinstance(v, str)]
        return {"text": strs[0]} if len(strs) == 1 else reply
    if isinstance(reply, str):
        s = reply.strip()
        try:
            return as_text_answer(parse_json(s)) if s[:1] in "{\"" else {"text": s}
        except (json.JSONDecodeError, ValueError):
            return {"text": s.strip('"')}
    return {"text": None}


def parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def write_batch_file(path, requests: list[tuple[str, str]], cfg: dict, role: str = "generator") -> None:
    """Write an OpenAI Batch API input file: one chat request per (custom_id, prompt)."""
    m = cfg["models"][role]
    with open(path, "w", encoding="utf-8") as f:
        for cid, p in requests:
            f.write(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions",
                                "body": {"model": m["model"], "temperature": m.get("temperature"),
                                         "response_format": {"type": "json_object"},
                                         "messages": [{"role": "user", "content": p}]}}) + "\n")


def read_batch_output(path) -> dict[str, dict]:
    """Map custom_id -> parsed JSON reply from an OpenAI Batch API output file."""
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        body = (r.get("response") or {}).get("body") or {}
        try:
            out[r["custom_id"]] = parse_json(body["choices"][0]["message"]["content"])
        except Exception:
            out[r["custom_id"]] = None
    return out

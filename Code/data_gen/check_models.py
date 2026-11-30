"""Check that each model role answers: one tiny JSON call per role.

python -m data_gen.check_models generator            # exit 1 if it fails
python -m data_gen.check_models generator verifier
"""
from __future__ import annotations

import os
import sys

from .common import load_cfg
from .llm import LLM


def check(role: str, cfg: dict) -> bool:
    m = cfg["models"][role]
    try:
        llm = LLM(role, cfg)
        m = llm.cfg
        llm._call('Reply with this JSON only: {"ok": true}', None)
        print(f"{role:<10} OK    {m['model']} @ {m.get('base_url') or 'api.openai.com'}")
        return True
    except Exception as e:
        env = m.get("api_key_env") or "OPENAI_API_KEY"
        has = "set" if os.environ.get(env) else "NOT SET (check .env in the repo folder)"
        print(f"{role:<10} FAIL  {m['model']} @ {m.get('base_url')}  [{env}: {has}]: {str(e)[:300]}")
        return False


def main():
    cfg = load_cfg()
    roles = sys.argv[1:] or ["generator", "verifier"]
    ok = all([check(r, cfg) for r in roles])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

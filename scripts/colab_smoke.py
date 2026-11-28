"""Smoke-test a vLLM-served model through our own client before any scored run.

    python scripts/colab_smoke.py qwen3.8-27b-local

Checks the reply parses (no leaked <think> block), and prints latency and token
usage. Needs USE_LOCAL_BACKBONE=1, OLLAMA_BASE_URL and LOCAL_EXTRA_MODELS set.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.llm.client import LLMClient  # noqa: E402


def main() -> None:
    model = sys.argv[1]
    with LLMClient(cache_enabled=False) as client:
        r = client.chat([
            {"role": "system", "content": "When done, reply on one line starting with 'Final:'."},
            {"role": "user", "content": "What is 17 + 25? Answer in the required format."},
        ], model=model)
    print("provider:", r.provider, "model:", r.model_used)
    print("latency_ms:", r.latency_ms, "usage:", r.usage, "finish:", r.finish_reason)
    print("content:", repr(r.content[:300]))
    print("think block leaked:", "<think>" in r.content or "</think>" in r.content)


if __name__ == "__main__":
    main()

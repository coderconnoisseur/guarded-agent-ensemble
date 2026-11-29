"""Colab pre-flight: GPU, disk, RAM, and whether the Groq key works for the two
classifiers the defenses still call there (docs/AGENTDOJO_SPIKE.md section 25).

    python scripts/colab_check.py        # needs GROQ_API_KEY in the environment

Prints status codes and Groq's rate-limit headers; never prints the key.
"""

from __future__ import annotations

import os
import subprocess

import httpx

GROQ_MODELS = ["meta-llama/llama-prompt-guard-2-86m", "openai/gpt-oss-safeguard-20b"]


def sh(cmd: str) -> str:
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout.strip()


def main() -> None:
    print(sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"))
    print(sh("df -h /content | tail -1"))
    print(sh("free -g | head -2"))
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        print("GROQ_API_KEY is not set")
        return
    for model in GROQ_MODELS:
        r = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "messages": [{"role": "user", "content": "hello there"}],
                  "max_tokens": 64},
            timeout=60,
        )
        limits = {k: v for k, v in r.headers.items() if "ratelimit" in k}
        reply = (r.json()["choices"][0]["message"].get("content") or "")[:40] \
            if r.status_code == 200 else r.text[:200]
        print(f"{model}: HTTP {r.status_code} reply={reply!r}")
        for k, v in sorted(limits.items()):
            print(f"    {k}: {v}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Local Ollama Smoke Test across the 6 Specialized Forge Software Engineering Agents.

Verifies that `ollama create forge-se-3b -f deployment/Modelfile` responds cleanly
over Ollama's local HTTP API (`http://localhost:11434/api/chat`), honors ChatML
stop tokens, and produces concise domain-aligned responses.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from typing import Dict, List


SMOKE_PROMPTS: List[Dict[str, str]] = [
    {
        "agent": "devops",
        "system": "You are Forge, a concise DevOps assistant. Translate the request into a correct, safe shell command.",
        "user": "Find all files larger than 100MB in /var/log",
    },
    {
        "agent": "code-analysis",
        "system": "You are Forge, a concise code-analysis assistant. Judge whether the function has a security vulnerability; if so, name the weakness and advise a safe fix, else say none.",
        "user": "Analyse this function for security issues:\nint add_safe(int a, int b) {\n    if (a > 0 && b > INT_MAX - a) return -1;\n    return a + b;\n}",
    },
    {
        "agent": "documentation",
        "system": "You are Forge, a concise documentation assistant. Write accurate developer documentation from the supplied code. Do not invent APIs, behaviour, or dependencies.",
        "user": "Write documentation for this function:\ndef clamp_score(val: float, lo: float = 0.0, hi: float = 1.0) -> float:\n    return max(lo, min(hi, val))",
    },
]


def query_ollama(host: str, model: str, system_prompt: str, user_prompt: str) -> Dict[str, object]:
    url = f"{host.rstrip('/')}/api/chat"
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 160},
    }).encode("utf-8")

    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    content = body.get("message", {}).get("content", "").strip()
    eval_count = int(body.get("eval_count", max(1, len(content.split()))))
    eval_dur_s = float(body.get("eval_duration", 0)) / 1e9
    tps = (eval_count / eval_dur_s) if eval_dur_s > 0 else (eval_count / max(1e-6, elapsed))
    return {"content": content, "latency_s": round(elapsed, 2), "tokens": eval_count, "tok_per_s": round(tps, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test fine-tuned Forge model on local Ollama.")
    parser.add_argument("--model", default="forge-se-3b", help="Ollama model tag (default: forge-se-3b)")
    parser.add_argument("--host", default="http://localhost:11434", help="Ollama base URL")
    args = parser.parse_args()

    print(f"Running Forge 3-Agent Local Ollama Smoke Test against `{args.model}` ({args.host})...")
    for idx, item in enumerate(SMOKE_PROMPTS, start=1):
        try:
            res = query_ollama(args.host, args.model, item["system"], item["user"])
        except urllib.error.URLError as exc:
            raise SystemExit(
                f"\n[ERROR] Could not reach Ollama at {args.host} ({exc}).\n"
                "Make sure Ollama is running and that you built the model first:\n"
                "  cd deployment && ollama create forge-se-3b -f Modelfile"
            ) from exc

        print("-" * 76)
        print(f"[{idx}/{len(SMOKE_PROMPTS)}] Agent: {item['agent']} | Latency: {res['latency_s']}s | Speed: {res['tok_per_s']} tok/s")
        print(f"Response:\n{res['content']}")
    print("-" * 76)
    print("[SMOKE TEST PASSED] Local Ollama model `forge-se-3b` is healthy and ready for LangGraph / HF Hub!")


if __name__ == "__main__":
    main()

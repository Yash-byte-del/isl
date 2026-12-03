#!/usr/bin/env python3
"""
Compare the free LLMs on sentences like yours, and list the model names a provider offers.

    set GROQ_API_KEY=...          (any of: GROQ_API_KEY, CEREBRAS_API_KEY, OPENROUTER_API_KEY, MISTRAL_API_KEY,
    set CEREBRAS_API_KEY=...       GITHUB_TOKEN, GEMINI_API_KEY)
    py llm_test.py                                  # every provider whose key is set, 8 test phrases each
    py llm_test.py --only groq cerebras
    py llm_test.py --model groq=openai/gpt-oss-120b --model openrouter=qwen/qwen3-coder:free
    py llm_test.py --list cerebras                  # model names the provider accepts right now (free ones marked on OpenRouter)

Read the sentences yourself: the best one is the one that matches what you meant, fast (under ~2 s), every time.
Free tiers change often, so check a provider's model name with --list if you get an error.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

import text_layer as T

TESTS = [
    ("[HELLO] [MY NAME IS] YASH", "Hello, my name is Yash."),
    ("EATJ CAT", "The cat is eating."),
    ("JTA PP J WAJTJER", "Tap water."),
    ("[GOOD] [MORNING] TEACHER", "Good morning, teacher."),
    ("[THANK YOU] [PLEASE] WAJTER", "Thank you. Water, please."),
    ("TOMORROW SCHOOL GO NOT", "I will not go to school tomorrow."),
    ("BOOKS TABLE", "The books are on the table."),
    ("YOU NAME WHAT", "What is your name?"),
]


def list_models(provider):
    url = T.CHAT_URLS.get(provider, os.environ.get("LLM_URL", "")).replace("/chat/completions", "/models")
    key = os.environ.get(T.KEY_ENV[provider])
    if not url or not key:
        sys.exit(f"Set {T.KEY_ENV[provider]} first.")
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}",
                                               "User-Agent": "Mozilla/5.0 (compatible; isl-glove/1.0)"})
    try:
        data = json.loads(urllib.request.urlopen(req, timeout=20).read().decode())
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}: {e.read().decode(errors='ignore')[:300]}")
    items = data.get("data", data if isinstance(data, list) else [])
    ids = sorted(str(m.get("id", m)) if isinstance(m, dict) else str(m) for m in items)
    if provider == "openrouter":
        ids = [i for i in ids if i.endswith(":free")] or ids
        print("(only models ending in :free are listed; those cost nothing)")
    print("\n".join(ids))


def main():
    ap = argparse.ArgumentParser(description="Compare free LLMs for the sentence layer")
    ap.add_argument("--only", nargs="*", help="providers to test")
    ap.add_argument("--model", action="append", default=[], metavar="PROVIDER=NAME")
    ap.add_argument("--list", metavar="PROVIDER", help="print the model names this provider accepts")
    a = ap.parse_args()
    if a.list:
        return list_models(a.list)
    models = dict(m.split("=", 1) for m in a.model)
    provs = a.only or [p for p in ("groq", "cerebras", "openrouter", "mistral", "github", "gemini")
                       if os.environ.get(T.KEY_ENV[p])]
    if not provs:
        sys.exit("No key found. Set e.g. GROQ_API_KEY (and others you want to compare).")
    for p in provs:
        layer = T.TextLayer(p, models.get(p))
        if layer.provider == "none":
            continue
        print(f"\n=== {p}  ({layer.model}) ===")
        ok, total_t = 0, 0.0
        for raw, want in TESTS:
            t0 = time.time()
            r = layer.process(raw)
            dt = time.time() - t0
            total_t += dt
            good = r["source"] == p
            ok += good
            tag = "" if good else f"   !! fell back: {r['source'][:110]}"
            print(f"  {raw:<32} -> {r['sentence']:<38} {dt:4.1f}s   (wanted: {want}){tag}")
        print(f"  answered by the LLM {ok}/{len(TESTS)}, average {total_t / len(TESTS):.1f}s")


if __name__ == "__main__":
    main()

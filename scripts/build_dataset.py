#!/usr/bin/env python3
"""Convert scraped web content into a TRL-ready instruction dataset.

Input : a JSON array of scraped items (see sample_data/scraped_threads.json)
        [{"source": url, "title": str, "question": str, "answer": str, "score": int}]
Output: JSONL, one {"messages": [...]} chat example per line — the format
        TRL's SFTTrainer consumes directly.

The mapping is deliberately simple and transparent: question -> user turn,
answer -> assistant turn, optional shared system prompt. Items are deduped on
normalized question text and filtered by length so low-effort scraps don't
poison the fine-tune.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def scrub(text: str) -> str:
    """Drop obvious personal data before it can reach a training set."""
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email removed]", text)
    text = re.sub(r"(?<!\d)(\+?\d[\d\s().-]{7,}\d)(?!\d)", "[phone removed]", text)
    return text


def to_example(item: dict, system_prompt: str | None) -> dict | None:
    question = normalize(item.get("question") or item.get("title") or "")
    answer = normalize(item.get("answer") or "")
    if not question or not answer:
        return None
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": scrub(question)})
    messages.append({"role": "assistant", "content": scrub(answer)})
    return {"messages": messages}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="JSON array of scraped items")
    ap.add_argument("--out", default="dataset.jsonl", help="output JSONL path")
    ap.add_argument("--system-prompt", default=None,
                    help="optional shared system prompt for every example")
    ap.add_argument("--min-chars", type=int, default=40,
                    help="drop items whose answer is shorter than this")
    ap.add_argument("--min-score", type=int, default=None,
                    help="drop items below this score, when items carry one")
    args = ap.parse_args()

    items = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if not isinstance(items, list):
        print("error: input must be a JSON array of items", file=sys.stderr)
        return 2

    seen: set[str] = set()
    kept, dropped = 0, 0
    with open(args.out, "w", encoding="utf-8") as f:
        for item in items:
            if args.min_score is not None and item.get("score", 0) < args.min_score:
                dropped += 1
                continue
            example = to_example(item, args.system_prompt)
            if example is None:
                dropped += 1
                continue
            answer = example["messages"][-1]["content"]
            if len(answer) < args.min_chars:
                dropped += 1
                continue
            key = normalize(example["messages"][-2]["content"]).lower()
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
            kept += 1

    print(f"wrote {kept} examples to {args.out} ({dropped} dropped: "
          "empty/short/duplicate/low-score)")
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(main())

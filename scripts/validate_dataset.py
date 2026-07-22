#!/usr/bin/env python3
"""Validate a chat-format JSONL dataset BEFORE submitting a GPU job.

Checks per line: valid JSON, a "messages" list, allowed roles, an optional
leading system turn followed by strictly alternating user/assistant turns
ending on assistant, and non-empty content. Prints corpus stats and exits
non-zero on any failure, so it can gate a CI step or an agent pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def validate_messages(messages) -> str | None:
    """Return an error string, or None if the example is valid."""
    if not isinstance(messages, list) or not messages:
        return "messages must be a non-empty list"
    idx = 0
    if messages[0].get("role") == "system":
        if not str(messages[0].get("content", "")).strip():
            return "empty system turn"
        idx = 1
    convo = messages[idx:]
    if not convo:
        return "no conversation turns after system prompt"
    expected = "user"
    for m in convo:
        role = m.get("role")
        if role != expected:
            return f"expected role '{expected}', found '{role}'"
        if not str(m.get("content", "")).strip():
            return f"empty content in '{role}' turn"
        expected = "assistant" if expected == "user" else "user"
    if convo[-1].get("role") != "assistant":
        return "conversation must end with an assistant turn"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="JSONL file with {'messages': [...]} lines")
    ap.add_argument("--min-examples", type=int, default=50,
                    help="fail if fewer valid examples than this (default 50)")
    ap.add_argument("--max-errors-shown", type=int, default=10)
    args = ap.parse_args()

    path = Path(args.dataset)
    if not path.exists():
        print(f"error: {path} does not exist", file=sys.stderr)
        return 2

    valid, errors, total_chars = 0, [], 0
    for lineno, line in enumerate(path.open(encoding="utf-8"), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"line {lineno}: invalid JSON ({e})")
            continue
        err = validate_messages(obj.get("messages"))
        if err:
            errors.append(f"line {lineno}: {err}")
            continue
        valid += 1
        total_chars += sum(len(m["content"]) for m in obj["messages"])

    print(f"valid examples : {valid}")
    print(f"invalid lines  : {len(errors)}")
    if valid:
        avg_chars = total_chars / valid
        print(f"avg chars/ex   : {avg_chars:.0f}  (~{avg_chars / 4:.0f} tokens)")
    for e in errors[: args.max_errors_shown]:
        print(f"  ! {e}", file=sys.stderr)
    if len(errors) > args.max_errors_shown:
        print(f"  ... and {len(errors) - args.max_errors_shown} more", file=sys.stderr)

    if errors:
        print("FAIL: fix invalid lines before training", file=sys.stderr)
        return 1
    if valid < args.min_examples:
        print(f"FAIL: only {valid} examples (< {args.min_examples}); "
              "collect more data before training", file=sys.stderr)
        return 1
    print("OK: dataset is ready for SFT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

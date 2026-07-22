#!/usr/bin/env python3
"""Submit the SFT training script to Hugging Face Jobs on cloud GPUs.

Wraps `hf jobs uv run` (the huggingface_hub CLI): ships scripts/train_sft.py —
a self-contained PEP 723 UV script — to the chosen GPU flavor with HF_TOKEN
forwarded as a secret so the trained model can be pushed to the Hub.

Hardware guide (rule of thumb):
    t4-small    demo runs, <=100 examples, tiny models
    a10g-large  1K-10K examples, <=1B models
    a100-large  bigger models / datasets

Example:
    python scripts/submit_job.py --dataset-repo <user>/py-discussions \
        --model Qwen/Qwen3-0.6B --hub-model-id <user>/qwen3-0.6b-python-sft \
        --hardware a10g-large --timeout 2h --dry-run
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

HARDWARE = ("cpu-basic", "t4-small", "t4-medium", "l4x1", "a10g-small",
            "a10g-large", "a10g-largex2", "a100-large")


def build_command(args: argparse.Namespace) -> list[str]:
    script = str(Path(__file__).with_name("train_sft.py"))
    cmd = [
        "hf", "jobs", "uv", "run",
        "--flavor", args.hardware,
        "--timeout", args.timeout,
        "--secrets", "HF_TOKEN",   # forwarded from your environment, never printed
        script,
        "--dataset", args.dataset_repo,
        "--model", args.model,
        "--hub-model-id", args.hub_model_id,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
    ]
    if args.max_steps > 0:
        cmd += ["--max-steps", str(args.max_steps)]
    if args.trackio_space:
        cmd += ["--trackio-space", args.trackio_space]
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-repo", required=True,
                    help="Hub dataset id (upload local JSONL first: "
                         "`hf upload <user>/<name> dataset.jsonl --repo-type dataset`)")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--hub-model-id", required=True, help="<user>/<model-name>")
    ap.add_argument("--hardware", default="a10g-large", choices=HARDWARE)
    ap.add_argument("--timeout", default="2h",
                    help="job timeout; MUST exceed expected training time (default 2h)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--trackio-space", default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the hf jobs command instead of running it")
    args = ap.parse_args()

    cmd = build_command(args)
    printable = " ".join(shlex.quote(c) for c in cmd)

    if args.dry_run:
        print("dry run — would execute:\n  " + printable)
        return 0

    if not os.environ.get("HF_TOKEN"):
        print("error: HF_TOKEN is not set (write-scope token required; "
              "placeholder env var — never hardcode it)", file=sys.stderr)
        return 2

    print("submitting:\n  " + printable)
    proc = subprocess.run(cmd)
    if proc.returncode == 0:
        print("\nsubmitted. Monitor with `hf jobs ps` / `hf jobs logs <job-id>`; "
              f"the model lands at https://huggingface.co/{args.hub_model_id}")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

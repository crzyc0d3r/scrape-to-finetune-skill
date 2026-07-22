# /// script
# dependencies = [
#   "trl>=0.14",
#   "transformers>=4.46",
#   "datasets>=3.0",
#   "accelerate>=1.0",
#   "trackio",
# ]
# ///
"""Supervised fine-tuning (SFT) with TRL on a chat-format JSONL dataset.

Runs anywhere: locally for smoke tests (CPU works for tiny models/steps) or on
Hugging Face Jobs via scripts/submit_job.py, which ships this file as a UV
script (the PEP 723 header above declares its own dependencies).

Heavy imports live inside main() so `--help` works without ML deps installed.

Example:
    python scripts/train_sft.py --dataset dataset.jsonl \
        --model Qwen/Qwen3-0.6B --output-dir out --max-steps 30
"""

from __future__ import annotations

import argparse
import os


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True,
                    help="local JSONL path or a Hub dataset id")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--output-dir", default="sft-output")
    ap.add_argument("--hub-model-id", default=None,
                    help="e.g. <user>/<name>; enables push_to_hub (needs HF_TOKEN)")
    ap.add_argument("--max-steps", type=int, default=-1,
                    help="cap optimizer steps (useful for smoke tests)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--trackio-space", default=None,
                    help="optional Trackio space id for live metrics")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    if os.path.exists(args.dataset):
        dataset = load_dataset("json", data_files=args.dataset, split="train")
    else:
        dataset = load_dataset(args.dataset, split="train")
    print(f"loaded {len(dataset)} examples; columns: {dataset.column_names}")
    if "messages" not in dataset.column_names:
        raise SystemExit("dataset must have a 'messages' column "
                         "(run scripts/validate_dataset.py first)")

    report_to = "none"
    if args.trackio_space:
        try:
            import trackio
            trackio.init(project=os.path.basename(args.output_dir),
                         space_id=args.trackio_space)
            report_to = "trackio"
        except Exception as e:  # monitoring must never kill a paid GPU run
            print(f"trackio unavailable ({e}); continuing without live metrics")

    config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        max_length=args.max_length,
        logging_steps=5,
        save_strategy="epoch",
        # precision: leave at trainer defaults; pass bf16=True here when the
        # target GPU supports it (A10G/A100 do, T4 does not)
        report_to=report_to,
        push_to_hub=bool(args.hub_model_id),
        hub_model_id=args.hub_model_id,
    )

    trainer = SFTTrainer(model=args.model, train_dataset=dataset, args=config)
    trainer.train()
    trainer.save_model()
    if args.hub_model_id:
        # The job environment is ephemeral: the Hub push IS the deliverable.
        trainer.push_to_hub()
        print(f"pushed to https://huggingface.co/{args.hub_model_id}")


if __name__ == "__main__":
    main()

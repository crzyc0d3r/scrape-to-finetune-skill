---
name: scrape-to-finetune
description: End-to-end pipeline skill for coding agents — collect training data from the live web via Bright Data's Web MCP, structure it into an instruction-tuning dataset, validate it, then fine-tune an open-source LLM with TRL SFT on Hugging Face Jobs and push the result to the Hub. Use when the user asks to fine-tune a model on data that must first be scraped or searched from the web.
---

# Scrape → Dataset → Fine-tune

This skill turns a plain-English request like:

> "Scrape the top 500 Python discussions from Reddit, convert them into instruction-response pairs, and fine-tune Qwen3-0.6B on that dataset using SFT."

into a complete run: web data collection → dataset construction → validation → cloud training → model on the Hub.

## Prerequisites

- Bright Data Web MCP connected (see `mcp.config.example.json` at the repo root). Requires `BRIGHTDATA_API_TOKEN` (placeholder env var — never hardcode).
- `HF_TOKEN` with write scope (fine-tuning jobs run on Hugging Face Jobs, which needs a paid HF plan).
- Python deps for the local steps: `pip install -r requirements.txt`.

## Step 1 — Collect data with Bright Data Web MCP

Prefer the structured `web_data_*` tools when one matches the platform; fall back to `search_engine` + `scrape_as_markdown` otherwise. Typical flow:

1. `search_engine` — find candidate URLs (e.g. `{"query": "site:reddit.com r/python best practices", "engine": "google"}`).
2. `scrape_as_markdown` — fetch each page as clean Markdown; anti-bot measures and CAPTCHAs are handled by the MCP server.
3. Platform tools (Pro mode) — e.g. `web_data_reddit_posts`, `web_data_amazon_product`, `web_data_linkedin_posts` return structured JSON directly.

Save everything you collect into one JSON array file shaped like `sample_data/scraped_threads.json`:

```json
[{"source": "<url>", "title": "...", "question": "...", "answer": "...", "score": 123}]
```

Collection etiquette: respect the target site's terms of service, collect only public content, and never include personal data (emails, phone numbers, handles) in the dataset.

## Step 2 — Build the dataset

```bash
python scripts/build_dataset.py sample_data/scraped_threads.json \
    --out dataset.jsonl \
    --system-prompt "You are a helpful Python expert." \
    --min-chars 40
```

Produces TRL-ready chat format, one example per line:
`{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}`

## Step 3 — Validate before spending GPU money

```bash
python scripts/validate_dataset.py dataset.jsonl --min-examples 50
```

Fails loudly on malformed JSONL, wrong roles, empty turns, or too-small datasets. Never submit a job with an unvalidated dataset — a format failure discovered on a GPU is the expensive way to find a typo.

## Step 4 — Fine-tune

Local/smoke-test (small model, CPU or single GPU):

```bash
python scripts/train_sft.py --dataset dataset.jsonl \
    --model Qwen/Qwen3-0.6B --output-dir out --max-steps 30
```

Cloud (Hugging Face Jobs; hardware guide: `t4-small` for demos ≤100 examples, `a10g-large` for 1K–10K, `a100-large` beyond):

```bash
python scripts/submit_job.py --dataset-repo <user>/<dataset> \
    --model Qwen/Qwen3-0.6B --hub-model-id <user>/<model-name> \
    --hardware a10g-large --timeout 2h
```

`submit_job.py --dry-run` prints the exact `hf jobs uv run` command instead of submitting.

## Step 5 — Monitor and verify

- Watch the job: `hf jobs logs <job-id>` (or the URL printed at submission).
- Training scripts report to Trackio and push checkpoints to the Hub (`push_to_hub=True`); the run is only done when the model card is live at `https://huggingface.co/<hub-model-id>`.

## Failure playbook

| Symptom | Likely cause | Fix |
|---|---|---|
| Job dies at data load | dataset format | re-run Step 3; check `messages` roles alternate user/assistant |
| Job killed at ~30 min | default job timeout | pass `--timeout 2h` (or more) at submission |
| Model missing after job success | Hub push not configured | ensure `--hub-model-id` and `HF_TOKEN` secret were set |
| Scrape returns blocks/CAPTCHA pages | site defenses | use the MCP's `web_data_*` structured tools or Pro browser tools |

# Scrape-to-Finetune Skill

An agent skill plus supporting scripts that close the biggest gap in "fine-tune a model from plain English" workflows: **where the training data comes from**. Fine-tuning skills for coding agents typically assume a clean dataset already sits on the Hugging Face Hub. This project adds the missing front half — live web data collection via [Bright Data's Web MCP](https://github.com/brightdata/brightdata-mcp) — so an agent can execute a request like:

> "Scrape the top 500 Python discussions from Reddit, convert them into instruction-response pairs, and fine-tune Qwen3-0.6B on that dataset using SFT."

end to end: scrape (CAPTCHAs and anti-bot handled by the MCP server) → structure into a chat-format dataset → validate → train with TRL SFT on Hugging Face Jobs → push the finished model to the Hub.

The skill file (`skill/SKILL.md`) follows the [Agent Skills](https://agentskills.io/home) format used by Claude Code and other coding agents: drop the folder into your agent's skills directory and the agent gains the workflow. The scripts also run standalone without any agent.

## Architecture

```mermaid
flowchart LR
    subgraph Collect["1 · Collect (agent + Web MCP)"]
        A[Plain-English request] --> B[Coding agent<br/>skill/SKILL.md]
        B -->|search_engine<br/>scrape_as_markdown<br/>web_data_*| C[Bright Data Web MCP]
        C --> D[scraped_threads.json]
    end
    subgraph Build["2 · Build + validate (local, stdlib-only)"]
        D --> E[build_dataset.py<br/>dedupe · scrub PII · filter]
        E --> F[dataset.jsonl<br/>chat 'messages' format]
        F --> G{validate_dataset.py}
    end
    subgraph Train["3 · Train (Hugging Face Jobs)"]
        G -->|OK| H[submit_job.py<br/>hf jobs uv run]
        H --> I[train_sft.py<br/>TRL SFTTrainer + Trackio]
        I -->|push_to_hub| J[(Model on HF Hub)]
    end
    G -->|FAIL| E
```

## Code map

| Path | Responsibility |
|---|---|
| `skill/SKILL.md` | The agent-facing skill: when to trigger, which MCP tools to use per platform, the 5-step workflow, hardware guide, failure playbook. |
| `scripts/build_dataset.py` | Scraped JSON → TRL-ready JSONL (`{"messages": [...]}`): question→user / answer→assistant mapping, dedupe, length/score filters, email/phone scrubbing. Stdlib-only. |
| `scripts/validate_dataset.py` | Gate before GPU spend: per-line JSON validity, role alternation, non-empty turns, minimum corpus size. Non-zero exit on failure so pipelines can rely on it. Stdlib-only. |
| `scripts/train_sft.py` | Self-contained PEP 723 UV script: TRL `SFTTrainer` fine-tune (default `Qwen/Qwen3-0.6B`), optional Trackio monitoring, `push_to_hub` so results survive the ephemeral job VM. |
| `scripts/submit_job.py` | Wraps `hf jobs uv run`: hardware flavor selection, timeout, `HF_TOKEN` secret forwarding, `--dry-run` to inspect the exact command. |
| `mcp.config.example.json` | Bright Data Web MCP server config with `BRIGHTDATA_API_TOKEN` placeholder. |
| `sample_data/scraped_threads.json` | Tiny synthetic example of scraper output so the build/validate steps run offline. |

Data contract between the halves: whatever collects the data (agent + MCP, or your own scraper) writes a JSON array of `{source, title, question, answer, score}` items; everything downstream consumes only that file.

## Run it

Offline demo (no keys, no installs — Python 3.10+):

```bash
python scripts/build_dataset.py sample_data/scraped_threads.json \
    --out dataset.jsonl --system-prompt "You are a helpful Python expert."
python scripts/validate_dataset.py dataset.jsonl --min-examples 3
python scripts/submit_job.py --dataset-repo user/py-discussions \
    --hub-model-id user/qwen3-python-sft --dry-run
```

Real pipeline:

```bash
pip install -r requirements.txt

# 1. Connect the Web MCP in your agent (see mcp.config.example.json)
export BRIGHTDATA_API_TOKEN=...        # placeholder — get one from Bright Data

# 2. Let the agent collect data via the skill, or bring your own scraped JSON

# 3. Build + validate
python scripts/build_dataset.py scraped.json --out dataset.jsonl
python scripts/validate_dataset.py dataset.jsonl

# 4. Upload dataset and train on cloud GPUs (HF Jobs requires a paid HF plan)
export HF_TOKEN=hf_...                 # placeholder — write-scope token
hf upload <user>/py-discussions dataset.jsonl --repo-type dataset
python scripts/submit_job.py --dataset-repo <user>/py-discussions \
    --model Qwen/Qwen3-0.6B --hub-model-id <user>/qwen3-python-sft \
    --hardware a10g-large --timeout 2h
```

Smoke-test training locally instead (tiny model, few steps):

```bash
python scripts/train_sft.py --dataset dataset.jsonl --max-steps 10 --output-dir out
```

## Notes

- Respect target sites' terms of service; collect only public content. `build_dataset.py` scrubs emails/phone numbers, but review your data before publishing any dataset or model trained on it.
- API credentials are env-var placeholders throughout (`BRIGHTDATA_API_TOKEN`, `HF_TOKEN`); nothing in this repo embeds or logs secrets.

## Upstream references

- [brightdata/brightdata-mcp](https://github.com/brightdata/brightdata-mcp) — the Web MCP server (60+ web data tools, Rapid/Pro modes).
- [patchy631/ai-engineering-hub — hugging-face-skills](https://github.com/patchy631/ai-engineering-hub/tree/main/hugging-face-skills) — the skill collection this project recreates and condenses (HF skills + Bright Data support).
- [huggingface/skills](https://github.com/huggingface/skills) — the original Hugging Face skills project.
- [We Got Claude to Fine-Tune an Open Source LLM](https://huggingface.co/blog/hf-skills-training) — background on agent-driven fine-tuning with HF Jobs.
- [TRL SFTTrainer docs](https://huggingface.co/docs/trl/sft_trainer).

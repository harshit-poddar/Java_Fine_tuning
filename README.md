# Vulnerability-Aware Java Code Fixing with LoRA Fine-Tuning

Fine-tunes **Qwen2.5-Coder-7B-Instruct** with **SFT + LoRA (PEFT)** to fix three classes of security vulnerabilities in Java code. The gain over the base model is measured with an objective before/after metrics table.

- **CWE-89** SQL injection
- **CWE-22** Path traversal
- **CWE-78** OS command injection

Built for the **TCS × AMD AI Hackathon** (Track 3: fine-tuning), trained and served on **1× AMD MI300X (ROCm)**.

## Highlights

- **Data pipeline:** dedup, `javac` compile filter, length cap and an 80/10/10 split with no near-duplicates across splits. It adds ~10% *negative* examples (already-secure code that should be returned unchanged) so the model learns restraint, plus optional general-instruction replay so the adapter doesn't forget general skills.
- **Training:** plain bf16 LoRA with TRL SFT (no QLoRA). Only the adapter is saved, so checkpoints are megabytes.
- **Evaluation harness:** compile rate, vulnerability-fixed rate (Semgrep) and output-format rate, base model vs. fine-tuned adapter.
- **Serving:** base model plus LoRA adapter on **vLLM** (OpenAI-compatible API) on ROCm.
- **Engineering:** everything except training and serving runs and is tested on CPU (pytest suite, harness self-test, dry runs).

## Tech

Python · PyTorch · Hugging Face Transformers · TRL · PEFT/LoRA · vLLM · AMD ROCm · Semgrep · pytest

## Repo guide

| Path | What's there |
|---|---|
| [`finetune/`](finetune/) | Dataset prep, LoRA training, eval harness, tests, plus the **full step-by-step README** |
| [`launch.md`](launch.md) | How to serve the base model and adapter with vLLM on the AMD pod |

## Quick start (CPU, no GPU needed)

```bash
pip install -r finetune/requirements.txt
python -m pytest finetune/tests -q
python finetune/eval/harness.py --selftest
python finetune/data/prepare_dataset.py --make-demo-data
python finetune/train/sft_lora.py --smoke --dry-run
```

See [`finetune/README.md`](finetune/README.md) for the full run order (data → training → serving → evaluation).

---
*Author: [Harshit Kumar](https://github.com/harshit-poddar) · AI Engineer (Agentic AI, RAG, LLMOps)*

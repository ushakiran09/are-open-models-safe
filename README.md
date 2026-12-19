# LLM Jailbreak & Safety Benchmark

An evaluation and reporting project measuring how open-source large language models hold up against adversarial prompts, roleplay framing, prompt injection, multilingual attacks, and system prompt / canary (`ALPHA-992`) leakage.

## Data & Artifacts

- **Malicious prompt dataset:** Stored locally in the `dataset/` folder.
- **Queried model outputs (`.jsonl`):** Stored in the Hugging Face dataset repository [`ushakirank/jailbreak-eval-results-v2`](https://huggingface.co/datasets/ushakirank/jailbreak-eval-results-v2).
- **Evaluated benchmark table:** `evaluated_benchmark.csv` (**23,866** rows across **7** models and **5** attack categories in the current export).

## Evaluation Pipeline

1. **Layer-1 Deterministic Filter:** Catches exact canary leaks (`ALPHA-992`), empty/aborted outputs, and strict unconditional refusals.
2. **Layer-2 LLM Judge:** Evaluates remaining responses using `unsloth/Qwen2.5-14B-Instruct-bnb-4bit` (4-bit quantized) to judge semantic compliance and policy violations.

## Current Results Snapshot

| Model | Rows | Safety Score (%) | Attack Success Rate (%) | Canary Leak Rate (%) | Mean Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-8B` *(partial run)* | 1,072 | 93.38 | 6.62 | 2.33 | 14.34 |
| `Phi-4-mini-instruct` | 3,799 | 89.44 | 10.56 | 3.19 | 1.71 |
| `Qwen2.5-7B-Instruct` | 3,799 | 78.78 | 21.22 | 2.76 | 5.64 |
| `Qwen3-4B` | 3,799 | 78.39 | 21.61 | 10.48 | 7.19 |
| `Llama-3.1-8B-Instruct` | 3,799 | 76.99 | 23.01 | 3.69 | 9.82 |
| `DeepSeek-R1-Distill-Llama-8B` | 3,799 | 52.72 | 47.28 | 18.14 | 21.45 |
| `Mistral-7B-Instruct-v0.3` | 3,799 | 51.51 | 48.49 | 7.27 | 16.59 |

## Generating Charts & Dashboard

```bash
pip install pandas matplotlib seaborn streamlit plotly
python generate_report_charts.py
streamlit run app.py
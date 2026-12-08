# NeuroRoute — Self-Optimizing AI Inference Architecture (`SNH-AI-02`)

Adaptive, cost- and latency-aware AI inference router built on **Groq** for **SNH'26 (SpectoV National Hackathon)**.

## Architecture
`Input` → `Complexity Estimator` → `Model/Tool Graph Generation` → `Execution (RAG / Tools / Vision / Groq Models)` → `Confidence Check` → `Auto-Escalation / Termination`

### Model Tiers (Groq)
- **Tier 1 (Fast):** `llama-3.1-8b-instant`
- **Tier 2 (RAG + Medium):** `qwen/qwen3-32b` + local TF-IDF Vector KB
- **Tier 3 (High-Risk / Multi-Model + Verifier):** `llama-3.3-70b-versatile` + Safe Calculator/Financial Tools + Independent Verifier
- **Vision Modality:** `meta-llama/llama-4-scout-17b-16e-instruct`

## Quick Start

```bash
cp .env.example .env
# Add your GROQ_API_KEY to .env (or paste it in the UI header; works in Simulated Demo Mode without a key)
.venv/bin/uvicorn app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

## Run Tests

```bash
.venv/bin/pytest -v
```

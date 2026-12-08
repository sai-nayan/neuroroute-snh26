# NeuroRoute — Self-Optimizing AI Inference Architecture (`SNH-AI-02`)

Adaptive, cost- and latency-aware AI inference router built on **Groq** for **SNH'26 (SpectoV National Hackathon)**.

## Architecture
`Input` → `Complexity Estimator` → `Model/Tool Graph Generation` → `Execution (Audio / Vision / RAG / Tools / Groq Models)` → `Confidence Check` → `Auto-Escalation / Termination`

### Model Tiers (Groq Cloud)
- **Tier 1 (Fast):** `openai/gpt-oss-20b`
- **Tier 2 (RAG + Medium):** `qwen/qwen3.8-27b` + local TF-IDF Vector KB
- **Tier 3 (High-Risk / Multi-Model + Verifier):** `openai/gpt-oss-120b` + Safe Calculator/Financial Tools + Independent Verifier
- **Vision Modality:** `qwen/qwen3.8-27b`
- **Audio Modality (STT):** `whisper-large-v3-turbo`

### Third-Party Disclosure (SNH'26 Rules)
This project uses FastAPI, Uvicorn, Pydantic, NumPy, `python-pptx`, and Groq Cloud inference APIs (`openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `whisper-large-v3-turbo`). All routing logic, local TF-IDF RAG, AST-safe tools, confidence estimation, and UI were built specifically for SNH'26.

## Quick Start

```bash
cp .env.example .env
# Add your GROQ_API_KEY to .env (or paste it in the UI header; works in Simulated Demo Mode without a key)
.venv/bin/uvicorn app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

## Run Tests

```bash
.venv/bin/python -m pytest -v
```

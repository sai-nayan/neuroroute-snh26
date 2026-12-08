from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.groq_client import groq_client
from app.models import BenchmarkRequest, KnowledgeDocRequest, RouteRequest, RouteResponse
from app.rag import knowledge_base
from app.router_engine import router_engine


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="NeuroRoute — Self-Optimizing AI Inference Architecture",
    description="SNH-AI-02 Adaptive Inference Router powered by Groq",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

DEMO_PRESETS = [
    {
        "id": "easy",
        "label": "Easy · Fast Tier",
        "query": "What does HTTP status code 429 mean?",
        "force_low_confidence_demo": False,
        "expected_tier": "tier_1_fast",
    },
    {
        "id": "moderate_rag",
        "label": "Moderate · RAG + Medium",
        "query": "Summarize the SNH'26 refund policy exceptions and prize pool.",
        "force_low_confidence_demo": False,
        "expected_tier": "tier_2_rag_medium",
    },
    {
        "id": "high_risk_tool",
        "label": "High-Risk · Tool + 120B + Verifier",
        "query": "Calculate (250 * 149) - 5000 and analyze SQL migration deadlock risks for production compliance.",
        "force_low_confidence_demo": False,
        "expected_tier": "tier_3_multi_verify",
    },
    {
        "id": "escalation",
        "label": "Auto-Escalation Demo",
        "query": "Explain why rate limiting matters for microservices.",
        "force_low_confidence_demo": True,
        "expected_tier": "tier_1_fast -> escalated",
    },
]


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def health() -> dict[str, Any]:
    catalog = settings.get_model_catalog()
    return {
        "status": "ok",
        "live_groq_configured": groq_client.has_live_key(),
        "models": {
            k: {
                "model_id": v.model_id,
                "label": v.label,
                "tier": v.tier,
                "input_cost_per_1m": v.input_cost_per_1m,
                "output_cost_per_1m": v.output_cost_per_1m,
            }
            for k, v in catalog.items()
        },
    }


@app.get("/api/presets")
async def get_presets() -> dict[str, Any]:
    return {"presets": DEMO_PRESETS}


@app.post("/api/route", response_model=RouteResponse)
async def route_query(request: RouteRequest) -> RouteResponse:
    return await router_engine.run(request)


@app.post("/api/benchmark")
async def run_benchmark(request: BenchmarkRequest) -> dict[str, Any]:
    scenarios = DEMO_PRESETS[:3]
    results: list[dict[str, Any]] = []

    nr_total_lat = 0.0
    nr_total_tok = 0
    nr_total_cost = 0.0

    base_total_lat = 0.0
    base_total_tok = 0
    base_total_cost = 0.0

    for item in scenarios:
        res = await router_engine.run(
            RouteRequest(
                query=item["query"],
                budget_mode=request.budget_mode,
                compare_baseline=True,
                groq_api_key_override=request.groq_api_key_override,
            )
        )
        nr_total_lat += res.metrics.total_latency_ms
        nr_total_tok += res.metrics.total_tokens
        nr_total_cost += res.metrics.total_cost_usd

        if res.baseline:
            base_total_lat += res.baseline.baseline_metrics.total_latency_ms
            base_total_tok += res.baseline.baseline_metrics.total_tokens
            base_total_cost += res.baseline.baseline_metrics.total_cost_usd

        results.append(
            {
                "scenario": item["label"],
                "query": item["query"],
                "tier": res.complexity.selected_tier,
                "models_used": res.metrics.models_used,
                "neuroroute_latency_ms": res.metrics.total_latency_ms,
                "neuroroute_tokens": res.metrics.total_tokens,
                "neuroroute_cost_usd": res.metrics.total_cost_usd,
                "baseline_latency_ms": res.baseline.baseline_metrics.total_latency_ms if res.baseline else 0,
                "baseline_tokens": res.baseline.baseline_metrics.total_tokens if res.baseline else 0,
                "baseline_cost_usd": res.baseline.baseline_metrics.total_cost_usd if res.baseline else 0,
                "confidence": res.confidence.score,
                "mode": res.mode,
            }
        )

    lat_save = round(((base_total_lat - nr_total_lat) / base_total_lat) * 100, 1) if base_total_lat else 0.0
    tok_save = round(((base_total_tok - nr_total_tok) / base_total_tok) * 100, 1) if base_total_tok else 0.0
    cost_save = round(((base_total_cost - nr_total_cost) / base_total_cost) * 100, 1) if base_total_cost else 0.0

    return {
        "scenarios": results,
        "aggregate": {
            "neuroroute_latency_ms": round(nr_total_lat, 2),
            "baseline_latency_ms": round(base_total_lat, 2),
            "latency_savings_pct": lat_save,
            "neuroroute_tokens": nr_total_tok,
            "baseline_tokens": base_total_tok,
            "token_savings_pct": tok_save,
            "neuroroute_cost_usd": round(nr_total_cost, 8),
            "baseline_cost_usd": round(base_total_cost, 8),
            "cost_savings_pct": cost_save,
        },
    }


@app.get("/api/kb")
async def list_kb() -> dict[str, Any]:
    return {"documents": knowledge_base.list_documents()}


@app.post("/api/kb")
async def add_kb(doc: KnowledgeDocRequest) -> dict[str, Any]:
    created = knowledge_base.add_document(doc.title, doc.content, doc.category)
    return {
        "doc_id": created.doc_id,
        "title": created.title,
        "category": created.category,
    }

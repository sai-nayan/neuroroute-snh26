from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health_and_presets() -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert set(body["models"].keys()) == {"small", "medium", "strong", "vision", "audio"}

    presets = client.get("/api/presets")
    assert presets.status_code == 200
    assert len(presets.json()["presets"]) == 4


def test_easy_query_routes_to_fast_tier() -> None:
    res = client.post(
        "/api/route",
        json={
            "query": "What is HTTP 429?",
            "budget_mode": "balanced",
            "compare_baseline": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["complexity"]["selected_tier"] == "tier_1_fast"
    assert data["complexity"]["needs_rag"] is False
    assert data["complexity"]["needs_tool"] is False
    assert data["baseline"] is not None
    assert data["baseline"]["cost_reduction_pct"] > 0


def test_moderate_rag_query_routes_to_tier_2() -> None:
    res = client.post(
        "/api/route",
        json={
            "query": "Summarize the SNH'26 refund policy exceptions.",
            "budget_mode": "balanced",
            "compare_baseline": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["complexity"]["selected_tier"] == "tier_2_rag_medium"
    assert data["complexity"]["needs_rag"] is True
    assert len(data["retrieved_docs"]) >= 1


def test_high_risk_tool_query_routes_to_tier_3_with_verifier() -> None:
    res = client.post(
        "/api/route",
        json={
            "query": "Calculate (250 * 149) - 5000 and analyze SQL deadlock risks in production.",
            "budget_mode": "balanced",
            "compare_baseline": False,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["complexity"]["selected_tier"] == "tier_3_multi_verify"
    assert data["complexity"]["needs_tool"] is True
    assert data["complexity"]["needs_verification"] is True
    assert len(data["tool_outputs"]) >= 1
    assert data["tool_outputs"][0]["result"] == 32250.0


def test_auto_escalation_on_low_confidence() -> None:
    res = client.post(
        "/api/route",
        json={
            "query": "Explain rate limiting.",
            "budget_mode": "balanced",
            "compare_baseline": False,
            "force_low_confidence_demo": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["metrics"]["escalated"] is True
    assert data["metrics"]["escalation_count"] == 1
    assert any(n["node_type"] == "escalator" for n in data["dag_nodes"])


def test_benchmark_endpoint() -> None:
    res = client.post("/api/benchmark", json={"budget_mode": "balanced"})
    assert res.status_code == 200
    data = res.json()
    assert len(data["scenarios"]) == 3
    assert data["aggregate"]["cost_savings_pct"] > 0


def test_audio_routing_with_whisper() -> None:
    res = client.post(
        "/api/route",
        json={
            "query": "",
            "audio_base64": "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA=",
            "audio_filename": "sample.wav",
            "compare_baseline": False,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["complexity"]["needs_audio"] is True
    assert any(n["node_type"] == "audio" for n in data["dag_nodes"])
    assert data["audio_transcript"] is not None

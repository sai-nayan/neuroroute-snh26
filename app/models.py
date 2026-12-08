from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


class BudgetMode(str, Enum):
    LOW_COST = "low_cost"
    BALANCED = "balanced"
    HIGH_ACCURACY = "high_accuracy"


class RouteRequest(BaseModel):
    query: str = Field("", max_length=8000)
    budget_mode: BudgetMode = BudgetMode.BALANCED
    image_base64: str | None = None
    audio_base64: str | None = None
    audio_filename: str | None = None
    compare_baseline: bool = True
    force_low_confidence_demo: bool = False
    groq_api_key_override: str | None = None


class ComplexityAnalysis(BaseModel):
    complexity_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: Literal["low", "medium", "high"]
    selected_tier: Literal["tier_1_fast", "tier_2_rag_medium", "tier_3_multi_verify"]
    needs_rag: bool
    needs_tool: bool
    needs_vision: bool
    needs_audio: bool = False
    needs_verification: bool
    reasoning: list[str]
    estimator_latency_ms: float


class DAGNode(BaseModel):
    id: str
    label: str
    node_type: Literal["estimator", "rag", "tool", "audio", "model", "verifier", "confidence", "escalator", "output"]
    status: Literal["completed", "skipped", "escalated", "failed"] = "completed"
    model_id: str | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    details: str = ""


class DAGEdge(BaseModel):
    source: str
    target: str
    label: str = ""
    escalated: bool = False


class ExecutionStep(BaseModel):
    step_index: int
    node_id: str
    component: str
    action: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    summary: str


class ConfidenceReport(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0)
    passed: bool
    threshold: float
    method: str
    notes: str


class PipelineMetrics(BaseModel):
    total_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    total_cost_usd: float
    models_used: list[str]
    escalated: bool = False
    escalation_count: int = 0


class BaselineComparison(BaseModel):
    baseline_model: str
    baseline_answer: str
    baseline_metrics: PipelineMetrics
    latency_reduction_pct: float
    token_reduction_pct: float
    cost_reduction_pct: float


class RouteResponse(BaseModel):
    query: str
    mode: Literal["live_groq", "simulated_demo"]
    answer: str
    complexity: ComplexityAnalysis
    dag_nodes: list[DAGNode]
    dag_edges: list[DAGEdge]
    steps: list[ExecutionStep]
    confidence: ConfidenceReport
    metrics: PipelineMetrics
    retrieved_docs: list[dict[str, Any]] = []
    tool_outputs: list[dict[str, Any]] = []
    audio_transcript: str | None = None
    baseline: BaselineComparison | None = None


class KnowledgeDocRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=150)
    content: str = Field(..., min_length=10, max_length=10000)
    category: str = "custom"


class BenchmarkRequest(BaseModel):
    budget_mode: BudgetMode = BudgetMode.BALANCED
    groq_api_key_override: str | None = None

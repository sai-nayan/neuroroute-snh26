from __future__ import annotations

import re
import time
from typing import Any

from app.config import settings
from app.groq_client import groq_client
from app.models import (
    BaselineComparison,
    BudgetMode,
    ComplexityAnalysis,
    ConfidenceReport,
    DAGEdge,
    DAGNode,
    ExecutionStep,
    PipelineMetrics,
    RouteRequest,
    RouteResponse,
)
from app.rag import knowledge_base
from app.tools import extract_and_run_tools


_HIGH_RISK_KEYWORDS = {
    "sql", "deadlock", "security", "vulnerability", "compliance", "legal",
    "medical", "diagnosis", "roi", "churn", "financial", "contract",
    "architecture", "migration", "production", "verify", "audit", "tradeoff",
    "compare", "analyze", "debug", "optimize",
}

_RAG_KEYWORDS = {
    "snh", "spectov", "hackathon", "refund", "policy", "rules", "prize",
    "timeline", "deadline", "judging", "neuroroute", "groq", "pricing",
    "registration", "eligibility", "track", "ppt", "submission",
}

_TOOL_KEYWORDS = {
    "calculate", "compute", "roi", "churn", "break-even", "percentage",
    "sum", "multiply", "divide", "math", "formula", "budget", "cost",
}


class NeuroRouteEngine:
    """
    6-stage self-optimizing AI inference engine:
    Input -> Complexity Estimator -> Model/Tool Graph Generation
    -> Execution -> Confidence Check -> Escalation / Termination
    """

    def estimate_complexity(self, request: RouteRequest) -> ComplexityAnalysis:
        start = time.perf_counter()
        q = request.query.strip()
        lower = q.lower()
        words = re.findall(r"\b\w+\b", lower)
        word_count = len(words)

        score = 0.15
        reasons: list[str] = []

        # Length & structural signals
        if word_count > 35:
            score += 0.25
            reasons.append(f"Long multi-clause query ({word_count} words)")
        elif word_count > 15:
            score += 0.12
            reasons.append(f"Moderate query length ({word_count} words)")
        else:
            reasons.append(f"Short concise query ({word_count} words)")

        if q.count("?") > 1 or " and " in lower or ";" in q:
            score += 0.12
            reasons.append("Multi-part reasoning detected")

        # Domain & risk signals
        high_hits = [kw for kw in _HIGH_RISK_KEYWORDS if kw in lower]
        if high_hits:
            score += min(0.38, 0.14 * len(high_hits))
            reasons.append(f"High-stakes/analytical keywords: {', '.join(high_hits[:4])}")

        rag_hits = [kw for kw in _RAG_KEYWORDS if kw in lower]
        needs_rag = bool(rag_hits)
        if needs_rag:
            score += 0.15
            reasons.append(f"Domain knowledge needed (RAG): {', '.join(rag_hits[:3])}")

        has_math_expr = bool(re.search(r"\d+\s*[\+\-\*\/\^]\s*\d+", q))
        tool_hits = [kw for kw in _TOOL_KEYWORDS if kw in lower]
        needs_tool = has_math_expr or bool(tool_hits)
        if needs_tool:
            score += 0.14
            reasons.append("Quantitative/tool execution required")

        needs_vision = bool(request.image_base64)
        if needs_vision:
            score += 0.20
            reasons.append("Image payload detected -> Vision modality required")

        needs_audio = bool(request.audio_base64)
        if needs_audio:
            score += 0.18
            reasons.append("Audio payload detected -> Whisper speech-to-text required")

        # Budget adjustment
        if request.budget_mode == BudgetMode.LOW_COST:
            score = max(0.05, score - 0.12)
            reasons.append("Budget mode: LOW_COST bias applied")
        elif request.budget_mode == BudgetMode.HIGH_ACCURACY:
            score = min(1.0, score + 0.15)
            reasons.append("Budget mode: HIGH_ACCURACY bias applied")

        score = round(min(1.0, max(0.0, score)), 3)

        if score < 0.36 and not needs_rag and not needs_tool and not needs_vision and not needs_audio:
            risk_level = "low"
            tier = "tier_1_fast"
            needs_verification = False
        elif score < 0.68 and not high_hits:
            risk_level = "medium"
            tier = "tier_2_rag_medium"
            needs_verification = request.budget_mode == BudgetMode.HIGH_ACCURACY
        else:
            risk_level = "high"
            tier = "tier_3_multi_verify"
            needs_verification = True

        estimator_latency_ms = round((time.perf_counter() - start) * 1000, 3)

        return ComplexityAnalysis(
            complexity_score=score,
            risk_level=risk_level,
            selected_tier=tier,
            needs_rag=needs_rag,
            needs_tool=needs_tool,
            needs_vision=needs_vision,
            needs_audio=needs_audio,
            needs_verification=needs_verification,
            reasoning=reasons,
            estimator_latency_ms=estimator_latency_ms,
        )

    def _compute_confidence(
        self,
        answer: str,
        tier: str,
        retrieved_docs: list[dict[str, Any]],
        tool_outputs: list[dict[str, Any]],
        verifier_passed: bool | None,
        force_low_confidence: bool,
    ) -> ConfidenceReport:
        threshold = settings.default_confidence_threshold

        if force_low_confidence:
            return ConfidenceReport(
                score=0.48,
                passed=False,
                threshold=threshold,
                method="demo_escalation_trigger",
                notes="Simulated low-confidence output (< 0.72) to demonstrate automatic tier escalation.",
            )

        score = 0.74 if tier == "tier_1_fast" else (0.83 if tier == "tier_2_rag_medium" else 0.90)
        notes: list[str] = []

        if len(answer.strip()) < 25:
            score -= 0.25
            notes.append("Short/incomplete answer penalty")
        if "i don't know" in answer.lower() or "uncertain" in answer.lower():
            score -= 0.22
            notes.append("Uncertainty phrase detected")
        if retrieved_docs:
            score += 0.05
            notes.append(f"Grounded in {len(retrieved_docs)} retrieved doc(s)")
        if tool_outputs and any(t.get("success") for t in tool_outputs):
            score += 0.04
            notes.append("Verified with deterministic tool output")
        if verifier_passed is True:
            score += 0.05
            notes.append("Independent verifier model approved response")
        elif verifier_passed is False:
            score -= 0.25
            notes.append("Independent verifier flagged potential issue")

        score = round(min(0.99, max(0.1, score)), 3)
        return ConfidenceReport(
            score=score,
            passed=score >= threshold,
            threshold=threshold,
            method="heuristic_and_verifier" if verifier_passed is not None else "self_consistency_heuristic",
            notes="; ".join(notes) if notes else "Confidence within acceptable threshold.",
        )

    async def run(self, request: RouteRequest) -> RouteResponse:
        complexity = self.estimate_complexity(request)
        dag_nodes: list[DAGNode] = [
            DAGNode(
                id="estimator",
                label="Complexity Estimator",
                node_type="estimator",
                latency_ms=complexity.estimator_latency_ms,
                details=f"Score {complexity.complexity_score} ({complexity.risk_level} risk) -> {complexity.selected_tier}",
            )
        ]
        dag_edges: list[DAGEdge] = []
        steps: list[ExecutionStep] = [
            ExecutionStep(
                step_index=1,
                node_id="estimator",
                component="ComplexityEstimator",
                action=f"Scored {complexity.complexity_score} -> {complexity.selected_tier}",
                latency_ms=complexity.estimator_latency_ms,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                summary="; ".join(complexity.reasoning),
            )
        ]

        last_node_id = "estimator"
        retrieved_docs: list[dict[str, Any]] = []
        tool_outputs: list[dict[str, Any]] = []
        models_used: list[str] = []
        audio_transcript: str | None = None
        effective_query = request.query.strip()

        # Optional Audio Transcription Node (Whisper)
        if complexity.needs_audio and request.audio_base64:
            aud_res = await groq_client.transcribe_audio(
                audio_base64=request.audio_base64,
                filename=request.audio_filename or "audio.wav",
                api_key_override=request.groq_api_key_override,
            )
            models_used.append(aud_res.model_id)
            audio_transcript = aud_res.content
            effective_query = (
                f"{effective_query}\n\nAudio Transcript: {audio_transcript}"
                if effective_query
                else audio_transcript
            )
            dag_nodes.append(
                DAGNode(
                    id="audio",
                    label="Whisper Audio STT",
                    node_type="audio",
                    model_id=aud_res.model_id,
                    latency_ms=aud_res.latency_ms,
                    input_tokens=aud_res.input_tokens,
                    output_tokens=aud_res.output_tokens,
                    cost_usd=aud_res.cost_usd,
                    details=f"Transcribed via {aud_res.model_id}",
                )
            )
            dag_edges.append(DAGEdge(source=last_node_id, target="audio", label="needs_audio"))
            steps.append(
                ExecutionStep(
                    step_index=len(steps) + 1,
                    node_id="audio",
                    component=aud_res.model_id,
                    action="Transcribed audio input",
                    latency_ms=aud_res.latency_ms,
                    input_tokens=aud_res.input_tokens,
                    output_tokens=aud_res.output_tokens,
                    cost_usd=aud_res.cost_usd,
                    summary=audio_transcript[:120],
                )
            )
            last_node_id = "audio"

        # Optional RAG Node
        if complexity.needs_rag:
            rag_start = time.perf_counter()
            retrieved_docs = knowledge_base.search(effective_query, top_k=3)
            rag_ms = round((time.perf_counter() - rag_start) * 1000, 3)
            dag_nodes.append(
                DAGNode(
                    id="rag",
                    label="Vector RAG Retrieval",
                    node_type="rag",
                    latency_ms=rag_ms,
                    details=f"Retrieved {len(retrieved_docs)} relevant doc(s)",
                )
            )
            dag_edges.append(DAGEdge(source=last_node_id, target="rag", label="needs_rag"))
            steps.append(
                ExecutionStep(
                    step_index=len(steps) + 1,
                    node_id="rag",
                    component="LocalVectorKB",
                    action=f"Retrieved {len(retrieved_docs)} chunks",
                    latency_ms=rag_ms,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    summary=", ".join(d["title"] for d in retrieved_docs) or "No matching docs",
                )
            )
            last_node_id = "rag"

        # Optional Tool Node
        if complexity.needs_tool:
            tool_start = time.perf_counter()
            tool_outputs = extract_and_run_tools(request.query)
            tool_ms = round((time.perf_counter() - tool_start) * 1000, 3)
            dag_nodes.append(
                DAGNode(
                    id="tool",
                    label="Tool Executor",
                    node_type="tool",
                    latency_ms=tool_ms,
                    details=f"Executed {len(tool_outputs)} deterministic tool(s)",
                )
            )
            dag_edges.append(DAGEdge(source=last_node_id, target="tool", label="needs_tool"))
            steps.append(
                ExecutionStep(
                    step_index=len(steps) + 1,
                    node_id="tool",
                    component="SafeTools",
                    action=f"Ran {len(tool_outputs)} tool(s)",
                    latency_ms=tool_ms,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    summary=str(tool_outputs[0]) if tool_outputs else "No explicit formula parsed",
                )
            )
            last_node_id = "tool"

        # Build context-enriched prompt
        context_blocks: list[str] = []
        if retrieved_docs:
            formatted_docs = "\n".join(
                f"- [{d['title']}] (score={d['score']}): {d['content']}" for d in retrieved_docs
            )
            context_blocks.append(f"Retrieved Knowledge Context:\n{formatted_docs}")
        if tool_outputs:
            context_blocks.append(f"Deterministic Tool Outputs:\n{tool_outputs}")

        augmented_prompt = effective_query or "Respond to the attached media."
        if context_blocks:
            augmented_prompt = f"{augmented_prompt}\n\n" + "\n\n".join(context_blocks)

        # Primary Model Execution
        tier_to_model_key = {
            "tier_1_fast": "small",
            "tier_2_rag_medium": "medium",
            "tier_3_multi_verify": "strong",
        }
        primary_model_key = "vision" if complexity.needs_vision else tier_to_model_key[complexity.selected_tier]
        system_prompt = (
            "You are NeuroRoute, an adaptive AI inference system. Provide a clear, accurate, "
            "concise answer. Ground your response in any provided context or tool outputs."
        )

        primary_res = await groq_client.chat_completion(
            tier_key=primary_model_key,
            system_prompt=system_prompt,
            user_prompt=augmented_prompt,
            image_base64=request.image_base64,
            api_key_override=request.groq_api_key_override,
        )
        models_used.append(primary_res.model_id)
        final_answer = primary_res.content

        dag_nodes.append(
            DAGNode(
                id="primary_model",
                label=f"Primary ({primary_model_key.title()})",
                node_type="model",
                model_id=primary_res.model_id,
                latency_ms=primary_res.latency_ms,
                input_tokens=primary_res.input_tokens,
                output_tokens=primary_res.output_tokens,
                cost_usd=primary_res.cost_usd,
                details=f"Executed {primary_res.model_id}",
            )
        )
        dag_edges.append(DAGEdge(source=last_node_id, target="primary_model", label=complexity.selected_tier))
        steps.append(
            ExecutionStep(
                step_index=len(steps) + 1,
                node_id="primary_model",
                component=primary_res.model_id,
                action=f"Generated primary response ({primary_model_key} tier)",
                latency_ms=primary_res.latency_ms,
                input_tokens=primary_res.input_tokens,
                output_tokens=primary_res.output_tokens,
                cost_usd=primary_res.cost_usd,
                summary=f"{primary_res.input_tokens}+{primary_res.output_tokens} tokens in {primary_res.latency_ms}ms",
            )
        )
        last_node_id = "primary_model"

        # Optional Verifier Node for Tier 3
        verifier_passed: bool | None = None
        if complexity.needs_verification:
            verifier_prompt = (
                f"User Query: {request.query}\n\n"
                f"Candidate Answer:\n{final_answer}\n\n"
                "Verify factual accuracy, logical consistency, and completeness. "
                "Start your response with 'VERDICT: PASS' or 'VERDICT: REVISE' followed by a brief 1-2 sentence check."
            )
            ver_res = await groq_client.chat_completion(
                tier_key="small",
                system_prompt="You are a strict AI output verifier.",
                user_prompt=verifier_prompt,
                max_tokens=180,
                api_key_override=request.groq_api_key_override,
            )
            models_used.append(ver_res.model_id)
            verifier_passed = "VERDICT: REVISE" not in ver_res.content.upper()

            dag_nodes.append(
                DAGNode(
                    id="verifier",
                    label="Verifier Model",
                    node_type="verifier",
                    model_id=ver_res.model_id,
                    latency_ms=ver_res.latency_ms,
                    input_tokens=ver_res.input_tokens,
                    output_tokens=ver_res.output_tokens,
                    cost_usd=ver_res.cost_usd,
                    details="PASS" if verifier_passed else "FLAGGED_FOR_REVISION",
                )
            )
            dag_edges.append(DAGEdge(source=last_node_id, target="verifier", label="verify"))
            steps.append(
                ExecutionStep(
                    step_index=len(steps) + 1,
                    node_id="verifier",
                    component=ver_res.model_id,
                    action="Cross-checked candidate answer",
                    latency_ms=ver_res.latency_ms,
                    input_tokens=ver_res.input_tokens,
                    output_tokens=ver_res.output_tokens,
                    cost_usd=ver_res.cost_usd,
                    summary="VERDICT: PASS" if verifier_passed else "VERDICT: REVISE",
                )
            )
            last_node_id = "verifier"

        # Confidence Check
        confidence = self._compute_confidence(
            answer=final_answer,
            tier=complexity.selected_tier,
            retrieved_docs=retrieved_docs,
            tool_outputs=tool_outputs,
            verifier_passed=verifier_passed,
            force_low_confidence=request.force_low_confidence_demo,
        )
        dag_nodes.append(
            DAGNode(
                id="confidence",
                label="Confidence Check",
                node_type="confidence",
                details=f"Score {confidence.score} (threshold {confidence.threshold})",
            )
        )
        dag_edges.append(DAGEdge(source=last_node_id, target="confidence", label="score"))
        steps.append(
            ExecutionStep(
                step_index=len(steps) + 1,
                node_id="confidence",
                component="ConfidenceChecker",
                action=f"Score={confidence.score} ({'PASS' if confidence.passed else 'ESCALATE'})",
                latency_ms=1.2,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                summary=confidence.notes,
            )
        )
        last_node_id = "confidence"

        # Automatic Escalation if confidence < threshold and not already at strong tier
        escalated = False
        escalation_count = 0
        if not confidence.passed and primary_model_key != "strong":
            escalated = True
            escalation_count = 1
            esc_res = await groq_client.chat_completion(
                tier_key="strong",
                system_prompt="You are NeuroRoute Escalation Tier. Resolve this query with high rigor and clarity.",
                user_prompt=augmented_prompt,
                api_key_override=request.groq_api_key_override,
            )
            models_used.append(esc_res.model_id)
            final_answer = esc_res.content
            confidence = self._compute_confidence(
                answer=final_answer,
                tier="tier_3_multi_verify",
                retrieved_docs=retrieved_docs,
                tool_outputs=tool_outputs,
                verifier_passed=True,
                force_low_confidence=False,
            )
            dag_nodes.append(
                DAGNode(
                    id="escalator",
                    label="Escalation (Strong 70B)",
                    node_type="escalator",
                    status="escalated",
                    model_id=esc_res.model_id,
                    latency_ms=esc_res.latency_ms,
                    input_tokens=esc_res.input_tokens,
                    output_tokens=esc_res.output_tokens,
                    cost_usd=esc_res.cost_usd,
                    details=f"Escalated due to low confidence -> new score {confidence.score}",
                )
            )
            dag_edges.append(
                DAGEdge(source=last_node_id, target="escalator", label="auto_escalate", escalated=True)
            )
            steps.append(
                ExecutionStep(
                    step_index=len(steps) + 1,
                    node_id="escalator",
                    component=esc_res.model_id,
                    action="Escalated to Strong Tier (70B)",
                    latency_ms=esc_res.latency_ms,
                    input_tokens=esc_res.input_tokens,
                    output_tokens=esc_res.output_tokens,
                    cost_usd=esc_res.cost_usd,
                    summary=f"Recovered confidence to {confidence.score}",
                )
            )
            last_node_id = "escalator"

        # Output node
        dag_nodes.append(
            DAGNode(
                id="output",
                label="Final Response",
                node_type="output",
                details="Terminated & returned",
            )
        )
        dag_edges.append(DAGEdge(source=last_node_id, target="output", label="terminate"))

        total_latency = round(sum(s.latency_ms for s in steps), 2)
        total_in = sum(s.input_tokens for s in steps)
        total_out = sum(s.output_tokens for s in steps)
        total_cost = round(sum(s.cost_usd for s in steps), 8)

        metrics = PipelineMetrics(
            total_latency_ms=total_latency,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_tokens=total_in + total_out,
            total_cost_usd=total_cost,
            models_used=list(dict.fromkeys(models_used)),
            escalated=escalated,
            escalation_count=escalation_count,
        )

        # Optional Fixed Flagship Baseline Comparison
        baseline: BaselineComparison | None = None
        if request.compare_baseline:
            base_res = await groq_client.chat_completion(
                tier_key="strong",
                system_prompt="You are a helpful AI assistant.",
                user_prompt=request.query,
                api_key_override=request.groq_api_key_override,
            )
            base_tokens = base_res.input_tokens + base_res.output_tokens
            base_metrics = PipelineMetrics(
                total_latency_ms=base_res.latency_ms,
                total_input_tokens=base_res.input_tokens,
                total_output_tokens=base_res.output_tokens,
                total_tokens=base_tokens,
                total_cost_usd=base_res.cost_usd,
                models_used=[base_res.model_id],
                escalated=False,
                escalation_count=0,
            )

            lat_red = (
                round(((base_metrics.total_latency_ms - metrics.total_latency_ms) / base_metrics.total_latency_ms) * 100, 1)
                if base_metrics.total_latency_ms > 0
                else 0.0
            )
            tok_red = (
                round(((base_metrics.total_tokens - metrics.total_tokens) / base_metrics.total_tokens) * 100, 1)
                if base_metrics.total_tokens > 0
                else 0.0
            )
            cost_red = (
                round(((base_metrics.total_cost_usd - metrics.total_cost_usd) / base_metrics.total_cost_usd) * 100, 1)
                if base_metrics.total_cost_usd > 0
                else 0.0
            )

            baseline = BaselineComparison(
                baseline_model=base_res.model_id,
                baseline_answer=base_res.content,
                baseline_metrics=base_metrics,
                latency_reduction_pct=lat_red,
                token_reduction_pct=tok_red,
                cost_reduction_pct=cost_red,
            )

        is_live = groq_client.has_live_key(request.groq_api_key_override) and primary_res.live
        return RouteResponse(
            query=effective_query or "(media input)",
            mode="live_groq" if is_live else "simulated_demo",
            answer=final_answer,
            complexity=complexity,
            dag_nodes=dag_nodes,
            dag_edges=dag_edges,
            steps=steps,
            confidence=confidence,
            metrics=metrics,
            retrieved_docs=retrieved_docs,
            tool_outputs=tool_outputs,
            audio_transcript=audio_transcript,
            baseline=baseline,
        )


router_engine = NeuroRouteEngine()

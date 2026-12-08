from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt


BG = RGBColor(6, 8, 15)
CARD = RGBColor(17, 22, 38)
BORDER = RGBColor(45, 56, 92)
TEXT = RGBColor(243, 246, 252)
MUTED = RGBColor(148, 163, 184)
CYAN = RGBColor(56, 189, 248)
EMERALD = RGBColor(52, 211, 153)
INDIGO = RGBColor(129, 140, 248)
AMBER = RGBColor(251, 191, 36)


def _set_bg(slide) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG


def _add_header(slide, section_tag: str, title: str, subtitle: str = "") -> None:
    tag_box = slide.shapes.add_textbox(Inches(0.7), Inches(0.42), Inches(4.5), Inches(0.32))
    tf_tag = tag_box.text_frame
    p_tag = tf_tag.paragraphs[0]
    p_tag.text = section_tag.upper()
    p_tag.font.size = Pt(11)
    p_tag.font.bold = True
    p_tag.font.color.rgb = CYAN

    title_box = slide.shapes.add_textbox(Inches(0.7), Inches(0.72), Inches(11.8), Inches(0.65))
    tf_t = title_box.text_frame
    p_t = tf_t.paragraphs[0]
    p_t.text = title
    p_t.font.size = Pt(30)
    p_t.font.bold = True
    p_t.font.color.rgb = TEXT

    if subtitle:
        sub_box = slide.shapes.add_textbox(Inches(0.7), Inches(1.32), Inches(11.8), Inches(0.4))
        tf_s = sub_box.text_frame
        p_s = tf_s.paragraphs[0]
        p_s.text = subtitle
        p_s.font.size = Pt(14)
        p_s.font.color.rgb = MUTED


def _add_card(slide, left: float, top: float, width: float, height: float, accent: RGBColor = INDIGO):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = CARD
    shape.line.color.rgb = BORDER
    shape.line.width = Pt(1)

    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(left + 0.08),
        Inches(top + 0.02),
        Inches(width - 0.16),
        Inches(0.05),
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    return shape


def _add_bullets(slide, left: float, top: float, width: float, height: float, heading: str, items: list[str], heading_color: RGBColor = CYAN) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.size = Pt(16)
    p0.font.bold = True
    p0.font.color.rgb = heading_color
    p0.space_after = Pt(8)

    for item in items:
        p = tf.add_paragraph()
        p.text = f"• {item}"
        p.font.size = Pt(13)
        p.font.color.rgb = TEXT
        p.space_after = Pt(6)


def build_presentation(out_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: 01 Basic Information
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1)
    _add_header(s1, "01 · Basic Information", "NeuroRoute: Self-Optimizing AI Inference Architecture", "SpectoV National Hackathon (SNH'26) · Track 1: Artificial Intelligence")
    _add_card(s1, 0.7, 2.0, 11.9, 4.6, CYAN)
    _add_bullets(
        s1,
        1.1,
        2.3,
        11.1,
        4.0,
        "Submission Details",
        [
            "Participant Name: Sai Nayan Mamilla",
            "Track Name: Track 1 — Artificial Intelligence (SNH-AI-02)",
            "Project ID: [Enter Your SNH'26 Project ID]",
            "Project Title: NeuroRoute — Self-Optimizing AI Inference Architecture on Groq",
            "Core Stack: Python, FastAPI, Groq Cloud LPU (20B / 27B / 120B / Whisper), Local TF-IDF Vector KB, AST-Safe Tools",
        ],
        EMERALD,
    )

    # Slide 2: 02 Problem & Context
    s2 = prs.slides.add_slide(blank)
    _set_bg(s2)
    _add_header(s2, "02 · Problem & Context", "Why Fixed LLM Pipelines Fail at Scale", "Mapped Challenge: SNH-AI-02 · Self-Optimizing AI Inference Architecture")
    _add_card(s2, 0.7, 2.0, 5.75, 4.7, AMBER)
    _add_bullets(
        s2,
        1.0,
        2.25,
        5.15,
        4.2,
        "The Problem",
        [
            "Static pipelines send every prompt—even trivial lookups—to the largest flagship LLM.",
            "Wastes compute, inflates API costs, and adds unnecessary seconds of latency.",
            "Conversely, simple pipelines under-serve high-risk queries needing RAG, deterministic math/tools, or verification.",
        ],
        AMBER,
    )
    _add_card(s2, 6.85, 2.0, 5.75, 4.7, EMERALD)
    _add_bullets(
        s2,
        7.15,
        2.25,
        5.15,
        4.2,
        "Target Users & Why It Matters",
        [
            "AI Engineering Teams & SaaS Platforms running high-volume mixed workloads.",
            "Enterprise & Regulated Apps requiring deterministic tool checks and output verification.",
            "Multimodal Assistants handling text, images, and audio under strict SLA/cost budgets.",
        ],
        EMERALD,
    )

    # Slide 3: 03 Solution Overview
    s3 = prs.slides.add_slide(blank)
    _set_bg(s3)
    _add_header(s3, "03 · Solution Overview", "6-Stage Adaptive Execution DAG", "Input -> Complexity Estimator -> Dynamic Graph -> Execution -> Confidence Check -> Escalation/Termination")
    _add_card(s3, 0.7, 1.95, 11.9, 1.5, CYAN)
    _add_bullets(
        s3,
        1.0,
        2.1,
        11.3,
        1.2,
        "Dynamic Routing Tiers",
        [
            "Tier 1 (Easy): openai/gpt-oss-20b (~660 ms)   |   Tier 2 (Knowledge): Local RAG + qwen/qwen3.8-27b (~748 ms)   |   Tier 3 (High-Risk): SafeTools + openai/gpt-oss-120b + Verifier (~2.8 s)",
        ],
        CYAN,
    )
    _add_card(s3, 0.7, 3.7, 5.75, 3.1, INDIGO)
    _add_bullets(
        s3,
        1.0,
        3.9,
        5.15,
        2.7,
        "Key Technologies Built",
        [
            "FastAPI async backend + interactive dark-mode Control Plane UI",
            "Sub-millisecond Complexity & Risk Estimator with Budget Modes",
            "Local TF-IDF cosine-similarity Vector KB & AST-safe calculator/ROI tools",
        ],
        INDIGO,
    )
    _add_card(s3, 6.85, 3.7, 5.75, 3.1, EMERALD)
    _add_bullets(
        s3,
        7.15,
        3.9,
        5.15,
        2.7,
        "What Was Built During Hackathon",
        [
            "End-to-end adaptive DAG generator & real-time telemetry tracker",
            "Confidence checker with automatic escalation to 120B (< 0.72 threshold)",
            "Live 3-scenario benchmark runner comparing NeuroRoute vs Fixed 120B",
        ],
        EMERALD,
    )

    # Slide 4: 04 Track-specific guidance (AI)
    s4 = prs.slides.add_slide(blank)
    _set_bg(s4)
    _add_header(s4, "04 · Track-Specific Guidance (AI)", "Multi-Model, RAG, Tool & Multimodal Pipeline", "Every component is dynamically selected per request")
    _add_card(s4, 0.7, 2.0, 5.75, 4.7, CYAN)
    _add_bullets(
        s4,
        1.0,
        2.25,
        5.15,
        4.2,
        "AI Approaches Leveraged",
        [
            "Adaptive Model Routing: 20B (Fast) -> 27B (Medium) -> 120B (Reasoning)",
            "RAG Pipeline: Local TF-IDF Vector KB grounds policy/domain queries",
            "Agentic Tools: AST-safe arithmetic & financial metric extraction",
            "Multimodal: Vision (qwen/qwen3.8-27b) & Audio STT (whisper-large-v3-turbo)",
            "Verification: Independent Verifier model + Confidence-based escalation",
        ],
        CYAN,
    )
    _add_card(s4, 6.85, 2.0, 5.75, 4.7, INDIGO)
    _add_bullets(
        s4,
        7.15,
        2.25,
        5.15,
        4.2,
        "Live Groq Benchmark Results (vs Fixed 120B)",
        [
            "Easy Query (20B): 659.88 ms vs 1907.13 ms (397 vs 790 tokens)",
            "Moderate RAG Query (27B): 747.8 ms vs 1594.28 ms (534 vs 641 tokens)",
            "High-Risk Query (Tool + 120B + Verifier): 2810.8 ms, confidence 0.99",
            "Aggregate Savings: 21.8% faster latency & 37.2% lower cost",
        ],
        EMERALD,
    )

    # Slide 5: 05 Impact & Demo Summary
    s5 = prs.slides.add_slide(blank)
    _set_bg(s5)
    _add_header(s5, "05 · Impact & Demo Summary", "Measurable Cost & Latency Savings Without Sacrificing Safety", "Live Control Plane Demo Flow")
    _add_card(s5, 0.7, 2.0, 5.75, 4.7, EMERALD)
    _add_bullets(
        s5,
        1.0,
        2.25,
        5.15,
        4.2,
        "Expected Impact & Innovation",
        [
            "37.2% cost reduction & 21.8% latency improvement on mixed workloads.",
            "Eliminates blind over-provisioning while protecting high-risk outputs via verification.",
            "Full observability: per-node DAG graph, token/cost breakdown, and escalation trace.",
        ],
        EMERALD,
    )
    _add_card(s5, 6.85, 2.0, 5.75, 4.7, CYAN)
    _add_bullets(
        s5,
        7.15,
        2.25,
        5.15,
        4.2,
        "Demo Flow Overview",
        [
            "1. Run Easy preset -> routes to 20B fast tier.",
            "2. Run Moderate preset -> triggers Vector RAG + 27B.",
            "3. Run High-Risk preset -> invokes SafeTools + 120B + Verifier.",
            "4. Run Auto-Escalation -> shows < 0.72 confidence escalating to 120B.",
            "5. Run 3-Scenario Benchmark -> displays live savings vs Fixed 120B.",
        ],
        CYAN,
    )

    # Slide 6: Mandatory AI Track Checklist
    s6 = prs.slides.add_slide(blank)
    _set_bg(s6)
    _add_header(s6, "Mandatory AI Track Checklist", "Technical Specifications & Telemetry", "Appended per SNH'26 AI Track Submission Format")
    _add_card(s6, 0.7, 1.95, 5.75, 4.85, INDIGO)
    _add_bullets(
        s6,
        1.0,
        2.15,
        5.15,
        4.5,
        "Models, Compute & Training",
        [
            "Models Used: openai/gpt-oss-20b, qwen/qwen3.8-27b, openai/gpt-oss-120b, whisper-large-v3-turbo",
            "Model Provider: Groq Cloud (LPU Inference API)",
            "Dataset(s): Custom SNH'26 policy & architecture knowledge base (6 indexed docs)",
            "Fine-tuning Details: N/A (zero-shot adaptive inference & prompt orchestration)",
            "Training Time / GPU VRAM: N/A (cloud-hosted Groq LPU inference)",
        ],
        INDIGO,
    )
    _add_card(s6, 6.85, 1.95, 5.75, 4.85, EMERALD)
    _add_bullets(
        s6,
        7.15,
        2.15,
        5.15,
        4.5,
        "Token Usage, Latency & Pipeline",
        [
            "Token Usage (3 Scenarios): Easy 397 tok | Moderate RAG 534 tok | High-Risk 1,835 tok",
            "End-to-End Latency: Easy 659.88 ms | Moderate 747.8 ms | High-Risk 2,810.8 ms",
            "Embedding / Vector DB: Local TF-IDF cosine-similarity vector store (zero external DB)",
            "RAG / Agent / Multimodal: Complexity Estimator -> Whisper STT / Vision / RAG / SafeTools -> LLM -> Verifier -> Escalator",
        ],
        EMERALD,
    )

    prs.save(str(out_path))


if __name__ == "__main__":
    output = Path(__file__).resolve().parent.parent / "NeuroRoute_SNH26_Presentation.pptx"
    build_presentation(output)
    print(f"Generated {output}")

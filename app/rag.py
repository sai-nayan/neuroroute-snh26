from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class KnowledgeDocument:
    doc_id: str
    title: str
    category: str
    content: str


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
    "was", "were", "will", "with", "what", "when", "where", "which", "who",
    "why", "how", "can", "could", "should", "would", "do", "does", "did",
}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


class LocalVectorKnowledgeBase:
    """Lightweight TF-IDF cosine-similarity knowledge base for zero-dependency RAG."""

    def __init__(self) -> None:
        self._docs: list[KnowledgeDocument] = []
        self._load_default_docs()

    def _load_default_docs(self) -> None:
        defaults = [
            KnowledgeDocument(
                doc_id="snh-overview",
                title="SNH'26 Hackathon Overview & Timeline",
                category="hackathon",
                content=(
                    "SpectoV National Hackathon (SNH'26) is an individual-entry national student hackathon "
                    "organized by SpectoVX Assistive Technology Private Limited. Registration runs 5 Oct to "
                    "30 Nov 2026 (250 seats max, ₹149 fee). Kick-off is 1 Dec 2026, build phase 1–6 Dec 2026, "
                    "submission deadline 6 Dec 2026, evaluation 7–13 Dec 2026, winner announcement 14 Dec 2026."
                ),
            ),
            KnowledgeDocument(
                doc_id="snh-prizes",
                title="SNH'26 Prize Pool & Career Opportunities",
                category="hackathon",
                content=(
                    "SNH'26 features a ₹5,50,000+ cash prize pool: Winner ₹2,00,000, 1st Runner-Up ₹1,00,000, "
                    "2nd Runner-Up ₹50,000, and Top 10 Performers in each of the 3 tracks (AI, Web Dev, App Dev) "
                    "receive ₹10,000 each (30 total). Top performers also get a 6-month paid internship and "
                    "potential full-time career opportunities subject to selection criteria."
                ),
            ),
            KnowledgeDocument(
                doc_id="snh-refund",
                title="SNH'26 Refund & Cancellation Policy",
                category="policy",
                content=(
                    "The ₹149 registration fee is generally non-refundable for participant-initiated cancellations, "
                    "missed deadlines, incomplete projects, or disqualification. Refunds are only issued for "
                    "verified duplicate transactions or unresolved failed payments where the bank account was debited."
                ),
            ),
            KnowledgeDocument(
                doc_id="snh-ai-rules",
                title="SNH'26 AI Usage & Judging Criteria",
                category="rules",
                content=(
                    "Publicly available APIs, SDKs, open-source libraries, cloud services, AI/ML models, and "
                    "GenAI tools are allowed if disclosed. Judging weights: Technical Implementation 25%, "
                    "Innovation & Originality 20%, Problem Solving & Impact 20%, User Experience 15%, "
                    "Scalability & Feasibility 10%, Presentation & Demonstration 10%."
                ),
            ),
            KnowledgeDocument(
                doc_id="neuroroute-arch",
                title="NeuroRoute Inference Architecture Specification",
                category="architecture",
                content=(
                    "NeuroRoute implements a 6-stage adaptive inference pipeline: Input -> Complexity Estimator "
                    "-> Model/Tool Graph Generation -> Execution -> Confidence Check -> Escalation/Termination. "
                    "Easy queries route to openai/gpt-oss-20b (~660ms); moderate knowledge queries use RAG + "
                    "qwen/qwen3.8-27b (~748ms); high-risk or complex queries use Tools + openai/gpt-oss-120b + Verifier (~2.8s)."
                ),
            ),
            KnowledgeDocument(
                doc_id="groq-pricing",
                title="Groq Cloud Inference Tier Reference",
                category="infrastructure",
                content=(
                    "Groq LPU inference provides ultra-low latency across model tiers: Llama 3.1 8B Instant "
                    "($0.05/$0.08 per 1M input/output tokens, ~750 tok/s), Qwen 3 32B ($0.29/$0.59 per 1M, ~400 tok/s), "
                    "Llama 3.3 70B Versatile ($0.59/$0.79 per 1M, ~280 tok/s), and Llama 4 Scout 17B Vision "
                    "($0.11/$0.34 per 1M, ~460 tok/s)."
                ),
            ),
        ]
        self._docs.extend(defaults)

    def add_document(self, title: str, content: str, category: str = "custom") -> KnowledgeDocument:
        doc = KnowledgeDocument(
            doc_id=f"doc-{len(self._docs) + 1}",
            title=title,
            category=category,
            content=content,
        )
        self._docs.append(doc)
        return doc

    def list_documents(self) -> list[dict[str, str]]:
        return [
            {
                "doc_id": d.doc_id,
                "title": d.title,
                "category": d.category,
                "content": d.content,
            }
            for d in self._docs
        ]

    def search(self, query: str, top_k: int = 3, min_score: float = 0.08) -> list[dict[str, Any]]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self._docs:
            return []

        doc_tokens_list = [_tokenize(f"{d.title} {d.content}") for d in self._docs]
        num_docs = len(self._docs)

        # Compute IDF
        df: dict[str, int] = {}
        for tokens in doc_tokens_list:
            for tok in set(tokens):
                df[tok] = df.get(tok, 0) + 1

        def tfidf_vec(tokens: list[str]) -> dict[str, float]:
            tf: dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            vec: dict[str, float] = {}
            for t, count in tf.items():
                idf = math.log((num_docs + 1) / (df.get(t, 0) + 1)) + 1.0
                vec[t] = (1 + math.log(count)) * idf
            return vec

        q_vec = tfidf_vec(q_tokens)
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scored: list[tuple[float, KnowledgeDocument]] = []
        for doc, d_tokens in zip(self._docs, doc_tokens_list):
            d_vec = tfidf_vec(d_tokens)
            d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
            dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
            score = dot / (q_norm * d_norm)
            if score >= min_score:
                scored.append((round(score, 4), doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "category": doc.category,
                "score": score,
                "content": doc.content,
            }
            for score, doc in scored[:top_k]
        ]


knowledge_base = LocalVectorKnowledgeBase()

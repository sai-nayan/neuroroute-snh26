from __future__ import annotations

import asyncio
import base64
import time
from dataclasses import dataclass
from typing import Any

from groq import Groq

from app.config import ModelSpec, settings


@dataclass
class LLMCallResult:
    content: str
    model_id: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    live: bool


def calculate_cost_usd(spec: ModelSpec, input_tokens: int, output_tokens: int) -> float:
    in_cost = (input_tokens / 1_000_000.0) * spec.input_cost_per_1m
    out_cost = (output_tokens / 1_000_000.0) * spec.output_cost_per_1m
    return round(in_cost + out_cost, 8)


class GroqInferenceClient:
    """Thin wrapper around Groq Python SDK with accurate latency, token, and cost tracking."""

    def __init__(self) -> None:
        self.catalog = settings.get_model_catalog()

    def _resolve_key(self, override_key: str | None = None) -> str:
        key = (override_key or settings.groq_api_key or "").strip()
        if key == "your_groq_api_key_here":
            return ""
        return key

    def has_live_key(self, override_key: str | None = None) -> bool:
        return bool(self._resolve_key(override_key))

    async def chat_completion(
        self,
        tier_key: str,
        system_prompt: str,
        user_prompt: str,
        image_base64: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 700,
        api_key_override: str | None = None,
    ) -> LLMCallResult:
        spec = self.catalog[tier_key]
        api_key = self._resolve_key(api_key_override)

        if not api_key:
            return await self._simulate_call(spec, user_prompt, tier_key)

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        if image_base64 and tier_key == "vision":
            data_url = (
                image_base64
                if image_base64.startswith("data:")
                else f"data:image/png;base64,{image_base64}"
            )
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": user_prompt})

        def _sync_call() -> Any:
            client = Groq(api_key=api_key)
            return client.chat.completions.create(
                model=spec.model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        start = time.perf_counter()
        try:
            response = await asyncio.to_thread(_sync_call)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            usage = response.usage
            in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            text = response.choices[0].message.content or ""
            return LLMCallResult(
                content=text.strip(),
                model_id=spec.model_id,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=latency_ms,
                cost_usd=calculate_cost_usd(spec, in_tok, out_tok),
                live=True,
            )
        except Exception as exc:
            # Graceful fallback if medium model or vision model is unavailable on a key
            if tier_key != "small":
                fallback_spec = self.catalog["strong" if tier_key == "vision" else "small"]
                return await self._simulate_call(
                    fallback_spec,
                    user_prompt,
                    tier_key,
                    note=f"(Groq API fallback triggered: {exc})",
                )
            return await self._simulate_call(spec, user_prompt, tier_key, note=f"(Groq error: {exc})")

    async def _simulate_call(
        self,
        spec: ModelSpec,
        user_prompt: str,
        tier_key: str,
        note: str = "",
    ) -> LLMCallResult:
        """Realistic simulated response when GROQ_API_KEY is not configured yet."""
        simulated_delays = {
            "small": 0.11,
            "medium": 0.32,
            "strong": 0.78,
            "vision": 0.36,
        }
        await asyncio.sleep(simulated_delays.get(tier_key, 0.25))

        in_tok = max(45, len(user_prompt.split()) * 2 + (140 if tier_key != "small" else 20))
        out_tok = 65 if tier_key == "small" else (165 if tier_key == "medium" else 260)
        latency_ms = round(simulated_delays.get(tier_key, 0.25) * 1000, 2)

        preview = user_prompt.strip().splitlines()[0][:110]
        if tier_key == "small":
            body = (
                f"[Simulated {spec.label}] Direct fast-tier response for: \"{preview}\". "
                "Handled via lightweight single-pass inference with minimal token overhead."
            )
        elif tier_key == "medium":
            body = (
                f"[Simulated {spec.label}] Grounded medium-tier synthesis for: \"{preview}\". "
                "Incorporated retrieved knowledge-base context and balanced reasoning."
            )
        elif tier_key == "vision":
            body = (
                f"[Simulated {spec.label}] Multimodal vision+text analysis completed for: \"{preview}\"."
            )
        else:
            body = (
                f"[Simulated {spec.label}] Deep high-stakes analysis for: \"{preview}\". "
                "Evaluated edge cases, quantitative constraints, and structured verification criteria."
            )

        if note:
            body = f"{body}\n\n{note}"

        return LLMCallResult(
            content=body,
            model_id=spec.model_id,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost_usd=calculate_cost_usd(spec, in_tok, out_tok),
            live=False,
        )

    async def transcribe_audio(
        self,
        audio_base64: str,
        filename: str = "audio.wav",
        api_key_override: str | None = None,
    ) -> LLMCallResult:
        """Transcribe uploaded audio using Groq Whisper (or simulate if offline/no key)."""
        spec = self.catalog["audio"]
        api_key = self._resolve_key(api_key_override)

        if not api_key:
            await asyncio.sleep(0.18)
            return LLMCallResult(
                content="[Simulated Whisper Transcript] Summarize the SNH'26 refund policy exceptions.",
                model_id=spec.model_id,
                input_tokens=0,
                output_tokens=12,
                latency_ms=180.0,
                cost_usd=0.00002,
                live=False,
            )

        raw_b64 = audio_base64.split(",", 1)[1] if "," in audio_base64 else audio_base64
        audio_bytes = base64.b64decode(raw_b64)

        def _sync_transcribe() -> Any:
            client = Groq(api_key=api_key)
            return client.audio.transcriptions.create(
                file=(filename or "audio.wav", audio_bytes),
                model=spec.model_id,
            )

        start = time.perf_counter()
        try:
            res = await asyncio.to_thread(_sync_transcribe)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            text = getattr(res, "text", str(res)).strip()
            return LLMCallResult(
                content=text,
                model_id=spec.model_id,
                input_tokens=0,
                output_tokens=max(1, len(text.split())),
                latency_ms=latency_ms,
                cost_usd=0.00002,
                live=True,
            )
        except Exception as exc:
            return LLMCallResult(
                content=f"[Whisper fallback] Audio attached ({exc})",
                model_id=spec.model_id,
                input_tokens=0,
                output_tokens=10,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
                cost_usd=0.00002,
                live=False,
            )


groq_client = GroqInferenceClient()

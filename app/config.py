from __future__ import annotations

from dataclasses import dataclass
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    label: str
    tier: str
    input_cost_per_1m: float
    output_cost_per_1m: float
    avg_tps: int


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = ""
    groq_small_model: str = "openai/gpt-oss-20b"
    groq_medium_model: str = "qwen/qwen3.8-27b"
    groq_strong_model: str = "openai/gpt-oss-120b"
    groq_vision_model: str = "qwen/qwen3.8-27b"
    groq_audio_model: str = "whisper-large-v3-turbo"

    default_confidence_threshold: float = 0.72
    max_escalations: int = 2

    def get_model_catalog(self) -> dict[str, ModelSpec]:
        return {
            "small": ModelSpec(
                model_id=self.groq_small_model,
                label="GPT OSS 20B (Fast)",
                tier="small",
                input_cost_per_1m=0.075,
                output_cost_per_1m=0.30,
                avg_tps=1000,
            ),
            "medium": ModelSpec(
                model_id=self.groq_medium_model,
                label="Qwen 3.8 27B (Medium)",
                tier="medium",
                input_cost_per_1m=0.25,
                output_cost_per_1m=0.55,
                avg_tps=450,
            ),
            "strong": ModelSpec(
                model_id=self.groq_strong_model,
                label="GPT OSS 120B (Strong)",
                tier="strong",
                input_cost_per_1m=0.59,
                output_cost_per_1m=0.79,
                avg_tps=500,
            ),
            "vision": ModelSpec(
                model_id=self.groq_vision_model,
                label="Qwen 3.8 27B (Multimodal)",
                tier="vision",
                input_cost_per_1m=0.25,
                output_cost_per_1m=0.55,
                avg_tps=450,
            ),
            "audio": ModelSpec(
                model_id=self.groq_audio_model,
                label="Whisper Large V3 Turbo (Audio)",
                tier="audio",
                input_cost_per_1m=0.04,
                output_cost_per_1m=0.04,
                avg_tps=1000,
            ),
        }


settings = Settings()

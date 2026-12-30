"""Runtime configuration, read from environment variables.

Every external dependency (LLM provider, embedding provider, database, tracing)
is chosen here, so the rest of the code never reads os.environ directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines). Real environment variables always win."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    return (_env(name, str(default)) or "").lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- Database (local Postgres, docker-compose, or Supabase) ---
    database_url: str | None = None

    # --- LLM: any OpenAI-compatible /chat/completions endpoint ---
    # Groq, Google AI Studio, HF router, Together, Fireworks, OpenAI ... or "fake" for offline runs.
    llm_provider: str = "openai_compatible"
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str | None = None
    llm_model: str = "openai/gpt-oss-20b"
    # Optional per-step models (default: llm_model). Each model has its own quota on most providers,
    # and extraction vs. adjudication have different quality/cost needs.
    llm_extract_model: str | None = None
    llm_reason_model: str | None = None
    # Vision model for scanned/photographed documents (image inputs).
    vlm_model: str | None = "qwen/qwen3.8-27b"
    llm_timeout_s: float = 90.0
    llm_max_retries: int = 6
    # Client-side rate limiting (per model). Set to your provider's limits; 0 disables.
    # Free tiers are small, so staying under the limit beats hammering it and retrying on 429.
    llm_rpm: int = 9
    llm_tpm: int = 7500
    llm_max_concurrency: int = 1
    # USD per 1M tokens, used only for cost reporting in traces.
    llm_price_in_per_m: float = 0.0
    llm_price_out_per_m: float = 0.0

    # --- Embeddings ---
    # "fastembed" (local ONNX, free), "hf" (HF router feature-extraction), "hashing" (offline baseline/tests)
    embeddings_provider: str = "fastembed"
    embeddings_model: str = "BAAI/bge-small-en-v1.5"
    embeddings_dim: int = 384
    hf_token: str | None = None

    # --- Document classification ---
    # "keywords" (free, deterministic) with LLM fallback, or "hf_zeroshot" (facebook/bart-large-mnli)
    classifier: str = "keywords"

    # --- External verification APIs (free, no key) ---
    pincode_api_url: str = "https://api.postalpincode.in/pincode/{pincode}"
    ifsc_api_url: str = "https://ifsc.razorpay.com/{ifsc}"
    verify_external: bool = True
    http_timeout_s: float = 8.0

    # --- Retrieval / decision ---
    retrieval_top_k: int = 6
    retrieval_mode: str = "hybrid"  # hybrid | dense | keyword
    chunking_strategy: str = "structure"  # or "naive"
    auto_decision_min_confidence: float = 0.75

    # --- Tracing (Langfuse is optional; JSON traces are always written) ---
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # --- Paths ---
    cache_dir: Path = field(default_factory=lambda: Path(".cache"))
    llm_cache: bool = True

    def model_for(self, task: str, has_images: bool = False) -> str | None:
        """Route each pipeline step to its model: scans -> VLM, extraction / reasoning -> their own, else default."""
        if has_images:
            return self.vlm_model
        if task.startswith("extract"):
            return self.llm_extract_model or self.llm_model
        if task == "reason":
            return self.llm_reason_model or self.llm_model
        return self.llm_model

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            database_url=_env("DATABASE_URL"),
            llm_provider=_env("LLM_PROVIDER", "openai_compatible"),
            llm_base_url=_env("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
            llm_api_key=_env("LLM_API_KEY"),
            llm_model=_env("LLM_MODEL", "openai/gpt-oss-20b"),
            llm_extract_model=_env("LLM_EXTRACT_MODEL"),
            llm_reason_model=_env("LLM_REASON_MODEL"),
            vlm_model=_env("VLM_MODEL", "qwen/qwen3.8-27b"),
            llm_timeout_s=_env_float("LLM_TIMEOUT_S", 90.0),
            llm_max_retries=_env_int("LLM_MAX_RETRIES", 6),
            llm_rpm=_env_int("LLM_RPM", 9),
            llm_tpm=_env_int("LLM_TPM", 7500),
            llm_max_concurrency=_env_int("LLM_MAX_CONCURRENCY", 1),
            llm_price_in_per_m=_env_float("LLM_PRICE_IN_PER_M", 0.0),
            llm_price_out_per_m=_env_float("LLM_PRICE_OUT_PER_M", 0.0),
            embeddings_provider=_env("EMBEDDINGS_PROVIDER", "fastembed"),
            embeddings_model=_env("EMBEDDINGS_MODEL", "BAAI/bge-small-en-v1.5"),
            embeddings_dim=_env_int("EMBEDDINGS_DIM", 384),
            hf_token=_env("HF_TOKEN"),
            classifier=_env("CLASSIFIER", "keywords"),
            pincode_api_url=_env("PINCODE_API_URL", "https://api.postalpincode.in/pincode/{pincode}"),
            ifsc_api_url=_env("IFSC_API_URL", "https://ifsc.razorpay.com/{ifsc}"),
            verify_external=_env_bool("VERIFY_EXTERNAL", True),
            http_timeout_s=_env_float("HTTP_TIMEOUT_S", 8.0),
            retrieval_top_k=_env_int("RETRIEVAL_TOP_K", 6),
            retrieval_mode=_env("RETRIEVAL_MODE", "hybrid"),
            chunking_strategy=_env("CHUNKING_STRATEGY", "structure"),
            auto_decision_min_confidence=_env_float("AUTO_DECISION_MIN_CONFIDENCE", 0.75),
            langfuse_public_key=_env("LANGFUSE_PUBLIC_KEY"),
            langfuse_secret_key=_env("LANGFUSE_SECRET_KEY"),
            langfuse_host=_env("LANGFUSE_HOST", "https://cloud.langfuse.com"),
            cache_dir=Path(_env("DOCSENTRY_CACHE_DIR", ".cache")),
            llm_cache=_env_bool("LLM_CACHE", True),
        )


def get_settings() -> Settings:
    load_dotenv()
    return Settings.from_env()

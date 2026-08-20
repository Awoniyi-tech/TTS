"""
ỌRỌ̀ — Centralized Configuration

All model names, API keys, and tunables live here.
Uses pydantic-settings to load from .env file or environment variables.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from pathlib import Path
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    # ── Project Paths ──────────────────────────────────────────────
    BASE_DIR: Path = Path(__file__).resolve().parent
    MODELS_CACHE_DIR: Path = Field(default_factory=lambda: Path(__file__).resolve().parent / "models_cache")
    OUTPUT_AUDIO_DIR: Path = Field(default_factory=lambda: Path(__file__).resolve().parent / "output_audio")

    # ── API Keys (Optional — local fallback used if missing) ──────
    GEMINI_API_KEY: str = ""
    OPENAI_API_KEY: str = ""

    # ── Cloud Mode ────────────────────────────────────────────────
    USE_CLOUD_APIS_ONLY: bool = True  # If True, bypasses all local models and uses OpenAI

    # ── ASR Configuration ─────────────────────────────────────────
    WHISPER_MODEL_SIZE: str = "base"  # tiny, base, small, medium, large-v3

    # ── Translation Configuration ─────────────────────────────────
    TRANSLATION_BACKEND: str = "openai"  # gemini, openai, local
    NLLB_MODEL_NAME: str = "facebook/nllb-200-distilled-600M"

    # ── Diacritic Restoration ─────────────────────────────────────
    ADR_MODEL_NAME: str = "Davlan/mT5_base_yoruba_adr"

    # ── TTS Configuration ─────────────────────────────────────────
    TTS_YORUBA_MODEL: str = "facebook/mms-tts-yor"
    TTS_HAUSA_MODEL: str = "facebook/mms-tts-hau"
    TTS_IGBO_MODEL: str = "facebook/mms-tts-ibo"
    TTS_ENGLISH_MODEL: str = "facebook/mms-tts-eng"

    # ── Language Detection ────────────────────────────────────────
    LANG_DETECT_MODEL: str = "papluca/xlm-roberta-base-language-detection"

    # ── Server ────────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True

    # ── Audio ─────────────────────────────────────────────────────
    MAX_AUDIO_DURATION_SECONDS: int = 60
    SAMPLE_RATE: int = 16000

    # ── Translation Prompt (Gemini's market-translator approach) ──
    TRANSLATION_PROMPT: str = (
        "You are a Nigerian market translator for an e-commerce platform. "
        "Translate the following text accurately between the requested languages. "
        "Keep the informal, commercial tone. "
        "If the user uses Nigerian Pidgin, market slang, or code-switches (e.g., 'congo mefa', 'abeg'), "
        "translate the intent perfectly for a buyer/seller transaction. "
        "Preserve all numbers, prices, and quantities exactly. "
        "Output ONLY the translated text, nothing else."
    )

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


# Singleton instance
settings = Settings()

# Ensure directories exist
os.makedirs(settings.MODELS_CACHE_DIR, exist_ok=True)
os.makedirs(settings.OUTPUT_AUDIO_DIR, exist_ok=True)

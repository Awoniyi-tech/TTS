"""
ỌRỌ̀ — Evaluation API Endpoints

Exposes the evaluation framework via REST API so the frontend
dashboard can display benchmarking results.

ChatGPT's approach: measure every component independently
before making model decisions.
"""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.models.model_manager import model_manager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/evaluate", tags=["Evaluation"])


class EvalStatus(BaseModel):
    """Current status of loaded models and system health."""
    models_loaded: list
    device: str
    system_ready: bool


@router.get("/status")
async def get_system_status():
    """
    Get current system status — loaded models, device info, health check.
    Useful for the frontend dashboard.
    """
    loaded = model_manager.list_loaded()
    return EvalStatus(
        models_loaded=loaded,
        device=model_manager.device,
        system_ready=True,
    )


@router.get("/models")
async def get_available_models():
    """List all available model configurations."""
    from config import settings

    return {
        "asr": {
            "model": f"openai/whisper-{settings.WHISPER_MODEL_SIZE}",
            "type": "Speech-to-Text",
            "loaded": any("whisper" in m for m in model_manager.list_loaded()),
        },
        "language_detection": {
            "model": settings.LANG_DETECT_MODEL,
            "type": "Text Classification",
            "loaded": any("langdetect" in m for m in model_manager.list_loaded()),
        },
        "translation": {
            "model": settings.TRANSLATION_BACKEND,
            "fallback": settings.NLLB_MODEL_NAME,
            "type": "Machine Translation",
            "loaded": any("nllb" in m for m in model_manager.list_loaded()),
        },
        "diacritics": {
            "model": settings.ADR_MODEL_NAME,
            "type": "Diacritic Restoration",
            "loaded": any("adr" in m for m in model_manager.list_loaded()),
        },
        "tts_yoruba": {
            "model": settings.TTS_YORUBA_MODEL,
            "type": "Text-to-Speech (Yoruba)",
            "loaded": any("yor" in m for m in model_manager.list_loaded()),
        },
        "tts_english": {
            "model": settings.TTS_ENGLISH_MODEL,
            "type": "Text-to-Speech (English)",
            "loaded": any("eng" in m for m in model_manager.list_loaded()),
        },
    }


@router.post("/unload/{model_key}")
async def unload_model(model_key: str):
    """Unload a specific model to free memory."""
    success = model_manager.unload(model_key)
    if not success:
        raise HTTPException(404, f"Model '{model_key}' not found in loaded models")
    return {"message": f"Model '{model_key}' unloaded successfully"}


@router.post("/unload-all")
async def unload_all_models():
    """Unload all models to free memory."""
    model_manager.unload_all()
    return {"message": "All models unloaded"}

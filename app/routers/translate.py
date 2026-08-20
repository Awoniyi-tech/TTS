"""
ỌRỌ̀ — Translation API Endpoints

Provides REST endpoints for:
- Audio-to-audio translation (full pipeline)
- Text-to-text translation (skip ASR)
- Text-to-speech synthesis
- Individual service endpoints (ASR only, TTS only, etc.)
"""

import base64
import logging
import tempfile
from typing import Optional

from fastapi import APIRouter, File, Form, UploadFile, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
import io

from app.services.pipeline import pipeline_service
from app.services.asr import asr_service
from app.services.translation import translation_service
from app.services.diacritics import diacritic_service
from app.services.tts import tts_service
from app.services.language_detect import language_detection_service
from app.utils.audio import bytes_to_audio_file, validate_audio_duration
from config import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/translate", tags=["Translation"])


# ── Request/Response Models ──────────────────────────────────────


class TextTranslateRequest(BaseModel):
    """Request body for text-to-text translation."""
    text: str
    source_lang: str = "yo"  # "yo" or "en"
    target_lang: str = "en"  # "yo" or "en"
    generate_audio: bool = True


class TTSRequest(BaseModel):
    """Request body for text-to-speech synthesis."""
    text: str
    language: str = "yo"


class DiacriticRequest(BaseModel):
    """Request body for diacritic restoration."""
    text: str


class DetectLanguageRequest(BaseModel):
    """Request body for language detection."""
    text: str


# ── Full Pipeline Endpoints ──────────────────────────────────────


@router.post("/audio")
async def translate_audio(
    audio: UploadFile = File(..., description="Audio file to translate"),
    source_lang: Optional[str] = Form(None, description="Source language (auto-detect if empty)"),
    target_lang: Optional[str] = Form(None, description="Target language (auto-set if empty)"),
    skip_tts: bool = Form(False, description="Skip TTS and return text only"),
):
    """
    Full audio-to-audio translation pipeline.

    Upload a voice note → get back translated text + synthesized audio.

    Flow: Audio → ASR → Language Detect → Translation → Diacritics → TTS
    """
    # Save uploaded file to temp path
    try:
        audio_bytes = await audio.read()
        suffix = "." + (audio.filename.split(".")[-1] if audio.filename else "wav")
        audio_path = bytes_to_audio_file(audio_bytes, suffix=suffix)
    except Exception as e:
        raise HTTPException(400, f"Invalid audio file: {e}")

    # Validate duration
    try:
        if not validate_audio_duration(audio_path, settings.MAX_AUDIO_DURATION_SECONDS):
            raise HTTPException(
                413,
                f"Audio too long. Maximum: {settings.MAX_AUDIO_DURATION_SECONDS} seconds"
            )
    except HTTPException:
        raise
    except Exception:
        pass  # If we can't check duration, proceed anyway

    # Run pipeline
    try:
        result = pipeline_service.translate_audio(
            audio_path=audio_path,
            source_lang=source_lang,
            target_lang=target_lang,
            skip_tts=skip_tts,
        )
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise HTTPException(500, f"Translation pipeline failed: {e}")

    # Build response
    response = {
        "input_text": result.input_text,
        "translated_text": result.translated_text,
        "diacritized_text": result.diacritized_text,
        "source_language": result.source_language,
        "target_language": result.target_language,
        "is_code_switched": result.is_code_switched,
        "overall_confidence": result.overall_confidence,
        "warnings": result.warnings,
        "partial_failure": result.partial_failure,
        "total_processing_time_ms": result.total_processing_time_ms,
        "stages": [
            {
                "stage": s.stage,
                "success": s.success,
                "data": s.data,
                "error": s.error,
                "processing_time_ms": s.processing_time_ms,
            }
            for s in result.stage_results
        ],
    }

    # Include audio as base64 if generated
    if result.output_audio_bytes:
        response["output_audio_base64"] = base64.b64encode(
            result.output_audio_bytes
        ).decode("utf-8")
        response["output_sample_rate"] = result.output_sample_rate

    return JSONResponse(content=response)


@router.post("/text")
async def translate_text(request: TextTranslateRequest):
    """
    Text-to-text translation (with optional TTS output).

    Skips ASR — useful for chat/text-based translation.
    """
    if not request.text.strip():
        raise HTTPException(400, "Text cannot be empty")

    try:
        result = pipeline_service.translate_text(
            text=request.text,
            source_lang=request.source_lang,
            target_lang=request.target_lang,
            generate_audio=request.generate_audio,
        )
    except Exception as e:
        logger.error(f"Text translation failed: {e}")
        raise HTTPException(500, f"Translation failed: {e}")

    response = {
        "input_text": result.input_text,
        "translated_text": result.translated_text,
        "diacritized_text": result.diacritized_text,
        "source_language": result.source_language,
        "target_language": result.target_language,
        "overall_confidence": result.overall_confidence,
        "warnings": result.warnings,
        "partial_failure": result.partial_failure,
        "total_processing_time_ms": result.total_processing_time_ms,
        "stages": [
            {
                "stage": s.stage,
                "success": s.success,
                "data": s.data,
                "error": s.error,
                "processing_time_ms": s.processing_time_ms,
            }
            for s in result.stage_results
        ],
    }

    if result.output_audio_bytes:
        response["output_audio_base64"] = base64.b64encode(
            result.output_audio_bytes
        ).decode("utf-8")
        response["output_sample_rate"] = result.output_sample_rate

    return JSONResponse(content=response)


# ── Individual Service Endpoints ─────────────────────────────────


@router.post("/asr")
async def transcribe_audio(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(None),
):
    """ASR only — transcribe audio to text."""
    audio_bytes = await audio.read()
    suffix = "." + (audio.filename.split(".")[-1] if audio.filename else "wav")
    audio_path = bytes_to_audio_file(audio_bytes, suffix=suffix)

    try:
        result = asr_service.transcribe(audio_path, language=language)
    except Exception as e:
        raise HTTPException(500, f"ASR failed: {e}")

    return {
        "text": result.text,
        "language": result.language,
        "confidence": result.confidence,
        "duration_seconds": result.duration_seconds,
        "processing_time_ms": result.processing_time_ms,
    }


@router.post("/tts")
async def synthesize_speech(request: TTSRequest):
    """TTS only — generate speech from text."""
    if not request.text.strip():
        raise HTTPException(400, "Text cannot be empty")

    try:
        result = tts_service.synthesize(request.text, language=request.language)
    except Exception as e:
        raise HTTPException(500, f"TTS failed: {e}")

    # Return audio as streaming WAV
    return StreamingResponse(
        io.BytesIO(result.audio_bytes),
        media_type="audio/wav",
        headers={
            "X-Duration-Seconds": str(result.duration_seconds),
            "X-Processing-Time-Ms": str(result.processing_time_ms),
        },
    )


@router.post("/diacritics")
async def restore_diacritics(request: DiacriticRequest):
    """Diacritic restoration only — add tone marks to Yoruba text."""
    if not request.text.strip():
        raise HTTPException(400, "Text cannot be empty")

    try:
        result = diacritic_service.restore(request.text)
    except Exception as e:
        raise HTTPException(500, f"Diacritic restoration failed: {e}")

    return {
        "original_text": result.original_text,
        "restored_text": result.restored_text,
        "was_modified": result.was_modified,
        "confidence": result.confidence,
        "processing_time_ms": result.processing_time_ms,
    }


@router.post("/detect-language")
async def detect_language(request: DetectLanguageRequest):
    """Language detection only — identify the language of input text."""
    if not request.text.strip():
        raise HTTPException(400, "Text cannot be empty")

    result = language_detection_service.detect(request.text)
    return {
        "language": result.language,
        "confidence": result.confidence,
        "is_code_switched": result.is_code_switched,
        "details": result.details,
    }

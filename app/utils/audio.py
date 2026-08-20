"""
ỌRỌ̀ — Audio Processing Utilities

Handles audio format conversion, resampling, and normalization.
Whisper expects 16kHz mono float32 audio — this module ensures that.
"""

import io
import logging
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


def bytes_to_audio_file(audio_bytes: bytes, suffix: str = ".wav") -> str:
    """
    Write raw audio bytes to a temporary file.
    Returns the path to the temp file.
    """
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(audio_bytes)
    tmp.flush()
    tmp.close()
    return tmp.name


def load_audio(file_path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """
    Load an audio file and resample to the target sample rate.

    Args:
        file_path: Path to the audio file
        target_sr: Target sample rate (default: 16000 for Whisper)

    Returns:
        Tuple of (audio_array, sample_rate)
    """
    try:
        import librosa

        audio, sr = librosa.load(file_path, sr=target_sr, mono=True)
        logger.debug(f"Loaded audio: {file_path} | duration={len(audio)/sr:.1f}s | sr={sr}")
        return audio, sr
    except Exception as e:
        logger.error(f"Failed to load audio file {file_path}: {e}")
        raise


def audio_array_to_wav_bytes(
    audio_array: np.ndarray,
    sample_rate: int = 16000,
) -> bytes:
    """
    Convert a numpy audio array to WAV bytes.
    Used for sending audio back to the frontend.
    """
    buffer = io.BytesIO()
    sf.write(buffer, audio_array, sample_rate, format="WAV", subtype="PCM_16")
    buffer.seek(0)
    return buffer.read()


def save_audio(
    audio_array: np.ndarray,
    file_path: str,
    sample_rate: int = 16000,
) -> str:
    """Save a numpy audio array to a WAV file."""
    sf.write(file_path, audio_array, sample_rate)
    logger.debug(f"Saved audio to {file_path}")
    return file_path


def get_audio_duration(file_path: str) -> float:
    """Get the duration of an audio file in seconds."""
    info = sf.info(file_path)
    return info.duration


def validate_audio_duration(file_path: str, max_seconds: int = 60) -> bool:
    """Check if audio duration is within the allowed limit."""
    duration = get_audio_duration(file_path)
    if duration > max_seconds:
        logger.warning(
            f"Audio too long: {duration:.1f}s (max: {max_seconds}s)"
        )
        return False
    return True

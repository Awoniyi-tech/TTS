"""
ỌRỌ̀ — ASR Service Tests

Tests for the Speech-to-Text service.
Uses mocking to avoid loading actual Whisper models during CI.
"""

import pytest
from unittest.mock import patch, MagicMock
from app.services.asr import ASRService, ASRResult


class TestASRService:
    """Test suite for the ASR service."""

    def setup_method(self):
        self.service = ASRService()

    @patch("app.services.asr.model_manager")
    def test_transcribe_returns_asr_result(self, mock_mm):
        """Verify transcribe returns a proper ASRResult dataclass."""
        # Mock Whisper model
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {
            "text": " elo ni rice congo mefa",
            "language": "yo",
            "segments": [
                {
                    "start": 0.0,
                    "end": 2.5,
                    "text": " elo ni rice congo mefa",
                    "no_speech_prob": 0.05,
                }
            ],
        }
        mock_mm.get_whisper.return_value = mock_model

        result = self.service.transcribe("dummy_path.wav")

        assert isinstance(result, ASRResult)
        assert result.text == "elo ni rice congo mefa"
        assert result.language == "yo"
        assert result.confidence > 0
        assert result.processing_time_ms >= 0

    @patch("app.services.asr.model_manager")
    def test_transcribe_with_forced_language(self, mock_mm):
        """Verify language parameter is passed to Whisper."""
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {
            "text": "hello world",
            "language": "en",
            "segments": [],
        }
        mock_mm.get_whisper.return_value = mock_model

        result = self.service.transcribe("dummy.wav", language="en")

        # Verify language was passed to Whisper
        call_kwargs = mock_model.transcribe.call_args
        assert call_kwargs[1].get("language") == "en"
        assert result.language == "en"

    @patch("app.services.asr.model_manager")
    def test_transcribe_with_vocab_bias(self, mock_mm):
        """Verify vocabulary bias prompt is included by default."""
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {
            "text": "test",
            "language": "yo",
            "segments": [],
        }
        mock_mm.get_whisper.return_value = mock_model

        self.service.transcribe("dummy.wav", use_vocab_bias=True)

        call_kwargs = mock_model.transcribe.call_args
        assert "initial_prompt" in call_kwargs[1]
        assert "naira" in call_kwargs[1]["initial_prompt"]

    @patch("app.services.asr.model_manager")
    def test_transcribe_error_handling(self, mock_mm):
        """Verify proper error handling when Whisper fails."""
        mock_model = MagicMock()
        mock_model.transcribe.side_effect = RuntimeError("Model error")
        mock_mm.get_whisper.return_value = mock_model

        with pytest.raises(RuntimeError, match="ASR transcription failed"):
            self.service.transcribe("dummy.wav")

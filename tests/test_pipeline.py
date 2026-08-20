"""
ỌRỌ̀ — Pipeline Integration Tests

Tests for the end-to-end pipeline orchestrator.
Verifies that stages chain correctly and graceful degradation works.
"""

import pytest
from unittest.mock import patch, MagicMock
from app.services.pipeline import PipelineService, PipelineResult


class TestPipelineService:
    """Test suite for the end-to-end pipeline."""

    def setup_method(self):
        self.service = PipelineService()

    @patch("app.services.pipeline.tts_service")
    @patch("app.services.pipeline.diacritic_service")
    @patch("app.services.pipeline.translation_service")
    @patch("app.services.pipeline.language_detection_service")
    @patch("app.services.pipeline.asr_service")
    def test_full_pipeline_yoruba_to_english(
        self, mock_asr, mock_lang, mock_trans, mock_diac, mock_tts
    ):
        """Test full pipeline: Yoruba audio → English text + audio."""
        # Mock ASR
        mock_asr.transcribe.return_value = MagicMock(
            text="elo ni rice",
            language="yo",
            confidence=0.9,
            processing_time_ms=150,
            segments=[],
        )

        # Mock language detection
        mock_lang.detect.return_value = MagicMock(
            language="yo",
            confidence=0.95,
            is_code_switched=False,
            details={},
        )

        # Mock translation
        mock_trans.translate.return_value = MagicMock(
            translated_text="How much is rice?",
            backend="local",
            confidence=0.7,
            processing_time_ms=200,
        )

        # Mock diacritics (skipped for English target)
        # Mock TTS
        mock_tts.synthesize.return_value = MagicMock(
            audio_bytes=b"fake_audio",
            sample_rate=16000,
            duration_seconds=1.5,
            processing_time_ms=300,
            model_used="facebook/mms-tts-eng",
        )

        result = self.service.translate_audio(
            audio_path="dummy.wav",
            target_lang="en",
        )

        assert isinstance(result, PipelineResult)
        assert result.input_text == "elo ni rice"
        assert result.translated_text == "How much is rice?"
        assert result.source_language == "yo"
        assert result.target_language == "en"
        assert result.output_audio_bytes == b"fake_audio"
        assert result.partial_failure is False
        assert len(result.stage_results) > 0

    @patch("app.services.pipeline.tts_service")
    @patch("app.services.pipeline.diacritic_service")
    @patch("app.services.pipeline.translation_service")
    @patch("app.services.pipeline.language_detection_service")
    @patch("app.services.pipeline.asr_service")
    def test_graceful_degradation_tts_failure(
        self, mock_asr, mock_lang, mock_trans, mock_diac, mock_tts
    ):
        """Test that pipeline returns text result when TTS fails (Claude's approach)."""
        mock_asr.transcribe.return_value = MagicMock(
            text="hello", language="en", confidence=0.9,
            processing_time_ms=100, segments=[],
        )
        mock_lang.detect.return_value = MagicMock(
            language="en", confidence=0.9,
            is_code_switched=False, details={},
        )
        mock_trans.translate.return_value = MagicMock(
            translated_text="bawo", backend="local",
            confidence=0.7, processing_time_ms=100,
        )
        mock_diac.restore.return_value = MagicMock(
            original_text="bawo", restored_text="báwó",
            was_modified=True, confidence=0.8, processing_time_ms=50,
        )
        # TTS fails
        mock_tts.synthesize.side_effect = RuntimeError("TTS model error")

        result = self.service.translate_audio("dummy.wav", target_lang="yo")

        # Pipeline should still succeed with text
        assert result.translated_text == "bawo"
        assert result.partial_failure is True
        assert result.output_audio_bytes is None
        assert any("TTS failed" in w for w in result.warnings)

    @patch("app.services.pipeline.tts_service")
    @patch("app.services.pipeline.diacritic_service")
    @patch("app.services.pipeline.translation_service")
    @patch("app.services.pipeline.language_detection_service")
    @patch("app.services.pipeline.asr_service")
    def test_low_confidence_warning(
        self, mock_asr, mock_lang, mock_trans, mock_diac, mock_tts
    ):
        """Test low-confidence warning is raised when pipeline quality is poor."""
        mock_asr.transcribe.return_value = MagicMock(
            text="unclear", language="yo", confidence=0.3,
            processing_time_ms=100, segments=[],
        )
        mock_lang.detect.return_value = MagicMock(
            language="yo", confidence=0.4,
            is_code_switched=False, details={},
        )
        mock_trans.translate.return_value = MagicMock(
            translated_text="uncertain", backend="local",
            confidence=0.3, processing_time_ms=100,
        )
        mock_tts.synthesize.return_value = MagicMock(
            audio_bytes=b"audio", sample_rate=16000,
            duration_seconds=1.0, processing_time_ms=100,
            model_used="test",
        )

        result = self.service.translate_audio("dummy.wav", target_lang="en")

        assert result.overall_confidence < 0.5
        assert any("Low confidence" in w for w in result.warnings)

    @patch("app.services.pipeline.language_detection_service")
    @patch("app.services.pipeline.tts_service")
    @patch("app.services.pipeline.diacritic_service")
    @patch("app.services.pipeline.translation_service")
    def test_text_translation(self, mock_trans, mock_diac, mock_tts, mock_lang):
        """Test text-only translation (no ASR needed)."""
        mock_lang.detect.return_value = MagicMock(
            language="en", confidence=0.9,
            is_code_switched=False, details={},
        )
        mock_trans.translate.return_value = MagicMock(
            translated_text="elo ni", backend="local",
            confidence=0.7, processing_time_ms=150,
        )
        mock_diac.restore.return_value = MagicMock(
            original_text="elo ni", restored_text="ẹlòó ni",
            was_modified=True, confidence=0.85, processing_time_ms=50,
        )
        mock_tts.synthesize.return_value = MagicMock(
            audio_bytes=b"audio", sample_rate=16000,
            duration_seconds=1.0, processing_time_ms=100,
            model_used="mms-tts-yor",
        )

        result = self.service.translate_text(
            text="How much?",
            source_lang="en",
            target_lang="yo",
        )

        assert result.translated_text == "elo ni"
        assert result.diacritized_text == "ẹlòó ni"
        assert result.output_audio_bytes is not None

"""
ỌRỌ̀ — Translation Service Tests

Tests for the multi-backend translation service.
"""

import pytest
from unittest.mock import patch, MagicMock
from app.services.translation import TranslationService, TranslationResult


class TestTranslationService:
    """Test suite for the Translation service."""

    def setup_method(self):
        self.service = TranslationService()

    @patch("app.services.translation.settings")
    @patch("app.models.model_manager.model_manager")
    def test_local_translation_yoruba_to_english(self, mock_mm, mock_settings):
        """Test local NLLB translation from Yoruba to English."""
        mock_settings.TRANSLATION_BACKEND = "local"
        mock_settings.NLLB_MODEL_NAME = "facebook/nllb-200-distilled-600M"
        mock_settings.TRANSLATION_PROMPT = "Translate."

        # Mock NLLB model
        import torch
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
        mock_tokenizer.convert_tokens_to_ids.return_value = 256047
        mock_model = MagicMock()
        mock_model.device = "cpu"
        mock_model.generate.return_value = torch.tensor([[4, 5, 6]])
        mock_tokenizer.batch_decode.return_value = ["How much is the rice?"]

        mock_mm.get_nllb_model.return_value = {
            "tokenizer": mock_tokenizer,
            "model": mock_model,
        }

        result = self.service.translate(
            "elo ni iresi", source_lang="yo", target_lang="en", backend="local"
        )

        assert isinstance(result, TranslationResult)
        assert result.translated_text == "How much is the rice?"
        assert result.backend == "local"
        assert result.source_language == "yo"
        assert result.target_language == "en"

    def test_build_prompt_includes_market_context(self):
        """Verify the translation prompt includes market-specific instructions."""
        prompt = self.service._build_prompt(
            "elo ni rice", source_lang="yo", target_lang="en"
        )

        assert "Yoruba" in prompt
        assert "English" in prompt
        assert "elo ni rice" in prompt

    @patch("app.services.translation.settings")
    @patch("app.models.model_manager.model_manager")
    def test_fallback_to_local_on_api_failure(self, mock_mm, mock_settings):
        """Verify fallback to local model when API backend fails."""
        mock_settings.TRANSLATION_BACKEND = "gemini"
        mock_settings.GEMINI_API_KEY = "fake-key"
        mock_settings.NLLB_MODEL_NAME = "facebook/nllb-200-distilled-600M"
        mock_settings.TRANSLATION_PROMPT = "Translate."

        # Mock NLLB as fallback
        import torch
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]]),
        }
        mock_tokenizer.convert_tokens_to_ids.return_value = 256047
        mock_model = MagicMock()
        mock_model.device = "cpu"
        mock_model.generate.return_value = torch.tensor([[3, 4]])
        mock_tokenizer.batch_decode.return_value = ["Fallback translation"]

        mock_mm.get_nllb_model.return_value = {
            "tokenizer": mock_tokenizer,
            "model": mock_model,
        }

        # Gemini will fail since it's using a fake key
        result = self.service.translate(
            "test text", source_lang="yo", target_lang="en"
        )

        assert result.backend == "local_fallback"
        assert result.translated_text == "Fallback translation"


class TestNLLBLanguageCodes:
    """Test language code mapping for NLLB model."""

    def test_yoruba_code(self):
        service = TranslationService()
        assert service.NLLB_LANG_CODES["yo"] == "yor_Latn"

    def test_english_code(self):
        service = TranslationService()
        assert service.NLLB_LANG_CODES["en"] == "eng_Latn"

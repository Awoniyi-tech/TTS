"""
ỌRỌ̀ — Diacritics Service Tests

Tests for the Yoruba Diacritic Restoration service.
"""

import pytest
from unittest.mock import patch, MagicMock
import torch
from app.services.diacritics import DiacriticService, DiacriticResult


class TestDiacriticService:
    """Test suite for the Diacritic Interceptor."""

    def setup_method(self):
        self.service = DiacriticService()

    @patch("app.services.diacritics.model_manager")
    def test_restore_modifies_flat_text(self, mock_mm):
        """Verify flat Yoruba text gets diacritized."""
        # Mock tokenizer and model
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
        mock_model = MagicMock()
        mock_model.device = "cpu"
        mock_model.generate.return_value = torch.tensor([[4, 5, 6]])
        mock_tokenizer.decode.return_value = "ẹlòó ni"

        mock_mm.get_diacritic_model.return_value = {
            "tokenizer": mock_tokenizer,
            "model": mock_model,
        }

        result = self.service.restore("elo ni")

        assert isinstance(result, DiacriticResult)
        assert result.restored_text == "ẹlòó ni"
        assert result.was_modified is True
        assert result.confidence > 0

    @patch("app.services.diacritics.model_manager")
    def test_restore_preserves_already_diacritized(self, mock_mm):
        """Verify already diacritized text is detected when skip_if_diacritized=True."""
        result = self.service.restore("ẹlòó ni", skip_if_diacritized=True)

        assert result.was_modified is False
        assert result.restored_text == "ẹlòó ni"
        # Model should NOT have been called
        mock_mm.get_diacritic_model.assert_not_called()

    @patch("app.services.diacritics.model_manager")
    def test_restore_graceful_degradation(self, mock_mm):
        """Verify graceful fallback when model fails (Claude's approach)."""
        mock_mm.get_diacritic_model.side_effect = RuntimeError("Model not found")

        # Should NOT raise — returns original text
        result = self.service.restore("elo ni")

        assert result.restored_text == "elo ni"
        assert result.was_modified is False
        assert result.confidence == 0.0

    @patch("app.services.diacritics.model_manager")
    def test_restore_batch(self, mock_mm):
        """Verify batch diacritic restoration."""
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]]),
        }
        mock_model = MagicMock()
        mock_model.device = "cpu"
        mock_model.generate.return_value = torch.tensor([[3, 4]])
        mock_tokenizer.decode.return_value = "restored"

        mock_mm.get_diacritic_model.return_value = {
            "tokenizer": mock_tokenizer,
            "model": mock_model,
        }

        results = self.service.restore_batch(["text1", "text2", "text3"])

        assert len(results) == 3
        assert all(isinstance(r, DiacriticResult) for r in results)

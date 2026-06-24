"""Level 7: Retry & Resilience — Surviving the real world.

Tests for retry() utility and LitellmModel.
All tests use mocks — no API key needed.
"""

import logging
from unittest.mock import MagicMock, patch

import pytest

from nano_swe_agent.models.litellm_model import LitellmModel
from nano_swe_agent.models.utils.retry import retry


@pytest.fixture(autouse=True)
def no_wall_clock_sleep(monkeypatch):
    """Don't actually wait out the exponential backoff (minutes of real time).

    The backoff *configuration* is still asserted; only the sleeping is skipped.
    """
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda seconds: None)


class TestRetry:
    """Test the retry utility."""

    def test_retries_on_transient_error(self):
        """Should retry on non-abort exceptions."""
        call_count = 0

        for attempt in retry(logger=logging.getLogger("test"), abort_exceptions=[KeyboardInterrupt]):
            with attempt:
                call_count += 1
                if call_count < 3:
                    raise RuntimeError("transient error")

        assert call_count == 3

    def test_aborts_on_auth_error(self):
        """Should not retry on abort exceptions."""
        with pytest.raises(KeyboardInterrupt):
            for attempt in retry(logger=logging.getLogger("test"), abort_exceptions=[KeyboardInterrupt]):
                with attempt:
                    raise KeyboardInterrupt()

    def test_exponential_backoff(self):
        """Retry should use exponential backoff."""
        retrier = retry(logger=logging.getLogger("test"), abort_exceptions=[])
        # Check that wait strategy is configured
        assert retrier.wait is not None

    def test_stops_after_max_attempts(self):
        """Should stop after maximum attempts."""
        call_count = 0
        with pytest.raises(RuntimeError):
            for attempt in retry(logger=logging.getLogger("test"), abort_exceptions=[]):
                with attempt:
                    call_count += 1
                    raise RuntimeError("always fails")
        assert call_count > 1  # Should have retried at least once


class TestLitellmModel:
    """Test LitellmModel with mocked litellm."""

    def _mock_response(self, tool_calls):
        """Create a mock litellm response."""
        response = MagicMock()
        response.choices = [MagicMock()]
        response.choices[0].message.tool_calls = tool_calls
        response.choices[0].message.model_dump.return_value = {"role": "assistant", "content": None}
        response.model_dump.return_value = {}
        return response

    @patch("nano_swe_agent.models.litellm_model.litellm.completion")
    @patch("nano_swe_agent.models.litellm_model.litellm.cost_calculator.completion_cost")
    def test_prepare_messages_strips_extra(self, mock_cost, mock_completion):
        """_prepare_messages_for_api should remove 'extra' keys."""
        tc = MagicMock()
        tc.function.name = "bash"
        tc.function.arguments = '{"command": "test"}'
        tc.id = "call_1"
        mock_completion.return_value = self._mock_response([tc])
        mock_cost.return_value = 0.001

        model = LitellmModel(model_name="gpt-4")
        messages = [
            {"role": "user", "content": "hello", "extra": {"should": "be removed"}},
        ]
        prepared = model._prepare_messages_for_api(messages)
        assert "extra" not in prepared[0]
        assert prepared[0]["role"] == "user"
        assert prepared[0]["content"] == "hello"

    @patch("nano_swe_agent.models.litellm_model.litellm.completion")
    @patch("nano_swe_agent.models.litellm_model.litellm.cost_calculator.completion_cost")
    def test_query_returns_formatted_message(self, mock_cost, mock_completion):
        """query() should return a properly formatted message dict."""
        tc = MagicMock()
        tc.function.name = "bash"
        tc.function.arguments = '{"command": "echo test"}'
        tc.id = "call_1"
        mock_completion.return_value = self._mock_response([tc])
        mock_cost.return_value = 0.001

        model = LitellmModel(model_name="gpt-4")
        result = model.query([{"role": "user", "content": "test"}])
        assert result["role"] == "assistant"
        assert "actions" in result["extra"]
        assert result["extra"]["actions"] == [{"command": "echo test", "tool_call_id": "call_1"}]

    @patch("nano_swe_agent.models.litellm_model.litellm.completion")
    @patch("nano_swe_agent.models.litellm_model.litellm.cost_calculator.completion_cost")
    def test_query_tracks_cost(self, mock_cost, mock_completion):
        """query() should track cost via GLOBAL_MODEL_STATS."""
        tc = MagicMock()
        tc.function.name = "bash"
        tc.function.arguments = '{"command": "test"}'
        tc.id = "call_1"
        mock_completion.return_value = self._mock_response([tc])
        mock_cost.return_value = 0.05

        from nano_swe_agent.models import GLOBAL_MODEL_STATS
        model = LitellmModel(model_name="gpt-4")
        model.query([{"role": "user", "content": "test"}])
        assert GLOBAL_MODEL_STATS.cost == pytest.approx(0.05)

    @patch("nano_swe_agent.models.litellm_model.litellm.completion")
    @patch("nano_swe_agent.models.litellm_model.litellm.cost_calculator.completion_cost")
    def test_parse_actions(self, mock_cost, mock_completion):
        """_parse_actions should extract tool calls."""
        tc = MagicMock()
        tc.function.name = "bash"
        tc.function.arguments = '{"command": "ls"}'
        tc.id = "call_abc"
        mock_response = self._mock_response([tc])
        mock_completion.return_value = mock_response
        mock_cost.return_value = 0.001

        model = LitellmModel(model_name="gpt-4")
        actions = model._parse_actions(mock_response)
        assert actions == [{"command": "ls", "tool_call_id": "call_abc"}]

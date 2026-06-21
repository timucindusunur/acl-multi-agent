"""
Tests for adapters.py: MockAdapter personalities, AdapterFactory fallback logic.
"""

import pytest

from adapters import MockAdapter, AdapterFactory


# ---------------------------------------------------------------------------
# MockAdapter
# ---------------------------------------------------------------------------


class TestMockAdapter:
    @pytest.mark.parametrize("personality", ["gemini", "opus", "kimi", "glm"])
    def test_chat_returns_completed_status(self, personality):
        adapter = MockAdapter(personality)
        result = adapter.chat(messages=[{"role": "user", "content": "hello"}])

        assert result["status"] == "completed"
        assert result["error"] is None
        assert len(result["content"]) >= 1
        assert result["content"][0]["type"] == "text"

    @pytest.mark.parametrize("personality", ["gemini", "opus", "kimi", "glm"])
    def test_chat_output_contains_provider_prefix(self, personality):
        adapter = MockAdapter(personality)
        result = adapter.chat(messages=[{"role": "user", "content": "hello"}])
        text = result["content"][0]["text"]

        # Each personality template includes a provider-specific prefix.
        assert "Flash" in text or "Opus" in text or "Kimi" in text or "GLM" in text

    def test_chat_increments_call_count(self):
        adapter = MockAdapter("kimi")
        adapter.chat(messages=[{"role": "user", "content": "a"}])
        adapter.chat(messages=[{"role": "user", "content": "b"}])

        assert adapter._call_count == 2

    def test_chat_multiple_calls_include_context_note(self):
        adapter = MockAdapter("kimi")
        adapter.chat(messages=[{"role": "user", "content": "first"}])
        result = adapter.chat(messages=[{"role": "user", "content": "second"}])

        assert "#2 contribution" in result["content"][0]["text"]

    def test_chat_usage_has_token_estimates(self):
        adapter = MockAdapter("gemini")
        result = adapter.chat(
            messages=[{"role": "user", "content": "x" * 1000}],
            max_tokens=500,
        )

        usage = result["usage"]
        assert "input_tokens" in usage
        assert "output_tokens" in usage
        assert usage["total_cost_usd"] == 0.0  # mock is free

    def test_is_available_always_true(self):
        assert MockAdapter("kimi").is_available() is True

    def test_chat_empty_messages_returns_content(self):
        """Edge case: empty message list should not crash."""
        adapter = MockAdapter("kimi")
        result = adapter.chat(messages=[])

        assert result["status"] == "completed"
        assert result["content"][0]["text"]

    def test_unknown_personality_falls_back_to_kimi(self):
        adapter = MockAdapter("nonexistent_provider")
        result = adapter.chat(messages=[{"role": "user", "content": "hi"}])

        # Kimi prefix should appear since it's the fallback.
        assert "Kimi" in result["content"][0]["text"]


# ---------------------------------------------------------------------------
# AdapterFactory
# ---------------------------------------------------------------------------


class TestAdapterFactory:
    def test_force_mock_returns_mock_adapter(self):
        adapter = AdapterFactory.create("gemini", force_mock=True)
        assert isinstance(adapter, MockAdapter)

    def test_list_providers(self):
        providers = AdapterFactory.list_providers()
        assert "gemini" in providers
        assert "opus" in providers
        assert "kimi" in providers
        assert "glm" in providers

    def test_unknown_provider_raises_without_force_mock(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            AdapterFactory.create("nonexistent", force_mock=False)

    def test_unknown_provider_with_force_mock_returns_mock(self):
        adapter = AdapterFactory.create("nonexistent", force_mock=True)
        assert isinstance(adapter, MockAdapter)

    def test_mock_adapter_chat_usage_is_free(self):
        """Mock adapter never tracks cost on the instance — it returns 0 in usage."""
        adapter = MockAdapter("gemini")
        result = adapter.chat(messages=[{"role": "user", "content": "test"}])

        assert result["usage"]["total_cost_usd"] == 0.0
        assert result["usage"]["input_tokens"] >= 0
        assert result["usage"]["output_tokens"] >= 0

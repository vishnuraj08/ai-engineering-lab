# =============================================================================
# tests/test_generator.py — Tests for Generator (with mocked LLM clients)
# =============================================================================
# Run with:  pytest tests/test_generator.py -v
#
# KEY CONCEPT — Mocking:
#   We do NOT make real API/LLM calls in tests. Real calls cost money or need
#   a running Ollama server, are slow, and can fail due to network issues —
#   all bad for tests. We test YOUR code (error handling, prompt building,
#   guards) — not Anthropic's servers or Ollama.
#
# KEY CONCEPT — Mock at the seam you own:
#   An earlier version of this file patched "components.generator.Anthropic",
#   which only works if generator.py does `from anthropic import Anthropic`
#   at module level. After the multi-provider refactor (anthropic + ollama),
#   that import moved inside _init_anthropic() — so the patch target no
#   longer exists and every test broke.
#
#   LESSON: patching internals couples tests to import style. The stable seam
#   is the OBJECT ATTRIBUTE the code actually calls: `generator.client`.
#   So now we build a Generator (forced into the offline-safe ollama path —
#   constructing its client makes no network call), then REPLACE .client with
#   a MagicMock. Tests survive refactors as long as the client interface holds.
# =============================================================================

from unittest.mock import MagicMock, patch

import anthropic
import pytest

from components.generator import Generator


# ---------------------------------------------------------------------------
# Helpers — build mocked generators for each provider path
# ---------------------------------------------------------------------------

def make_fake_openai_response(text="This is the answer."):
    """Mimic the OpenAI-style response Ollama returns:
    response.choices[0].message.content
    """
    mock_message = MagicMock()
    mock_message.content = text
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    return mock_response


def make_fake_anthropic_response(text="This is the answer."):
    """Mimic anthropic.types.Message: response.content[0].text + usage."""
    mock_content_block = MagicMock()
    mock_content_block.text = text
    mock_usage = MagicMock()
    mock_usage.input_tokens = 100
    mock_usage.output_tokens = 50
    mock_response = MagicMock()
    mock_response.content = [mock_content_block]
    mock_response.usage = mock_usage
    return mock_response


def make_ollama_generator():
    """A Generator on the ollama path with a mocked client.

    We patch the module-level LLM_PROVIDER so the test is independent of
    whatever config.py currently says — tests must not change behavior when
    someone flips the config default.
    """
    with patch("components.generator.LLM_PROVIDER", "ollama"):
        gen = Generator()          # OpenAI(base_url=localhost) — no network call
    gen.provider = "ollama"        # generate() branches on the instance attr
    gen.client = MagicMock()
    return gen


def make_anthropic_generator():
    """A Generator on the anthropic path WITHOUT a real Anthropic client.

    We build via the ollama path (safe offline: no API key needed), then flip
    the instance into anthropic mode with a mocked client. This exercises
    _generate_anthropic()'s error handling without any real credentials.
    """
    gen = make_ollama_generator()
    gen.provider = "anthropic"
    gen._anthropic = anthropic     # real module — supplies the exception types
    gen.client = MagicMock()
    return gen


# ---------------------------------------------------------------------------
# Tests: generate() via the ollama (OpenAI-compatible) path
# ---------------------------------------------------------------------------

class TestGeneratorGenerate:
    """Tests for the generate() method."""

    def test_returns_string(self):
        """generate() should always return a string."""
        gen = make_ollama_generator()
        gen.client.chat.completions.create.return_value = make_fake_openai_response("Answer here.")
        result = gen.generate("What is Python?", "Python is a language.")
        assert isinstance(result, str)

    def test_returns_correct_answer(self):
        """The text from the LLM response should be returned unchanged."""
        expected = "Python was created by Guido van Rossum."
        gen = make_ollama_generator()
        gen.client.chat.completions.create.return_value = make_fake_openai_response(expected)
        result = gen.generate("Who created Python?", "Context about Python.")
        assert result == expected

    def test_empty_query_returns_error_message(self):
        """
        An empty query string should be caught BEFORE hitting the LLM.
        No call should be made — we assert create() was never called.
        """
        gen = make_ollama_generator()
        result = gen.generate("", "Some context.")
        assert "non-empty" in result.lower() or "please" in result.lower()
        gen.client.chat.completions.create.assert_not_called()

    def test_whitespace_only_query_rejected(self):
        """A query that is only spaces/tabs should also be rejected."""
        gen = make_ollama_generator()
        result = gen.generate("   ", "Some context.")
        gen.client.chat.completions.create.assert_not_called()
        assert isinstance(result, str)

    def test_ollama_connection_error_handled(self):
        """
        If the Ollama server is down, the user should get a readable hint
        ('run ollama serve'), not a traceback.
        """
        gen = make_ollama_generator()
        gen.client.chat.completions.create.side_effect = Exception("Connection refused")
        result = gen.generate("What is Python?", "Context.")
        assert "ollama" in result.lower()
        assert isinstance(result, str)   # must not raise

    def test_authentication_error_handled(self):
        """A bad Anthropic API key should return a readable error string."""
        gen = make_anthropic_generator()
        gen.client.messages.create.side_effect = anthropic.AuthenticationError(
            message="Invalid API key",
            response=MagicMock(status_code=401),
            body={},
        )
        result = gen.generate("What is Python?", "Context.")
        assert "api key" in result.lower() or "error" in result.lower()
        assert isinstance(result, str)   # must not raise

    def test_rate_limit_error_handled(self):
        """Rate limit errors should return a friendly string."""
        gen = make_anthropic_generator()
        gen.client.messages.create.side_effect = anthropic.RateLimitError(
            message="Rate limit exceeded",
            response=MagicMock(status_code=429),
            body={},
        )
        result = gen.generate("What is Python?", "Context.")
        assert "rate limit" in result.lower() or "error" in result.lower()

    def test_empty_content_response_handled(self):
        """
        If the API returns an empty content list (rare but possible),
        we should get a readable message, not an IndexError.
        """
        gen = make_anthropic_generator()
        mock_response = MagicMock()
        mock_response.content = []   # empty content list
        gen.client.messages.create.return_value = mock_response
        result = gen.generate("What is Python?", "Context.")
        assert isinstance(result, str)
        assert result != ""   # should return some message, not empty string


# ---------------------------------------------------------------------------
# Tests: _build_prompt() — provider-agnostic
# ---------------------------------------------------------------------------

class TestBuildPrompt:
    """Tests for the _build_prompt() helper."""

    def test_prompt_contains_question(self):
        """The built prompt should include the question."""
        gen = make_ollama_generator()
        prompt = gen._build_prompt("What is Python?", "Python is a language.")
        assert "What is Python?" in prompt

    def test_prompt_contains_context(self):
        """The built prompt should include the context."""
        gen = make_ollama_generator()
        context = "Python was created in 1991."
        prompt = gen._build_prompt("When was Python created?", context)
        assert context in prompt

"""Tests for the ChatClient abstraction with a stubbed groq.Groq."""

from __future__ import annotations

import os
from typing import Any
from unittest.mock import MagicMock

import groq
import pytest

from clineval import llm


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = MagicMock(content=content)


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self.choices = [_FakeChoice(content)]


class _FakeGroq:
    """Captures kwargs each call and returns the next scripted result."""

    def __init__(self, scripted: list[Any]) -> None:
        self.scripted = list(scripted)
        self.calls: list[dict] = []
        self.chat = MagicMock()
        self.chat.completions = MagicMock()
        self.chat.completions.create = self._create

    def _create(self, **kwargs: Any) -> _FakeResponse:
        self.calls.append(kwargs)
        item = self.scripted.pop(0)
        if isinstance(item, BaseException):
            raise item
        return _FakeResponse(item)


def _patch_groq(monkeypatch: pytest.MonkeyPatch, fake: _FakeGroq) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(llm, "groq", groq)
    monkeypatch.setattr(groq, "Groq", lambda **_: fake)
    # speed up retry sleeps
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)


def _rate_limit() -> groq.RateLimitError:
    return groq.RateLimitError("rate limit", response=MagicMock(), body=None)


def _bad_request() -> groq.BadRequestError:
    return groq.BadRequestError("bad", response=MagicMock(), body=None)


def test_json_mode_passes_response_format(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeGroq(['{"ok": true}'])
    _patch_groq(monkeypatch, fake)

    client = llm.GroqClient(model="m")
    out = client.complete(
        [{"role": "user", "content": "hi"}], json_mode=True, temperature=0.1
    )
    assert out == '{"ok": true}'
    assert fake.calls[0]["response_format"] == {"type": "json_object"}
    assert fake.calls[0]["model"] == "m"
    assert fake.calls[0]["temperature"] == 0.1


def test_no_json_mode_omits_response_format(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeGroq(["hello"])
    _patch_groq(monkeypatch, fake)

    client = llm.GroqClient(model="m")
    client.complete([{"role": "user", "content": "hi"}])
    assert "response_format" not in fake.calls[0]


def test_retries_on_rate_limit_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeGroq([_rate_limit(), _rate_limit(), "done"])
    _patch_groq(monkeypatch, fake)

    client = llm.GroqClient(model="m")
    assert client.complete([{"role": "user", "content": "x"}]) == "done"
    assert len(fake.calls) == 3


def test_does_not_retry_on_bad_request(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeGroq([_bad_request()])
    _patch_groq(monkeypatch, fake)

    client = llm.GroqClient(model="m")
    with pytest.raises(groq.BadRequestError):
        client.complete([{"role": "user", "content": "x"}])
    assert len(fake.calls) == 1


def test_raises_after_max_transport_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeGroq([_rate_limit()] * llm.DEFAULT_MAX_TRANSPORT_RETRIES)
    _patch_groq(monkeypatch, fake)

    client = llm.GroqClient(model="m")
    with pytest.raises(groq.RateLimitError):
        client.complete([{"role": "user", "content": "x"}])
    assert len(fake.calls) == llm.DEFAULT_MAX_TRANSPORT_RETRIES


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        llm.GroqClient()


def test_make_client_unknown_provider_raises() -> None:
    with pytest.raises(ValueError):
        llm.make_client(provider="unknown")


@pytest.mark.integration
def test_real_groq_smoke() -> None:
    if not os.environ.get("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY not set")
    client = llm.make_client()
    out = client.complete(
        [{"role": "user", "content": "Reply with the single word: ok"}],
        temperature=0.0,
    )
    assert isinstance(out, str) and out.strip()

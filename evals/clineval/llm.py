"""Provider-agnostic chat client.

Phase 1 only uses Groq (Llama 3.3 70B), but routes calls through a
``ChatClient`` protocol so OpenAI/Anthropic providers can be added later
without touching the synth/judge code.

Retries here cover transient transport failures (rate limit, timeout,
connection drop). Schema-validation retries belong to the caller — they
need to feed the validation error back into the next prompt.
"""

from __future__ import annotations

import os
import time
from typing import Protocol, TypedDict

import dotenv
import groq
import httpx  # transitive dependency of groq; used to bound transport timeouts

dotenv.load_dotenv(override=True)

DEFAULT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_TIMEOUT = 30.0
# Backoff per transport retry, in seconds. The free Groq tier enforces a
# 60s rolling tokens-per-minute window; shorter waits just re-hit the limit.
_BACKOFF = (8.0, 16.0, 32.0)
DEFAULT_MAX_TRANSPORT_RETRIES = len(_BACKOFF) + 1  # 4 attempts total

_RETRYABLE = (groq.RateLimitError, groq.APIConnectionError, groq.APITimeoutError)


class Message(TypedDict):
    role: str
    content: str


class ChatClient(Protocol):
    model: str

    def complete(
        self,
        messages: list[Message],
        *,
        json_mode: bool = False,
        temperature: float = 0.7,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> str: ...


class GroqClient:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Put it in evals/../.env or export it."
            )
        self.model = model
        self._timeout = timeout
        # Bound EVERY transport phase — connect, read, write, and pool
        # acquisition. A single float only set the read timeout reliably; an
        # exhausted/stalled connection pool could otherwise block a worker
        # thread forever (the freeze we hit). With this, a stall surfaces as
        # groq.APITimeoutError, which our retry loop handles. ``max_retries=0``
        # disables the SDK's own retries so they don't compound ours.
        self._client = groq.Groq(
            api_key=key,
            timeout=httpx.Timeout(timeout, connect=min(10.0, timeout)),
            max_retries=0,
        )

    def complete(
        self,
        messages: list[Message],
        *,
        json_mode: bool = False,
        temperature: float = 0.7,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> str:
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "timeout": timeout,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(DEFAULT_MAX_TRANSPORT_RETRIES):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content
                if content is None:
                    raise RuntimeError("Groq returned empty content")
                return content
            except _RETRYABLE as e:
                last_err = e
                if attempt == DEFAULT_MAX_TRANSPORT_RETRIES - 1:
                    raise
                time.sleep(_BACKOFF[attempt])
        assert last_err is not None
        raise last_err


def make_client(provider: str = "groq", model: str = DEFAULT_MODEL) -> ChatClient:
    if provider == "groq":
        return GroqClient(model=model)
    raise ValueError(f"Unknown provider: {provider!r}")

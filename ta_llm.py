"""
Model gateways for the AI Trading Desk (ta_desk.py): Claude, or Google Gemini
on its free tier.

The provider is AGENTS_PROVIDER (claude or gemini); unset, it is whichever key
is configured, Claude first. `make_gateway()` returns the gateway; both expose
`text()` and `structured()`, so the desk does not know which one it talks to.

Claude (`ClaudeGateway`) owns the request shape so the agents only supply prompts:

* One model for every role (AGENTS_MODEL, default claude-opus-5-5); depth is
  set per role with `output_config.effort` instead of switching models.
* Up to three cache breakpoints: the desk charter (identical for every call),
  the case file (identical for every agent in a run) and, after the analysts,
  their reports. A run pays full price for that material once and cache-read
  prices for the other calls.
* Structured roles (Research Manager, Trader, Portfolio Manager, analysts)
  use `output_config.format` JSON schemas; the reply is parsed and checked
  before anyone reads it.
* Refusals: server-side `fallbacks: "default"` where the model supports it,
  and `stop_reason == "refusal"` is checked before content is read.
* Token usage and cost are accumulated per run for the budget guard.

The base URL is fixed to the public API unless AGENTS_ANTHROPIC_BASE_URL is
set, so an ANTHROPIC_BASE_URL exported for some other tool in the shell is
never picked up by accident.

Gemini (`GeminiGateway`, google-genai SDK, `models.generate_content`): JSON
schemas through `response_json_schema`, effort mapped to `thinking_level`,
Gemini's automatic (implicit) prompt caching, and pacing for the free tier:
calls are spaced to AGENTS_GEMINI_RPM requests a minute and a 429 is retried
with backoff. Free-tier usage costs nothing; set AGENTS_GEMINI_PRICE_IN/OUT
(USD per million tokens) to track spend on a paid key.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass

import paths  # noqa: F401  (loads .env before the keys below are read)
from logger import get_logger

log = get_logger("ta_llm")

DEFAULT_MODEL = "claude-opus-5-5"
GEMINI_DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_BASE_URL = "https://api.anthropic.com"
PROVIDERS = ("claude", "gemini")

# USD per million tokens: input, output, cache read, cache write (5-minute TTL).
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-opus-5": (5.00, 25.00, 0.50, 6.25),
    "claude-sonnet-5-5": (2.00, 10.00, 0.20, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-fable-5-1": (10.00, 50.00, 0.25, 12.50),
}
# Models with server-side refusal fallback ("default" routing by category).
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
EFFORTS = ("low", "medium", "high", "xhigh", "max")


class LLMError(RuntimeError):
    """The model call failed; the message is safe to show to the operator."""


class LLMNotConfigured(LLMError):
    pass


class LLMRefused(LLMError):
    pass


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: "Usage") -> None:
        for field in ("calls", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"):
            setattr(self, field, getattr(self, field) + getattr(other, field))
        self.cost_usd = round(self.cost_usd + other.cost_usd, 6)

    def to_dict(self) -> dict:
        return asdict(self)


def _claude_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def _gemini_key() -> str:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""


def provider() -> str:
    chosen = os.environ.get("AGENTS_PROVIDER", "").strip().lower()
    if chosen in PROVIDERS:
        return chosen
    if not _claude_key() and _gemini_key():
        return "gemini"
    return "claude"


def configured_model() -> str:
    """AGENTS_MODEL if it names a model of the active provider, else that provider's default."""
    wanted = os.environ.get("AGENTS_MODEL", "").strip()
    if provider() == "gemini":
        return wanted if wanted.startswith("gemini") else GEMINI_DEFAULT_MODEL
    return wanted if wanted.startswith("claude") else DEFAULT_MODEL


def is_configured() -> bool:
    return _gemini_key() != "" if provider() == "gemini" else _claude_key()


def setup_hint() -> str:
    return ("The AI Trading Desk needs a model key in .env: GEMINI_API_KEY (free tier, aistudio.google.com) "
            "or ANTHROPIC_API_KEY. Restart the console after adding it.")


def make_gateway():
    return GeminiGateway() if provider() == "gemini" else ClaudeGateway()


def usage_from_response(model: str, usage) -> Usage:
    def n(name):
        value = getattr(usage, name, 0) if usage is not None else 0
        return int(value or 0)

    u = Usage(calls=1, input_tokens=n("input_tokens"), output_tokens=n("output_tokens"),
              cache_read_tokens=n("cache_read_input_tokens"), cache_write_tokens=n("cache_creation_input_tokens"))
    p_in, p_out, p_read, p_write = PRICES.get(model, PRICES[DEFAULT_MODEL])
    u.cost_usd = round((u.input_tokens * p_in + u.output_tokens * p_out
                        + u.cache_read_tokens * p_read + u.cache_write_tokens * p_write) / 1_000_000, 6)
    return u


class _Gateway:
    """Shared reply handling; subclasses implement `_call(role, **kwargs) -> (text, Usage)`."""

    def _call(self, role: str, **kwargs) -> tuple[str, Usage]:  # pragma: no cover - abstract
        raise NotImplementedError

    def text(self, role: str, *, system: str, context: str | list[str], instruction: str,
             effort: str = "low") -> tuple[str, Usage]:
        return self._call(role, system=system, context=context, instruction=instruction, effort=effort)

    def structured(self, role: str, *, system: str, context: str | list[str], instruction: str, schema: dict,
                   effort: str = "medium") -> tuple[dict, Usage]:
        text, usage = self._call(role, system=system, context=context, instruction=instruction,
                                 effort=effort, schema=schema)
        try:
            data = json.loads(text)
        except ValueError as e:
            raise LLMError(f"{role}: reply was not valid JSON") from e
        missing = [k for k in schema.get("required", []) if not isinstance(data, dict) or k not in data]
        if not isinstance(data, dict) or missing:
            raise LLMError(f"{role}: reply is missing {', '.join(missing) or 'fields'}")
        return data, usage


class ClaudeGateway(_Gateway):
    """Thin, testable wrapper around the Anthropic SDK for desk agents."""

    def __init__(self, client=None, model: str | None = None, max_tokens: int = 16000):
        self.model = model or configured_model()
        self.max_tokens = max_tokens
        self._client = client
        self._lock = threading.Lock()

    @property
    def client(self):
        with self._lock:
            if self._client is None:
                if not _claude_key():
                    raise LLMNotConfigured("Set ANTHROPIC_API_KEY in .env to use Claude for the AI Trading Desk.")
                import anthropic
                self._client = anthropic.Anthropic(
                    base_url=os.environ.get("AGENTS_ANTHROPIC_BASE_URL") or DEFAULT_BASE_URL,
                    max_retries=3, timeout=300.0)
            return self._client

    # ── requests ─────────────────────────────────────────
    def _request(self, *, system: str, context: str | list[str], instruction: str, effort: str,
                 schema: dict | None = None) -> dict:
        if effort not in EFFORTS:
            raise ValueError(f"unknown effort {effort!r}")
        output_config = {"effort": effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        request = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [
                *({"type": "text", "text": block, "cache_control": {"type": "ephemeral"}}
                  for block in ([context] if isinstance(context, str) else context)),
                {"type": "text", "text": instruction},
            ]}],
            "output_config": output_config,
        }
        if self.model in _FALLBACK_MODELS:
            request["betas"] = [_FALLBACK_BETA]
            request["fallbacks"] = "default"
        return request

    def _send(self, request: dict):
        import anthropic
        try:
            if "betas" in request:
                return self.client.beta.messages.create(**request)
            return self.client.messages.create(**request)
        except LLMError:
            raise
        except anthropic.AuthenticationError as e:
            raise LLMNotConfigured("The Anthropic API key was rejected; check ANTHROPIC_API_KEY.") from e
        except anthropic.PermissionDeniedError as e:
            raise LLMError(f"The API key cannot use {self.model}.") from e
        except anthropic.NotFoundError as e:
            raise LLMError(f"Model {self.model} was not found; check AGENTS_MODEL.") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Anthropic rate limit reached; try again in a minute.") from e
        except anthropic.BadRequestError as e:
            raise LLMError(f"Anthropic rejected the request: {getattr(e, 'message', e)}") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Anthropic API error {e.status_code}; try again later.") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the Anthropic API.") from e

    def _call(self, role: str, **kwargs) -> tuple[str, Usage]:
        response = self._send(self._request(**kwargs))
        usage = usage_from_response(self.model, getattr(response, "usage", None))
        stop = getattr(response, "stop_reason", None)
        if stop == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details is not None else None
            raise LLMRefused(f"{role}: the model declined this request"
                             + (f" ({category})" if category else ""))
        if stop == "max_tokens":
            raise LLMError(f"{role}: the reply was cut off at the token limit")
        text = "".join(block.text for block in getattr(response, "content", []) or []
                       if getattr(block, "type", None) == "text").strip()
        if not text:
            raise LLMError(f"{role}: the model returned no text")
        return text, usage


# ═══════════════════════════════════════════════════════════
# Google Gemini (free tier)
# ═══════════════════════════════════════════════════════════

_THINKING_LEVEL = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}
_BLOCKED = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}


class _Pacer:
    """Process-wide spacing of request starts, to stay under a requests-per-minute quota."""

    def __init__(self):
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self, interval: float, sleep) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + interval
        if start > now:
            sleep(start - now)


_gemini_pacer = _Pacer()


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


class GeminiGateway(_Gateway):
    """The desk on Google Gemini through the google-genai SDK."""

    MAX_ATTEMPTS = 4

    def __init__(self, client=None, model: str | None = None, max_tokens: int = 16000, sleep=time.sleep,
                 pacer: _Pacer | None = None):
        self.model = model or (configured_model() if provider() == "gemini" else GEMINI_DEFAULT_MODEL)
        self.max_tokens = max_tokens
        self._client = client
        self._lock = threading.Lock()
        self._sleep = sleep
        self._pacer = pacer or _gemini_pacer
        rpm = max(1.0, _env_float("AGENTS_GEMINI_RPM", 8))
        self._interval = 60.0 / rpm
        self._price_in = _env_float("AGENTS_GEMINI_PRICE_IN", 0.0)
        self._price_out = _env_float("AGENTS_GEMINI_PRICE_OUT", 0.0)

    @property
    def client(self):
        with self._lock:
            if self._client is None:
                key = _gemini_key()
                if not key:
                    raise LLMNotConfigured("Set GEMINI_API_KEY in .env to use Gemini for the AI Trading Desk.")
                from google import genai
                from google.genai import types
                # Retries are done here (with the pacer), not inside the SDK.
                self._client = genai.Client(api_key=key, http_options=types.HttpOptions(
                    timeout=180_000, retry_options=types.HttpRetryOptions(attempts=1)))
            return self._client

    def _config(self, system: str, effort: str, schema: dict | None):
        from google.genai import types
        if effort not in EFFORTS:
            raise ValueError(f"unknown effort {effort!r}")
        extra = {"response_mime_type": "application/json", "response_json_schema": schema} if schema else {}
        return types.GenerateContentConfig(
            system_instruction=system, max_output_tokens=self.max_tokens,
            thinking_config=types.ThinkingConfig(thinking_level=_THINKING_LEVEL[effort]), **extra)

    def _generate(self, contents, config):
        from google.genai import errors
        client = self.client
        for attempt in range(self.MAX_ATTEMPTS):
            self._pacer.wait(self._interval, self._sleep)
            try:
                return client.models.generate_content(model=self.model, contents=contents, config=config)
            except errors.ClientError as e:
                code = getattr(e, "code", None)
                if code == 429 and attempt + 1 < self.MAX_ATTEMPTS:
                    self._sleep(min(60.0, 15.0 * 2 ** attempt))
                    continue
                if code in (401, 403):
                    raise LLMNotConfigured("The Gemini API key was rejected; check GEMINI_API_KEY.") from e
                if code == 404:
                    raise LLMError(f"Model {self.model} is not available to this key; set AGENTS_MODEL.") from e
                if code == 429:
                    raise LLMError("Gemini free-tier quota reached; try again in a few minutes, or tomorrow if "
                                   "the daily quota is used up.") from e
                raise LLMError(f"Gemini rejected the request ({code}).") from e
            except errors.ServerError as e:
                if attempt + 1 < self.MAX_ATTEMPTS:
                    self._sleep(5.0 * (attempt + 1))
                    continue
                raise LLMError(f"Gemini server error ({getattr(e, 'code', '?')}); try again later.") from e
            except errors.APIError as e:
                raise LLMError(f"Gemini API error ({getattr(e, 'code', '?')}).") from e
            except OSError as e:
                raise LLMError("Could not reach the Gemini API.") from e
        raise LLMError("Gemini did not answer.")  # pragma: no cover - loop always returns or raises

    def _usage(self, meta) -> Usage:
        def n(name):
            return int(getattr(meta, name, 0) or 0) if meta is not None else 0
        cached = n("cached_content_token_count")
        u = Usage(calls=1, input_tokens=max(0, n("prompt_token_count") - cached),
                  output_tokens=n("candidates_token_count") + n("thoughts_token_count"), cache_read_tokens=cached)
        u.cost_usd = round(((u.input_tokens + cached) * self._price_in + u.output_tokens * self._price_out)
                           / 1_000_000, 6)
        return u

    def _call(self, role: str, *, system: str, context, instruction: str, effort: str,
              schema: dict | None = None) -> tuple[str, Usage]:
        contents = [*([context] if isinstance(context, str) else context), instruction]
        response = self._generate(contents, self._config(system, effort, schema))
        usage = self._usage(getattr(response, "usage_metadata", None))
        feedback = getattr(response, "prompt_feedback", None)
        if feedback is not None and getattr(feedback, "block_reason", None):
            raise LLMRefused(f"{role}: Gemini blocked the request ({feedback.block_reason})")
        candidates = getattr(response, "candidates", None) or []
        reason = getattr(candidates[0], "finish_reason", None) if candidates else None
        reason = getattr(reason, "name", str(reason or ""))
        if reason in _BLOCKED:
            raise LLMRefused(f"{role}: Gemini declined to answer ({reason.lower()})")
        if reason == "MAX_TOKENS":
            raise LLMError(f"{role}: the reply was cut off at the token limit")
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise LLMError(f"{role}: the model returned no text")
        return text, usage

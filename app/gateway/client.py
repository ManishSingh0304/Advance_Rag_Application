import logfire
from groq import Groq
from portkey_ai import Portkey, createHeaders, PORTKEY_GATEWAY_URL
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from app.config import settings


# Production gateway config:
#   - Fallback: primary @rag/<GROQ_MODEL> → @brag/<GROQ_FALLBACK_MODEL> on failure
#   - Cache: simple mode
#   - Retry: 2 attempts on rate limit / server error before triggering the fallback target
GATEWAY_CONFIG = {
    "strategy": {"mode": "fallback"},
    "cache": {"mode": "simple"},
    "retry": {
        "attempts": 2,
        "on_status_codes": [429, 503],
    },
    "targets": [
        {"override_params": {"model": f"@{settings.GROQ_SLUG}/{settings.GROQ_MODEL}"}},
        {"override_params": {"model": f"@{settings.GROQ_SLUG_2}/{settings.GROQ_FALLBACK_MODEL}"}},
    ],
}


class _ResilientCompletions:
    """Routes chat completions through Portkey, falling back to direct Groq if Portkey is unavailable or returns 401."""

    def __init__(self, portkey: Portkey | None):
        self._portkey = portkey
        self._groq = Groq(api_key=settings.GROQ_API_KEY) if settings.GROQ_API_KEY else None
        self._groq_fallback = (
            Groq(api_key=settings.GROQ_FALLBACK_API_KEY)
            if settings.GROQ_FALLBACK_API_KEY
            else self._groq
        )

    def create(self, **kwargs):
        if self._portkey and settings.PORTKEY_API_KEY:
            try:
                return self._portkey.chat.completions.create(**kwargs)
            except Exception as exc:
                logfire.warning(f"Portkey gateway call failed ({exc}); falling back to direct Groq.")

        if self._groq is None:
            raise RuntimeError("Neither a valid PORTKEY_API_KEY nor GROQ_API_KEY is configured.")

        try:
            return self._groq.chat.completions.create(model=settings.GROQ_MODEL, **kwargs)
        except Exception as primary_exc:
            logfire.warning(f"Primary Groq model failed ({primary_exc}); trying fallback model.")
            client = self._groq_fallback or self._groq
            return client.chat.completions.create(model=settings.GROQ_FALLBACK_MODEL, **kwargs)


class _ResilientChat:
    def __init__(self, portkey: Portkey | None):
        self.completions = _ResilientCompletions(portkey)


class ResilientGatewayClient:
    """Drop-in replacement for Portkey client with automatic direct-Groq fallback."""

    def __init__(self):
        self._portkey = (
            Portkey(api_key=settings.PORTKEY_API_KEY, config=GATEWAY_CONFIG)
            if settings.PORTKEY_API_KEY
            else None
        )
        self.chat = _ResilientChat(self._portkey)


class _ResilientLangChainLLM:
    """LangChain-compatible .invoke() wrapper that tries Portkey and falls back to ChatGroq."""

    def __init__(self, primary_portkey: ChatOpenAI | None, fallback_groq: ChatGroq):
        self._primary = primary_portkey
        self._fallback = fallback_groq

    def invoke(self, input_data, **kwargs):
        if self._primary is not None:
            try:
                return self._primary.invoke(input_data, **kwargs)
            except Exception as exc:
                logfire.warning(f"Portkey LangChain call failed ({exc}); falling back to direct ChatGroq.")
        return self._fallback.invoke(input_data, **kwargs)


portkey_client = ResilientGatewayClient()


def get_langchain_llm(feature: str = "rag") -> _ResilientLangChainLLM:
    """
    Returns a resilient LLM (.invoke() compatible) routed via Portkey when available,
    with automatic fallback to direct ChatGroq if Portkey auth/routing fails.
    """
    primary_portkey = None
    if settings.PORTKEY_API_KEY:
        primary_portkey = ChatOpenAI(
            api_key=settings.PORTKEY_API_KEY,
            base_url=PORTKEY_GATEWAY_URL,
            model=f"@{settings.GROQ_SLUG}/{settings.GROQ_MODEL}",
            temperature=0,
            default_headers=createHeaders(
                api_key=settings.PORTKEY_API_KEY,
                config=GATEWAY_CONFIG,
                metadata={
                    "feature": feature,
                    "_user": "rag-system",
                    "environment": "production",
                },
            ),
        )

    fallback_groq = ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model=settings.GROQ_MODEL,
        temperature=0,
    )
    return _ResilientLangChainLLM(primary_portkey, fallback_groq)


def extract_cache_status(response) -> str:
    """
    Pull x-portkey-cache-status from the Portkey native client response headers.
    Tries multiple attribute paths defensively — returns 'MISS' if not found.
    """
    for attr in ("_raw_response", "_response", "_http_response"):
        raw = getattr(response, attr, None)
        if raw is not None:
            status = getattr(raw, "headers", {}).get("x-portkey-cache-status", "")
            if status:
                return status.upper()
    return "MISS"

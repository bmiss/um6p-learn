"""Central configuration: project paths and environment variables."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE = Path(__file__).resolve().parents[1]
load_dotenv(BASE / ".env")


def _load_streamlit_secrets():
    """On Streamlit Community Cloud, keys are set in the app's Secrets
    settings rather than in .env: copy top-level string values into the
    environment (existing environment variables win)."""
    try:
        import streamlit as st
        secrets = dict(st.secrets)
    except Exception:  # no secrets.toml locally, or Streamlit unavailable
        return
    for key, value in secrets.items():
        if isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key, str(value))


_load_streamlit_secrets()

COURSE_DIR = BASE / "data" / "courses" / "business_statistics"
INDEX_DIR = BASE / "data" / "indexes"
DATASET_DIR = BASE / "data" / "datasets"
DATABASE_PATH = Path(os.getenv("PROGRESS_DB", BASE / "data" / "progress.db"))

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# Language-model provider. All presets speak the OpenAI chat API, so one
# client serves them all. "groq", "gemini" and "ollama" have free options.
PROVIDERS = {
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY",
               "model": "gpt-4.1-mini"},
    "groq": {"base_url": "https://api.groq.com/openai/v1",
             "key_env": "GROQ_API_KEY", "model": "openai/gpt-oss-120b"},
    "gemini": {"base_url":
               "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "model": "gemini-2.5-flash"},
    "ollama": {"base_url": os.getenv("OLLAMA_BASE_URL",
                                     "http://localhost:11434/v1"),
               "key_env": None, "model": "qwen2.5:7b"},
}
PLACEHOLDER_KEYS = {"", "your_api_key_here"}

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").strip().lower()
if LLM_PROVIDER not in PROVIDERS:
    raise ValueError(f"LLM_PROVIDER must be one of {sorted(PROVIDERS)}, "
                     f"not {LLM_PROVIDER!r}")
_PRESET = PROVIDERS[LLM_PROVIDER]
LLM_BASE_URL = _PRESET["base_url"]
LLM_KEY_ENV = _PRESET["key_env"]
# LLM_MODEL overrides the preset; OPENAI_MODEL kept for older .env files.
LLM_MODEL = (os.getenv("LLM_MODEL")
             or (os.getenv("OPENAI_MODEL") if LLM_PROVIDER == "openai" else None)
             or _PRESET["model"])
OPENAI_MODEL = LLM_MODEL  # backwards-compatible name
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "6"))


def llm_api_key():
    if LLM_KEY_ENV is None:
        return "ollama"  # local server ignores the key
    key = os.getenv(LLM_KEY_ENV, "").strip()
    return None if key in PLACEHOLDER_KEYS else key


def llm_configured() -> bool:
    """True when the provider has a key (not validated until first call)."""
    return llm_api_key() is not None


def llm_setup_hint() -> str:
    if LLM_KEY_ENV is None:
        return (f"start Ollama and run `ollama pull {LLM_MODEL}`")
    return f"set `{LLM_KEY_ENV}` in `.env` for provider {LLM_PROVIDER}"


def openai_client():
    from openai import OpenAI
    # Free tiers rate-limit per minute: retries honour the provider's
    # retry-after header instead of failing at once.
    return OpenAI(api_key=llm_api_key(), base_url=LLM_BASE_URL,
                  max_retries=LLM_MAX_RETRIES)


def langchain_chat_model(temperature=0.2):
    from langchain_openai import ChatOpenAI
    from openai import BadRequestError

    class GuardedChatOpenAI(ChatOpenAI):
        """Retries without tool calls when the provider rejects a call.

        Some open models (e.g. gpt-oss on Groq) answer a "reply in JSON"
        prompt by calling a non-existent tool named "json"; Groq then
        rejects the request with HTTP 400. The retry keeps the tools visible
        but forbids calling them, so the model answers in plain text.
        """
        def bind_tools(self, tools, **kwargs):
            primary = super().bind_tools(tools, **kwargs)
            kwargs.pop("tool_choice", None)
            fallback = super().bind_tools(tools, tool_choice="none", **kwargs)
            return primary.with_fallbacks(
                [fallback], exceptions_to_handle=(BadRequestError,))

    return GuardedChatOpenAI(model=LLM_MODEL, api_key=llm_api_key(),
                             base_url=LLM_BASE_URL, temperature=temperature,
                             max_retries=LLM_MAX_RETRIES)

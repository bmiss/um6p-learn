import importlib

import pytest

import core.config


def reload(monkeypatch, **env):
    for k in ("LLM_PROVIDER", "LLM_MODEL", "OPENAI_MODEL", "OPENAI_API_KEY",
              "GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return importlib.reload(core.config)


@pytest.fixture(autouse=True)
def restore():
    yield
    importlib.reload(core.config)


def test_groq_preset(monkeypatch):
    c = reload(monkeypatch, LLM_PROVIDER="groq", GROQ_API_KEY="gsk_x")
    assert c.llm_configured() and c.LLM_BASE_URL.startswith("https://api.groq")
    model = c.langchain_chat_model()
    assert model.model_name == "openai/gpt-oss-120b"
    assert str(model.openai_api_base).startswith("https://api.groq.com")


def test_placeholder_key_is_not_configured(monkeypatch):
    c = reload(monkeypatch, LLM_PROVIDER="gemini",
               GEMINI_API_KEY="your_api_key_here")
    assert not c.llm_configured() and "GEMINI_API_KEY" in c.llm_setup_hint()


def test_ollama_needs_no_key_and_model_override(monkeypatch):
    c = reload(monkeypatch, LLM_PROVIDER="ollama", LLM_MODEL="llama3.1:8b")
    assert c.llm_configured() and c.LLM_MODEL == "llama3.1:8b"


def test_openai_default_keeps_old_variables(monkeypatch):
    c = reload(monkeypatch, OPENAI_API_KEY="sk-x", OPENAI_MODEL="gpt-x")
    assert c.LLM_PROVIDER == "openai" and c.LLM_MODEL == "gpt-x"
    assert c.LLM_BASE_URL is None


def test_unknown_provider_rejected(monkeypatch):
    with pytest.raises(ValueError):
        reload(monkeypatch, LLM_PROVIDER="foo")


def test_guarded_model_retries_without_tools(monkeypatch):
    c = reload(monkeypatch, LLM_PROVIDER="groq", GROQ_API_KEY="gsk_x")
    from integrations.mit.stats_tools import STATS_TOOLS
    bound = c.langchain_chat_model().bind_tools(STATS_TOOLS)
    assert bound.fallbacks[0].kwargs["tool_choice"] == "none"
    assert c.langchain_chat_model().max_retries == 6

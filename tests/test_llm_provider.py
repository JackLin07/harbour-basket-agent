"""Provider selection for OpenAI vs xAI. No network calls."""

from __future__ import annotations

import pytest

from shopping_agent.config import (
    DEFAULT_OPENAI_MODEL,
    DEFAULT_XAI_JUDGE_MODEL,
    DEFAULT_XAI_MODEL,
    XAI_API_BASE_URL,
    Settings,
)
from shopping_agent.llm.client import (
    UnconfiguredLLMClient,
    anthropic_tools,
    build_client,
    get_provider_endpoint,
    to_anthropic_messages,
    to_openai_messages,
)


def test_openai_defaults():
    settings = Settings(llm_provider="openai", openai_api_key="sk-test")
    endpoint = get_provider_endpoint(settings)
    assert endpoint.provider == "openai"
    assert endpoint.api_key == "sk-test"
    assert endpoint.base_url is None
    assert endpoint.model == DEFAULT_OPENAI_MODEL
    assert endpoint.judge_model == DEFAULT_OPENAI_MODEL
    assert settings.has_llm_credentials is True


def test_openai_without_key_is_unconfigured():
    settings = Settings(llm_provider="openai", openai_api_key=None)
    endpoint = get_provider_endpoint(settings)
    assert endpoint.api_key is None
    assert settings.has_llm_credentials is False


def test_xai_defaults():
    settings = Settings(llm_provider="xai", xai_api_key="xai-test")
    endpoint = get_provider_endpoint(settings)
    assert endpoint.provider == "xai"
    assert endpoint.api_key == "xai-test"
    assert endpoint.base_url == XAI_API_BASE_URL
    assert endpoint.base_url == "https://api.x.ai/v1"
    assert endpoint.model == DEFAULT_XAI_MODEL
    assert endpoint.model == "grok-4.20-non-reasoning"
    assert endpoint.judge_model == DEFAULT_XAI_JUDGE_MODEL
    assert endpoint.judge_model == "grok-4.7"
    assert settings.has_llm_credentials is True


def test_xai_without_key_is_unconfigured():
    settings = Settings(llm_provider="xai", xai_api_key=None)
    endpoint = get_provider_endpoint(settings)
    assert endpoint.api_key is None
    assert endpoint.base_url == "https://api.x.ai/v1"
    assert settings.has_llm_credentials is False


def test_llm_model_and_judge_model_overrides():
    settings = Settings(
        llm_provider="xai",
        xai_api_key="xai-test",
        llm_model="grok-4.3",
        judge_model="grok-4.6",
    )
    endpoint = get_provider_endpoint(settings)
    assert endpoint.model == "grok-4.3"
    assert endpoint.judge_model == "grok-4.6"


def test_eval_judge_model_used_when_judge_model_unset():
    settings = Settings(
        llm_provider="xai",
        xai_api_key="xai-test",
        eval_judge_model="grok-4.5",
    )
    assert get_provider_endpoint(settings).judge_model == "grok-4.5"


def test_provider_name_is_case_insensitive():
    settings = Settings(llm_provider="XAI", xai_api_key="xai-test")
    assert settings.normalized_provider == "xai"
    assert get_provider_endpoint(settings).provider == "xai"


def test_openai_compatible_helper_rejects_other_providers():
    with pytest.raises(ValueError, match="openai, xai"):
        get_provider_endpoint(Settings(llm_provider="anthropic", anthropic_api_key="ak-test"))


def test_env_selects_xai_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "xai")
    monkeypatch.setenv("XAI_API_KEY", "xai-from-env")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    monkeypatch.delenv("EVAL_JUDGE_MODEL", raising=False)
    settings = Settings()
    endpoint = get_provider_endpoint(settings)
    assert endpoint.provider == "xai"
    assert endpoint.api_key == "xai-from-env"
    assert endpoint.base_url == "https://api.x.ai/v1"
    assert endpoint.model == "grok-4.20-non-reasoning"
    assert endpoint.judge_model == "grok-4.7"


def test_env_model_overrides(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "xai")
    monkeypatch.setenv("XAI_API_KEY", "xai-from-env")
    monkeypatch.setenv("LLM_MODEL", "grok-4.3")
    monkeypatch.setenv("JUDGE_MODEL", "grok-4.7")
    settings = Settings()
    endpoint = get_provider_endpoint(settings)
    assert endpoint.model == "grok-4.3"
    assert endpoint.judge_model == "grok-4.7"


def test_build_client_without_key_is_unconfigured():
    client = build_client(Settings(llm_provider="openai", openai_api_key=None))
    assert isinstance(client, UnconfiguredLLMClient)
    with pytest.raises(NotImplementedError):
        client.complete([{"role": "user", "content": "hello"}])


def test_message_translation_round_trip_shape():
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Find avocados."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call-1", "name": "search_products", "arguments": {"query": "avocado"}}],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": '{"ok": true}'},
        {"role": "tool", "tool_call_id": "call-2", "content": '{"ok": true}'},
    ]
    openai_messages = to_openai_messages(messages)
    assert openai_messages[0]["role"] == "system"
    assert openai_messages[2]["tool_calls"][0]["function"]["name"] == "search_products"
    assert openai_messages[2]["tool_calls"][0]["function"]["arguments"] == '{"query": "avocado"}'
    assert openai_messages[3]["role"] == "tool"

    system, anthropic_messages = to_anthropic_messages(messages)
    assert system == "Be brief."
    assert anthropic_messages[0]["role"] == "user"
    tool_uses = [block for block in anthropic_messages[1]["content"] if block["type"] == "tool_use"]
    assert tool_uses[0]["name"] == "search_products"
    assert tool_uses[0]["input"] == {"query": "avocado"}
    # Consecutive tool results must be one user message.
    assert anthropic_messages[2]["role"] == "user"
    assert len(anthropic_messages[2]["content"]) == 2
    assert anthropic_messages[2]["content"][0]["type"] == "tool_result"

    converted = anthropic_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "view_cart",
                    "description": "Show the cart.",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
    )
    assert converted[0]["name"] == "view_cart"
    assert "input_schema" in converted[0]

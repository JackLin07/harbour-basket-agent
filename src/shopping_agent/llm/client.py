"""LLM client wrapper.

The agent loop depends on `LLMClient.complete`. OpenAI and xAI share one
OpenAI-SDK client, because xAI's API is OpenAI-compatible. Azure OpenAI and
Anthropic have their own constructors. Swapping providers is a factory change.

Docs:
- OpenAI tool use: https://developers.openai.com/api/docs/guides/function-calling
- xAI overview: https://docs.x.ai/docs/overview
- Anthropic tool use: https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/overview
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from shopping_agent.config import (
    XAI_API_BASE_URL,
    Settings,
    get_settings,
)


@dataclass(frozen=True)
class ProviderEndpoint:
    """Connection details for an OpenAI-compatible chat API (OpenAI or xAI)."""

    provider: str
    api_key: str | None
    model: str
    base_url: str | None
    judge_model: str


def get_provider_endpoint(settings: Settings | None = None) -> ProviderEndpoint:
    """Return base_url, API key, and model names for an OpenAI-compatible provider.

    Supported providers: ``openai`` (default) and ``xai``. Azure and Anthropic
    use their own client classes.
    """
    settings = settings or get_settings()
    provider = settings.normalized_provider
    if provider == "xai":
        return ProviderEndpoint(
            provider="xai",
            api_key=settings.xai_api_key,
            model=settings.resolved_llm_model(),
            base_url=XAI_API_BASE_URL,
            judge_model=settings.resolved_judge_model(),
        )
    if provider == "openai":
        return ProviderEndpoint(
            provider="openai",
            api_key=settings.openai_api_key,
            model=settings.resolved_llm_model(),
            base_url=None,
            judge_model=settings.resolved_judge_model(),
        )
    raise ValueError(
        f"get_provider_endpoint() only covers OpenAI-compatible providers "
        f"(openai, xai); got {provider!r}. Implement a dedicated client for "
        "Azure OpenAI or Anthropic, or set LLM_PROVIDER to openai or xai."
    )


@dataclass
class ToolCall:
    """A single tool/function call requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    """Normalised result of one model turn."""

    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None
    usage: dict[str, int] = field(default_factory=dict)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


@runtime_checkable
class LLMClient(Protocol):
    """Minimal chat interface the agent loop depends on."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Send a chat-style request and return a normalised response.

        `messages` use a provider-neutral shape:
        ``{"role": "system"|"user"|"assistant"|"tool", "content": "...", "tool_call_id": "..."}``.
        Assistant messages may include ``tool_calls`` as a list of
        ``{"id", "name", "arguments"}``. Each implementation translates that.
        """
        ...


class UnconfiguredLLMClient:
    """Placeholder so the package imports cleanly without a key."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
        temperature: float = 0.2,
    ) -> LLMResponse:
        raise NotImplementedError(
            "No LLM provider is configured. Copy .env.example to .env and add an API key "
            "(OPENAI_API_KEY, XAI_API_KEY, AZURE_OPENAI_*, or ANTHROPIC_API_KEY). "
            "Install the client with: pip install 'harbour-basket-agent[llm]'."
        )


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}
        if isinstance(parsed, dict):
            return parsed
        return {"value": parsed}
    return {"value": raw}


def to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate neutral messages into Chat Completions messages."""
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "tool":
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": message.get("tool_call_id") or "",
                    "content": message.get("content") or "",
                }
            )
            continue
        if role == "assistant" and message.get("tool_calls"):
            converted.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or None,
                    "tool_calls": [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call.get("arguments") or {}),
                            },
                        }
                        for call in message["tool_calls"]
                    ],
                }
            )
            continue
        converted.append({"role": role, "content": message.get("content") or ""})
    return converted


def to_anthropic_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Split neutral messages into an Anthropic system string and message list.

    Consecutive tool results become one user message, which is what the
    Anthropic API requires.
    """
    system_parts: list[str] = []
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            if message.get("content"):
                system_parts.append(str(message["content"]))
            continue
        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.get("tool_call_id") or "",
                "content": message.get("content") or "",
            }
            if (
                converted
                and converted[-1]["role"] == "user"
                and isinstance(converted[-1]["content"], list)
                and converted[-1]["content"]
                and converted[-1]["content"][0].get("type") == "tool_result"
            ):
                converted[-1]["content"].append(block)
            else:
                converted.append({"role": "user", "content": [block]})
            continue
        if role == "assistant":
            content: list[dict[str, Any]] = []
            if message.get("content"):
                content.append({"type": "text", "text": message["content"]})
            for call in message.get("tool_calls") or []:
                content.append(
                    {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["name"],
                        "input": call.get("arguments") or {},
                    }
                )
            converted.append({"role": "assistant", "content": content or ""})
            continue
        converted.append({"role": role, "content": message.get("content") or ""})
    return "\n".join(system_parts), converted


def anthropic_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Convert OpenAI function-tool schemas into Anthropic tool definitions."""
    converted: list[dict[str, Any]] = []
    for tool in tools or []:
        function = tool.get("function", tool)
        parameters = (
            function.get("parameters")
            or function.get("input_schema")
            or {
                "type": "object",
                "properties": {},
            }
        )
        converted.append(
            {
                "name": function["name"],
                "description": function.get("description") or "",
                "input_schema": parameters,
            }
        )
    return converted


class OpenAICompatibleClient:
    """Chat Completions client for OpenAI, xAI (via base_url), and Azure OpenAI."""

    def __init__(self, client: Any, model: str) -> None:
        self._client = client
        self._model = model

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
        temperature: float = 0.2,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": to_openai_messages(messages),
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        response = self._client.chat.completions.create(**payload)
        choice = response.choices[0]
        message = choice.message
        tool_calls: list[ToolCall] = []
        for call in message.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=_parse_arguments(call.function.arguments),
                )
            )
        usage: dict[str, int] = {}
        if getattr(response, "usage", None) is not None:
            usage = {
                "prompt_tokens": int(response.usage.prompt_tokens or 0),
                "completion_tokens": int(response.usage.completion_tokens or 0),
            }
        return LLMResponse(text=message.content, tool_calls=tool_calls, raw=response, usage=usage)


class AnthropicLLMClient:
    """Anthropic Messages API client."""

    def __init__(self, settings: Settings, *, model: str | None = None) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError("pip install 'harbour-basket-agent[llm]' to use the Anthropic client.") from exc
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set.")
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self._model = model or settings.resolved_llm_model()

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
        temperature: float = 0.2,
    ) -> LLMResponse:
        system, converted = to_anthropic_messages(messages)
        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": 1024,
            "messages": converted,
            "temperature": temperature,
        }
        if system:
            payload["system"] = system
        anthropic_tool_list = anthropic_tools(tools)
        if anthropic_tool_list:
            payload["tools"] = anthropic_tool_list
            if tool_choice == "auto":
                payload["tool_choice"] = {"type": "auto"}
            elif isinstance(tool_choice, dict):
                payload["tool_choice"] = tool_choice
        response = self._client.messages.create(**payload)
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                text_parts.append(block.text)
            elif block_type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=_parse_arguments(block.input)))
        usage: dict[str, int] = {}
        if getattr(response, "usage", None) is not None:
            usage = {
                "prompt_tokens": int(getattr(response.usage, "input_tokens", 0) or 0),
                "completion_tokens": int(getattr(response.usage, "output_tokens", 0) or 0),
            }
        text = "\n".join(part for part in text_parts if part) or None
        return LLMResponse(text=text, tool_calls=tool_calls, raw=response, usage=usage)


def _openai_sdk_client(settings: Settings) -> tuple[Any, str]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("pip install 'harbour-basket-agent[llm]' to use the OpenAI or xAI client.") from exc
    endpoint = get_provider_endpoint(settings)
    if not endpoint.api_key:
        raise ValueError(f"{endpoint.provider} is selected but no API key is set.")
    kwargs: dict[str, Any] = {"api_key": endpoint.api_key}
    if endpoint.base_url:
        kwargs["base_url"] = endpoint.base_url
    return OpenAI(**kwargs), endpoint.model


def _azure_sdk_client(settings: Settings) -> tuple[Any, str]:
    try:
        from openai import AzureOpenAI
    except ImportError as exc:
        raise ImportError("pip install 'harbour-basket-agent[llm]' to use the Azure OpenAI client.") from exc
    if not settings.azure_openai_api_key or not settings.azure_openai_endpoint or not settings.azure_openai_deployment:
        raise ValueError("Azure OpenAI needs an API key, endpoint, and deployment name.")
    client = AzureOpenAI(
        api_key=settings.azure_openai_api_key,
        azure_endpoint=settings.azure_openai_endpoint,
        api_version=settings.azure_openai_api_version,
    )
    return client, settings.azure_openai_deployment


def build_client(settings: Settings | None = None, *, model: str | None = None) -> LLMClient:
    """Return a real client when credentials are set, otherwise a stub.

    ``model`` overrides the chat model. The eval judge passes the judge model here.
    """
    settings = settings or get_settings()
    if not settings.has_llm_credentials:
        return UnconfiguredLLMClient()
    provider = settings.normalized_provider
    if provider in {"openai", "xai"}:
        client, default_model = _openai_sdk_client(settings)
        return OpenAICompatibleClient(client, model or default_model)
    if provider == "azure":
        client, default_model = _azure_sdk_client(settings)
        return OpenAICompatibleClient(client, model or default_model)
    if provider == "anthropic":
        return AnthropicLLMClient(settings, model=model)
    return UnconfiguredLLMClient()

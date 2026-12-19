"""OpenAI 兼容的 Chat Completions 客户端。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from openai import OpenAI

from .config import ConfigError, ModelConfig
from .usage import TokenUsage


@dataclass(frozen=True)
class ToolCall:
    """模型请求的一次工具调用；arguments 是未经解析的 JSON 字符串。"""

    id: str
    name: str
    arguments: str = "{}"


@dataclass(frozen=True)
class ModelResponse:
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TokenUsage | None = None
    reasoning: str = ""


class ChatModel(Protocol):
    """Agent 依赖的最小模型接口，便于替换实现或在测试中使用假模型。"""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        ...


class OpenAIChatClient:
    """通过 OpenAI SDK 调用任意 OpenAI 兼容的 Chat Completions 接口。"""

    def __init__(self, config: ModelConfig, *, client: OpenAI | None = None) -> None:
        self._config = config
        self._client = client if client is not None else self._build_client(config)

    @staticmethod
    def _build_client(config: ModelConfig) -> OpenAI:
        if not config.api_key and not config.base_url:
            raise ConfigError(
                f"模型配置 {config.name!r} 未提供 API key："
                "请设置环境变量 OPENAI_API_KEY，或在配置中填写 api_key / api_key_env。"
            )
        return OpenAI(
            api_key=config.api_key or "not-needed",
            base_url=config.base_url,
            timeout=120.0,
            max_retries=2,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        kwargs: dict[str, Any] = {"model": self._config.model, "messages": messages}
        if tools:
            kwargs["tools"] = tools

        completion = self._client.chat.completions.create(**kwargs)
        if not completion.choices:
            raise RuntimeError("模型返回了空的 choices。")

        message = completion.choices[0].message
        tool_calls = tuple(
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=call.function.arguments or "{}",
            )
            for call in (message.tool_calls or [])
        )
        return ModelResponse(
            content=message.content or "",
            tool_calls=tool_calls,
            usage=_parse_usage(getattr(completion, "usage", None)),
            reasoning=_parse_reasoning(message),
        )


def _parse_reasoning(message: Any) -> str:
    """读取推理模型返回的思考内容（兼容 reasoning_content / reasoning 字段）。"""
    for field in ("reasoning_content", "reasoning"):
        value = getattr(message, field, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _parse_usage(raw: Any) -> TokenUsage | None:
    if raw is None:
        return None
    prompt = int(getattr(raw, "prompt_tokens", None) or 0)
    completion = int(getattr(raw, "completion_tokens", None) or 0)
    total = int(getattr(raw, "total_tokens", None) or prompt + completion)
    return TokenUsage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)

"""OpenAI 兼容的 Chat Completions 客户端。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol

from openai import OpenAI

from .config import ConfigError, ModelConfig
from .usage import TokenUsage

ReasoningCallback = Callable[[str], None]
TokenCallback = Callable[[int], None]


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
            timeout=3600.0,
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

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        on_reasoning: ReasoningCallback | None = None,
        on_token: TokenCallback | None = None,
    ) -> ModelResponse:
        """流式调用模型，边接收边回调思考增量与输出增量计数（用于估算 tok/s）。"""
        kwargs: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "stream": True,
        }
        if tools:
            kwargs["tools"] = tools
        kwargs_with_usage = {
            **kwargs,
            "stream_options": {"include_usage": True},
        }
        try:
            stream = self._client.chat.completions.create(**kwargs_with_usage)
        except Exception as exc:
            # 部分 OpenAI 兼容服务不支持 stream_options，去掉后重试一次。
            if not _rejects_stream_options(exc):
                raise
            stream = self._client.chat.completions.create(**kwargs)
        return _consume_stream(stream, on_reasoning, on_token)


def _rejects_stream_options(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    return status in (400, 422) and "stream_options" in str(exc)


def _consume_stream(
    stream: Iterable[Any],
    on_reasoning: ReasoningCallback | None,
    on_token: TokenCallback | None,
) -> ModelResponse:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_parts: dict[int, dict[str, str]] = {}
    usage: TokenUsage | None = None

    for chunk in stream:
        chunk_usage = getattr(chunk, "usage", None)
        if chunk_usage is not None:
            usage = _parse_usage(chunk_usage)
        choices = getattr(chunk, "choices", None) or []
        if not choices:
            continue
        delta = getattr(choices[0], "delta", None)
        if delta is None:
            continue
        tokens = 0
        reasoning_delta = _delta_reasoning(delta)
        if reasoning_delta:
            reasoning_parts.append(reasoning_delta)
            tokens += 1
            if on_reasoning is not None:
                on_reasoning(reasoning_delta)
        text = getattr(delta, "content", None)
        if isinstance(text, str) and text:
            content_parts.append(text)
            tokens += 1
        for call in getattr(delta, "tool_calls", None) or []:
            if _merge_tool_call(tool_parts, call):
                tokens += 1
        # OpenAI 标准接口不返回实时速度字段，这里按流式增量块数近似 token 数。
        if tokens and on_token is not None:
            on_token(tokens)

    tool_calls = tuple(
        ToolCall(
            id=entry["id"],
            name=entry["name"],
            arguments=entry["arguments"] or "{}",
        )
        for _, entry in sorted(tool_parts.items())
    )
    return ModelResponse(
        content="".join(content_parts),
        tool_calls=tool_calls,
        usage=usage,
        reasoning="".join(reasoning_parts).strip(),
    )


def _merge_tool_call(tool_parts: dict[int, dict[str, str]], call: Any) -> bool:
    index = getattr(call, "index", None)
    if not isinstance(index, int):
        index = len(tool_parts)
    entry = tool_parts.setdefault(index, {"id": "", "name": "", "arguments": ""})
    produced = False
    call_id = getattr(call, "id", None)
    if isinstance(call_id, str) and call_id:
        entry["id"] = call_id
    function = getattr(call, "function", None)
    if function is None:
        return produced
    name = getattr(function, "name", None)
    if isinstance(name, str) and name:
        entry["name"] = name
        produced = True
    arguments = getattr(function, "arguments", None)
    if isinstance(arguments, str) and arguments:
        entry["arguments"] += arguments
        produced = True
    return produced


def _delta_reasoning(delta: Any) -> str:
    """读取流式增量中的思考内容，保留原始空白字符。"""
    for field in ("reasoning_content", "reasoning"):
        value = getattr(delta, field, None)
        if isinstance(value, str) and value:
            return value
    return ""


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

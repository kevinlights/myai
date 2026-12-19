"""Agent 主循环：调用模型、执行工具、必要时向用户确认。"""

from __future__ import annotations

import copy
import inspect
import threading
import time
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from .approval import ApprovalRequest, Approver, DecisionKind
from .cancel import CancelToken, TaskCancelled, cancellation_scope
from .llm import ChatModel, ModelResponse, ToolCall
from .tools.base import Tool, ToolError, parse_arguments
from .usage import TokenUsage, UsageStats

DEFAULT_MAX_TURNS = 20


class MaxTurnsExceeded(RuntimeError):
    """模型在限定轮数内没有给出最终回复。"""


@dataclass(frozen=True)
class ModelCallInfo:
    """一次模型调用的结果摘要，用于展示思考耗时、长度与用量。"""

    duration: float = 0.0
    usage: TokenUsage | None = None
    reasoning: str = ""
    tool_call_count: int = 0
    error: str | None = None
    cancelled: bool = False


@dataclass(frozen=True)
class ToolCallInfo:
    """一次工具执行结束后的结果，用于终端展示末尾输出与状态码。"""

    tool_name: str
    content: str


class ModelCallReporter(Protocol):
    """界面观察者：模型调用开始/结束时收到通知（可选注入 Agent）。

    实现方还可以额外提供 ``on_reasoning(delta: str)`` 方法，在模型流式返回
    思考增量时收到通知，用于展示实时思考过程；``on_token(count: int)`` 方法，
    在流式返回输出增量时收到通知，用于展示生成速度；以及
    ``on_tool_end(info: ToolCallInfo)`` 方法，在每次工具执行完成后收到通知，
    用于展示工具输出摘要。
    """

    def on_model_start(self, turn: int) -> None:
        ...

    def on_model_end(self, turn: int, info: ModelCallInfo) -> None:
        ...


@dataclass(frozen=True)
class _ToolOutcome:
    """单次工具执行的结果；stop_queue 表示用户给出反馈，需取消队列中剩余命令。"""

    content: str
    stop_queue: bool = False
    executed: bool = False


class Agent:
    """维护对话历史并驱动「模型 → 工具 → 模型」循环。"""

    def __init__(
        self,
        client: ChatModel,
        tools: Sequence[Tool],
        approver: Approver,
        *,
        system_prompt: str = "",
        max_turns: int = DEFAULT_MAX_TURNS,
        reporter: ModelCallReporter | None = None,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns 必须大于等于 1")
        self._client = client
        self._tools = {tool.name: tool for tool in tools}
        self._approver = approver
        self._system_prompt = system_prompt.strip()
        self._max_turns = max_turns
        self._reporter = reporter
        self._messages: list[dict[str, Any]] = []
        self.usage = UsageStats()
        self.reset()

    @property
    def history(self) -> list[dict[str, Any]]:
        """对话历史的浅拷贝，便于调试或测试。"""
        return list(self._messages)

    def reset(self) -> None:
        """清空对话上下文（保留系统提示词）；累计用量保留，当前上下文占用置为未知。"""
        self._messages = []
        if self._system_prompt:
            self._messages.append({"role": "system", "content": self._system_prompt})
        self.usage.clear_context()

    def load_history(self, messages: Sequence[Mapping[str, Any]]) -> None:
        """恢复已有对话历史。

        system 消息使用当前系统提示词，不采用历史中保存的旧 system；其余消息深拷贝后恢复。
        """
        restored: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            if role == "system":
                continue
            if role not in {"user", "assistant", "tool"}:
                raise ValueError(f"无法恢复无效的历史消息角色：{role!r}")
            restored.append(copy.deepcopy(dict(message)))
        self._messages = []
        if self._system_prompt:
            self._messages.append({"role": "system", "content": self._system_prompt})
        self._messages.extend(restored)
        self.usage.clear_context()

    def run(self, user_input: str, *, cancel_token: CancelToken | None = None) -> str:
        """处理一条用户输入，返回模型的最终文本回复。

        cancel_token 被取消（例如用户按 ESC）时，会立即中断正在等待的模型调用、
        正在执行的工具以及队列中剩余的并行工具调用，抛出 TaskCancelled，并保持对话历史合法。
        """
        token = cancel_token if cancel_token is not None else CancelToken()
        token.raise_if_cancelled()
        with cancellation_scope(token):
            return self._run(user_input, token)

    def _run(self, user_input: str, token: CancelToken) -> str:
        self._messages.append({"role": "user", "content": user_input})
        schemas = [tool.schema() for tool in self._tools.values()]
        try:
            return self._run_turns(schemas, token)
        except (TaskCancelled, KeyboardInterrupt):
            # 首轮等待模型回复时被取消：撤回刚才追加的 user 消息，避免留下悬空提问。
            if self._messages and self._messages[-1].get("role") == "user":
                self._messages.pop()
            raise

    def _run_turns(self, schemas: list[dict[str, Any]], token: CancelToken) -> str:
        for turn in range(1, self._max_turns + 1):
            if self._reporter is not None:
                self._reporter.on_model_start(turn)
            started = time.perf_counter()
            try:
                response = self._call_model(self._messages, schemas, token)
            except (TaskCancelled, KeyboardInterrupt):
                if self._reporter is not None:
                    self._reporter.on_model_end(
                        turn,
                        ModelCallInfo(
                            duration=time.perf_counter() - started,
                            cancelled=True,
                        ),
                    )
                raise
            except BaseException as exc:
                if self._reporter is not None:
                    self._reporter.on_model_end(
                        turn,
                        ModelCallInfo(
                            duration=time.perf_counter() - started,
                            error=str(exc) or type(exc).__name__,
                        ),
                    )
                raise
            duration = time.perf_counter() - started
            self.usage.record(response.usage)
            if self._reporter is not None:
                self._reporter.on_model_end(
                    turn,
                    ModelCallInfo(
                        duration=duration,
                        usage=response.usage,
                        reasoning=response.reasoning,
                        tool_call_count=len(response.tool_calls),
                    ),
                )
            self._messages.append(_assistant_message(response))
            if not response.tool_calls:
                return response.content

            calls = response.tool_calls
            for index, call in enumerate(calls):
                try:
                    outcome = self._run_tool(call, token)
                except BaseException:
                    # 即使被 ESC / Ctrl-C 等中断，也要为每个尚未完成的 tool_call 补齐
                    # tool 消息，否则历史不合法，OpenAI 兼容接口会拒绝后续请求。
                    for skipped in calls[index:]:
                        self._append_tool_result(
                            skipped.id,
                            "Error: tool call was interrupted before completion.",
                        )
                    raise
                self._append_tool_result(call.id, outcome.content)
                if outcome.executed:
                    self._notify_tool_end(call.name, outcome.content)
                if outcome.stop_queue:
                    # 用户输入了反馈：不再询问/执行队列中剩余命令，补齐结果后直接让 AI 回复。
                    for skipped in calls[index + 1:]:
                        self._append_tool_result(
                            skipped.id,
                            "Not executed: the user cancelled all remaining queued commands "
                            "after replying to an earlier command.",
                        )
                    break

        raise MaxTurnsExceeded(f"已达到最大轮数 {self._max_turns}，模型仍未给出最终回复。")

    def _call_model(
        self,
        messages: list[dict[str, Any]],
        schemas: list[dict[str, Any]],
        token: CancelToken,
    ) -> ModelResponse:
        """在后台线程中调用模型，主线程监听取消信号以便立即返回。"""
        token.raise_if_cancelled()
        snapshot = list(messages)
        result: dict[str, Any] = {}
        done = threading.Event()

        def emit_reasoning(delta: str) -> None:
            # 已取消的调用可能仍在后台收尾，忽略其迟到的思考增量。
            if not token.cancelled:
                self._notify_reasoning(delta)

        def emit_token(count: int) -> None:
            if not token.cancelled:
                self._notify_token(count)

        def worker() -> None:
            try:
                stream_chat = getattr(self._client, "stream_chat", None)
                if stream_chat is not None:
                    kwargs: dict[str, Any] = {"on_reasoning": emit_reasoning}
                    if _accepts_keyword(stream_chat, "on_token"):
                        kwargs["on_token"] = emit_token
                    result["response"] = stream_chat(snapshot, schemas, **kwargs)
                else:
                    result["response"] = self._client.chat(snapshot, schemas)
            except BaseException as exc:  # 保留异常类型并在主线程重新抛出
                result["error"] = exc
            finally:
                done.set()

        thread = threading.Thread(target=worker, name="myai-model-call", daemon=True)
        thread.start()
        while not done.wait(0.02):
            if token.cancelled:
                raise TaskCancelled()
        token.raise_if_cancelled()
        if "error" in result:
            raise result["error"]
        return result["response"]

    def _append_tool_result(self, call_id: str, content: str) -> None:
        self._messages.append({"role": "tool", "tool_call_id": call_id, "content": content})

    def _notify_reasoning(self, delta: str) -> None:
        if self._reporter is None:
            return
        callback = getattr(self._reporter, "on_reasoning", None)
        if callback is not None:
            callback(delta)

    def _notify_token(self, count: int) -> None:
        if self._reporter is None:
            return
        callback = getattr(self._reporter, "on_token", None)
        if callback is not None:
            callback(count)

    def _notify_tool_end(self, tool_name: str, content: str) -> None:
        if self._reporter is None:
            return
        callback = getattr(self._reporter, "on_tool_end", None)
        if callback is not None:
            callback(ToolCallInfo(tool_name=tool_name, content=content))

    def _run_tool(self, call: ToolCall, token: CancelToken) -> _ToolOutcome:
        token.raise_if_cancelled()
        tool = self._tools.get(call.name)
        if tool is None:
            available = ", ".join(self._tools) or "none"
            return _ToolOutcome(f"Error: unknown tool '{call.name}'. Available tools: {available}.")

        try:
            arguments = parse_arguments(call.arguments)
            tool.validate(arguments)
        except ToolError as exc:
            return _ToolOutcome(f"Error: {exc}")

        if tool.requires_approval:
            token.raise_if_cancelled()
            decision = self._approver.request(
                ApprovalRequest(tool_name=tool.name, arguments=arguments)
            )
            if decision.kind is DecisionKind.CANCEL:
                return _ToolOutcome("The user cancelled this command. It was not executed.")
            if decision.kind is DecisionKind.FEEDBACK:
                return _ToolOutcome(
                    "The user did not allow this command to run, cancelled all remaining "
                    f"queued commands, and replied: {decision.feedback}",
                    stop_queue=True,
                )

        token.raise_if_cancelled()
        try:
            return _ToolOutcome(tool.execute(arguments), executed=True)
        except (TaskCancelled, KeyboardInterrupt):
            raise
        except ToolError as exc:
            return _ToolOutcome(f"Error: {exc}", executed=True)
        except Exception as exc:  # 单个工具出错不应中断整个会话
            return _ToolOutcome(f"Error: {type(exc).__name__}: {exc}", executed=True)


def _accepts_keyword(func: Any, name: str) -> bool:
    try:
        parameters = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == name or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _assistant_message(response: ModelResponse) -> dict[str, Any]:
    if not response.tool_calls:
        return {"role": "assistant", "content": response.content}
    return {
        "role": "assistant",
        "content": response.content or None,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in response.tool_calls
        ],
    }

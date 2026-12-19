"""Agent 主循环：调用模型、执行工具、必要时向用户确认。"""

from __future__ import annotations

from typing import Any, Sequence

from .approval import ApprovalRequest, Approver, DecisionKind
from .llm import ChatModel, ModelResponse, ToolCall
from .tools.base import Tool, ToolError, parse_arguments
from .usage import UsageStats

DEFAULT_MAX_TURNS = 20


class MaxTurnsExceeded(RuntimeError):
    """模型在限定轮数内没有给出最终回复。"""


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
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns 必须大于等于 1")
        self._client = client
        self._tools = {tool.name: tool for tool in tools}
        self._approver = approver
        self._system_prompt = system_prompt.strip()
        self._max_turns = max_turns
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

    def run(self, user_input: str) -> str:
        """处理一条用户输入，返回模型的最终文本回复。"""
        self._messages.append({"role": "user", "content": user_input})
        schemas = [tool.schema() for tool in self._tools.values()]

        for _ in range(self._max_turns):
            response = self._client.chat(self._messages, schemas)
            self.usage.record(response.usage)
            self._messages.append(_assistant_message(response))
            if not response.tool_calls:
                return response.content

            calls = response.tool_calls
            for index, call in enumerate(calls):
                try:
                    result = self._run_tool(call)
                except BaseException:
                    # 即使被 Ctrl-C 等中断，也要为每个 tool_call 补齐 tool 消息，
                    # 否则历史不合法，OpenAI 兼容接口会拒绝后续请求。
                    for skipped in calls[index:]:
                        self._append_tool_result(
                            skipped.id, "Error: tool call was interrupted before completion."
                        )
                    raise
                self._append_tool_result(call.id, result)

        raise MaxTurnsExceeded(f"已达到最大轮数 {self._max_turns}，模型仍未给出最终回复。")

    def _append_tool_result(self, call_id: str, content: str) -> None:
        self._messages.append({"role": "tool", "tool_call_id": call_id, "content": content})

    def _run_tool(self, call: ToolCall) -> str:
        tool = self._tools.get(call.name)
        if tool is None:
            available = ", ".join(self._tools) or "none"
            return f"Error: unknown tool '{call.name}'. Available tools: {available}."

        try:
            arguments = parse_arguments(call.arguments)
            tool.validate(arguments)
        except ToolError as exc:
            return f"Error: {exc}"

        if tool.requires_approval:
            decision = self._approver.request(
                ApprovalRequest(tool_name=tool.name, arguments=arguments)
            )
            if decision.kind is DecisionKind.CANCEL:
                return "The user cancelled this command. It was not executed."
            if decision.kind is DecisionKind.FEEDBACK:
                return (
                    "The user did not allow this command to run and replied: "
                    f"{decision.feedback}"
                )

        try:
            return tool.execute(arguments)
        except ToolError as exc:
            return f"Error: {exc}"
        except Exception as exc:  # 单个工具出错不应中断整个会话
            return f"Error: {type(exc).__name__}: {exc}"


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

"""执行前的人工确认：决策类型、Approver 协议与终端实现。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Mapping, Protocol

from .console import read_line


class DecisionKind(str, Enum):
    APPROVE = "approve"  # 确认执行
    CANCEL = "cancel"  # 取消执行
    FEEDBACK = "feedback"  # 取消执行，并把用户输入回复给 AI


@dataclass(frozen=True)
class ApprovalDecision:
    kind: DecisionKind
    feedback: str = ""


@dataclass(frozen=True)
class ApprovalRequest:
    tool_name: str
    arguments: Mapping[str, Any]


class Approver(Protocol):
    def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """请求用户决定：批准、取消，或取消并附带给 AI 的提示。"""
        ...


class ConsoleApprover:
    """在终端中询问用户：回车或 y 允许（回车为默认），n 取消，其他非空输入作为提示回复 AI。"""

    def __init__(
        self,
        input_fn: Callable[[str], str] | None = None,
        output_fn: Callable[[str], None] = print,
    ) -> None:
        self._input = input_fn if input_fn is not None else read_line
        self._output = output_fn

    def request(self, request: ApprovalRequest) -> ApprovalDecision:
        for line in self._render(request):
            self._output(line)
        try:
            answer = self._input("  请选择 > ").strip()
        except (EOFError, KeyboardInterrupt):
            self._output("")
            return ApprovalDecision(DecisionKind.CANCEL)
        # 直接回车表示采用默认选项：允许执行
        if not answer:
            return ApprovalDecision(DecisionKind.APPROVE)
        choice = answer.lower()
        if choice in {"y", "yes"}:
            return ApprovalDecision(DecisionKind.APPROVE)
        if choice in {"n", "no"}:
            return ApprovalDecision(DecisionKind.CANCEL)
        return ApprovalDecision(DecisionKind.FEEDBACK, feedback=answer)

    @staticmethod
    def _render(request: ApprovalRequest) -> list[str]:
        lines = ["", f"── 需要确认：{request.tool_name} ──────────────────────────────"]
        command = request.arguments.get("command")
        if request.tool_name == "bash" and isinstance(command, str):
            command_lines = command.splitlines() or [""]
            lines.append(f"  $ {command_lines[0]}")
            lines.extend(f"    {line}" for line in command_lines[1:])
        else:
            lines.append("  " + json.dumps(dict(request.arguments), ensure_ascii=False))
        lines.extend(
            [
                "──────────────────────────────────────────────────────────────",
                "  [回车/y] 确认执行   [n] 取消执行   输入其他内容：取消并回复 AI",
            ]
        )
        return lines

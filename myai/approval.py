"""执行前的人工确认：决策类型、Approver 协议与终端实现。"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Mapping, Protocol

from .cancel import TaskCancelled
from .console import ExpandRequested, read_line
from .ui import ICON_TOOL, ICON_WARNING, Style

_DEFAULT_READ_LINE = read_line
COMMAND_PREVIEW_LINES = 10
COMMAND_PREVIEW_EDGE_LINES = 5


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
        style: Style | None = None,
    ) -> None:
        self._input = input_fn
        self._output = output_fn
        self._style = style if style is not None else Style(enabled=False)

    def request(self, request: ApprovalRequest) -> ApprovalDecision:
        expanded = False
        while True:
            for line in self._render(request, expanded=expanded):
                self._output(line)
            try:
                answer = self._read_answer().strip()
            except ExpandRequested:
                expanded = not expanded
                self._output("")
                continue
            except TaskCancelled:
                # ESC：停止整个当前任务，而不是只取消这一条命令。
                self._output("")
                raise
            except (EOFError, KeyboardInterrupt):
                self._output("")
                return ApprovalDecision(DecisionKind.CANCEL)
            break
        # 直接回车表示采用默认选项：允许执行
        if not answer:
            return ApprovalDecision(DecisionKind.APPROVE)
        choice = answer.lower()
        if choice in {"y", "yes"}:
            return ApprovalDecision(DecisionKind.APPROVE)
        if choice in {"n", "no"}:
            return ApprovalDecision(DecisionKind.CANCEL)
        return ApprovalDecision(DecisionKind.FEEDBACK, feedback=answer)

    def _read_answer(self) -> str:
        prompt = self._prompt()
        if self._input is not None:
            return self._input(prompt)
        if read_line is _DEFAULT_READ_LINE:
            return read_line(prompt, escape_cancels=True, expand_toggle=True)
        # 测试/调用方替换了模块级 read_line：只传入其显式支持的参数，
        # 其余保持兼容旧替换函数。
        try:
            parameters = inspect.signature(read_line).parameters.values()
        except (TypeError, ValueError):
            return read_line(prompt)
        kwargs: dict[str, Any] = {}
        if any(parameter.name == "escape_cancels" for parameter in parameters):
            kwargs["escape_cancels"] = True
        if any(parameter.name == "expand_toggle" for parameter in parameters):
            kwargs["expand_toggle"] = True
        return read_line(prompt, **kwargs)

    def _prompt(self) -> str:
        return f"  {self._style.info('请选择')} {self._style.muted('>')} "

    def _render(self, request: ApprovalRequest, *, expanded: bool = False) -> list[str]:
        style = self._style
        lines = [
            "",
            f"{style.warning('──')} {ICON_WARNING} {style.warning('需要确认')}："
            f"{style.bold(request.tool_name)} {style.warning('─' * 28)}",
        ]
        command = request.arguments.get("command")
        if request.tool_name == "bash" and isinstance(command, str):
            command_lines = command.splitlines() or [""]
            collapsed = not expanded and len(command_lines) > COMMAND_PREVIEW_LINES
            if collapsed:
                edge = COMMAND_PREVIEW_EDGE_LINES
                head = command_lines[:edge]
                tail = command_lines[-edge:]
                omitted = len(command_lines) - len(head) - len(tail)
            else:
                head = command_lines
                tail = []
                omitted = 0
            lines.append(f"  {ICON_TOOL} {style.command(f'$ {head[0]}')}")
            lines.extend(f"    {style.command(line)}" for line in head[1:])
            if collapsed:
                lines.append(
                    f"    {style.muted(f'… 省略 {omitted} 行（按 Ctrl+O 展开查看详情）')}"
                )
                lines.extend(f"    {style.command(line)}" for line in tail)
            elif expanded and len(command_lines) > COMMAND_PREVIEW_LINES:
                lines.append(
                    f"    {style.muted(f'（共 {len(command_lines)} 行，按 Ctrl+O 收起）')}"
                )
        else:
            lines.append(
                f"  {ICON_TOOL} "
                f"{style.command(json.dumps(dict(request.arguments), ensure_ascii=False))}"
            )
        lines.extend(
            [
                style.muted("─" * 62),
                f"  {style.success('[回车/y] 确认执行')}   {style.error('[n] 取消执行')}   "
                f"{style.info('输入其他内容：取消剩余全部命令并回复 AI')}",
            ]
        )
        return lines

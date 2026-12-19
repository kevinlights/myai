"""工具抽象：所有可供模型调用的工具都继承自 Tool。"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, ClassVar


class ToolError(Exception):
    """工具参数错误或执行失败；错误信息会作为工具结果返回给模型。"""


def parse_arguments(raw: str) -> dict[str, Any]:
    """解析模型生成的工具参数 JSON，并保证结果是对象。"""
    try:
        value = json.loads(raw) if raw and raw.strip() else {}
    except json.JSONDecodeError as exc:
        raise ToolError(f"invalid JSON arguments: {exc}") from exc
    if not isinstance(value, dict):
        raise ToolError("tool arguments must be a JSON object")
    return value


class Tool(ABC):
    """工具基类。

    子类声明 name / description / parameters（JSON Schema），并实现 execute。
    若 requires_approval 为 True，Agent 会在执行前请求用户确认。
    """

    name: ClassVar[str]
    description: ClassVar[str]
    parameters: ClassVar[dict[str, Any]]
    requires_approval: ClassVar[bool] = False

    def schema(self) -> dict[str, Any]:
        """转换为 OpenAI Chat Completions 的 tools 定义。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def validate(self, arguments: dict[str, Any]) -> None:
        """校验参数；不合法时抛出 ToolError。默认不做校验。"""

    @abstractmethod
    def execute(self, arguments: dict[str, Any]) -> str:
        """执行工具并返回给模型的文本结果。"""

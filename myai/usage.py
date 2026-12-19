"""Token 用量统计与展示。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenUsage:
    """单次模型调用的 token 用量，对应 OpenAI 响应的 usage 字段。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class UsageStats:
    """上下文占用与累计用量。

    context_tokens 为最近一次调用后的上下文大小（prompt + completion）；
    其余字段为 Agent 生命周期内所有调用的累计值。
    """

    context_tokens: int | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def record(self, usage: TokenUsage | None) -> None:
        if usage is None:
            self.context_tokens = None
            return
        self.context_tokens = usage.prompt_tokens + usage.completion_tokens
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.total_tokens += usage.total_tokens

    def clear_context(self) -> None:
        """清空当前上下文占用（对话被重置时调用），累计用量保留。"""
        self.context_tokens = None


def format_usage(stats: UsageStats, context_window: int | None = None) -> str:
    """格式化用量信息，用于终端展示。"""
    if stats.context_tokens is None:
        text = "上下文 未知（尚未统计或接口未返回 usage）"
    elif context_window:
        percent = stats.context_tokens / context_window * 100
        text = (
            f"上下文 {stats.context_tokens:,} / {context_window:,} tokens"
            f"（{percent:.1f}%）"
        )
    else:
        text = f"上下文 {stats.context_tokens:,} tokens"

    if stats.total_tokens:
        text += (
            f" · 累计 {stats.total_tokens:,} tokens"
            f"（输入 {stats.prompt_tokens:,} / 输出 {stats.completion_tokens:,}）"
        )
    return text

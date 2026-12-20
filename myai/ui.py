"""终端界面展示：颜色、图标、思考进度与统计摘要。"""

from __future__ import annotations

import os
import re
import shutil
import sys
import threading
import time
import unicodedata
from collections import deque
from typing import IO, TYPE_CHECKING, Literal

from .config import DEFAULT_THINKING_PREVIEW_CHARS, DEFAULT_TOOL_OUTPUT_LINES
from .usage import UsageStats, format_usage

if TYPE_CHECKING:
    from pathlib import Path

    from .agent import ModelCallInfo, ToolCallInfo
    from .config import ModelConfig

ColorMode = Literal["auto", "always", "never"]

# 图标（emoji 在主流终端均可显示）
ICON_BRAND = "🤖"
ICON_USER = "🧑"
ICON_THINK = "💭"
ICON_TOOL = "🔧"
ICON_OK = "✅"
ICON_CANCEL = "🚫"
ICON_FEEDBACK = "💬"
ICON_USAGE = "📊"
ICON_FOLDER = "📁"
ICON_TIP = "💡"
ICON_ERROR = "❌"
ICON_WARNING = "⚠️"
ICON_RESET = "🔄"
ICON_SESSION = "🔖"
ICON_URL = "🌐"


class Style:
    """轻量 ANSI 样式；enabled=False 时所有方法原样返回文本。"""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def _wrap(self, text: str, code: str) -> str:
        if not self.enabled or not text:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def bold(self, text: str) -> str:
        return self._wrap(text, "1")

    def muted(self, text: str) -> str:
        return self._wrap(text, "90")

    def brand(self, text: str) -> str:
        return self._wrap(text, "1;36")

    def user(self, text: str) -> str:
        return self._wrap(text, "1;32")

    def ai(self, text: str) -> str:
        return self._wrap(text, "1;35")

    def info(self, text: str) -> str:
        return self._wrap(text, "36")

    def thinking(self, text: str) -> str:
        return self._wrap(text, "36")

    def success(self, text: str) -> str:
        return self._wrap(text, "1;32")

    def warning(self, text: str) -> str:
        return self._wrap(text, "1;33")

    def error(self, text: str) -> str:
        return self._wrap(text, "1;31")

    def command(self, text: str) -> str:
        return self._wrap(text, "1;33")


def color_enabled(mode: ColorMode = "auto", stream: IO[str] | None = None) -> bool:
    """判断是否启用颜色：always 强制开，never 强制关，auto 依据 TTY/NO_COLOR/TERM。"""
    if mode == "always":
        return True
    if mode == "never":
        return False
    if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
        return False
    return _is_tty(stream if stream is not None else sys.stdout)


def _is_tty(stream: IO[str]) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}m {rest:.1f}s"


def format_banner(
    model: ModelConfig,
    cwd: Path,
    style: Style,
    *,
    session_id: str | None = None,
    resumed: bool = False,
    message_count: int = 0,
) -> str:
    window = f" · 上下文窗口 {model.context_window:,}" if model.context_window else ""
    lines = [
        (
            f"{ICON_BRAND} {style.brand('myai')} {style.muted('·')} "
            f"模型 {style.bold(model.model)}"
            f"{style.muted(f'（配置 {model.name}{window}）')}"
        ),
        (
            f"{ICON_URL} {style.muted('Base URL')} "
            f"{style.info(model.base_url or '未配置 (使用默认)')}"
        ),
        f"{ICON_FOLDER} 工作目录 {style.muted(str(cwd))}",
    ]
    if session_id is not None:
        if resumed:
            count = (
                f"（{message_count} 条历史消息）" if message_count else "（暂无历史消息）"
            )
            lines.append(
                f"{ICON_SESSION} {style.info('已恢复会话')} {style.bold(session_id)}"
                f"{style.muted(count)}"
            )
        else:
            lines.append(
                f"{ICON_SESSION} {style.muted('会话')} {style.bold(session_id)}"
            )
    lines.extend(
        [
            f"{ICON_TIP} {style.muted('输入 /exit 退出 · /reset 清空上下文 · /usage 查看用量')}",
            style.muted("─" * 56),
        ]
    )
    return "\n".join(lines)


def format_resume_hint(session_id: str, style: Style) -> str:
    """退出时提示恢复当前会话的命令。"""
    command = f"myai --resume {session_id}"
    return f"{ICON_SESSION} {style.muted('恢复会话：')}{style.info(command)}"


def format_user_prompt(style: Style) -> str:
    return f"\n{ICON_USER} {style.user('你')} {style.muted('›')} "


def format_answer(answer: str, style: Style) -> str:
    text = answer if answer else "（空回复）"
    return f"\n{ICON_BRAND} {style.ai('AI')} {style.muted('›')} {text}"


def format_usage_line(stats: UsageStats, context_window: int | None, style: Style) -> str:
    return f"{ICON_USAGE} {style.info('上下文用量')}：{format_usage(stats, context_window)}"


_EXIT_CODE_PATTERN = re.compile(r"^exit_code:\s*(-?\d+)\s*$")
_TOOL_OUTPUT_HEADERS = frozenset({"[stdout]", "[stderr]"})


def format_tool_summary(
    info: ToolCallInfo,
    style: Style,
    *,
    max_lines: int = DEFAULT_TOOL_OUTPUT_LINES,
) -> str:
    """把一次工具执行结果格式化为灰色摘要：状态码 + 末尾 N 行输出。"""
    if max_lines < 0:
        raise ValueError("max_lines 不能为负数")
    header = f"{ICON_TOOL} {info.tool_name}"
    lines = info.content.splitlines()
    if lines and _EXIT_CODE_PATTERN.match(lines[0]):
        header += f" · {lines[0].strip()}"
        lines = lines[1:]
    # [stdout] / [stderr] 是 bash 结果的段标记，不属于命令输出内容。
    output = [line for line in lines if line not in _TOOL_OUTPUT_HEADERS]
    if max_lines > 0:
        output = output[-max_lines:]
    else:
        output = []
    rendered = [style.muted(f"  {header}")]
    rendered.extend(style.muted(f"    {line}") for line in output)
    return "\n".join(rendered)


def format_thinking_summary(info: ModelCallInfo, style: Style) -> str:
    """把一次模型调用的耗时、思考长度、token 用量等格式化为一行摘要。"""
    duration = style.bold(format_duration(info.duration))
    if info.cancelled:
        return (
            f"{ICON_CANCEL} {style.warning('思考已取消')} · "
            f"{style.muted('用时')} {duration}"
        )
    if info.error is not None:
        return (
            f"{ICON_ERROR} {style.error('思考失败')} · "
            f"{style.muted('用时')} {duration} · {style.error(info.error)}"
        )
    parts = [
        f"{ICON_THINK} {style.thinking('思考完成')}",
        f"{style.muted('用时')} {duration}",
    ]
    if info.reasoning:
        parts.append(style.muted(f"思考 {len(info.reasoning):,} 字"))
    if info.usage is not None:
        parts.append(
            style.muted(
                f"tokens {info.usage.prompt_tokens:,} 输入 / {info.usage.completion_tokens:,} 输出"
            )
        )
    if info.tool_call_count:
        parts.append(style.warning(f"请求 {info.tool_call_count} 个工具调用"))
    return " · ".join(parts)


class ThinkingSpinner:
    """在等待模型响应时于当前行显示旋转图标与已用时间，结束时清除该行。"""

    FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
    INTERVAL = 0.1
    RATE_WINDOW = 2.0

    def __init__(
        self,
        style: Style,
        stream: IO[str],
        *,
        animate: bool,
        preview_chars: int = DEFAULT_THINKING_PREVIEW_CHARS,
    ) -> None:
        if preview_chars < 0:
            raise ValueError("preview_chars 不能为负数")
        self._style = style
        self._stream = stream
        self._animate = animate
        self._preview_chars = preview_chars
        self._reasoning_tail = ""
        self._token_times: deque[float] = deque()
        self._token_total = 0
        self._first_token_time: float | None = None
        self._last_token_time: float | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = 0.0
        self._turn = 1

    def start(self, turn: int) -> None:
        self._turn = turn
        self._started = time.perf_counter()
        with self._lock:
            self._reasoning_tail = ""
            self._token_times.clear()
            self._token_total = 0
            self._first_token_time = None
            self._last_token_time = None
        if not self._animate:
            return
        self._stop.clear()
        self._render(self.FRAMES[0])
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.0)
            self._thread = None
            self._stream.write("\r\x1b[2K")
            self._stream.flush()

    def update_reasoning(self, delta: str) -> None:
        """记录流式思考增量，只保留最后 preview_chars 个字符用于预览。"""
        if self._preview_chars <= 0 or not delta:
            return
        with self._lock:
            self._reasoning_tail = (self._reasoning_tail + delta)[-self._preview_chars :]

    def count_tokens(self, count: int = 1) -> None:
        """记录流式输出增量块数，用于估算当前生成速度（tok/s）。"""
        if not self._animate or count <= 0:
            return
        now = time.perf_counter()
        with self._lock:
            self._token_total += count
            if self._first_token_time is None:
                self._first_token_time = now
            self._last_token_time = now
            for _ in range(count):
                self._token_times.append(now)
            cutoff = now - self.RATE_WINDOW
            while self._token_times and self._token_times[0] < cutoff:
                self._token_times.popleft()

    def _token_rate(self) -> float | None:
        with self._lock:
            total = self._token_total
            if total < 2:
                return None
            first = self._first_token_time
            last = self._last_token_time
            now = time.perf_counter()
            cutoff = now - self.RATE_WINDOW
            while self._token_times and self._token_times[0] < cutoff:
                self._token_times.popleft()
            times = list(self._token_times)
        if len(times) >= 2:
            span = times[-1] - times[0]
            if span > 0:
                return (len(times) - 1) / span
        if first is not None and last is not None and last > first:
            return (total - 1) / (last - first)
        return None

    def _run(self) -> None:
        index = 0
        while not self._stop.wait(self.INTERVAL):
            index = (index + 1) % len(self.FRAMES)
            self._render(self.FRAMES[index])

    def _preview(self) -> str:
        if self._preview_chars <= 0:
            return ""
        with self._lock:
            tail = self._reasoning_tail
        return _sanitize_preview(tail)

    def _render(self, frame: str) -> None:
        elapsed = time.perf_counter() - self._started
        round_text = f"（第 {self._turn} 轮）" if self._turn > 1 else ""
        status = f"{ICON_THINK} {frame} 思考中{round_text}… {elapsed:.1f}s"
        rate = self._token_rate()
        if rate is not None:
            status += f" · {rate:.1f} tok/s"
        line = self._style.thinking(status)
        preview = self._preview()
        if preview:
            width = _terminal_width()
            status_width = _display_width(status)
            available = width - status_width - 2
            if available > 0:
                shown = _tail_by_width(preview, available)
                gap = max(1, width - status_width - _display_width(shown) - 1)
                line = f"{line}{' ' * gap}{self._style.muted(shown)}"
        self._stream.write(f"\r\x1b[2K{line}")
        self._stream.flush()


def _terminal_width() -> int:
    return max(1, shutil.get_terminal_size((80, 24)).columns)


def _display_width(text: str) -> int:
    width = 0
    for char in text:
        if unicodedata.combining(char):
            continue
        width += 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
    return width


def _tail_by_width(text: str, max_width: int) -> str:
    """从末尾截取不超过 max_width 显示宽度的文本。"""
    if max_width <= 0:
        return ""
    if _display_width(text) <= max_width:
        return text
    kept: list[str] = []
    used = 0
    for char in reversed(text):
        if unicodedata.combining(char):
            char_width = 0
        else:
            char_width = 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
        if used + char_width > max_width:
            break
        kept.append(char)
        used += char_width
    return "".join(reversed(kept))


def _sanitize_preview(text: str) -> str:
    """把思考预览压成单行并去除控制字符，避免破坏终端状态条。"""
    chars: list[str] = []
    for char in text:
        if char.isspace():
            chars.append(" ")
        elif unicodedata.category(char)[0] == "C":
            continue
        else:
            chars.append(char)
    return " ".join("".join(chars).split())


class ConsoleReporter:
    """Agent 回调的终端实现：思考进度/摘要，以及工具执行后的输出摘要。"""

    def __init__(
        self,
        style: Style,
        stream: IO[str] | None = None,
        *,
        tool_output_lines: int = DEFAULT_TOOL_OUTPUT_LINES,
        thinking_preview_chars: int = DEFAULT_THINKING_PREVIEW_CHARS,
    ) -> None:
        if tool_output_lines < 0:
            raise ValueError("tool_output_lines 不能为负数")
        if thinking_preview_chars < 0:
            raise ValueError("thinking_preview_chars 不能为负数")
        self._style = style
        self._stream = stream if stream is not None else sys.stdout
        self._tool_output_lines = tool_output_lines
        self._spinner = ThinkingSpinner(
            style,
            self._stream,
            animate=_is_tty(self._stream),
            preview_chars=thinking_preview_chars,
        )

    def on_model_start(self, turn: int) -> None:
        self._spinner.start(turn)

    def on_reasoning(self, delta: str) -> None:
        self._spinner.update_reasoning(delta)

    def on_token(self, count: int = 1) -> None:
        self._spinner.count_tokens(count)

    def on_model_end(self, turn: int, info: ModelCallInfo) -> None:
        self._spinner.stop()
        print(format_thinking_summary(info, self._style), file=self._stream)

    def on_tool_end(self, info: ToolCallInfo) -> None:
        print(
            format_tool_summary(info, self._style, max_lines=self._tool_output_lines),
            file=self._stream,
        )

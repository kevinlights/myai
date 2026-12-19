"""终端行输入：TTY 下用 prompt_toolkit 正确处理中文等宽字符，非 TTY 回退到 input()。"""

from __future__ import annotations

import sys
from contextlib import contextmanager

# 终端发送 Shift+Enter 的常见编码：kitty CSI-u、xterm modifyOtherKeys、ESC+Enter / ESC+LF。
_SHIFT_ENTER_SEQUENCES = (
    "\x1b[13;2u",
    "\x1b[27;2;13~",
    "\x1b\r",
    "\x1b\n",
)


class ExpandRequested(Exception):
    """用户在确认提示中按 Ctrl+O 请求展开或收起命令详情。"""


def read_line(
    prompt: str,
    *,
    escape_cancels: bool = False,
    multiline: bool = False,
    expand_toggle: bool = False,
) -> str:
    """读取一行输入。

    交互式终端中使用 prompt_toolkit，正确处理中文等宽字符的退格删除、光标移动与粘贴；
    管道、重定向或测试环境（非 TTY）回退到内置 input()。
    两条路径在 Ctrl-C / Ctrl-D 时分别抛出 KeyboardInterrupt / EOFError。
    prompt 中的 ANSI 颜色序列在 TTY 下由 prompt_toolkit 解析渲染。

    escape_cancels=True 时，单独按 ESC 会立即抛出 TaskCancelled（用于确认提示等
    任务执行期间的输入）；方向键等 ESC 序列仍由 prompt_toolkit 正常识别。

    multiline=True 时（仅 TTY）启用多行输入：Enter 提交，Shift+Enter 插入换行。

    expand_toggle=True 时（仅 TTY），按 Ctrl+O 会抛出 ExpandRequested，
    供确认提示切换命令详情的折叠/展开。
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return input(prompt)

    from prompt_toolkit import prompt as pt_prompt
    from prompt_toolkit.key_binding import KeyBindings

    message = prompt
    if "\x1b" in prompt:
        from prompt_toolkit.formatted_text import ANSI

        message = ANSI(prompt)

    key_bindings = KeyBindings()
    kwargs: dict[str, object] = {}

    if escape_cancels:
        from .cancel import TaskCancelled

        @key_bindings.add("escape", eager=True)
        def _cancel(event) -> None:
            event.app.exit(exception=TaskCancelled())

        kwargs["pre_run"] = _tune_escape_timeouts

    if expand_toggle:
        @key_bindings.add("c-o")
        def _toggle_expand(event) -> None:
            event.app.exit(exception=ExpandRequested())

    if multiline:
        @key_bindings.add("enter")
        def _submit(event) -> None:
            event.current_buffer.validate_and_handle()

        @key_bindings.add("escape", "enter")
        def _newline(event) -> None:
            event.current_buffer.insert_text("\n")

        kwargs["multiline"] = True

    if escape_cancels or multiline or expand_toggle:
        kwargs["key_bindings"] = key_bindings

    if multiline and not escape_cancels:
        with _patch_shift_enter_sequences():
            return pt_prompt(message, **kwargs)
    return pt_prompt(message, **kwargs)


def _tune_escape_timeouts() -> None:
    from prompt_toolkit.application import get_app

    # 单独 ESC 无需等待默认的 1 秒；方向键等完整 ESC 序列仍会先被识别。
    app = get_app()
    app.timeoutlen = 0.05
    app.ttimeoutlen = 0.02


@contextmanager
def _patch_shift_enter_sequences():
    """把 Shift+Enter 的终端序列映射为 ESC+Enter，交由多行键位绑定插入换行。"""
    from prompt_toolkit.input import vt100_parser
    from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
    from prompt_toolkit.keys import Keys

    mapped = (Keys.Escape, Keys.ControlM)
    missing = object()
    saved = {seq: ANSI_SEQUENCES.get(seq, missing) for seq in _SHIFT_ENTER_SEQUENCES}
    for seq in _SHIFT_ENTER_SEQUENCES:
        ANSI_SEQUENCES[seq] = mapped
    _clear_prefix_cache(vt100_parser)
    try:
        yield
    finally:
        for seq, original in saved.items():
            if original is missing:
                ANSI_SEQUENCES.pop(seq, None)
            else:
                ANSI_SEQUENCES[seq] = original
        _clear_prefix_cache(vt100_parser)


def _clear_prefix_cache(vt100_parser) -> None:
    # Vt100Parser 会缓存“某前缀是否还能匹配更长序列”，修改映射后需要清空。
    cache = getattr(vt100_parser, "_IS_PREFIX_OF_LONGER_MATCH_CACHE", None)
    if cache is not None:
        cache.clear()

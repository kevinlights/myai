"""终端行输入：TTY 下用 prompt_toolkit 正确处理中文等宽字符，非 TTY 回退到 input()。"""

from __future__ import annotations

import sys


def read_line(prompt: str, *, escape_cancels: bool = False) -> str:
    """读取一行输入。

    交互式终端中使用 prompt_toolkit，正确处理中文等宽字符的退格删除、光标移动与粘贴；
    管道、重定向或测试环境（非 TTY）回退到内置 input()。
    两条路径在 Ctrl-C / Ctrl-D 时分别抛出 KeyboardInterrupt / EOFError。
    prompt 中的 ANSI 颜色序列在 TTY 下由 prompt_toolkit 解析渲染。

    escape_cancels=True 时，单独按 ESC 会立即抛出 TaskCancelled（用于确认提示等
    任务执行期间的输入）；方向键等 ESC 序列仍由 prompt_toolkit 正常识别。
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return input(prompt)

    from prompt_toolkit import prompt as pt_prompt

    message = prompt
    if "\x1b" in prompt:
        from prompt_toolkit.formatted_text import ANSI

        message = ANSI(prompt)

    if not escape_cancels:
        return pt_prompt(message)

    from prompt_toolkit.application import get_app
    from prompt_toolkit.key_binding import KeyBindings

    from .cancel import TaskCancelled

    key_bindings = KeyBindings()

    @key_bindings.add("escape", eager=True)
    def _cancel(event) -> None:
        event.app.exit(exception=TaskCancelled())

    def _tune_timeouts() -> None:
        # 单独 ESC 无需等待默认的 1 秒；方向键等完整 ESC 序列仍会先被识别。
        app = get_app()
        app.timeoutlen = 0.05
        app.ttimeoutlen = 0.02

    return pt_prompt(message, key_bindings=key_bindings, pre_run=_tune_timeouts)

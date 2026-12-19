"""终端行输入：TTY 下用 prompt_toolkit 正确处理中文等宽字符，非 TTY 回退到 input()。"""

from __future__ import annotations

import sys


def read_line(prompt: str) -> str:
    """读取一行输入。

    交互式终端中使用 prompt_toolkit，正确处理中文等宽字符的退格删除、光标移动与粘贴；
    管道、重定向或测试环境（非 TTY）回退到内置 input()。
    两条路径在 Ctrl-C / Ctrl-D 时分别抛出 KeyboardInterrupt / EOFError。
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return input(prompt)

    from prompt_toolkit import prompt as pt_prompt

    return pt_prompt(prompt)

"""系统提示词：内置指令 + 工作目录下的 AGENTS.md。"""

from __future__ import annotations

import platform
from pathlib import Path

AGENTS_FILE = "AGENTS.md"

BASE_PROMPT = """You are an AI coding agent running in a terminal.

- Working directory: {cwd}
- Platform: {platform}
- You can inspect files, run commands and modify the workspace with the `bash` tool.
- Each `bash` call runs in a fresh, non-interactive shell in the working directory.
  State such as `cd` or exported variables does not persist between calls.
- Before any command runs, the user decides whether to approve it, cancel it, or cancel it
  and reply with guidance. If the user replies with guidance, all remaining queued commands
  are cancelled too; follow the user's direction instead of retrying the same command.

Be concise and direct. When you finish, summarize what you did."""


def load_agents_md(cwd: Path) -> str:
    """读取工作目录下的 AGENTS.md；不存在时返回空字符串。"""
    path = cwd / AGENTS_FILE
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip()


def build_system_prompt(cwd: Path) -> str:
    """组合系统提示词：内置指令 + AGENTS.md（存在且非空时）。"""
    sections = [BASE_PROMPT.format(cwd=cwd, platform=platform.system())]
    instructions = load_agents_md(cwd)
    if instructions:
        sections.append(f"# Project instructions (from {AGENTS_FILE})\n\n{instructions}")
    return "\n\n".join(sections)

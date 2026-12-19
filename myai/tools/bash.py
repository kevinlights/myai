"""bash 工具：在指定工作目录下执行 shell 命令。"""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path
from typing import Any

from .base import Tool, ToolError


class BashTool(Tool):
    name = "bash"
    description = (
        "Run a shell command with bash in the working directory. "
        "Each call starts a fresh, non-interactive shell (stdin is closed), "
        "so state such as `cd` or exported variables does not persist between calls. "
        "Returns the exit code, stdout and stderr."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The bash command to execute.",
            }
        },
        "required": ["command"],
        "additionalProperties": False,
    }
    requires_approval = True

    def __init__(self, cwd: Path, *, timeout: float = 120.0, max_output_chars: int = 20_000) -> None:
        self.cwd = Path(cwd).expanduser().resolve()
        if not self.cwd.is_dir():
            raise ValueError(f"工作目录不存在：{self.cwd}")
        if timeout <= 0:
            raise ValueError("timeout 必须大于 0")
        self.timeout = timeout
        self.max_output_chars = max_output_chars

    def validate(self, arguments: dict[str, Any]) -> None:
        self._command(arguments)

    def execute(self, arguments: dict[str, Any]) -> str:
        command = self._command(arguments)
        process = subprocess.Popen(
            ["bash", "-c", command],
            cwd=self.cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            self._kill(process)
            process.communicate()
            return f"Command timed out after {self.timeout:g}s and was terminated."
        except KeyboardInterrupt:
            self._kill(process)
            process.communicate()
            return "Command interrupted by user."
        return self._format(process.returncode, stdout, stderr)

    @staticmethod
    def _command(arguments: dict[str, Any]) -> str:
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ToolError("argument 'command' must be a non-empty string")
        return command

    @staticmethod
    def _kill(process: subprocess.Popen[str]) -> None:
        """结束整个进程组，避免留下子进程。"""
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _format(self, returncode: int, stdout: str, stderr: str) -> str:
        parts = [f"exit_code: {returncode}"]
        if stdout:
            parts.append(f"[stdout]\n{stdout.rstrip()}")
        if stderr:
            parts.append(f"[stderr]\n{stderr.rstrip()}")
        return _truncate("\n".join(parts), self.max_output_chars)


def _truncate(text: str, limit: int) -> str:
    """保留开头和结尾，中间用省略提示替代，避免输出占满上下文。"""
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    omitted = len(text) - limit
    tail_text = text[-tail:] if tail else ""
    return f"{text[:head]}\n... [{omitted} characters omitted] ...\n{tail_text}"

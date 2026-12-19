import os
import subprocess
import threading
import time

import pytest

from myai.cancel import CancelToken, TaskCancelled, cancellation_scope
from myai.tools.base import ToolError, parse_arguments
from myai.tools.bash import BashTool


def test_schema_and_approval_flag(tmp_path):
    tool = BashTool(tmp_path)
    schema = tool.schema()
    assert tool.name == "bash"
    assert tool.requires_approval is True
    assert schema["type"] == "function"
    function = schema["function"]
    assert function["name"] == "bash"
    assert function["parameters"]["required"] == ["command"]
    assert "command" in function["parameters"]["properties"]


def test_executes_command_in_cwd(tmp_path):
    result = BashTool(tmp_path).execute({"command": "pwd -P && echo hello"})
    assert "exit_code: 0" in result
    assert str(tmp_path.resolve()) in result
    assert "hello" in result


def test_captures_stdout_stderr_and_exit_code(tmp_path):
    result = BashTool(tmp_path).execute({"command": "echo out; echo err >&2; exit 3"})
    assert "exit_code: 3" in result
    assert "[stdout]\nout" in result
    assert "[stderr]\nerr" in result


def test_no_output(tmp_path):
    assert BashTool(tmp_path).execute({"command": "true"}) == "exit_code: 0"


def test_validation(tmp_path):
    tool = BashTool(tmp_path)
    for arguments in ({}, {"command": ""}, {"command": 1}, {"command": "   "}):
        with pytest.raises(ToolError):
            tool.validate(arguments)
        with pytest.raises(ToolError):
            tool.execute(arguments)


def test_parse_arguments():
    assert parse_arguments('{"command": "ls"}') == {"command": "ls"}
    assert parse_arguments("") == {}
    with pytest.raises(ToolError):
        parse_arguments("{not json")
    with pytest.raises(ToolError):
        parse_arguments("[1, 2]")


def test_timeout_terminates_command(tmp_path):
    tool = BashTool(tmp_path, timeout=0.5)
    start = time.monotonic()
    result = tool.execute({"command": "sleep 10"})
    assert "timed out" in result
    assert time.monotonic() - start < 5


def test_output_truncation(tmp_path):
    tool = BashTool(tmp_path, max_output_chars=120)
    result = tool.execute({"command": "printf 'a%.0s' {1..500}; printf 'END'"})
    assert result.startswith("exit_code: 0")
    assert "characters omitted" in result
    assert result.endswith("END")
    assert len(result) < 300


def test_stdin_is_closed(tmp_path):
    assert BashTool(tmp_path, timeout=2).execute({"command": "cat"}) == "exit_code: 0"


def test_invalid_constructor_args(tmp_path):
    with pytest.raises(ValueError):
        BashTool(tmp_path / "missing")
    with pytest.raises(ValueError):
        BashTool(tmp_path, timeout=0)


def test_cancel_token_aborts_running_command(tmp_path):
    token = CancelToken()

    def cancel_later():
        time.sleep(0.2)
        token.cancel()

    canceller = threading.Thread(target=cancel_later)
    canceller.start()
    start = time.monotonic()
    try:
        with cancellation_scope(token):
            with pytest.raises(TaskCancelled):
                BashTool(tmp_path, timeout=10).execute(
                    {"command": "sleep 10; touch should-not-exist"}
                )
    finally:
        canceller.join(timeout=1)

    assert time.monotonic() - start < 2
    assert not (tmp_path / "should-not-exist").exists()


def test_pre_cancelled_token_does_not_spawn_command(tmp_path):
    token = CancelToken()
    token.cancel()

    with cancellation_scope(token):
        with pytest.raises(TaskCancelled):
            BashTool(tmp_path).execute({"command": "touch nope"})

    assert not (tmp_path / "nope").exists()


def test_cancel_token_kills_child_process_group(tmp_path):
    token = CancelToken()
    pid_file = tmp_path / "child.pid"

    def cancel_when_started():
        deadline = time.monotonic() + 3
        while not pid_file.exists():
            if time.monotonic() > deadline:
                return
            time.sleep(0.01)
        token.cancel()

    canceller = threading.Thread(target=cancel_when_started)
    canceller.start()
    start = time.monotonic()
    try:
        with cancellation_scope(token):
            with pytest.raises(TaskCancelled):
                BashTool(tmp_path, timeout=20).execute(
                    {"command": "sleep 20 & echo $! > child.pid; wait"}
                )
    finally:
        canceller.join(timeout=1)

    assert time.monotonic() - start < 2
    pid = int(pid_file.read_text().strip())
    # 整个进程组被终止：后台子进程也应很快退出，不能继续跑满 20 秒。
    deadline = time.monotonic() + 2
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            alive = False
            break
        stat = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
        ).stdout.strip()
        if not stat or stat.startswith("Z"):
            alive = False
            break
        time.sleep(0.02)
    assert not alive

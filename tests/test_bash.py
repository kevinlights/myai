import time

import pytest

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

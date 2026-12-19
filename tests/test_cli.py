import copy
import json
import re

import pytest

import myai.cli as cli
from myai.approval import ApprovalDecision, DecisionKind
from myai.cancel import TaskCancelled
from myai.llm import ModelResponse, ToolCall
from myai.usage import TokenUsage


class FakeModel:
    def __init__(self, *responses):
        self._responses = list(responses)
        self.seen_messages = []

    def chat(self, messages, tools):
        self.seen_messages.append(copy.deepcopy(messages))
        return self._responses.pop(0)


class ApproveAll:
    def request(self, request):
        return ApprovalDecision(DecisionKind.APPROVE)


class FeedbackApprover:
    def __init__(self, text):
        self.text = text

    def request(self, request):
        return ApprovalDecision(DecisionKind.FEEDBACK, self.text)


def patch_runtime(monkeypatch, model, approver_factory):
    monkeypatch.setattr(cli, "OpenAIChatClient", lambda config: model)
    monkeypatch.setattr(cli, "ConsoleApprover", lambda **kwargs: approver_factory())


def test_missing_config_returns_error(tmp_path, capsys):
    code = cli.main(["--config", str(tmp_path / "missing.toml")])
    assert code == 2
    assert "配置错误" in capsys.readouterr().err


def test_missing_cwd_returns_error(tmp_path, capsys):
    code = cli.main(["--cwd", str(tmp_path / "nope")])
    assert code == 2
    assert "工作目录不存在" in capsys.readouterr().err


def test_cwd_config_file_is_discovered(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    elsewhere = tmp_path / "elsewhere"
    project.mkdir()
    elsewhere.mkdir()
    fake_model = FakeModel(ModelResponse(content="配置生效"))
    patch_runtime(monkeypatch, fake_model, ApproveAll)
    (project / "myai.toml").write_text(
        'default_model = "local"\n\n[models.local]\nmodel = "local-model"\n'
        'base_url = "http://127.0.0.1:1/v1"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(elsewhere)  # 进程当前目录并不是 --cwd

    code = cli.main(["--cwd", str(project), "--prompt", "hi"])

    out = capsys.readouterr().out
    assert code == 0
    assert "配置生效" in out


def test_unknown_profile_returns_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "myai.toml").write_text('[models.a]\nmodel = "m"\n', encoding="utf-8")
    code = cli.main(["--profile", "b"])
    assert code == 2
    assert "未找到模型配置" in capsys.readouterr().err


def test_one_shot_runs_tool_and_uses_agents_md(tmp_path, monkeypatch, capsys):
    (tmp_path / "AGENTS.md").write_text("PROJECT RULES", encoding="utf-8")
    fake_model = FakeModel(
        ModelResponse(
            tool_calls=(ToolCall("c1", "bash", json.dumps({"command": "echo from-tool"})),)
        ),
        ModelResponse(content="最终答案"),
    )
    patch_runtime(monkeypatch, fake_model, ApproveAll)
    monkeypatch.chdir(tmp_path)

    code = cli.main(["--cwd", str(tmp_path), "--prompt", "开始"])

    captured = capsys.readouterr()
    assert code == 0
    assert "最终答案" in captured.out
    first_messages = fake_model.seen_messages[0]
    assert first_messages[0]["role"] == "system"
    assert "PROJECT RULES" in first_messages[0]["content"]
    tool_message = [m for m in fake_model.seen_messages[1] if m["role"] == "tool"][0]
    assert "from-tool" in tool_message["content"]


def test_one_shot_feedback_cancels_and_replies_to_ai(tmp_path, monkeypatch, capsys):
    fake_model = FakeModel(
        ModelResponse(
            tool_calls=(ToolCall("c1", "bash", json.dumps({"command": "touch marker"})),)
        ),
        ModelResponse(content="收到反馈，已取消"),
    )
    patch_runtime(monkeypatch, fake_model, lambda: FeedbackApprover("不要执行这个命令"))
    monkeypatch.chdir(tmp_path)

    code = cli.main(["--cwd", str(tmp_path), "--prompt", "开始"])

    captured = capsys.readouterr()
    assert code == 0
    assert "收到反馈，已取消" in captured.out
    assert not (tmp_path / "marker").exists()
    tool_message = [m for m in fake_model.seen_messages[1] if m["role"] == "tool"][0]
    assert "不要执行这个命令" in tool_message["content"]


def test_repl_runs_turns_reset_and_exit(tmp_path, monkeypatch, capsys):
    fake_model = FakeModel(ModelResponse(content="第一轮回复"), ModelResponse(content="第二轮回复"))
    patch_runtime(monkeypatch, fake_model, ApproveAll)
    monkeypatch.chdir(tmp_path)
    inputs = iter(["你好", "/reset", "再见", "/exit"])
    monkeypatch.setattr(cli, "read_line", lambda prompt="": next(inputs))

    code = cli.main(["--cwd", str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "🤖 AI › 第一轮回复" in out
    assert "已清空对话上下文" in out
    assert "🤖 AI › 第二轮回复" in out
    # /reset 之后历史里只剩 system 与本轮 user 消息
    assert [m["role"] for m in fake_model.seen_messages[1]] == ["system", "user"]


def test_repl_exits_on_eof(tmp_path, monkeypatch):
    patch_runtime(monkeypatch, FakeModel(), ApproveAll)
    monkeypatch.chdir(tmp_path)

    def eof(prompt=""):
        raise EOFError

    monkeypatch.setattr(cli, "read_line", eof)
    assert cli.main(["--cwd", str(tmp_path)]) == 0


def test_cli_params_without_config_file(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_CONTEXT_WINDOW"):
        monkeypatch.delenv(name, raising=False)
    seen = []

    def factory(config):
        seen.append(config)
        return FakeModel(ModelResponse(content="ok"))

    monkeypatch.setattr(cli, "OpenAIChatClient", factory)
    monkeypatch.setattr(cli, "ConsoleApprover", lambda **kwargs: ApproveAll())

    code = cli.main(
        [
            "--cwd", str(project),
            "--model", "my-model",
            "--url", "http://localhost:8000/v1",
            "--api-key", "sk-x",
            "--context-window", "32768",
            "--prompt", "hi",
        ]
    )

    assert code == 0
    config = seen[0]
    assert config.name == "default"
    assert config.model == "my-model"
    assert config.base_url == "http://localhost:8000/v1"
    assert config.api_key == "sk-x"
    assert config.context_window == 32768


def test_cli_overrides_profile_config_and_shows_usage(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    project.mkdir()
    (project / "myai.toml").write_text(
        'default_model = "base"\n\n'
        '[models.base]\nmodel = "base-model"\nbase_url = "http://base/v1"\n'
        'api_key = "base-key"\ncontext_window = 1000\n\n'
        '[models.other]\nmodel = "other-model"\nbase_url = "http://other/v1"\n'
        'api_key_env = "OTHER_KEY"\ncontext_window = 2000\n',
        encoding="utf-8",
    )
    seen = []
    fake = FakeModel(ModelResponse(content="ok", usage=TokenUsage(100, 20, 120)))

    def factory(config):
        seen.append(config)
        return fake

    monkeypatch.setattr(cli, "OpenAIChatClient", factory)
    monkeypatch.setattr(cli, "ConsoleApprover", lambda **kwargs: ApproveAll())

    code = cli.main(
        [
            "--cwd", str(project),
            "--profile", "other",
            "--model", "override-model",
            "--base-url", "http://override/v1",
            "--api-key", "override-key",
            "--context-window", "8192",
            "--prompt", "hi",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    config = seen[0]
    assert config.name == "other"
    assert config.model == "override-model"
    assert config.base_url == "http://override/v1"
    assert config.api_key == "override-key"
    assert config.context_window == 8192
    assert "ok" in captured.out
    assert "上下文 120 / 8,192 tokens（1.5%）" in captured.err
    assert "累计 120 tokens（输入 100 / 输出 20）" in captured.err


def test_profile_and_api_key_env_override(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "myai.toml").write_text(
        'default_model = "a"\n\n'
        '[models.a]\nmodel = "m-a"\napi_key = "key-a"\nbase_url = "http://a/v1"\n\n'
        '[models.b]\nmodel = "m-b"\napi_key_env = "KEY_B"\nbase_url = "http://b/v1"\n'
        "context_window = 4096\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("KEY_B", "key-b")
    monkeypatch.setenv("MY_KEY", "from-my-key")
    seen = []

    def factory(config):
        seen.append(config)
        return FakeModel(ModelResponse(content="ok"))

    monkeypatch.setattr(cli, "OpenAIChatClient", factory)
    monkeypatch.setattr(cli, "ConsoleApprover", lambda **kwargs: ApproveAll())

    assert cli.main(["--cwd", str(project), "--profile", "b", "--prompt", "hi"]) == 0
    config = seen[-1]
    assert config.name == "b"
    assert config.model == "m-b"
    assert config.api_key == "key-b"
    assert config.base_url == "http://b/v1"
    assert config.context_window == 4096

    assert cli.main(
        ["--cwd", str(project), "--profile", "b", "--api-key-env", "MY_KEY", "--prompt", "hi"]
    ) == 0
    assert seen[-1].api_key == "from-my-key"
    assert seen[-1].model == "m-b"


def test_api_key_env_missing_errors(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.delenv("MISSING_KEY", raising=False)

    code = cli.main(["--cwd", str(project), "--api-key-env", "MISSING_KEY", "--prompt", "hi"])

    assert code == 2
    assert "MISSING_KEY" in capsys.readouterr().err


def test_api_key_and_api_key_env_are_mutually_exclusive():
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--api-key", "a", "--api-key-env", "B"])
    assert excinfo.value.code == 2


def test_empty_override_values_are_rejected(tmp_path, capsys):
    project = tmp_path / "project"
    project.mkdir()
    assert cli.main(["--cwd", str(project), "--model", "  ", "--prompt", "hi"]) == 2
    assert "--model 不能为空" in capsys.readouterr().err
    assert cli.main(["--cwd", str(project), "--base-url", " ", "--prompt", "hi"]) == 2
    assert "--base-url 不能为空" in capsys.readouterr().err


def test_repl_shows_usage_after_turn_and_with_command(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    project.mkdir()
    fake_model = FakeModel(
        ModelResponse(content="第一轮", usage=TokenUsage(800, 200, 1000)),
        ModelResponse(content="第二轮", usage=TokenUsage(1500, 300, 1800)),
    )
    patch_runtime(monkeypatch, fake_model, ApproveAll)
    inputs = iter(["你好", "/usage", "再来", "/usage", "/exit"])
    monkeypatch.setattr(cli, "read_line", lambda prompt="": next(inputs))

    code = cli.main(["--cwd", str(project), "--context-window", "10000"])

    out = capsys.readouterr().out
    assert code == 0
    assert "上下文窗口 10,000" in out
    first = "上下文 1,000 / 10,000 tokens（10.0%） · 累计 1,000 tokens（输入 800 / 输出 200）"
    second = "上下文 1,800 / 10,000 tokens（18.0%） · 累计 2,800 tokens（输入 2,300 / 输出 500）"
    assert out.count(first) == 2  # 第一轮回答后 + /usage
    assert out.count(second) == 2  # 第二轮回答后 + /usage
    assert out.count("上下文用量：") == 4


def _clear_openai_env(monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_CONTEXT_WINDOW"):
        monkeypatch.delenv(name, raising=False)


def test_one_shot_prints_thinking_summary_to_stderr_not_stdout(
    tmp_path, monkeypatch, capsys
):
    _clear_openai_env(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    fake_model = FakeModel(
        ModelResponse(
            content="答案",
            reasoning="推理过程",
            usage=TokenUsage(30, 10, 40),
        )
    )
    patch_runtime(monkeypatch, fake_model, ApproveAll)

    code = cli.main(
        [
            "--cwd", str(project),
            "--model", "m",
            "--api-key", "k",
            "--context-window", "1000",
            "--prompt", "hi",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "答案\n"
    assert "💭 思考完成" in captured.err
    assert "思考 4 字" in captured.err
    assert "tokens 30 输入 / 10 输出" in captured.err
    assert "📊 上下文用量：上下文 40 / 1,000 tokens（4.0%）" in captured.err


def test_repl_prints_pretty_banner_thinking_summary_and_answer(
    tmp_path, monkeypatch, capsys
):
    _clear_openai_env(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    fake_model = FakeModel(
        ModelResponse(content="你好呀", reasoning="abcde", usage=TokenUsage(12, 5, 17))
    )
    patch_runtime(monkeypatch, fake_model, ApproveAll)
    inputs = iter(["hi", "/exit"])
    monkeypatch.setattr(cli, "read_line", lambda prompt="": next(inputs))

    code = cli.main(["--cwd", str(project), "--context-window", "1000", "--color", "never"])

    out = capsys.readouterr().out
    assert code == 0
    assert "🤖 myai" in out
    assert "📁 工作目录" in out
    assert "💡" in out
    assert "💭 思考完成" in out
    assert "思考 5 字" in out
    assert "🤖 AI › 你好呀" in out
    assert "📊 上下文用量：" in out
    assert "\x1b[" not in out


def test_color_always_and_never_control_ansi_output(tmp_path, monkeypatch, capsys):
    _clear_openai_env(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    patch_runtime(monkeypatch, FakeModel(ModelResponse(content="ok")), ApproveAll)
    base = ["--cwd", str(project), "--model", "m", "--api-key", "k", "--prompt", "hi"]

    assert cli.main([*base, "--color", "always"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "ok\n"
    assert "\x1b[" in captured.err

    patch_runtime(monkeypatch, FakeModel(ModelResponse(content="ok")), ApproveAll)
    assert cli.main([*base, "--color", "never"]) == 0
    captured = capsys.readouterr()
    assert "\x1b[" not in captured.out
    assert "\x1b[" not in captured.err


def test_cli_wires_style_into_approval_prompt(tmp_path, monkeypatch, capsys):
    import myai.approval as approval

    _clear_openai_env(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    fake_model = FakeModel(
        ModelResponse(
            tool_calls=(ToolCall("c1", "bash", json.dumps({"command": "echo hi"})),)
        ),
        ModelResponse(content="完成"),
    )
    monkeypatch.setattr(cli, "OpenAIChatClient", lambda config: fake_model)
    prompts = []
    monkeypatch.setattr(approval, "read_line", lambda prompt: prompts.append(prompt) or "y")

    code = cli.main(
        [
            "--cwd", str(project),
            "--model", "m",
            "--api-key", "k",
            "--color", "always",
            "--prompt", "hi",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert "需要确认" in captured.out
    assert "⚠️" in captured.out
    assert "🔧" in captured.out
    assert "\x1b[" in captured.out
    assert len(prompts) == 1 and "\x1b[" in prompts[0]


class CancelThenAnswerModel:
    def __init__(self):
        self.calls = []
        self.cancelled_once = False

    def chat(self, messages, tools):
        self.calls.append(copy.deepcopy(messages))
        if not self.cancelled_once:
            self.cancelled_once = True
            raise TaskCancelled()
        return ModelResponse(content="恢复正常")


def test_one_shot_shows_last_three_tool_output_lines_and_exit_code_in_gray(
    tmp_path, monkeypatch, capsys
):
    _clear_openai_env(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    command = "printf 'line1\\nline2\\nline3\\nline4\\nline5\\n'; exit 3"
    model = FakeModel(
        ModelResponse(
            tool_calls=(ToolCall("c1", "bash", json.dumps({"command": command})),)
        ),
        ModelResponse(content="完成"),
    )
    patch_runtime(monkeypatch, model, ApproveAll)

    code = cli.main(
        [
            "--cwd", str(project),
            "--model", "m",
            "--api-key", "k",
            "--prompt", "hi",
            "--color", "always",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "完成\n"
    assert "\x1b[90m  🔧 bash · exit_code: 3\x1b[0m" in captured.err
    assert "\x1b[90m    line3\x1b[0m" in captured.err
    assert "\x1b[90m    line4\x1b[0m" in captured.err
    assert "\x1b[90m    line5\x1b[0m" in captured.err
    assert "line1" not in captured.err
    assert "line2" not in captured.err


def _run_tool_preview(tmp_path, monkeypatch, capsys, extra_args=(), toml_text=None):
    _clear_openai_env(monkeypatch)
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    if toml_text is not None:
        (project / "myai.toml").write_text(toml_text, encoding="utf-8")
    command = "printf 'line1\\nline2\\nline3\\nline4\\nline5\\n'"
    model = FakeModel(
        ModelResponse(
            tool_calls=(ToolCall("c1", "bash", json.dumps({"command": command})),)
        ),
        ModelResponse(content="完成"),
    )
    patch_runtime(monkeypatch, model, ApproveAll)
    args = [
        "--cwd", str(project),
        "--model", "m",
        "--api-key", "k",
        "--prompt", "hi",
        "--color", "never",
        *extra_args,
    ]
    code = cli.main(args)
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "完成\n"
    assert "\x1b[" not in captured.err
    return captured.err


def test_tool_output_lines_cli_flag_controls_preview(tmp_path, monkeypatch, capsys):
    err = _run_tool_preview(tmp_path, monkeypatch, capsys, ["--tool-output-lines", "2"])
    assert "  🔧 bash · exit_code: 0" in err
    assert "line4" in err and "line5" in err
    assert "line2" not in err and "line3" not in err

    err = _run_tool_preview(tmp_path, monkeypatch, capsys, ["--tool-output-lines", "0"])
    assert "  🔧 bash · exit_code: 0" in err
    assert "line5" not in err


def test_tool_output_lines_toml_config_controls_preview(tmp_path, monkeypatch, capsys):
    toml_text = (
        'tool_output_lines = 4\n'
        'default_model = "m"\n\n'
        '[models.m]\nmodel = "m"\nbase_url = "http://localhost:1/v1"\n'
        'api_key = "k"\n'
    )
    err = _run_tool_preview(
        tmp_path, monkeypatch, capsys, toml_text=toml_text
    )
    assert "  🔧 bash · exit_code: 0" in err
    assert "line2" in err and "line5" in err
    assert "line1" not in err

    # 命令行参数优先于 myai.toml
    err = _run_tool_preview(
        tmp_path,
        monkeypatch,
        capsys,
        extra_args=["--tool-output-lines", "1"],
        toml_text=toml_text,
    )
    assert "line5" in err
    assert "line1" not in err and "line2" not in err and "line3" not in err and "line4" not in err


def test_tool_output_lines_negative_rejected_by_argparse():
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--tool-output-lines=-1", "--prompt", "hi"])
    assert excinfo.value.code == 2


def test_repl_cancelled_task_shows_message_and_continues(tmp_path, monkeypatch, capsys):
    _clear_openai_env(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    model = CancelThenAnswerModel()
    patch_runtime(monkeypatch, model, ApproveAll)
    inputs = iter(["第一次", "第二次", "/exit"])
    monkeypatch.setattr(cli, "read_line", lambda prompt="": next(inputs))

    code = cli.main(
        ["--cwd", str(project), "--model", "m", "--api-key", "k", "--color", "never"]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert "🚫 思考已取消" in captured.out
    assert "🚫 已取消当前任务。" in captured.err
    assert "🤖 AI › 恢复正常" in captured.out
    assert len(model.calls) == 2
    second_request = model.calls[1]
    assert [m["role"] for m in second_request] == ["system", "user"]
    assert second_request[-1]["content"] == "第二次"
    # 被取消的首轮 user 消息不应留在上下文中。
    assert all("第一次" not in (m.get("content") or "") for m in second_request)


def test_one_shot_cancelled_task_returns_130_without_stdout(tmp_path, monkeypatch, capsys):
    _clear_openai_env(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    patch_runtime(monkeypatch, CancelThenAnswerModel(), ApproveAll)

    code = cli.main(
        [
            "--cwd", str(project),
            "--model", "m",
            "--api-key", "k",
            "--prompt", "hi",
            "--color", "never",
        ]
    )

    captured = capsys.readouterr()
    assert code == 130
    assert captured.out == ""
    assert "🚫 思考已取消" in captured.err
    assert "🚫 已取消当前任务。" in captured.err


_SESSION_ID_RE = re.compile(r"myai --resume ([0-9a-f]{8})")


def _extract_session_id(text):
    match = _SESSION_ID_RE.search(text)
    assert match, text
    return match.group(1)


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_repl_creates_session_jsonl_and_prints_resume_hint(
    tmp_path, monkeypatch, capsys
):
    _clear_openai_env(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    session_dir = tmp_path / "sessions"
    model = FakeModel(ModelResponse(content="第一轮回复"))
    patch_runtime(monkeypatch, model, ApproveAll)
    inputs = iter(["你好", "/exit"])
    monkeypatch.setattr(cli, "read_line", lambda prompt="": next(inputs))

    code = cli.main(
        [
            "--cwd", str(project),
            "--session-dir", str(session_dir),
            "--model", "m",
            "--api-key", "k",
            "--color", "never",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    sid = _extract_session_id(captured.out)
    assert f"🔖 会话 {sid}" in captured.out
    assert f"🔖 恢复会话：myai --resume {sid}" in captured.out
    assert "已恢复会话" not in captured.out

    path = session_dir / f"{sid}.jsonl"
    assert path.is_file()
    events = _read_jsonl(path)
    assert events[0]["type"] == "meta"
    assert events[0]["session_id"] == sid
    assert events[0]["cwd"] == str(project.resolve())
    assert events[0]["model"] == "m"
    assert [e["message"] for e in events[1:]] == [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "第一轮回复"},
    ]


def test_session_dir_env_is_used_and_one_shot_keeps_stdout_clean(
    tmp_path, monkeypatch, capsys
):
    _clear_openai_env(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    session_dir = tmp_path / "sessions"  # 由 conftest 注入 MYAI_SESSION_DIR
    monkeypatch.setenv("MYAI_SESSION_DIR", str(session_dir))
    patch_runtime(monkeypatch, FakeModel(ModelResponse(content="答案")), ApproveAll)

    code = cli.main(
        [
            "--cwd", str(project),
            "--model", "m",
            "--api-key", "k",
            "--prompt", "hi",
            "--color", "never",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "答案\n"
    sid = _extract_session_id(captured.err)
    assert f"myai --resume {sid}" in captured.err
    assert (session_dir / f"{sid}.jsonl").is_file()


def test_resume_restores_history_and_cwd(tmp_path, monkeypatch, capsys):
    _clear_openai_env(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    session_dir = tmp_path / "sessions"

    patch_runtime(monkeypatch, FakeModel(ModelResponse(content="第一轮")), ApproveAll)
    inputs = iter(["你好", "/exit"])
    monkeypatch.setattr(cli, "read_line", lambda prompt="": next(inputs))
    assert cli.main(
        [
            "--cwd", str(project),
            "--session-dir", str(session_dir),
            "--model", "m",
            "--api-key", "k",
            "--color", "never",
        ]
    ) == 0
    sid = _extract_session_id(capsys.readouterr().out)

    # 恢复时无需 --cwd，也不在会话原目录启动：应使用会话记录的 cwd 与历史。
    monkeypatch.chdir(other)
    model = FakeModel(
        ModelResponse(
            tool_calls=(
                ToolCall("c1", "bash", json.dumps({"command": "pwd"})),
            )
        ),
        ModelResponse(content="第二轮"),
    )
    patch_runtime(monkeypatch, model, ApproveAll)
    inputs = iter(["继续", "/exit"])
    monkeypatch.setattr(cli, "read_line", lambda prompt="": next(inputs))
    code = cli.main(
        [
            "--resume", sid,
            "--session-dir", str(session_dir),
            "--model", "m",
            "--api-key", "k",
            "--color", "never",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert f"🔖 已恢复会话 {sid}（2 条历史消息）" in captured.out
    assert f"📁 工作目录 {project.resolve()}" in captured.out
    assert f"myai --resume {sid}" in captured.out
    assert model.seen_messages[0][0]["role"] == "system"
    assert model.seen_messages[0][1:] == [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "第一轮"},
        {"role": "user", "content": "继续"},
    ]
    tool_result = model.seen_messages[1][-1]
    assert tool_result["role"] == "tool"
    assert str(project.resolve()) in tool_result["content"]

    events = _read_jsonl(session_dir / f"{sid}.jsonl")
    messages = [e["message"] for e in events if e["type"] == "message"]
    assert [m["role"] for m in messages] == [
        "user", "assistant", "user", "assistant", "tool", "assistant"
    ]
    assert messages[-1] == {"role": "assistant", "content": "第二轮"}


def test_resume_keeps_one_shot_stdout_clean_and_restores_history(
    tmp_path, monkeypatch, capsys
):
    _clear_openai_env(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    session_dir = tmp_path / "sessions"

    patch_runtime(monkeypatch, FakeModel(ModelResponse(content="答案")), ApproveAll)
    assert cli.main(
        [
            "--cwd", str(project),
            "--session-dir", str(session_dir),
            "--model", "m",
            "--api-key", "k",
            "--prompt", "旧问题",
            "--color", "never",
        ]
    ) == 0
    first = capsys.readouterr()
    assert first.out == "答案\n"
    sid = _extract_session_id(first.err)

    model = FakeModel(ModelResponse(content="新答案"))
    patch_runtime(monkeypatch, model, ApproveAll)
    code = cli.main(
        [
            "--resume", sid,
            "--session-dir", str(session_dir),
            "--model", "m",
            "--api-key", "k",
            "--prompt", "新问题",
            "--color", "never",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "新答案\n"
    assert f"myai --resume {sid}" in captured.err
    assert model.seen_messages[0][1:] == [
        {"role": "user", "content": "旧问题"},
        {"role": "assistant", "content": "答案"},
        {"role": "user", "content": "新问题"},
    ]


def test_repl_reset_is_persisted_for_resume(tmp_path, monkeypatch, capsys):
    _clear_openai_env(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    session_dir = tmp_path / "sessions"
    patch_runtime(
        monkeypatch,
        FakeModel(ModelResponse(content="旧回答"), ModelResponse(content="新回答")),
        ApproveAll,
    )
    inputs = iter(["旧问题", "/reset", "新问题", "/exit"])
    monkeypatch.setattr(cli, "read_line", lambda prompt="": next(inputs))

    assert cli.main(
        [
            "--cwd", str(project),
            "--session-dir", str(session_dir),
            "--model", "m",
            "--api-key", "k",
            "--color", "never",
        ]
    ) == 0
    sid = _extract_session_id(capsys.readouterr().out)
    events = _read_jsonl(session_dir / f"{sid}.jsonl")
    assert any(e["type"] == "reset" for e in events)

    model = FakeModel(ModelResponse(content="继续回答"))
    patch_runtime(monkeypatch, model, ApproveAll)
    inputs = iter(["继续", "/exit"])
    monkeypatch.setattr(cli, "read_line", lambda prompt="": next(inputs))
    assert cli.main(
        [
            "--resume", sid,
            "--session-dir", str(session_dir),
            "--model", "m",
            "--api-key", "k",
            "--color", "never",
        ]
    ) == 0
    captured = capsys.readouterr()
    assert f"已恢复会话 {sid}（2 条历史消息）" in captured.out
    assert model.seen_messages[0][1:] == [
        {"role": "user", "content": "新问题"},
        {"role": "assistant", "content": "新回答"},
        {"role": "user", "content": "继续"},
    ]


def test_resume_errors_for_invalid_missing_and_corrupt_session(
    tmp_path, monkeypatch, capsys
):
    project = tmp_path / "project"
    project.mkdir()
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    base = [
        "--cwd", str(project),
        "--session-dir", str(session_dir),
        "--model", "m",
        "--api-key", "k",
        "--prompt", "hi",
    ]

    assert cli.main([*base, "--resume", "../escape"]) == 2
    assert "会话错误" in capsys.readouterr().err

    assert cli.main([*base, "--resume", "deadbeef"]) == 2
    assert "未找到会话" in capsys.readouterr().err

    (session_dir / "badjson.jsonl").write_text("{broken\n", encoding="utf-8")
    assert cli.main([*base, "--resume", "badjson"]) == 2
    assert "会话文件损坏" in capsys.readouterr().err

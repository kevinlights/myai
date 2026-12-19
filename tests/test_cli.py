import copy
import json

import myai.cli as cli
from myai.approval import ApprovalDecision, DecisionKind
from myai.llm import ModelResponse, ToolCall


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
    monkeypatch.setattr(cli, "ConsoleApprover", approver_factory)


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


def test_unknown_model_returns_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "myai.toml").write_text('[models.a]\nmodel = "m"\n', encoding="utf-8")
    code = cli.main(["--model", "b"])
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
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    code = cli.main(["--cwd", str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "AI > 第一轮回复" in out
    assert "已清空对话上下文" in out
    assert "AI > 第二轮回复" in out
    # /reset 之后历史里只剩 system 与本轮 user 消息
    assert [m["role"] for m in fake_model.seen_messages[1]] == ["system", "user"]


def test_repl_exits_on_eof(tmp_path, monkeypatch):
    patch_runtime(monkeypatch, FakeModel(), ApproveAll)
    monkeypatch.chdir(tmp_path)

    def eof(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    assert cli.main(["--cwd", str(tmp_path)]) == 0

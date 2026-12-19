import copy
import json

import pytest

from myai.agent import Agent, MaxTurnsExceeded
from myai.approval import ApprovalDecision, DecisionKind
from myai.llm import ModelResponse, ToolCall
from myai.tools.base import Tool
from myai.tools.bash import BashTool
from myai.usage import TokenUsage


class FakeModel:
    def __init__(self, *responses: ModelResponse):
        self._responses = list(responses)
        self.calls: list[tuple[list[dict], list[dict]]] = []

    def chat(self, messages, tools):
        self.calls.append((copy.deepcopy(messages), list(tools)))
        if not self._responses:
            raise AssertionError("FakeModel received more calls than expected")
        return self._responses.pop(0)


class FakeApprover:
    def __init__(self, *decisions: ApprovalDecision):
        self._decisions = list(decisions)
        self.requests = []

    def request(self, request):
        self.requests.append(request)
        if not self._decisions:
            raise AssertionError("FakeApprover received more requests than expected")
        return self._decisions.pop(0)


class InterruptingTool(Tool):
    name = "interrupt"
    description = "raises KeyboardInterrupt"
    parameters = {"type": "object", "properties": {}}

    def execute(self, arguments):
        raise KeyboardInterrupt


class FailingTool(Tool):
    name = "failing"
    description = "always raises"
    parameters = {"type": "object", "properties": {}}

    def execute(self, arguments):
        raise RuntimeError("boom")


def call(command, call_id="call_1", name="bash"):
    return ModelResponse(
        tool_calls=(
            ToolCall(id=call_id, name=name, arguments=json.dumps({"command": command})),
        )
    )


def raw_call(arguments, call_id="call_1", name="bash"):
    return ModelResponse(tool_calls=(ToolCall(id=call_id, name=name, arguments=arguments),))


def test_approve_executes_and_returns_final_answer(tmp_path):
    model = FakeModel(call("echo approved > marker.txt"), ModelResponse(content="全部完成"))
    approver = FakeApprover(ApprovalDecision(DecisionKind.APPROVE))
    agent = Agent(model, [BashTool(tmp_path)], approver, system_prompt="你是助手")

    answer = agent.run("创建文件")

    assert answer == "全部完成"
    assert (tmp_path / "marker.txt").read_text().strip() == "approved"
    assert len(approver.requests) == 1
    assert approver.requests[0].tool_name == "bash"
    assert approver.requests[0].arguments == {"command": "echo approved > marker.txt"}

    history = agent.history
    assert history[0] == {"role": "system", "content": "你是助手"}
    assert history[1] == {"role": "user", "content": "创建文件"}
    assert history[2]["role"] == "assistant"
    assert history[2]["content"] is None
    assert history[2]["tool_calls"][0]["id"] == "call_1"
    assert history[3]["role"] == "tool"
    assert history[3]["tool_call_id"] == "call_1"
    assert "exit_code: 0" in history[3]["content"]
    assert "approved" not in history[3]["content"]  # 重定向到文件，不应出现在输出中
    assert history[4] == {"role": "assistant", "content": "全部完成"}

    second_messages, second_tools = model.calls[1]
    assert second_messages[3]["role"] == "tool"
    assert second_tools[0]["function"]["name"] == "bash"


def test_cancel_does_not_execute(tmp_path):
    model = FakeModel(call("touch should-not-exist"), ModelResponse(content="已取消"))
    approver = FakeApprover(ApprovalDecision(DecisionKind.CANCEL))
    agent = Agent(model, [BashTool(tmp_path)], approver)

    assert agent.run("创建文件") == "已取消"
    assert not (tmp_path / "should-not-exist").exists()
    tool_message = agent.history[2]
    assert tool_message["role"] == "tool"
    assert "cancelled" in tool_message["content"]
    assert "not executed" in tool_message["content"]


def test_feedback_cancels_and_replies_to_model(tmp_path):
    feedback = "不要创建文件，改成打印 hello"
    model = FakeModel(call("touch should-not-exist"), ModelResponse(content="好的"))
    approver = FakeApprover(ApprovalDecision(DecisionKind.FEEDBACK, feedback))
    agent = Agent(model, [BashTool(tmp_path)], approver)

    assert agent.run("创建文件") == "好的"
    assert not (tmp_path / "should-not-exist").exists()

    tool_message = agent.history[2]
    assert feedback in tool_message["content"]
    second_messages = model.calls[1][0]
    assert second_messages[2]["tool_call_id"] == "call_1"
    assert feedback in second_messages[2]["content"]


def test_model_can_continue_with_new_command_after_feedback(tmp_path):
    model = FakeModel(
        call("touch wrong.txt", call_id="call_1"),
        call("echo right > right.txt", call_id="call_2"),
        ModelResponse(content="好了"),
    )
    approver = FakeApprover(
        ApprovalDecision(DecisionKind.FEEDBACK, "改成写入 right.txt"),
        ApprovalDecision(DecisionKind.APPROVE),
    )
    agent = Agent(model, [BashTool(tmp_path)], approver)

    assert agent.run("写文件") == "好了"
    assert not (tmp_path / "wrong.txt").exists()
    assert (tmp_path / "right.txt").read_text().strip() == "right"
    assert len(approver.requests) == 2
    assert approver.requests[1].arguments == {"command": "echo right > right.txt"}


def test_multiple_tool_calls_in_one_response(tmp_path):
    response = ModelResponse(
        tool_calls=(
            ToolCall("c1", "bash", json.dumps({"command": "printf a"})),
            ToolCall("c2", "bash", json.dumps({"command": "printf b"})),
        )
    )
    model = FakeModel(response, ModelResponse(content="done"))
    approver = FakeApprover(
        ApprovalDecision(DecisionKind.APPROVE), ApprovalDecision(DecisionKind.APPROVE)
    )
    agent = Agent(model, [BashTool(tmp_path)], approver)

    assert agent.run("go") == "done"
    tool_messages = [m for m in agent.history if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c1", "c2"]
    assert tool_messages[0]["content"].endswith("[stdout]\na")
    assert tool_messages[1]["content"].endswith("[stdout]\nb")


def test_unknown_tool_is_reported_without_approval(tmp_path):
    model = FakeModel(
        raw_call(json.dumps({"command": "ls"}), name="write_file"),
        ModelResponse(content="ok"),
    )
    approver = FakeApprover()
    agent = Agent(model, [BashTool(tmp_path)], approver)

    assert agent.run("x") == "ok"
    assert approver.requests == []
    assert "unknown tool 'write_file'" in agent.history[2]["content"]


def test_invalid_json_arguments_are_reported_without_approval(tmp_path):
    model = FakeModel(raw_call("{not json"), ModelResponse(content="ok"))
    approver = FakeApprover()
    agent = Agent(model, [BashTool(tmp_path)], approver)

    assert agent.run("x") == "ok"
    assert approver.requests == []
    assert "invalid JSON arguments" in agent.history[2]["content"]


def test_invalid_tool_arguments_are_reported_without_approval(tmp_path):
    model = FakeModel(raw_call("{}"), ModelResponse(content="ok"))
    approver = FakeApprover()
    agent = Agent(model, [BashTool(tmp_path)], approver)

    assert agent.run("x") == "ok"
    assert approver.requests == []
    assert "command" in agent.history[2]["content"]


def test_unexpected_tool_exception_becomes_error_result():
    model = FakeModel(raw_call("{}", name="failing"), ModelResponse(content="recovered"))
    agent = Agent(model, [FailingTool()], FakeApprover())

    assert agent.run("x") == "recovered"
    assert "RuntimeError: boom" in agent.history[2]["content"]


def test_max_turns_exceeded_keeps_history_valid(tmp_path):
    model = FakeModel(call("true"), call("true", call_id="c2"))
    approver = FakeApprover(
        ApprovalDecision(DecisionKind.APPROVE), ApprovalDecision(DecisionKind.APPROVE)
    )
    agent = Agent(model, [BashTool(tmp_path)], approver, max_turns=2)

    with pytest.raises(MaxTurnsExceeded):
        agent.run("loop")

    history = agent.history
    tool_ids = [m["tool_call_id"] for m in history if m["role"] == "tool"]
    call_ids = [
        c["id"]
        for m in history
        if m["role"] == "assistant"
        for c in m.get("tool_calls", [])
    ]
    assert tool_ids == call_ids == ["call_1", "c2"]


def test_interrupt_during_tool_still_completes_history(tmp_path):
    response = ModelResponse(
        tool_calls=(
            ToolCall("c1", "interrupt", "{}"),
            ToolCall("c2", "bash", json.dumps({"command": "touch nope"})),
        )
    )
    agent = Agent(FakeModel(response), [InterruptingTool(), BashTool(tmp_path)], FakeApprover())

    with pytest.raises(KeyboardInterrupt):
        agent.run("x")

    tool_messages = [m for m in agent.history if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c1", "c2"]
    assert all("interrupted" in m["content"] for m in tool_messages)
    assert not (tmp_path / "nope").exists()


def test_reset_clears_history_but_keeps_system_prompt():
    model = FakeModel(ModelResponse(content="hi"), ModelResponse(content="again"))
    agent = Agent(model, [], FakeApprover(), system_prompt="SYS")

    assert agent.run("hello") == "hi"
    agent.reset()
    assert agent.history == [{"role": "system", "content": "SYS"}]
    assert agent.run("hello again") == "again"
    assert [m["role"] for m in model.calls[1][0]] == ["system", "user"]


def test_blank_system_prompt_is_omitted():
    model = FakeModel(ModelResponse(content="hi"))
    agent = Agent(model, [], FakeApprover(), system_prompt="   ")
    agent.run("hello")
    assert model.calls[0][0] == [{"role": "user", "content": "hello"}]


def test_tracks_context_usage_and_cumulative_totals(tmp_path):
    model = FakeModel(
        ModelResponse(
            tool_calls=(ToolCall("c1", "bash", json.dumps({"command": "true"})),),
            usage=TokenUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
        ),
        ModelResponse(
            content="done",
            usage=TokenUsage(prompt_tokens=140, completion_tokens=20, total_tokens=160),
        ),
    )
    agent = Agent(
        model, [BashTool(tmp_path)], FakeApprover(ApprovalDecision(DecisionKind.APPROVE))
    )

    assert agent.usage.context_tokens is None
    agent.run("go")

    assert agent.usage.context_tokens == 160  # 最近一次调用：140 + 20
    assert agent.usage.prompt_tokens == 240
    assert agent.usage.completion_tokens == 30
    assert agent.usage.total_tokens == 270


def test_missing_usage_marks_context_unknown_but_keeps_totals():
    model = FakeModel(
        ModelResponse(content="a", usage=TokenUsage(50, 5, 55)),
        ModelResponse(content="b"),
    )
    agent = Agent(model, [], FakeApprover())

    agent.run("one")
    assert agent.usage.context_tokens == 55

    agent.run("two")
    assert agent.usage.context_tokens is None
    assert agent.usage.total_tokens == 55


def test_reset_clears_context_usage_but_keeps_cumulative():
    model = FakeModel(
        ModelResponse(content="a", usage=TokenUsage(50, 5, 55)),
        ModelResponse(content="b", usage=TokenUsage(60, 6, 66)),
    )
    agent = Agent(model, [], FakeApprover())

    agent.run("one")
    agent.reset()
    assert agent.usage.context_tokens is None
    assert agent.usage.total_tokens == 55

    agent.run("two")
    assert agent.usage.context_tokens == 66
    assert agent.usage.total_tokens == 121

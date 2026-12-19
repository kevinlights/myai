import copy
import json
import threading
import time

import pytest

from myai.agent import Agent, MaxTurnsExceeded, ToolCallInfo
from myai.approval import ApprovalDecision, DecisionKind
from myai.cancel import CancelToken, TaskCancelled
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


def test_feedback_cancels_all_remaining_queued_commands(tmp_path):
    response = ModelResponse(
        tool_calls=(
            ToolCall("c1", "bash", json.dumps({"command": "touch one.txt"})),
            ToolCall("c2", "bash", json.dumps({"command": "touch two.txt"})),
            ToolCall("c3", "bash", json.dumps({"command": "touch three.txt"})),
        )
    )
    model = FakeModel(response, ModelResponse(content="收到反馈，直接回复"))
    feedback = "不要执行这些命令，改成说明原因"
    approver = FakeApprover(ApprovalDecision(DecisionKind.FEEDBACK, feedback))
    agent = Agent(model, [BashTool(tmp_path)], approver)

    answer = agent.run("创建三个文件")

    assert answer == "收到反馈，直接回复"
    # 只询问了一次，队列中剩余命令不再询问、也不执行
    assert len(approver.requests) == 1
    assert approver.requests[0].arguments == {"command": "touch one.txt"}
    assert not (tmp_path / "one.txt").exists()
    assert not (tmp_path / "two.txt").exists()
    assert not (tmp_path / "three.txt").exists()

    tool_messages = [m for m in agent.history if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c1", "c2", "c3"]
    assert feedback in tool_messages[0]["content"]
    assert "cancelled all remaining" in tool_messages[0]["content"]
    for skipped in tool_messages[1:]:
        assert "Not executed" in skipped["content"]
        assert "cancelled all remaining" in skipped["content"]

    # 第二次调用模型时一次性拿到全部 3 条 tool 结果，随后直接给出回复
    second_messages = model.calls[1][0]
    assert [m["role"] for m in second_messages] == ["user", "assistant", "tool", "tool", "tool"]


def test_feedback_on_later_call_cancels_only_following_commands(tmp_path):
    response = ModelResponse(
        tool_calls=(
            ToolCall("c1", "bash", json.dumps({"command": "touch first.txt"})),
            ToolCall("c2", "bash", json.dumps({"command": "touch second.txt"})),
            ToolCall("c3", "bash", json.dumps({"command": "touch third.txt"})),
        )
    )
    model = FakeModel(response, ModelResponse(content="done"))
    approver = FakeApprover(
        ApprovalDecision(DecisionKind.APPROVE),
        ApprovalDecision(DecisionKind.FEEDBACK, "后面的不要执行"),
    )
    agent = Agent(model, [BashTool(tmp_path)], approver)

    assert agent.run("go") == "done"
    assert (tmp_path / "first.txt").exists()
    assert not (tmp_path / "second.txt").exists()
    assert not (tmp_path / "third.txt").exists()
    assert len(approver.requests) == 2  # c3 不再询问

    tool_messages = [m for m in agent.history if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c1", "c2", "c3"]
    assert "exit_code: 0" in tool_messages[0]["content"]
    assert "后面的不要执行" in tool_messages[1]["content"]
    assert "Not executed" in tool_messages[2]["content"]


def test_cancel_does_not_skip_remaining_commands(tmp_path):
    response = ModelResponse(
        tool_calls=(
            ToolCall("c1", "bash", json.dumps({"command": "touch first.txt"})),
            ToolCall("c2", "bash", json.dumps({"command": "touch second.txt"})),
        )
    )
    model = FakeModel(response, ModelResponse(content="done"))
    approver = FakeApprover(
        ApprovalDecision(DecisionKind.CANCEL),
        ApprovalDecision(DecisionKind.APPROVE),
    )
    agent = Agent(model, [BashTool(tmp_path)], approver)

    assert agent.run("go") == "done"
    assert not (tmp_path / "first.txt").exists()
    assert (tmp_path / "second.txt").exists()
    assert len(approver.requests) == 2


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


def test_load_history_restores_messages_with_current_system_prompt():
    model = FakeModel(ModelResponse(content="继续回复"))
    agent = Agent(model, [], FakeApprover(), system_prompt="SYS")
    restored = [
        {"role": "system", "content": "OLD SYSTEM"},
        {"role": "user", "content": "之前的问题"},
        {"role": "assistant", "content": "之前的回答"},
    ]

    agent.load_history(restored)

    assert agent.history == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "之前的问题"},
        {"role": "assistant", "content": "之前的回答"},
    ]
    # 深拷贝隔离：修改输入不会影响 Agent 历史
    restored[1]["content"] = "被修改"
    assert agent.history[1]["content"] == "之前的问题"

    assert agent.run("接着问") == "继续回复"
    assert model.calls[0][0] == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "之前的问题"},
        {"role": "assistant", "content": "之前的回答"},
        {"role": "user", "content": "接着问"},
    ]


def test_load_history_rejects_invalid_role():
    agent = Agent(FakeModel(), [], FakeApprover())
    with pytest.raises(ValueError, match="无效的历史消息角色"):
        agent.load_history([{"role": "invalid", "content": "x"}])


def test_load_history_resets_context_usage():
    model = FakeModel(
        ModelResponse(content="a", usage=TokenUsage(50, 5, 55)),
        ModelResponse(content="b", usage=TokenUsage(60, 6, 66)),
    )
    agent = Agent(model, [], FakeApprover())
    agent.run("one")
    assert agent.usage.context_tokens == 55

    agent.load_history([{"role": "user", "content": "old"}])
    assert agent.usage.context_tokens is None
    assert agent.usage.total_tokens == 55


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


class RecordingReporter:
    def __init__(self):
        self.events = []
        self.tool_events = []
        self.reasoning = []
        self.tokens = []

    def on_model_start(self, turn):
        self.events.append(("start", turn))

    def on_reasoning(self, delta):
        self.reasoning.append(delta)

    def on_token(self, count):
        self.tokens.append(count)

    def on_model_end(self, turn, info):
        self.events.append(("end", turn, info))

    def on_tool_end(self, info):
        self.tool_events.append(info)


class FailingModel:
    def __init__(self, error):
        self.error = error

    def chat(self, messages, tools):
        raise self.error


class StreamingModel:
    def __init__(self, response, deltas):
        self.response = response
        self.deltas = deltas
        self.calls = 0

    def chat(self, messages, tools):
        raise AssertionError("流式模型应调用 stream_chat")

    def stream_chat(self, messages, tools, *, on_reasoning=None, on_token=None):
        self.calls += 1
        for delta in self.deltas:
            if on_reasoning is not None:
                on_reasoning(delta)
            if on_token is not None:
                on_token(1)
        return self.response


def test_agent_streams_reasoning_deltas_to_reporter():
    model = StreamingModel(
        ModelResponse(content="完成", reasoning="".join(["先思考", "再回答"])),
        ["先思考", "再回答"],
    )
    reporter = RecordingReporter()
    agent = Agent(model, [], FakeApprover(), reporter=reporter)

    assert agent.run("问题") == "完成"
    assert model.calls == 1
    assert reporter.reasoning == ["先思考", "再回答"]
    assert reporter.tokens == [1, 1]
    assert reporter.events[0] == ("start", 1)
    assert reporter.events[1][0] == "end"
    assert reporter.events[1][2].reasoning == "先思考再回答"


def test_agent_supports_legacy_stream_chat_without_on_token():
    class LegacyStreamingModel(StreamingModel):
        def stream_chat(self, messages, tools, *, on_reasoning=None):
            self.calls += 1
            if on_reasoning is not None:
                on_reasoning("思考")
            return self.response

    model = LegacyStreamingModel(ModelResponse(content="完成", reasoning="思考"), [])
    reporter = RecordingReporter()
    agent = Agent(model, [], FakeApprover(), reporter=reporter)

    assert agent.run("问题") == "完成"
    assert reporter.reasoning == ["思考"]
    assert reporter.tokens == []


def test_reporter_receives_model_call_lifecycle(tmp_path):
    model = FakeModel(
        ModelResponse(
            tool_calls=(ToolCall("c1", "bash", json.dumps({"command": "true"})),),
            usage=TokenUsage(prompt_tokens=10, completion_tokens=2, total_tokens=12),
            reasoning="先检查环境",
        ),
        ModelResponse(
            content="done",
            usage=TokenUsage(prompt_tokens=20, completion_tokens=3, total_tokens=23),
        ),
    )
    reporter = RecordingReporter()
    agent = Agent(
        model,
        [BashTool(tmp_path)],
        FakeApprover(ApprovalDecision(DecisionKind.APPROVE)),
        reporter=reporter,
    )

    assert agent.run("go") == "done"

    assert [(e[0], e[1]) for e in reporter.events] == [
        ("start", 1),
        ("end", 1),
        ("start", 2),
        ("end", 2),
    ]
    first = reporter.events[1][2]
    assert first.usage == TokenUsage(prompt_tokens=10, completion_tokens=2, total_tokens=12)
    assert first.reasoning == "先检查环境"
    assert first.tool_call_count == 1
    assert first.error is None
    assert first.duration >= 0

    second = reporter.events[3][2]
    assert second.usage == TokenUsage(prompt_tokens=20, completion_tokens=3, total_tokens=23)
    assert second.reasoning == ""
    assert second.tool_call_count == 0
    assert second.error is None

    assert len(reporter.tool_events) == 1
    assert isinstance(reporter.tool_events[0], ToolCallInfo)
    assert reporter.tool_events[0].tool_name == "bash"
    assert "exit_code: 0" in reporter.tool_events[0].content


def test_tool_reporter_not_notified_for_unexecuted_calls(tmp_path):
    response = ModelResponse(
        tool_calls=(
            ToolCall("c1", "bash", json.dumps({"command": "touch first.txt"})),
            ToolCall("c2", "bash", json.dumps({"command": "touch second.txt"})),
            ToolCall("c3", "bash", json.dumps({"command": "touch third.txt"})),
        )
    )
    reporter = RecordingReporter()
    model = FakeModel(response, ModelResponse(content="done"))
    approver = FakeApprover(
        ApprovalDecision(DecisionKind.APPROVE),
        ApprovalDecision(DecisionKind.FEEDBACK, "停下"),
    )
    agent = Agent(model, [BashTool(tmp_path)], approver, reporter=reporter)

    assert agent.run("go") == "done"

    assert len(reporter.tool_events) == 1
    assert reporter.tool_events[0].tool_name == "bash"
    assert "exit_code: 0" in reporter.tool_events[0].content
    assert (tmp_path / "first.txt").exists()
    assert not (tmp_path / "second.txt").exists()
    assert not (tmp_path / "third.txt").exists()


def test_tool_reporter_not_notified_for_unknown_or_invalid_tool(tmp_path):
    reporter = RecordingReporter()
    model = FakeModel(
        ModelResponse(
            tool_calls=(
                ToolCall("c1", "missing", "{}"),
                ToolCall("c2", "bash", "{}"),
            )
        ),
        ModelResponse(content="ok"),
    )
    agent = Agent(model, [BashTool(tmp_path)], FakeApprover(), reporter=reporter)

    assert agent.run("x") == "ok"
    assert reporter.tool_events == []


def test_reporter_is_notified_when_model_call_fails():
    reporter = RecordingReporter()
    agent = Agent(
        FailingModel(RuntimeError("network down")), [], FakeApprover(), reporter=reporter
    )

    with pytest.raises(RuntimeError, match="network down"):
        agent.run("hi")

    assert [(e[0], e[1]) for e in reporter.events] == [("start", 1), ("end", 1)]
    info = reporter.events[1][2]
    assert info.error == "network down"
    assert info.usage is None
    assert info.duration >= 0


def test_reporter_error_uses_exception_type_when_message_empty():
    reporter = RecordingReporter()
    agent = Agent(FailingModel(TimeoutError()), [], FakeApprover(), reporter=reporter)

    with pytest.raises(TimeoutError):
        agent.run("hi")

    assert reporter.events[1][2].error == "TimeoutError"


class BlockingModel:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def chat(self, messages, tools):
        self.started.set()
        self.release.wait(5)
        return ModelResponse(content="late answer")


def test_cancel_token_interrupts_model_call_and_rolls_back_user_message():
    model = BlockingModel()
    reporter = RecordingReporter()
    agent = Agent(model, [], FakeApprover(), system_prompt="SYS", reporter=reporter)
    token = CancelToken()

    def cancel_after_start():
        assert model.started.wait(2)
        token.cancel()

    canceller = threading.Thread(target=cancel_after_start)
    canceller.start()
    start = time.monotonic()
    try:
        with pytest.raises(TaskCancelled):
            agent.run("慢请求", cancel_token=token)
    finally:
        model.release.set()
        canceller.join(timeout=1)

    assert time.monotonic() - start < 1.5
    # 模型尚未回复就被取消：撤回本轮 user 消息，历史不留下悬空提问。
    assert agent.history == [{"role": "system", "content": "SYS"}]
    assert [(e[0], e[1]) for e in reporter.events] == [("start", 1), ("end", 1)]
    info = reporter.events[1][2]
    assert info.cancelled is True
    assert info.error is None


class CancellingApprover:
    def __init__(self, token):
        self.token = token

    def request(self, request):
        self.token.cancel()
        return ApprovalDecision(DecisionKind.APPROVE)


def test_cancel_during_approval_skips_all_queued_tools(tmp_path):
    response = ModelResponse(
        tool_calls=(
            ToolCall("c1", "bash", json.dumps({"command": "touch one.txt"})),
            ToolCall("c2", "bash", json.dumps({"command": "touch two.txt"})),
        )
    )
    model = FakeModel(response)
    token = CancelToken()
    approver = CancellingApprover(token)
    agent = Agent(model, [BashTool(tmp_path)], approver)

    with pytest.raises(TaskCancelled):
        agent.run("go", cancel_token=token)

    assert not (tmp_path / "one.txt").exists()
    assert not (tmp_path / "two.txt").exists()
    tool_messages = [m for m in agent.history if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c1", "c2"]
    assert all("interrupted" in m["content"] for m in tool_messages)


def test_cancel_token_aborts_parallel_tool_queue_and_backfills_history(tmp_path):
    response = ModelResponse(
        tool_calls=(
            ToolCall("c1", "bash", json.dumps({"command": "touch first.txt"})),
            ToolCall(
                "c2",
                "bash",
                json.dumps({"command": "touch started.txt; sleep 10; touch second.txt"}),
            ),
            ToolCall("c3", "bash", json.dumps({"command": "touch third.txt"})),
        )
    )
    model = FakeModel(response, ModelResponse(content="recovered"))
    approver = FakeApprover(
        ApprovalDecision(DecisionKind.APPROVE),
        ApprovalDecision(DecisionKind.APPROVE),
    )
    agent = Agent(model, [BashTool(tmp_path, timeout=20)], approver)
    token = CancelToken()

    def cancel_when_second_running():
        deadline = time.monotonic() + 3
        while not (tmp_path / "started.txt").exists():
            if time.monotonic() > deadline:
                return
            time.sleep(0.01)
        token.cancel()

    canceller = threading.Thread(target=cancel_when_second_running)
    canceller.start()
    start = time.monotonic()
    try:
        with pytest.raises(TaskCancelled):
            agent.run("并行执行", cancel_token=token)
    finally:
        canceller.join(timeout=1)

    assert time.monotonic() - start < 2
    # 第一个工具已完成并保留结果；第二个被终止；第三个不再询问也不执行。
    assert (tmp_path / "first.txt").exists()
    assert not (tmp_path / "second.txt").exists()
    assert not (tmp_path / "third.txt").exists()
    assert len(approver.requests) == 2

    tool_messages = [m for m in agent.history if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c1", "c2", "c3"]
    assert "exit_code: 0" in tool_messages[0]["content"]
    assert all("interrupted" in m["content"] for m in tool_messages[1:])

    # 历史保持合法，后续请求仍可继续。
    assert agent.run("接着来") == "recovered"
    messages = model.calls[-1][0]
    assert [m["role"] for m in messages] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "tool",
        "user",
    ]
    assert messages[-1] == {"role": "user", "content": "接着来"}


class BlockingSecondTurnModel:
    def __init__(self):
        self.calls = []
        self.started = threading.Event()
        self.release = threading.Event()

    def chat(self, messages, tools):
        self.calls.append(copy.deepcopy(messages))
        if len(self.calls) == 1:
            return ModelResponse(
                tool_calls=(ToolCall("c1", "bash", json.dumps({"command": "touch done.txt"})),)
            )
        self.started.set()
        self.release.wait(5)
        return ModelResponse(content="late answer")


def test_cancel_during_followup_model_turn_keeps_completed_tool_results(tmp_path):
    model = BlockingSecondTurnModel()
    reporter = RecordingReporter()
    token = CancelToken()
    agent = Agent(
        model,
        [BashTool(tmp_path)],
        FakeApprover(ApprovalDecision(DecisionKind.APPROVE)),
        reporter=reporter,
    )

    def cancel_later():
        assert model.started.wait(2)
        token.cancel()

    canceller = threading.Thread(target=cancel_later)
    canceller.start()
    start = time.monotonic()
    try:
        with pytest.raises(TaskCancelled):
            agent.run("go", cancel_token=token)
    finally:
        model.release.set()
        canceller.join(timeout=1)

    assert time.monotonic() - start < 1.5
    assert (tmp_path / "done.txt").exists()
    assert [m["role"] for m in agent.history] == ["user", "assistant", "tool"]
    assert "exit_code: 0" in agent.history[-1]["content"]
    assert [(e[0], e[1]) for e in reporter.events] == [
        ("start", 1),
        ("end", 1),
        ("start", 2),
        ("end", 2),
    ]
    assert reporter.events[-1][2].cancelled is True

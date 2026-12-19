import pytest

from myai.approval import ApprovalDecision, ApprovalRequest, ConsoleApprover, DecisionKind

REQUEST = ApprovalRequest("bash", {"command": "ls -la"})


def make_approver(answer=None, *, error=None):
    outputs, prompts = [], []

    def fake_input(prompt):
        prompts.append(prompt)
        if error is not None:
            raise error
        return answer

    return ConsoleApprover(input_fn=fake_input, output_fn=outputs.append), outputs, prompts


@pytest.mark.parametrize("answer", ["y", "Y", "yes", " YES ", "", "   "])
def test_approve(answer):
    approver, _, _ = make_approver(answer)
    assert approver.request(REQUEST).kind is DecisionKind.APPROVE


@pytest.mark.parametrize("answer", ["n", "N", "no", " NO "])
def test_cancel(answer):
    approver, _, _ = make_approver(answer)
    assert approver.request(REQUEST).kind is DecisionKind.CANCEL


@pytest.mark.parametrize("answer", ["use pytest instead", "  yes, but only tests  ", "不要删除文件"])
def test_feedback(answer):
    approver, _, _ = make_approver(answer)
    decision = approver.request(REQUEST)
    assert decision == ApprovalDecision(DecisionKind.FEEDBACK, feedback=answer.strip())


@pytest.mark.parametrize("error", [EOFError, KeyboardInterrupt])
def test_eof_or_interrupt_cancels(error):
    approver, outputs, _ = make_approver(error=error)
    assert approver.request(REQUEST).kind is DecisionKind.CANCEL
    assert outputs


def test_renders_tool_details():
    approver, outputs, prompts = make_approver("y")
    approver.request(REQUEST)
    text = "\n".join(outputs)
    assert "需要确认：bash" in text
    assert "$ ls -la" in text
    assert any(
        "回车" in line and "确认执行" in line and "取消执行" in line and "回复 AI" in line
        for line in outputs
    )
    assert prompts == ["  请选择 > "]


def test_default_input_uses_read_line(monkeypatch):
    import myai.approval as approval

    monkeypatch.setattr(approval, "read_line", lambda prompt: "y")
    outputs = []
    approver = ConsoleApprover(output_fn=outputs.append)
    assert approver.request(REQUEST).kind is DecisionKind.APPROVE
    assert any("需要确认" in line for line in outputs)


def test_renders_multiline_command_and_generic_request():
    approver, outputs, _ = make_approver("n")
    approver.request(ApprovalRequest("bash", {"command": "echo a\necho b"}))
    text = "\n".join(outputs)
    assert "$ echo a" in text
    assert "echo b" in text

    approver, outputs, _ = make_approver("n")
    approver.request(ApprovalRequest("custom", {"x": 1}))
    assert '"x": 1' in "\n".join(outputs)

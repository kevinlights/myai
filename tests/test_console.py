import builtins

import pytest

from myai.console import read_line


class FakeTTY:
    def isatty(self):
        return True


class FakePipe:
    def isatty(self):
        return False


def test_non_tty_falls_back_to_builtin_input(monkeypatch):
    monkeypatch.setattr("sys.stdin", FakePipe())
    monkeypatch.setattr("sys.stdout", FakePipe())
    calls = []

    def fake_input(prompt):
        calls.append(prompt)
        return "你好"

    monkeypatch.setattr(builtins, "input", fake_input)

    assert read_line("你 > ") == "你好"
    assert calls == ["你 > "]


@pytest.mark.parametrize(
    ("stdin_tty", "stdout_tty"),
    [(False, True), (True, False)],
)
def test_falls_back_when_only_one_stream_is_a_tty(monkeypatch, stdin_tty, stdout_tty):
    monkeypatch.setattr("sys.stdin", FakeTTY() if stdin_tty else FakePipe())
    monkeypatch.setattr("sys.stdout", FakeTTY() if stdout_tty else FakePipe())
    monkeypatch.setattr(builtins, "input", lambda prompt: "fallback")
    assert read_line("> ") == "fallback"


def test_tty_uses_prompt_toolkit(monkeypatch):
    monkeypatch.setattr("sys.stdin", FakeTTY())
    monkeypatch.setattr("sys.stdout", FakeTTY())
    calls = []

    import prompt_toolkit

    def fake_prompt(prompt):
        calls.append(prompt)
        return "你好世界"

    monkeypatch.setattr(prompt_toolkit, "prompt", fake_prompt)

    assert read_line("请选择 > ") == "你好世界"
    assert calls == ["请选择 > "]


def test_tty_errors_propagate(monkeypatch):
    monkeypatch.setattr("sys.stdin", FakeTTY())
    monkeypatch.setattr("sys.stdout", FakeTTY())

    import prompt_toolkit

    def raise_eof(prompt):
        raise EOFError

    monkeypatch.setattr(prompt_toolkit, "prompt", raise_eof)
    with pytest.raises(EOFError):
        read_line("> ")

    def raise_interrupt(prompt):
        raise KeyboardInterrupt

    monkeypatch.setattr(prompt_toolkit, "prompt", raise_interrupt)
    with pytest.raises(KeyboardInterrupt):
        read_line("> ")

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


def test_tty_prompt_with_ansi_is_parsed_for_prompt_toolkit(monkeypatch):
    monkeypatch.setattr("sys.stdin", FakeTTY())
    monkeypatch.setattr("sys.stdout", FakeTTY())
    captured = {}

    import prompt_toolkit
    from prompt_toolkit.formatted_text import ANSI

    def fake_prompt(prompt):
        captured["prompt"] = prompt
        return "回车"

    monkeypatch.setattr(prompt_toolkit, "prompt", fake_prompt)

    colored = "\x1b[36m请选择\x1b[0m > "
    assert read_line(colored) == "回车"
    assert isinstance(captured["prompt"], ANSI)
    assert captured["prompt"].value == colored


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


def test_tty_escape_cancels_raises_task_cancelled(monkeypatch):
    import prompt_toolkit
    from prompt_toolkit.keys import Keys

    from myai.cancel import TaskCancelled

    monkeypatch.setattr("sys.stdin", FakeTTY())
    monkeypatch.setattr("sys.stdout", FakeTTY())
    captured = {}

    class FakeApp:
        timeoutlen = 1.0
        ttimeoutlen = 0.5

    fake_app = FakeApp()
    monkeypatch.setattr("prompt_toolkit.application.get_app", lambda: fake_app)

    def fake_prompt(message, **kwargs):
        captured["message"] = message
        captured.update(kwargs)
        kwargs["pre_run"]()
        raise TaskCancelled()

    monkeypatch.setattr(prompt_toolkit, "prompt", fake_prompt)

    with pytest.raises(TaskCancelled):
        read_line("请选择 > ", escape_cancels=True)

    assert captured["message"] == "请选择 > "
    assert fake_app.timeoutlen == 0.05
    assert fake_app.ttimeoutlen == 0.02
    escape_bindings = [
        binding
        for binding in captured["key_bindings"].bindings
        if binding.keys == (Keys.Escape,)
    ]
    assert escape_bindings

    class ExitingApp:
        def exit(self, exception=None):
            raise exception

    class FakeEvent:
        app = ExitingApp()

    with pytest.raises(TaskCancelled):
        escape_bindings[0].handler(FakeEvent())


def test_tty_escape_cancel_with_ansi_prompt(monkeypatch):
    import prompt_toolkit
    from prompt_toolkit.formatted_text import ANSI

    from myai.cancel import TaskCancelled

    monkeypatch.setattr("sys.stdin", FakeTTY())
    monkeypatch.setattr("sys.stdout", FakeTTY())
    monkeypatch.setattr(
        "prompt_toolkit.application.get_app", lambda: type("App", (), {})()
    )
    captured = {}

    def fake_prompt(message, **kwargs):
        captured["message"] = message
        raise TaskCancelled()

    monkeypatch.setattr(prompt_toolkit, "prompt", fake_prompt)
    colored = "\x1b[36m请选择\x1b[0m > "
    with pytest.raises(TaskCancelled):
        read_line(colored, escape_cancels=True)
    assert isinstance(captured["message"], ANSI)
    assert captured["message"].value == colored


def test_multiline_tty_bindings_enter_submits_and_shift_enter_inserts_newline(
    monkeypatch,
):
    import prompt_toolkit
    from prompt_toolkit.keys import Keys

    monkeypatch.setattr("sys.stdin", FakeTTY())
    monkeypatch.setattr("sys.stdout", FakeTTY())
    captured = {}

    def fake_prompt(message, **kwargs):
        captured["message"] = message
        captured.update(kwargs)
        return "第一行\n第二行"

    monkeypatch.setattr(prompt_toolkit, "prompt", fake_prompt)

    assert read_line("你 > ", multiline=True) == "第一行\n第二行"
    assert captured["message"] == "你 > "
    assert captured["multiline"] is True

    bindings = captured["key_bindings"].bindings
    enter = [b for b in bindings if b.keys == (Keys.ControlM,)]
    shift_enter = [b for b in bindings if b.keys == (Keys.Escape, Keys.ControlM)]
    assert enter and shift_enter

    class FakeBuffer:
        def __init__(self):
            self.accepted = False
            self.inserted = []

        def validate_and_handle(self):
            self.accepted = True

        def insert_text(self, text):
            self.inserted.append(text)

    class FakeEvent:
        def __init__(self):
            self.current_buffer = FakeBuffer()

    submit_event = FakeEvent()
    enter[0].handler(submit_event)
    assert submit_event.current_buffer.accepted is True

    newline_event = FakeEvent()
    shift_enter[0].handler(newline_event)
    assert newline_event.current_buffer.inserted == ["\n"]


def test_multiline_patches_shift_enter_sequences_and_restores(monkeypatch):
    import prompt_toolkit
    from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
    from prompt_toolkit.keys import Keys

    monkeypatch.setattr("sys.stdin", FakeTTY())
    monkeypatch.setattr("sys.stdout", FakeTTY())
    original = ANSI_SEQUENCES.get("\x1b[13;2u")
    original_modify = ANSI_SEQUENCES["\x1b[27;2;13~"]
    seen = {}

    def fake_prompt(message, **kwargs):
        from prompt_toolkit.input.vt100_parser import Vt100Parser

        for sequence in ("\x1b[13;2u", "\x1b[27;2;13~", "\x1b\r", "\x1b\n"):
            keys = []
            parser = Vt100Parser(keys.append)
            parser.feed(sequence)
            parser.flush()
            seen[sequence] = [key.key for key in keys]
        return "ok"

    monkeypatch.setattr(prompt_toolkit, "prompt", fake_prompt)

    assert read_line("> ", multiline=True) == "ok"
    expected = [Keys.Escape, Keys.ControlM]
    for sequence in ("\x1b[13;2u", "\x1b[27;2;13~", "\x1b\r", "\x1b\n"):
        assert seen[sequence] == expected
    assert ANSI_SEQUENCES.get("\x1b[13;2u") == original
    assert ANSI_SEQUENCES["\x1b[27;2;13~"] == original_modify


def test_tty_expand_toggle_binds_ctrl_o(monkeypatch):
    import prompt_toolkit
    from prompt_toolkit.keys import Keys

    from myai.console import ExpandRequested

    monkeypatch.setattr("sys.stdin", FakeTTY())
    monkeypatch.setattr("sys.stdout", FakeTTY())
    captured = {}

    def fake_prompt(message, **kwargs):
        captured.update(kwargs)
        return "y"

    monkeypatch.setattr(prompt_toolkit, "prompt", fake_prompt)

    assert read_line("> ", expand_toggle=True) == "y"
    bindings = [
        b for b in captured["key_bindings"].bindings if b.keys == (Keys.ControlO,)
    ]
    assert bindings

    class ExitingApp:
        def exit(self, exception=None):
            raise exception

    class FakeEvent:
        app = ExitingApp()

    with pytest.raises(ExpandRequested):
        bindings[0].handler(FakeEvent())


def test_multiline_not_used_when_escape_cancels(monkeypatch):
    import prompt_toolkit

    monkeypatch.setattr("sys.stdin", FakeTTY())
    monkeypatch.setattr("sys.stdout", FakeTTY())
    captured = {}

    def fake_prompt(message, **kwargs):
        captured.update(kwargs)
        return "y"

    monkeypatch.setattr(prompt_toolkit, "prompt", fake_prompt)

    assert read_line("> ", escape_cancels=True) == "y"
    assert "multiline" not in captured

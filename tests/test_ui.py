from io import StringIO
from pathlib import Path

import pytest

from myai.agent import ModelCallInfo, ToolCallInfo
from myai.config import ModelConfig
from myai.ui import (
    ConsoleReporter,
    Style,
    ThinkingSpinner,
    color_enabled,
    format_answer,
    format_banner,
    format_duration,
    format_resume_hint,
    format_thinking_summary,
    format_tool_summary,
    format_usage_line,
    format_user_prompt,
)
from myai.usage import TokenUsage, UsageStats


class FakeTTY:
    def isatty(self):
        return True


class FakePipe:
    def isatty(self):
        return False


def test_style_disabled_returns_plain_text():
    style = Style(enabled=False)
    assert style.bold("hello") == "hello"
    assert style.error("boom") == "boom"
    assert style.muted("") == ""


def test_style_enabled_wraps_ansi_codes():
    style = Style(enabled=True)
    assert style.bold("hi") == "\x1b[1mhi\x1b[0m"
    assert style.info("hi") == "\x1b[36mhi\x1b[0m"
    assert style.error("hi") == "\x1b[1;31mhi\x1b[0m"


def test_color_enabled_modes(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert color_enabled("auto", FakeTTY())
    assert not color_enabled("auto", FakePipe())
    assert color_enabled("always", FakePipe())
    assert not color_enabled("never", FakeTTY())

    monkeypatch.setenv("NO_COLOR", "1")
    assert not color_enabled("auto", FakeTTY())
    assert color_enabled("always", FakeTTY())

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    assert not color_enabled("auto", FakeTTY())


def test_color_enabled_handles_stream_without_isatty():
    class OddStream:
        pass

    assert not color_enabled("auto", OddStream())


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0.0, "0.0s"), (0.54, "0.5s"), (59.94, "59.9s"), (60.0, "1m 0.0s"), (125.3, "2m 5.3s")],
)
def test_format_duration(seconds, expected):
    assert format_duration(seconds) == expected


def test_format_banner_with_window():
    style = Style(enabled=False)
    model = ModelConfig("deepseek", "deepseek-chat", context_window=64000)
    text = format_banner(model, Path("/tmp/project"), style)

    assert "🤖 myai" in text
    assert "deepseek-chat" in text
    assert "配置 deepseek · 上下文窗口 64,000" in text
    assert "📁 工作目录 /tmp/project" in text
    assert "/usage" in text


def test_format_banner_without_window():
    style = Style(enabled=False)
    model = ModelConfig("local", "qwen")
    text = format_banner(model, Path("/tmp/project"), style)
    assert "上下文窗口" not in text
    assert "配置 local" in text


def test_format_banner_shows_new_and_resumed_session():
    style = Style(enabled=False)
    model = ModelConfig("local", "qwen")
    fresh = format_banner(model, Path("/tmp/project"), style, session_id="abcd1234")
    assert "🔖 会话 abcd1234" in fresh
    assert "已恢复会话" not in fresh

    resumed = format_banner(
        model,
        Path("/tmp/project"),
        style,
        session_id="abcd1234",
        resumed=True,
        message_count=2,
    )
    assert "🔖 已恢复会话 abcd1234（2 条历史消息）" in resumed

    empty = format_banner(
        model, Path("/tmp/project"), style, session_id="abcd1234", resumed=True
    )
    assert "🔖 已恢复会话 abcd1234（暂无历史消息）" in empty


def test_format_resume_hint_contains_command():
    style = Style(enabled=False)
    text = format_resume_hint("abcd1234", style)
    assert text == "🔖 恢复会话：myai --resume abcd1234"
    colored = format_resume_hint("abcd1234", Style(enabled=True))
    assert "\x1b[" in colored
    assert "myai --resume abcd1234" in colored


def test_format_prompt_and_answer():
    style = Style(enabled=False)
    assert format_user_prompt(style) == "\n🧑 你 › "
    assert format_answer("你好", style) == "\n🤖 AI › 你好"
    assert format_answer("", style) == "\n🤖 AI › （空回复）"


def test_format_usage_line():
    stats = UsageStats()
    stats.record(TokenUsage(600, 100, 700))
    text = format_usage_line(stats, 1000, Style(enabled=False))
    assert text == (
        "📊 上下文用量：上下文 700 / 1,000 tokens（70.0%）"
        " · 累计 700 tokens（输入 600 / 输出 100）"
    )


def test_format_thinking_summary_full():
    style = Style(enabled=False)
    info = ModelCallInfo(
        duration=1.234,
        usage=TokenUsage(100, 20, 120),
        reasoning="x" * 12,
        tool_call_count=2,
    )
    text = format_thinking_summary(info, style)
    assert text == (
        "💭 思考完成 · 用时 1.2s · 思考 12 字"
        " · tokens 100 输入 / 20 输出 · 请求 2 个工具调用"
    )


def test_format_thinking_summary_minimal_and_error():
    style = Style(enabled=False)
    minimal = format_thinking_summary(ModelCallInfo(duration=0.5), style)
    assert minimal == "💭 思考完成 · 用时 0.5s"
    assert "思考" in minimal and "tokens" not in minimal

    failed = format_thinking_summary(ModelCallInfo(duration=0.5, error="boom"), style)
    assert failed == "❌ 思考失败 · 用时 0.5s · boom"

    cancelled = format_thinking_summary(ModelCallInfo(duration=0.5, cancelled=True), style)
    assert cancelled == "🚫 思考已取消 · 用时 0.5s"


def test_format_thinking_summary_uses_colors_when_enabled():
    info = ModelCallInfo(duration=1.0, usage=TokenUsage(10, 2, 12))
    text = format_thinking_summary(info, Style(enabled=True))
    assert "\x1b[" in text


def test_format_tool_summary_shows_last_three_lines_and_exit_code():
    style = Style(enabled=False)
    info = ToolCallInfo(
        tool_name="bash",
        content="exit_code: 2\n[stdout]\nline1\nline2\nline3\nline4\nline5\n",
    )

    text = format_tool_summary(info, style)

    assert text == (
        "  🔧 bash · exit_code: 2\n"
        "    line3\n"
        "    line4\n"
        "    line5"
    )


def test_format_tool_summary_configurable_line_count():
    style = Style(enabled=False)
    info = ToolCallInfo("bash", "exit_code: 0\n[stdout]\na\nb\nc\nd\n")

    assert format_tool_summary(info, style, max_lines=2) == (
        "  🔧 bash · exit_code: 0\n    c\n    d"
    )
    assert format_tool_summary(info, style, max_lines=0) == "  🔧 bash · exit_code: 0"
    assert format_tool_summary(info, style, max_lines=10) == (
        "  🔧 bash · exit_code: 0\n    a\n    b\n    c\n    d"
    )


def test_format_tool_summary_ignores_section_headers_and_handles_missing_status():
    style = Style(enabled=False)
    mixed = ToolCallInfo(
        "bash", "exit_code: 1\n[stdout]\nout1\nout2\n[stderr]\nerr1\nerr2\n"
    )
    assert format_tool_summary(mixed, style) == (
        "  🔧 bash · exit_code: 1\n    out2\n    err1\n    err2"
    )
    assert format_tool_summary(ToolCallInfo("bash", "exit_code: 0"), style) == (
        "  🔧 bash · exit_code: 0"
    )
    timeout = ToolCallInfo("bash", "Command timed out after 120s and was terminated.")
    assert format_tool_summary(timeout, style) == (
        "  🔧 bash\n    Command timed out after 120s and was terminated."
    )


def test_format_tool_summary_uses_gray():
    info = ToolCallInfo("bash", "exit_code: 0\n[stdout]\nhello\n")
    text = format_tool_summary(info, Style(enabled=True))
    assert text == "\x1b[90m  🔧 bash · exit_code: 0\x1b[0m\n\x1b[90m    hello\x1b[0m"


def test_console_reporter_prints_tool_summary_with_configured_lines():
    stream = StringIO()
    reporter = ConsoleReporter(Style(enabled=False), stream=stream, tool_output_lines=1)

    reporter.on_tool_end(ToolCallInfo("bash", "exit_code: 0\n[stdout]\nfirst\nsecond\n"))

    assert stream.getvalue() == "  🔧 bash · exit_code: 0\n    second\n"


def test_console_reporter_prints_summary_to_stream():
    stream = StringIO()
    reporter = ConsoleReporter(Style(enabled=False), stream=stream)
    info = ModelCallInfo(duration=0.42, usage=TokenUsage(10, 2, 12), reasoning="abcd")

    reporter.on_model_start(1)
    reporter.on_model_end(1, info)

    assert stream.getvalue() == (
        "💭 思考完成 · 用时 0.4s · 思考 4 字 · tokens 10 输入 / 2 输出\n"
    )


def test_thinking_spinner_renders_and_clears_when_animated():
    stream = StringIO()
    spinner = ThinkingSpinner(Style(enabled=False), stream, animate=True)

    spinner.start(2)
    spinner.stop()

    output = stream.getvalue()
    assert "💭 ⠋ 思考中（第 2 轮）" in output
    assert output.endswith("\r\x1b[2K")


def test_thinking_spinner_is_silent_without_animation():
    stream = StringIO()
    spinner = ThinkingSpinner(Style(enabled=False), stream, animate=False)

    spinner.start(1)
    spinner.stop()

    assert stream.getvalue() == ""


def test_thinking_spinner_shows_last_chars_gray_on_right(monkeypatch):
    monkeypatch.setattr("myai.ui._terminal_width", lambda: 80)
    stream = StringIO()
    spinner = ThinkingSpinner(Style(enabled=True), stream, animate=True, preview_chars=5)

    spinner.start(1)
    spinner.update_reasoning("abc")
    spinner.update_reasoning("defgh")
    spinner._render(spinner.FRAMES[0])
    spinner.stop()

    lines = stream.getvalue().split("\r\x1b[2K")
    preview_line = lines[-2]
    assert preview_line.endswith("  \x1b[90mdefgh\x1b[0m")
    assert "abc" not in preview_line.split("\x1b[90m")[-1]


def test_thinking_spinner_preview_sanitizes_and_can_be_disabled(monkeypatch):
    monkeypatch.setattr("myai.ui._terminal_width", lambda: 80)
    stream = StringIO()
    spinner = ThinkingSpinner(Style(enabled=True), stream, animate=True, preview_chars=20)
    spinner.start(1)
    spinner.update_reasoning("第一行\n第二行\x1b[31m")
    spinner._render(spinner.FRAMES[0])
    spinner.stop()
    output = stream.getvalue()
    assert "\x1b[90m第一行 第二行[31m\x1b[0m" in output

    stream2 = StringIO()
    disabled = ThinkingSpinner(Style(enabled=True), stream2, animate=True, preview_chars=0)
    disabled.start(1)
    disabled.update_reasoning("不应该显示")
    disabled._render(disabled.FRAMES[0])
    disabled.stop()
    assert "不应该显示" not in stream2.getvalue()
    assert "\x1b[90m" not in stream2.getvalue()


def test_thinking_spinner_truncates_preview_to_available_width(monkeypatch):
    monkeypatch.setattr("myai.ui._terminal_width", lambda: 30)
    stream = StringIO()
    spinner = ThinkingSpinner(
        Style(enabled=False), stream, animate=True, preview_chars=8
    )
    spinner.start(1)
    spinner.update_reasoning("一二三四五六七八")
    spinner._render(spinner.FRAMES[0])
    spinner.stop()
    line = stream.getvalue().split("\r\x1b[2K")[-2]
    # 状态条宽 17，左右各留 2/1 列后最多显示 10 列（5 个汉字），保留末尾 5 个字符。
    assert line.endswith("四五六七八")


def test_thinking_spinner_shows_token_speed(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("myai.ui.time.perf_counter", lambda: clock[0])
    monkeypatch.setattr("myai.ui._terminal_width", lambda: 100)
    stream = StringIO()
    spinner = ThinkingSpinner(Style(enabled=False), stream, animate=True)

    spinner.start(1)
    spinner.count_tokens(1)
    clock[0] = 100.5
    spinner.count_tokens(1)
    clock[0] = 101.0
    spinner.count_tokens(1)
    spinner._render(spinner.FRAMES[0])
    spinner.stop()

    line = stream.getvalue().split("\r\x1b[2K")[-2]
    assert "2.0 tok/s" in line


def test_thinking_spinner_token_speed_uses_cumulative_for_slow_tokens(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("myai.ui.time.perf_counter", lambda: clock[0])
    monkeypatch.setattr("myai.ui._terminal_width", lambda: 100)
    stream = StringIO()
    spinner = ThinkingSpinner(Style(enabled=False), stream, animate=True)

    spinner.start(1)
    for moment in (100.0, 105.0, 110.0):
        clock[0] = moment
        spinner.count_tokens(1)
    spinner._render(spinner.FRAMES[0])
    spinner.stop()

    line = stream.getvalue().split("\r\x1b[2K")[-2]
    assert "0.2 tok/s" in line


def test_thinking_spinner_speed_ignored_without_animation(monkeypatch):
    monkeypatch.setattr("myai.ui.time.perf_counter", lambda: 100.0)
    stream = StringIO()
    spinner = ThinkingSpinner(Style(enabled=False), stream, animate=False)
    spinner.start(1)
    spinner.count_tokens(5)
    spinner.stop()
    assert stream.getvalue() == ""


def test_console_reporter_forwards_reasoning_and_validates_preview_chars():
    with pytest.raises(ValueError, match="thinking_preview_chars"):
        ConsoleReporter(Style(enabled=False), stream=StringIO(), thinking_preview_chars=-1)

    class FakeSpinner:
        def __init__(self):
            self.deltas = []

        def update_reasoning(self, delta):
            self.deltas.append(delta)

    reporter = ConsoleReporter(
        Style(enabled=False), stream=StringIO(), thinking_preview_chars=10
    )
    fake_spinner = FakeSpinner()
    reporter._spinner = fake_spinner
    reporter.on_reasoning("先")
    reporter.on_reasoning("分析")
    assert fake_spinner.deltas == ["先", "分析"]

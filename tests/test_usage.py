from myai.usage import TokenUsage, UsageStats, format_usage


def test_record_tracks_context_and_cumulative_totals():
    stats = UsageStats()
    stats.record(TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120))
    stats.record(TokenUsage(prompt_tokens=150, completion_tokens=30, total_tokens=180))

    assert stats.context_tokens == 180  # 最近一次调用：150 + 30
    assert stats.prompt_tokens == 250
    assert stats.completion_tokens == 50
    assert stats.total_tokens == 300


def test_missing_usage_marks_context_unknown_but_keeps_totals():
    stats = UsageStats()
    stats.record(TokenUsage(100, 20, 120))
    stats.record(None)
    assert stats.context_tokens is None
    assert stats.total_tokens == 120


def test_clear_context_keeps_cumulative():
    stats = UsageStats()
    stats.record(TokenUsage(100, 20, 120))
    stats.clear_context()
    assert stats.context_tokens is None
    assert stats.total_tokens == 120


def test_format_usage_with_window():
    stats = UsageStats()
    stats.record(TokenUsage(prompt_tokens=6000, completion_tokens=500, total_tokens=6500))
    text = format_usage(stats, context_window=10000)
    assert text == (
        "上下文 6,500 / 10,000 tokens（65.0%）"
        " · 累计 6,500 tokens（输入 6,000 / 输出 500）"
    )


def test_format_usage_without_window():
    stats = UsageStats()
    stats.record(TokenUsage(1000, 200, 1200))
    assert format_usage(stats, None) == (
        "上下文 1,200 tokens · 累计 1,200 tokens（输入 1,000 / 输出 200）"
    )


def test_format_usage_unknown_and_empty():
    assert format_usage(UsageStats(), None).startswith("上下文 未知")

    stats = UsageStats()
    stats.record(TokenUsage(1000, 200, 1200))
    stats.clear_context()
    text = format_usage(stats, 10000)
    assert text.startswith("上下文 未知")
    assert "累计 1,200 tokens" in text

from types import SimpleNamespace

import pytest

from myai.config import ConfigError, ModelConfig
from myai.llm import OpenAIChatClient, ToolCall
from myai.usage import TokenUsage


class FakeCompletions:
    def __init__(self, completion):
        self._completion = completion
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self._completion


class FakeOpenAI:
    def __init__(self, completion):
        self.completions = FakeCompletions(completion)
        self.chat = SimpleNamespace(completions=self.completions)


def make_completion(content=None, tool_calls=None, usage=None, **extra):
    message = SimpleNamespace(content=content, tool_calls=tool_calls, **extra)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_parses_text_and_passes_request_options():
    fake = FakeOpenAI(make_completion(content="你好"))
    config = ModelConfig(name="x", model="gpt-x", base_url="http://localhost:1/v1", api_key="k")
    client = OpenAIChatClient(config, client=fake)
    messages = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function", "function": {"name": "bash"}}]

    reply = client.chat(messages, tools)

    assert reply.content == "你好"
    assert reply.tool_calls == ()
    assert fake.completions.requests == [{"model": "gpt-x", "messages": messages, "tools": tools}]


def test_parses_tool_calls_and_omits_empty_tools():
    calls = [
        SimpleNamespace(
            id="call_1", function=SimpleNamespace(name="bash", arguments='{"command": "ls"}')
        ),
        SimpleNamespace(id="call_2", function=SimpleNamespace(name="bash", arguments=None)),
    ]
    fake = FakeOpenAI(make_completion(content=None, tool_calls=calls))
    client = OpenAIChatClient(ModelConfig("x", "m"), client=fake)

    reply = client.chat([{"role": "user", "content": "hi"}], [])

    assert reply.content == ""
    assert reply.tool_calls == (
        ToolCall("call_1", "bash", '{"command": "ls"}'),
        ToolCall("call_2", "bash", "{}"),
    )
    assert "tools" not in fake.completions.requests[0]


def test_empty_choices_raise():
    fake = FakeOpenAI(SimpleNamespace(choices=[]))
    client = OpenAIChatClient(ModelConfig("x", "m"), client=fake)
    with pytest.raises(RuntimeError, match="choices"):
        client.chat([], [])


def test_missing_api_key_for_default_endpoint():
    with pytest.raises(ConfigError, match="API key"):
        OpenAIChatClient(ModelConfig("x", "m"))


def test_custom_base_url_does_not_require_api_key():
    client = OpenAIChatClient(ModelConfig("local", "m", base_url="http://localhost:11434/v1"))
    assert client is not None


def test_parses_usage():
    usage = SimpleNamespace(prompt_tokens=120, completion_tokens=30, total_tokens=150)
    fake = FakeOpenAI(make_completion(content="hi", usage=usage))
    client = OpenAIChatClient(ModelConfig("x", "m"), client=fake)

    reply = client.chat([{"role": "user", "content": "hi"}], [])

    assert reply.usage == TokenUsage(prompt_tokens=120, completion_tokens=30, total_tokens=150)


def test_usage_is_none_when_absent():
    fake = FakeOpenAI(make_completion(content="hi"))
    client = OpenAIChatClient(ModelConfig("x", "m"), client=fake)
    assert client.chat([], []).usage is None


def test_usage_total_falls_back_to_sum():
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=None)
    fake = FakeOpenAI(make_completion(content="hi", usage=usage))
    client = OpenAIChatClient(ModelConfig("x", "m"), client=fake)
    assert client.chat([], []).usage == TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_parses_reasoning(field):
    fake = FakeOpenAI(make_completion(content="答案", **{field: "  先分析问题  "}))
    client = OpenAIChatClient(ModelConfig("x", "m"), client=fake)

    reply = client.chat([{"role": "user", "content": "hi"}], [])

    assert reply.reasoning == "先分析问题"
    assert reply.content == "答案"


def test_reasoning_content_preferred_over_reasoning():
    fake = FakeOpenAI(make_completion(content="答案", reasoning_content="详细推理", reasoning="简短"))
    client = OpenAIChatClient(ModelConfig("x", "m"), client=fake)
    assert client.chat([], []).reasoning == "详细推理"


@pytest.mark.parametrize(
    "extra",
    [{}, {"reasoning_content": "   "}, {"reasoning": 123}, {"reasoning_content": None}],
)
def test_missing_or_invalid_reasoning_is_empty(extra):
    fake = FakeOpenAI(make_completion(content="hi", **extra))
    client = OpenAIChatClient(ModelConfig("x", "m"), client=fake)
    assert client.chat([], []).reasoning == ""

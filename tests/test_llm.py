from types import SimpleNamespace

import pytest

from myai.config import ConfigError, ModelConfig
from myai.llm import OpenAIChatClient, ToolCall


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


def make_completion(content=None, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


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

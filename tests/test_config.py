from pathlib import Path

import pytest

from myai.config import ConfigError, load_config


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_env_fallback_when_no_config_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = {
        "OPENAI_API_KEY": "sk-test",
        "OPENAI_BASE_URL": "https://example.com/v1",
        "OPENAI_MODEL": "gpt-test",
    }
    model = load_config(env=env).resolve()
    assert model.name == "default"
    assert model.model == "gpt-test"
    assert model.base_url == "https://example.com/v1"
    assert model.api_key == "sk-test"


def test_env_fallback_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = load_config(env={}).resolve()
    assert model.model == "gpt-4o-mini"
    assert model.base_url is None
    assert model.api_key == ""


def test_auto_discovers_myai_toml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write(
        tmp_path / "myai.toml",
        """
default_model = "a"

[models.a]
model = "model-a"
api_key = "k-a"

[models.b]
model = "model-b"
base_url = "http://localhost:8000/v1"
""",
    )
    config = load_config(env={})
    assert config.default_model == "a"
    assert config.resolve().model == "model-a"
    assert config.resolve("b").base_url == "http://localhost:8000/v1"


def test_api_key_env_and_explicit_key(tmp_path):
    path = write(
        tmp_path / "myai.toml",
        """
[models.a]
model = "m-a"
api_key_env = "KEY_A"

[models.b]
model = "m-b"
api_key = "explicit"
api_key_env = "KEY_B"
""",
    )
    env = {"KEY_A": "from-env", "OPENAI_API_KEY": "openai-key", "KEY_B": "ignored"}
    config = load_config(path, env=env)
    assert config.default_model == "a"  # 未指定时取第一个定义的模型
    assert config.resolve("a").api_key == "from-env"
    assert config.resolve("b").api_key == "explicit"


def test_default_profile_preferred_over_first(tmp_path):
    path = write(
        tmp_path / "myai.toml",
        """
[models.first]
model = "m1"

[models.default]
model = "m2"
""",
    )
    config = load_config(path, env={})
    assert config.default_model == "default"
    assert config.resolve().model == "m2"


def test_api_key_defaults_to_openai_env(tmp_path):
    path = write(tmp_path / "myai.toml", '[models.a]\nmodel = "m"\n')
    assert load_config(path, env={"OPENAI_API_KEY": "sk-1"}).resolve().api_key == "sk-1"


def test_explicit_directory_is_used_for_lookup(tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    project = tmp_path / "project"
    elsewhere.mkdir()
    project.mkdir()
    (elsewhere / "myai.toml").write_text('[models.a]\nmodel = "from-cwd"\n', encoding="utf-8")
    (project / "myai.toml").write_text('[models.a]\nmodel = "from-project"\n', encoding="utf-8")
    monkeypatch.chdir(elsewhere)
    assert load_config(directory=project, env={}).resolve().model == "from-project"
    assert load_config(env={}).resolve().model == "from-cwd"


def test_missing_explicit_file(tmp_path):
    with pytest.raises(ConfigError, match="不存在"):
        load_config(tmp_path / "missing.toml", env={})


def test_invalid_toml(tmp_path):
    path = write(tmp_path / "myai.toml", "[models.a\nmodel = 'x'")
    with pytest.raises(ConfigError, match="TOML"):
        load_config(path, env={})


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "没有定义模型"),
        ("[models.a]\nbase_url = 'http://x'\n", "缺少必填项 model"),
        ("[models]\nfoo = 1\n", "格式错误"),
        ("[models.a]\nmodel = 123\n", "必须是字符串"),
        ("default_model = 'nope'\n[models.a]\nmodel = 'm'\n", "default_model"),
    ],
)
def test_invalid_configs(tmp_path, text, match):
    path = write(tmp_path / "myai.toml", text)
    with pytest.raises(ConfigError, match=match):
        load_config(path, env={})


def test_resolve_unknown_model(tmp_path):
    path = write(tmp_path / "myai.toml", '[models.a]\nmodel = "m"\n')
    config = load_config(path, env={})
    with pytest.raises(ConfigError, match="nope"):
        config.resolve("nope")


def test_context_window_from_toml(tmp_path):
    path = write(
        tmp_path / "myai.toml",
        '[models.a]\nmodel = "m"\ncontext_window = 128000\n',
    )
    assert load_config(path, env={}).resolve().context_window == 128000


def test_context_window_from_env_fallback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = load_config(env={"OPENAI_CONTEXT_WINDOW": "64000"}).resolve()
    assert model.context_window == 64000


@pytest.mark.parametrize("raw", ["abc", "0", "-1", "1.5"])
def test_invalid_context_window_in_env(tmp_path, monkeypatch, raw):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError, match="OPENAI_CONTEXT_WINDOW"):
        load_config(env={"OPENAI_CONTEXT_WINDOW": raw})


@pytest.mark.parametrize("value", ["0", "-10", '"128000"', "true"])
def test_invalid_context_window_in_toml(tmp_path, value):
    path = write(
        tmp_path / "myai.toml",
        f'[models.a]\nmodel = "m"\ncontext_window = {value}\n',
    )
    with pytest.raises(ConfigError, match="context_window"):
        load_config(path, env={})


def test_tool_output_lines_default_env_and_toml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_config(env={}).tool_output_lines == 3
    assert load_config(env={"MYAI_TOOL_OUTPUT_LINES": "5"}).tool_output_lines == 5
    assert load_config(env={"MYAI_TOOL_OUTPUT_LINES": "0"}).tool_output_lines == 0

    path = write(
        tmp_path / "myai.toml",
        'tool_output_lines = 7\n\n[models.a]\nmodel = "m"\n',
    )
    assert load_config(path, env={}).tool_output_lines == 7


@pytest.mark.parametrize("raw", ["-1", "abc", "1.5"])
def test_invalid_tool_output_lines_in_env(tmp_path, monkeypatch, raw):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError, match="MYAI_TOOL_OUTPUT_LINES"):
        load_config(env={"MYAI_TOOL_OUTPUT_LINES": raw})


@pytest.mark.parametrize("value", ["-1", '"3"', "true", "1.5"])
def test_invalid_tool_output_lines_in_toml(tmp_path, value):
    path = write(
        tmp_path / "myai.toml",
        f'tool_output_lines = {value}\n\n[models.a]\nmodel = "m"\n',
    )
    with pytest.raises(ConfigError, match="tool_output_lines"):
        load_config(path, env={})

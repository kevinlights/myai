from pathlib import Path

import pytest

from myai.config import (
    DEFAULT_CONFIG_TOML,
    DEFAULT_THINKING_PREVIEW_CHARS,
    ConfigError,
    ensure_default_config,
    load_config,
)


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


def test_thinking_preview_chars_default_and_toml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert (
        load_config(env={}).thinking_preview_chars == DEFAULT_THINKING_PREVIEW_CHARS
    )

    path = write(
        tmp_path / "myai.toml",
        'thinking_preview_chars = 7\n\n[models.a]\nmodel = "m"\n',
    )
    assert load_config(path, env={}).thinking_preview_chars == 7

    path = write(
        tmp_path / "myai.toml",
        'thinking_preview_chars = 0\n\n[models.a]\nmodel = "m"\n',
    )
    assert load_config(path, env={}).thinking_preview_chars == 0


@pytest.mark.parametrize("value", ["-1", '"20"', "true", "1.5"])
def test_invalid_thinking_preview_chars_in_toml(tmp_path, value):
    path = write(
        tmp_path / "myai.toml",
        f'thinking_preview_chars = {value}\n\n[models.a]\nmodel = "m"\n',
    )
    with pytest.raises(ConfigError, match="thinking_preview_chars"):
        load_config(path, env={})


USER_CONFIG_TEXT = """
tool_output_lines = 2
default_model = "default"

[models.default]
model = "file-model"
base_url = "http://file/v1"
api_key_env = "OPENAI_API_KEY"
context_window = 1000

[models.other]
model = "other-model"
"""


def write_user_config(text: str = USER_CONFIG_TEXT) -> Path:
    path = Path.home() / ".myai" / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_reads_user_config_when_no_local_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_user_config()
    config = load_config(env={"OPENAI_API_KEY": "sk-user"})
    assert config.default_model == "default"
    assert config.tool_output_lines == 2
    model = config.resolve()
    assert model.model == "file-model"
    assert model.base_url == "http://file/v1"
    assert model.api_key == "sk-user"
    assert model.context_window == 1000
    assert config.resolve("other").model == "other-model"


def test_local_config_wins_over_user_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_user_config()
    write(
        tmp_path / "myai.toml",
        'tool_output_lines = 4\n[models.local]\nmodel = "local-model"\n',
    )
    config = load_config(env={"OPENAI_MODEL": "env-model"})
    assert config.resolve().model == "local-model"
    assert config.tool_output_lines == 4


def test_env_overrides_fields_of_user_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_user_config()
    env = {
        "OPENAI_API_KEY": "sk-env",
        "OPENAI_MODEL": "env-model",
        "OPENAI_BASE_URL": "http://env/v1",
        "OPENAI_CONTEXT_WINDOW": "2000",
        "MYAI_TOOL_OUTPUT_LINES": "5",
    }
    config = load_config(env=env)
    assert config.default_model == "default"
    assert config.tool_output_lines == 5
    model = config.resolve()
    assert model.model == "env-model"
    assert model.base_url == "http://env/v1"
    assert model.context_window == 2000
    assert model.api_key == "sk-env"
    assert config.resolve("other").model == "other-model"


def test_env_base_url_alone_keeps_user_config_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_user_config()
    config = load_config(env={"OPENAI_BASE_URL": "http://env/v1"})
    model = config.resolve()
    assert model.model == "file-model"
    assert model.base_url == "http://env/v1"
    assert model.context_window == 1000


def test_invalid_env_override_with_user_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_user_config()
    with pytest.raises(ConfigError, match="OPENAI_CONTEXT_WINDOW"):
        load_config(env={"OPENAI_CONTEXT_WINDOW": "abc"})
    with pytest.raises(ConfigError, match="MYAI_TOOL_OUTPUT_LINES"):
        load_config(env={"MYAI_TOOL_OUTPUT_LINES": "-1"})


def test_invalid_user_config_reports_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = write_user_config("[models.default\nmodel = 'x'\n")
    with pytest.raises(ConfigError, match=f"不是合法的 TOML：{path}"):
        load_config(env={})


def test_ensure_default_config_creates_template_without_overwrite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = ensure_default_config()
    assert path == Path.home() / ".myai" / "config.toml"
    assert path.read_text(encoding="utf-8") == DEFAULT_CONFIG_TOML
    assert path.stat().st_mode & 0o777 == 0o600

    config = load_config(env={})
    assert config.resolve().model == "gpt-4o-mini"
    assert config.resolve().context_window == 128000
    assert config.thinking_preview_chars == DEFAULT_THINKING_PREVIEW_CHARS

    path.write_text(USER_CONFIG_TEXT, encoding="utf-8")
    assert ensure_default_config() == path
    assert path.read_text(encoding="utf-8") == USER_CONFIG_TEXT


def test_ensure_default_config_rejects_non_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = Path.home() / ".myai" / "config.toml"
    target.mkdir(parents=True)
    with pytest.raises(ConfigError, match="不是文件"):
        ensure_default_config()

"""配置加载：从 TOML 文件或环境变量得到模型配置。"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

DEFAULT_CONFIG_FILE = "myai.toml"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TOOL_OUTPUT_LINES = 3


class ConfigError(ValueError):
    """配置缺失或格式错误。"""


@dataclass(frozen=True)
class ModelConfig:
    name: str
    model: str
    base_url: str | None = None
    api_key: str = ""
    context_window: int | None = None


@dataclass(frozen=True)
class AppConfig:
    models: dict[str, ModelConfig]
    default_model: str
    tool_output_lines: int = DEFAULT_TOOL_OUTPUT_LINES

    def resolve(self, name: str | None = None) -> ModelConfig:
        """按名称取模型配置；name 为空时使用默认模型。"""
        key = name or self.default_model
        try:
            return self.models[key]
        except KeyError:
            available = "、".join(self.models) or "无"
            raise ConfigError(f"未找到模型配置 {key!r}，可用配置：{available}") from None


def load_config(
    path: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    directory: Path | None = None,
) -> AppConfig:
    """加载配置。

    path 为 None 时尝试读取 directory（默认当前目录）下的 myai.toml；
    若文件不存在则回退到环境变量：OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL /
    OPENAI_CONTEXT_WINDOW。
    """
    env = os.environ if env is None else env
    if path is None:
        base = Path.cwd() if directory is None else directory
        candidate = base / DEFAULT_CONFIG_FILE
        if not candidate.is_file():
            return _config_from_env(env)
        path = candidate
    elif not path.is_file():
        raise ConfigError(f"配置文件不存在：{path}")

    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"配置文件不是合法的 TOML：{path}（{exc}）") from exc
    return _config_from_toml(data, env)


def _config_from_env(env: Mapping[str, str]) -> AppConfig:
    profile = ModelConfig(
        name="default",
        model=(env.get("OPENAI_MODEL") or DEFAULT_MODEL).strip(),
        base_url=(env.get("OPENAI_BASE_URL") or "").strip() or None,
        api_key=(env.get("OPENAI_API_KEY") or "").strip(),
        context_window=_parse_context_window(env.get("OPENAI_CONTEXT_WINDOW", "")),
    )
    return AppConfig(
        models={"default": profile},
        default_model="default",
        tool_output_lines=_parse_tool_output_lines(env.get("MYAI_TOOL_OUTPUT_LINES", "")),
    )


def _config_from_toml(data: dict[str, Any], env: Mapping[str, str]) -> AppConfig:
    raw_models = data.get("models")
    if not isinstance(raw_models, dict) or not raw_models:
        raise ConfigError("配置文件中没有定义模型，请添加 [models.<名称>] 配置段。")

    models = {name: _parse_model(name, spec, env) for name, spec in raw_models.items()}

    default_model = data.get("default_model")
    if default_model is None:
        default_model = "default" if "default" in models else next(iter(models))
    elif not isinstance(default_model, str) or default_model not in models:
        raise ConfigError(f"default_model {default_model!r} 未在 [models] 中定义。")

    tool_output_lines = data.get("tool_output_lines", DEFAULT_TOOL_OUTPUT_LINES)
    if (
        isinstance(tool_output_lines, bool)
        or not isinstance(tool_output_lines, int)
        or tool_output_lines < 0
    ):
        raise ConfigError("tool_output_lines 必须是非负整数。")

    return AppConfig(
        models=models,
        default_model=default_model,
        tool_output_lines=tool_output_lines,
    )


def _parse_model(name: str, spec: Any, env: Mapping[str, str]) -> ModelConfig:
    where = f"[models.{name}]"
    if not isinstance(spec, dict):
        raise ConfigError(f"{where} 格式错误，应为配置表。")

    model = _string_field(spec, "model", where)
    if not model:
        raise ConfigError(f"{where} 缺少必填项 model。")

    base_url = _string_field(spec, "base_url", where) or None
    api_key = _string_field(spec, "api_key", where)
    api_key_env = _string_field(spec, "api_key_env", where) or DEFAULT_API_KEY_ENV
    resolved_key = api_key or env.get(api_key_env, "").strip()

    context_window = spec.get("context_window")
    if context_window is not None and (
        isinstance(context_window, bool)
        or not isinstance(context_window, int)
        or context_window <= 0
    ):
        raise ConfigError(f"{where} 的 context_window 必须是正整数。")

    return ModelConfig(
        name=name,
        model=model,
        base_url=base_url,
        api_key=resolved_key,
        context_window=context_window,
    )


def _parse_context_window(raw: str) -> int | None:
    value = raw.strip()
    if not value:
        return None
    try:
        window = int(value)
    except ValueError:
        window = 0
    if window <= 0:
        raise ConfigError(f"OPENAI_CONTEXT_WINDOW 必须是正整数，当前为 {raw!r}。")
    return window


def _parse_tool_output_lines(raw: str) -> int:
    value = raw.strip()
    if not value:
        return DEFAULT_TOOL_OUTPUT_LINES
    try:
        lines = int(value)
    except ValueError:
        lines = -1
    if lines < 0:
        raise ConfigError(f"MYAI_TOOL_OUTPUT_LINES 必须是非负整数，当前为 {raw!r}。")
    return lines


def _string_field(spec: dict[str, Any], key: str, where: str) -> str:
    value = spec.get(key, "")
    if not isinstance(value, str):
        raise ConfigError(f"{where} 的 {key} 必须是字符串。")
    return value.strip()

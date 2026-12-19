"""配置加载：从 TOML 文件或环境变量得到模型配置。"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

DEFAULT_CONFIG_FILE = "myai.toml"
USER_CONFIG_DIR = ".myai"
USER_CONFIG_FILE = "config.toml"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TOOL_OUTPUT_LINES = 3
DEFAULT_THINKING_PREVIEW_CHARS = 200

DEFAULT_CONFIG_TOML = """\
# myai 默认配置文件：首次启动时自动生成到 ~/.myai/config.toml，可自由修改。
# 优先级：--config > 工作目录 myai.toml > 模型相关环境变量 > 本文件 > 内置默认值。
# 更完整的多模型配置示例见项目中的 myai.example.toml。

tool_output_lines = 3
thinking_preview_chars = 200             # 思考时在状态条右侧显示的最后 N 个思考字符（0 关闭）
default_model = "default"

[models.default]
model = "gpt-4o-mini"
api_key_env = "OPENAI_API_KEY"
# base_url = "https://api.openai.com/v1"  # 使用其他 OpenAI 兼容服务时取消注释并修改
context_window = 128000                 # 模型上下文窗口（token），用于显示上下文占比
"""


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
    thinking_preview_chars: int = DEFAULT_THINKING_PREVIEW_CHARS

    def resolve(self, name: str | None = None) -> ModelConfig:
        """按名称取模型配置；name 为空时使用默认模型。"""
        key = name or self.default_model
        try:
            return self.models[key]
        except KeyError:
            available = "、".join(self.models) or "无"
            raise ConfigError(f"未找到模型配置 {key!r}，可用配置：{available}") from None


def default_user_config_path() -> Path:
    """用户级默认配置文件路径：~/.myai/config.toml。"""
    return Path.home() / USER_CONFIG_DIR / USER_CONFIG_FILE


def ensure_default_config(path: Path | None = None) -> Path:
    """确保默认配置文件存在；仅在文件不存在时写入模板，不覆盖已有配置。"""
    target = path if path is not None else default_user_config_path()
    if target.is_file():
        return target
    if target.exists():
        raise ConfigError(f"默认配置路径不是文件：{target}")

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigError(f"无法创建配置目录 {target.parent}：{exc}") from exc

    try:
        # 以排他方式创建，避免并发启动时互相覆盖；配置可能包含密钥，权限设为 0600。
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return target
    except OSError as exc:
        raise ConfigError(f"无法写入默认配置文件 {target}：{exc}") from exc

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(DEFAULT_CONFIG_TOML)
    except OSError as exc:
        try:
            target.unlink()
        except OSError:
            pass
        raise ConfigError(f"无法写入默认配置文件 {target}：{exc}") from exc
    return target


def load_config(
    path: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    directory: Path | None = None,
) -> AppConfig:
    """加载配置。

    path 为 None 时按顺序尝试：directory（默认当前目录）下的 myai.toml →
    ~/.myai/config.toml（此时 OPENAI_MODEL / OPENAI_BASE_URL /
    OPENAI_CONTEXT_WINDOW / MYAI_TOOL_OUTPUT_LINES 按字段覆盖文件配置）→
    环境变量回退（OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL /
    OPENAI_CONTEXT_WINDOW / MYAI_TOOL_OUTPUT_LINES）。
    """
    env = os.environ if env is None else env
    from_user_config = False
    if path is None:
        base = Path.cwd() if directory is None else directory
        candidate = base / DEFAULT_CONFIG_FILE
        if candidate.is_file():
            path = candidate
        else:
            user_path = default_user_config_path()
            if user_path.is_file():
                path = user_path
                from_user_config = True
            else:
                return _config_from_env(env)
    elif not path.is_file():
        raise ConfigError(f"配置文件不存在：{path}")

    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"配置文件不是合法的 TOML：{path}（{exc}）") from exc
    config = _config_from_toml(data, env)
    if from_user_config:
        config = _apply_env_overrides(config, env)
    return config


def _apply_env_overrides(config: AppConfig, env: Mapping[str, str]) -> AppConfig:
    """读取 ~/.myai/config.toml 时，用环境变量按字段覆盖默认模型和顶层配置。"""
    overrides: dict[str, Any] = {}

    model = (env.get("OPENAI_MODEL") or "").strip()
    if model:
        overrides["model"] = model
    base_url = (env.get("OPENAI_BASE_URL") or "").strip()
    if base_url:
        overrides["base_url"] = base_url
    context_window = _parse_context_window(env.get("OPENAI_CONTEXT_WINDOW", ""))
    if context_window is not None:
        overrides["context_window"] = context_window

    models = dict(config.models)
    if overrides:
        models[config.default_model] = replace(
            models[config.default_model], **overrides
        )

    raw_lines = env.get("MYAI_TOOL_OUTPUT_LINES", "")
    tool_output_lines = (
        _parse_tool_output_lines(raw_lines)
        if raw_lines.strip()
        else config.tool_output_lines
    )
    return replace(config, models=models, tool_output_lines=tool_output_lines)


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

    thinking_preview_chars = data.get(
        "thinking_preview_chars", DEFAULT_THINKING_PREVIEW_CHARS
    )
    if (
        isinstance(thinking_preview_chars, bool)
        or not isinstance(thinking_preview_chars, int)
        or thinking_preview_chars < 0
    ):
        raise ConfigError("thinking_preview_chars 必须是非负整数。")

    return AppConfig(
        models=models,
        default_model=default_model,
        tool_output_lines=tool_output_lines,
        thinking_preview_chars=thinking_preview_chars,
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

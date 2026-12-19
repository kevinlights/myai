"""命令行入口：所有配置均可通过参数指定，支持一次性执行或交互式对话。"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from .agent import DEFAULT_MAX_TURNS, Agent
from .approval import ConsoleApprover
from .config import AppConfig, ConfigError, ModelConfig, load_config
from .console import read_line
from .llm import OpenAIChatClient
from .prompt import build_system_prompt
from .tools.bash import BashTool
from .usage import format_usage


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="myai",
        description="最简化的 AI harness：OpenAI 兼容模型 + 需人工确认的 bash 工具。",
    )
    parser.add_argument(
        "-c", "--config", type=Path, default=None,
        help="TOML 配置文件路径（默认读取工作目录下的 myai.toml）",
    )
    parser.add_argument(
        "-P", "--profile", default=None, metavar="NAME",
        help="模型配置名，对应 [models.<名称>]（默认取配置中的 default_model）",
    )
    parser.add_argument(
        "-m", "--model", default=None, metavar="MODEL",
        help="模型名，覆盖配置中的 model",
    )
    parser.add_argument(
        "--base-url", "--url", dest="base_url", default=None, metavar="URL",
        help="OpenAI 兼容接口地址，覆盖配置中的 base_url",
    )
    key_group = parser.add_mutually_exclusive_group()
    key_group.add_argument(
        "--api-key", default=None, metavar="KEY",
        help="API key，覆盖配置中的 api_key",
    )
    key_group.add_argument(
        "--api-key-env", default=None, metavar="VAR",
        help="从环境变量 VAR 读取 API key，覆盖配置中的 api_key_env",
    )
    parser.add_argument(
        "--context-window", type=_positive_int, default=None, metavar="TOKENS",
        help="模型上下文窗口大小（token 数），用于计算上下文占比",
    )
    parser.add_argument(
        "-C", "--cwd", type=Path, default=None,
        help="工作目录（默认当前目录）：bash 在此执行，并读取其中的 AGENTS.md 与 myai.toml",
    )
    parser.add_argument(
        "-p", "--prompt", default=None,
        help="一次性执行的提示词；省略则进入交互模式",
    )
    parser.add_argument(
        "--max-turns", type=_positive_int, default=None,
        help=f"单次请求内模型的最大轮数（默认 {DEFAULT_MAX_TURNS}）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    cwd = (args.cwd.expanduser() if args.cwd else Path.cwd()).resolve()
    if not cwd.is_dir():
        print(f"错误：工作目录不存在：{cwd}", file=sys.stderr)
        return 2

    try:
        model = _resolve_model(load_config(args.config, directory=cwd), args)
        agent = _build_agent(model=model, cwd=cwd, max_turns=args.max_turns)
    except (ConfigError, ValueError) as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2

    if args.prompt is not None:
        return _run_once(agent, model, args.prompt)
    return _run_repl(agent, model, cwd)


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"不是整数：{value!r}") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return number


def _resolve_model(config: AppConfig, args: argparse.Namespace) -> ModelConfig:
    """以选中的模型配置为基准，应用命令行参数覆盖。"""
    profile = config.resolve(args.profile)
    overrides: dict[str, Any] = {}

    if args.model is not None:
        if not args.model.strip():
            raise ConfigError("--model 不能为空。")
        overrides["model"] = args.model.strip()
    if args.base_url is not None:
        if not args.base_url.strip():
            raise ConfigError("--base-url 不能为空。")
        overrides["base_url"] = args.base_url.strip()
    if args.api_key is not None:
        overrides["api_key"] = args.api_key.strip()
    if args.api_key_env is not None:
        env_name = args.api_key_env.strip()
        if not env_name:
            raise ConfigError("--api-key-env 不能为空。")
        api_key = os.environ.get(env_name, "").strip()
        if not api_key:
            raise ConfigError(f"环境变量 {env_name} 未设置或为空。")
        overrides["api_key"] = api_key
    if args.context_window is not None:
        overrides["context_window"] = args.context_window

    return replace(profile, **overrides) if overrides else profile


def _build_agent(*, model: ModelConfig, cwd: Path, max_turns: int | None) -> Agent:
    return Agent(
        client=OpenAIChatClient(model),
        tools=[BashTool(cwd=cwd)],
        approver=ConsoleApprover(),
        system_prompt=build_system_prompt(cwd),
        max_turns=max_turns if max_turns is not None else DEFAULT_MAX_TURNS,
    )


def _usage_line(agent: Agent, model: ModelConfig) -> str:
    return f"上下文用量：{format_usage(agent.usage, model.context_window)}"


def _run_once(agent: Agent, model: ModelConfig, prompt: str) -> int:
    try:
        answer = agent.run(prompt)
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"请求失败：{_error_text(exc)}", file=sys.stderr)
        return 1
    if answer:
        print(answer)
    # 用量输出到 stderr，避免污染 stdout 中的回答
    print(_usage_line(agent, model), file=sys.stderr)
    return 0


def _run_repl(agent: Agent, model: ModelConfig, cwd: Path) -> int:
    window = f"，上下文窗口 {model.context_window:,}" if model.context_window else ""
    print(f"myai · 模型 {model.name}（{model.model}{window}）· 工作目录 {cwd}")
    print("输入 /exit 退出，/reset 清空对话上下文，/usage 查看上下文用量。")
    while True:
        try:
            text = read_line("\n你 > ").strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print("\n已退出。")
            return 0
        if not text:
            continue
        if text in {"/exit", "/quit"}:
            return 0
        if text == "/reset":
            agent.reset()
            print("已清空对话上下文。")
            continue
        if text == "/usage":
            print(_usage_line(agent, model))
            continue
        try:
            answer = agent.run(text)
        except KeyboardInterrupt:
            print("\n已中断本次请求。", file=sys.stderr)
            continue
        except Exception as exc:
            print(f"\n请求失败：{_error_text(exc)}", file=sys.stderr)
            continue
        print(f"\nAI > {answer}" if answer else "\nAI > （空回复）")
        print(f"\n{_usage_line(agent, model)}")


def _error_text(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__

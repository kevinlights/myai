"""命令行入口：一次性执行或交互式对话。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .agent import DEFAULT_MAX_TURNS, Agent
from .approval import ConsoleApprover
from .config import ConfigError, ModelConfig, load_config
from .llm import OpenAIChatClient
from .prompt import build_system_prompt
from .tools.bash import BashTool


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
        "-m", "--model", default=None,
        help="使用的模型配置名（默认取配置中的 default_model）",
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
        model = load_config(args.config, directory=cwd).resolve(args.model)
        agent = _build_agent(model=model, cwd=cwd, max_turns=args.max_turns)
    except (ConfigError, ValueError) as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2

    if args.prompt is not None:
        return _run_once(agent, args.prompt)
    return _run_repl(agent, model, cwd)


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"不是整数：{value!r}") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return number


def _build_agent(*, model: ModelConfig, cwd: Path, max_turns: int | None) -> Agent:
    return Agent(
        client=OpenAIChatClient(model),
        tools=[BashTool(cwd=cwd)],
        approver=ConsoleApprover(),
        system_prompt=build_system_prompt(cwd),
        max_turns=max_turns if max_turns is not None else DEFAULT_MAX_TURNS,
    )


def _run_once(agent: Agent, prompt: str) -> int:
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
    return 0


def _run_repl(agent: Agent, model: ModelConfig, cwd: Path) -> int:
    print(f"myai · 模型 {model.name}（{model.model}）· 工作目录 {cwd}")
    print("输入 /exit 退出，/reset 清空对话上下文。")
    while True:
        try:
            text = input("\n你 > ").strip()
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
        try:
            answer = agent.run(text)
        except KeyboardInterrupt:
            print("\n已中断本次请求。", file=sys.stderr)
            continue
        except Exception as exc:
            print(f"\n请求失败：{_error_text(exc)}", file=sys.stderr)
            continue
        print(f"\nAI > {answer}" if answer else "\nAI > （空回复）")


def _error_text(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__

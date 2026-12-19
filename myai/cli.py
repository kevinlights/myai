"""命令行入口：所有配置均可通过参数指定，支持一次性执行或交互式对话。"""

from __future__ import annotations

import argparse
import inspect
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from .agent import DEFAULT_MAX_TURNS, Agent, ModelCallReporter
from .approval import ApprovalDecision, ApprovalRequest, Approver, ConsoleApprover
from .cancel import CancelToken, EscapeController, TaskCancelled, current_cancel_token
from .config import (
    DEFAULT_TOOL_OUTPUT_LINES,
    AppConfig,
    ConfigError,
    ModelConfig,
    ensure_default_config,
    load_config,
)
from .console import read_line
from .llm import OpenAIChatClient

_DEFAULT_READ_LINE = read_line
from .prompt import build_system_prompt
from .session import Session, SessionError, SessionStore
from .tools.bash import BashTool
from .ui import (
    ICON_CANCEL,
    ICON_ERROR,
    ICON_RESET,
    ICON_WARNING,
    ConsoleReporter,
    Style,
    color_enabled,
    format_answer,
    format_banner,
    format_resume_hint,
    format_usage_line,
    format_user_prompt,
)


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
    parser.add_argument(
        "--color", choices=("auto", "always", "never"), default="auto",
        help="终端颜色模式：auto 自动检测 TTY/NO_COLOR，always 强制启用，never 关闭（默认 auto）",
    )
    parser.add_argument(
        "--tool-output-lines", type=_non_negative_int, default=None, metavar="N",
        help=(
            "每次工具执行后用灰色显示末尾 N 行输出和状态码"
            f"（默认 {DEFAULT_TOOL_OUTPUT_LINES}；0 只显示状态码）"
        ),
    )
    parser.add_argument(
        "--resume", default=None, metavar="SESSION_ID",
        help="恢复指定 session id 的会话（退出时会打印 myai --resume <session_id>）",
    )
    parser.add_argument(
        "--session-dir", type=Path, default=None, metavar="DIR",
        help="会话 JSONL 保存目录（默认 ~/.myai/sessions 或环境变量 MYAI_SESSION_DIR）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    style = Style(color_enabled(args.color, stream=sys.stdout))

    one_shot = args.prompt is not None
    reporter_stream = sys.stderr if one_shot else sys.stdout
    resume_stream = reporter_stream

    try:
        ensure_default_config()
    except ConfigError as exc:
        print(
            f"{ICON_WARNING} {style.warning('默认配置保存失败')}：{exc}",
            file=sys.stderr,
        )

    controller = EscapeController()
    resumed = False
    try:
        store = SessionStore(args.session_dir)
        if args.resume is not None:
            session: Session | None = store.load(args.resume)
            if args.cwd is not None:
                cwd = args.cwd.expanduser().resolve()
            elif session.cwd is not None:
                # 未显式指定 --cwd 时，恢复到会话创建时的工作目录。
                cwd = session.cwd.expanduser().resolve()
            else:
                cwd = Path.cwd().resolve()
            resumed = True
        else:
            session = None
            cwd = (args.cwd.expanduser() if args.cwd else Path.cwd()).resolve()
    except SessionError as exc:
        print(f"{ICON_ERROR} {style.error('会话错误')}：{exc}", file=sys.stderr)
        return 2

    if not cwd.is_dir():
        print(f"{ICON_ERROR} {style.error('错误')}：工作目录不存在：{cwd}", file=sys.stderr)
        return 2

    try:
        config = load_config(args.config, directory=cwd)
        model = _resolve_model(config, args)
        tool_output_lines = (
            args.tool_output_lines
            if args.tool_output_lines is not None
            else config.tool_output_lines
        )
        reporter = ConsoleReporter(
            style,
            stream=reporter_stream,
            tool_output_lines=tool_output_lines,
            thinking_preview_chars=config.thinking_preview_chars,
        )
        agent = _build_agent(
            model=model,
            cwd=cwd,
            max_turns=args.max_turns,
            style=style,
            reporter=reporter,
            controller=controller,
        )
        if session is not None:
            agent.load_history(session.messages)
        else:
            session = store.create(cwd=cwd, model=model.model)
    except SessionError as exc:
        print(f"{ICON_ERROR} {style.error('会话错误')}：{exc}", file=sys.stderr)
        return 2
    except (ConfigError, ValueError) as exc:
        print(f"{ICON_ERROR} {style.error('配置错误')}：{exc}", file=sys.stderr)
        return 2

    try:
        if args.prompt is not None:
            return _run_once(
                agent, model, args.prompt, style, controller, session=session
            )
        return _run_repl(
            agent,
            model,
            cwd,
            style,
            controller,
            session=session,
            resumed=resumed,
        )
    finally:
        _sync_session(session, agent)
        print(f"\n{format_resume_hint(session.session_id, style)}", file=resume_stream)


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"不是整数：{value!r}") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return number


def _non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"不是整数：{value!r}") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("必须是非负整数")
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


def _build_agent(
    *,
    model: ModelConfig,
    cwd: Path,
    max_turns: int | None,
    style: Style | None = None,
    reporter: ModelCallReporter | None = None,
    controller: EscapeController | None = None,
) -> Agent:
    approver: Approver = ConsoleApprover(style=style)
    if controller is not None:
        approver = _PausingApprover(approver, controller)
    return Agent(
        client=OpenAIChatClient(model),
        tools=[BashTool(cwd=cwd)],
        approver=approver,
        system_prompt=build_system_prompt(cwd),
        max_turns=max_turns if max_turns is not None else DEFAULT_MAX_TURNS,
        reporter=reporter,
    )


class _PausingApprover:
    """确认输入期间暂停 ESC 监听，把终端让给 prompt_toolkit；ESC 由输入层报告取消。"""

    def __init__(self, approver: Approver, controller: EscapeController) -> None:
        self._approver = approver
        self._controller = controller

    def request(self, request: ApprovalRequest) -> ApprovalDecision:
        token = current_cancel_token()
        if token is not None:
            token.raise_if_cancelled()
        with self._controller.paused():
            if token is not None:
                token.raise_if_cancelled()
            try:
                return self._approver.request(request)
            except TaskCancelled:
                if token is not None:
                    token.cancel()
                raise


def _usage_line(agent: Agent, model: ModelConfig, style: Style) -> str:
    return format_usage_line(agent.usage, model.context_window, style)


def _sync_session(session: Session | None, agent: Agent) -> None:
    """把 Agent 当前历史增量写入会话 JSONL；写入失败只提示不中断程序。"""
    if session is None:
        return
    try:
        session.sync(agent.history)
    except SessionError as exc:
        print(f"\n{ICON_ERROR} 会话保存失败：{exc}", file=sys.stderr)


def _run_once(
    agent: Agent,
    model: ModelConfig,
    prompt: str,
    style: Style,
    controller: EscapeController | None = None,
    session: Session | None = None,
) -> int:
    controller = controller if controller is not None else EscapeController()
    token = CancelToken()
    try:
        try:
            with controller.watch(token):
                answer = agent.run(prompt, cancel_token=token)
        except TaskCancelled:
            print(f"\n{ICON_CANCEL} {style.warning('已取消当前任务。')}", file=sys.stderr)
            return 130
        except KeyboardInterrupt:
            print(f"\n{ICON_CANCEL} {style.warning('已中断。')}", file=sys.stderr)
            return 130
        except Exception as exc:
            print(
                f"{ICON_ERROR} {style.error('请求失败')}：{_error_text(exc)}",
                file=sys.stderr,
            )
            return 1
        if answer:
            print(answer)
        # 用量输出到 stderr，避免污染 stdout 中的回答
        print(_usage_line(agent, model, style), file=sys.stderr)
        return 0
    finally:
        _sync_session(session, agent)


def _run_repl(
    agent: Agent,
    model: ModelConfig,
    cwd: Path,
    style: Style,
    controller: EscapeController | None = None,
    session: Session | None = None,
    resumed: bool = False,
) -> int:
    controller = controller if controller is not None else EscapeController()
    print(
        format_banner(
            model,
            cwd,
            style,
            session_id=session.session_id if session is not None else None,
            resumed=resumed,
            message_count=len(session.messages) if session is not None else 0,
        )
    )
    while True:
        try:
            text = _read_user_input(format_user_prompt(style)).strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print(f"\n{style.muted('已退出。')}")
            return 0
        if not text:
            continue
        if text in {"/exit", "/quit"}:
            return 0
        if text == "/reset":
            agent.reset()
            _sync_session(session, agent)
            print(f"{ICON_RESET} {style.info('已清空对话上下文。')}")
            continue
        if text == "/usage":
            print(_usage_line(agent, model, style))
            continue
        token = CancelToken()
        try:
            try:
                with controller.watch(token):
                    answer = agent.run(text, cancel_token=token)
            except TaskCancelled:
                print(
                    f"\n{ICON_CANCEL} {style.warning('已取消当前任务。')}",
                    file=sys.stderr,
                )
                continue
            except KeyboardInterrupt:
                print(
                    f"\n{ICON_CANCEL} {style.warning('已中断本次请求。')}",
                    file=sys.stderr,
                )
                continue
            except Exception as exc:
                print(
                    f"\n{ICON_ERROR} {style.error('请求失败')}：{_error_text(exc)}",
                    file=sys.stderr,
                )
                continue
            print(format_answer(answer, style))
            print(f"\n{_usage_line(agent, model, style)}")
        finally:
            _sync_session(session, agent)


def _read_user_input(prompt: str) -> str:
    """读取交互输入，启用 Shift+Enter 多行输入；兼容测试中替换的单参数 read_line。"""
    if read_line is _DEFAULT_READ_LINE:
        return read_line(prompt, multiline=True)
    try:
        parameters = inspect.signature(read_line).parameters.values()
    except (TypeError, ValueError):
        return read_line(prompt)
    if any(parameter.name == "multiline" for parameter in parameters):
        return read_line(prompt, multiline=True)
    return read_line(prompt)


def _error_text(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__

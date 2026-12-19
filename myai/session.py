"""简单的 session 管理：每个会话保存为独立的 JSONL 文件，可按 session id 恢复。"""

from __future__ import annotations

import copy
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

SESSION_ID_LENGTH = 8
_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


class SessionError(ValueError):
    """会话不存在、session id 无效或 JSONL 文件损坏。"""


class Session:
    """一个会话：元数据 + 非 system 消息历史，增量追加到 JSONL 文件。"""

    def __init__(
        self,
        session_id: str,
        path: Path,
        *,
        cwd: Path | None = None,
        model: str = "",
        created_at: str = "",
        messages: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self.session_id = session_id
        self.path = path
        self.cwd = cwd
        self.model = model
        self.created_at = created_at
        self.messages: list[dict[str, Any]] = [
            copy.deepcopy(dict(message)) for message in (messages or [])
        ]

    def sync(self, history: Sequence[Mapping[str, Any]]) -> None:
        """把 Agent 的历史同步到文件。

        只追加新消息；若历史被清空或回退（例如 /reset），先追加一条 reset 事件，
        再追加当前完整消息，保证 JSONL 回放后得到与当前 Agent 一致的历史。
        """
        current = [
            copy.deepcopy(dict(message))
            for message in history
            if message.get("role") != "system"
        ]
        if current == self.messages:
            return

        common = 0
        limit = min(len(current), len(self.messages))
        while common < limit and current[common] == self.messages[common]:
            common += 1

        events: list[dict[str, Any]] = []
        if common < len(self.messages):
            events.append({"type": "reset"})
            base = 0
        else:
            base = common
        events.extend(
            {"type": "message", "message": message} for message in current[base:]
        )
        self._append(events)
        self.messages = current

    def _append(self, events: Sequence[Mapping[str, Any]]) -> None:
        if not events:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                for event in events:
                    handle.write(json.dumps(event, ensure_ascii=False) + "\n")
                handle.flush()
        except OSError as exc:
            raise SessionError(f"无法写入会话文件 {self.path}：{exc}") from exc


class SessionStore:
    """会话仓库：负责生成 session id、创建会话文件以及加载 JSONL 会话。"""

    def __init__(self, directory: Path | str | None = None) -> None:
        if directory is None:
            env_dir = os.environ.get("MYAI_SESSION_DIR", "").strip()
            if env_dir:
                directory = Path(env_dir).expanduser()
            else:
                directory = Path.home() / ".myai" / "sessions"
        self.directory = Path(directory).expanduser()

    def path_for(self, session_id: str) -> Path:
        return self.directory / f"{session_id}.jsonl"

    def create(self, *, cwd: Path, model: str = "") -> Session:
        """生成新的 session id，创建 JSONL 文件并写入 meta 行。"""
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SessionError(f"无法创建会话目录 {self.directory}：{exc}") from exc

        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for _ in range(20):
            session_id = uuid.uuid4().hex[:SESSION_ID_LENGTH]
            path = self.path_for(session_id)
            meta = {
                "type": "meta",
                "version": 1,
                "session_id": session_id,
                "created_at": created_at,
                "cwd": str(cwd),
                "model": model,
            }
            try:
                with path.open("x", encoding="utf-8") as handle:
                    handle.write(json.dumps(meta, ensure_ascii=False) + "\n")
            except FileExistsError:
                continue
            except OSError as exc:
                raise SessionError(f"无法创建会话文件 {path}：{exc}") from exc
            return Session(
                session_id=session_id,
                path=path,
                cwd=Path(cwd),
                model=model,
                created_at=created_at,
            )
        raise SessionError("无法生成唯一的 session id，请重试。")

    def load(self, session_id: str) -> Session:
        """按 session id 读取 JSONL 会话（回放 reset 事件得到当前消息历史）。"""
        session_id = session_id.strip()
        if not _SESSION_ID_PATTERN.fullmatch(session_id):
            raise SessionError(f"无效的 session id：{session_id!r}")
        path = self.path_for(session_id)
        if not path.is_file():
            raise SessionError(f"未找到会话 {session_id}（目录：{self.directory}）")
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise SessionError(f"无法读取会话文件 {path}：{exc}") from exc

        cwd: Path | None = None
        model = ""
        created_at = ""
        messages: list[dict[str, Any]] = []
        has_meta = False
        for lineno, raw in enumerate(text.splitlines(), 1):
            if not raw.strip():
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise SessionError(
                    f"会话文件损坏：{path} 第 {lineno} 行不是合法 JSON。"
                ) from exc
            if not isinstance(event, dict):
                raise SessionError(f"会话文件损坏：{path} 第 {lineno} 行格式错误。")

            kind = event.get("type")
            if kind == "meta":
                has_meta = True
                if isinstance(event.get("cwd"), str) and event["cwd"]:
                    cwd = Path(event["cwd"])
                if isinstance(event.get("model"), str):
                    model = event["model"]
                if isinstance(event.get("created_at"), str):
                    created_at = event["created_at"]
            elif kind == "message":
                message = event.get("message")
                if (
                    not isinstance(message, dict)
                    or message.get("role") not in {"user", "assistant", "tool"}
                ):
                    raise SessionError(
                        f"会话文件损坏：{path} 第 {lineno} 行消息格式错误。"
                    )
                messages.append(message)
            elif kind == "reset":
                messages.clear()
            else:
                raise SessionError(
                    f"会话文件损坏：{path} 第 {lineno} 行未知事件类型 {kind!r}。"
                )

        if not has_meta:
            raise SessionError(f"会话文件损坏：{path} 缺少 meta 记录。")

        return Session(
            session_id=session_id,
            path=path,
            cwd=cwd,
            model=model,
            created_at=created_at,
            messages=messages,
        )

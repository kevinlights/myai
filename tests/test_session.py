import json
import re

import pytest

from myai.session import SessionError, SessionStore


def _read_events(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_create_generates_session_id_and_meta_line(tmp_path):
    store = SessionStore(tmp_path / "sessions")
    session = store.create(cwd=tmp_path, model="gpt-test")

    assert re.fullmatch(r"[0-9a-f]{8}", session.session_id)
    assert session.path == tmp_path / "sessions" / f"{session.session_id}.jsonl"
    assert session.path.is_file()
    assert session.messages == []
    events = _read_events(session.path)
    assert len(events) == 1
    meta = events[0]
    assert meta["type"] == "meta"
    assert meta["version"] == 1
    assert meta["session_id"] == session.session_id
    assert meta["cwd"] == str(tmp_path)
    assert meta["model"] == "gpt-test"
    assert meta["created_at"]


def test_create_generates_different_ids(tmp_path):
    store = SessionStore(tmp_path)
    ids = {store.create(cwd=tmp_path).session_id for _ in range(5)}
    assert len(ids) == 5
    assert all((tmp_path / f"{sid}.jsonl").is_file() for sid in ids)


def test_sync_appends_incrementally_and_load_restores(tmp_path):
    store = SessionStore(tmp_path)
    session = store.create(cwd=tmp_path, model="m")
    history = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好呀"},
    ]

    session.sync(history)
    assert session.messages == history[1:]
    first_lines = session.path.read_text(encoding="utf-8").splitlines()
    assert len(first_lines) == 3  # meta + 2 条消息
    assert [e["type"] for e in _read_events(session.path)] == ["meta", "message", "message"]

    # 无变化时不写文件
    session.sync(history)
    assert session.path.read_text(encoding="utf-8").splitlines() == first_lines

    # 新增消息只追加新行
    history.append({"role": "user", "content": "继续"})
    history.append({"role": "assistant", "content": "好的"})
    session.sync(history)
    events = _read_events(session.path)
    assert [e["type"] for e in events] == ["meta", "message", "message", "message", "message"]

    loaded = store.load(session.session_id)
    assert loaded.session_id == session.session_id
    assert loaded.cwd == tmp_path
    assert loaded.model == "m"
    assert loaded.messages == history[1:]


def test_sync_reset_appends_reset_event_and_load_clears_history(tmp_path):
    store = SessionStore(tmp_path)
    session = store.create(cwd=tmp_path)
    session.sync([
        {"role": "user", "content": "旧问题"},
        {"role": "assistant", "content": "旧回答"},
    ])

    session.sync([{"role": "system", "content": "SYS"}])
    assert session.messages == []
    events = _read_events(session.path)
    assert events[-1] == {"type": "reset"}
    assert store.load(session.session_id).messages == []

    session.sync([
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "新问题"},
        {"role": "assistant", "content": "新回答"},
    ])
    assert store.load(session.session_id).messages == [
        {"role": "user", "content": "新问题"},
        {"role": "assistant", "content": "新回答"},
    ]


def test_sync_rewrites_when_history_diverges(tmp_path):
    store = SessionStore(tmp_path)
    session = store.create(cwd=tmp_path)
    session.sync([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
    ])
    # 历史被回退/替换：追加 reset + 当前完整历史，加载结果与当前历史一致
    updated = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "different"},
    ]
    session.sync(updated)
    assert store.load(session.session_id).messages == updated


def test_sync_skips_system_messages_and_preserves_message_structures(tmp_path):
    session = SessionStore(tmp_path).create(cwd=tmp_path)
    history = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "run"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "exit_code: 0\n[stdout]\nok\n"},
    ]
    session.sync(history)
    assert session.messages == history[1:]
    assert SessionStore(tmp_path).load(session.session_id).messages == history[1:]


def test_session_store_uses_environment_directory(tmp_path, monkeypatch):
    custom = tmp_path / "custom-sessions"
    monkeypatch.setenv("MYAI_SESSION_DIR", str(custom))
    store = SessionStore()
    assert store.directory == custom
    session = store.create(cwd=tmp_path)
    assert session.path.parent == custom


def test_load_rejects_invalid_missing_and_corrupt_files(tmp_path):
    store = SessionStore(tmp_path)
    session = store.create(cwd=tmp_path)

    for bad_id in ["", "../x", "a/b", "a.b", "a b"]:
        with pytest.raises(SessionError):
            store.load(bad_id)

    with pytest.raises(SessionError, match="未找到会话"):
        store.load("deadbeef")

    corrupt = tmp_path / "badjson.jsonl"
    corrupt.write_text("{oops\n", encoding="utf-8")
    with pytest.raises(SessionError, match="合法 JSON"):
        store.load("badjson")

    non_dict = tmp_path / "nondict.jsonl"
    non_dict.write_text("[]\n", encoding="utf-8")
    with pytest.raises(SessionError, match="格式错误"):
        store.load("nondict")

    no_meta = tmp_path / "nometa.jsonl"
    no_meta.write_text('{"type":"message","message":{"role":"user","content":"hi"}}\n', encoding="utf-8")
    with pytest.raises(SessionError, match="缺少 meta"):
        store.load("nometa")

    bad_message = tmp_path / "badmessage.jsonl"
    bad_message.write_text(
        '{"type":"meta"}\n{"type":"message","message":{"role":"system","content":"x"}}\n',
        encoding="utf-8",
    )
    with pytest.raises(SessionError, match="消息格式错误"):
        store.load("badmessage")

    unknown = tmp_path / "unknown.jsonl"
    unknown.write_text('{"type":"meta"}\n{"type":"weird"}\n', encoding="utf-8")
    with pytest.raises(SessionError, match="未知事件类型"):
        store.load("unknown")

    assert session.session_id != "badjson"

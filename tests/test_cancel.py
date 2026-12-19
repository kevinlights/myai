import pytest

from myai import cancel as cancel_module
from myai.cancel import (
    CancelToken,
    EscapeController,
    EscapeWatcher,
    TaskCancelled,
    cancellation_scope,
    current_cancel_token,
)


class FakePipe:
    def isatty(self):
        return False


def test_task_cancelled_is_keyboard_interrupt():
    assert issubclass(TaskCancelled, KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        raise TaskCancelled()


def test_cancel_token_and_scope():
    token = CancelToken()
    assert not token.cancelled
    assert current_cancel_token() is None

    with cancellation_scope(token):
        assert current_cancel_token() is token
        token.raise_if_cancelled()

    assert current_cancel_token() is None
    token.cancel()
    assert token.cancelled
    with pytest.raises(TaskCancelled):
        token.raise_if_cancelled()


def test_escape_watcher_start_returns_false_without_tty(monkeypatch):
    monkeypatch.setattr("sys.stdin", FakePipe())
    watcher = EscapeWatcher(CancelToken())
    assert watcher.start() is False
    watcher.stop()  # 未启动时 stop 也应安全


class FakeWatcher:
    instances = []

    def __init__(self, token):
        self.token = token
        self.started = False
        self.stopped = False
        self.pause_count = 0
        self.resume_count = 0
        FakeWatcher.instances.append(self)

    def start(self):
        self.started = True
        return True

    def stop(self):
        self.stopped = True

    def pause(self):
        self.pause_count += 1

    def resume(self):
        self.resume_count += 1


def test_escape_controller_watch_and_pause(monkeypatch):
    FakeWatcher.instances.clear()
    monkeypatch.setattr(cancel_module, "EscapeWatcher", FakeWatcher)
    controller = EscapeController()
    token = CancelToken()

    with controller.paused():  # 没有活动任务时暂停是空操作
        pass

    with controller.watch(token):
        watcher = FakeWatcher.instances[0]
        assert watcher.token is token and watcher.started
        with controller.paused():
            assert watcher.pause_count == 1
            assert watcher.resume_count == 0
        assert watcher.resume_count == 1
        assert not watcher.stopped

    assert watcher.stopped
    with controller.paused():
        assert watcher.pause_count == 1

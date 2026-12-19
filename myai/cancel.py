"""任务取消：取消信号、任务级作用域，以及终端 ESC 键监听。"""

from __future__ import annotations

import contextvars
import os
import select
import sys
import threading
import time
from contextlib import contextmanager
from typing import Iterator


class TaskCancelled(KeyboardInterrupt):
    """用户主动停止了当前任务（例如按 ESC）。

    继承 KeyboardInterrupt，确保普通的 ``except Exception`` 不会误吞取消信号。
    """

    def __init__(self, message: str = "已取消当前任务。") -> None:
        super().__init__(message)


class CancelToken:
    """线程安全的取消令牌：任意线程调用 cancel() 后任务应立即停止。"""

    def __init__(self) -> None:
        self._event = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        self._event.set()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise TaskCancelled()


_current_token: contextvars.ContextVar[CancelToken | None] = contextvars.ContextVar(
    "myai_cancel_token", default=None
)


def current_cancel_token() -> CancelToken | None:
    """获取当前任务作用域内的取消令牌（供工具检查/中断）。"""
    return _current_token.get()


@contextmanager
def cancellation_scope(token: CancelToken) -> Iterator[None]:
    """在 with 块内把 token 暴露给工具（通过 current_cancel_token）。"""
    reset = _current_token.set(token)
    try:
        yield
    finally:
        _current_token.reset(reset)


class EscapeWatcher:
    """在 TTY 中临时进入 cbreak 模式，后台监听 ESC 键并触发 token.cancel()。"""

    def __init__(self, token: CancelToken) -> None:
        self._token = token
        self._cond = threading.Condition()
        self._stop = False
        self._pause_requested = False
        self._paused = False
        self._thread: threading.Thread | None = None
        self._fd: int | None = None
        self._saved_attrs: list | None = None
        self._started = False

    def start(self) -> bool:
        """启动监听；非 TTY 或设置终端失败时返回 False（不影响正常流程）。"""
        if not sys.stdin.isatty():
            return False
        try:
            import termios
            import tty

            fd = sys.stdin.fileno()
            saved = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        except Exception:
            return False
        self._fd = fd
        self._saved_attrs = saved
        with self._cond:
            self._stop = False
            self._pause_requested = False
            self._paused = False
        thread = threading.Thread(target=self._run, name="myai-esc-watcher", daemon=True)
        self._thread = thread
        self._started = True
        thread.start()
        return True

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=0.5)
            self._thread = None
        if self._started and self._fd is not None and self._saved_attrs is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved_attrs)
            except Exception:
                pass
        self._fd = None
        self._saved_attrs = None
        self._started = False

    def pause(self) -> None:
        """暂停读取 stdin（交给 prompt_toolkit），等待监听线程确认已经停止读取。"""
        thread = self._thread
        if thread is None or not thread.is_alive():
            return
        deadline = time.monotonic() + 0.5
        with self._cond:
            self._pause_requested = True
            self._cond.notify_all()
            while not self._paused and not self._stop and thread.is_alive():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)

    def resume(self) -> None:
        thread = self._thread
        deadline = time.monotonic() + 0.5
        with self._cond:
            self._pause_requested = False
            self._cond.notify_all()
            while (
                self._paused
                and not self._stop
                and thread is not None
                and thread.is_alive()
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)

    def _run(self) -> None:
        try:
            self._watch()
        finally:
            with self._cond:
                self._paused = False
                self._cond.notify_all()

    def _watch(self) -> None:
        fd = self._fd
        assert fd is not None
        while True:
            with self._cond:
                if self._stop:
                    return
                if self._pause_requested:
                    self._paused = True
                    self._cond.notify_all()
                    while self._pause_requested and not self._stop:
                        self._cond.wait()
                    self._paused = False
                    self._cond.notify_all()
                    if self._stop:
                        return
            try:
                # 较短的 select 超时确保暂停/停止请求能及时得到响应。
                ready, _, _ = select.select([fd], [], [], 0.02)
            except (OSError, ValueError):
                return
            if not ready:
                continue
            with self._cond:
                if self._stop or self._pause_requested:
                    continue
                try:
                    data = os.read(fd, 1)
                except OSError:
                    return
            if not data:
                return
            if data == b"\x1b":
                self._token.cancel()
                return
            # 任务运行期间输入的其他字符直接丢弃，避免流入下一次输入提示。


class EscapeController:
    """给 CLI 使用：每次任务启动/停止 ESC 监听，并在确认输入等场景临时暂停监听。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._watcher: EscapeWatcher | None = None

    @contextmanager
    def watch(self, token: CancelToken) -> Iterator[None]:
        watcher = EscapeWatcher(token)
        with self._lock:
            self._watcher = watcher
        watcher.start()
        try:
            yield
        finally:
            watcher.stop()
            with self._lock:
                if self._watcher is watcher:
                    self._watcher = None

    @contextmanager
    def paused(self) -> Iterator[None]:
        with self._lock:
            watcher = self._watcher
        if watcher is not None:
            watcher.pause()
        try:
            yield
        finally:
            if watcher is not None:
                watcher.resume()

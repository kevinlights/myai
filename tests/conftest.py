import pytest


@pytest.fixture(autouse=True)
def isolate_user_home(tmp_path, monkeypatch):
    """隔离 HOME，避免测试读写真实用户的 ~/.myai 配置与会话目录。"""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))


@pytest.fixture(autouse=True)
def isolate_session_dir(tmp_path, monkeypatch):
    """测试默认把会话写入临时目录，避免污染用户主目录下的 ~/.myai/sessions。"""
    monkeypatch.setenv("MYAI_SESSION_DIR", str(tmp_path / "sessions"))

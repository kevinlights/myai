#!/usr/bin/env bash
# 快速安装/更新 myai：以可编辑模式安装到当前 Python 环境，使任意目录都能直接运行 myai。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="$PYTHON"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "错误：未找到 python3，请先安装 Python 3.11+。" >&2
  exit 1
fi

if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "错误：需要 Python 3.11+，当前为 $("$PYTHON_BIN" --version 2>&1)。" >&2
  exit 1
fi

PIP_ARGS=()
# 优先使用已安装的 setuptools，避免每次安装都联网创建隔离构建环境。
if "$PYTHON_BIN" -c 'import setuptools' >/dev/null 2>&1; then
  PIP_ARGS+=(--no-build-isolation)
fi

echo "正在将 myai 安装到 $("$PYTHON_BIN" -c 'import sys; print(sys.executable)') ..."
"$PYTHON_BIN" -m pip install --disable-pip-version-check --no-input \
  "${PIP_ARGS[@]}" --editable "$ROOT"

BIN_DIR="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_path("scripts"))')"
MYAI_BIN="$BIN_DIR/myai"
if [[ ! -x "$MYAI_BIN" ]]; then
  echo "错误：安装完成但未找到可执行文件 $MYAI_BIN" >&2
  exit 1
fi

if ! command -v myai >/dev/null 2>&1; then
  echo
  echo "已安装到 $MYAI_BIN，但该目录不在当前 PATH 中。"
  echo "请将下面一行加入 ~/.zshrc 或 ~/.bashrc 后重开终端："
  echo "  export PATH=\"$BIN_DIR:\$PATH\""
  exit 0
fi

FOUND="$(command -v myai)"
if [[ "$FOUND" != "$MYAI_BIN" ]]; then
  echo "提示：当前 PATH 中先找到的是 $FOUND，而不是刚安装的 $MYAI_BIN。"
  echo "请调整 PATH 顺序，确保先使用新版本。"
  exit 0
fi

# 在其他目录下验证命令可用，确保入口指向刚安装的版本。
(cd / && "$MYAI_BIN" --help >/dev/null)
echo "安装完成：$MYAI_BIN"
echo "现在可在任意目录运行：myai"

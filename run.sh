#!/usr/bin/env bash
# video-highlight-extractor 运行脚本
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
PYTHON="$VENV_DIR/bin/python"

if [ ! -f "$PYTHON" ]; then
    echo "未检测到虚拟环境，自动运行安装..."
    bash "$SCRIPT_DIR/setup.sh" all
fi

VERSION="${1:-v10}"
shift 2>/dev/null || true

case "$VERSION" in
    v9)  exec "$PYTHON" "$SCRIPT_DIR/extractor.py" "$@" ;;
    v10) exec "$PYTHON" "$SCRIPT_DIR/extractor_v10.py" "$@" ;;
    *)   echo "用法: run.sh <v9|v10> input.mp4 [参数...]"; exit 1 ;;
esac

#!/usr/bin/env bash
# video-highlight-extractor 一键安装脚本
# 支持 macOS (Apple Silicon / Intel)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

info()  { printf "\033[34m[INFO]\033[0m %s\n" "$1"; }
ok()    { printf "\033[32m[OK]\033[0m %s\n" "$1"; }
err()   { printf "\033[31m[ERR]\033[0m %s\n" "$1"; exit 1; }

# ---------- 1. 检查 FFmpeg ----------
if command -v ffmpeg &>/dev/null; then
    ok "FFmpeg 已安装: $(ffmpeg -version 2>&1 | head -1)"
else
    info "安装 FFmpeg..."
    if command -v brew &>/dev/null; then
        brew install ffmpeg
    else
        err "未找到 Homebrew，请先安装: https://brew.sh"
    fi
fi

# ---------- 2. 检查 uv ----------
if command -v uv &>/dev/null; then
    ok "uv 已安装: $(uv --version)"
else
    info "安装 uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    ok "uv 已安装: $(uv --version)"
fi

# ---------- 3. 创建 venv + 安装依赖 ----------
MODE="${1:-all}"

install_v9() {
    info "安装 v9 依赖 (librosa)..."
    uv pip install --python "$VENV_DIR/bin/python" -r "$SCRIPT_DIR/requirements.txt"
    ok "v9 依赖安装完成"
}

install_v10() {
    info "安装 v10 依赖 (Whisper + CLIP + PyTorch)..."
    uv pip install --python "$VENV_DIR/bin/python" -r "$SCRIPT_DIR/requirements_v10.txt"
    ok "v10 依赖安装完成"
}

if [ ! -d "$VENV_DIR" ]; then
    info "创建 Python 虚拟环境..."
    uv venv "$VENV_DIR" --python 3.11
    ok "虚拟环境创建完成: $VENV_DIR"
fi

case "$MODE" in
    v9)    install_v9 ;;
    v10)   install_v10 ;;
    all)   install_v9; install_v10 ;;
    *)     err "用法: setup.sh [v9|v10|all]" ;;
esac

ok "安装完成! 使用方式: bash run.sh <v9|v10> input.mp4 [参数...]"

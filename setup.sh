#!/usr/bin/env bash
# video-highlight-extractor 一键安装脚本
# 支持 macOS (Apple Silicon / Intel) + Ubuntu Linux (x86_64 / aarch64)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
CONDA_ENV_NAME="video-highlight"
MINICONDA_DIR="$HOME/miniconda3"

info()  { printf "\033[34m[INFO]\033[0m %s\n" "$1"; }
ok()    { printf "\033[32m[OK]\033[0m %s\n" "$1"; }
warn()  { printf "\033[33m[WARN]\033[0m %s\n" "$1"; }
err()   { printf "\033[31m[ERR]\033[0m %s\n" "$1"; exit 1; }

# ========== 平台检测 ==========
detect_platform() {
    OS="$(uname -s)"
    ARCH="$(uname -m)"

    case "$OS" in
        Darwin) PLATFORM="MacOSX" ;;
        Linux)  PLATFORM="Linux" ;;
        *)      err "不支持的操作系统: $OS" ;;
    esac

    case "$ARCH" in
        x86_64)              ARCH_NAME="x86_64" ;;
        arm64|aarch64)       ARCH_NAME="aarch64" ;;
        *)                   err "不支持的 CPU 架构: $ARCH" ;;
    esac

    # macOS arm64 的 Miniconda 包名用 arm64
    if [ "$PLATFORM" = "MacOSX" ] && [ "$ARCH_NAME" = "aarch64" ]; then
        ARCH_NAME="arm64"
    fi

    info "平台: $PLATFORM ($ARCH_NAME)"
}

# ========== GPU 检测 ==========
detect_gpu() {
    HAS_CUDA=false
    HAS_MPS=false

    if command -v nvidia-smi &>/dev/null; then
        HAS_CUDA=true
        GPU_INFO="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
        ok "检测到 NVIDIA GPU: $GPU_INFO"
    fi

    if [ "$PLATFORM" = "MacOSX" ] && [ "$ARCH_NAME" = "arm64" ]; then
        HAS_MPS=true
        ok "检测到 Apple Silicon (MPS 加速可用)"
    fi

    if ! $HAS_CUDA && ! $HAS_MPS; then
        warn "未检测到 GPU，将使用 CPU 模式"
    fi
}

# ========== 1. 检查 FFmpeg ==========
install_ffmpeg() {
    if command -v ffmpeg &>/dev/null; then
        ok "FFmpeg 已安装: $(ffmpeg -version 2>&1 | head -1)"
        return
    fi

    info "安装 FFmpeg..."
    if command -v brew &>/dev/null; then
        brew install ffmpeg
    elif command -v apt-get &>/dev/null; then
        sudo apt-get update && sudo apt-get install -y ffmpeg
    else
        err "无法自动安装 FFmpeg，请手动安装 (仅支持 macOS Homebrew / Ubuntu apt)"
    fi
    ok "FFmpeg 安装完成"
}

# ========== 2. 检查/安装 Miniconda ==========
install_miniconda() {
    # 检查是否已有可用的 conda，并且架构匹配
    if command -v conda &>/dev/null; then
        CONDA_PLATFORM="$(conda info 2>/dev/null | grep 'platform' | head -1 | awk '{print $NF}')"

        # macOS ARM: 现有 conda 是 osx-64 (x86) 则需要重装
        if [ "$PLATFORM" = "MacOSX" ] && [ "$ARCH_NAME" = "arm64" ]; then
            if [ "$CONDA_PLATFORM" = "osx-64" ]; then
                warn "当前 conda 是 x86 版本 (platform: osx-64)，将安装 ARM 原生 Miniconda"
            else
                ok "conda 已安装 (ARM 原生, platform: $CONDA_PLATFORM): $(conda --version)"
                return
            fi
        else
            ok "conda 已安装 (platform: $CONDA_PLATFORM): $(conda --version)"
            return
        fi
    fi

    # 如果 MINICONDA_DIR 已存在且是正确架构，直接加载
    if [ -f "$MINICONDA_DIR/bin/conda" ]; then
        eval "$("$MINICONDA_DIR/bin/conda" shell.bash hook)"
        EXISTING_PLATFORM="$(conda info 2>/dev/null | grep 'platform' | head -1 | awk '{print $NF}')"
        if [ "$PLATFORM" = "MacOSX" ] && [ "$ARCH_NAME" = "arm64" ] && [ "$EXISTING_PLATFORM" = "osx-arm64" ]; then
            ok "Miniconda 已安装 (ARM 原生): $MINICONDA_DIR"
            return
        elif [ "$PLATFORM" = "Linux" ]; then
            ok "Miniconda 已安装: $MINICONDA_DIR"
            return
        fi
    fi

    info "安装 Miniconda ($PLATFORM-$ARCH_NAME)..."

    MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-${PLATFORM}-${ARCH_NAME}.sh"
    INSTALLER="/tmp/miniconda_installer.sh"

    info "下载: $MINICONDA_URL"
    if command -v curl &>/dev/null; then
        curl -fSL -o "$INSTALLER" "$MINICONDA_URL"
    elif command -v wget &>/dev/null; then
        wget -q --show-progress -O "$INSTALLER" "$MINICONDA_URL"
    else
        err "需要 curl 或 wget 来下载 Miniconda"
    fi

    bash "$INSTALLER" -b -p "$MINICONDA_DIR"
    rm -f "$INSTALLER"

    ok "Miniconda 安装完成: $MINICONDA_DIR"
}

# ========== 2.5 激活正确的 conda ==========
activate_conda() {
    # 优先使用 MINICONDA_DIR (ARM 原生)，而非系统已有的 x86 conda
    if [ -f "$MINICONDA_DIR/bin/conda" ]; then
        eval "$("$MINICONDA_DIR/bin/conda" shell.bash hook)"
        info "使用 Miniconda: $MINICONDA_DIR"
    fi

    if ! command -v conda &>/dev/null; then
        err "conda 未找到，安装可能失败"
    fi

    CONDA_PLATFORM="$(conda info 2>/dev/null | grep 'platform' | head -1 | awk '{print $NF}')"
    ok "conda $(conda --version 2>&1 | awk '{print $2}'), platform: $CONDA_PLATFORM"
}

# ========== 3. 确保 conda 可用 ==========
ensure_conda() {
    if ! command -v conda &>/dev/null; then
        if [ -f "$MINICONDA_DIR/bin/conda" ]; then
            eval "$("$MINICONDA_DIR/bin/conda" shell.bash hook)"
        else
            err "conda 未找到，请重新打开终端后重试"
        fi
    fi
}

# ========== 4. 创建 conda 环境 + 安装依赖 ==========
create_conda_env() {
    ensure_conda

    if conda env list 2>/dev/null | grep -q "$CONDA_ENV_NAME"; then
        ok "conda 环境已存在: $CONDA_ENV_NAME"
    else
        info "创建 conda 环境: $CONDA_ENV_NAME (Python 3.11)..."
        conda create -y -n "$CONDA_ENV_NAME" python=3.11
        ok "conda 环境创建完成"
    fi

    # 获取环境中的 python 路径
    CONDA_PYTHON="$(conda run -n "$CONDA_ENV_NAME" which python)"
    ok "Python: $CONDA_PYTHON ($(conda run -n "$CONDA_ENV_NAME" python -c 'import platform; print(platform.machine())'))"
}

install_v9() {
    ensure_conda
    info "安装 v9 依赖 (librosa)..."
    conda run -n "$CONDA_ENV_NAME" pip install -r "$SCRIPT_DIR/requirements.txt"
    ok "v9 依赖安装完成"
}

install_v10() {
    ensure_conda
    info "安装 v10 依赖 (Whisper + CLIP + PyTorch)..."

    # 根据 GPU 类型安装对应的 PyTorch
    if $HAS_CUDA; then
        info "安装 CUDA 版 PyTorch..."
        conda run -n "$CONDA_ENV_NAME" pip install torch --index-url https://download.pytorch.org/whl/cu121
    else
        info "安装标准版 PyTorch (CPU/MPS)..."
        conda run -n "$CONDA_ENV_NAME" pip install torch
    fi

    # 安装其余依赖 (跳过 torch，已单独装)
    conda run -n "$CONDA_ENV_NAME" pip install faster-whisper open-clip-torch Pillow "numpy>=1.24.0,<2.0.0"
    ok "v10 依赖安装完成"
}

# ========== 5. 生成 run.sh 用的启动脚本 ==========
create_runner() {
    ensure_conda
    CONDA_PYTHON="$(conda run -n "$CONDA_ENV_NAME" which python)"

    # 创建兼容层：让 run.sh 可以直接用
    mkdir -p "$VENV_DIR/bin"
    cat > "$VENV_DIR/bin/python" << PYEOF
#!/usr/bin/env bash
# 自动转发到 conda 环境
exec "$HOME/miniconda3/envs/$CONDA_ENV_NAME/bin/python" "\$@"
PYEOF
    chmod +x "$VENV_DIR/bin/python"
    ok "运行环境配置完成 (run.sh 可直接使用)"
}

# ========== 主流程 ==========
MODE="${1:-all}"

detect_platform
detect_gpu
install_ffmpeg
install_miniconda
activate_conda
create_conda_env

case "$MODE" in
    v9)    install_v9 ;;
    v10)   install_v10 ;;
    all)   install_v9; install_v10 ;;
    *)     err "用法: setup.sh [v9|v10|all]" ;;
esac

create_runner

echo ""
ok "安装完成!"
info "使用方式: bash run.sh <v9|v10> input.mp4 [参数...]"
if $HAS_CUDA; then
    info "GPU 加速: NVIDIA CUDA ✓"
elif $HAS_MPS; then
    info "GPU 加速: Apple MPS ✓"
else
    info "GPU 加速: 无 (CPU 模式)"
fi

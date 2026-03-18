# video-highlight-extractor

视频高光片段自动提取工具。从视频中找出最精彩的片段，裁剪拼接为一个高光合集。

## 一键安装

```bash
bash setup.sh all    # 安装全部依赖（v9 + v10）
bash setup.sh v9     # 仅安装 v9（轻量，~50MB）
bash setup.sh v10    # 仅安装 v10（含 AI 模型，~2GB）
```

自动处理：FFmpeg、Python venv、所有 pip 依赖。需要 macOS + [Homebrew](https://brew.sh)。

## 使用

```bash
# v10 AI 模式（推荐，效果好）
bash run.sh v10 input.mp4

# v9 节奏模式（轻量，无需 GPU）
bash run.sh v9 input.mp4
```

## 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `-o PATH` | `{输入文件名}_highlight.mp4` | 输出路径 |
| `-d SEC` | 5 | 每个片段时长（秒） |
| `-n NUM` | 2 | 提取片段数量 |
| `--skip-head SEC` | 120 | 跳过片头（秒） |
| `--skip-tail SEC` | 30 | 跳过片尾（秒） |
| `--min-gap SEC` | 30 | 片段最小间隔（秒） |
| `--whisper-model SIZE` | tiny | Whisper 模型: tiny/base/small（仅 v10） |
| `--json` | - | JSON 格式输出 |

## 示例

```bash
# 提取 3 个 8 秒片段，跳过前 60 秒
bash run.sh v10 movie.mp4 -n 3 -d 8 --skip-head 60

# 指定输出路径
bash run.sh v10 movie.mp4 -o trailer.mp4

# 批量处理
python .venv/bin/python batch.py /path/to/videos -w 4
```

## 两种方案对比

| | v9 节奏模式 | v10 AI 模式 |
|---|---|---|
| 原理 | 音频节拍 + 视频运动量 + 声学分析 | Whisper 语音识别 + CLIP 画面评分 |
| 依赖大小 | ~50MB | ~2GB |
| 速度 | 快 | 较慢（首次需下载模型） |
| 效果 | 适合节奏感强的视频 | 语义理解，适合各类视频 |
| GPU | 不需要 | 支持 MPS/CUDA，CPU 也可 |

## 技术栈

**v9**: librosa, NumPy, FFmpeg
**v10**: faster-whisper, OpenCLIP (ViT-B-32), PyTorch, Pillow, NumPy, FFmpeg

## OpenClaw Skill

本工具已封装为 OpenClaw Skill，安装后可通过 `/video-highlight` 调用。详见 `SKILL.md`。

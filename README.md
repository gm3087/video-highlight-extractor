# video-highlight-extractor

基于音频节奏分析的视频高光片段自动提取工具。

## 原理

分析音频中的节拍模式，通过以下指标综合打分：

- **节拍密度** (40%) - 单位时间内的节拍数量
- **节奏规律性** (30%) - 节拍间隔越均匀分数越高
- **加速趋势** (15%) - 后半段比前半段更快则加分
- **音量能量** (15%) - RMS 音量

## 安装

```bash
# 需要 Python 3.10+ 和 FFmpeg
pip install -r requirements.txt

# macOS 安装 FFmpeg
brew install ffmpeg
```

## 使用

### 单个视频

```bash
# 默认：提取 3 个 10 秒片段拼接为片头
python extractor.py input.mp4

# 自定义参数
python extractor.py input.mp4 -o output.mp4 -d 8 -n 2 --skip-head 60

# JSON 输出（方便程序调用）
python extractor.py input.mp4 --json
```

### 批量处理

```bash
# 处理目录下所有视频，4 worker 并行
python batch.py /path/to/videos -w 4

# 指定输出目录
python batch.py /path/to/videos -o /path/to/output -w 6
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `-d / --duration` | 10 | 每个片段时长（秒） |
| `-n / --top-n` | 3 | 选取片段数量 |
| `--skip-head` | 30 | 跳过片头秒数 |
| `--skip-tail` | 30 | 跳过片尾秒数 |
| `-w / --workers` | 4 | 并行数量（仅 batch） |

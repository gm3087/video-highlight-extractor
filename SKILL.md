---
name: video-highlight
description: Extract highlight clips from videos using AI (Whisper + CLIP) or audio rhythm analysis, then concat into a single output.
metadata: {"openclaw":{"emoji":"🎬","requires":{"bins":["ffmpeg","bash"],"os":["darwin"]},"install":[{"id":"brew-ffmpeg","kind":"brew","formula":"ffmpeg","bins":["ffmpeg"],"label":"Install FFmpeg (brew)"}]}}
---

# Video Highlight Extractor

Extract the most exciting clips from a video and concat them into one highlight reel.

## When to use

User wants to extract highlights, best moments, or create a trailer/preview from a video file.

## Setup (first run only)

Before first use, run setup in the skill directory `{baseDir}`:

```bash
bash {baseDir}/setup.sh all
```

This installs Python deps into a local `.venv`. Takes 2-5 min on first run.

## Core interface

### v10 — AI mode (Whisper + CLIP, recommended)

```bash
bash {baseDir}/run.sh v10 INPUT_VIDEO [options]
```

### v9 — Rhythm mode (lightweight, no AI models)

```bash
bash {baseDir}/run.sh v9 INPUT_VIDEO [options]
```

### Common options

| Flag | Default | Meaning |
|------|---------|---------|
| `-o PATH` | `{input}_highlight.mp4` | Output file path |
| `-d SEC` | 5 | Clip duration in seconds |
| `-n NUM` | 2 | Number of clips to pick |
| `--skip-head SEC` | 120 | Skip intro seconds |
| `--skip-tail SEC` | 30 | Skip outro seconds |
| `--min-gap SEC` | 30 | Minimum gap between clips |
| `--whisper-model SIZE` | tiny | Whisper model: tiny/base/small (v10 only) |
| `--json` | — | Print result as JSON |

## Examples

```bash
# Quick highlight (2 best 5s clips)
bash {baseDir}/run.sh v10 movie.mp4

# Custom: 3 clips of 8s each, skip first 60s
bash {baseDir}/run.sh v10 movie.mp4 -n 3 -d 8 --skip-head 60

# Lightweight mode (no GPU needed)
bash {baseDir}/run.sh v9 movie.mp4

# JSON output for programmatic use
bash {baseDir}/run.sh v10 movie.mp4 --json
```

## Guardrails

- Never modify or delete the input video.
- If setup has not been run, run `bash {baseDir}/setup.sh all` first.
- If a command fails, show the error and stop.

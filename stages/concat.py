"""
Stage 4: FFmpeg 裁剪 + 拼接

从 v9 提取的 FFmpeg 裁剪拼接逻辑，负责将选中的高光片段裁剪并拼接为最终输出。
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import logging

log = logging.getLogger(__name__)


def cut_clips(
    video_path: str,
    clips: list[dict],
    output_path: str,
    clip_duration: float,
) -> bool:
    """
    裁剪并拼接高光片段。

    Args:
        video_path: 源视频路径
        clips: 选中片段列表，每个包含 "start" 键
        output_path: 输出文件路径
        clip_duration: 每个片段时长（秒）

    Returns:
        是否成功
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    if len(clips) == 1:
        r = subprocess.run(
            [
                "ffmpeg", "-y",
                "-ss", str(clips[0]["start"]),
                "-i", video_path,
                "-t", str(clip_duration),
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-c:a", "aac", "-b:a", "128k",
                "-avoid_negative_ts", "make_zero",
                output_path,
            ],
            capture_output=True, text=True, timeout=120,
        )
        return r.returncode == 0

    with tempfile.TemporaryDirectory() as tmpdir:
        parts: list[str] = []
        for i, clip in enumerate(clips):
            p = os.path.join(tmpdir, f"p{i}.mp4")
            r = subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-ss", str(clip["start"]),
                    "-i", video_path,
                    "-t", str(clip_duration),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                    "-c:a", "aac", "-b:a", "128k",
                    "-avoid_negative_ts", "make_zero",
                    p,
                ],
                capture_output=True, text=True, timeout=120,
            )
            if r.returncode == 0:
                parts.append(p)

        if not parts:
            return False

        if len(parts) == 1:
            os.rename(parts[0], output_path)
            return True

        list_file = os.path.join(tmpdir, "list.txt")
        with open(list_file, "w") as f:
            for p in parts:
                f.write(f"file '{p}'\n")

        r = subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "concat", "-safe", "0",
                "-i", list_file,
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-c:a", "aac", "-b:a", "128k",
                output_path,
            ],
            capture_output=True, text=True, timeout=120,
        )
        return r.returncode == 0

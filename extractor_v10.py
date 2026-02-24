#!/usr/bin/env python3
"""
视频高光片段提取器 v10
Whisper 语音识别 + CLIP 画面评分 — AI 语义理解方案

4 阶段管道 (Stage 1 & 2 并行):
  Stage 1: Whisper 语音转录 + 内容分类 (openai-whisper, CPU)
  Stage 2: CLIP 画面评分 (open-clip, ViT-B-32, MPS)  ← 与 Stage 1 并行
  Stage 3: 评分融合 + 去重叠选择
  Stage 4: FFmpeg 裁剪拼接
"""

from __future__ import annotations

import subprocess
import tempfile
import os
import sys
import json
import argparse
import logging
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, Future

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


class HighlightExtractor:

    def __init__(
        self,
        clip_duration: float = 10.0,
        top_n: int = 1,
        skip_head: float = 5.0,
        skip_tail: float = 5.0,
        min_gap: float = 30.0,
        whisper_model: str = "tiny",
        sr: int = 16000,
    ):
        self.clip_duration = clip_duration
        self.top_n = top_n
        self.skip_head = skip_head
        self.skip_tail = skip_tail
        self.min_gap = min_gap
        self.whisper_model = whisper_model
        self.sr = sr

    def _run_whisper(self, video_path: str, duration: float) -> list[dict]:
        """Stage 1: 提取音频 → Whisper 转录 → 窗口评分"""
        from stages.whisper_stage import transcribe_and_classify, compute_whisper_scores

        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = os.path.join(tmpdir, "audio.wav")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", video_path,
                    "-vn", "-ac", "1", "-ar", str(self.sr),
                    "-f", "wav", audio_path,
                ],
                capture_output=True, text=True, timeout=300,
            )
            segments = transcribe_and_classify(audio_path, self.whisper_model)

        results = compute_whisper_scores(
            segments=segments,
            total_duration=duration,
            window=self.clip_duration,
            skip_head=self.skip_head,
            skip_tail=self.skip_tail,
        )
        log.info("[Stage 1] Whisper 完成，耗时 %.1fs", time.time() - t0)
        return results

    def _run_clip(self, video_path: str, duration: float) -> list[dict]:
        """Stage 2: CLIP 画面评分"""
        from stages.clip_stage import compute_clip_scores
        from prompts import POSITIVE_PROMPTS, NEGATIVE_PROMPTS

        t0 = time.time()
        results = compute_clip_scores(
            video_path=video_path,
            total_duration=duration,
            window=self.clip_duration,
            skip_head=self.skip_head,
            skip_tail=self.skip_tail,
            positive_prompts=POSITIVE_PROMPTS,
            negative_prompts=NEGATIVE_PROMPTS,
        )
        log.info("[Stage 2] CLIP 完成，耗时 %.1fs", time.time() - t0)
        return results

    def process(self, video_path: str, output_path: str) -> dict | None:
        from stages.scorer import fuse_scores, select_highlights
        from stages.concat import cut_clips

        video_path = os.path.abspath(video_path)
        output_path = os.path.abspath(output_path)

        if not os.path.exists(video_path):
            log.error("文件不存在: %s", video_path)
            return None

        log.info("开始处理 (v10 Whisper+CLIP): %s", os.path.basename(video_path))
        t_total = time.time()
        duration = self._get_duration(video_path)
        log.info("时长: %.1f 秒 (%.1f 分钟)", duration, duration / 60)

        if duration < self.clip_duration + 10:
            return self._cut_single(video_path, 0, output_path)

        # ============================================================
        # Stage 1 & 2 并行: Whisper(CPU) || CLIP(MPS)
        # ============================================================
        log.info("=" * 50)
        log.info("[Stage 1+2] Whisper(CPU) 和 CLIP(MPS) 并行启动...")

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_whisper: Future = pool.submit(self._run_whisper, video_path, duration)
            fut_clip: Future = pool.submit(self._run_clip, video_path, duration)

            whisper_results = fut_whisper.result()
            clip_results = fut_clip.result()

        # ============================================================
        # Stage 3: 评分融合 + 选择
        # ============================================================
        log.info("=" * 50)
        log.info("[Stage 3/4] 评分融合...")

        fused = fuse_scores(whisper_results, clip_results)

        for i, c in enumerate(fused[:10]):
            log.info(
                "  TOP%d %6.0fs~%6.0fs  final=%.3f  whisper=%.3f  clip=%.3f  syn=%.3f",
                i + 1, c["start"], c["end"],
                c["final_score"], c["whisper_score"], c["clip_score"],
                c["synergy"],
            )

        selected = select_highlights(fused, self.top_n, self.min_gap)

        if not selected:
            log.error("未找到高光片段")
            return None

        # ============================================================
        # Stage 4: FFmpeg 裁剪拼接
        # ============================================================
        log.info("=" * 50)
        log.info("[Stage 4/4] FFmpeg 裁剪拼接...")

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        if not cut_clips(video_path, selected, output_path, self.clip_duration):
            log.error("FFmpeg 裁剪拼接失败")
            return None

        out_size = os.path.getsize(output_path)
        total_time = time.time() - t_total
        log.info(
            "完成! %s (%.1f MB) 总耗时 %.1fs",
            output_path, out_size / 1024 / 1024, total_time,
        )

        return {
            "output": output_path,
            "clips": selected,
            "total_duration": self.clip_duration * len(selected),
        }

    def _get_duration(self, path: str) -> float:
        r = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-show_entries", "format=duration",
                "-of", "csv=p=0", path,
            ],
            capture_output=True, text=True,
        )
        return float(r.stdout.strip())

    def _cut_single(self, vp: str, start: float, op: str) -> dict:
        from stages.concat import cut_clips

        os.makedirs(os.path.dirname(op) or ".", exist_ok=True)
        cut_clips(vp, [{"start": start}], op, self.clip_duration)
        return {
            "output": op,
            "clips": [{"start": start, "end": start + self.clip_duration}],
            "total_duration": self.clip_duration,
        }


def main():
    parser = argparse.ArgumentParser(
        description="视频高光提取 v10 - Whisper + CLIP AI 语义方案",
    )
    parser.add_argument("input", help="输入视频")
    parser.add_argument("-o", "--output", help="输出路径")
    parser.add_argument("-d", "--duration", type=float, default=5.0)
    parser.add_argument("-n", "--top-n", type=int, default=2)
    parser.add_argument("--skip-head", type=float, default=120.0)
    parser.add_argument("--skip-tail", type=float, default=30.0)
    parser.add_argument("--min-gap", type=float, default=30.0)
    parser.add_argument("--whisper-model", default="tiny",
                        help="Whisper 模型 (tiny/base/small), 默认 tiny")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if not args.output:
        stem = Path(args.input).stem
        args.output = str(Path(args.input).parent / f"{stem}_highlight.mp4")

    ext = HighlightExtractor(
        clip_duration=args.duration,
        top_n=args.top_n,
        skip_head=args.skip_head,
        skip_tail=args.skip_tail,
        min_gap=args.min_gap,
        whisper_model=args.whisper_model,
    )
    result = ext.process(args.input, args.output)
    if result is None:
        sys.exit(1)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

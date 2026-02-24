#!/usr/bin/env python3
"""
批量处理视频高光提取
支持多进程并行，处理指定目录下所有视频文件。
"""

import os
import sys
import time
import json
import argparse
import logging
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from extractor_v10 import HighlightExtractor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".ts", ".m4v"}


def process_one(
    video_path: str,
    output_dir: str,
    clip_duration: float,
    top_n: int,
    skip_head: float,
    skip_tail: float,
) -> dict:
    """处理单个视频（在子进程中运行）"""
    stem = Path(video_path).stem
    output_path = os.path.join(output_dir, f"{stem}_highlight.mp4")

    # 已存在则跳过
    if os.path.exists(output_path):
        return {
            "file": video_path,
            "status": "skipped",
            "reason": "output exists",
            "output": output_path,
        }

    extractor = HighlightExtractor(
        clip_duration=clip_duration,
        top_n=top_n,
        skip_head=skip_head,
        skip_tail=skip_tail,
    )

    start_time = time.time()
    try:
        result = extractor.process(video_path, output_path)
        elapsed = time.time() - start_time

        if result:
            return {
                "file": video_path,
                "status": "success",
                "output": result["output"],
                "clips": result["clips"],
                "elapsed": round(elapsed, 1),
            }
        else:
            return {
                "file": video_path,
                "status": "failed",
                "reason": "processing error",
                "elapsed": round(elapsed, 1),
            }
    except Exception as e:
        elapsed = time.time() - start_time
        return {
            "file": video_path,
            "status": "failed",
            "reason": str(e),
            "elapsed": round(elapsed, 1),
        }


def main():
    parser = argparse.ArgumentParser(description="批量视频高光提取")
    parser.add_argument("input_dir", help="输入视频目录")
    parser.add_argument("-o", "--output-dir", help="输出目录（默认: input_dir/highlights）")
    parser.add_argument("-w", "--workers", type=int, default=2,
                        help="并行 worker 数量，默认 2 (v10 模型内存较大)")
    parser.add_argument("-d", "--duration", type=float, default=5.0,
                        help="每个片段时长（秒），默认 5")
    parser.add_argument("-n", "--top-n", type=int, default=2,
                        help="选取片段数量，默认 2")
    parser.add_argument("--skip-head", type=float, default=120.0,
                        help="跳过片头秒数，默认 120")
    parser.add_argument("--skip-tail", type=float, default=30.0,
                        help="跳过片尾秒数，默认 30")

    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    output_dir = args.output_dir or os.path.join(input_dir, "highlights")
    os.makedirs(output_dir, exist_ok=True)

    # 扫描视频文件
    videos = []
    for f in sorted(os.listdir(input_dir)):
        if Path(f).suffix.lower() in VIDEO_EXTENSIONS:
            videos.append(os.path.join(input_dir, f))

    if not videos:
        log.error("目录中没有找到视频文件: %s", input_dir)
        sys.exit(1)

    log.info("找到 %d 个视频文件，使用 %d 个 worker 并行处理", len(videos), args.workers)
    log.info("输出目录: %s", output_dir)

    # 并行处理
    total_start = time.time()
    results = []

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_one,
                v, output_dir,
                args.duration, args.top_n,
                args.skip_head, args.skip_tail,
            ): v
            for v in videos
        }

        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            status_icon = {"success": "OK", "skipped": "SKIP", "failed": "FAIL"}
            icon = status_icon.get(result["status"], "?")
            elapsed_str = f" ({result.get('elapsed', 0)}s)" if "elapsed" in result else ""
            log.info(
                "[%s] [%d/%d] %s%s",
                icon, len(results), len(videos),
                os.path.basename(result["file"]),
                elapsed_str,
            )

    total_elapsed = time.time() - total_start

    # 统计
    success = sum(1 for r in results if r["status"] == "success")
    skipped = sum(1 for r in results if r["status"] == "skipped")
    failed = sum(1 for r in results if r["status"] == "failed")

    log.info("=" * 50)
    log.info("处理完成！总耗时: %.1f 秒", total_elapsed)
    log.info("  成功: %d", success)
    log.info("  跳过: %d", skipped)
    log.info("  失败: %d", failed)
    log.info("  速度: %.1f 个/分钟", len(videos) / (total_elapsed / 60) if total_elapsed > 0 else 0)

    # 保存处理报告
    report_path = os.path.join(output_dir, "report.json")
    report = {
        "total": len(videos),
        "success": success,
        "skipped": skipped,
        "failed": failed,
        "elapsed": round(total_elapsed, 1),
        "results": results,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    log.info("处理报告: %s", report_path)


if __name__ == "__main__":
    main()

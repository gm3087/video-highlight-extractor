"""
Stage 2: CLIP 画面评分

使用 open-clip-torch (ViT-B-32) 对视频帧做图文匹配打分。
两阶段流程：
  1. 粗筛：全视频 0.2fps 采样（单次 FFmpeg 管道），快速打分，选 TOP 30 窗口
  2. 精排：TOP 30 窗口合并为连续时间段，单次 FFmpeg 管道 1fps 采样，精确打分
"""

from __future__ import annotations

import subprocess
import logging

import numpy as np
import torch
from PIL import Image

log = logging.getLogger(__name__)


def _get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_clip_model(device: str):
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k",
    )
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    return model, preprocess, tokenizer


def _encode_texts(model, tokenizer, texts: list[str], device: str) -> torch.Tensor:
    tokens = tokenizer(texts).to(device)
    with torch.no_grad():
        feats = model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats


def _extract_frames_pipe(
    video_path: str,
    fps: float,
    start: float,
    end: float,
    width: int = 224,
    height: int = 224,
) -> list[tuple[float, Image.Image]]:
    """
    单次 FFmpeg 管道提取指定区间内的帧。

    用 fps filter 均匀采样，一次性通过 stdout 读取所有帧。
    """
    duration = end - start
    cmd = [
        "ffmpeg",
        "-ss", f"{start:.2f}",
        "-t", f"{duration:.2f}",
        "-i", video_path,
        "-vf", f"fps={fps},scale={width}:{height}",
        "-pix_fmt", "rgb24",
        "-f", "rawvideo",
        "-v", "quiet",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=120)

    frame_size = width * height * 3
    data = proc.stdout
    n_frames = len(data) // frame_size
    frames: list[tuple[float, Image.Image]] = []

    for i in range(n_frames):
        offset = i * frame_size
        arr = np.frombuffer(data[offset:offset + frame_size], dtype=np.uint8)
        arr = arr.reshape((height, width, 3))
        t = start + i / fps
        frames.append((t, Image.fromarray(arr)))

    return frames


def _extract_frames_segments(
    video_path: str,
    segments: list[tuple[float, float]],
    fps: float,
    width: int = 224,
    height: int = 224,
) -> list[tuple[float, Image.Image]]:
    """
    对多个时间段分别提取帧（每段一次 FFmpeg 调用）。

    先合并相邻/重叠的段以减少调用次数。
    """
    if not segments:
        return []

    # 合并重叠/相邻段（间距 < 2s 即合并）
    sorted_segs = sorted(segments)
    merged: list[tuple[float, float]] = [sorted_segs[0]]
    for s, e in sorted_segs[1:]:
        if s <= merged[-1][1] + 2.0:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    all_frames: list[tuple[float, Image.Image]] = []
    for seg_start, seg_end in merged:
        frames = _extract_frames_pipe(
            video_path, fps, seg_start, seg_end, width, height,
        )
        all_frames.extend(frames)

    return all_frames


def _score_frames(
    model, preprocess,
    frames: list[Image.Image],
    pos_feats: torch.Tensor,
    neg_feats: torch.Tensor,
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    all_scores: list[float] = []

    for i in range(0, len(frames), batch_size):
        batch = frames[i:i + batch_size]
        images = torch.stack([preprocess(img) for img in batch]).to(device)

        with torch.no_grad():
            img_feats = model.encode_image(images)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            pos_sim = (img_feats @ pos_feats.T).mean(dim=-1)
            neg_sim = (img_feats @ neg_feats.T).mean(dim=-1)
            scores = (pos_sim - neg_sim).cpu().numpy()

        all_scores.extend(scores.tolist())

    return np.array(all_scores, dtype=np.float64)


def compute_clip_scores(
    video_path: str,
    total_duration: float,
    window: float,
    skip_head: float,
    skip_tail: float,
    positive_prompts: list[str],
    negative_prompts: list[str],
    coarse_fps: float = 0.2,
    fine_fps: float = 1.0,
    top_k_coarse: int = 30,
) -> list[dict]:
    """两阶段 CLIP 画面评分（单次 FFmpeg 管道，高速）。"""
    device = _get_device()
    log.info("CLIP 设备: %s", device)

    log.info("加载 CLIP 模型 (ViT-B-32)...")
    model, preprocess, tokenizer = _load_clip_model(device)

    pos_feats = _encode_texts(model, tokenizer, positive_prompts, device)
    neg_feats = _encode_texts(model, tokenizer, negative_prompts, device)

    start_sec = skip_head
    end_sec = total_duration - skip_tail

    # --- 粗筛：单次 FFmpeg 管道 ---
    log.info("[CLIP 粗筛] %.1ffps 全视频管道采样...", coarse_fps)
    coarse_frames = _extract_frames_pipe(
        video_path, coarse_fps, start_sec, end_sec,
    )
    log.info("[CLIP 粗筛] 提取 %d 帧", len(coarse_frames))

    if not coarse_frames:
        log.warning("CLIP 粗筛未提取到帧")
        return []

    frame_times = [ft[0] for ft in coarse_frames]
    frame_images = [ft[1] for ft in coarse_frames]
    frame_scores = _score_frames(
        model, preprocess, frame_images, pos_feats, neg_feats, device,
    )

    # 按窗口聚合粗筛分数
    coarse_windows: list[dict] = []
    t = start_sec
    while t + window <= end_sec:
        t_end = t + window
        w_scores = [
            frame_scores[i]
            for i, ft in enumerate(frame_times)
            if t <= ft < t_end
        ]
        avg_score = float(np.mean(w_scores)) if w_scores else 0.0
        coarse_windows.append({
            "start": round(t, 1),
            "end": round(t_end, 1),
            "coarse_score": round(avg_score, 4),
        })
        t += 1.0

    coarse_windows.sort(key=lambda x: x["coarse_score"], reverse=True)
    top_windows = coarse_windows[:top_k_coarse]
    log.info("[CLIP 粗筛] 选出 TOP %d 窗口", len(top_windows))

    # --- 精排：合并相邻段，少量 FFmpeg 调用 ---
    log.info("[CLIP 精排] %dfps 管道采样...", int(fine_fps))
    fine_segments = [(w["start"], w["end"]) for w in top_windows]
    fine_frames = _extract_frames_segments(
        video_path, fine_segments, fine_fps,
    )
    log.info("[CLIP 精排] 提取 %d 帧", len(fine_frames))

    if fine_frames:
        fine_frame_times = [ft[0] for ft in fine_frames]
        fine_frame_images = [ft[1] for ft in fine_frames]
        fine_frame_scores = _score_frames(
            model, preprocess, fine_frame_images, pos_feats, neg_feats, device,
        )
    else:
        fine_frame_times = []
        fine_frame_scores = np.array([])

    # 归一化
    all_scores_for_norm = (
        np.concatenate([frame_scores, fine_frame_scores])
        if len(fine_frame_scores) > 0
        else frame_scores
    )
    score_min = float(np.percentile(all_scores_for_norm, 5))
    score_max = float(np.percentile(all_scores_for_norm, 95))
    score_range = max(score_max - score_min, 1e-6)

    results: list[dict] = []
    for w in top_windows:
        w_scores = [
            fine_frame_scores[i]
            for i, ft in enumerate(fine_frame_times)
            if w["start"] <= ft < w["end"]
        ]
        raw_score = float(np.mean(w_scores)) if w_scores else w["coarse_score"]
        clip_score = float(np.clip((raw_score - score_min) / score_range, 0.0, 1.0))
        results.append({
            "start": w["start"],
            "end": w["end"],
            "clip_score": round(clip_score, 4),
            "clip_raw": round(raw_score, 4),
        })

    # 补充未精排的窗口
    top_starts = {w["start"] for w in top_windows}
    t = start_sec
    while t + window <= end_sec:
        if round(t, 1) not in top_starts:
            coarse_match = next(
                (cw for cw in coarse_windows if cw["start"] == round(t, 1)), None,
            )
            raw = coarse_match["coarse_score"] if coarse_match else 0.0
            clip_score = float(np.clip((raw - score_min) / score_range, 0.0, 1.0))
            results.append({
                "start": round(t, 1),
                "end": round(t + window, 1),
                "clip_score": round(clip_score, 4),
                "clip_raw": round(raw, 4),
            })
        t += 1.0

    log.info("CLIP 评分完成: %d 个窗口", len(results))
    return results

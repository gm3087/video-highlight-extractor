"""
Stage 3: 评分融合 + 去重叠选择

融合 Whisper 语音分数和 CLIP 画面分数，选出最终高光片段。
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

# 默认权重
WHISPER_WEIGHT = 0.35
CLIP_WEIGHT = 0.65
# 协同加成：当两个分数都 > SYNERGY_THRESHOLD 时，额外加 bonus
SYNERGY_THRESHOLD = 0.6
SYNERGY_BONUS = 0.08


def fuse_scores(
    whisper_results: list[dict],
    clip_results: list[dict],
    whisper_weight: float = WHISPER_WEIGHT,
    clip_weight: float = CLIP_WEIGHT,
) -> list[dict]:
    """
    融合 Whisper 和 CLIP 分数。

    final = whisper_weight * whisper_score + clip_weight * clip_score
    + synergy_bonus (if both > threshold)

    Args:
        whisper_results: Whisper 窗口评分 (需含 start, whisper_score)
        clip_results: CLIP 窗口评分 (需含 start, clip_score)

    Returns:
        融合后的窗口评分列表
    """
    # 建立 CLIP 分数索引 (start -> clip_score)
    clip_map: dict[float, dict] = {}
    for cr in clip_results:
        clip_map[cr["start"]] = cr

    fused: list[dict] = []
    for wr in whisper_results:
        start = wr["start"]
        w_score = wr["whisper_score"]

        cr = clip_map.get(start)
        c_score = cr["clip_score"] if cr else 0.0

        # 加权融合
        final = whisper_weight * w_score + clip_weight * c_score

        # 协同加成
        synergy = 0.0
        if w_score > SYNERGY_THRESHOLD and c_score > SYNERGY_THRESHOLD:
            synergy = SYNERGY_BONUS
            final += synergy

        fused.append({
            "start": start,
            "end": wr["end"],
            "final_score": round(final, 4),
            "whisper_score": round(w_score, 4),
            "clip_score": round(c_score, 4),
            "synergy": round(synergy, 4),
            "categories": wr.get("categories", {}),
        })

    fused.sort(key=lambda x: x["final_score"], reverse=True)
    return fused


def select_highlights(
    fused: list[dict],
    top_n: int,
    min_gap: float,
) -> list[dict]:
    """
    从融合结果中选出 top_n 个不重叠的高光片段。

    Args:
        fused: 按 final_score 降序排列的融合结果
        top_n: 选取数量
        min_gap: 片段之间最小间隔（秒）

    Returns:
        选中的片段列表，按时间排序
    """
    selected: list[dict] = []
    for c in fused:
        if len(selected) >= top_n:
            break
        # 检查与已选片段的间距
        if not any(abs(c["start"] - s["start"]) < min_gap for s in selected):
            selected.append(c)

    selected.sort(key=lambda x: x["start"])

    for i, s in enumerate(selected):
        log.info(
            "  选中 #%d  %.0fs~%.0fs  final=%.3f  whisper=%.3f  clip=%.3f  synergy=%.3f  cat=%s",
            i + 1, s["start"], s["end"],
            s["final_score"], s["whisper_score"], s["clip_score"],
            s["synergy"], s.get("categories", {}),
        )

    return selected

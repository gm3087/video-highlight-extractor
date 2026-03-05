"""
Stage 1: Whisper 语音识别 + 语音内容分类 + 窗口评分

使用 openai-whisper 对音频做全量转录，
根据 no_speech_prob / avg_logprob / 文本内容将 segment 分为 4 类，
再按滑动窗口聚合为 whisper_score。
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

_faster_whisper_ok: bool | None = None


def _can_use_faster_whisper() -> bool:
    """检测 faster-whisper 是否可用（Rosetta 下 CTranslate2 会卡死）"""
    global _faster_whisper_ok
    if _faster_whisper_ok is not None:
        return _faster_whisper_ok

    try:
        import platform
        # macOS ARM 通过 Rosetta 运行 x86 Python → CTranslate2 不兼容
        import sys
        if sys.platform == "darwin" and platform.machine() == "x86_64":
            import subprocess
            arch = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True,
            ).stdout.strip()
            if "Apple" in arch:
                log.info("检测到 Rosetta 环境，跳过 faster-whisper")
                _faster_whisper_ok = False
                return False

        from faster_whisper import WhisperModel  # noqa: F401
        _faster_whisper_ok = True
    except ImportError:
        _faster_whisper_ok = False

    return _faster_whisper_ok

# 广告关键词（中英文）
_AD_KEYWORDS = re.compile(
    r"(subscribe|like and share|follow me|check out|link in|discount|coupon|promo|"
    r"订阅|关注|点赞|优惠|折扣|广告|赞助|福利)",
    re.IGNORECASE,
)


@dataclass
class ClassifiedSegment:
    """带分类的转录片段"""
    start: float
    end: float
    text: str
    category: str  # moan / music / dialogue / ad
    no_speech_prob: float
    avg_logprob: float


def _classify_segment(
    start: float,
    end: float,
    text: str,
    no_speech_prob: float,
    avg_logprob: float,
) -> ClassifiedSegment:
    """
    分类逻辑：
    - ad: 文本含广告关键词
    - moan: no_speech_prob > 0.4 且 avg_logprob < -0.7（似语音非语音，置信度低）
    - music: no_speech_prob > 0.8（极高静音概率 → 背景音乐/纯音效）
    - dialogue: 其余正常语音
    """
    text_stripped = text.strip()

    if text_stripped and _AD_KEYWORDS.search(text_stripped):
        cat = "ad"
    elif no_speech_prob > 0.4 and avg_logprob < -0.7:
        cat = "moan"
    elif no_speech_prob > 0.8:
        cat = "music"
    else:
        cat = "dialogue"

    return ClassifiedSegment(
        start=start,
        end=end,
        text=text_stripped,
        category=cat,
        no_speech_prob=no_speech_prob,
        avg_logprob=avg_logprob,
    )


# 各类别的权重分数
_CATEGORY_WEIGHTS = {
    "moan": 1.0,      # 呻吟 → 高分
    "music": 0.4,     # 背景音乐 → 轻微加分
    "dialogue": -0.3,  # 对话 → 减分
    "ad": -1.0,       # 广告 → 强减分
}


def transcribe_and_classify(
    audio_path: str,
    model_size: str = "base",
) -> list[ClassifiedSegment]:
    """
    使用 openai-whisper 转录音频并分类每个 segment。

    Args:
        audio_path: WAV 音频文件路径
        model_size: Whisper 模型大小 (tiny/base/small)

    Returns:
        分类后的 segment 列表
    """
    use_faster = _can_use_faster_whisper()

    if use_faster:
        from faster_whisper import WhisperModel
        log.info("加载 faster-whisper 模型: %s (int8 CPU)", model_size)
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        log.info("开始转录...")
        segments_iter, info = model.transcribe(
            audio_path,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
        )
        detected_lang = info.language
        classified: list[ClassifiedSegment] = []
        for seg in segments_iter:
            cs = _classify_segment(
                start=seg.start, end=seg.end, text=seg.text,
                no_speech_prob=seg.no_speech_prob,
                avg_logprob=seg.avg_logprob,
            )
            classified.append(cs)
    else:
        import whisper
        log.info("加载 openai-whisper 模型: %s (CPU)", model_size)
        model = whisper.load_model(model_size)
        log.info("开始转录...")
        result = model.transcribe(
            audio_path, verbose=False,
            condition_on_previous_text=False,
            no_speech_threshold=0.5,
            temperature=0,
        )
        detected_lang = result.get("language", "unknown")
        classified: list[ClassifiedSegment] = []
        for seg in result["segments"]:
            cs = _classify_segment(
                start=seg["start"], end=seg["end"], text=seg["text"],
                no_speech_prob=seg.get("no_speech_prob", 0.0),
                avg_logprob=seg.get("avg_logprob", 0.0),
            )
            classified.append(cs)

    counts: dict[str, int] = {}
    for cs in classified:
        counts[cs.category] = counts.get(cs.category, 0) + 1
    log.info(
        "Whisper 转录完成: %d segments, 语言=%s, 分类=%s",
        len(classified), detected_lang, counts,
    )

    return classified


def compute_whisper_scores(
    segments: list[ClassifiedSegment],
    total_duration: float,
    window: float,
    skip_head: float,
    skip_tail: float,
    step: float = 1.0,
) -> list[dict]:
    """
    基于分类 segments 计算滑动窗口 whisper_score。

    对每个窗口：计算各类别的时间占比，加权求和，映射到 [0, 1]。

    Args:
        segments: 分类后的 segment 列表
        total_duration: 视频总时长
        window: 窗口大小（秒）
        skip_head: 跳过片头（秒）
        skip_tail: 跳过片尾（秒）
        step: 滑动步长（秒）

    Returns:
        窗口评分列表，每个包含 start, end, whisper_score, categories
    """
    start_sec = skip_head
    end_sec = total_duration - skip_tail
    results: list[dict] = []

    t = start_sec
    while t + window <= end_sec:
        t_end = t + window

        cat_duration: dict[str, float] = {
            "moan": 0.0, "music": 0.0, "dialogue": 0.0, "ad": 0.0,
        }

        for seg in segments:
            overlap_start = max(seg.start, t)
            overlap_end = min(seg.end, t_end)
            if overlap_end > overlap_start:
                cat_duration[seg.category] += overlap_end - overlap_start

        cat_ratio = {k: v / window for k, v in cat_duration.items()}

        raw_score = sum(
            cat_ratio[cat] * _CATEGORY_WEIGHTS[cat]
            for cat in cat_ratio
        )
        # raw_score 范围大约 [-1, 1]，映射到 [0, 1]
        whisper_score = float(np.clip((raw_score + 1.0) / 2.0, 0.0, 1.0))

        results.append({
            "start": round(t, 1),
            "end": round(t_end, 1),
            "whisper_score": round(whisper_score, 4),
            "categories": {k: round(v, 3) for k, v in cat_ratio.items()},
        })

        t += step

    log.info("Whisper 窗口评分完成: %d 个窗口", len(results))
    return results

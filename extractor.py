#!/usr/bin/env python3
"""
视频高光片段提取器 v9
三阶段：音频节奏 + 视频运动节奏 + 声学内容分析

Stage 1-2: v8 双模态节奏打分 → TOP 20 候选
Stage 3: 声学内容分析（VAD + F0 + 能量模式）→ 调分重排
  - 呻吟特征（高音调+不稳定+间歇短促）→ 加分
  - 对话/广告（持续语音+稳定音调）→ 减分
"""

from __future__ import annotations

import subprocess
import tempfile
import os
import sys
import json
import re
import argparse
import logging
from pathlib import Path

import numpy as np
import librosa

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
        sample_fps: float = 4.0,
        frame_w: int = 160,
        frame_h: int = 90,
        sr: int = 22050,
        hop_length: int = 512,
        min_gap: float = 30.0,
    ):
        self.clip_duration = clip_duration
        self.top_n = top_n
        self.skip_head = skip_head
        self.skip_tail = skip_tail
        self.sample_fps = sample_fps  # 4fps 以捕捉运动节奏
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.sr = sr
        self.hop_length = hop_length
        self.min_gap = min_gap

    # ------------------------------------------------------------------
    # 视频运动量提取
    # ------------------------------------------------------------------
    def extract_motion(self, video_path: str) -> np.ndarray:
        """FFmpeg 抽帧 + 中心区域帧差 → 运动量时间序列"""
        cmd = [
            "ffmpeg", "-i", video_path,
            "-vf", f"fps={self.sample_fps},scale={self.frame_w}:{self.frame_h}",
            "-pix_fmt", "gray", "-f", "rawvideo", "-v", "quiet", "-",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        frame_size = self.frame_w * self.frame_h
        prev = None
        scores = []
        mh, mw = int(self.frame_h * 0.1), int(self.frame_w * 0.1)

        while True:
            raw = proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.frame_h, self.frame_w))
            if prev is not None:
                c1 = frame[mh:self.frame_h - mh, mw:self.frame_w - mw]
                c2 = prev[mh:self.frame_h - mh, mw:self.frame_w - mw]
                scores.append(float(np.abs(c1.astype(np.int16) - c2.astype(np.int16)).mean()))
            prev = frame

        proc.wait()
        log.info("提取 %d 帧运动量 (%.0ffps)", len(scores), self.sample_fps)
        return np.array(scores, dtype=np.float64)

    # ------------------------------------------------------------------
    # 视频运动节奏分析（每个窗口）
    # ------------------------------------------------------------------
    def _motion_rhythm_score(self, motion_window: np.ndarray) -> dict:
        """
        分析一个窗口内的运动节奏特征：
        - motion_periodicity: 运动信号的自相关周期性（2~8Hz）
        - motion_regularity: 运动峰值的间隔规律性
        - motion_peak_rate: 每秒运动峰值数量
        - motion_mean: 平均运动量
        """
        if len(motion_window) < 8:
            return {"periodicity": 0, "regularity": 0, "peak_rate": 0, "mean": 0}

        fps = self.sample_fps
        mean_val = float(np.mean(motion_window))

        # 运动峰值检测：超过窗口均值 * 1.3 的点
        threshold = np.mean(motion_window) * 1.3
        peaks = []
        for i in range(1, len(motion_window) - 1):
            if (motion_window[i] > threshold and
                motion_window[i] >= motion_window[i - 1] and
                motion_window[i] >= motion_window[i + 1]):
                peaks.append(i)

        peak_rate = len(peaks) / (len(motion_window) / fps)

        # 峰值间隔规律性
        regularity = 0.0
        if len(peaks) >= 3:
            intervals = np.diff(peaks) / fps  # 转换为秒
            mean_iv = np.mean(intervals)
            if mean_iv > 0:
                cv = np.std(intervals) / mean_iv
                regularity = max(0, 1.0 - cv)

        # 自相关周期性 (2~8Hz)
        env = motion_window - np.mean(motion_window)
        norm = np.sum(env ** 2)
        periodicity = 0.0
        if norm > 1e-10:
            autocorr = np.correlate(env, env, mode="full")
            autocorr = autocorr[len(env) - 1:] / norm
            min_lag = max(1, int(fps / 8))
            max_lag = int(fps / 2)
            if max_lag >= len(autocorr):
                max_lag = len(autocorr) - 1
            if min_lag < max_lag:
                peak = float(np.max(autocorr[min_lag:max_lag + 1]))
                periodicity = max(0, min(peak, 1.0))

        return {
            "periodicity": periodicity,
            "regularity": regularity,
            "peak_rate": peak_rate,
            "mean": mean_val,
        }

    # ------------------------------------------------------------------
    # 音频节奏分析（每个窗口）—— v5 验证有效的方案
    # ------------------------------------------------------------------
    def _audio_rhythm_score(
        self, t: float, t_end: float,
        onset_times: np.ndarray,
        onset_env: np.ndarray, onset_env_times: np.ndarray,
        flatness: np.ndarray, sf_times: np.ndarray,
        rms: np.ndarray, rms_times: np.ndarray,
    ) -> dict:
        fps = self.sr / self.hop_length

        # onset_rate
        mask = (onset_times >= t) & (onset_times < t_end)
        w_onsets = onset_times[mask]
        window = t_end - t
        onset_rate = len(w_onsets) / window

        # regularity
        regularity = 0.0
        if len(w_onsets) >= 3:
            intervals = np.diff(w_onsets)
            mean_iv = np.mean(intervals)
            if mean_iv > 0:
                cv = np.std(intervals) / mean_iv
                regularity = max(0, 1.0 - cv)

        # periodicity（onset 包络自相关）
        env_mask = (onset_env_times >= t) & (onset_env_times < t_end)
        w_env = onset_env[env_mask]
        periodicity = 0.0
        if len(w_env) >= 10:
            env = w_env - np.mean(w_env)
            norm = np.sum(env ** 2)
            if norm > 1e-10:
                ac = np.correlate(env, env, mode="full")
                ac = ac[len(env) - 1:] / norm
                min_lag = max(1, int(fps / 8))
                max_lag = int(fps / 2)
                if max_lag >= len(ac):
                    max_lag = len(ac) - 1
                if min_lag < max_lag:
                    peak = float(np.max(ac[min_lag:max_lag + 1]))
                    periodicity = max(0, min(peak, 1.0))

        # flatness
        sf_mask = (sf_times >= t) & (sf_times < t_end)
        w_sf = flatness[sf_mask]
        avg_flat = float(np.mean(w_sf)) if len(w_sf) > 0 else 0
        flat_score = min(avg_flat * 20, 1.0)

        # RMS
        rms_mask = (rms_times >= t) & (rms_times < t_end)
        w_rms = rms[rms_mask]
        avg_rms = float(np.mean(w_rms)) if len(w_rms) > 0 else 0

        return {
            "onset_rate": onset_rate,
            "regularity": regularity,
            "periodicity": periodicity,
            "flat_score": flat_score,
            "rms": avg_rms,
        }

    # ------------------------------------------------------------------
    # 声学内容分析（对候选片段做精细分类）
    # ------------------------------------------------------------------
    def _content_analysis(self, y_segment: np.ndarray, sr: int) -> dict:
        """
        分析音频内容类型，返回评分调整值。
        核心区分：呻吟（高音+不稳定+间歇） vs 对话/广告（稳定+持续）
        """
        # --- 简易 VAD：基于 RMS 能量阈值 ---
        frame_len = 1024
        hop = 256
        seg_rms = librosa.feature.rms(y=y_segment, frame_length=frame_len, hop_length=hop)[0]
        threshold = np.percentile(seg_rms, 30) * 2
        voiced = seg_rms > threshold
        speech_ratio = float(np.mean(voiced))

        # 检测语音段的长度分布
        segments_ms = []
        in_speech = False
        seg_start = 0
        for i, v in enumerate(voiced):
            if v and not in_speech:
                seg_start = i
                in_speech = True
            elif not v and in_speech:
                seg_ms = (i - seg_start) * hop / sr * 1000
                segments_ms.append(seg_ms)
                in_speech = False
        if in_speech:
            seg_ms = (len(voiced) - seg_start) * hop / sr * 1000
            segments_ms.append(seg_ms)

        avg_seg_ms = float(np.mean(segments_ms)) if segments_ms else 0
        n_segments = len(segments_ms)

        # --- F0 基频检测 ---
        f0, voiced_flag, _ = librosa.pyin(
            y_segment, fmin=80, fmax=1000, sr=sr,
            frame_length=2048, hop_length=hop,
        )
        valid_f0 = f0[~np.isnan(f0)] if f0 is not None else np.array([])
        mean_f0 = float(np.mean(valid_f0)) if len(valid_f0) > 0 else 0
        f0_std = float(np.std(valid_f0)) if len(valid_f0) > 0 else 0

        # --- 能量变异系数 ---
        energy_mean = float(np.mean(seg_rms))
        energy_cv = float(np.std(seg_rms) / (energy_mean + 1e-8))

        # --- 评分调整规则（仅减分过滤，不加分）---
        score_adj = 0.0
        reasons = []

        # 规则1: 持续语音 + 稳定音调 → 对话/广告 → 减分
        if speech_ratio > 0.70 and len(valid_f0) > 0 and f0_std < 30:
            score_adj -= 0.10
            reasons.append("stable_speech")

        # 规则2: 几乎无声 → 减分
        if speech_ratio < 0.10:
            score_adj -= 0.08
            reasons.append("silence")

        # 规则3: 中等语音占比 + 稳定音调 → 可能是女声对话 → 减分
        if 0.50 < speech_ratio < 0.85 and len(valid_f0) > 0:
            if 200 < mean_f0 < 350 and f0_std < 40:
                score_adj -= 0.06
                reasons.append("female_talk")

        # 规则4: 极高语音占比 + 任意音调 → 纯对白 → 减分
        if speech_ratio > 0.85:
            score_adj -= 0.05
            reasons.append("talk_heavy")

        return {
            "score_adj": round(score_adj, 3),
            "speech_ratio": round(speech_ratio, 3),
            "mean_f0": round(mean_f0, 1),
            "f0_std": round(f0_std, 1),
            "energy_cv": round(energy_cv, 3),
            "avg_seg_ms": round(avg_seg_ms, 0),
            "n_segs": n_segments,
            "reasons": reasons,
        }

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------
    def process(self, video_path: str, output_path: str) -> dict | None:
        video_path = os.path.abspath(video_path)
        output_path = os.path.abspath(output_path)

        if not os.path.exists(video_path):
            log.error("文件不存在: %s", video_path)
            return None

        log.info("开始处理: %s", os.path.basename(video_path))
        duration = self._get_duration(video_path)
        log.info("时长: %.1f 秒", duration)

        if duration < self.clip_duration + 10:
            return self._cut_single(video_path, 0, output_path)

        # --- 1. 视频运动量 ---
        log.info("[1/4] 提取视频运动量...")
        motion = self.extract_motion(video_path)

        # --- 2. 音频特征 ---
        log.info("[2/4] 分析音频...")
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = os.path.join(tmpdir, "audio.wav")
            subprocess.run([
                "ffmpeg", "-y", "-i", video_path,
                "-vn", "-ac", "1", "-ar", str(self.sr),
                "-f", "wav", audio_path,
            ], capture_output=True, text=True, timeout=300)

            y, sr = librosa.load(audio_path, sr=self.sr, mono=True)

        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=self.hop_length)
        onset_env_times = librosa.frames_to_time(
            np.arange(len(onset_env)), sr=sr, hop_length=self.hop_length)
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env, sr=sr, hop_length=self.hop_length, backtrack=False)
        onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=self.hop_length)
        log.info("节拍: %d 个", len(onset_times))

        rms = librosa.feature.rms(y=y, hop_length=self.hop_length)[0]
        rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=self.hop_length)

        flatness = librosa.feature.spectral_flatness(y=y, hop_length=self.hop_length)[0]
        sf_times = librosa.frames_to_time(np.arange(len(flatness)), sr=sr, hop_length=self.hop_length)

        # --- 3. 滑动窗口双模态打分 ---
        log.info("[3/4] 双模态节奏融合打分...")
        start_sec = self.skip_head
        end_sec = duration - self.skip_tail
        window = self.clip_duration
        candidates = []

        t = start_sec
        while t + window <= end_sec:
            t_end = t + window

            # 音频节奏得分
            audio = self._audio_rhythm_score(
                t, t_end, onset_times, onset_env, onset_env_times,
                flatness, sf_times, rms, rms_times,
            )
            audio_score = (
                min(audio["onset_rate"] * 0.2, 1.0) * 0.30
                + audio["regularity"] * 0.25
                + audio["periodicity"] * 0.15
                + audio["flat_score"] * 0.15
                + min(audio["rms"] * 10, 1.0) * 0.15
            )

            # 视频运动节奏得分
            m_start = int(t * self.sample_fps)
            m_end = int(t_end * self.sample_fps)
            m_end = min(m_end, len(motion))
            if m_start < len(motion) and m_end > m_start:
                m_window = motion[m_start:m_end]
                vid = self._motion_rhythm_score(m_window)
            else:
                vid = {"periodicity": 0, "regularity": 0, "peak_rate": 0, "mean": 0}

            video_score = (
                vid["periodicity"] * 0.35
                + vid["regularity"] * 0.30
                + min(vid["peak_rate"] * 0.25, 1.0) * 0.20
                + min(vid["mean"] / 20.0, 1.0) * 0.15  # mean 归一化
            )

            # 融合：加权平均 + 协同加成
            # 两个信号都强时额外加分（相乘项）
            combined = (
                audio_score * 0.50
                + video_score * 0.30
                + audio_score * video_score * 0.20  # 协同加成
            )

            candidates.append({
                "start": round(t, 1),
                "end": round(t_end, 1),
                "score": round(combined, 4),
                "audio_score": round(audio_score, 4),
                "video_score": round(video_score, 4),
                "a_onset": round(audio["onset_rate"], 1),
                "a_reg": round(audio["regularity"], 3),
                "a_period": round(audio["periodicity"], 3),
                "a_flat": round(audio["flat_score"], 3),
                "v_period": round(vid["periodicity"], 3),
                "v_reg": round(vid["regularity"], 3),
                "v_peaks": round(vid["peak_rate"], 1),
            })

            t += 1.0

        candidates.sort(key=lambda x: x["score"], reverse=True)
        log.info("双模态打分完成，%d 个候选窗口", len(candidates))

        # --- 4. 声学内容分析（TOP 20 精排）---
        log.info("[4/4] 声学内容分析 (TOP 20)...")
        top_k = min(20, len(candidates))
        for i in range(top_k):
            c = candidates[i]
            # 提取对应音频片段
            s_start = int(c["start"] * self.sr)
            s_end = int(c["end"] * self.sr)
            s_end = min(s_end, len(y))
            if s_start < len(y) and s_end > s_start:
                y_seg = y[s_start:s_end]
                ca = self._content_analysis(y_seg, self.sr)
            else:
                ca = {"score_adj": 0, "speech_ratio": 0, "mean_f0": 0,
                      "f0_std": 0, "energy_cv": 0, "avg_seg_ms": 0,
                      "n_segs": 0, "reasons": []}

            c["content_adj"] = ca["score_adj"]
            c["final_score"] = round(c["score"] + ca["score_adj"], 4)
            c["c_speech"] = ca["speech_ratio"]
            c["c_f0"] = ca["mean_f0"]
            c["c_f0std"] = ca["f0_std"]
            c["c_ecv"] = ca["energy_cv"]
            c["c_seg_ms"] = ca["avg_seg_ms"]
            c["c_reasons"] = ca["reasons"]

        # 未分析的候选保持原分
        for i in range(top_k, len(candidates)):
            candidates[i]["final_score"] = candidates[i]["score"]
            candidates[i]["content_adj"] = 0

        # 按 final_score 重排
        candidates.sort(key=lambda x: x["final_score"], reverse=True)

        for i, c in enumerate(candidates[:10]):
            adj_str = ""
            if c.get("c_reasons"):
                adj_str = f"  content={c['content_adj']:+.3f}({','.join(c['c_reasons'])})"
                adj_str += f" sp={c['c_speech']:.2f} f0={c['c_f0']:.0f}±{c['c_f0std']:.0f}"
            log.info(
                "  TOP%d %6.0fs~%6.0fs  final=%.3f  "
                "audio=%.3f(on=%.1f rg=%.3f pr=%.3f fl=%.3f) "
                "video=%.3f(pr=%.3f rg=%.3f pk=%.1f)%s",
                i + 1, c["start"], c["end"], c["final_score"],
                c["audio_score"], c["a_onset"], c["a_reg"], c["a_period"], c["a_flat"],
                c["video_score"], c["v_period"], c["v_reg"], c["v_peaks"],
                adj_str,
            )

        # 选 top_n 不重叠
        selected = []
        for c in candidates:
            if len(selected) >= self.top_n:
                break
            if not any(abs(c["start"] - s["start"]) < self.min_gap for s in selected):
                selected.append(c)
        selected.sort(key=lambda x: x["start"])

        if not selected:
            log.error("未找到片段")
            return None

        for i, c in enumerate(selected):
            adj_info = ""
            if c.get("c_reasons"):
                adj_info = f"  adj={c['content_adj']:+.3f}({','.join(c['c_reasons'])})"
            log.info("  选中 #%d  %.0fs~%.0fs  final=%.3f  audio=%.3f  video=%.3f%s",
                     i + 1, c["start"], c["end"], c["final_score"],
                     c["audio_score"], c["video_score"], adj_info)

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        if not self._cut_clips(video_path, selected, output_path):
            return None

        out_size = os.path.getsize(output_path)
        log.info("完成! %s (%.1f MB)", output_path, out_size / 1024 / 1024)

        return {
            "output": output_path,
            "clips": selected,
            "total_duration": self.clip_duration * len(selected),
        }

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    def _get_duration(self, path: str) -> float:
        r = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "csv=p=0", path],
            capture_output=True, text=True)
        return float(r.stdout.strip())

    def _cut_single(self, vp: str, start: float, op: str) -> dict:
        subprocess.run([
            "ffmpeg", "-y", "-ss", str(start), "-i", vp,
            "-t", str(self.clip_duration),
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-avoid_negative_ts", "make_zero", op,
        ], capture_output=True, text=True, timeout=120)
        return {"output": op, "clips": [{"start": start, "end": start + self.clip_duration}],
                "total_duration": self.clip_duration}

    def _cut_clips(self, vp: str, clips: list[dict], op: str) -> bool:
        if len(clips) == 1:
            r = subprocess.run([
                "ffmpeg", "-y", "-ss", str(clips[0]["start"]), "-i", vp,
                "-t", str(self.clip_duration),
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-c:a", "aac", "-b:a", "128k",
                "-avoid_negative_ts", "make_zero", op,
            ], capture_output=True, text=True, timeout=120)
            return r.returncode == 0

        with tempfile.TemporaryDirectory() as tmpdir:
            parts = []
            for i, clip in enumerate(clips):
                p = os.path.join(tmpdir, f"p{i}.mp4")
                r = subprocess.run([
                    "ffmpeg", "-y", "-ss", str(clip["start"]), "-i", vp,
                    "-t", str(self.clip_duration),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                    "-c:a", "aac", "-b:a", "128k",
                    "-avoid_negative_ts", "make_zero", p,
                ], capture_output=True, text=True, timeout=120)
                if r.returncode == 0:
                    parts.append(p)
            if not parts:
                return False
            if len(parts) == 1:
                os.rename(parts[0], op)
                return True
            lf = os.path.join(tmpdir, "list.txt")
            with open(lf, "w") as f:
                for p in parts:
                    f.write(f"file '{p}'\n")
            r = subprocess.run([
                "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lf,
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-c:a", "aac", "-b:a", "128k", op,
            ], capture_output=True, text=True, timeout=120)
            return r.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="视频高光提取 v9 - 双模态节奏+声学内容分析")
    parser.add_argument("input", help="输入视频")
    parser.add_argument("-o", "--output", help="输出路径")
    parser.add_argument("-d", "--duration", type=float, default=5.0)
    parser.add_argument("-n", "--top-n", type=int, default=2)
    parser.add_argument("--skip-head", type=float, default=120.0)
    parser.add_argument("--skip-tail", type=float, default=30.0)
    parser.add_argument("--min-gap", type=float, default=30.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if not args.output:
        stem = Path(args.input).stem
        args.output = str(Path(args.input).parent / f"{stem}_highlight.mp4")

    ext = HighlightExtractor(
        clip_duration=args.duration, top_n=args.top_n,
        skip_head=args.skip_head, skip_tail=args.skip_tail,
        min_gap=args.min_gap,
    )
    result = ext.process(args.input, args.output)
    if result is None:
        sys.exit(1)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Probe and decode video with ffmpeg (fast, seeks well); OpenCV is the fallback."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    duration: float
    has_audio: bool


def _ffprobe(path: str) -> VideoInfo | None:
    if not shutil.which("ffprobe"):
        return None
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        return None
    data = json.loads(out.stdout)
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if video is None:
        return None
    num, _, den = (video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0)
    w, h = int(video["width"]), int(video["height"])
    rotation = 0
    for sd in video.get("side_data_list", []) or []:
        rotation = int(sd.get("rotation", 0) or 0)
    rotation = int(video.get("tags", {}).get("rotate", rotation) or rotation)
    if abs(rotation) % 180 == 90:  # ffmpeg auto-rotates on decode
        w, h = h, w
    has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    return VideoInfo(path, w, h, fps or 30.0, duration, has_audio)


def probe(path: str | Path) -> VideoInfo:
    path = str(path)
    if not Path(path).exists():
        raise FileNotFoundError(path)
    info = _ffprobe(path)
    if info:
        return info
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    info = VideoInfo(path, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                     fps, frames / fps if fps else 0.0, False)
    cap.release()
    return info


def iter_gray(info: VideoInfo, sample_fps: float, width: int) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (timestamp_seconds, grayscale frame at `width`) sampled at `sample_fps`."""
    height = max(2, int(round(info.height * width / info.width / 2)) * 2)
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", info.path, "-an",
               "-vf", f"fps={sample_fps},scale={width}:{height}:flags=area",
               "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        size = width * height
        i = 0
        assert proc.stdout is not None
        try:
            while True:
                buf = proc.stdout.read(size)
                if len(buf) < size:
                    break
                yield i / sample_fps, np.frombuffer(buf, np.uint8).reshape(height, width)
                i += 1
        finally:
            proc.stdout.close()
            proc.wait()
        return
    cap = cv2.VideoCapture(info.path)
    step = max(1, int(round(info.fps / sample_fps)))
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            yield idx / info.fps, cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
        idx += 1
    cap.release()


def frame_at(info: VideoInfo, t: float) -> np.ndarray | None:
    """Full-resolution BGR frame at time t (seconds)."""
    t = max(0.0, min(t, max(0.0, info.duration - 0.05)))
    if shutil.which("ffmpeg"):
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{t:.3f}", "-i", info.path, "-frames:v", "1",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
            capture_output=True,
        )
        size = info.width * info.height * 3
        if out.returncode == 0 and len(out.stdout) >= size:
            return np.frombuffer(out.stdout[:size], np.uint8).reshape(info.height, info.width, 3).copy()
    cap = cv2.VideoCapture(info.path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None

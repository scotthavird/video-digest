"""Transcript cues: read a .vtt/.srt sidecar, or run local Whisper if it is installed."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Cue:
    start: float
    end: float
    text: str
    speaker: str | None = None


_TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")


def _secs(m: re.Match) -> float:
    h, mi, se, ms = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(se) + int(ms.ljust(3, "0")) / 1000


def parse_subtitles(path: str | Path) -> list[Cue]:
    cues: list[Cue] = []
    blocks = re.split(r"\r?\n\s*\r?\n", Path(path).read_text(encoding="utf-8", errors="replace"))
    for block in blocks:
        lines = [ln for ln in block.strip().splitlines() if ln.strip()]
        for i, ln in enumerate(lines):
            if "-->" in ln:
                a, b = ln.split("-->", 1)
                ma, mb = _TS.search(a), _TS.search(b)
                if not (ma and mb):
                    break
                raw = " ".join(lines[i + 1:])
                speaker = None
                sm = re.match(r"\s*<v\s+([^>]+)>", raw)
                if sm:
                    speaker = sm.group(1).strip()
                text = re.sub(r"<[^>]+>", "", raw).strip()
                if text:
                    cues.append(Cue(_secs(ma), _secs(mb), text, speaker))
                break
    return cues


def whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


def transcribe(video_path: str, model: str = "base") -> list[Cue]:
    """Local transcription with faster-whisper (pip install 'video-digest-cli[whisper]')."""
    from faster_whisper import WhisperModel

    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required for transcription")
    with tempfile.TemporaryDirectory() as tmp:
        wav = str(Path(tmp) / "audio.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", wav],
                       check=True)
        segments, _ = WhisperModel(model, compute_type="int8").transcribe(wav, vad_filter=True)
        return [Cue(s.start, s.end, s.text.strip()) for s in segments]


def cues_between(cues: list[Cue], start: float, end: float) -> list[Cue]:
    return [c for c in cues if c.end > start and c.start < end]

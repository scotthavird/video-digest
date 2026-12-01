"""Build the digest: pick key frames within the budget, extract images, OCR, align transcript, write outputs."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .analyze import ERROR_WORDS, Analysis, Box, Segment, Settings, analyze
from .ocr import OCR, Word, get_ocr, lines_from_words, text_near
from .transcript import Cue, cues_between, parse_subtitles, transcribe
from .video import frame_at, probe


@dataclass
class Options:
    budget: int = 40                 # max key frames with images
    max_width: int = 1280            # key frame image width (LLM-friendly)
    ocr: str = "auto"                # auto | vision | tesseract | none
    transcript: str | None = None    # path to .vtt/.srt
    whisper: str | None = None       # faster-whisper model name, e.g. "base"
    settings: Settings = field(default_factory=Settings)


@dataclass
class FrameOut:
    no: int
    seg: Segment
    image: str | None = None
    crops: list[str] = field(default_factory=list)
    text: str = ""
    region_text: list[str] = field(default_factory=list)


@dataclass
class Digest:
    analysis: Analysis
    frames: dict[int, FrameOut]      # segment index -> frame
    cues: list[Cue]
    markdown: str
    data: dict
    out_dir: Path
    images: list[Path]               # key frame images, chronological


def fmt_t(t: float) -> str:
    m, s = divmod(max(0.0, t), 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{int(h)}:{int(m):02d}:{s:04.1f}"
    return f"{int(m):02d}:{s:04.1f}"


def fmt_d(d: float) -> str:
    return f"{d * 1000:.0f}ms" if d < 1 else f"{d:.1f}s"


def where(b: Box, w: int, h: int) -> str:
    cx, cy = (b.x + b.w / 2) / w, (b.y + b.h / 2) / h
    if b.w > 0.8 * w and b.h > 0.8 * h:
        return "whole screen"
    v = "top" if cy < 0.33 else "bottom" if cy > 0.67 else "middle"
    hz = "left" if cx < 0.33 else "right" if cx > 0.67 else "center"
    return "center" if (v, hz) == ("middle", "center") else f"{v}-{hz}"


def _words_in(words: list[Word], b: Box, pad: int = 6) -> list[Word]:
    return [w for w in words if w.x >= b.x - pad and w.y >= b.y - pad
            and w.x + w.w <= b.x + b.w + pad and w.y + w.h <= b.y + b.h + pad]


def _clip(s: str, n: int) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _save_jpg(path: Path, img: np.ndarray, max_width: int) -> None:
    if img.shape[1] > max_width:
        f = max_width / img.shape[1]
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def build(path: str, out_dir: str | Path, opts: Options | None = None, progress=None) -> Digest:
    opts = opts or Options()
    say = progress or (lambda *_: None)
    t0 = time.time()
    out = Path(out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    info = probe(path)
    say(f"analyzing {Path(path).name} ({info.duration:.1f}s, {info.width}x{info.height})")
    an = analyze(path, opts.settings, info)
    t_an = time.time() - t0
    segs = an.segments
    W, H = info.width, info.height

    # Budget: unique segments ranked by score, then shown chronologically.
    unique = [i for i, s in enumerate(segs) if s.same_as is None]
    keep = sorted(sorted(unique, key=lambda i: -segs[i].score)[: max(1, opts.budget)])
    frames: dict[int, FrameOut] = {i: FrameOut(n + 1, segs[i]) for n, i in enumerate(keep)}

    ocr: OCR = get_ocr(opts.ocr)
    say(f"{len(segs)} segments, {len(keep)} key frames; extracting + OCR ({ocr.name})")
    words_by_seg: dict[int, list[Word]] = {}
    full_cache: dict[int, np.ndarray] = {}

    def full(i: int) -> np.ndarray | None:
        if i not in full_cache:
            seg = segs[i]
            # middle of the segment, on a sample time (that is what analysis saw)
            img = frame_at(info, an.times[seg.rep])
            if img is None:
                return None
            full_cache[i] = img
        return full_cache[i]

    for i, fo in frames.items():
        img = full(i)
        if img is None:
            continue
        stem = f"{fo.no:03d}_{fmt_t(fo.seg.start).replace(':', 'm')}s"
        fo.image = f"frames/{stem}.jpg"
        _save_jpg(out / fo.image, img, opts.max_width)
        words = ocr.words(img)
        words_by_seg[i] = words
        fo.text = lines_from_words(words)
        for r, b in enumerate(fo.seg.regions[:3]):
            if b.change == "disappeared" or b.area > 0.6 * W * H:
                fo.region_text.append("")
                continue
            pad = 12
            x0, y0 = max(0, b.x - pad), max(0, b.y - pad)
            crop = img[y0:b.y + b.h + pad, x0:b.x + b.w + pad]
            name = f"frames/{stem}_r{r + 1}.png"
            cv2.imwrite(str(out / name), crop)
            fo.crops.append(name)
            fo.region_text.append(lines_from_words(_words_in(words, b)))
        # keep only the cache we still need (previous segment of an upcoming click)
        if len(full_cache) > 8:
            full_cache.pop(next(iter(full_cache)))

    # Click labels: the text under the pointer on the screen just *before* the change.
    if ocr.name != "none":
        for i, seg in enumerate(segs):
            a = seg.action
            if not a or i == 0:
                continue
            img = frame_at(info, an.times[segs[i - 1].last])  # last sample of the state before
            if img is None:
                continue
            r = max(160, W // 8)
            x0, y0 = max(0, a.x - r), max(0, a.y - r // 2)
            crop = img[y0:a.y + r // 2, x0:a.x + r]
            a.label = text_near(ocr.words(crop), a.x - x0, a.y - y0, radius=max(30, W // 60))

    cues: list[Cue] = []
    if opts.transcript:
        cues = parse_subtitles(opts.transcript)
    elif opts.whisper and info.has_audio:
        say(f"transcribing with faster-whisper ({opts.whisper})")
        cues = transcribe(path, opts.whisper)

    md = render_markdown(path, an, frames, cues, opts, ocr.name, len(keep))
    data = to_json(path, an, frames, cues, opts, ocr.name, timings={
        "analysis_s": round(t_an, 2), "total_s": round(time.time() - t0, 2)})
    (out / "digest.md").write_text(md, encoding="utf-8")
    (out / "digest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    images = [out / frames[i].image for i in sorted(frames) if frames[i].image]
    say(f"done in {time.time() - t0:.1f}s -> {out / 'digest.md'}")
    return Digest(an, frames, cues, md, data, out, images)


# ---------------------------------------------------------------- rendering

def _frame_label(i: int, frames: dict[int, FrameOut], segs: list[Segment]) -> str:
    if i in frames:
        return f"frame {frames[i].no}"
    return "state (over budget, no image)"


def _describe_change(seg: Segment, fo: FrameOut | None, W: int, H: int) -> str:
    parts = []
    for r, b in enumerate(seg.regions[:3]):
        w = where(b, W, H)
        txt = fo.region_text[r] if fo and r < len(fo.region_text) else ""
        if w == "whole screen":
            parts.append("whole screen changed")
            break
        bit = f"{b.change} {w}"
        if txt:
            bit += f': "{_clip(txt, 70)}"'
        parts.append(bit)
    return "; ".join(parts)


def _flags(text: str) -> list[str]:
    low = text.lower()
    return [w for w in ERROR_WORDS if w in low][:3]


def render_markdown(path, an: Analysis, frames, cues, opts: Options, ocr_name: str, n_keep: int) -> str:
    info, s, segs = an.info, an.settings, an.segments
    W, H = info.width, info.height
    lines = [
        f"# Video digest: {Path(path).name}",
        "",
        f"{fmt_d(info.duration)} · {W}x{H} · sampled {s.sample_fps:g} fps · {len(segs)} segments → "
        f"{n_keep} key frames (budget {opts.budget}) · OCR: {ocr_name}"
        + (f" · transcript: {len(cues)} cues" if cues else ""),
        "",
        f"How to read: one line per screen state, in order. *settled* = held ≥ {s.settle_s:g}s; "
        f"*transient* = on screen briefly (toasts, spinners, error flashes: often the bug); "
        "*motion* = animation/scrolling/video; \"back to frame N\" = the screen returned to an earlier state. "
        "\"after click\" = the pointer came to rest, then the screen changed; \"while pointer moved\" = a hover "
        "effect. Both are inferred (the mouse button isn't visible). Coordinates are video pixels.",
    ]
    if an.masked:
        boxes = ", ".join(f"{where(b, W, H)} ({b.x},{b.y} {b.w}x{b.h})" for b in an.masked[:4])
        lines += ["", f"Ignored constantly-changing area(s): {boxes} (webcam, playing video or animation)."]
    lines += ["", "## Timeline", ""]
    for i, seg in enumerate(segs):
        fo = frames.get(i)
        cause = ""
        if seg.action:
            a = seg.action
            lbl = f' "{_clip(a.label, 50)}"' if a.label else ""
            if a.kind == "click":
                cause = f" · after click{lbl} at ({a.x},{a.y})"
            else:
                cause = f" · while pointer moved to{lbl} ({a.x},{a.y})"
        if seg.same_as is not None:
            target = _frame_label(seg.same_as, frames, segs)
            head = (f"- [{fmt_t(seg.start)}] back to {target} (same screen) · {seg.status} "
                    f"{fmt_d(seg.duration)}{cause}")
        else:
            head = (f"- [{fmt_t(seg.start)}] **{_frame_label(i, frames, segs)}** · {seg.status} "
                    f"{fmt_d(seg.duration)}{cause}")
            chg = _describe_change(seg, fo, W, H) if i > 0 else ""
            if chg:
                head += f" · {chg}"
            if fo and fo.image:
                head += f" → `{fo.image}`"
        if seg.flickers:
            head += f" · flickered {seg.flickers}× (brief change, then back)"
        if seg.activity:
            b = seg.activity[0]
            head += f" · small repeating change {where(b, W, H)} ({b.x},{b.y}) (spinner/progress?)"
        flags = _flags(" ".join(fo.region_text) if fo else "")
        if flags:
            head += f" · ⚠ {', '.join(flags)}"
        lines.append(head)
        said = cues_between(cues, seg.start, seg.end)
        if said:
            lines.append(f"  - said: \"{_clip(' '.join(c.text for c in said), 240)}\"")
    lines.append(f"- [{fmt_t(info.duration)}] end")

    lines += ["", "## Key frames", ""]
    for i in sorted(frames):
        fo = frames[i]
        seg = fo.seg
        lines.append(f"### frame {fo.no} · {fmt_t(seg.start)}–{fmt_t(seg.end)} · {seg.status}")
        lines.append("")
        if fo.image:
            lines.append(f"![frame {fo.no}]({fo.image})")
        for c in fo.crops:
            lines.append(f"![frame {fo.no} change]({c})")
        if fo.text:
            lines += ["", "Text on screen:", "", "```", _clip_block(fo.text, 1500), "```"]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _clip_block(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + "\n…"


def to_json(path, an: Analysis, frames, cues, opts: Options, ocr_name: str, timings: dict) -> dict:
    info, s = an.info, an.settings
    segs = []
    for i, seg in enumerate(an.segments):
        fo = frames.get(i)
        segs.append({
            "index": i, "kind": seg.kind, "status": seg.status,
            "start": round(seg.start, 3), "end": round(seg.end, 3), "duration": round(seg.duration, 3),
            "frame": fo.no if fo else None, "image": fo.image if fo else None,
            "crops": fo.crops if fo else [],
            "same_as_segment": seg.same_as,
            "same_as_frame": frames[seg.same_as].no if seg.same_as in frames else None,
            "change_frac": round(seg.change_frac, 4),
            "regions": [dict(b.to_dict(), text=(fo.region_text[r] if fo and r < len(fo.region_text) else None))
                        for r, b in enumerate(seg.regions)],
            "action": seg.action.to_dict() if seg.action else None,
            "activity": [b.to_dict() for b in seg.activity],
            "flickers": seg.flickers,
            "text": fo.text if fo else None,
            "transcript": [{"start": c.start, "end": c.end, "text": c.text, "speaker": c.speaker}
                           for c in cues_between(cues, seg.start, seg.end)],
            "score": round(seg.score, 2),
        })
    return {
        "tool": "video-digest", "version": __version__, "source": str(path),
        "video": {"width": info.width, "height": info.height, "fps": info.fps, "duration": info.duration},
        "settings": {k: v for k, v in s.__dict__.items()},
        "budget": opts.budget, "ocr": ocr_name,
        "masked_regions": [b.to_dict() for b in an.masked],
        "segments": segs,
        "cursor_track": [{"t": round(t, 2), "x": x, "y": y} for t, x, y in an.cursor],
        "timings": timings,
    }

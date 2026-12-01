"""Change detection, state segmentation, cursor tracking and click inference.

Everything here works on small grayscale frames sampled from the video, so it is
fast and needs only OpenCV + numpy. Coordinates in the output are in the
original video's pixels.

Model:
  * sample the video at `sample_fps`;
  * pixels that change in a large share of samples (webcam tile, playing video)
    are masked out so they don't make every frame look "new";
  * a *state* is a run of samples whose content doesn't change significantly
    from the run's first sample (cursor-sized changes don't count);
  * runs shorter than `min_hold_samples` are *motion* (animations, scrolling);
    long motion becomes its own segment, short motion is just a transition;
  * a state held >= `settle_s` is *settled*, shorter is *transient* (toasts,
    spinners, error flashes: often the bug);
  * a state that looks like an earlier one is "same as frame N";
  * small moving blobs are the pointer; the pointer coming to rest just before
    a change is an inferred click.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .video import VideoInfo, iter_gray


@dataclass
class Settings:
    sample_fps: float | None = None      # None = pick from duration
    analysis_width: int | None = None    # None = pick from duration / memory
    pix_thresh: int = 24                 # grey-level delta that counts as a changed pixel
    min_region_frac: float = 0.0006      # a change region must cover this share of the frame
    cursor_max_frac: float = 0.0006      # blobs smaller than this may be the pointer
    settle_s: float = 1.0                # held this long = settled
    min_hold_samples: int = 2            # shorter runs are motion, not a state
    motion_min_s: float = 1.0            # motion shorter than this is just a transition
    busy_short_s: float = 0.6            # states shorter than this...
    busy_min_states: int = 3             # ...this many in a row (none repeating) = one motion segment
    activity_mask_frac: float | None = None  # pixels changing in this share of samples are masked
    mask_min_duration_s: float = 30.0    # ...but only in videos at least this long
    min_change_frac: float | None = None  # a new state needs this much total change (None = auto)
    click_window_s: float = 1.5          # pointer must be seen this close before the change
    click_dwell_s: float = 0.15          # at rest at least this long before the change = click
    max_samples_bytes: int = 600_000_000

    def resolve(self, info: VideoInfo) -> "Settings":
        s = Settings(**self.__dict__)
        d = max(info.duration, 0.1)
        if s.sample_fps is None:
            s.sample_fps = 10.0 if d <= 120 else 4.0 if d <= 600 else 1.0
        s.sample_fps = min(s.sample_fps, info.fps or s.sample_fps)
        long = d > 300  # talks, meetings, long demos: care about slides/pages, not every badge
        if s.min_change_frac is None:
            s.min_change_frac = 0.01 if long else 0.0
        if s.activity_mask_frac is None:
            s.activity_mask_frac = 0.15 if long else 0.35
        if s.analysis_width is None:
            n = d * s.sample_fps
            aspect = info.height / info.width
            w = 1280
            while w > 320 and n * w * w * aspect > s.max_samples_bytes:
                w -= 160
            s.analysis_width = min(w, info.width)
        return s


@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    change: str = "changed"   # appeared | disappeared | changed

    @property
    def area(self) -> int:
        return self.w * self.h

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h, "change": self.change}


@dataclass
class Action:
    kind: str          # "click" (pointer came to rest, then the screen changed)
    t: float
    x: int
    y: int
    dwell_s: float
    label: str | None = None

    def to_dict(self) -> dict:
        return {"kind": self.kind, "t": round(self.t, 2), "x": self.x, "y": self.y,
                "dwell_s": round(self.dwell_s, 2), "label": self.label}


@dataclass
class Segment:
    kind: str                     # state | motion
    start: float
    end: float
    first: int                    # sample indices
    last: int
    rep: int                      # representative sample index
    status: str = ""              # settled | transient | motion
    regions: list[Box] = field(default_factory=list)
    change_frac: float = 0.0      # share of the frame that changed vs the previous state
    same_as: int | None = None    # index (into segments) of an earlier identical state
    action: Action | None = None
    activity: list[Box] = field(default_factory=list)  # small repeating change (spinner?)
    flickers: int = 0             # times the screen briefly changed and came back during this state
    score: float = 0.0

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Analysis:
    info: VideoInfo
    settings: Settings
    times: list[float]
    segments: list[Segment]
    masked: list[Box]
    cursor: list[tuple[float, int, int]]   # (t, x, y) observations
    reps: dict[int, np.ndarray]            # sample index -> analysis frame (for reps only)


# ---------------------------------------------------------------- helpers

_KH = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
_KV = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))


def _diff_mask(a: np.ndarray, b: np.ndarray, s: Settings, ignore: np.ndarray | None) -> np.ndarray:
    m = (cv2.absdiff(a, b) > s.pix_thresh).astype(np.uint8)
    if ignore is not None:
        m[ignore] = 0
    # drop isolated noise pixels but keep 1px lines (hover outlines, focus rings, underlines)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, _KH) | cv2.morphologyEx(m, cv2.MORPH_OPEN, _KV)


def _components(mask: np.ndarray, merge_px: int) -> list[tuple[int, int, int, int, int]]:
    """(x, y, w, h, pixel_area) of blobs after merging blobs within merge_px."""
    if not mask.any():
        return []
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (merge_px, merge_px))
    merged = cv2.dilate(mask, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        area = int(mask[y:y + h, x:x + w][labels[y:y + h, x:x + w] == i].sum())
        out.append((int(x), int(y), int(w), int(h), area))
    return out


def _edge_energy(img: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    patch = img[y:y + h, x:x + w]
    if patch.size == 0:
        return 0.0
    return float(np.abs(cv2.Laplacian(patch, cv2.CV_16S)).mean())


def _looks_like_pointer(img: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    """System pointers (arrow, hand, I-beam) are near-black with a near-white outline (or the reverse),
    so the patch holds both extremes; hover highlights and text changes usually don't."""
    patch = img[y:y + h, x:x + w]
    if patch.size == 0:
        return False
    n = patch.size
    return (patch > 190).sum() >= 0.04 * n and (patch < 60).sum() >= 0.04 * n


class _Scaler:
    def __init__(self, info: VideoInfo, frame_shape: tuple[int, int]):
        self.sx = info.width / frame_shape[1]
        self.sy = info.height / frame_shape[0]

    def box(self, x, y, w, h, change="changed") -> Box:
        return Box(int(x * self.sx), int(y * self.sy), max(1, int(w * self.sx)), max(1, int(h * self.sy)), change)

    def pt(self, x, y) -> tuple[int, int]:
        return int(x * self.sx), int(y * self.sy)


def significant_regions(a, b, s: Settings, ignore=None) -> list[tuple[int, int, int, int, int]]:
    h, w = a.shape
    min_area = s.min_region_frac * w * h
    merge = max(5, w // 100)
    return [c for c in _components(_diff_mask(a, b, s, ignore), merge) if c[4] >= min_area]


# ---------------------------------------------------------------- main

def analyze(path: str, settings: Settings | None = None, info: VideoInfo | None = None) -> Analysis:
    from .video import probe

    info = info or probe(path)
    s = (settings or Settings()).resolve(info)
    blur = (3, 3)

    times: list[float] = []
    frames: list[np.ndarray] = []
    for t, g in iter_gray(info, s.sample_fps, s.analysis_width):
        times.append(t)
        frames.append(cv2.GaussianBlur(g, blur, 0))
    if not frames:
        raise ValueError(f"no frames decoded from {path}")
    H, W = frames[0].shape
    scale = _Scaler(info, (H, W))
    frame_area = H * W
    cursor_max = s.cursor_max_frac * frame_area
    merge = max(5, W // 100)

    # Pass 1: consecutive diffs -> activity map + small-blob (pointer) candidates.
    activity = np.zeros((H, W), np.float32)
    small_blobs: list[tuple[int, float, float, int, int, int, int]] = []  # (i, cx, cy, x, y, w, h)
    for i in range(1, len(frames)):
        m = _diff_mask(frames[i - 1], frames[i], s, None)
        activity += m
        for x, y, w, h, area in _components(m, 3):
            # pointer-shaped: small, roughly square (hover highlights are wide bars)
            if 4 <= area < cursor_max and w < W * 0.025 and h < W * 0.03 and 0.3 < w / h < 2.2:
                gain = _edge_energy(frames[i], x, y, w, h) - _edge_energy(frames[i - 1], x, y, w, h)
                # present in the new frame (pointer arrived here) and pointer-looking
                if gain > 0 and _looks_like_pointer(frames[i], x, y, w, h):
                    small_blobs.append((i, x + w / 2, y + h / 2, x, y, w, h))
    ignore = None
    masked: list[Box] = []
    # Only mask on longer videos: in a short bug clip, the busy area (a spinner) is the point.
    if times[-1] >= s.mask_min_duration_s and len(frames) > 10:
        frac = activity / (len(frames) - 1)
        hot = (frac > s.activity_mask_frac).astype(np.uint8)
        hot = cv2.dilate(hot, cv2.getStructuringElement(cv2.MORPH_RECT, (merge * 2 + 1, merge * 2 + 1)))
        comps = [c for c in _components(hot, merge) if c[2] * c[3] >= s.min_region_frac * frame_area]
        if comps and hot.mean() < 0.5:
            ignore = np.zeros((H, W), bool)
            for x, y, w, h, _ in comps:
                ignore[y:y + h, x:x + w] = True
                masked.append(scale.box(x, y, w, h))

    # Spinners: small blobs that keep recurring at the same spot are activity, not the pointer.
    spot_counts: dict[tuple[int, int], int] = {}
    grid = max(4, W // 160)
    for _, cx, cy, *_ in small_blobs:
        key = (int(cx // grid), int(cy // grid))
        spot_counts[key] = spot_counts.get(key, 0) + 1
    hot_spots = {k for k, c in spot_counts.items() if c >= max(4, int(s.sample_fps))}
    cursor: list[tuple[float, int, int]] = []
    activity_by_sample: dict[int, list[tuple[int, int, int, int]]] = {}
    last = None
    by_sample: dict[int, list] = {}
    for b in small_blobs:
        by_sample.setdefault(b[0], []).append(b)
    for i in sorted(by_sample):
        cands = []
        for (_, cx, cy, x, y, w, h) in by_sample[i]:
            if ignore is not None and ignore[min(H - 1, int(cy)), min(W - 1, int(cx))]:
                continue
            if (int(cx // grid), int(cy // grid)) in hot_spots:
                activity_by_sample.setdefault(i, []).append((x, y, w, h))
            else:
                cands.append((cx, cy))
        if not cands:
            continue
        if last is not None:
            cx, cy = min(cands, key=lambda c: (c[0] - last[0]) ** 2 + (c[1] - last[1]) ** 2)
        else:
            cx, cy = cands[0]
        last = (cx, cy)
        px, py = scale.pt(cx, cy)
        cursor.append((times[i], px, py))

    # Pass 2: segment into runs that stay close to their first sample.
    min_change = s.min_change_frac * frame_area

    def is_new_state(a: np.ndarray, b: np.ndarray) -> bool:
        comps = significant_regions(a, b, s, ignore)
        return bool(comps) and sum(c[4] for c in comps) >= min_change

    runs: list[tuple[int, int, list]] = []
    start = 0
    for i in range(1, len(frames)):
        if is_new_state(frames[start], frames[i]):
            runs.append((start, i - 1, []))
            start = i
    runs.append((start, len(frames) - 1, []))

    dt = 1.0 / s.sample_fps
    end_t = max(info.duration, times[-1] + dt)

    def t_end(last_idx: int) -> float:
        return times[last_idx + 1] if last_idx + 1 < len(times) else end_t

    segments: list[Segment] = []
    motion: list[tuple[int, int]] = []

    def flush_motion():
        if not motion:
            return
        a, b = motion[0][0], motion[-1][1]
        if t_end(b) - times[a] >= s.motion_min_s:
            segments.append(Segment("motion", times[a], t_end(b), a, b, (a + b) // 2, "motion"))
        motion.clear()

    for a, b, _ in runs:
        if b - a + 1 >= s.min_hold_samples or (a == 0 and b == len(frames) - 1):
            flush_motion()
            seg = Segment("state", times[a], t_end(b), a, b, (a + b + 1) // 2)
            seg.status = "settled" if seg.duration >= s.settle_s else "transient"
            segments.append(seg)
        else:
            motion.append((a, b))
    flush_motion()
    if not segments:  # all motion and short: keep the middle
        n = len(frames)
        segments.append(Segment("motion", 0.0, end_t, 0, n - 1, n // 2, "motion"))

    thumbs = {seg.rep: cv2.resize(frames[seg.rep], (48, 32), interpolation=cv2.INTER_AREA).astype(np.int16)
              for seg in segments}

    def dedupe() -> None:
        """Mark states that look like an earlier unique state ("back to frame N")."""
        seen: list[int] = []
        for idx, seg in enumerate(segments):
            seg.same_as = None
            if seg.kind != "state":
                continue
            cur = frames[seg.rep]
            for j in reversed(seen):
                other = segments[j].rep
                if np.abs(thumbs[other] - thumbs[seg.rep]).mean() > 12:
                    continue  # cheap reject
                if not is_new_state(frames[other], cur):
                    seg.same_as = j
                    break
            if seg.same_as is None:
                seen.append(idx)

    # Rapid runs of short, never-repeating states (a video playing inside the page, a long
    # animation, typing) read as noise one by one; collapse them into one motion segment.
    # Short states that *repeat* (a hover toggling, a toast coming back) are kept.
    dedupe()
    merged: list[Segment] = []
    run: list[Segment] = []

    def flush_run():
        n_states = sum(1 for r in run if r.kind == "state")
        if n_states >= s.busy_min_states:
            a, b = run[0].first, run[-1].last
            m = Segment("motion", run[0].start, run[-1].end, a, b, max(run, key=lambda r: r.duration).rep, "motion")
            merged.append(m)
        else:
            merged.extend(run)
        run.clear()

    for seg in segments:
        short_new = seg.kind == "state" and seg.duration < s.busy_short_s and seg.same_as is None
        if short_new or (seg.kind == "motion" and run):
            run.append(seg)
        else:
            flush_run()
            merged.append(seg)
    flush_run()
    segments[:] = merged
    dedupe()

    # A state "same as" the segment right before it means the screen changed so briefly that
    # nothing held (a flicker), then came back: fold it into one state and count the flicker.
    folded: list[Segment] = []
    for seg in segments:
        if folded and seg.same_as is not None and segments[seg.same_as] is folded[-1]:
            keep = folded[-1]
            keep.end, keep.last = seg.end, seg.last
            keep.flickers += 1
            keep.status = "settled" if keep.duration >= s.settle_s else "transient"
            continue
        folded.append(seg)
    segments[:] = folded
    dedupe()

    # Regions vs the previous segment, activity, clicks.
    reps = {seg.rep: frames[seg.rep] for seg in segments}
    prev: Segment | None = None
    for idx, seg in enumerate(segments):
        cur = frames[seg.rep]
        if prev is not None:
            before = frames[prev.rep]
            comps = significant_regions(before, cur, s, ignore)
            boxes = []
            for x, y, w, h, area in sorted(comps, key=lambda c: -c[4])[:6]:
                e_new, e_old = _edge_energy(cur, x, y, w, h), _edge_energy(before, x, y, w, h)
                change = "appeared" if e_new > e_old * 1.3 else "disappeared" if e_old > e_new * 1.3 else "changed"
                boxes.append(scale.box(x, y, w, h, change))
            seg.regions = boxes
            seg.change_frac = min(1.0, sum(c[2] * c[3] for c in comps) / frame_area)
        acts = [a for i in range(seg.first, seg.last + 1) for a in activity_by_sample.get(i, [])]
        if acts:
            x0 = min(a[0] for a in acts); y0 = min(a[1] for a in acts)
            x1 = max(a[0] + a[2] for a in acts); y1 = max(a[1] + a[3] for a in acts)
            seg.activity = [scale.box(x0, y0, x1 - x0, y1 - y0)]
        if prev is not None:
            seg.action = _infer_click(cursor, times[seg.first], s)
        prev = seg

    _score(segments)
    return Analysis(info, s, times, segments, masked, cursor, reps)


def _infer_click(cursor: list[tuple[float, int, int]], t_change: float, s: Settings) -> Action | None:
    """What the pointer did just before the screen changed.

    click: it came to rest (no movement for >= click_dwell_s) and then the screen changed.
    hover: it was still moving when the screen changed (hover effects, tooltips, menus).
    We can't see the mouse button, so both are inferences.
    """
    window = [c for c in cursor if t_change - s.click_window_s - 3.0 <= c[0] < t_change]
    if not window:
        return None
    t_last, x, y = window[-1]
    if t_change - t_last > s.click_window_s:
        return None
    # the pointer is last seen moving at t_last; from then until the change it was still
    rest = t_change - t_last
    kind = "click" if rest >= s.click_dwell_s else "hover"
    return Action(kind, t_change, x, y, rest)


ERROR_WORDS = ("error", "invalid", "failed", "fail", "exception", "denied", "unable", "can't", "cannot",
               "not found", "404", "500", "warning", "try again", "unexpected", "undefined", "null")


def _score(segments: list[Segment]) -> None:
    for i, seg in enumerate(segments):
        score = 1.0
        if i == 0:
            score += 5
        if i == len(segments) - 1:
            score += 1.5
        if seg.status == "transient":
            score += 5  # toasts, error flashes: the frames a reader can't see by scrubbing
        if seg.kind == "motion":
            score -= 0.5
        score += 2 * math.sqrt(seg.change_frac)
        score += min(2.0, math.log1p(seg.duration))
        if seg.action:
            score += 1
        if seg.same_as is not None:
            score -= 10  # no new image needed
        seg.score = score

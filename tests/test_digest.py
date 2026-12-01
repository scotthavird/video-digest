"""End-to-end tests on a synthetic screen recording.

Timeline of the generated video (640x400, 30 fps, 6 s):
  0.0-2.0  screen A; the pointer glides toward the button (1.0-1.6) and rests on it
  2.0-2.4  a toast "Invalid code" appears bottom-right   (transient, 400 ms)
  2.4-4.0  back to screen A
  4.0-6.0  screen B (different page)
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from video_digest.analyze import Settings, analyze
from video_digest.cli import main as cli_main
from video_digest.digest import Options, build
from video_digest.transcript import cues_between, parse_subtitles

W, H, FPS = 640, 400, 30
BUTTON = (420, 170, 160, 44)


def _pointer(img, x, y):
    # a ~9x14 arrow: a system pointer's size on a 640 px wide screen
    pts = np.array([[x, y], [x, y + 13], [x + 3, y + 10], [x + 6, y + 14], [x + 8, y + 13],
                    [x + 5, y + 9], [x + 9, y + 9]], np.int32)
    cv2.fillPoly(img, [pts], (0, 0, 0))
    cv2.polylines(img, [pts], True, (255, 255, 255), 1)


def _screen_a():
    img = np.full((H, W, 3), 245, np.uint8)
    cv2.rectangle(img, (0, 0), (W, 50), (60, 60, 60), -1)
    cv2.putText(img, "Checkout", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(img, "Promo code", (40, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
    x, y, w, h = BUTTON
    cv2.rectangle(img, (x, y), (x + w, y + h), (200, 120, 30), -1)
    cv2.putText(img, "Apply", (x + 40, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def _screen_b():
    img = np.full((H, W, 3), 230, np.uint8)
    cv2.rectangle(img, (0, 0), (W, 50), (40, 90, 40), -1)
    cv2.putText(img, "Order placed", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    for i in range(5):
        cv2.rectangle(img, (40, 80 + i * 60), (600, 120 + i * 60), (180, 180, 180), -1)
    return img


def frame_at(t: float):
    if t >= 4.0:
        img = _screen_b()
        _pointer(img, 300, 300)
        return img
    img = _screen_a()
    if 2.0 <= t < 2.4:
        cv2.rectangle(img, (380, 320), (630, 380), (40, 40, 200), -1)
        cv2.putText(img, "Invalid code", (400, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    # pointer: parked at (100,300), glides to the button 1.0-1.6 s, then rests there
    sx, sy, ex, ey = 100, 300, BUTTON[0] + 60, BUTTON[1] + 20
    k = min(1.0, max(0.0, (t - 1.0) / 0.6))
    _pointer(img, int(sx + (ex - sx) * k), int(sy + (ey - sy) * k))
    return img


@pytest.fixture(scope="module")
def video(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("vid") / "synthetic.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(int(6 * FPS)):
        vw.write(frame_at(i / FPS))
    vw.release()
    return str(path)


def test_states_transient_and_return(video):
    an = analyze(video, Settings(sample_fps=10))
    segs = [s for s in an.segments if s.kind == "state"]
    kinds = [(s.status, s.same_as is not None) for s in segs]
    # A (settled) -> toast (transient) -> back to A -> B (settled)
    assert kinds == [("settled", False), ("transient", False), ("settled", True), ("settled", False)], kinds
    toast = segs[1]
    assert 0.25 <= toast.duration <= 0.55
    assert segs[2].same_as == an.segments.index(segs[0])
    # the toast region is bottom-right and "appeared"
    r = toast.regions[0]
    assert r.change == "appeared" and r.x > W / 2 and r.y > H / 2


def test_click_inferred_before_toast(video):
    an = analyze(video, Settings(sample_fps=10))
    toast = [s for s in an.segments if s.kind == "state"][1]
    assert toast.action is not None and toast.action.kind == "click"
    bx, by, bw, bh = BUTTON
    assert bx - 20 <= toast.action.x <= bx + bw + 20 and by - 20 <= toast.action.y <= by + bh + 20


def test_build_outputs_and_budget(video, tmp_path):
    d = build(video, tmp_path / "out", Options(budget=2, ocr="none"))
    md = (tmp_path / "out" / "digest.md").read_text()
    data = json.loads((tmp_path / "out" / "digest.json").read_text())
    assert "## Timeline" in md and "transient" in md and "back to frame 1" in md
    assert "after click" in md
    with_images = [s for s in data["segments"] if s["image"]]
    assert len(with_images) == 2 and len(d.images) == 2
    for s in with_images:
        assert (tmp_path / "out" / s["image"]).exists()
    # the toast (transient) wins a slot over the plain settled page B
    assert any(s["status"] == "transient" for s in with_images)


def test_cli(video, tmp_path, capsys):
    assert cli_main([video, "-o", str(tmp_path / "cli"), "--ocr", "none", "-q"]) == 0
    assert (tmp_path / "cli" / "digest.md").exists()


def test_parse_vtt_and_align(tmp_path):
    vtt = tmp_path / "t.vtt"
    vtt.write_text("WEBVTT\n\nid-1\n00:00:01.000 --> 00:00:02.500\n<v Alice>Click apply.</v>\n\n"
                   "00:02.400 --> 00:03.000\nIt failed\n")
    cues = parse_subtitles(vtt)
    assert [(c.start, c.end, c.text, c.speaker) for c in cues] == [
        (1.0, 2.5, "Click apply.", "Alice"), (2.4, 3.0, "It failed", None)]
    assert [c.text for c in cues_between(cues, 2.0, 2.4)] == ["Click apply."]


def test_mcp_watch_video(video, tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    monkeypatch.setenv("VIDEO_DIGEST_CACHE", str(tmp_path / "cache"))
    import importlib

    import video_digest.mcp_server as srv
    importlib.reload(srv)
    out = srv.watch_video(video, budget=3)
    assert isinstance(out[0], str) and "## Timeline" in out[0]
    images = [o for o in out if not isinstance(o, str)]
    assert 1 <= len(images) <= 3
    again = srv.watch_video(video, budget=3)  # cached
    assert again[0] == out[0]

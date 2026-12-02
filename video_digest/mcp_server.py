"""MCP server (stdio): lets Claude Code / Cursor "watch" a local video.

    claude mcp add video-digest -- video-digest-mcp

Tools:
  watch_video(path, budget)   digest timeline + key frame images in one reply
  frame_at(path, t)           one full frame at a timestamp, to look closer
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import cv2

from .digest import Options, build
from .video import frame_at as _frame_at, probe

try:  # mcp 2.x
    from mcp.server.mcpserver import Image, MCPServer as _Server
except ImportError:
    try:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP as _Server, Image
    except ImportError as e:  # pragma: no cover
        raise SystemExit("the MCP server needs the mcp extra: pip install 'video-digest-cli[mcp]'") from e

mcp = _Server("video-digest")
CACHE = Path(os.environ.get("VIDEO_DIGEST_CACHE", Path.home() / ".cache" / "video-digest"))


def _out_dir(path: str, budget: int, transcript: str | None) -> Path:
    st = os.stat(path)
    key = f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}|{budget}|{transcript}"
    return CACHE / hashlib.sha1(key.encode()).hexdigest()[:16]


def _image(path: Path, max_width: int) -> Image:
    img = cv2.imread(str(path))
    if img is not None and img.shape[1] > max_width:
        f = max_width / img.shape[1]
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return Image(data=buf.tobytes(), format="jpeg")


@mcp.tool()
def watch_video(path: str, budget: int = 12, transcript: str | None = None, include_images: bool = True) -> list:
    """Watch a local video file (screen recording, bug repro, demo, talk) and return what happened.

    Returns a Markdown timeline of screen states (settled / transient / motion, "same as frame N"),
    inferred clicks with the text under the pointer, what appeared or disappeared, OCR text per
    key frame, and the key frame images themselves (at most `budget`). Transient states (on screen
    under a second: toasts, spinners, error flashes) are often the bug. Processing is local.

    Args:
        path: absolute path to a video file (mp4, mov, webm, mkv...)
        budget: max key frames to return as images (default 12; raise for long or busy videos)
        transcript: optional .vtt/.srt to align speech with the timeline
        include_images: set false to get only the text timeline (cheaper)
    """
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        return [f"No such file: {path}"]
    out = _out_dir(path, budget, transcript)
    if (out / "digest.md").exists():
        md = (out / "digest.md").read_text(encoding="utf-8")
        images = sorted((out / "frames").glob("[0-9][0-9][0-9]_*s.jpg"))
    else:
        d = build(path, out, Options(budget=budget, transcript=transcript, max_width=1024))
        md, images = d.markdown, d.images
    result: list = [md + f"\n(Digest files: {out})\n"]
    if include_images:
        for p in images:
            result.append(f"{p.name}:")
            result.append(_image(p, 1024))
    return result


@mcp.tool()
def frame_at(path: str, t: float, max_width: int = 1568) -> list:
    """Return the full video frame at time `t` (seconds), to look closer at a moment from the timeline."""
    path = os.path.expanduser(path)
    img = _frame_at(probe(path), t)
    if img is None:
        return [f"Could not read a frame at {t}s"]
    if img.shape[1] > max_width:
        f = max_width / img.shape[1]
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return [f"frame at {t:.2f}s", Image(data=buf.tobytes(), format="jpeg")]


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()

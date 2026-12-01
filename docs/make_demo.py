"""Rebuild docs/demo.gif.

Renders the synthetic checkout clip from the tests, runs video-digest on it, and replays the real
output as an asciicast that `agg` (https://github.com/asciinema/agg) turns into a GIF.

    python docs/make_demo.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_digest import FPS, H, W, frame_at  # noqa: E402

CMD = ["checkout-bug.mp4", "--budget", "4", "--print"]


def main() -> None:
    work = Path(tempfile.mkdtemp())
    clip = work / "checkout-bug.mp4"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(int(6 * FPS)):
        vw.write(frame_at(i / FPS))
    vw.release()

    out = subprocess.run([sys.executable, "-m", "video_digest.cli", *CMD, "-q"], cwd=work,
                         capture_output=True, text=True, check=True).stdout
    timeline = out.split("## Key frames")[0].rstrip()

    t = 0.5
    events = [[t, "o", "\x1b[32m$\x1b[0m "]]
    for ch in "video-digest " + " ".join(CMD):
        t += 0.05
        events.append([t, "o", ch])
    t += 1.6
    events.append([t, "o", "\r\n"])
    for line in timeline.splitlines():
        t += 0.2
        events.append([t, "o", line + "\r\n"])
    events.append([t + 5.0, "o", ""])

    cast = work / "demo.cast"
    header = {"version": 2, "width": 128, "height": 20}
    cast.write_text("\n".join(json.dumps(x) for x in [header, *events]) + "\n")
    gif = ROOT / "docs" / "demo.gif"
    subprocess.run(["agg", "--font-size", "16", "--theme", "github-dark", str(cast), str(gif)], check=True)
    print(gif)


if __name__ == "__main__":
    main()

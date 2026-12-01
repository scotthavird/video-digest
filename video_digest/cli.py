"""video-digest CLI: video-digest bug.mp4 -o out/"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analyze import Settings
from .digest import Options, build


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="video-digest",
        description="Turn a video into a digest an LLM can read in one pass "
                    "(Markdown timeline + key frames + JSON). Runs locally.")
    p.add_argument("video")
    p.add_argument("-o", "--out", help="output directory (default: <video>.digest/)")
    p.add_argument("--budget", type=int, default=40, help="max key frames with images (default 40)")
    p.add_argument("--fps", type=float, help="sample rate for change detection (default: 10 ≤2min, 4 ≤10min, else 1)")
    p.add_argument("--width", type=int, help="analysis width in px (default: auto)")
    p.add_argument("--settle", type=float, default=1.0, help="seconds a state must hold to count as settled")
    p.add_argument("--sensitivity", type=float, default=1.0,
                   help="higher = smaller changes count (scales the minimum change area)")
    p.add_argument("--max-width", type=int, default=1280, help="key frame image width")
    p.add_argument("--ocr", choices=["auto", "vision", "tesseract", "none"], default="auto")
    p.add_argument("--transcript", help=".vtt or .srt to align with the timeline")
    p.add_argument("--whisper", metavar="MODEL", help="transcribe locally with faster-whisper (e.g. base)")
    p.add_argument("-q", "--quiet", action="store_true")
    p.add_argument("--print", action="store_true", help="print the Markdown digest to stdout")
    a = p.parse_args(argv)

    settings = Settings(sample_fps=a.fps, analysis_width=a.width, settle_s=a.settle)
    settings.min_region_frac /= max(0.05, a.sensitivity)
    opts = Options(budget=a.budget, max_width=a.max_width, ocr=a.ocr, transcript=a.transcript,
                   whisper=a.whisper, settings=settings)
    out = a.out or str(Path(a.video).with_suffix("")) + ".digest"
    say = (lambda *_: None) if a.quiet else (lambda m: print(f"video-digest: {m}", file=sys.stderr))
    d = build(a.video, out, opts, progress=say)
    if a.print:
        sys.stdout.write(d.markdown)
    else:
        print(d.out_dir / "digest.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

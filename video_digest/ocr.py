"""OCR backends: macOS Vision (if pyobjc-framework-Vision is installed) or the Tesseract CLI.

Each backend returns words with boxes so we can answer both "what text is on this
frame" and "what word was under the pointer".
"""

from __future__ import annotations

import csv
import io
import shutil
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Word:
    text: str
    x: int
    y: int
    w: int
    h: int
    conf: float


class OCR:
    name = "none"

    def words(self, img: np.ndarray) -> list[Word]:
        return []

    def text(self, img: np.ndarray) -> str:
        return lines_from_words(self.words(img))


class TesseractOCR(OCR):
    name = "tesseract"

    def words(self, img: np.ndarray) -> list[Word]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        # small UI text OCRs better upscaled; huge retina frames OCR fine as-is
        if gray.shape[1] < 1200:
            f = min(3.0, 1600 / max(1, gray.shape[1]))
            gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        else:
            f = 1.0
        ok, png = cv2.imencode(".png", gray)
        if not ok:
            return []
        out = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "11", "tsv"],
                             input=png.tobytes(), capture_output=True)
        if out.returncode != 0:
            return []
        words = []
        for row in csv.DictReader(io.StringIO(out.stdout.decode("utf-8", "replace")), delimiter="\t",
                                  quoting=csv.QUOTE_NONE):
            text = (row.get("text") or "").strip()
            try:
                conf = float(row.get("conf") or -1)
            except ValueError:
                continue
            if not text or conf < 55 or not any(ch.isalnum() for ch in text):
                continue
            words.append(Word(text, int(int(row["left"]) / f), int(int(row["top"]) / f),
                              int(int(row["width"]) / f), int(int(row["height"]) / f), conf / 100))
        return words


class VisionOCR(OCR):
    name = "macos-vision"

    def __init__(self):
        import Vision  # noqa: F401  (pyobjc-framework-Vision)
        from Foundation import NSData  # noqa: F401

    def words(self, img: np.ndarray) -> list[Word]:
        import Vision
        from Foundation import NSData

        ok, png = cv2.imencode(".png", img)
        if not ok:
            return []
        data = NSData.dataWithBytes_length_(png.tobytes(), len(png.tobytes()))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(0)  # accurate
        req.setUsesLanguageCorrection_(True)
        ok, _ = handler.performRequests_error_([req], None)
        if not ok:
            return []
        h, w = img.shape[:2]
        words = []
        for obs in req.results() or []:
            cand = obs.topCandidates_(1)
            if not cand:
                continue
            c = cand[0]
            (bx, by), (bw, bh) = obs.boundingBox().origin, obs.boundingBox().size
            # Vision returns whole lines; keep them as one "word" with a line box
            words.append(Word(str(c.string()), int(bx * w), int((1 - by - bh) * h), int(bw * w), int(bh * h),
                              float(c.confidence())))
        return words


def get_ocr(backend: str = "auto") -> OCR:
    if backend == "none":
        return OCR()
    if backend in ("auto", "vision"):
        try:
            return VisionOCR()
        except Exception:
            if backend == "vision":
                raise
    if backend in ("auto", "tesseract") and shutil.which("tesseract"):
        return TesseractOCR()
    if backend == "tesseract":
        raise RuntimeError("tesseract not found on PATH (brew install tesseract / apt install tesseract-ocr)")
    return OCR()


def lines_from_words(words: list[Word]) -> str:
    """Group words into reading-order lines."""
    if not words:
        return ""
    words = sorted(words, key=lambda w: (w.y + w.h / 2, w.x))
    lines: list[list[Word]] = []
    for w in words:
        if lines:
            ref = lines[-1][0]
            if abs((w.y + w.h / 2) - (ref.y + ref.h / 2)) < max(ref.h, w.h) * 0.6:
                lines[-1].append(w)
                continue
        lines.append([w])
    out = []
    for line in lines:
        line.sort(key=lambda w: w.x)
        out.append(" ".join(w.text for w in line))
    return "\n".join(out)


def text_near(words: list[Word], x: int, y: int, radius: int) -> str | None:
    """The word (or line) under or nearest to (x, y), within radius px."""
    best, best_d = None, float(radius)
    for w in words:
        dx = max(w.x - x, 0, x - (w.x + w.w))
        dy = max(w.y - y, 0, y - (w.y + w.h))
        d = (dx * dx + dy * dy) ** 0.5
        if d < best_d:
            best, best_d = w, d
    if best is None:
        return None
    # include neighbours on the same line so "Sign in" isn't just "Sign"
    line = [w for w in words if abs((w.y + w.h / 2) - (best.y + best.h / 2)) < best.h * 0.6
            and abs(w.x - best.x) < radius * 1.5]
    line.sort(key=lambda w: w.x)
    return " ".join(w.text for w in line)[:80]

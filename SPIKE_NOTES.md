# Spike notes: video-digest (2026-11-27)

Started as a spike inside the ContentIndexer monorepo, then moved to this repo.

Ran on six real recordings on an M-series Mac with ffmpeg and macOS Vision OCR. Times are wall
clock: "analysis" is change detection and pointer tracking, "total" adds frame extraction and OCR.

| Recording | Kind | Length | Analysis | Total | What the digest got right | Misses |
|---|---|---|---|---|---|---|
| effects-error.mov (2204×1378) | bug repro | 5.6 s | 0.9 s | 6.0 s | Underline chosen, then "Word By Wo…" clicked, then the "Uncaught runtime errors: durationInFrames must be positive, but got 0" overlay, flagged ⚠ error. A headless Claude Code session (Sonnet), given only `watch_video`, named the WordByWord component as the cause. | Click label is OCR'd from a truncated menu item ("Wor B..."). |
| need-to-dissable-on-hover.mov (774×870) | fast transients | 4.4 s | 0.35 s | 1.2 s | The hover outline toggling: frame 1 and frame 2 alternate 8 times at 200–600 ms. | The pointer is too small/faint at this size to track, so no "while pointer moved" labels. |
| loading-indicator.mov (828×914) | spinner, countdown, modal | 4.5 s | 0.7 s | 2.6 s | Countdown transient (200 ms), the curtain animation as motion, the final "Missed it!" modal. | The 0.5 s at the start is a dropped transition, so the timeline starts at 00:00.5. |
| actions-approve.mov (1398×1006) | UI flow (settings page) | 14.9 s | 1.5 s | 4.7 s | Radio-option changes as settled states with the OCR'd option text. Returning to the first screen shows as "back to frame 1". | — |
| layout-demo.mov (1630×1376) | UI flow with an embedded playing video | 25.5 s | 3.5 s | 14.6 s | 14 segments: the playing-video stretches collapse into motion segments, layout menu clicks are labelled ("Picture in Picture (Bottom Left)", "UNDO"). | The end still has a few 200 ms transients from the playing video (under the 30 s masking floor). |
| Teams meeting recording (1920×1080, with .vtt) | talk / slides | 33.9 min | 10 s | 31 s | 133 segments, about one per slide or demo screen, with OCR'd slide titles ("Intro", "Architecture", …), transcript lines per segment, and the webcam tile masked. | 40 images for 34 min is thin (raise `--budget`); over-budget states show only their change description. |

## Tuning that mattered

- **Thin lines.** A 3×3 morphological open erased 1-px hover outlines, which was the whole bug in the hover clip. Opening with 3×1 and 1×3 kernels instead still removes noise but keeps lines.
- **Min change area 0.06 % of the frame.** At 0.12 % the hover outline was missed. Pointer blobs stay under the threshold at analysis widths ≥ 640 px.
- **Pointer vs hover highlight.** Small blobs are accepted as the pointer only if roughly square and holding both near-black and near-white pixels (arrow plus outline). Without this, dropdown hover highlights were tracked as the pointer and click labels pointed at the wrong item.
- **Click vs hover.** Pointer at rest ≥ 150 ms before the change = click. Still moving = hover. Before this split, every hover effect read as a click.
- **Click label frame.** OCR the last sample of the previous state. Using the middle of the state OCR'd a screen from before a dropdown opened.
- **Busy runs.** Three or more consecutive short (< 0.6 s), never-repeating states collapse into one motion segment. Short states that repeat (hover toggles) are kept. layout-demo went from about 34 to 14 segments.
- **Long videos (> 5 min).** A new state needs ≥ 1 % of the frame to change, and the busy-area mask kicks in at 15 % activity (35 % for 30 s–5 min). The meeting went from 345 to 133 segments without losing slide changes.
- **Activity masking only for videos ≥ 30 s.** In a short bug clip the busy area (a spinner) is the point.
- **OCR.** macOS Vision is about 2× faster than Tesseract on retina frames and much more accurate on small UI text: "Uncaught runtime errors" vs Tesseract's partial garble.

## Open questions / next steps

- Typing produces a chain of small states. Merge consecutive states whose only change grows within the same text box ("typed 'promo2024' in Promo code").
- Scroll detection: estimate vertical shift (phase correlation) and report "scrolled down 800 px" instead of motion.
- Spinner detection in short clips: label motion segments whose change is confined to a small, stationary box as "loading (spinner)".
- Hosted-tier hook: `--upload` to ContentIndexer for CLIP search across a library, speaker-labelled transcripts and sharing.
- Windows/Linux OCR: Tesseract works. Consider RapidOCR (ONNX) as a pip-only option with no system install.

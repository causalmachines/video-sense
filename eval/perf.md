# Performance (Windows 11 laptop, CPU EP, ffmpeg 9.1, single measurement — not the M2 / 8-core x86 median-of-3 the spec asks for)

F6 = 5 min 1080p H.264 (`testsrc2`).

| Stage | Measured | Spec target |
|---|---|---|
| candidates (decode-bound: 9000 frames) | 14.0 s | ≤ 8 s |
| fast embed (300 thumbs, incl. session load) | 4.8 s | ≤ 3 s (embed + segment) |
| segment | < 0.1 s | |
| semantic embed (~100 reps, fp16 ViT-B/16 on CPU) | 6.3 s | ≤ 3 s |
| first full run (wall) | ~29 s | ≤ 15 s |
| cached run, 8 frames (wall, incl. venv re-exec + onnxruntime import) | 6.8 s | ≤ 1 s |

Targets are **not met** on this machine. Spec §Step 20 fallbacks not yet applied: `MAX_CANDS` 400 for short videos,
`-hwaccel auto` (set `VIDEO_SENSE_ACCELERATOR`), int8 static vision model, 2 reps per event.
Already done: lazy ONNX sessions (a cached run loads only the text tower; cut it from 9.4 s to 6.8 s).

# Changelog

## 0.1.0 (unreleased)
- Developer persona: mouse-pointer movement is not treated as an action, near-identical frames are merged, and reports include captions.
- Reports say how many image tokens were saved compared with sending the video unfiltered (1 frame per second, full resolution).
- Router-built pipeline (`pipeline` in the plan: dedup, resize, segment, match) and per-persona installs (`setup.py --install --persona X`).
- Developer persona: OCR picks the smallest frame size that keeps on-screen text (`setup.py --install --ocr`, optional).
- Personas: generic, developer, student, egocentric, surveillance (`--persona` or the plan's `persona`).
- Candidates: 1 fps sampling plus a patch-mean redundancy filter; replaces the scene-cut pass and the sparse keyframe mode for videos over 15 min.
- Question-aware frame selection: event index, two-tier embeddings, 15-intent router, token-budget packing, cache, zoom.
- Local files first (any container ffprobe opens; VFR, rotation, HDR-safe); URLs via yt-dlp.
- Derived from claude-video (MIT): download, transcript, Whisper and config code.
- Models exported with `tools/export_models.py` (checksums in `models.json`): MobileNetV3-S (fp32; int8 failed its 0.98 gate and was slower), SigLIP-B/16 vision fp16, text fp16 (dynamic int8 failed the 0.99 gate at 0.88). Download is ~410 MB. The files are **not yet uploaded** to the `models-v1` release; until then install offline with `setup.py --install --models-from DIR`.
- Verified on Windows with real models + ffmpeg: all fixture acceptance checks (F1–F5, F10) pass. Benchmarks (EgoSchema / NExT-QA) not run; perf targets not met (see `eval/perf.md`).

# video-sense

Ask a question about a video; Claude sees **only the frames the question hinges on**, within a token budget.
A Claude Code skill + Python script. Local files first (screen recordings, phone/camera videos, egocentric captures); URLs via yt-dlp.

> Status: v0.1.0 in development. The pipeline passes its fixture acceptance tests with real models; model files are not yet on the release page and benchmark numbers don't exist yet (see CHANGELOG, `eval/perf.md`).

## Install
```
/plugin marketplace add causalmachines/video-sense
/plugin install video-sense@video-sense
```
First use runs `setup.py --install` (venv with numpy, onnxruntime, tokenizers, Pillow, then the question-aware models). Without models, video-sense fails open to scene-change frames. Offline: `setup.py --install --models-from DIR` (DIR from `tools/export_models.py`).

## How it works
1. Index once (cached): thumbnails sampled at 1 fps → redundancy filter (a frame is dropped if every 16 px patch mean is close to the last kept frame) → fast embeddings → events → semantic embeddings of representatives.
2. Claude writes a plan (intent + visual probes); the fallback router covers a missing/invalid plan.
3. A per-intent strategy picks frames; packing fits them to the token budget (S/M/L tiers); the report lists JPEG paths for Claude to open.

Personas (`--persona` or `"persona"` in the plan): generic, developer (repro steps from screen recordings), student (lecture and meeting notes), egocentric (handheld everyday footage), surveillance (fixed camera). Each changes sampling, budget or selection.

The developer persona can check with OCR that resized frames keep their text: `setup.py --install --ocr`.

Claude builds the pipeline per question (`"pipeline": {"dedup", "resize", "segment", "match"}`), and `setup.py --install --persona X` installs only what a persona needs.

Intents: summary, locate, detail, attribute, count, order, cause, compare, steps, yesno, last_seen, speech, window, followup, multi.

```bash
python3 skills/video-sense/scripts/video_sense.py "~/Movies/demo.mp4" --question "why did the payment fail?" \
  --plan '{"intent":"cause","probes":["red error message in a terminal"]}'
python3 skills/video-sense/scripts/video_sense.py demo.mp4 --zoom 04:12     # dense L-tier frames around a time
```
Exit codes: 0 ok · 2 bad arguments · 3 source not found/download failed · 4 cannot decode · 5 ffmpeg/ffprobe missing.

## Privacy
Local videos are processed entirely on this machine; only the selected frames (and, if you configured cloud Whisper, the audio track) leave it. Outputs are written under `~/.cache/video-sense/`, never next to your video. Secrets live only in `~/.config/video-sense/.env` (mode 0600).

## Notes
- HDR / 10-bit sources are converted to yuv420p for JPEG output; colours may look flat in v0.1.
- URL media is cached under `~/.cache/video-sense/media/<key>/` (deleted after `VIDEO_SENSE_KEEP_MEDIA_DAYS`).
- Tests: `pytest -q -m "not slow"`; ffmpeg-dependent tests are skipped when ffmpeg is absent. Fixtures: `tests/fixtures/make_fixtures.sh`.

## License
MIT (code; portions derived from claude-video). Model licenses: see `NOTICE`.

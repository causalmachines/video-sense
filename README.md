# video-sense

Ask a question about a video; Claude sees **only the frames the question hinges on**, within a token budget.
A Claude Code skill + Python script. Local files first (screen recordings, phone/camera videos, egocentric captures); URLs via yt-dlp.

> Status: v0.1.0 in development. The pipeline passes its fixture acceptance tests with real models. Benchmark numbers don't exist yet (see CHANGELOG, `eval/perf.md`).

## Install
```
/plugin marketplace add causalmachines/video-sense
/plugin install video-sense@video-sense
```
First use runs `setup.py --install`: a private Python environment with pinned packages (see [Dependency versions](#dependency-versions)), then the question-aware models (about 410 MB). Without models, video-sense fails open to scene-change frames. On an NVIDIA GPU, add `--gpu` (CUDA 12); it is used for videos of 5 minutes or more, or when OCR runs. Offline: `setup.py --install --models-from DIR` (DIR from `tools/export_models.py`).

## Settings
Claude Code asks four questions when you install: token budget (small 3,000, medium 6,000, large 12,000), use of the NVIDIA GPU (auto or never), how many days to keep downloaded videos, and whether to install text recognition (OCR). The answers are saved once into `~/.config/video-sense/.env`; they never overwrite a value you changed later.

To change them afterwards run `/video-sense:settings`, or from a terminal `setup.py --set budget=large gpu=never keep_media_days=3`. Changing a value with `/plugin configure` afterwards does not replace a value already saved. Claude still chooses the pipeline for each video; these settings only set the limits it works within.

## How it works
1. Index once (cached): thumbnails sampled at 1 fps → redundancy filter (a frame is dropped if every 16 px patch mean is close to the last kept frame) → fast embeddings → events → semantic embeddings of representatives.
2. Claude writes a plan (intent + visual probes); the fallback router covers a missing/invalid plan.
3. A per-intent strategy picks frames; packing fits them to the token budget (S/M/L tiers); the report lists JPEG paths for Claude to open.

Personas (`--persona` or `"persona"` in the plan): generic, developer (repro steps from screen recordings), student (lecture and meeting notes), egocentric (handheld everyday footage), surveillance (fixed camera). Each changes sampling, budget or selection.

On the first video question of a session, Claude asks which persona to use and offers your last pick first. To change it later, say for example "switch persona to developer", or run `setup.py --set persona=developer`. Claude reminds you of this now and then.

The developer persona can check with OCR that resized frames keep their text: `setup.py --install --ocr`.

Claude builds the pipeline per question (`"pipeline": {"dedup", "resize", "segment", "match"}`), and `setup.py --install --persona X` installs only what a persona needs.

Intents: summary, locate, detail, attribute, count, order, cause, compare, steps, yesno, last_seen, speech, window, followup, multi.

Speech: audio is **not** transcribed. The transcript is read only from captions that already exist (the platform's captions for a URL, a `.srt`/`.vtt` next to the file, or subtitles inside the file). A video without captions has no transcript, and the report says so.

```bash
python3 skills/video-sense/scripts/video_sense.py "~/Movies/demo.mp4" --question "why did the payment fail?" \
  --plan '{"intent":"cause","probes":["red error message in a terminal"]}'
python3 skills/video-sense/scripts/video_sense.py demo.mp4 --zoom 04:12     # dense L-tier frames around a time
```
Exit codes: 0 ok · 2 bad arguments · 3 source not found/download failed · 4 cannot decode · 5 ffmpeg/ffprobe missing.

## What it runs, downloads and sends
**Sends nothing about your video.** video-sense makes no network request that carries your video, its audio, frames, questions or file names. The frames it picks are read by Claude itself, like any file Claude opens in your session.

**Runs on your machine**
- `ffmpeg` and `ffprobe` (must be installed) to decode video and cut frames. `yt-dlp` (must be installed) for URLs.
- Python scripts under `skills/video-sense/scripts/`, started by the skill. The only hook is a session-start check (`hooks/scripts/check-setup.sh`) that prints one line and changes nothing.
- ONNX models (MobileNetV3-Small, SigLIP base) and, optionally, RapidOCR for the developer persona. Hardware video decoding (`-hwaccel auto`) and the NVIDIA GPU are used when configured.

**Downloads, only during setup or when you give a URL**
- Python packages from PyPI into `~/.cache/video-sense/venv`, at the exact versions below. Nothing is installed into your system Python.
- Model files from this repository's GitHub release (`github.com/causalmachines/video-sense/releases/download/models-v1/`, about 410 MB). Each file is checked against a SHA-256 in `models.json` before use.
- For a URL: the page, its captions and the media, fetched by `yt-dlp` from the site you named. Cookies are used only if you pass `--cookies` or `--cookies-from-browser`.

**Stays on disk**
- Frames, indexes and downloaded media are written under `~/.cache/video-sense/`, never next to your video. Downloaded media is deleted after `VIDEO_SENSE_KEEP_MEDIA_DAYS` (7 by default).
- Settings live in `~/.config/video-sense/.env`. video-sense stores no secrets and sends no credentials anywhere.

## Dependency versions
Setup installs these exact versions. The range is what each package is known to work in; setup does not install anything outside the pinned version.

| Package | Installed | Compatible range | Needed for |
| --- | --- | --- | --- |
| numpy | 2.5.5 (2.2.6 on Python 3.10 and 3.11) | 1.26 to 2.x | always |
| onnxruntime | 1.23.2 (1.24.4 on Python 3.14) | 1.18 to 1.x | always (CPU) |
| tokenizers | 0.23.3 | 0.19 to 0.x | always |
| Pillow | 11.3.0 | 10 to 11 | always |
| rapidocr-onnxruntime | 1.4.4 | 1.3 to 1.x, Python below 3.13 | developer persona OCR (`--ocr`) |
| onnxruntime-gpu | same release as onnxruntime, with `[cuda,cudnn]` extras | 1.21 to 1.24 | NVIDIA GPU (`--gpu`), replaces onnxruntime |

Packages that these depend on are not pinned.

The environment is built on the Python you run setup with: 3.10 to 3.14 (up to 3.13 on Intel Macs). Outside that range, setup uses `uv` to fetch Python 3.12, or stops with a message if `uv` is not installed. If that Python is later removed or upgraded, the next `setup.py --install` rebuilds the environment.

## Notes
- HDR / 10-bit sources are converted to yuv420p for JPEG output; colours may look flat in v0.1.
- URL media is cached under `~/.cache/video-sense/media/<key>/` (deleted after `VIDEO_SENSE_KEEP_MEDIA_DAYS`).
- Tests: `pytest -q -m "not slow"`; ffmpeg-dependent tests are skipped when ffmpeg is absent. Fixtures: `tests/fixtures/make_fixtures.sh`.

## License
MIT (code; portions derived from claude-video). Model licenses: see `NOTICE`.

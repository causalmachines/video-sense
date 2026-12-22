---
name: settings
description: Change video-sense preferences: token budget per video, whether to use the NVIDIA GPU, how long downloaded videos are kept, and text recognition (OCR) for screen recordings. Run when the user asks to change or review video-sense settings.
license: MIT
disable-model-invocation: true
allowed-tools: Bash, AskUserQuestion
metadata:
  version: "0.1.0"
---

# /video-sense:settings

Show the current preferences, ask what to change, and save it. Use `python3`; if it is missing or opens a store page (Windows), use `python`.

1. Read the current values: `python3 "${SKILL_DIR}/../video-sense/scripts/setup.py" --json`. The `preferences` object holds `budget`, `gpu` and `keep_media_days` (an empty value means the default: small, auto, 7). `ocr_missing` is only meaningful for the developer persona, so check OCR with `--json --persona developer`.
2. Ask with ONE AskUserQuestion call, one question per preference, each showing the current value:
   - Token budget per video: small (3,000), medium (6,000), large (12,000). Bigger budgets keep more frames and cost more tokens.
   - NVIDIA GPU: auto (long videos and text reading only) or never.
   - Keep downloaded videos: 1, 7 or 30 days.
   - Text recognition (OCR) for screen recordings: install, or leave as it is.
3. Save the answers that changed: `python3 "${SKILL_DIR}/../video-sense/scripts/setup.py" --set budget=<value> gpu=<value> keep_media_days=<days>`. Leave out anything the user did not change.
4. If the user chose OCR and it is missing, say it downloads extra packages, then run `python3 "${SKILL_DIR}/../video-sense/scripts/setup.py" --install --persona developer --ocr`.
5. Reply with the saved values in one short line. Settings live in `~/.config/video-sense/.env` and apply to the next video.

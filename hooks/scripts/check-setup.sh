#!/usr/bin/env bash
# Advisory only: prints at most one line and always exits 0.
set -u
PLUGIN_DIR="${CLAUDE_PLUGIN_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
SETUP_SCRIPT="$PLUGIN_DIR/skills/video-sense/scripts/setup.py"
for interpreter in python3 python; do
  if command -v "$interpreter" >/dev/null 2>&1 && "$interpreter" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
    if "$interpreter" "$SETUP_SCRIPT" --check >/dev/null 2>&1; then
      exit 0
    fi
    echo 'video-sense: setup incomplete — run /video-sense once to finish (about 410 MB download).'
    exit 0
  fi
done
echo 'video-sense: Python 3.10+ is needed. Install it, then run /video-sense once.'
exit 0

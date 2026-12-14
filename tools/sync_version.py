#!/usr/bin/env python3
"""Write VERSION into both plugin.json files, SKILL.md metadata.version and blocks/__init__.py. Fails on a missing field."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(version: str) -> int:
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        print("usage: sync_version.py X.Y.Z", file=sys.stderr)
        return 2
    for rel in (".claude-plugin/plugin.json", ".codex-plugin/plugin.json"):
        p = ROOT / rel
        data = json.loads(p.read_text(encoding="utf-8"))
        if "version" not in data:
            print(f"{rel}: missing version", file=sys.stderr)
            return 1
        data["version"] = version
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    edits = {
        "skills/video-sense/SKILL.md": (r'(metadata:\s*\n\s+version:\s*")[^"]*(")', r"\g<1>%s\g<2>"),
        "skills/video-sense/scripts/blocks/__init__.py": (r'(__version__\s*=\s*")[^"]*(")', r"\g<1>%s\g<2>"),
        "skills/video-sense/scripts/setup.py": (r'(VERSION\s*=\s*")[^"]*(")', r"\g<1>%s\g<2>"),
    }
    for rel, (rx, repl) in edits.items():
        p = ROOT / rel
        if not p.exists():
            print(f"{rel}: missing file", file=sys.stderr)
            return 1
        text = p.read_text(encoding="utf-8")
        new, n = re.subn(rx, repl % version, text, count=1)
        if n != 1:
            print(f"{rel}: missing version field", file=sys.stderr)
            return 1
        p.write_text(new, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else ""))

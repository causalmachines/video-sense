import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_versions_in_sync():
    v = json.loads((ROOT / ".claude-plugin/plugin.json").read_text())["version"]
    assert json.loads((ROOT / ".codex-plugin/plugin.json").read_text())["version"] == v
    assert f'version: "{v}"' in (ROOT / "skills/video-sense/SKILL.md").read_text(encoding="utf-8")
    assert f'__version__ = "{v}"' in (ROOT / "skills/video-sense/scripts/blocks/__init__.py").read_text()


def test_sync_version_is_idempotent():
    v = json.loads((ROOT / ".claude-plugin/plugin.json").read_text())["version"]
    before = {p: p.read_bytes() for p in [ROOT / ".claude-plugin/plugin.json", ROOT / ".codex-plugin/plugin.json",
                                          ROOT / "skills/video-sense/SKILL.md"]}
    assert subprocess.run([sys.executable, str(ROOT / "tools/sync_version.py"), v]).returncode == 0
    assert {p: p.read_bytes() for p in before} == before


def test_skill_frontmatter_and_length():
    text = (ROOT / "skills/video-sense/SKILL.md").read_text(encoding="utf-8")
    assert text.startswith("---\nname: video-sense\n") and len(text.splitlines()) <= 220
    for intent in "summary locate detail attribute count order cause compare steps yesno last_seen speech window followup multi".split():
        assert intent in text


def test_no_magic_parameter_duplicates():
    # every tunable lives in params.py: other blocks import it rather than redefining
    for p in (ROOT / "skills/video-sense/scripts/blocks").glob("*.py"):
        if p.name == "params.py":
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            assert not ln.startswith(("MMR_LAMBDA =", "COVER_RESERVE =", "Z_CONF_HIGH =", "SEG_K_MAD ="))


def test_no_gemini():
    for p in (ROOT / "skills").rglob("*"):
        if p.is_file() and p.suffix in (".py", ".md", ".json"):
            assert "gemini" not in p.read_text(encoding="utf-8").lower(), p

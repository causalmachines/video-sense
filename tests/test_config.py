import config
import pytest


def test_defaults_and_env(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / ".env")
    (tmp_path / ".env").write_text("VIDEO_SENSE_BUDGET=4000\nVIDEO_SENSE_ACCEPTED_MOBILECLIP2_S2=true\n")
    c = config.get_config()
    assert c["budget"] == 4000 and c["model"] == "siglip-b16" and c["accepted"] == {"mobileclip2-s2": True}
    monkeypatch.setenv("VIDEO_SENSE_MODEL", "bogus")
    with pytest.raises(config.ConfigError):
        config.get_config()


def test_no_gemini_left():
    import pathlib
    root = pathlib.Path(config.__file__).parent
    assert not [p for p in root.rglob("*.py") if "gemini" in p.read_text(encoding="utf-8").lower()]

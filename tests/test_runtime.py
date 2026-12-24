import os
import sys

import pytest

import runtime


@pytest.mark.parametrize("minor", range(10, 15))
def test_each_supported_python_gets_one_pin_per_package(minor):
    requirements = pytest.importorskip("packaging.requirements")
    env = {"python_version": f"3.{minor}"}
    for gpu in (False, True):
        reqs = [requirements.Requirement(r) for r in runtime.req_list(gpu=gpu)]
        names = sorted(r.name for r in reqs if r.marker is None or r.marker.evaluate(env))
        assert names == sorted(["numpy", "onnxruntime-gpu" if gpu else "onnxruntime", "tokenizers", "Pillow"])


def fake_venv(tmp_path, monkeypatch, version, home=None):
    venv = tmp_path / "venv"
    monkeypatch.setattr(runtime, "VENV", venv)
    py = runtime.venv_python()
    py.parent.mkdir(parents=True)
    py.write_text("")
    (venv / "pyvenv.cfg").write_text(f"home = {home or tmp_path}\nversion = {version}.1\n")
    return venv


def test_venv_is_unusable_when_its_python_was_removed(tmp_path, monkeypatch):
    fake_venv(tmp_path, monkeypatch, "3.12", home=tmp_path / "gone")
    assert runtime.venv_version() is None


@pytest.fixture
def commands(monkeypatch):
    ran = []
    monkeypatch.setattr(runtime.shutil, "which", lambda name: None)                 # no uv
    monkeypatch.setattr(runtime, "run", lambda cmd: (ran.append([str(c) for c in cmd]),
                                                     runtime.VENV.mkdir(parents=True, exist_ok=True)))
    return ran


def test_install_keeps_a_working_venv(tmp_path, monkeypatch, commands):
    venv = fake_venv(tmp_path, monkeypatch, "3.11")
    (venv / "keep").write_text("")
    runtime.install()
    assert (venv / "keep").exists() and not any("venv" in c[1:3] for c in commands)


def test_install_rebuilds_a_broken_venv_on_the_users_python(tmp_path, monkeypatch, commands):
    venv = fake_venv(tmp_path, monkeypatch, "3.11", home=tmp_path / "gone")
    (venv / "stale").write_text("")
    monkeypatch.setattr(runtime, "supported", lambda v: True)
    runtime.install()
    assert not (venv / "stale").exists()
    assert commands[0] == [sys.executable, "-m", "venv", str(venv)]


def test_install_explains_an_unsupported_python_without_uv(tmp_path, monkeypatch, commands):
    monkeypatch.setattr(runtime, "VENV", tmp_path / "venv")
    monkeypatch.setattr(runtime, "supported", lambda v: False)
    with pytest.raises(SystemExit, match="needs Python"):
        runtime.install()
    assert not commands

"""``python -m pystereo_core --cli``: which models a batch checks for."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

from pystereo_core import __main__ as entry
from pystereo_core import download, sharp_imports


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    Image.new("RGB", (8, 6)).save(tmp_path / "photo.jpg")
    return tmp_path


@pytest.fixture
def pack_checks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stop at the stereo-pack check, recording that it ran."""
    calls: list[str] = []

    def fake_pack_check() -> int:
        calls.append("pack")
        return 7

    monkeypatch.setattr(entry, "_ensure_model_ready_for_cli", fake_pack_check)
    return calls


def _run(monkeypatch: pytest.MonkeyPatch, folder: Path, *extra: str) -> int:
    monkeypatch.setattr(sys, "argv", ["pystereo", "--folder", str(folder), *extra])
    return entry._cli_main()


def test_a_depth_map_method_checks_the_stereo_pack(
    monkeypatch: pytest.MonkeyPatch, folder: Path, pack_checks: list[str],
) -> None:
    assert _run(monkeypatch, folder, "--method", "per_eye_inpaint") == 7
    assert pack_checks == ["pack"]


def test_a_sharp_batch_without_the_sharp_model_stops_without_the_pack(
    monkeypatch: pytest.MonkeyPatch, folder: Path, pack_checks: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sharp_imports, "is_sharp_code_available", lambda: True)
    monkeypatch.setattr(
        download.get_download_manager(), "is_sharp_model_local", lambda: False,
    )

    assert _run(monkeypatch, folder) == 1
    assert pack_checks == []
    assert "SHARP Metal needs the SHARP model" in capsys.readouterr().err

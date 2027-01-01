"""``python -m pystereo_core.stereo``: which method runs when none is named."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from pystereo_core import sharp_imports
from pystereo_core.stereo import cli


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Run the CLI without models, recording the method and settings it used."""
    seen: dict[str, Any] = {}

    class FakePipeline:
        def __init__(self, settings: Any) -> None:
            seen["settings"] = settings

    def fake_run(pipeline: Any, rgb: Image.Image, args: Any) -> Image.Image:
        seen["method"] = args.method
        return Image.new("RGB", (rgb.width * 2, rgb.height))

    monkeypatch.setattr(cli, "StereoPipeline", FakePipeline)
    monkeypatch.setattr(cli, "_run_synthesis", fake_run)
    return seen


@pytest.fixture
def photo(tmp_path: Path) -> Path:
    path = tmp_path / "photo.png"
    Image.new("RGB", (8, 6), (120, 90, 60)).save(path)
    return path


def _main(photo: Path, *extra: str) -> int:
    return cli.main(["--input", str(photo), "--output", str(photo.with_name("sbs.png")), *extra])


@pytest.mark.parametrize(("has_sharp", "want"), [(True, "sharp_metal"), (False, "per_eye_inpaint")])
def test_without_a_method_it_uses_the_default(
    ran: dict[str, Any], photo: Path, monkeypatch: pytest.MonkeyPatch,
    has_sharp: bool, want: str,
) -> None:
    monkeypatch.setattr(sharp_imports, "is_sharp_code_available", lambda: has_sharp)

    assert _main(photo) == 0
    assert ran["method"] == want
    assert ran["settings"].stereo_method == want


def test_a_depth_map_without_a_method_uses_a_depth_map_method(
    ran: dict[str, Any], photo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sharp_imports, "is_sharp_code_available", lambda: True)
    depth = photo.with_name("depth.png")
    Image.new("L", (8, 6), 128).save(depth)

    assert _main(photo, "--depth", str(depth)) == 0
    assert ran["method"] == "per_eye_inpaint"


def test_a_named_method_is_kept(ran: dict[str, Any], photo: Path) -> None:
    assert _main(photo, "--method", "clean_fill") == 0
    assert ran["method"] == "clean_fill"
    assert ran["settings"].stereo_method == "clean_fill"

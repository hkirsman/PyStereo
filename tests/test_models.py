"""Real models through ``POST /transform``.

Every test here loads real weights and skips, naming them, when they are not
downloaded (or, with the weights there, when the packages that run them are
not installed): nothing is fetched from the network. Download them from the web
UI (``python app.py``), see the README's "Model tests". The SHARP cache stays
in a temporary folder (the ``web`` fixture), so the real ``.sharp_cache/``
is neither read nor filled.

``python -m pytest -m "not model"`` leaves these out.
"""

from __future__ import annotations

import importlib
import importlib.util
import io
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from pystereo_core.download import (
    DEPTH_MODEL_SPECS,
    SHARP_SPEC,
    STEREO_PACK,
    ArtifactSpec,
    _artifact_is_local,
)
from pystereo_core.sharp_imports import (
    ML_SHARP_SRC,
    ensure_sharp_imports,
    is_sharp_code_available,
)

pytestmark = pytest.mark.model

PHOTO_SIZE = (512, 384)

# What the depth model and the rest of the stereo pack import.
DEPTH_PACKAGES = ("transformers",)
PACK_PACKAGES = (*DEPTH_PACKAGES, "kornia", "timm", "einops", "simple_lama_inpainting")


def _require_weights(*specs: ArtifactSpec) -> None:
    missing = [spec.name for spec in specs if not _artifact_is_local(spec)]
    if missing:
        pytest.skip(
            f"weights not downloaded: {', '.join(missing)}."
            " Download them in the web UI (python app.py).",
        )


def _require_packages(*names: str) -> None:
    missing = [name for name in names if importlib.util.find_spec(name) is None]
    if missing:
        pytest.skip(
            f"packages not installed: {', '.join(missing)}."
            " Run: pip install -r requirements-dev.txt",
        )


def _require_sharp() -> None:
    _require_weights(SHARP_SPEC)
    if not is_sharp_code_available():
        pytest.skip(
            f"ml-sharp is not at {ML_SHARP_SRC}."
            " Run: git submodule update --init ml-sharp",
        )
    try:
        ensure_sharp_imports()
        # The package imports without its dependencies; the model does not.
        importlib.import_module("sharp.models")
    except ImportError as exc:
        pytest.skip(
            f"ml-sharp cannot be imported ({exc})."
            " Run: pip install -r requirements-dev.txt",
        )


def _photo() -> bytes:
    """A small made-up scene: a textured box and ball in front of a wall
    and floor, so there is something near and something far."""
    width, height = PHOTO_SIZE
    rng = np.random.default_rng(20)
    rows = np.linspace(0.0, 1.0, height)[:, None, None]
    sky = np.array([170, 190, 215]) * (1 - rows) + np.array([120, 110, 100]) * rows
    pixels = np.broadcast_to(sky, (height, width, 3)).copy()
    pixels += rng.normal(0, 6, pixels.shape)
    img = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))

    draw = ImageDraw.Draw(img)
    horizon = height * 3 // 5
    for x in range(-width, 2 * width, 48):
        # Floor lines meeting at the horizon, for perspective.
        draw.line([(width // 2, horizon), (x, height)], fill=(80, 70, 60), width=2)
    draw.line([(0, horizon), (width, horizon)], fill=(60, 55, 50), width=3)
    draw.rectangle([60, 150, 230, 340], fill=(180, 60, 40), outline=(40, 20, 10), width=4)
    for y in range(160, 340, 20):
        draw.line([(64, y), (226, y)], fill=(150, 45, 30), width=2)
    draw.ellipse([300, 200, 450, 350], fill=(50, 120, 200), outline=(20, 40, 80), width=4)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _transform(client: Any, **fields: str) -> Any:
    data: dict[str, Any] = dict(fields)
    data["file"] = (io.BytesIO(_photo()), "scene.jpg")
    return client.post("/transform", data=data, content_type="multipart/form-data")


def _assert_stereo_pair(answer: Any) -> None:
    assert answer.status_code == 200, answer.get_data(as_text=True)
    assert answer.mimetype == "image/jpeg"
    sbs = np.asarray(Image.open(io.BytesIO(answer.get_data())).convert("L"), dtype=np.float32)
    height, width = sbs.shape
    assert width % 2 == 0
    eye_width = width // 2
    photo_w, photo_h = PHOTO_SIZE
    # Each eye keeps the photo's shape, whatever size the method renders at.
    assert eye_width / height == pytest.approx(photo_w / photo_h, rel=0.02)
    left, right = sbs[:, :eye_width], sbs[:, eye_width:]
    difference = float(np.abs(left - right).mean())
    # The eyes see the scene from two places: not the same picture, but
    # still the same scene.
    assert difference > 0.5, "the two eyes are the same picture"
    assert difference < 40, "the two eyes do not show the same scene"


@pytest.mark.parametrize("size", list(DEPTH_MODEL_SPECS))
def test_each_depth_model_size_makes_a_depth_map(
    service_on: ModuleType, client: Any, size: str,
) -> None:
    _require_weights(DEPTH_MODEL_SPECS[size])
    _require_packages(*DEPTH_PACKAGES)

    answer = _transform(client, output="depth", depth_model=size)

    assert answer.status_code == 200, answer.get_data(as_text=True)
    assert answer.mimetype == "image/png"
    depth = Image.open(io.BytesIO(answer.get_data()))
    assert depth.mode == "L"
    assert depth.size == PHOTO_SIZE
    values = np.asarray(depth, dtype=np.float32)
    # Near and far are told apart: the map is not one flat grey.
    assert values.max() - values.min() > 64


def test_a_depth_map_method_makes_a_stereo_pair(
    service_on: ModuleType, client: Any,
) -> None:
    # The whole pack, AOT-GAN too, though this method fills with LaMa:
    # /transform refuses a depth-map method until the pack is complete.
    _require_weights(*STEREO_PACK)
    _require_packages(*PACK_PACKAGES)

    answer = _transform(client, method="per_eye_inpaint")

    _assert_stereo_pair(answer)
    assert answer.headers["X-Result-Cached"] == "0"


def test_sharp_makes_a_stereo_pair_and_caches_the_prediction(
    service_on: ModuleType, client: Any,
) -> None:
    _require_sharp()

    first = _transform(client, method="sharp_alpha_full")
    _assert_stereo_pair(first)
    assert first.headers["X-Result-Cached"] == "0"

    again = _transform(client, method="sharp_alpha_full")
    _assert_stereo_pair(again)
    assert again.headers["X-Result-Cached"] == "1"

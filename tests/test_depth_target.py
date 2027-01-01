"""``depth_target`` on ``POST /transform``: the caller asks for the spread from
the nearest subject to the far background, as a share of one eye's width, and
each method sets its depth to match instead of using one fixed amount."""

from __future__ import annotations

import io
import math
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from pystereo_core.stereo.notes import (
    baseline_for_depth_target,
    depth_range,
)
from pystereo_core.stereo.warp import target_max_disparity

ERROR = "depth_target must be a share of one eye's width from 0.001 to 0.1."


class FakePipeline:
    """Stands in for the stereo pipeline, recording the per-request overrides."""

    def __init__(self) -> None:
        self.settings = SimpleNamespace(stereo_method="sharp_splat_full")
        self.overrides: list[dict[str, Any]] = []

    def derive(self, **overrides: Any) -> FakePipeline:
        self.overrides.append(overrides)
        return self

    def synthesize_with_depth_estimator(
        self, image: Image.Image, depth_estimator: Any, *,
        method: Any = None, intermediates: dict[str, Any] | None = None,
    ) -> Image.Image:
        width, height = image.size
        return Image.new("RGB", (width * 2, height), (10, 20, 30))


@pytest.fixture
def pipeline(
    service_on: ModuleType, monkeypatch: pytest.MonkeyPatch, sharp_weights: None,
) -> FakePipeline:
    fake = FakePipeline()
    monkeypatch.setattr(service_on, "_get_pipeline", lambda: fake)
    monkeypatch.setattr(service_on, "_get_depth_estimator", lambda **kw: None)
    return fake


def _transform(client: Any, **fields: str) -> Any:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (120, 90, 60)).save(buf, format="JPEG")
    buf.seek(0)
    data: dict[str, Any] = dict(fields)
    data["file"] = (buf, "photo.jpg")
    return client.post("/transform", data=data, content_type="multipart/form-data")


# -- /transform ---------------------------------------------------------------


@pytest.mark.parametrize(
    "value", ["", "  ", "0", "0.0009", "0.1001", "0.5", "-0.01", "abc", "1,5", "nan", "inf"],
)
def test_a_value_out_of_range_or_unparseable_answers_400(
    pipeline: FakePipeline, client: Any, value: str,
) -> None:
    answer = _transform(client, depth_target=value)

    assert answer.status_code == 400
    assert answer.get_json() == {"error": ERROR}
    assert pipeline.overrides == []


@pytest.mark.parametrize(("value", "expected"), [("0.001", 0.001), (" 0.03 ", 0.03), ("0.1", 0.1)])
def test_a_valid_value_reaches_the_pipeline(
    pipeline: FakePipeline, client: Any, value: str, expected: float,
) -> None:
    answer = _transform(client, depth_target=value)

    assert answer.status_code == 200, answer.get_data(as_text=True)
    assert pipeline.overrides == [{"depth_target": expected}]


def test_without_the_field_nothing_changes(pipeline: FakePipeline, client: Any) -> None:
    answer = _transform(client)

    assert answer.status_code == 200, answer.get_data(as_text=True)
    assert pipeline.overrides == []


def test_unknown_fields_are_ignored(pipeline: FakePipeline, client: Any) -> None:
    answer = _transform(client, depth_targett="0.03", colour="blue")

    assert answer.status_code == 200, answer.get_data(as_text=True)
    assert pipeline.overrides == []


def test_the_web_ui_refuses_a_bad_value_too(service_on: ModuleType, client: Any) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48)).save(buf, format="JPEG")
    buf.seek(0)
    answer = client.post(
        "/api/generate",
        data={"file": (buf, "photo.jpg"), "depth_target": "0.2"},
        content_type="multipart/form-data",
    )

    assert answer.status_code == 400
    assert answer.get_json() == {"error": ERROR}


# -- choosing the baseline ------------------------------------------------------


def _two_planes(h: int = 64, w: int = 96, near: float = 1.0, far: float = 4.0) -> np.ndarray:
    depth = np.full((h, w), far, np.float32)
    depth[16:48, 24:72] = near
    return depth


def test_the_depth_range_is_the_nearest_subject_and_the_background() -> None:
    # 32 x 32 cells of 8 px: one cell is about 0.1% of them.
    depth = _two_planes(h=256, w=256)
    depth[100:140, 100:140] = 1.0
    depth[0, 0] = 0.05  # one stray splat right in front of the camera
    depth[5:9, 5:9] = np.nan  # a hole

    assert depth_range(depth) == pytest.approx((1.0, 4.0))


def test_a_small_object_close_to_the_camera_counts_as_the_nearest() -> None:
    # A railing along the bottom: 16 of 1024 cells, about 1.6%.
    depth = _two_planes(h=256, w=256)
    depth[248:256, 0:128] = 0.3

    near, far = depth_range(depth)

    assert near == pytest.approx(0.3)
    assert far == pytest.approx(4.0)


@pytest.mark.parametrize("target", [0.005, 0.015, 0.03, 0.1])
def test_the_chosen_baseline_gives_the_requested_spread(target: float) -> None:
    f_px, width = 80.0, 96
    choice = baseline_for_depth_target(_two_planes(), f_px, width, target, 0.063)

    spread = f_px * choice.baseline_m * (1 / 1.0 - 1 / 4.0)
    assert choice.fitted
    assert spread == pytest.approx(target * width, abs=1.0)
    assert choice.spread_px == pytest.approx(spread)


def test_a_flat_photo_keeps_the_default_baseline() -> None:
    choice = baseline_for_depth_target(
        np.full((64, 96), 3.0, np.float32), 80.0, 96, 0.03, 0.063,
    )

    assert not choice.fitted
    assert choice.baseline_m == 0.063


def test_an_empty_depth_buffer_keeps_the_default_baseline() -> None:
    choice = baseline_for_depth_target(
        np.full((64, 96), np.nan, np.float32), 80.0, 96, 0.03, 0.063,
    )

    assert not choice.fitted
    assert choice.baseline_m == 0.063
    assert math.isnan(choice.near_z)


def test_a_distant_scene_gets_a_baseline_wider_than_half_a_metre() -> None:
    f_px, width, target = 80.0, 96, 0.05
    choice = baseline_for_depth_target(
        _two_planes(near=500.0, far=520.0), f_px, width, target, 0.063,
    )

    spread = f_px * choice.baseline_m * (1 / 500.0 - 1 / 520.0)
    assert choice.fitted
    assert choice.baseline_m > 0.5
    assert spread == pytest.approx(target * width, abs=1.0)


# -- the SHARP renderer, on a fake prediction ----------------------------------


def _fake_prediction(path: Path, *, w: int = 96, h: int = 64, f_px: float = 80.0) -> Path:
    """A SHARP-like scene: a background plane at 4 m and a subject at 1 m.

    One small opaque Gaussian per pixel of each plane, wide enough that both
    eyes still see background at the edges.
    """
    cx, cy = (w - 1) / 2, (h - 1) / 2
    parts = []
    for z, (u0, u1, v0, v1) in [
        (4.0, (-20, w + 20, -4, h + 4)),
        (1.0, (24, 72, 16, 48)),
    ]:
        uu, vv = np.meshgrid(np.arange(u0, u1, 0.5), np.arange(v0, v1, 0.5))
        means = np.stack(
            [(uu - cx) * z / f_px, (vv - cy) * z / f_px, np.full_like(uu, z)], -1,
        ).reshape(-1, 3)
        parts.append((means, z / f_px * 0.4))
    means = np.concatenate([m for m, _ in parts]).astype(np.float32)
    scales = np.concatenate(
        [np.full((len(m), 3), s, np.float32) for m, s in parts],
    )
    n = len(means)
    quats = np.zeros((n, 4), np.float32)
    quats[:, 0] = 1.0
    np.savez(
        path, means=means, scales=scales,
        colors=np.full((n, 3), 0.5, np.float32),
        opacities=np.full(n, 0.99, np.float32), quats=quats,
        f_px=np.float32(f_px), width=np.int32(w), height=np.int32(h),
    )
    return path


def test_the_splat_renderer_uses_the_default_baseline_without_a_target(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    from pystereo_core.stereo.splat_render import render_stereo

    npz = _fake_prediction(tmp_path / "scene.npz")
    result = render_stereo(str(npz), baseline_m=0.063, converge_m=None, subject_mask=None)

    assert result["notes"]["baseline_m"] == 0.063
    assert "depth_target" not in result["notes"]


def test_the_splat_renderer_hits_the_requested_spread(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from pystereo_core.stereo.splat_render import render_stereo

    w, f_px, target = 96, 80.0, 0.05
    npz = _fake_prediction(tmp_path / "scene.npz", w=w, f_px=f_px)
    result = render_stereo(
        str(npz), baseline_m=0.063, converge_m=None, subject_mask=None,
        depth_target=target,
    )

    notes = result["notes"]
    assert notes["near_z"] == pytest.approx(1.0, rel=0.02)
    assert notes["far_z"] == pytest.approx(4.0, rel=0.02)
    # Against the scene's true depths, not the measured ones.
    spread = f_px * notes["baseline_m"] * (1 / 1.0 - 1 / 4.0)
    assert spread == pytest.approx(target * w, abs=1.0)


# -- depth-map methods ----------------------------------------------------------


@pytest.mark.parametrize("target", [0.01, 0.03, 0.1])
def test_depth_map_methods_spread_near_to_far_over_the_target(target: float) -> None:
    width = 400
    depth = np.full((50, width), 0.2, np.float32)
    depth[:, width // 2:] = 0.8

    max_disp = target_max_disparity(depth, width, target)

    # Each eye shifts by depth * max_disp / 2 in opposite directions.
    assert max_disp * (0.8 - 0.2) == pytest.approx(target * width)


def test_a_small_near_object_sets_the_depth_map_spread() -> None:
    width, target = 400, 0.03
    depth = np.full((256, width), 0.2, np.float32)
    depth[:, width // 2:] = 0.6
    depth[248:256, 0:96] = 0.9  # a railing: 12 of 1600 cells, under 1%

    max_disp = target_max_disparity(depth, width, target)

    assert max_disp * (0.9 - 0.2) == pytest.approx(target * width)


def test_a_flat_depth_map_is_not_stretched_without_limit() -> None:
    depth = np.full((50, 400), 0.5, np.float32)

    assert math.isfinite(target_max_disparity(depth, 400, 0.03))


def test_a_sharp_method_hands_the_target_to_its_renderer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    from pystereo_core.stereo import sharp_predict, splat_render
    from pystereo_core.stereo.config import StereoSettings
    from pystereo_core.stereo.methods.sharp_splat import SharpSplatMethod

    npz = _fake_prediction(tmp_path / "scene.npz")
    monkeypatch.setattr(sharp_predict, "predict_gaussians", lambda *a, **kw: npz)
    seen: dict[str, Any] = {}
    real = splat_render.render_stereo

    def spy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(splat_render, "render_stereo", spy)
    settings = StereoSettings(stereo_method="sharp_splat", depth_target=0.02)

    left, right = SharpSplatMethod().synthesize(Image.new("RGB", (96, 64)), None, settings)

    assert seen["depth_target"] == 0.02
    assert left.shape == right.shape == (64, 96, 3)

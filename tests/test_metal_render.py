"""The ``metal`` splat render mode: metal-gauss when it is there, the taichi
renderer when it is not. Tests marked for metal-gauss skip without it
(off Apple Silicon, as in CI); the rest use a stand-in module."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pystereo_core.stereo import metal_render  # noqa: E402
from pystereo_core.stereo.methods.sharp_splat import (  # noqa: E402
    SharpMetalMethod,
    render_backend,
)
from pystereo_core.stereo import taichi_full  # noqa: E402
from pystereo_core.stereo.notes import depth_to_01, disparity_px  # noqa: E402
from pystereo_core.stereo.splat_render import SharpScene, render_stereo  # noqa: E402
from test_depth_target import _fake_prediction  # noqa: E402

needs_metal = pytest.mark.skipif(
    not metal_render.is_metal_available(),
    reason="needs metal-gauss >= 0.4 on Apple Silicon",
)


@pytest.fixture
def metal_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a test change whether metal-gauss counts as available."""
    monkeypatch.setattr(metal_render, "_checked", metal_render._checked)
    monkeypatch.setattr(metal_render, "_available", metal_render._available)


def _set_available(monkeypatch: pytest.MonkeyPatch, available: bool) -> None:
    monkeypatch.setattr(metal_render, "_checked", True)
    monkeypatch.setattr(metal_render, "_available", available)


@pytest.fixture
def scene(tmp_path: Path) -> SharpScene:
    return SharpScene(str(_fake_prediction(tmp_path / "scene.npz")))


def test_the_sharp_metal_method_renders_with_metal() -> None:
    assert SharpMetalMethod.name == "sharp_metal"
    assert not SharpMetalMethod.needs_depth
    assert SharpMetalMethod._render_mode == "metal"


@pytest.mark.parametrize("available", [True, False])
def test_the_method_list_says_whether_metal_can_render(
    client: Any, metal_state: None, monkeypatch: pytest.MonkeyPatch,
    available: bool,
) -> None:
    _set_available(monkeypatch, available)

    data = client.get("/api/stereo-methods").get_json()

    assert data["metal_render_available"] is available
    assert SharpMetalMethod.uses_metal
    for m in data["methods"]:
        assert m["uses_metal"] is (m["name"] == "sharp_metal")


def test_without_metal_gauss_it_falls_back_to_the_taichi_renderer(
    scene: SharpScene, metal_state: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_available(monkeypatch, False)

    rgb, depth, holes = scene.render(0.0, 0.0, mode="metal")
    want_rgb, want_depth, want_holes = scene.render(0.0, 0.0, mode="alpha_taichi")

    np.testing.assert_allclose(rgb, want_rgb)
    np.testing.assert_allclose(depth, want_depth)
    np.testing.assert_array_equal(holes, want_holes)
    assert render_backend("metal") in ("taichi", "torch")


def test_a_failed_kernel_build_falls_back_and_stops_trying(
    scene: SharpScene, metal_state: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_available(monkeypatch, True)
    calls: list[int] = []

    def broken(*args: Any) -> None:
        calls.append(1)
        raise RuntimeError("kernel build failed")

    monkeypatch.setattr(metal_render, "composite_metal", broken)

    rgb, _, _ = scene.render(0.0, 0.0, mode="metal")
    scene.render(0.0, 0.0, mode="metal")

    assert calls == [1]
    assert not metal_render.is_metal_available()
    np.testing.assert_allclose(rgb, scene.render(0.0, 0.0, mode="alpha_taichi")[0])


def _stand_in_metal_gauss(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Put a stand-in ``metal_gauss.api.render`` in place; returns its call log.

    It paints every pixel in the first splat's colour at half coverage, and
    leaves the top-left pixel empty.
    """
    seen: list[dict[str, Any]] = []

    def fake_render(means: Any, quats: Any, scales: Any, opac: Any, sh: Any,
                    K: Any, viewmat: Any, W: int, H: int, **kw: Any) -> Any:
        seen.append({"K": K.clone(), "viewmat": viewmat.clone(), **kw})
        colors = kw["colors"]
        alpha = torch.full((H, W, 1), 0.5)
        alpha[0, 0] = 0.0  # one pixel nothing reached
        rgb = colors[0].cpu().expand(H, W, 3) * alpha
        return rgb, alpha, {}

    api = types.ModuleType("metal_gauss.api")
    api.render = fake_render  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "metal_gauss", types.ModuleType("metal_gauss"))
    monkeypatch.setitem(sys.modules, "metal_gauss.api", api)
    return seen


def test_the_camera_and_depth_handed_to_metal_gauss(
    scene: SharpScene, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _stand_in_metal_gauss(monkeypatch)

    rgb, depth, holes = metal_render.composite_metal(scene, eye_x=-0.03, cx_shift=-4.0)

    color_pass, depth_pass = seen
    W, H = scene.width, scene.height
    assert color_pass["K"][0, 2] == pytest.approx((W - 1) / 2 - 4.0)
    assert color_pass["K"][0, 0] == pytest.approx(scene.f_px)
    assert color_pass["viewmat"][0, 3] == pytest.approx(0.03)
    assert color_pass["near"] == metal_render.NEAR_M
    assert color_pass["far"] > float(scene.means[:, 2].max())
    # Depth is the distance-coloured pass divided by alpha.
    assert depth[1, 1] == pytest.approx(float(scene.means[0, 2]))
    assert np.isnan(depth[0, 0])
    assert holes[0, 0] == 255 and holes[1, 1] == 0
    # Colour is divided by coverage too, like the other compositors.
    assert rgb[1, 1] == pytest.approx(scene.colors[0].cpu().numpy().tolist())


def test_without_depth_metal_gauss_draws_the_colour_pass_only(
    scene: SharpScene, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _stand_in_metal_gauss(monkeypatch)
    want_rgb, _, want_holes = metal_render.composite_metal(scene, -0.03, -4.0)
    seen.clear()

    rgb, depth, holes = metal_render.composite_metal(
        scene, -0.03, -4.0, want_depth=False,
    )

    assert len(seen) == 1
    assert depth is None
    np.testing.assert_array_equal(rgb, want_rgb)
    np.testing.assert_array_equal(holes, want_holes)


@pytest.mark.parametrize(("with_photo", "draws"), [(False, 4), (True, 6)])
def test_the_stereo_pair_draws_eye_depth_only_for_detail_transfer(
    tmp_path: Path, metal_state: None, monkeypatch: pytest.MonkeyPatch,
    with_photo: bool, draws: int,
) -> None:
    _set_available(monkeypatch, True)
    seen = _stand_in_metal_gauss(monkeypatch)
    npz = _fake_prediction(tmp_path / "scene.npz")
    scene = SharpScene(str(npz))
    photo = np.full((scene.height, scene.width, 3), 128, np.uint8) if with_photo else None

    result = render_stereo(
        str(npz), baseline_m=0.063, converge_m=None, subject_mask=None,
        photo=photo, mode="metal",
    )

    # Colour and depth for the centre; colour for each eye, plus depth when
    # detail transfer needs it.
    assert len(seen) == draws
    assert result["depth01"].shape == (scene.height, scene.width)


@needs_metal
def test_metal_gauss_draws_the_scene_without_holes(scene: SharpScene) -> None:
    rgb, depth, holes = scene.render(0.0, 0.0, mode="metal")

    assert (holes == 0).mean() > 0.99
    # The subject at 1 m in the middle, the background at 4 m at the edge.
    h, w = depth.shape
    assert depth[h // 2, w // 2] == pytest.approx(1.0, rel=0.02)
    assert depth[2, 2] == pytest.approx(4.0, rel=0.02)
    assert np.isfinite(rgb).all()


@needs_metal
def test_metal_gauss_hits_the_requested_spread(tmp_path: Path) -> None:
    w, f_px, target = 96, 80.0, 0.05
    npz = _fake_prediction(tmp_path / "scene.npz", w=w, f_px=f_px)

    result = render_stereo(
        str(npz), baseline_m=0.063, converge_m=None, subject_mask=None,
        mode="metal", depth_target=target,
    )

    notes = result["notes"]
    assert notes["near_z"] == pytest.approx(1.0, rel=0.02)
    assert notes["far_z"] == pytest.approx(4.0, rel=0.02)
    spread = f_px * notes["baseline_m"] * (1 / 1.0 - 1 / 4.0)
    assert spread == pytest.approx(target * w, abs=1.0)


@pytest.mark.parametrize("renderer", ["splat", "taichi_full"])
def test_the_preview_and_notes_come_from_the_centre_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, renderer: str,
) -> None:
    npz = _fake_prediction(tmp_path / "scene.npz")
    scene = SharpScene(str(npz))
    h, w = scene.height, scene.width
    # Centre 1-4 m left to right, eyes 9-6 m: neither the normalised
    # preview nor the percentiles of one match the other's.
    centre = np.tile(np.linspace(1.0, 4.0, w, dtype=np.float32), (h, 1))
    eyes = centre[:, ::-1] + 5.0

    def fake_render(self: Any, eye_x: float, cx_shift: float,
                    mode: Any = None, **kw: Any) -> Any:
        depth = centre if eye_x == 0.0 else eyes
        return np.zeros((h, w, 3), np.float32), depth, np.zeros((h, w), np.uint8)

    if renderer == "splat":
        monkeypatch.setattr(SharpScene, "render", fake_render)
        result = render_stereo(str(npz), 0.063, 2.0, None)
    else:
        monkeypatch.setattr(taichi_full.TaichiScene, "render", fake_render)
        result = taichi_full.render_stereo_taichi(str(npz), 0.063, 2.0, None)

    np.testing.assert_array_equal(result["depth01"], depth_to_01(centre))
    notes = result["notes"]
    f = scene.f_px
    near, far = np.percentile(centre, 1), np.percentile(centre, 99)
    assert notes["disp_px_near"] == disparity_px(f, 0.063, float(near), 2.0)
    assert notes["disp_px_far"] == disparity_px(f, 0.063, float(far), 2.0)

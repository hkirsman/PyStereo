"""SHARP splat rendering with metal-gauss on Apple Silicon.

metal-gauss (MIT, https://github.com/nandometzger/metal-gauss) is a standard
3D Gaussian splatting rasteriser written as Metal kernels for PyTorch MPS:
tile binning, the full EWA footprint of every splat (no radius cap, unlike
``splat_render.R_MAX``) and sorted front-to-back alpha compositing. It
compiles its kernels on first use, which needs ``ninja`` and Apple's
command line tools.

Optional: :func:`is_metal_available` is False off Apple Silicon, without the
package, or with a version older than ``MIN_VERSION`` (0.2.x aborts the
process under newer PyTorch). Callers then fall back to another renderer.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pystereo_core.stereo.splat_render import SharpScene

logger = logging.getLogger(__name__)

MIN_VERSION = (0, 4, 0)
#: Nearest camera distance drawn, as ``SharpScene.project`` culls.
NEAR_M = 0.05
#: Accumulated alpha below which a pixel counts as a hole.
HOLE_ALPHA = 0.01

_lock = threading.Lock()
_checked = False
_available = False


def _version_ok() -> bool:
    from importlib.metadata import PackageNotFoundError, version

    try:
        raw = version("metal-gauss")
    except PackageNotFoundError:
        return False
    parts: list[int] = []
    for piece in raw.split(".")[:3]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts) >= MIN_VERSION


def is_metal_available() -> bool:
    """True on Apple Silicon with metal-gauss >= ``MIN_VERSION`` importable.

    Does not compile the kernels: a failure there shows up in the first
    render, which :func:`mark_unavailable` then records.
    """
    global _checked, _available
    if _checked:
        return _available
    with _lock:
        if _checked:
            return _available
        ok = False
        try:
            import torch

            if torch.backends.mps.is_available() and _version_ok():
                import metal_gauss.api  # noqa: F401

                ok = True
        except Exception as exc:  # noqa: BLE001 - optional backend
            logger.info("metal-gauss unavailable: %s", exc)
        _available = ok
        _checked = True
        return ok


def mark_unavailable(reason: str) -> None:
    """Stop using metal-gauss for this process, e.g. after a kernel build failed."""
    global _checked, _available
    with _lock:
        _available = False
        _checked = True
    logger.warning("metal-gauss disabled for this run: %s", reason)


def composite_metal(
    scene: SharpScene, eye_x: float, cx_shift: float, want_depth: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Render *scene* from a camera at ``(eye_x, 0, 0)`` with metal-gauss.

    Same camera as ``SharpScene.project``: parallel axes, the principal point
    shifted by *cx_shift* pixels. Returns ``(rgb linear HxWx3, depth HxW
    metres or None, holes uint8)`` like the other compositors, except that
    depth is ``None`` with ``want_depth=False``. Depth is the alpha-weighted
    mean camera distance, from a second pass that draws each splat's
    distance as its colour; NaN where nothing was drawn. That pass costs as
    much as the colour one, which is why ``want_depth=False`` skips it.
    """
    import torch
    from metal_gauss.api import render

    W, H, f = scene.width, scene.height, scene.f_px
    dev = scene.means.device
    K = torch.tensor(
        [[f, 0.0, (W - 1) / 2 + cx_shift], [0.0, f, (H - 1) / 2], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    viewmat = torch.eye(4)
    viewmat[0, 3] = -eye_x  # world -> camera: the camera sits at x = eye_x
    z = scene.means[:, 2]  # camera distance: the camera moves along x only
    far = float(z.max()) * 1.1 + 1.0
    sh = torch.zeros((len(scene.means), 1, 3), device=dev)

    def draw(colors: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        rgb, alpha, _ = render(
            scene.means, scene.quats, scene.scales, scene.opac, sh, K, viewmat,
            W, H, sh_degree=0, backend="metal", background=(0.0, 0.0, 0.0),
            colors=colors, near=NEAR_M, far=far,
        )
        return (
            rgb.detach().float().cpu().numpy().reshape(H, W, 3),
            alpha.detach().float().cpu().numpy().reshape(H, W),
        )

    rgb, alpha = draw(scene.colors)
    drawn = alpha > HOLE_ALPHA
    depth: np.ndarray | None = None
    if want_depth:
        zsum, _ = draw(z[:, None].expand(-1, 3).contiguous())
        depth = np.full((H, W), np.nan, np.float32)
        depth[drawn] = zsum[..., 0][drawn] / alpha[drawn]
    # metal-gauss blends onto a black background, so its colour is scaled by
    # coverage; divide it out, as the torch and taichi compositors do.
    rgb[drawn] /= alpha[drawn][:, None]
    holes = (~drawn).astype(np.uint8) * 255
    return rgb.astype(np.float32), depth, holes

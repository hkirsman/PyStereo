"""Shared helpers for the ``notes`` diagnostics both splat renderers return.

Torch-free on purpose: ``taichi_full`` keeps torch out of its render path.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

#: Convergence to fall back on when the depth buffer offers nothing usable.
DEFAULT_CONVERGE_M = 2.0


def disparity_px(f_px: float, baseline_m: float, z_m: float, converge_m: float) -> float:
    """Horizontal disparity in pixels at depth ``z_m``, 0 when undefined.

    ``z_m`` is a percentile of the rendered depth buffer, so it is 0 or NaN
    whenever that slice of the frame never received a splat. The notes are
    diagnostics - a missing depth must not sink a render that already
    succeeded, which a bare ``1 / z_m`` did with ZeroDivisionError.
    """
    if not math.isfinite(z_m) or z_m <= 0:
        return 0.0
    if not math.isfinite(converge_m) or converge_m <= 0:
        return 0.0
    return round(f_px * baseline_m * (1 / z_m - 1 / converge_m), 1)


def depth_to_01(depth: np.ndarray) -> np.ndarray:
    """Normalise a metric depth buffer to [0, 1] via inverse depth.

    NaN (holes) and zero or negative depth (invalid) map to the farthest
    valid distance, and a buffer with nothing valid at all comes back as
    zeros - taking min/max over the empty selection would raise instead.
    """
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return np.zeros_like(depth, dtype=np.float32)
    inv = np.zeros_like(depth)
    inv[valid] = 1.0 / depth[valid]
    far = float(inv[valid].min())
    inv[~valid] = far
    lo, hi = far, float(inv[valid].max())
    return ((inv - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def converge_distance(
    depth: np.ndarray,
    subject_mask: np.ndarray | None = None,
    *,
    default_m: float = DEFAULT_CONVERGE_M,
) -> float:
    """Distance the two virtual cameras converge on, in metres.

    Median depth across *subject_mask*, or the 10th percentile of the frame
    without one. Both renderers leave uncovered pixels as NaN, so a frame -
    or a subject - that never received a splat would otherwise give a NaN
    convergence, and the shift derived from it would carry NaN into the
    render. Fall back to *default_m* instead.
    """
    usable = np.isfinite(depth) & (depth > 0)
    if subject_mask is not None and (subject_mask & usable).any():
        z = float(np.median(depth[subject_mask & usable]))
    elif usable.any():
        z = float(np.percentile(depth[usable], 10))
    else:
        z = default_m
    return z if math.isfinite(z) and z > 0 else default_m


#: Side of the square cells the depth buffer is reduced to before measuring
#: the depth range: each cell keeps its nearest visible depth.
DEPTH_CELL_PX = 8
#: Percentiles of the per-cell nearest depth taken as the nearest subject
#: and the far background. Tight enough that a single stray splat does not
#: decide either, loose enough to keep a small real object close to the
#: camera (a railing across the bottom of a frame can cover under 2% of it).
NEAR_PERCENTILE = 0.5
FAR_PERCENTILE = 99.5


def nearest_per_cell(
    values: np.ndarray, cell_px: int, *, nearer_is_larger: bool,
) -> np.ndarray:
    """Nearest value in each ``cell_px`` square cell, as a flat array.

    *values* holds depth (smaller is nearer) or normalised inverse depth
    (larger is nearer). Non-finite entries are holes; cells that are all
    holes are left out.
    """
    fill = -np.inf if nearer_is_larger else np.inf
    v = np.where(np.isfinite(values), values, fill).astype(np.float64)
    h, w = v.shape
    hp, wp = -(-h // cell_px) * cell_px, -(-w // cell_px) * cell_px
    padded = np.full((hp, wp), fill)
    padded[:h, :w] = v
    blocks = padded.reshape(hp // cell_px, cell_px, wp // cell_px, cell_px)
    cells = blocks.max(axis=(1, 3)) if nearer_is_larger else blocks.min(axis=(1, 3))
    return cells[np.isfinite(cells)]


@dataclass(frozen=True)
class BaselineChoice:
    """Baseline picked for a requested depth spread, and what it is based on."""

    baseline_m: float
    near_z: float
    far_z: float
    #: Nearest-to-far disparity the chosen baseline gives, in pixels.
    spread_px: float
    #: False when the photo had no measurable depth range and the default
    #: baseline was kept.
    fitted: bool


def depth_range(
    depth: np.ndarray, cell_px: int = DEPTH_CELL_PX,
) -> tuple[float, float] | None:
    """``(near_z, far_z)`` of a rendered depth buffer, or ``None``.

    The buffer is reduced to ``cell_px`` square cells holding their nearest
    visible depth (NaN and non-positive pixels are holes), then the
    ``NEAR_PERCENTILE`` / ``FAR_PERCENTILE`` of those cells are taken.
    """
    d = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    cells = nearest_per_cell(d, cell_px, nearer_is_larger=False)
    if cells.size == 0:
        return None
    near = float(np.percentile(cells, NEAR_PERCENTILE))
    far = float(np.percentile(cells, FAR_PERCENTILE))
    return near, far


def baseline_for_depth_target(
    depth: np.ndarray,
    f_px: float,
    width: int,
    depth_target: float,
    default_m: float,
) -> BaselineChoice:
    """Baseline that spreads nearest subject to far background over the target.

    *depth_target* is the wanted nearest-to-far disparity as a share of one
    eye's *width*. The spread is ``f_px * B * (1/near_z - 1/far_z)``, so
    ``B = depth_target * width / (f_px * (1/near_z - 1/far_z))``, with no
    upper limit: distant scenes such as aerial shots need a wide baseline.
    Convergence shifts both eyes and leaves the spread alone. A photo with
    no measurable range (``far_z <= near_z``), or one that would give a
    baseline that is not a finite positive number, keeps *default_m*.
    """
    rng = depth_range(depth)
    if rng is None:
        return BaselineChoice(default_m, math.nan, math.nan, 0.0, fitted=False)
    near, far = rng
    inv_span = 1.0 / near - 1.0 / far if far > near else 0.0
    if inv_span <= 0 or not math.isfinite(inv_span):
        return BaselineChoice(
            default_m, near, far, f_px * default_m * max(inv_span, 0.0), fitted=False,
        )
    b = depth_target * width / (f_px * inv_span)
    if not math.isfinite(b) or b <= 0:
        return BaselineChoice(
            default_m, near, far, f_px * default_m * inv_span, fitted=False,
        )
    return BaselineChoice(b, near, far, f_px * b * inv_span, fitted=True)


def pick_baseline(
    depth: np.ndarray,
    f_px: float,
    width: int,
    depth_target: float | None,
    default_m: float,
) -> tuple[float, dict[str, float]]:
    """Baseline to render with, plus notes about how it was chosen.

    Without *depth_target* this is *default_m* and no notes. With one, the
    choice is logged (target, near_z, far_z, baseline, spread) so a run can
    be checked from the log.
    """
    if depth_target is None:
        return default_m, {}
    c = baseline_for_depth_target(depth, f_px, width, depth_target, default_m)
    logger.info(
        "depth_target=%.4f (%.1f px of %d): near_z=%.3f far_z=%.3f "
        "baseline=%.4f%s spread=%.1f px",
        depth_target, depth_target * width, width, c.near_z, c.far_z,
        c.baseline_m, "" if c.fitted else " (default, no depth range)",
        c.spread_px,
    )
    return c.baseline_m, {
        "depth_target": depth_target,
        "near_z": round(c.near_z, 3),
        "far_z": round(c.far_z, 3),
        "spread_px": round(c.spread_px, 1),
    }

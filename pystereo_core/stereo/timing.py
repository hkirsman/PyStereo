"""Per-step timing collection for the stereo pipeline.

Steps are recorded into the ``intermediates`` dict that already flows
through the pipeline and stereo methods, under the ``"timings"`` key as an
ordered list of ``(label, seconds)`` tuples. UIs (web stages panel, batch
log) read them to show how long each stage of a generation took.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def record_step(
    intermediates: dict[str, Any] | None, label: str, seconds: float,
) -> None:
    """Append one step timing; no-op when no intermediates dict is passed."""
    if intermediates is None:
        return
    intermediates.setdefault("timings", []).append((label, round(seconds, 2)))


def format_timings(intermediates: dict[str, Any] | None) -> str:
    """One-line summary of recorded steps, backend and cache flags."""
    if not intermediates:
        return ""
    parts: list[str] = []
    for label, seconds in intermediates.get("timings") or []:
        parts.append(f"{label}={seconds:.2f}s")
    backend = intermediates.get("render_backend")
    if backend:
        parts.append(f"backend={backend}")
    cache = intermediates.get("sharp_cache")
    if cache:
        parts.append(f"sharp_cache={cache}")
    loaded = intermediates.get("sharp_model_loaded")
    if loaded is True:
        parts.append("sharp_model_load=yes")
    elif loaded is False:
        parts.append("sharp_model_load=no")
    return "; ".join(parts)


def log_timings(
    intermediates: dict[str, Any] | None,
    *,
    photo: str,
    method: str,
    wall_s: float,
) -> str:
    """Log and return a speed line for one conversion."""
    detail = format_timings(intermediates)
    line = f"speed method={method} photo={photo} wall={wall_s:.2f}s"
    if detail:
        line = f"{line} | {detail}"
    logger.info("%s", line)
    return line

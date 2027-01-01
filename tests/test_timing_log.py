"""Speed-line helpers for CLI timing logs."""

from __future__ import annotations

import logging

from pystereo_core.stereo.timing import format_timings, log_timings, record_step


def test_format_timings_includes_steps_backend_and_cache() -> None:
    intermediates: dict = {}
    record_step(intermediates, "SHARP prediction", 12.34)
    record_step(intermediates, "Splat render (taichi)", 1.2)
    intermediates["render_backend"] = "taichi"
    intermediates["sharp_cache"] = "hit"
    intermediates["sharp_model_loaded"] = False

    text = format_timings(intermediates)
    assert "SHARP prediction=12.34s" in text
    assert "Splat render (taichi)=1.20s" in text
    assert "backend=taichi" in text
    assert "sharp_cache=hit" in text
    assert "sharp_model_load=no" in text


def test_log_timings_writes_info_line(caplog) -> None:
    intermediates = {
        "timings": [("Splat render (taichi)", 0.9)],
        "render_backend": "taichi",
    }
    with caplog.at_level(logging.INFO, logger="pystereo_core.stereo.timing"):
        line = log_timings(
            intermediates,
            photo="smoke.jpg",
            method="sharp_taichi",
            wall_s=3.21,
        )
    assert "speed method=sharp_taichi" in line
    assert "photo=smoke.jpg" in line
    assert "wall=3.21s" in line
    assert "backend=taichi" in line
    assert any("speed method=sharp_taichi" in r.message for r in caplog.records)

"""The desktop GUI with a SHARP method: no depth controls, and batch runs with
no depth model and no depth pass. Skips without PySide6."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from pystereo_core import depth, gui_qt, registry  # noqa: E402

DEPTH_WIDGETS = (
    "_depth_model_label", "_depth_model_combo", "_max_dim_label", "_max_dim_spin",
)


@pytest.fixture
def window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(gui_qt, "_settings_path", lambda: tmp_path / "settings.json")
    QApplication.instance() or QApplication([])
    w = gui_qt.PyStereoQtWindow()
    w._model_timer.stop()
    return w


def _pick(w: Any, method: str) -> None:
    w._method_combo.setCurrentIndex(w._method_combo.findData(method))


@pytest.mark.parametrize(("method", "shown"), [
    ("per_eye_inpaint", True),
    ("sharp_splat", False),
    ("sharp_alpha_full", False),
])
def test_depth_controls_show_only_for_depth_map_methods(
    window: Any, method: str, shown: bool,
) -> None:
    _pick(window, method)

    assert [not getattr(window, n).isHidden() for n in DEPTH_WIDGETS] == [shown] * 4


def test_switching_back_shows_them_again(window: Any) -> None:
    _pick(window, "sharp_splat")
    _pick(window, "per_eye_inpaint")

    assert all(not getattr(window, n).isHidden() for n in DEPTH_WIDGETS)


class FakePipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, str]] = []

    def synthesize_with_depth_estimator(
        self, image: Image.Image, depth_estimator: Any, *, method: str,
    ) -> Image.Image:
        self.calls.append((depth_estimator, method))
        return Image.new("RGB", (8, 4))


class FakeRegistry:
    """Stands in for the model registry: ``get`` returns what was registered."""

    def __init__(self) -> None:
        self.models: dict[str, Any] = {}
        self.enabled = False

    def detect_gpu(self) -> str:
        return "cpu"

    def replace(self, model: Any) -> None:
        self.models[model.capability] = model

    def get(self, capability: str) -> Any:
        return self.models.get(capability)


def _run_batch(
    w: Any, method: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> FakePipeline:
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (4, 4)).save(photo)
    pipeline = FakePipeline()
    monkeypatch.setattr(registry, "get_registry", FakeRegistry)
    monkeypatch.setattr(
        type(w), "_batch_models",
        staticmethod(lambda settings: (pipeline, threading.Lock())),
    )
    w._batch_running = True
    w._batch_worker([photo], method, 2048, "small", 0.03, None)
    return pipeline


def test_a_sharp_batch_loads_no_depth_model(
    window: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_depth_model(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a SHARP batch must not load a depth model")

    monkeypatch.setattr(depth, "DepthEstimator", no_depth_model)

    pipeline = _run_batch(window, "sharp_splat", tmp_path, monkeypatch)

    assert pipeline.calls == [(None, "sharp_splat")]
    assert (tmp_path / "photo_sbs.jpg").is_file()


def test_a_depth_map_batch_hands_the_depth_model_over(
    window: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeDepthEstimator:
        capability = "depth"

        def __init__(self, model_size: str) -> None:
            self.model_size = model_size

    monkeypatch.setattr(depth, "DepthEstimator", FakeDepthEstimator)

    pipeline = _run_batch(window, "per_eye_inpaint", tmp_path, monkeypatch)

    [(estimator, method)] = pipeline.calls
    assert isinstance(estimator, FakeDepthEstimator)
    assert method == "per_eye_inpaint"

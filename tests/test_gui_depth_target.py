"""The desktop GUI's "Depth" choice: saved as ``depth_target`` in the settings
both UIs share, and handed to batch runs. Skips without PySide6."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from pystereo_core import gui_qt  # noqa: E402


@pytest.fixture
def settings_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "settings.json"
    monkeypatch.setattr(gui_qt, "_settings_path", lambda: path)
    return path


@pytest.fixture
def window(settings_file: Path) -> Any:
    def make() -> Any:
        QApplication.instance() or QApplication([])
        w = gui_qt.PyStereoQtWindow()
        w._model_timer.stop()
        return w

    return make


def test_the_depth_choice_defaults_to_3_percent(window: Any) -> None:
    assert window()._depth_target_combo.currentData() == "0.03"


def test_a_saved_choice_is_restored(settings_file: Path, window: Any) -> None:
    settings_file.write_text(json.dumps({"depth_target": "0.05"}))

    assert window()._depth_target_combo.currentData() == "0.05"


def test_a_saved_value_outside_the_list_falls_back_to_3_percent(
    settings_file: Path, window: Any,
) -> None:
    settings_file.write_text(json.dumps({"depth_target": "0.1"}))

    assert window()._depth_target_combo.currentData() == "0.03"


def test_a_change_is_saved(settings_file: Path, window: Any) -> None:
    w = window()

    w._depth_target_combo.setCurrentIndex(w._depth_target_combo.findData("0.09"))

    assert json.loads(settings_file.read_text())["depth_target"] == "0.09"


def test_a_batch_run_gets_the_chosen_depth(
    tmp_path: Path, window: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = window()
    w._depth_target_combo.setCurrentIndex(w._depth_target_combo.findData("0.015"))
    (tmp_path / "photo.jpg").write_bytes(b"")
    w._folder_edit.setText(str(tmp_path))
    calls: list[tuple[Any, ...]] = []

    class FakeThread:
        def __init__(self, target: Any, args: tuple[Any, ...], daemon: bool) -> None:
            calls.append(args)

        def start(self) -> None:
            pass

    monkeypatch.setattr(gui_qt.threading, "Thread", FakeThread)
    w._on_scan()

    assert len(calls) == 1
    assert 0.015 in calls[0]

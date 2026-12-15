"""Download progress through the web UI's Download button.

``snapshot_download`` is replaced by stand-ins that drive our progress class
the way huggingface_hub does, so nothing is downloaded. A progress call the
class does not support fails the download after the files have landed, and
the manager then reports an error for a good download.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from pystereo_core import download

# Two files, as a model repo has (config and weights).
FILES = {"config.json": 600, "model.safetensors": 9400}
CHUNK = 1000
# Network bytes run below the file sizes when the transfer is compressed.
TRANSFER_RATIO = 0.6

Progress = list[tuple[int, int]]


def _chunks(size: int) -> Iterator[int]:
    while size > 0:
        yield min(CHUNK, size)
        size -= CHUNK


def _hub_2x(tqdm_class: Any, record: Callable[[], None]) -> None:
    """The calls huggingface_hub 2.x makes (``_snapshot_download.py``).

    A class that is not a tqdm subclass gets no ``name`` or ``disable``.
    """
    transfer = tqdm_class(
        desc="Downloading bytes",
        total=0,
        initial=0,
        unit="B",
        unit_scale=True,
        bar_format="{desc}: {bar}| {n_fmt:>5}B{postfix:>12}",
    )
    reconstruct = tqdm_class(
        desc="Reconstructing (incomplete total...)",
        total=0,
        initial=0,
        unit="B",
        unit_scale=True,
        bar_format="{l_bar}{bar}| {n_fmt:>5}B / {total_fmt:>5}B{postfix:>12}",
    )
    # hf_thread_map: the file-count bar, and the lock handed to the workers.
    with tqdm_class(desc=f"Fetching {len(FILES)} files", total=len(FILES)) as pbar:
        tqdm_class.set_lock(tqdm_class.get_lock())
        # Every worker starts at once, so all sizes are known before bytes flow.
        for size in FILES.values():
            reconstruct.total = (reconstruct.total or 0) + size
            transfer.total = (transfer.total or 0) + size
            reconstruct.refresh()
        for size in FILES.values():
            for chunk in _chunks(size):
                # _update_transfer_bar grows the total past the count.
                sent = int(chunk * TRANSFER_RATIO)
                n_after = transfer.n + sent
                if transfer.total < n_after:
                    transfer.total = max(transfer.total, int(n_after * 1.25) + 1)
                transfer.update(sent)
                transfer.set_postfix_str(str(transfer.format_dict.get("rate")), refresh=False)
                record()
                reconstruct.update(chunk)
                reconstruct.set_postfix_str(
                    str(reconstruct.format_dict.get("rate")), refresh=False
                )
                record()
            pbar.update(1)
    # _finish_transfer_bar
    if transfer.n > 0 and transfer.total != transfer.n:
        transfer.total = transfer.n
        transfer.refresh()
    transfer.set_description_str("Download complete")
    reconstruct.set_description("Reconstruction complete")


def _hub_1x(tqdm_class: Any, record: Callable[[], None]) -> None:
    """The calls of earlier huggingface_hub: one named bytes bar, tqdm's thread_map."""
    progress = tqdm_class(
        name="huggingface_hub.snapshot_download",
        desc="Downloading (incomplete total...)",
        disable=False,
        total=0,
        initial=0,
        unit="B",
        unit_scale=True,
    )
    tqdm_class.set_lock(tqdm_class.get_lock())
    for size in FILES.values():
        progress.total += size
        progress.refresh()

    def fetch(size: int) -> None:
        for chunk in _chunks(size):
            progress.update(chunk)
            record()

    for _ in tqdm_class(map(fetch, FILES.values()), desc=f"Fetching {len(FILES)} files"):
        pass
    progress.set_description("Download complete")


@pytest.fixture
def fake_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[Callable[[Any, Callable[[], None]], None]], Progress]:
    """Swap in a fresh download manager and a stand-in ``snapshot_download``.

    Call the fixture with ``_hub_2x`` or ``_hub_1x``; it returns the list that
    collects ``(percent, bytes_downloaded)`` of Depth Anything Base during the
    download.
    """
    import huggingface_hub

    spec = download.DEPTH_MODEL_SPECS["base"]
    snapshot = tmp_path / "hub" / spec.repo_id / "snapshot"
    progress: Progress = []
    monkeypatch.setattr(download, "_manager", None)
    monkeypatch.setattr(download, "_fetch_remote_bytes", lambda spec: 0)

    def use(hub: Callable[[Any, Callable[[], None]], None]) -> Progress:
        def record() -> None:
            art = download.get_download_manager()._artifacts[spec.id]
            progress.append((art.percent, art.bytes_downloaded))

        def snapshot_download(
            repo_id: str,
            local_files_only: bool = False,
            tqdm_class: Any = None,
            **kwargs: Any,
        ) -> str:
            if repo_id != spec.repo_id or (local_files_only and not snapshot.is_dir()):
                raise FileNotFoundError(f"{repo_id} is not in the cache")
            if not local_files_only:
                hub(tqdm_class, record)
                snapshot.mkdir(parents=True, exist_ok=True)
                for name, size in FILES.items():
                    (snapshot / name).write_bytes(b"\0" * size)
            return str(snapshot)

        monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
        return progress

    return use


@pytest.mark.parametrize("hub", [_hub_2x, _hub_1x], ids=["hub-2.x", "hub-1.x"])
def test_downloading_a_depth_model_ends_ready(
    client: Any,
    fake_hub: Callable[[Callable[[Any, Callable[[], None]], None]], Progress],
    hub: Callable[[Any, Callable[[], None]], None],
) -> None:
    fake_hub(hub)

    res = client.post("/api/depth-models/download", json={"model": "base"})
    assert res.get_json() == {"status": "downloading", "model": "base"}
    mgr = download.get_download_manager()
    assert mgr._thread is not None
    mgr._thread.join(timeout=10)

    art = mgr._artifacts["depth_base"]
    assert mgr._error is None
    assert (art.state, art.error) == ("ready", None)
    assert art.bytes_total == sum(FILES.values())
    models = {m["size"]: m["downloaded"] for m in client.get("/api/depth-models").get_json()}
    assert models["base"] is True


def test_progress_follows_the_bytes_written_to_disk(
    client: Any,
    fake_hub: Callable[[Callable[[Any, Callable[[], None]], None]], Progress],
) -> None:
    """The network bar of huggingface_hub 2.x must not pull the bar back."""
    progress = fake_hub(_hub_2x)

    client.post("/api/depth-models/download", json={"model": "base"})
    mgr = download.get_download_manager()
    assert mgr._thread is not None
    mgr._thread.join(timeout=10)

    percents = [percent for percent, _ in progress]
    assert percents == sorted(percents)
    assert progress[-1] == (100, sum(FILES.values()))

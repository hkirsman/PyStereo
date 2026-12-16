"""The desktop GUI's "Allow other devices on this network to connect"."""

from __future__ import annotations

import json
import socket
import threading
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from pystereo_core import lan


def test_bind_host_is_loopback_unless_the_network_is_allowed() -> None:
    assert lan.bind_host(False) == "127.0.0.1"
    assert lan.bind_host(True) == "0.0.0.0"


class _FakeSocket:
    """Stands in for the UDP probe socket, answering with *address*."""

    def __init__(self, address: str | None) -> None:
        self._address = address

    def __enter__(self) -> _FakeSocket:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def connect(self, _addr: tuple[str, int]) -> None:
        if self._address is None:
            raise OSError("Network is unreachable")

    def getsockname(self) -> tuple[str, int]:
        assert self._address is not None
        return (self._address, 54321)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("192.168.1.20", "192.168.1.20"),
        ("10.0.0.5", "10.0.0.5"),
        ("127.0.0.1", None),  # another device cannot reach loopback
        ("0.0.0.0", None),
        ("not-an-address", None),
        (None, None),  # no route: no network at all
    ],
)
def test_lan_address_reports_only_an_address_another_device_can_use(
    monkeypatch: pytest.MonkeyPatch, answer: str | None, expected: str | None
) -> None:
    monkeypatch.setattr(lan.socket, "socket", lambda *_a, **_kw: _FakeSocket(answer))
    assert lan.lan_address() == expected


def test_lan_address_on_this_machine_is_usable_or_none() -> None:
    address = lan.lan_address()
    if address is None:
        return
    assert address.count(".") == 3
    assert not address.startswith("127.")
    assert address != "0.0.0.0"


def test_running_message_names_the_local_url_only_when_off() -> None:
    message = lan.running_message(8766, allow_network=False, address="192.168.1.20")
    assert message == "Server running at http://127.0.0.1:8766"


def test_running_message_adds_the_network_url_when_on() -> None:
    message = lan.running_message(8766, allow_network=True, address="192.168.1.20")
    assert "http://127.0.0.1:8766" in message
    assert "http://192.168.1.20:8766" in message


def test_running_message_says_what_to_do_without_a_network() -> None:
    message = lan.running_message(8766, allow_network=True, address=None)
    assert "http://127.0.0.1:8766" in message
    assert "No network address found" in message
    assert "Wi-Fi or Ethernet" in message


@contextmanager
def _serving(web: ModuleType, host: str) -> Iterator[int]:
    """``app.py`` served on *host* at a free port, as ``app.run`` would."""
    from werkzeug.serving import make_server

    server = make_server(host, 0, web.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        thread.join(timeout=5)


def _health(address: str, port: int) -> Any:
    with urllib.request.urlopen(f"http://{address}:{port}/health", timeout=5) as resp:
        return json.loads(resp.read())


@pytest.fixture
def network_address() -> str:
    address = lan.lan_address()
    if address is None:
        pytest.skip("this machine has no network address")
    return address


def test_service_answers_on_the_network_address_when_allowed(
    service_on: ModuleType, network_address: str
) -> None:
    with _serving(service_on, lan.bind_host(True)) as port:
        assert _health(network_address, port)["kind"] == "stereo"
        assert _health("127.0.0.1", port)["kind"] == "stereo"


def test_service_is_not_reachable_on_the_network_address_by_default(
    service_on: ModuleType, network_address: str
) -> None:
    with _serving(service_on, lan.bind_host(False)) as port:
        assert _health("127.0.0.1", port)["kind"] == "stereo"
        # Refused on Linux; macOS drops it instead, hence the short timeout.
        with pytest.raises(OSError):
            socket.create_connection((network_address, port), timeout=1).close()


def test_web_ui_settings_keep_the_desktop_gui_network_setting(
    web: ModuleType, client: Any, tmp_path: Path
) -> None:
    """Both UIs share settings.json; saving one must not drop the other's key."""
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"allow_network": True}), encoding="utf-8")

    assert client.put("/api/settings", json={"outputs_keep": 3}).status_code == 200

    saved = json.loads(settings.read_text(encoding="utf-8"))
    assert saved == {"allow_network": True, "outputs_keep": 3}
    # Still not one of the web UI's own settings.
    assert client.get("/api/settings").get_json() == {"outputs_keep": 3}

"""The desktop GUI's "Allow other devices on this network to connect"."""

from __future__ import annotations

import json
import socket
import threading
import urllib.error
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
        assert _health("127.0.0.1", port)["kind"] == "stereo"
        try:
            health = _health(network_address, port)
        except (ConnectionResetError, urllib.error.URLError) as exc:
            # Accepted, then reset: macOS's firewall does this to an app it
            # has not been told to allow. Not something the code can fix.
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, ConnectionResetError):
                pytest.skip(f"this computer's firewall blocks incoming connections: {reason!r}")
            raise
        assert health["kind"] == "stereo"


def test_service_is_not_reachable_on_the_network_address_by_default(
    service_on: ModuleType, network_address: str
) -> None:
    with _serving(service_on, lan.bind_host(False)) as port:
        assert _health("127.0.0.1", port)["kind"] == "stereo"
        # Refused on Linux; macOS drops it instead, hence the short timeout.
        with pytest.raises(OSError):
            socket.create_connection((network_address, port), timeout=1).close()


def test_web_ui_saves_the_network_setting_the_desktop_gui_reads(
    client: Any, tmp_path: Path
) -> None:
    assert client.put("/api/settings", json={"allow_network": True}).status_code == 200

    saved = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert saved["allow_network"] is True
    assert client.get("/api/settings").get_json()["allow_network"] is True


def test_web_ui_settings_keep_keys_they_do_not_own(client: Any, tmp_path: Path) -> None:
    """Both UIs share settings.json; saving one must not drop the other's keys."""
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"desktop_only": "kept"}), encoding="utf-8")

    assert client.put("/api/settings", json={"outputs_keep": 3}).status_code == 200

    saved = json.loads(settings.read_text(encoding="utf-8"))
    assert saved == {"desktop_only": "kept", "outputs_keep": 3}
    assert client.get("/api/settings").get_json() == {"outputs_keep": 3}


@pytest.mark.parametrize(
    ("cli_host", "allow_network", "expected"),
    [
        (None, False, "127.0.0.1"),
        (None, True, "0.0.0.0"),
        ("127.0.0.1", True, "127.0.0.1"),  # --host wins over the setting
        ("0.0.0.0", False, "0.0.0.0"),
    ],
)
def test_listen_host_follows_the_setting_unless_host_is_given(
    web: ModuleType, client: Any, cli_host: str | None, allow_network: bool, expected: str
) -> None:
    client.put("/api/settings", json={"allow_network": allow_network})
    assert web.listen_host(cli_host) == expected


def test_network_status_is_unknown_when_no_host_said_where_it_listens(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lan, "lan_address", lambda: "192.168.1.20")
    data = client.get("/api/network", environ_overrides={"SERVER_PORT": "8777"}).get_json()
    # The port the page was served on, since nothing else says.
    assert data == {
        "allow_network": False,
        "listening_on_network": None,
        "network_url": "http://192.168.1.20:8777",
    }


def test_network_status_gives_the_address_before_the_restart_applies_it(
    web: ModuleType, client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lan, "lan_address", lambda: "192.168.1.20")
    client.put("/api/settings", json={"allow_network": True})
    web.set_listen_address("127.0.0.1", 8766)

    data = client.get("/api/network").get_json()
    # Saved but not applied: the page asks for a restart and shows the
    # address other devices will use after it.
    assert data == {
        "allow_network": True,
        "listening_on_network": False,
        "network_url": "http://192.168.1.20:8766",
    }


def test_network_status_gives_the_address_other_devices_use(
    web: ModuleType, client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lan, "lan_address", lambda: "192.168.1.20")
    client.put("/api/settings", json={"allow_network": True})
    web.set_listen_address("0.0.0.0", 8766)

    data = client.get("/api/network").get_json()
    assert data == {
        "allow_network": True,
        "listening_on_network": True,
        "network_url": "http://192.168.1.20:8766",
    }


def test_network_status_without_a_network_address(
    web: ModuleType, client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lan, "lan_address", lambda: None)
    web.set_listen_address("0.0.0.0", 8766)

    data = client.get("/api/network").get_json()
    assert data["listening_on_network"] is True
    assert data["network_url"] is None

"""Where the desktop GUI's server listens, and the address other devices use.

No Qt here, so the tests can reach it without PySide6.
"""

from __future__ import annotations

import ipaddress
import socket

LOOPBACK_HOST = "127.0.0.1"
ALL_INTERFACES = "0.0.0.0"

# A documentation address (RFC 5737): nothing answers there, and connecting
# a UDP socket to it sends no packet. It only makes the OS pick the
# interface it would route through, which is the one on the local network.
_PROBE_ADDRESS = ("192.0.2.1", 9)


def bind_host(allow_network: bool) -> str:
    """Address to bind: every interface when other devices may connect."""
    return ALL_INTERFACES if allow_network else LOOPBACK_HOST


def lan_address() -> str | None:
    """This computer's IPv4 address on the local network, if it has one.

    None when there is no network (no route out) or the OS answers with a
    loopback or unspecified address, which another device could not use.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(_PROBE_ADDRESS)
            address = sock.getsockname()[0]
    except OSError:
        return None
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return None
    if ip.is_loopback or ip.is_unspecified:
        return None
    return str(ip)


def running_message(port: int, *, allow_network: bool, address: str | None) -> str:
    """What the GUI shows while its server runs, with every URL that works.

    *address* is :func:`lan_address`'s answer, passed in so the text does
    not depend on the machine the tests run on.
    """
    local = f"http://{LOOPBACK_HOST}:{port}"
    if not allow_network:
        return f"Server running at {local}"
    if address is None:
        return (
            f"Server running at {local}. No network address found - "
            "connect this computer to Wi-Fi or Ethernet."
        )
    return f"Server running at {local}, on other devices http://{address}:{port}"

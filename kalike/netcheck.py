"""Read-only network check: is there a default route? Never opens a socket or sends anything.

On Linux (laptop under WSL2, Raspberry Pi OS) it reads the kernel routing tables:
/proc/net/route (IPv4) and /proc/net/ipv6_route (IPv6).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

IPV4_ROUTES = Path("/proc/net/route")
IPV6_ROUTES = Path("/proc/net/ipv6_route")
RTF_UP = 0x1


@dataclass(frozen=True)
class NetStatus:
    """`offline` is True only when the routing tables were read and no default route exists."""

    offline: bool
    checked: bool
    detail: str


def _ipv4_default(path: Path) -> list[str]:
    ifaces = []
    for line in path.read_text().splitlines()[1:]:
        f = line.split()
        if len(f) >= 4 and f[1] == "00000000" and int(f[3], 16) & RTF_UP:
            ifaces.append(f[0])
    return ifaces


def _ipv6_default(path: Path) -> list[str]:
    ifaces = []
    for line in path.read_text().splitlines():
        f = line.split()
        # dest (32 hex) + prefix length, ..., flags at index 8, interface last. Skip loopback and
        # unreachable entries (the kernel lists a reject route on 'lo').
        if len(f) >= 10 and f[0] == "0" * 32 and f[1] == "00" and f[-1] != "lo" and int(f[8], 16) & RTF_UP:
            ifaces.append(f[-1])
    return ifaces


def network_status(ipv4: Path = IPV4_ROUTES, ipv6: Path = IPV6_ROUTES) -> NetStatus:
    """Check for a default route without making any network request."""
    if not ipv4.is_file():
        return NetStatus(False, False, "cannot check (no /proc/net/route on this system)")
    try:
        ifaces = _ipv4_default(ipv4) + (_ipv6_default(ipv6) if ipv6.is_file() else [])
    except (OSError, ValueError) as e:
        return NetStatus(False, False, f"cannot check ({e})")
    if ifaces:
        return NetStatus(False, True, "default route via " + ", ".join(dict.fromkeys(ifaces)))
    return NetStatus(True, True, "no default route")

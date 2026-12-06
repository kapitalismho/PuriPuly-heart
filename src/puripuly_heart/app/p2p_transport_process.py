from __future__ import annotations

import os
import socket
import stat

from puripuly_heart.runtime_layout import current_runtime_layout


def bundled_command() -> tuple[str, ...]:
    layout = current_runtime_layout()
    node = layout.native("p2p", "node.exe")
    helper = layout.native("p2p", "helper.cjs")
    for path in (node, helper):
        if not stat.S_ISREG(path.stat().st_mode):
            raise FileNotFoundError(path)
    return str(node), "--no-global-search-paths", str(helper)


def child_environment() -> dict[str, str]:
    return {
        key: value for key, value in os.environ.items() if key.upper() in {"SYSTEMROOT", "WINDIR"}
    }


def network_snapshot() -> frozenset[tuple[str, str]]:
    from psutil import net_if_addrs, net_if_stats

    interfaces = net_if_stats()
    return frozenset(
        (name, entry.address)
        for name, entries in net_if_addrs().items()
        if name in interfaces and interfaces[name].isup
        for entry in entries
        if entry.family in {socket.AF_INET, socket.AF_INET6}
    )

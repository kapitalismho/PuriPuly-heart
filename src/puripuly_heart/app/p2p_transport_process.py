from __future__ import annotations

import ctypes
import os
import socket
import stat
from ctypes import wintypes

from puripuly_heart.runtime_layout import current_runtime_layout

_ERROR_BUFFER_OVERFLOW = 111
_IF_OPER_STATUS_UP = 1
_GAA_FLAG_SKIP_ANYCAST = 0x2
_GAA_FLAG_SKIP_MULTICAST = 0x4
_GAA_FLAG_SKIP_DNS_SERVER = 0x8
_ADDRESS_BYTES = {socket.AF_INET: slice(4, 8), socket.AF_INET6: slice(8, 24)}


class _SocketAddress(ctypes.Structure):
    _fields_ = [("lpSockaddr", ctypes.c_void_p), ("iSockaddrLength", ctypes.c_int)]


class _UnicastAddress(ctypes.Structure):
    pass


_UnicastAddress._fields_ = [
    ("Length", wintypes.ULONG),
    ("Flags", wintypes.DWORD),
    ("Next", ctypes.POINTER(_UnicastAddress)),
    ("Address", _SocketAddress),
]


class _AdapterAddresses(ctypes.Structure):
    pass


_AdapterAddresses._fields_ = [
    ("Length", wintypes.ULONG),
    ("IfIndex", wintypes.DWORD),
    ("Next", ctypes.POINTER(_AdapterAddresses)),
    ("AdapterName", ctypes.c_char_p),
    ("FirstUnicastAddress", ctypes.POINTER(_UnicastAddress)),
    ("FirstAnycastAddress", ctypes.c_void_p),
    ("FirstMulticastAddress", ctypes.c_void_p),
    ("FirstDnsServerAddress", ctypes.c_void_p),
    ("DnsSuffix", ctypes.c_wchar_p),
    ("Description", ctypes.c_wchar_p),
    ("FriendlyName", ctypes.c_wchar_p),
    ("PhysicalAddress", ctypes.c_ubyte * 8),
    ("PhysicalAddressLength", wintypes.ULONG),
    ("Flags", wintypes.ULONG),
    ("Mtu", wintypes.ULONG),
    ("IfType", wintypes.ULONG),
    ("OperStatus", ctypes.c_int),
]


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
    get_addresses = ctypes.WinDLL("iphlpapi").GetAdaptersAddresses
    get_addresses.argtypes = [
        wintypes.ULONG,
        wintypes.ULONG,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.ULONG),
    ]
    get_addresses.restype = wintypes.ULONG
    flags = _GAA_FLAG_SKIP_ANYCAST | _GAA_FLAG_SKIP_MULTICAST | _GAA_FLAG_SKIP_DNS_SERVER
    size = wintypes.ULONG(32 * 1024)
    error = _ERROR_BUFFER_OVERFLOW
    while error == _ERROR_BUFFER_OVERFLOW:
        buffer = ctypes.create_string_buffer(size.value)
        error = get_addresses(socket.AF_UNSPEC, flags, None, buffer, ctypes.byref(size))
    if error:
        raise ctypes.WinError(error)

    addresses: set[tuple[str, str]] = set()
    adapter = ctypes.cast(buffer, ctypes.POINTER(_AdapterAddresses))
    while adapter:
        unicast = adapter.contents.FirstUnicastAddress
        while unicast and adapter.contents.OperStatus == _IF_OPER_STATUS_UP:
            entry = unicast.contents.Address
            raw = ctypes.string_at(entry.lpSockaddr, entry.iSockaddrLength)
            family = int.from_bytes(raw[:2], "little")
            if family in _ADDRESS_BYTES:
                address = socket.inet_ntop(family, raw[_ADDRESS_BYTES[family]])
                addresses.add((adapter.contents.FriendlyName, address))
            unicast = unicast.contents.Next
        adapter = adapter.contents.Next
    return frozenset(addresses)

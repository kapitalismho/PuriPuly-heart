from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

PRODUCT_NAME = "PuriPuly <3"
PACKAGED_LICENSE_PATHS = (
    "app/puripuly_heart/data/THIRD_PARTY_NOTICES.txt",
    "app/puripuly_heart/data/licenses/RUST-CRATES.txt",
    "app/puripuly_heart/data/licenses/GIGAAM-V4-LICENSE.txt",
    "app/puripuly_heart/data/licenses/TRANSCRIBE-CPP-LICENSE.txt",
    "app/puripuly_heart/data/licenses/TRANSCRIBE-CPP-GGML-LICENSE.txt",
    "app/puripuly_heart/data/licenses/TRANSCRIBE-CPP-MINIZ-LICENSE.txt",
    "app/puripuly_heart/data/licenses/TRANSCRIBE-CPP-SILERO-VAD-LICENSE.txt",
    "app/puripuly_heart/data/licenses/TINYASR-GPL-3.0.txt",
    "app/puripuly_heart/data/licenses/TINYASR-NOTICE.txt",
    "LICENSE.txt",
    "LICENSE.onnxruntime.txt",
    "ThirdPartyNotices.onnxruntime.txt",
    "data/flutter_assets/NOTICES.Z",
    "kanaria_asr_worker/LICENSE",
    "kanaria_asr_worker/ThirdPartyNotices.txt",
    "p2p/LICENSE.node.txt",
    "third_party/llama.cpp/LICENSE",
    "third_party/noto-sans/OFL.txt",
    "third_party/noto-sans-cjk/OFL.txt",
)


def version_tuple(version: str) -> tuple[int, int, int, int]:
    parts = version.strip().split(".")
    if not 1 <= len(parts) <= 4:
        raise ValueError(f"version must have 1-4 numeric parts: {version!r}")
    numbers: list[int] = []
    for part in parts:
        if not part.isdigit():
            raise ValueError(f"version part is not numeric: {part!r} in {version!r}")
        value = int(part)
        if not 0 <= value <= 65535:
            raise ValueError(f"version part out of range 0-65535: {part!r} in {version!r}")
        numbers.append(value)
    while len(numbers) < 4:
        numbers.append(0)
    return (numbers[0], numbers[1], numbers[2], numbers[3])


def _decode_ver_bytes(raw: object) -> str:
    if isinstance(raw, str):
        return raw.rstrip("\x00")
    if not isinstance(raw, (bytes, bytearray)):
        return str(raw)
    data = bytes(raw)
    if b"\x00" in data:
        try:
            return data.decode("utf-16le").rstrip("\x00")
        except UnicodeDecodeError:
            pass
    try:
        return data.decode("utf-8").rstrip("\x00")
    except UnicodeDecodeError:
        return data.decode("latin1").rstrip("\x00")


def read_pe_product_metadata(exe_path: Path) -> dict[str, str]:
    resolved = Path(exe_path).resolve()
    if not resolved.is_file():
        raise RuntimeError(f"PE file not found: {exe_path}")
    try:
        import pefile
    except ImportError as exc:
        raise RuntimeError("pefile is required to read Windows PE product metadata") from exc
    try:
        pe = pefile.PE(str(resolved), fast_load=True)
    except Exception as exc:
        raise RuntimeError(f"pefile probe failed for {resolved}: {exc}") from exc
    try:
        try:
            pe.parse_data_directories(
                directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_RESOURCE"]]
            )
        except Exception as exc:
            raise RuntimeError(f"pefile resource parse failed for {resolved}: {exc}") from exc
        result: dict[str, str] = {}
        for file_info in pe.FileInfo or []:
            for entry in file_info:
                if not hasattr(entry, "StringTable"):
                    continue
                for table in entry.StringTable:
                    for key, value in table.entries.items():
                        result[_decode_ver_bytes(key)] = _decode_ver_bytes(value)
        try:
            fixed = pe.VS_FIXEDFILEINFO[0]
            filevers = (
                f"{fixed.FileVersionMS >> 16}.{fixed.FileVersionMS & 0xFFFF}."
                f"{fixed.FileVersionLS >> 16}.{fixed.FileVersionLS & 0xFFFF}"
            )
            prodvers = (
                f"{fixed.ProductVersionMS >> 16}.{fixed.ProductVersionMS & 0xFFFF}."
                f"{fixed.ProductVersionLS >> 16}.{fixed.ProductVersionLS & 0xFFFF}"
            )
        except AttributeError, IndexError:
            filevers = ""
            prodvers = ""
        result["__FileVersionBinary"] = filevers
        result["__ProductVersionBinary"] = prodvers
        return result
    finally:
        pe.close()


def verify_pe_product_metadata(
    exe_path: Path,
    *,
    expected_version: str,
    expected_product: str = PRODUCT_NAME,
) -> dict[str, str]:
    metadata = read_pe_product_metadata(exe_path)
    product = metadata.get("ProductName", "").strip()
    if product != expected_product:
        raise RuntimeError(
            f"ProductName mismatch in {exe_path}: expected {expected_product!r}, found {product!r}"
        )
    numbers = version_tuple(expected_version.strip())
    expected_binary = f"{numbers[0]}.{numbers[1]}.{numbers[2]}.{numbers[3]}"
    binary_product = metadata.get("__ProductVersionBinary", "").strip()
    if binary_product:
        if binary_product != expected_binary:
            raise RuntimeError(
                f"binary ProductVersion mismatch in {exe_path}: "
                f"expected {expected_binary}, found {binary_product}"
            )
    else:
        text_product = metadata.get("ProductVersion", "").strip()
        if text_product not in {expected_version.strip(), expected_binary}:
            raise RuntimeError(
                f"ProductVersion mismatch in {exe_path}: "
                f"expected {expected_version!r} ({expected_binary}), found {text_product!r}"
            )
    return metadata


def verify_packaged_license_payloads(
    package_dir: Path, license_paths: Sequence[str] = PACKAGED_LICENSE_PATHS
) -> list[dict[str, object]]:
    verified: list[dict[str, object]] = []
    for relative in license_paths:
        path = package_dir / relative
        if not path.is_file():
            raise RuntimeError(f"packaged upstream license payload not found: {relative}")
        if not path.read_bytes().strip():
            raise RuntimeError(f"packaged upstream license payload is empty: {relative}")
        verified.append({"path": relative, "size": path.stat().st_size})
    return verified


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args(argv)
    verify_pe_product_metadata(args.executable, expected_version=args.version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

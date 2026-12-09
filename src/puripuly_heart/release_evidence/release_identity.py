from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import NamedTuple, Sequence

from puripuly_heart.release_evidence.windows_product_metadata import PRODUCT_NAME, version_tuple


class _SourceIdentity(NamedTuple):
    name: str
    version_key: str
    version: str
    filename: str
    url: str
    sha256: str


_SOXR_VERSION = "1.2.0"
_SOXR_SOURCE = _SourceIdentity(
    "python-soxr",
    "soxr_version",
    _SOXR_VERSION,
    f"soxr-{_SOXR_VERSION}.tar.gz",
    "https://files.pythonhosted.org/packages/e4/a7/cd99c520343c2e080704912d1cf3c94afcbc4ff1e7c6f3360b9a0d272641/"
    f"soxr-{_SOXR_VERSION}.tar.gz",
    "e48aa895fe907029c83b0c3b3e711514d99fc70caf5cb30e85f932b797fefeef",
)
_LIBSOXR_VERSION = "0.1.3"
_LIBSOXR_SOURCE = _SourceIdentity(
    "libsoxr",
    "libsoxr_version",
    _LIBSOXR_VERSION,
    f"soxr-{_LIBSOXR_VERSION}-Source.tar.xz",
    f"https://sourceforge.net/projects/soxr/files/soxr-{_LIBSOXR_VERSION}-Source.tar.xz/download",
    "b111c15fdc8c029989330ff559184198c161100a59312f5dc19ddeb9b5a15889",
)
_ZEROCONF_VERSION = "0.154.0"
_ZEROCONF_SOURCE = _SourceIdentity(
    "python-zeroconf",
    "zeroconf_version",
    _ZEROCONF_VERSION,
    f"zeroconf-{_ZEROCONF_VERSION}.tar.gz",
    "https://files.pythonhosted.org/packages/d6/dd/b1eb6a87dc0376289fb78c13231c4702797da49dd0da062c5d46a4cff865/"
    f"zeroconf-{_ZEROCONF_VERSION}.tar.gz",
    "830315497af9bbd75924c2218cd3b64f0bde0e808ee316aabb5d9288836c0c43",
)

PACKAGED_LICENSE_PATHS = (
    "puripuly_heart/data/THIRD_PARTY_NOTICES.txt",
    "puripuly_heart/data/licenses/PYDANTIC-CORE-2.50.5-CHANGED-CRATES-LICENSES.txt",
    "puripuly_heart/data/licenses/NATIVE-RUST-RUNTIME-LICENSES.txt",
    "puripuly_heart/data/licenses/hf-xet-1.7.1/NOTICE.txt",
    "puripuly_heart/data/licenses/hf-xet-1.7.1/PuriPulyHeart-hf-xet-1.7.1-native-licenses.zip",
    "puripuly_heart/data/licenses/hf-xet-1.7.1/PuriPulyHeart-hf-xet-1.7.1-MPL-source.zip",
    "puripuly_heart/data/licenses/SCIPY-1.18.0-LICENSE.txt",
    "puripuly_heart/data/licenses/PYTHON-3.14.10-LICENSE.txt",
    "puripuly_heart/data/licenses/DART-BRIDGE-1.11.0-LICENSE.txt",
    "puripuly_heart/data/licenses/GRANITE-SPEECH-5.0-LICENSE.txt",
    "puripuly_heart/data/licenses/GRANITE-SPEECH-5.0-NOTICE.txt",
    "puripuly_heart/data/licenses/GIGAAM-V4-LICENSE.txt",
    "puripuly_heart/data/licenses/TRANSCRIBE-CPP-LICENSE.txt",
    "puripuly_heart/data/licenses/TRANSCRIBE-CPP-GGML-LICENSE.txt",
    "puripuly_heart/data/licenses/TRANSCRIBE-CPP-MINIZ-LICENSE.txt",
    "puripuly_heart/data/licenses/TRANSCRIBE-CPP-SILERO-VAD-LICENSE.txt",
    "scipy/_lib/_uarray/LICENSE",
    "scipy/fft/_duccfft/LICENSE.md",
    "scipy/integrate/LICENSE_DOP",
    "scipy/spatial/qhull_src/COPYING_QHULL.txt",
    f"zeroconf-{_ZEROCONF_VERSION}.dist-info/licenses/COPYING",
    "onnxruntime/LICENSE",
    "onnxruntime/ThirdPartyNotices.txt",
    "sherpa_onnx-2.0.3.dist-info/licenses/LICENSE",
    "sounddevice-0.5.5.dist-info/licenses/LICENSE",
    "charset_normalizer-3.4.4.dist-info/licenses/LICENSE",
    "cffi-2.0.0.dist-info/licenses/AUTHORS",
    "cffi-2.0.0.dist-info/licenses/LICENSE",
    "hf_xet-1.7.1.dist-info/licenses/LICENSE",
    "hf_xet-1.7.1.dist-info/sboms/hf_xet.cyclonedx.json",
    "mecab_python3-1.0.12.dist-info/licenses/AUTHORS",
    "mecab_python3-1.0.12.dist-info/licenses/COPYING",
    "pypinyin-0.55.0.dist-info/licenses/LICENSE.txt",
    "regex-2026.12.6.dist-info/licenses/LICENSE.txt",
    "pyaudiowpatch-0.2.12.8.dist-info/licenses/LICENSE.txt",
    "msgpack-1.2.3.dist-info/licenses/COPYING",
    "oauthlib-4.0.1.dist-info/licenses/LICENSE",
    "pyasn1-0.6.5.dist-info/licenses/LICENSE.rst",
    "pydantic-2.14.4.dist-info/licenses/LICENSE",
    "pydantic_core-2.50.5.dist-info/licenses/LICENSE",
    "pydantic_core-2.50.5.dist-info/sboms/pydantic-core.cyclonedx.json",
    "python_osc-1.10.3.dist-info/METADATA",
    "puri_scroll-0.2.0.dist-info/licenses/LICENSE",
    "psutil-7.2.2.dist-info/LICENSE",
    "pyyaml-6.0.4.dist-info/licenses/LICENSE",
    "truststore-0.10.5.dist-info/licenses/LICENSE",
)
SOXR_MANIFEST_PARTS = ("build", "soxr-release-inputs", "manifest.json")
SOXR_COMPLIANCE_PARTS = ("third_party", "soxr")
SOXR_LICENSE_FILENAME = "COPYING.LGPL-2.1.txt"
SOXR_BUNDLE_MANIFEST_ENTRY = "manifest.json"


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


def _package_relative(package_dir: Path, relative: str) -> Path:
    parts = [part for part in relative.replace("\\", "/").split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        raise RuntimeError(f"packaged payload path escapes the package: {relative!r}")
    return package_dir.joinpath(*parts)


def verify_packaged_license_payloads(
    package_dir: Path,
    *,
    application_root: str = "",
    dependency_root: str = "",
    license_paths: Sequence[str] | None = None,
) -> list[dict[str, object]]:
    root = Path(package_dir).resolve()
    if not root.is_dir():
        raise RuntimeError(f"packaged application directory not found: {package_dir}")
    if license_paths is None:
        license_paths = PACKAGED_LICENSE_PATHS
    verified: list[dict[str, object]] = []
    for relative in license_paths:
        area_root = application_root if relative.startswith("puripuly_heart/") else dependency_root
        located_relative = "/".join(part for part in (area_root, relative) if part)
        path = _package_relative(root, located_relative)
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(root)
        except OSError, ValueError:
            raise RuntimeError(
                f"packaged upstream license payload not found: {located_relative}"
            ) from None
        if not resolved.is_file() or path.is_symlink():
            raise RuntimeError(f"packaged upstream license payload not found: {located_relative}")
        payload = resolved.read_bytes()
        if not payload.strip():
            raise RuntimeError(f"packaged upstream license payload is empty: {located_relative}")
        verified.append(
            {
                "path": located_relative.replace("\\", "/"),
                "size": len(payload),
            }
        )
    return verified


def _verify_source(
    archive: zipfile.ZipFile,
    bundle_manifest: dict[str, object],
    sources: list[dict[str, object]],
    expected: _SourceIdentity,
) -> None:
    filename = expected.filename
    label = expected.version_key.removesuffix("_version")
    candidates = [source for source in sources if source.get("name") == expected.name]
    if (
        bundle_manifest.get(expected.version_key) != expected.version
        or len(candidates) != 1
        or candidates[0]["filename"] != filename
        or candidates[0].get("url") != expected.url
        or candidates[0].get("sha256") != expected.sha256
    ):
        raise RuntimeError(
            f"soxr source bundle does not identify locked {label} source: {filename}"
        )
    if candidates[0].get("modifications"):
        raise RuntimeError(f"soxr source bundle declares unexpected {label} modifications")
    try:
        with archive.open(filename) as stream:
            actual_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    except zipfile.BadZipFile as exc:
        raise RuntimeError(f"soxr source bundle has a corrupt {label} archive: {filename}") from exc
    if actual_sha256 != expected.sha256:
        raise RuntimeError(f"soxr source bundle {label} SHA-256 mismatch: {filename}")


def verify_soxr_packaging(
    package_dir: Path,
    repo_root: Path,
    manifest_path: Path | None = None,
) -> dict[str, object]:
    root = Path(repo_root).resolve()
    package_root = Path(package_dir).resolve()
    if not package_root.is_dir():
        raise RuntimeError(f"packaged application directory not found: {package_dir}")
    manifest = (
        Path(manifest_path).resolve()
        if manifest_path is not None
        else root.joinpath(*SOXR_MANIFEST_PARTS)
    )
    if not manifest.is_file():
        raise RuntimeError(f"prepared soxr release inputs manifest not found: {manifest}")
    try:
        manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise RuntimeError(f"soxr release inputs manifest is not valid JSON: {manifest}") from exc
    bundle_field = (
        manifest_payload.get("third_party_source_bundle_path")
        if isinstance(manifest_payload, dict)
        else None
    )
    if not bundle_field or not str(bundle_field).strip():
        raise RuntimeError(
            "soxr release inputs manifest is missing the third-party source bundle path"
        )
    compliance_dir = package_root.joinpath(*SOXR_COMPLIANCE_PARTS)
    bundle_path = compliance_dir / Path(str(bundle_field).strip()).name
    if not bundle_path.is_file():
        raise RuntimeError(f"packaged soxr source bundle not found: {bundle_path}")
    try:
        archive = zipfile.ZipFile(bundle_path)
    except zipfile.BadZipFile as exc:
        raise RuntimeError(
            f"soxr third-party source bundle is not a valid zip: {bundle_path}"
        ) from exc
    with archive:
        entries = archive.namelist()
        if SOXR_BUNDLE_MANIFEST_ENTRY not in entries:
            raise RuntimeError("soxr third-party source bundle is missing manifest.json")
        try:
            bundle_manifest = json.loads(archive.read(SOXR_BUNDLE_MANIFEST_ENTRY).decode("utf-8"))
        except ValueError as exc:
            raise RuntimeError("soxr third-party source bundle manifest is not valid JSON") from exc
        sources = bundle_manifest.get("sources") if isinstance(bundle_manifest, dict) else None
        if not isinstance(sources, list) or not sources:
            raise RuntimeError("soxr third-party source bundle manifest is missing source entries")
        validated_sources: list[dict[str, object]] = []
        for source in sources:
            filename = str(source.get("filename", "")).strip() if isinstance(source, dict) else ""
            if not filename:
                raise RuntimeError(
                    "soxr third-party source bundle manifest contains a blank source filename"
                )
            if filename not in entries:
                raise RuntimeError(
                    f"soxr third-party source bundle is missing source archive: {filename}"
                )
            validated_sources.append({"filename": filename})
        for expected in (_SOXR_SOURCE, _LIBSOXR_SOURCE, _ZEROCONF_SOURCE):
            _verify_source(archive, bundle_manifest, sources, expected)
    packaged_license = compliance_dir / SOXR_LICENSE_FILENAME
    if not packaged_license.is_file():
        raise RuntimeError(f"packaged soxr LGPL license text not found: {packaged_license}")
    return {
        "bundle": {
            "filename": bundle_path.name,
            "size": bundle_path.stat().st_size,
            "sources": validated_sources,
        },
        "compliance": {
            "license": SOXR_LICENSE_FILENAME,
            "bundle": bundle_path.name,
        },
    }

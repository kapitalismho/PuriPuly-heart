from __future__ import annotations

import hashlib
import json
import tomllib
import zipfile
from pathlib import Path

import pytest

from puripuly_heart.release_evidence import release_identity as identity
from tests.helpers.native_pe import write_pe
from tests.helpers.paths import REPO_ROOT


@pytest.mark.parametrize(
    "version,product,error",
    [
        ("2.6.1.0", "Unrelated Product", "ProductName mismatch"),
        ("9.9.9.0", identity.PRODUCT_NAME, "binary ProductVersion mismatch"),
    ],
)
def test_rejects_wrong_pe_product_metadata(
    tmp_path: Path, version: str, product: str, error: str
) -> None:
    executable = write_pe(
        tmp_path / "PuriPulyHeart.exe",
        version=version,
        metadata={"ProductName": product, "ProductVersion": "2.6.1"},
    )
    with pytest.raises(RuntimeError, match=error):
        identity.verify_pe_product_metadata(executable, expected_version="2.6.1")


@pytest.fixture
def soxr_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    package = tmp_path / "package"
    inputs = repo / "build" / "soxr-release-inputs"
    inputs.mkdir(parents=True)
    fake_sources = []
    for attribute, payload in (
        ("_SOXR_SOURCE", b"locked wrapper source archive"),
        ("_LIBSOXR_SOURCE", b"locked libsoxr source archive"),
        ("_ZEROCONF_SOURCE", b"locked zeroconf source archive"),
    ):
        expected = getattr(identity, attribute)
        expected = expected._replace(sha256=hashlib.sha256(payload).hexdigest())
        monkeypatch.setattr(identity, attribute, expected)
        fake_sources.append((expected, payload))
    bundle_path = inputs / "fake-source-bundle.zip"
    with zipfile.ZipFile(bundle_path, "w") as archive:
        archive.writestr(
            "manifest.json",
            json.dumps(
                {
                    **{item.version_key: item.version for item, _ in fake_sources},
                    "sources": [
                        {
                            "name": item.name,
                            "filename": item.filename,
                            "url": item.url,
                            "sha256": item.sha256,
                            "modifications": [],
                        }
                        for item, _ in fake_sources
                    ],
                }
            ),
        )
        for item, payload in fake_sources:
            archive.writestr(item.filename, payload)
    (inputs / "manifest.json").write_text(
        json.dumps(
            {"third_party_source_bundle_path": "build/soxr-release-inputs/fake-source-bundle.zip"}
        ),
        encoding="utf-8",
    )
    compliance = package / "third_party" / "soxr"
    compliance.mkdir(parents=True, exist_ok=True)
    (compliance / "COPYING.LGPL-2.1.txt").write_bytes(b"fake-lgpl")
    (compliance / bundle_path.name).write_bytes(bundle_path.read_bytes())
    return repo, package


def test_verify_packaged_licenses_accepts_matching_tree_and_bundle(
    soxr_fixture, monkeypatch
) -> None:
    repo, package = soxr_fixture
    first = package / "nested" / "FIRST.txt"
    first.parent.mkdir(parents=True)
    first.write_bytes(b"first-license")
    second = package / "SECOND.txt"
    second.write_bytes(b"second-license")
    monkeypatch.setattr(
        identity,
        "PACKAGED_LICENSE_PATHS",
        ("nested\\FIRST.txt", "SECOND.txt"),
    )

    payloads = identity.verify_packaged_license_payloads(package)
    summary = identity.verify_soxr_packaging(package, repo)

    assert len(payloads) == 2
    assert summary["bundle"]["filename"] == "fake-source-bundle.zip"
    assert [source["filename"] for source in summary["bundle"]["sources"]] == [
        identity._SOXR_SOURCE.filename,
        identity._LIBSOXR_SOURCE.filename,
        identity._ZEROCONF_SOURCE.filename,
    ]
    assert summary["compliance"] == {
        "license": "COPYING.LGPL-2.1.txt",
        "bundle": "fake-source-bundle.zip",
    }


@pytest.mark.parametrize(
    ("name", "source"), [("soxr", identity._SOXR_SOURCE), ("zeroconf", identity._ZEROCONF_SOURCE)]
)
def test_qualified_source_matches_release_lock(name: str, source: identity._SourceIdentity) -> None:
    with (REPO_ROOT / "uv.lock").open("rb") as lock:
        package = next(p for p in tomllib.load(lock)["package"] if p["name"] == name)
    assert (
        package["version"],
        package["sdist"]["url"],
        package["sdist"]["hash"],
    ) == (source.version, source.url, f"sha256:{source.sha256}")


def test_verify_soxr_packaging_accepts_detached_release(tmp_path, soxr_fixture) -> None:
    repo, package = soxr_fixture
    detached_manifest = tmp_path / "release-inputs.json"
    repo.joinpath(*identity.SOXR_MANIFEST_PARTS).rename(detached_manifest)
    detached_root = tmp_path / "not-a-checkout"

    summary = identity.verify_soxr_packaging(package, detached_root, detached_manifest)

    assert {item["filename"] for item in summary["bundle"]["sources"]} == {
        identity._SOXR_SOURCE.filename,
        identity._LIBSOXR_SOURCE.filename,
        identity._ZEROCONF_SOURCE.filename,
    }


def test_verify_packaged_licenses_rejects_missing_or_empty_payload(tmp_path, monkeypatch) -> None:
    package = tmp_path / "package"
    package.mkdir()
    (package / "KEPT.txt").write_bytes(b"kept-license")
    monkeypatch.setattr(
        identity,
        "PACKAGED_LICENSE_PATHS",
        ("KEPT.txt", "MISSING.txt"),
    )

    with pytest.raises(RuntimeError, match="not found"):
        identity.verify_packaged_license_payloads(package)

    (package / "MISSING.txt").write_bytes(b" \r\n\t")
    with pytest.raises(RuntimeError, match="is empty"):
        identity.verify_packaged_license_payloads(package)


def test_verify_packaged_licenses_rejects_path_resolving_outside_package(
    tmp_path, monkeypatch
) -> None:
    package = tmp_path / "package"
    package.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "LICENSE.txt").write_bytes(b"outside-license")
    linked = package / "linked"
    try:
        linked.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    monkeypatch.setattr(identity, "PACKAGED_LICENSE_PATHS", ("linked/LICENSE.txt",))

    with pytest.raises(RuntimeError, match="not found"):
        identity.verify_packaged_license_payloads(package)


@pytest.mark.parametrize("attribute", ["_SOXR_SOURCE", "_LIBSOXR_SOURCE", "_ZEROCONF_SOURCE"])
def test_verify_soxr_packaging_rejects_missing_sources(soxr_fixture, attribute: str) -> None:
    missing = getattr(identity, attribute).filename
    repo, package = soxr_fixture
    bundle_path = package / "third_party" / "soxr" / "fake-source-bundle.zip"
    with zipfile.ZipFile(bundle_path) as archive:
        stored = {name: archive.read(name) for name in archive.namelist() if name != missing}
    with zipfile.ZipFile(bundle_path, "w") as archive:
        for name, payload in stored.items():
            archive.writestr(name, payload)
    with pytest.raises(RuntimeError, match="missing"):
        identity.verify_soxr_packaging(package, repo)


@pytest.mark.parametrize("attribute", ["_SOXR_SOURCE", "_LIBSOXR_SOURCE", "_ZEROCONF_SOURCE"])
def test_verify_soxr_packaging_rejects_wrong_archive_bytes(soxr_fixture, attribute: str) -> None:
    source = getattr(identity, attribute)
    repo, package = soxr_fixture
    bundle_path = package / "third_party" / "soxr" / "fake-source-bundle.zip"
    with zipfile.ZipFile(bundle_path) as archive:
        stored = {name: archive.read(name) for name in archive.namelist()}
    stored[source.filename] = b"different source archive under the right name"
    with zipfile.ZipFile(bundle_path, "w") as archive:
        for name, payload in stored.items():
            archive.writestr(name, payload)
    with pytest.raises(
        RuntimeError, match=f"{source.version_key.removesuffix('_version')} SHA-256 mismatch"
    ):
        identity.verify_soxr_packaging(package, repo)


@pytest.mark.parametrize(
    "change",
    [
        "remove-source-row",
        "self-declared-sha",
        "corrupt-zip",
        "corrupt-zeroconf-member",
        "claimed-wrapper-patch",
    ],
)
def test_verify_soxr_packaging_rejects_untrusted_source_identity(soxr_fixture, change: str) -> None:
    repo, package = soxr_fixture
    bundle_path = package / "third_party" / "soxr" / "fake-source-bundle.zip"
    if change == "corrupt-zip":
        bundle_path.write_bytes(b"not a zip")
        error = "not a valid zip"
    elif change == "corrupt-zeroconf-member":
        payload = bundle_path.read_bytes()
        damaged = payload.replace(
            b"locked zeroconf source archive", b"Xocked zeroconf source archive", 1
        )
        bundle_path.write_bytes(damaged)
        error = "corrupt zeroconf archive"
    else:
        with zipfile.ZipFile(bundle_path) as archive:
            stored = {name: archive.read(name) for name in archive.namelist()}
        manifest = json.loads(stored["manifest.json"])
        source = manifest["sources"][-1]
        if change == "claimed-wrapper-patch":
            manifest["sources"][0]["modifications"] = ["external.patch"]
        elif change == "remove-source-row":
            manifest["sources"].remove(source)
        else:
            replacement = b"self-declared replacement archive"
            source["sha256"] = hashlib.sha256(replacement).hexdigest()
            stored[source["filename"]] = replacement
        stored["manifest.json"] = json.dumps(manifest)
        with zipfile.ZipFile(bundle_path, "w") as archive:
            for name, payload in stored.items():
                archive.writestr(name, payload)
        error = (
            "declares unexpected soxr modifications"
            if change == "claimed-wrapper-patch"
            else "does not identify locked zeroconf source"
        )
    with pytest.raises(RuntimeError, match=error):
        identity.verify_soxr_packaging(package, repo)


def test_verify_soxr_packaging_rejects_missing_packaged_license(soxr_fixture) -> None:
    repo, package = soxr_fixture
    (package / "third_party" / "soxr" / "COPYING.LGPL-2.1.txt").unlink()

    with pytest.raises(RuntimeError):
        identity.verify_soxr_packaging(package, repo)

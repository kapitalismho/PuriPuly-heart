from __future__ import annotations

from pathlib import Path

import pytest

from scripts.release import release_identity as identity
from tests.helpers.native_pe import write_pe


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


def test_packaged_license_must_exist_and_have_text(tmp_path: Path) -> None:
    paths = ("app/notices.txt", "LICENSE.runtime.txt")
    (tmp_path / "app").mkdir()
    (tmp_path / paths[0]).write_text("notice", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not found: LICENSE.runtime.txt"):
        identity.verify_packaged_license_payloads(tmp_path, paths)
    (tmp_path / paths[1]).write_text(" \n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="empty: LICENSE.runtime.txt"):
        identity.verify_packaged_license_payloads(tmp_path, paths)

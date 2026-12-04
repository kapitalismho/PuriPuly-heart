from __future__ import annotations

import hashlib
from pathlib import Path

from tests.helpers.paths import REPO_ROOT as ROOT

FONT_SOURCE_RELATIVE_DIR = Path("src/puripuly_heart/data/fonts")
NOTO_CJK_PROVENANCE_RELATIVE_DIR = Path("third_party/noto-sans-cjk")
NOTO_SANS_PROVENANCE_RELATIVE_DIR = Path("third_party/noto-sans")


def _read(relative_path: str | Path) -> str:
    return (ROOT / relative_path).read_text(encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_provenance(provenance_dir: Path, artifacts: tuple[tuple[str, int, str], ...]) -> None:
    checksum_lines = []
    for name, size, digest in artifacts:
        font_path = ROOT / FONT_SOURCE_RELATIVE_DIR / name
        assert font_path.is_file(), name
        assert font_path.stat().st_size == size, name
        assert _sha256(font_path) == digest, name
        checksum_lines.append(f"{digest}  {name}\n")
    assert _read(provenance_dir / "SHA256SUMS.txt") == "".join(checksum_lines)


def test_vendored_noto_sans_cjk_medium_ttc_matches_recorded_provenance() -> None:
    _assert_provenance(
        NOTO_CJK_PROVENANCE_RELATIVE_DIR,
        (
            (
                "NotoSansCJK-Medium.ttc",
                18_354_360,
                "197d5e1e019faca33a4d55931c7d68b8056f3b97cb862049f5cb8de9efdfb8ce",
            ),
        ),
    )


def test_vendored_noto_sans_medium_ttfs_match_recorded_provenance() -> None:
    _assert_provenance(
        NOTO_SANS_PROVENANCE_RELATIVE_DIR,
        (
            (
                "NotoSans-Medium.ttf",
                431_176,
                "220e74546aee1b9a17cd50025dd917a064d0224e653f562287446c2328e4160b",
            ),
            (
                "NotoSansArabic-Medium.ttf",
                142_328,
                "a66dfdfd2fd345d500a8f169d07297eb29fc683938c61d6bdd5717cafca86d51",
            ),
            (
                "NotoSansDevanagari-Medium.ttf",
                184_468,
                "bf141458ba69442b40126ec3ae083289dd3ca54bae43d5cbc6e27a59a8cfdc44",
            ),
            (
                "NotoSansThai-Medium.ttf",
                20_868,
                "043a0473caaca159557b0965709cbef586125167771e7714cc7163960175d2f9",
            ),
        ),
    )

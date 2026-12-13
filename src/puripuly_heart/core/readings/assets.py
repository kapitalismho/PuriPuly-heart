from __future__ import annotations

import hashlib
import stat
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from puripuly_heart.config.paths import default_models_dir
from puripuly_heart.core.model_download_sources import prefers_china_mirrors

READING_DICTIONARY_ID = "unidic-lite-1.0.8"


@dataclass(frozen=True, slots=True)
class DictionaryArchive:
    url: str
    size: int
    sha256: str
    prefix: str
    files: tuple[tuple[str, int, str], ...]
    mirrors: tuple[str, ...] = ()

    def download_urls(self, locale: str | None) -> tuple[str, ...]:
        if prefers_china_mirrors(locale):
            return (*self.mirrors, self.url)
        return (self.url, *self.mirrors)


_UNIDIC_LITE_PATH = (
    "packages/55/2b/8cf7514cb57d028abcef625afa847d60ff1ffbf0049c36b78faa7c35046f/"
    "unidic-lite-1.0.8.tar.gz"
)

UNIDIC_LITE = DictionaryArchive(
    url=f"https://files.pythonhosted.org/{_UNIDIC_LITE_PATH}",
    size=47356746,
    sha256="db9d4572d9fdd4d00a97949d4b0741ec480ee05a7e7e2e32f547500dae27b245",
    prefix="unidic-lite-1.0.8/unidic_lite/dicdir/",
    files=(
        ("AUTHORS", 22, "a05bfdd3a9db36d9c64495f4a3d1824d05b95fbb4fc6dc07c660e91bc191c481"),
        ("BSD", 1515, "7917ecfaf95a5ba7b4f45aa9a845ac931d79c90f39b7e711442dbc21c612560f"),
        ("COPYING", 195, "178ffb7cbc2beadb0b87a14497e58222b484076ba7cfc8938a07ac7627fa22c4"),
        ("char.bin", 262496, "dd31396563d8924645b80fd3c9aa7b13ca089d7748f25553a1d6bc3f9b511ae8"),
        ("dicrc", 1444, "fcd17f35752de1417859a15e2e1f043d666da03f36dc632e8c0ed46887883a59"),
        (
            "matrix.bin",
            71544726,
            "88fb99efe1075d9b8b40e01bb2751e4095f1612618f2490af776eb5ed39190a9",
        ),
        ("mecabrc", 62, "72021ae17e5680bb4bb3b570e7e792b567e4c6758c7b17b39fbc7c8c499229b3"),
        ("sys.dic", 187680870, "122c4c91f026bf4b65bbe2dfd8b9f8eeb6ab56d8eb2a7287a68bca75708ba513"),
        ("unk.dic", 5475, "e3b92803feeb6c2712c796b905317ec192a59729d2c1e92b2728d454169541c4"),
        ("version", 6, "9f6271951edca02e0c8a669a79930626717b77f0443ad8a327b93a52e4194829"),
    ),
    mirrors=(
        f"https://pypi.tuna.tsinghua.edu.cn/{_UNIDIC_LITE_PATH}",
        f"https://mirrors.aliyun.com/pypi/{_UNIDIC_LITE_PATH}",
    ),
)


class DictionaryAssetError(RuntimeError):
    def __init__(self, message: str, failure_code: str) -> None:
        super().__init__(message)
        self.failure_code = failure_code


def japanese_dictionary_dir(model_root: Path | None = None) -> Path:
    return (model_root or default_models_dir()) / READING_DICTIONARY_ID


@lru_cache(maxsize=32)
def _digest(path: Path, signature: tuple[int, ...]) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_dictionary(directory: Path, spec: DictionaryArchive) -> None:
    for name, size, expected in spec.files:
        path = directory / name
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise DictionaryAssetError("Dictionary file size mismatch", "file_size_mismatch")
        signature = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        if _digest(path, signature) != expected:
            raise DictionaryAssetError("Dictionary file checksum mismatch", "checksum_failed")

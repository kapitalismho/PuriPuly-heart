from __future__ import annotations

import base64
import csv
import hashlib

import pytest

from puripuly_heart.release_evidence.native_distribution import stage_mecab_runtime


@pytest.mark.parametrize("tampered", [False, True])
def test_stage_mecab_places_only_the_verified_dll_beside_its_extension(tmp_path, tampered):
    dll = tmp_path / "lib/site-packages/MeCab/libmecab.dll"
    dll.parent.mkdir(parents=True)
    data = b"wheel-payload"
    dll.write_bytes(b"not the wheel" if tampered else data)
    destination = tmp_path / "MeCab/libmecab.dll"
    destination.parent.mkdir()
    record = tmp_path / "mecab_python3-1.0.12.dist-info/RECORD"
    record.parent.mkdir()
    digest = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip(
        "="
    )
    record.write_text(
        f"lib/site-packages/MeCab/libmecab.dll,{digest},{len(data)}\n{record.parent.name}/RECORD,,\n",
        encoding="utf-8",
    )
    if tampered:
        with pytest.raises(ValueError, match="RECORD"):
            stage_mecab_runtime(tmp_path)
        assert not destination.exists() and dll.exists()
    else:
        stage_mecab_runtime(tmp_path)
        assert destination.read_bytes() == data and not dll.exists()
        with record.open(encoding="utf-8", newline="") as stream:
            assert list(csv.reader(stream)) == [
                ["MeCab/libmecab.dll", digest, str(len(data))],
                [f"{record.parent.name}/RECORD", "", ""],
            ]

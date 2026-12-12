from __future__ import annotations

import ctypes
import sys
from pathlib import Path


def compile_reading_dictionary(root: Path, *, today_kana: str = "キョウ") -> Path:
    import MeCab

    root.mkdir(parents=True, exist_ok=True)
    (root / "mecabrc").touch()
    for name, data in {
        "dicrc": "cost-factor = 800\nbos-feature = BOS/EOS\neval-size = 1\nunk-eval-size = 1\nconfig-charset = utf-8\n",
        "char.def": "DEFAULT 0 0 1\nSPACE 0 1 0\n0x000A SPACE\n0x000D SPACE\n0x0020 SPACE\n",
        "unk.def": "DEFAULT,0,0,100,*\nSPACE,0,0,100,*\n",
        "matrix.def": "1 1\n0 0 0\n",
    }.items():
        (root / name).write_text(data, encoding="utf-8")
    words = {
        "今日": today_kana,
        "日本": "ニッポン",
        "語": "ゴ",
        "食べる": "タベル",
        "東京": "トウキョウ",
        "学校": "ガッコウ",
    }
    (root / "words.csv").write_text(
        "".join(
            f"{word},0,0,-1000," + ",".join(["*"] * 17 + [kana] + ["*"] * 8) + "\n"
            for word, kana in words.items()
        ),
        encoding="utf-8",
    )
    library = (
        Path(MeCab.__file__).with_name("libmecab.dll")
        if sys.platform == "win32"
        else Path(MeCab._MeCab.__file__)
    )
    compile_dictionary = ctypes.CDLL(str(library)).mecab_dict_index
    compile_dictionary.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    compile_dictionary.restype = ctypes.c_int
    args = [
        b"mecab-dict-index",
        b"-d",
        str(root).encode(),
        b"-o",
        str(root).encode(),
        b"-f",
        b"utf-8",
        b"-t",
        b"utf-8",
    ]
    assert compile_dictionary(len(args), (ctypes.c_char_p * len(args))(*args)) == 0
    return root

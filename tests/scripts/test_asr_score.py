import pytest

from benchmarks.asr.score import accuracy


@pytest.mark.parametrize(
    ("language", "reference", "hypothesis", "expected"),
    [
        ("en", "Go go home", "go home", (3, 1)),
        ("en", "go home", "GO go home!", (2, 1)),
        ("en", "a b c d e", "a c d f e", (5, 2)),
        ("en", "no shared words", "different", (3, 3)),
        ("en", "", "extra words", (0, 2)),
        ("ja", "朝、東京の駅へ。", "朝 京の新駅へ", (6, 2)),
        ("ja", "ｶﾞｯｺｳ", "ガッコウ。", (4, 0)),
        ("ja", "春です", "。", (3, 3)),
    ],
)
def test_accuracy_keeps_reference_units_and_edits(language, reference, hypothesis, expected):
    assert accuracy(reference, hypothesis, language) == expected

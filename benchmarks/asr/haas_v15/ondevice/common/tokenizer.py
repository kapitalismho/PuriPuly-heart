"""The SentencePiece tokenizer as JSON, for runtimes that encode text (``tokenizer.json``).

A custom vocabulary is boosted as token sequences, so a runtime turns each word into the
tokens the model writes it with, as SentencePiece does: normalise (its precompiled
normalisation table), mark word starts, then BPE merges in score order, with unknown
characters as their UTF-8 bytes. Everything that takes is here:

    model_type            "bpe"
    pieces                [[piece, score, type], ...] in id order; type is one of
                          normal, unknown, control or byte (others are refused)
    add_dummy_prefix      whether a word-start mark is added before the text
    remove_extra_whitespaces
    escape_whitespaces    whether spaces are written as the word-start mark
    precompiled_charsmap  the normalisation table (base64; SentencePiece's own format:
                          a uint32 trie size, a Darts double-array trie, the strings)
"""

from __future__ import annotations

import base64


def tokenizer_json(serialized_model: bytes) -> dict:
    """The tokenizer description of a serialized SentencePiece model (BPE only)."""
    from sentencepiece import sentencepiece_model_pb2 as pb

    model = pb.ModelProto()
    model.ParseFromString(serialized_model)
    model_type = pb.TrainerSpec.ModelType.Name(model.trainer_spec.model_type).lower()
    if model_type != "bpe":
        raise ValueError(f"only BPE tokenizers are exported, this one is {model_type}")
    types = [pb.ModelProto.SentencePiece.Type.Name(p.type).lower() for p in model.pieces]
    # What the runtimes' text encoders do not reproduce is refused here.
    if unsupported := sorted(set(types) - {"normal", "unknown", "control", "byte"}):
        raise ValueError(f"pieces of type {', '.join(unsupported)} are not supported")
    if not model.trainer_spec.byte_fallback or model.trainer_spec.treat_whitespace_as_suffix:
        raise ValueError("only tokenizers with byte fallback and word-start marks are supported")
    normalizer = model.normalizer_spec
    return {
        "model_type": model_type,
        "pieces": [[p.piece, p.score, t] for p, t in zip(model.pieces, types, strict=True)],
        "add_dummy_prefix": normalizer.add_dummy_prefix,
        "remove_extra_whitespaces": normalizer.remove_extra_whitespaces,
        "escape_whitespaces": normalizer.escape_whitespaces,
        "precompiled_charsmap": base64.b64encode(normalizer.precompiled_charsmap).decode(),
    }

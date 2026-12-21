"""Code shared by the on-device converters and their Python runners.

    runtime.py    what a runner needs besides its models, in NumPy only: the log-mel
                  frontend, the detokenizer, the voiceprint check and long-audio cuts
    decoder.py    ``decoder.bin`` (the prediction network and joint as plain float32
                  weights): its format, its writer, and greedy TDT decoding in NumPy
    export.py     for the converters (PyTorch): the files every model directory holds
                  besides its models, the speaker network, and the decoder as
                  traceable modules for a converter that writes it as graphs
    tokenizer.py  the SentencePiece model as ``tokenizer.json``

``runtime.py`` and ``decoder.py`` import neither PyTorch nor NeMo.
"""

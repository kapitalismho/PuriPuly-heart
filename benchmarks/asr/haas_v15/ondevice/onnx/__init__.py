"""Haas ASR on ONNX Runtime (Windows, Linux, macOS, Android: wherever ONNX Runtime runs).

Converts a Haas ``.nemo`` checkpoint into a self-contained ONNX model directory
(``ondevice.onnx.convert``) and runs offline, long-form, focus-mode, custom-vocabulary,
and buffered-streaming transcription via ``onnxruntime`` (``ondevice.onnx.run``) without
PyTorch or NeMo at inference time.
"""

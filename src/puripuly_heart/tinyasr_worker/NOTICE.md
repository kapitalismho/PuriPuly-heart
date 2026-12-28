# PuriPuly Heart TinyASR development build

PuriPuly Heart and the new Windows worker integration are AGPL-3.0-or-later.
Upstream https://github.com/kapitalismho/PuriPuly-heart/tree/f4adab39678bddffaf825f32efb4880b21a14d60
The modified source is in this checkout on feat/tinyasr-local-asr, including
src/puripuly_heart/tinyasr_worker and core. No public build is published.

TinyASR 0.1.0 by dkaraush, GPL-3.0-or-later.
https://github.com/dkaraush/tinyasr
Exact crate source https://crates.io/api/v1/crates/tinyasr/0.1.0/download
Cargo.lock records the registry SHA-256. Use cargo build --release --locked
in the worker directory and place the executable beside PuriPulyHeartCore.exe.

TelegramMessenger TinyASR model files, GPL-3.0 per the model card.
https://huggingface.co/TelegramMessenger/TinyASR/tree/7a22af6ecb5b28aab96afb92be6b528b079a4d7d/models
Unmodified INT4 archives zh, en-es-it-pt, ja, ko. The worker verifies their
SHA-256 values in src/main.rs before decompression and checks the bundled Silero VAD.
The existing data/THIRD_PARTY_NOTICES.txt and data/licenses cover upstream assets.
The package includes the GPLv3 and AGPLv3 texts. The engine runs in a separate
process. GPLv3 and AGPLv3 section 13 allow combination under their stated terms.
Before any distribution supply all corresponding source, notices, modifications
and build instructions, and review third-party and model source obligations.
This local test directory is not a redistribution bundle.

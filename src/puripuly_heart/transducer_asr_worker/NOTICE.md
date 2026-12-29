# PuriPuly Heart Transducer ASR Worker notices

The transducer ASR worker and its integration are part of PuriPuly Heart and are
licensed under AGPL-3.0-or-later. The upstream project and the modified source
for a release are identified by that release's corresponding source and tags.

Its TinyASR mode depends on:

- `tinyasr` 0.1.0 (GPL-3.0-or-later), upstream
  https://github.com/dkaraush/tinyasr . The exact crate archive is
  https://crates.io/api/v1/crates/tinyasr/0.1.0/download and its registry
  checksum is recorded in `Cargo.lock`. Build with `cargo build --release
  --locked` in this directory. The GNU GPL version 3 text is in
  `../data/licenses/RUST-CRATES.txt`.
- The `TelegramMessenger/TinyASR` model files at revision
  `7a22af6ecb5b28aab96afb92be6b528b079a4d7d`
  (https://huggingface.co/TelegramMessenger/TinyASR). The model card license
  field is `gpl-3.0`; the upstream tinyasr README states that the library and
  its model files are licensed under GNU GPL v3.0 or later. The 19 pinned
  archives, their byte sizes and SHA-256 values are listed in
  `../data/licenses/TINYASR-NOTICE.txt` and
  `../data/THIRD_PARTY_NOTICES.txt`.

The archives are downloaded on demand through the application's model manager,
not bundled with the installer. Before decompression, the worker verifies the
pinned SHA-256 of the selected archive. The worker runs as a separate process
launched by PuriPuly Heart.

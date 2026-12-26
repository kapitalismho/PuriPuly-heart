# mio 1.2.6 on Windows

The [Rust core](../../src/puripuly_heart/core/Cargo.toml) uses this patched copy because transient Windows resource exhaustion can otherwise end the core while Tokio waits on sockets. The patch retries the wait and bounds retries when waking another thread.

Compared with [upstream 1.2.6](https://github.com/tokio-rs/mio/tree/b6b7167781c1e6627d68896793782ed19d4064fe), the source changes are confined to `src/sys/windows/iocp.rs` and `src/sys/windows/selector.rs`. Examples and their manifest entries, the changelog and the lock file are omitted. The [license](LICENSE) is unchanged.

Carry the fix across upgrades until upstream covers it. The [resource exhaustion test](../../src/puripuly_heart/core/crates/app/tests/out_of_resources.rs) also catches dependency updates that bypass the patch.

# mio 1.2.6 with one repair for Windows

[mio](https://github.com/tokio-rs/mio) is the part of Tokio that waits for sockets. The Rust core uses this copy instead of the one from crates.io, through `[patch.crates-io]` in the [core's manifest](../../native/core/Cargo.toml).

Windows can be out of system resources for a moment, for example error 1450. Upstream mio returns that error from its wait, and Tokio panics, which ends the core. This copy tries again every 10 ms: without a limit while it waits for sockets, and for about one second when one thread wakes another.

In `src`, only `sys/windows/iocp.rs` and `sys/windows/selector.rs` differ from [release 1.2.6](https://github.com/tokio-rs/mio/tree/b6b7167781c1e6627d68896793782ed19d4064fe). The manifest no longer lists the examples, and they are left out with the changelog and the lock file. The [core's test](../../native/core/crates/app/tests/out_of_resources.rs) fails without the repair, also when an update of the dependencies silently brings the original back.

To update, copy the new release and repeat the change. Remove this folder once upstream repairs it. The [license](LICENSE) is upstream's.

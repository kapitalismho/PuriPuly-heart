use std::env;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(quint)");
    println!("cargo::rerun-if-env-changed=PATH");
    println!("cargo::rerun-if-env-changed=PURIPULY_REQUIRE_QUINT");
    println!("cargo::rerun-if-changed=build.rs");
    let program = if cfg!(windows) { "quint.cmd" } else { "quint" };
    let found = env::var_os("PATH").is_some_and(|path| {
        env::split_paths(&path).any(|directory| directory.join(program).is_file())
    });
    if found || env::var_os("PURIPULY_REQUIRE_QUINT").is_some_and(|value| value == "1") {
        println!("cargo::rustc-cfg=quint");
    }
}

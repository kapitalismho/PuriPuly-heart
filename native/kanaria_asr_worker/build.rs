#[cfg(windows)]
#[path = "../windows_version.rs"]
mod windows_version;

fn main() {
    #[cfg(windows)]
    {
        use std::{env, fs, path::PathBuf};
        let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is required"));
        let rc = out.join("version.rc");
        fs::write(
            &rc,
            windows_version::render_version_rc(
                env!("CARGO_PKG_VERSION"),
                "PuriPuly <3 Kanaria ASR Worker",
                "PuriPulyHeartKanariaASRWorker",
            ),
        )
        .expect("failed to write version.rc");
        println!("cargo:rerun-if-changed=build.rs");
        println!("cargo:rerun-if-changed=../windows_version.rs");
        embed_resource::compile_for(&rc, ["PuriPulyHeartKanariaASRWorker"], embed_resource::NONE)
            .manifest_optional()
            .expect("failed to embed Windows version resource");
    }
}

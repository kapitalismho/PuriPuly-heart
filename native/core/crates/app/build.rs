use std::path::{Path, PathBuf};
use std::{env, fs};

#[path = "../../../windows_version.rs"]
mod windows_version;

const ICON: &str = "../../../../src/puripuly_heart/data/icons/icon.ico";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=manifest.xml");
    println!("cargo:rerun-if-changed=../../../windows_version.rs");
    println!("cargo:rerun-if-changed={ICON}");
    let folder = PathBuf::from(env::var_os("OUT_DIR").expect("cargo names the output directory"));
    let quoted = |file: &str| {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
        format!("{:?}", path.to_str().expect("a path in UTF-8"))
    };
    for (name, description) in [
        ("PuriPulyHeartCore", "PuriPuly <3 Core"),
        ("puripuly", "PuriPuly <3 CLI"),
    ] {
        let version =
            windows_version::render_version_rc(env!("CARGO_PKG_VERSION"), description, name);
        let resources = format!(
            "#pragma code_page(65001)\r\n101 ICON {}\r\n1 24 {}\r\n{version}",
            quoted(ICON),
            quoted("manifest.xml"),
        );
        let file = folder.join(format!("{name}.rc"));
        fs::write(&file, resources).expect("the resources can be written");
        embed_resource::compile_for(&file, [name], embed_resource::NONE)
            .manifest_required()
            .expect("the resources can be embedded");
    }
}

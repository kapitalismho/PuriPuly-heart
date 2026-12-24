use std::env;
use std::fs;
use std::path::Path;

const TEXTS: &str = "../../../../src/puripuly_heart/data/i18n";
const LOCALES: [&str; 5] = ["en", "ko", "zh-CN", "ja", "ru"];
const KEYS: [&str; 4] = [
    "auth.callback.title",
    "auth.callback.line1",
    "auth.callback.line2",
    "auth.callback.line3",
];

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed={TEXTS}");
    let texts = LOCALES.map(|locale| {
        let file = fs::read_to_string(format!("{TEXTS}/{locale}.json")).expect("bundled texts");
        let file: serde_json::Value = serde_json::from_str(&file).expect("bundled texts are JSON");
        let lines =
            KEYS.map(|key| escape(file[key].as_str().expect("every language has the text")));
        (locale, lines)
    });
    let output = env::var_os("OUT_DIR").expect("cargo names the output directory");
    let source = format!("pub(crate) const TEXTS: [(&str, [&str; 4]); 5] = {texts:?};\n");
    fs::write(Path::new(&output).join("texts.rs"), source).expect("the output directory exists");

    println!("cargo::rustc-check-cfg=cfg(quint)");
    println!("cargo::rerun-if-env-changed=PATH");
    println!("cargo::rerun-if-env-changed=PURIPULY_REQUIRE_QUINT");
    let program = if cfg!(windows) { "quint.cmd" } else { "quint" };
    let found = env::var_os("PATH").is_some_and(|path| {
        env::split_paths(&path).any(|directory| directory.join(program).is_file())
    });
    if found || env::var_os("PURIPULY_REQUIRE_QUINT").is_some_and(|value| value == "1") {
        println!("cargo::rustc-cfg=quint");
    }
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#x27;")
}

use std::fs;
use std::path::Path;

use puripuly_catalog::{Base, Offered, settings_choices};
use puripuly_puri::contract;
use puripuly_settings::Settings;

fn tracked(name: &str) -> String {
    let relay =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../../services/agent-relay/src");
    let text = fs::read_to_string(relay.join(name)).expect("a tracked file");
    text.replace("\r\n", "\n")
}

#[test]
fn relay_offers_the_tools_and_contexts_this_core_has() {
    let base = Base {
        instance: "contract",
        revision: 0,
    };
    let choices = settings_choices(base, &Settings::default(), Offered::default());
    let tools = contract::tools(&choices).expect("choices for every setting");
    assert!(
        tools == tracked("app-tools.ts"),
        "app-tools.ts is out of date"
    );
    assert!(
        contract::contexts() == tracked("context-modules.ts"),
        "context-modules.ts is out of date"
    );
}

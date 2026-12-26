use puripuly_messages::schema::{document, renderer_document};

fn main() -> serde_json::Result<()> {
    println!(
        "{}",
        serde_json::to_string(&[document(), renderer_document()])?
    );
    Ok(())
}

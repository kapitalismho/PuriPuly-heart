use std::collections::BTreeMap;

use super::*;

#[derive(Deserialize)]
struct Exported {
    passphrase: String,
    file: String,
    values: BTreeMap<String, String>,
    deleted: String,
    after_delete: String,
}

fn exported(directory: &Path) -> (Exported, PathBuf) {
    let exported: Exported = serde_json::from_str(include_str!(
        "../../../../../../../protocol/values/identity/encrypted-file.json"
    ))
    .unwrap();
    let path = directory.join("secrets.json");
    fs::write(&path, &exported.file).unwrap();
    (exported, path)
}

#[test]
fn a_file_from_python_is_read_and_rewritten_byte_for_byte() {
    let directory = tempfile::tempdir().unwrap();
    let (exported, path) = exported(directory.path());
    let mut file = EncryptedFile::open(path.clone(), exported.passphrase.into()).unwrap();
    let mut entries = file.lock().unwrap();
    for (name, value) in &exported.values {
        assert_eq!(
            entries.get(name).unwrap().unwrap().expose(),
            value,
            "{name}"
        );
    }
    assert!(entries.get("never saved").unwrap().is_none());
    entries.delete(&exported.deleted).unwrap();
    drop(entries);
    assert_eq!(fs::read_to_string(path).unwrap(), exported.after_delete);
}

#[test]
fn an_unreadable_secret_is_never_a_missing_one() {
    let directory = tempfile::tempdir().unwrap();
    let (exported, path) = exported(directory.path());
    let name = &exported.deleted;

    let mut wrong = EncryptedFile::open(path.clone(), "wrong".to_owned().into()).unwrap();
    assert_eq!(
        wrong.lock().unwrap().get(name).unwrap_err().code,
        "secret_undecodable"
    );

    let mut file = EncryptedFile::open(path.clone(), exported.passphrase.into()).unwrap();
    fs::write(&path, "not-json").unwrap();
    assert_eq!(file.lock().err().unwrap().code, "secrets_file_malformed");
    fs::remove_file(&path).unwrap();
    assert_eq!(file.lock().err().unwrap().code, "secrets_file_missing");
    assert!(!path.exists());
}

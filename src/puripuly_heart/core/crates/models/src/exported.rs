use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::tempdir;
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

use crate::catalog::{Asset, Catalog, Item, Kind, Model, Package, RETIRED, Source, Unpack};
use crate::machine::Found;
use crate::place::{Place, hex, next_move, retired, tree_sha256};
use crate::receipt;
use crate::unpack::unpack;
use crate::work::Stop;

fn exported(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values/models")
        .join(name);
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn models(catalog: &Catalog) -> impl Iterator<Item = &Model> {
    catalog.items.values().filter_map(|item| match item {
        Item::Model(model) => Some(model),
        Item::Runtime(_) => None,
    })
}

fn names(sources: Vec<Source>) -> Vec<&'static str> {
    sources.into_iter().map(Source::as_str).collect()
}

fn files(files: &[Asset]) -> Value {
    files
        .iter()
        .map(|file| json!([file.path, file.bytes, file.sha256]))
        .collect()
}

#[test]
fn models_come_from_the_same_places() {
    let mut expected = exported("catalog.json");
    let policies = expected["policies"].take();
    for model in expected["models"].as_array_mut().unwrap() {
        let key = model.as_object_mut().unwrap().remove("policy").unwrap();
        let policy = &policies[key.as_str().unwrap()];
        model["sources"] = policy["sources"].clone();
        model["chosen"] = policy["chosen"].clone();
    }
    let catalog = Catalog::default();
    let order = [Source::HuggingFace, Source::ModelScope, Source::HfMirror];
    let ours: Vec<_> = models(&catalog)
        .map(|model| {
            let locales = expected["models"][0]["sources"].as_array().unwrap();
            let sources: Vec<_> = locales
                .iter()
                .map(|case| {
                    let locale = case[0].as_str().unwrap_or_default();
                    json!([case[0], names(model.sources(None, locale))])
                })
                .collect();
            let chosen: BTreeMap<_, _> = order
                .iter()
                .map(|source| (source.as_str(), names(model.sources(Some(*source), "en"))))
                .collect();
            let files: Vec<_> = model
                .files
                .iter()
                .map(|file| {
                    let urls: BTreeMap<_, _> = model
                        .sources(None, "en")
                        .into_iter()
                        .map(|source| (source.as_str(), catalog.hubs.url(model, file, source)))
                        .collect();
                    json!({
                        "path": file.path,
                        "bytes": file.bytes,
                        "sha256": file.sha256,
                        "urls": urls,
                    })
                })
                .collect();
            json!({
                "id": model.id,
                "folder": model.id,
                "files": files,
                "sources": sources,
                "chosen": chosen,
            })
        })
        .collect();
    assert_eq!(expected["models"], json!(ours));
    for (package, item) in &catalog.items {
        if let Item::Model(model) = item {
            assert_eq!(Package::from_id(model.id), Some(*package));
        }
    }
}

#[test]
fn tinyasr_packages_are_pinned_and_importable() {
    let catalog = Catalog::default();
    let mut seen_files = std::collections::BTreeSet::new();
    for &pack in puripuly_base::tinyasr::Pack::ALL {
        let package = Package::TinyAsr(pack);
        assert!(package.is_tinyasr());
        assert!(package.importable());
        assert_eq!(Package::from_id(package.id()), Some(package));
        let Item::Model(model) = catalog.items[&package] else {
            panic!("tinyasr package must be a model");
        };
        assert_eq!(model.repo, "TelegramMessenger/TinyASR");
        assert_eq!(model.revision, "7a22af6ecb5b28aab96afb92be6b528b079a4d7d");
        assert_eq!(model.files.len(), 1);
        let file = model.files[0];
        assert!(file.remote.starts_with("models/"));
        assert!(file.path.ends_with(".tzf.gz"));
        assert!(file.bytes > 0);
        assert_eq!(file.sha256.len(), 64);
        assert!(seen_files.insert(file.remote));
        assert_eq!(
            model.sources(None, "zh-CN"),
            vec![Source::HfMirror, Source::HuggingFace]
        );
        assert_eq!(
            model.sources(None, "en"),
            vec![Source::HuggingFace, Source::HfMirror]
        );
    }
}

#[test]
fn runtimes_and_retired_models_are_the_same() {
    let expected = exported("catalog.json");
    let runtimes: Vec<_> = Catalog::default()
        .items
        .into_values()
        .filter_map(|item| match item {
            Item::Runtime(runtime) => {
                let downloads: Vec<_> = runtime
                    .archives
                    .iter()
                    .map(|archive| json!([archive.url, archive.bytes, archive.sha256]))
                    .collect();
                Some(json!({
                    "folder": runtime.folder,
                    "version": runtime.version,
                    "tree_sha256": runtime.tree_sha256,
                    "downloads": downloads,
                }))
            }
            Item::Model(_) => None,
        })
        .collect();
    assert_eq!(expected["runtimes"], json!(runtimes));

    let sorted = |retired: Vec<Value>| {
        let by_id = retired
            .into_iter()
            .map(|model| (model["id"].to_string(), model));
        by_id.collect::<BTreeMap<_, _>>()
    };
    let retired = RETIRED
        .iter()
        .map(|model| json!({"id": model.id, "engine": model.engine, "files": files(model.files)}));
    assert_eq!(
        sorted(expected["retired"].as_array().unwrap().clone()),
        sorted(retired.collect())
    );
}

#[test]
fn receipts_are_written_as_before() {
    let catalog = Catalog::default();
    for case in exported("receipts.json")["written"].as_array().unwrap() {
        let id = case[0].as_str().unwrap();
        let source = Source::from_id(case[1].as_str().unwrap()).unwrap();
        let model = models(&catalog).find(|model| model.id == id).unwrap();
        let ours: Value = serde_json::from_str(&receipt::text(model, source)).unwrap();
        let theirs: Value = serde_json::from_str(case[2].as_str().unwrap()).unwrap();
        assert_eq!(ours, theirs, "{id}");
    }
}

#[test]
fn folders_are_judged_as_before() {
    let expected = exported("receipts.json");
    let small: Vec<Asset> = expected["content"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(path, text)| {
            let text = text.as_str().unwrap();
            let path: &str = path.clone().leak();
            Asset {
                path,
                remote: path,
                bytes: text.len() as u64,
                sha256: hex(Sha256::new_with_prefix(text)).leak(),
            }
        })
        .collect();
    let small: &[Asset] = small.leak();
    let catalog = Catalog::default();
    let mut states = Vec::new();
    for case in expected["folders"].as_array().unwrap() {
        let speech = case["kind"] == "speech";
        let model = models(&catalog)
            .find(|model| matches!(model.kind, Kind::Speech { .. }) == speech)
            .unwrap();
        let model = Model {
            files: small,
            ..*model
        };
        let data = tempdir().unwrap();
        let place = Place::new(data.path(), Item::Model(model));
        for (path, text) in case["files"].as_object().unwrap() {
            let path = place.installed().join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            match text.as_str() {
                Some(text) => fs::write(path, text).unwrap(),
                None => fs::create_dir(path).unwrap(),
            }
        }
        if let Some(text) = case["receipt"].as_str() {
            fs::create_dir_all(place.installed()).unwrap();
            fs::write(place.installed().join(receipt::FILE), text).unwrap();
        }
        let state = match place.inspect() {
            Found::Whole => "ready",
            Found::Missing => "missing",
            Found::Invalid => "invalid",
            Found::Unchecked => "unchecked",
        };
        states.push((
            json!([case["kind"], case["name"], state]),
            json!([case["kind"], case["name"], case["state"]]),
        ));
    }
    let (ours, theirs): (Vec<_>, Vec<_>) = states.into_iter().unzip();
    assert_eq!(ours, theirs);
}

#[test]
fn a_folder_has_the_same_checksum() {
    let expected = exported("runtimes.json");
    let folder = tempdir().unwrap();
    for (path, text) in expected["tree"].as_object().unwrap() {
        let path = folder.path().join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text.as_str().unwrap()).unwrap();
    }
    assert_eq!(expected["tree_sha256"], tree_sha256(folder.path()).unwrap());
}

#[test]
fn the_same_files_leave_the_archive_of_the_server() {
    let rule = Unpack::Llama {
        backend: "ggml-cuda.dll",
    };
    for case in exported("runtimes.json")["archives"].as_array().unwrap() {
        let folder = tempdir().unwrap();
        let path = folder.path().join("archive.zip");
        let mut archive = ZipWriter::new(File::create(&path).unwrap());
        for member in case["members"].as_array().unwrap() {
            let name = member.as_str().unwrap();
            let options = SimpleFileOptions::default();
            if name.ends_with('/') {
                archive.add_directory(name, options).unwrap();
            } else {
                archive.start_file(name, options).unwrap();
                archive.write_all(name.as_bytes()).unwrap();
            }
        }
        archive.finish().unwrap();
        let into = folder.path().join("into");
        fs::create_dir(&into).unwrap();
        let taken = unpack(&path, rule, &into, &Stop::default()).ok().map(|()| {
            let mut names: Vec<_> = fs::read_dir(&into)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        });
        assert_eq!(case["taken"], json!(taken), "{}", case["name"]);
        assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 2);
    }
}

#[test]
#[ignore = "looks at the models installed on this computer"]
fn models_of_this_computer_are_recognised() {
    let data = puripuly_base::paths::user_data();
    for (package, item) in Catalog::default().items {
        let place = Place::new(&data, item);
        let started = std::time::Instant::now();
        let found = place.inspect();
        println!(
            "{found:?} {} in {:?}, waiting moves {:?}, leftovers {:?}",
            package.id(),
            started.elapsed(),
            next_move(place.see()),
            place.leftovers(),
        );
    }
    println!("retired {:?}", retired(&data.join("models")));
}

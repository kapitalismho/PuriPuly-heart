use std::collections::BTreeMap;

use puripuly_models::{Asset, Catalog, Item, Model, Package, Setup, Source, start};
use puripuly_network::HttpClients;

#[tokio::test]
#[ignore = "downloads four small files from the internet"]
async fn every_hub_gives_the_pinned_files() {
    let catalog = Catalog::default();
    let with = |package: Package, files: &dyn Fn(&Model) -> Vec<Asset>| {
        let Item::Model(model) = catalog.items[&package] else {
            panic!("{package:?} is a model");
        };
        let files = files(&model).leak();
        Item::Model(Model { files, ..model })
    };
    let tokens = with(Package::Kanaria, &|model| vec![model.files[3]]);
    let config = with(Package::GemmaE4b, &|_| {
        vec![Asset {
            path: "config.json",
            remote: "config.json",
            bytes: 5_232,
            sha256: "09d9b0ea0fa2e809f78ed15c0a0e3f03a9fc8d642ed60fcd18f474e2f7b08b0a",
        }]
    });
    for (package, item, source) in [
        (Package::Kanaria, tokens, Source::HuggingFace),
        (Package::GemmaE4b, config, Source::HuggingFace),
        (Package::GemmaE4b, config, Source::ModelScope),
        (Package::GemmaE4b, config, Source::HfMirror),
    ] {
        let data = tempfile::tempdir().unwrap();
        let (models, _releases) = start(Setup {
            data: data.path().to_owned(),
            clients: HttpClients::new(),
            locale: "en".to_owned(),
            catalog: Catalog {
                items: BTreeMap::from([(package, item)]),
                ..catalog.clone()
            },
        });
        models.download(package, Some(source)).await.unwrap();
        let installed = models.installed(package).await.unwrap();
        let bytes = std::fs::metadata(&installed.files[0]).unwrap().len();
        println!("{} from {}: {bytes} bytes", package.id(), source.as_str());
    }
}

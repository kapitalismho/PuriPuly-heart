use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::Clock;
use puripuly_messages::photo::PhotoBackend;
use puripuly_network::HttpClients;
use puripuly_photo::{PhotoHandle, Places, Program, Settings, Setup};
use puripuly_secrets::{Backend, SecretStore};
use puripuly_settings::{Keep, Keeper, Photo, PhotoCoordinates, PhotoRoute, PhotoState, State};
use serde::Deserialize;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::sleep;

use crate::SignIn;

const WATCHES_AFTER: Duration = Duration::from_millis(500);

#[derive(Deserialize)]
pub struct Folder {
    folder: PathBuf,
    server: String,
    coordinates: String,
    language: String,
}

pub async fn start(asked: Folder, clock: Clock, sign_in: SignIn) -> PhotoHandle {
    let Folder {
        folder,
        server,
        coordinates,
        language,
    } = asked;
    let (keeper, keeps) = Keeper::new();
    tokio::spawn(keep(keeps));
    let http = HttpClients::new();
    let secrets = SecretStore::with_backend(Backend::EncryptedFile {
        path: folder.join("secrets"),
        passphrase: "no secrets".to_owned().into(),
    });
    let photos = puripuly_photo::start(Setup {
        settings: Settings {
            photo: Photo {
                enabled: true,
                route: PhotoRoute::Custom,
                base_url: server,
                model: "recorded".to_owned(),
                coordinates: PhotoCoordinates::from(coordinates.as_str()),
                ..Photo::default()
            },
            language,
            locale: "en".to_owned(),
            chatgpt_signed_in: false,
        },
        saved: PhotoState::default(),
        keeper,
        secrets: secrets.clone(),
        http: http.clone(),
        managed: None,
        chatgpt: sign_in(secrets, http),
        clock,
        program: Program::from_environment(),
        backend: PhotoBackend::Offscreen,
        places: Places {
            pictures: folder.join("pictures"),
            temporary: folder.join("temporary"),
            settings: folder.join("settings.json"),
            fonts: folder.join("fonts"),
            runtime: PathBuf::new(),
        },
    });
    photos.status(false).await;
    sleep(WATCHES_AFTER).await;
    photos
}

async fn keep(mut keeps: UnboundedReceiver<Keep>) {
    let mut state = State::default();
    while let Some(keep) = keeps.recv().await {
        (keep.edit)(&mut state);
        let _ = keep.kept.send(Ok(Arc::default()));
    }
}

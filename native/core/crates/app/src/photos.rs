use std::path::Path;
use std::sync::Arc;

use puripuly_base::{Clock, PhotoStatus};
use puripuly_control::runtime::Notice;
use puripuly_listening::EarFiles;
use puripuly_messages::photo::PhotoBackend;
use puripuly_photo::{self as photo, Line, PhotoHandle, Places, Program};
use puripuly_secrets::SecretStore;
use puripuly_settings::{Keeper, Settings};
use puripuly_signin::chatgpt::{self, ChatGptHandle};
use puripuly_translation::HttpClients;
use puripuly_translation::chatgpt::{AccessTokens, NoToken};
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::watch;

use crate::hearing::tell_changes;

pub struct Photos {
    handle: PhotoHandle,
    chatgpt: ChatGptHandle,
}

pub struct Needs<'a> {
    pub settings: watch::Receiver<Arc<Settings>>,
    pub settings_path: &'a Path,
    pub keeper: &'a Keeper,
    pub secrets: &'a SecretStore,
    pub http: &'a HttpClients,
    pub managed: Option<Line>,
    pub chatgpt: &'a ChatGptHandle,
    pub clock: Clock,
}

struct Tokens(ChatGptHandle);

impl photo::AccessTokens for Tokens {
    fn access(&self) -> photo::Token<'_> {
        Box::pin(async {
            match AccessTokens::access(&self.0).await {
                Ok(token) => Ok(photo::AccessToken {
                    secret: token.secret,
                    generation: token.generation,
                }),
                Err(NoToken::SignInRequired(_)) => Err(photo::NoToken::SignInRequired),
                Err(NoToken::Unavailable(_)) => Err(photo::NoToken::Unavailable),
            }
        })
    }

    fn refused(&self, generation: u64) {
        AccessTokens::refused(&self.0, generation);
    }
}

pub fn sign_in(secrets: SecretStore, http: HttpClients) -> Arc<dyn photo::AccessTokens> {
    let (chatgpt, _) = chatgpt::start(chatgpt::Setup { secrets, http });
    Arc::new(Tokens(chatgpt))
}

fn wanted(settings: &Settings, signed_in: Option<bool>) -> photo::Settings {
    photo::Settings {
        photo: settings.intent.photo.clone(),
        language: settings.intent.languages.source_language.clone(),
        locale: settings.intent.ui.locale.clone(),
        chatgpt_signed_in: signed_in == Some(true),
    }
}

impl Photos {
    pub fn start(needs: Needs<'_>, notices: UnboundedSender<Notice>) -> Self {
        let settings = needs.settings.borrow().clone();
        let runtime = EarFiles::from_environment().library;
        let mut account = needs.chatgpt.watch();
        let signed_in = account.borrow_and_update().signed_in;
        let handle = photo::start(photo::Setup {
            settings: wanted(&settings, signed_in),
            saved: settings.state.photo.clone(),
            keeper: needs.keeper.clone(),
            secrets: needs.secrets.clone(),
            http: needs.http.clone(),
            managed: needs.managed,
            chatgpt: Arc::new(Tokens(needs.chatgpt.clone())),
            clock: needs.clock,
            program: Program::from_environment(),
            backend: PhotoBackend::Openvr,
            places: Places::new(needs.settings_path.to_owned(), runtime),
        });
        tell_changes(handle.watch(), notices, |_| Notice::PhotoMoved);
        tokio::spawn(follow_chatgpt(handle.clone(), account, needs.settings));
        Self {
            handle,
            chatgpt: needs.chatgpt.clone(),
        }
    }

    pub fn handle(&self) -> &PhotoHandle {
        &self.handle
    }

    pub fn configure(&self, settings: &Settings) {
        let signed_in = self.chatgpt.watch().borrow().signed_in;
        self.handle.configure(wanted(settings, signed_in));
    }

    pub fn now(&self) -> PhotoStatus {
        self.handle.watch().borrow().clone()
    }

    pub async fn status(&self, refresh: bool) -> PhotoStatus {
        self.handle.status(refresh).await
    }
}

async fn follow_chatgpt(
    photos: PhotoHandle,
    mut account: watch::Receiver<chatgpt::Status>,
    settings: watch::Receiver<Arc<Settings>>,
) {
    while account.changed().await.is_ok() {
        let signed_in = account.borrow_and_update().signed_in;
        let settings = settings.borrow().clone();
        photos.configure(wanted(&settings, signed_in));
    }
}

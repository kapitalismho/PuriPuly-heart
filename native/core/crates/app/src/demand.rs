use std::sync::{Arc, Mutex, PoisonError};

use puripuly_base::{Channel, Failure};
use puripuly_gemma::{GemmaHandle, Prefix, Selection};
use puripuly_settings::{PeerSourceMode, Settings};
use puripuly_translation::gemma_prefix;

use crate::convert;

#[derive(Clone)]
pub struct Demand {
    gemma: GemmaHandle,
    wish: Arc<Mutex<Wish>>,
}

struct Wish {
    settings: Arc<Settings>,
    translating: bool,
    selection: Option<Selection>,
    talking: bool,
    listening: bool,
    told: Option<(Selection, Arc<Prefix>)>,
}

impl Demand {
    pub fn new(gemma: GemmaHandle, settings: Arc<Settings>) -> Self {
        let wish = Wish {
            settings,
            translating: false,
            selection: None,
            talking: false,
            listening: false,
            told: None,
        };
        Self {
            gemma,
            wish: Arc::new(Mutex::new(wish)),
        }
    }

    pub fn configure(&self, settings: Arc<Settings>, translating: bool) {
        self.change(|wish| (wish.settings, wish.translating) = (settings, translating));
    }

    pub fn choose(&self, selection: Option<Selection>) {
        self.change(|wish| wish.selection = selection);
    }

    pub fn talks(&self, on: bool) {
        self.change(|wish| wish.talking = on);
    }

    pub fn listens(&self, on: bool) {
        self.change(|wish| wish.listening = on);
    }

    pub async fn prepare(&self, download: bool) -> Result<(), Failure> {
        let (selection, prefix) = {
            let wish = self.wish.lock().unwrap_or_else(PoisonError::into_inner);
            let selection = wish.selection.clone().unwrap_or_else(Selection::cpu);
            (selection, wish.prefix()?)
        };
        self.gemma.prepare(selection, prefix, download).await
    }

    fn change(&self, change: impl FnOnce(&mut Wish)) {
        let mut wish = self.wish.lock().unwrap_or_else(PoisonError::into_inner);
        change(&mut wish);
        let Some(selection) = wish.selection.clone() else {
            if wish.told.take().is_some() {
                self.gemma.release(false);
            }
            return;
        };
        if !wish.translating && !wish.listening {
            if wish.told.take().is_some() {
                self.gemma.release(true);
            }
            return;
        }
        let Ok(prefix) = wish.prefix() else {
            return;
        };
        let wanted = Some((selection.clone(), prefix.clone()));
        if wish.told == wanted {
            return;
        }
        wish.told = wanted;
        let gemma = self.gemma.clone();
        tokio::spawn(async move {
            if let Err(failure) = gemma.prepare(selection, prefix, true).await {
                log::warn!("{failure}");
            }
        });
    }
}

impl Wish {
    fn prefix(&self) -> Result<Arc<Prefix>, Failure> {
        let settings = &self.settings;
        let languages = &settings.intent.languages;
        let peer = self.translating
            && self.listening
            && !self.talking
            && !settings.uses_direct_voice(Channel::Peer)
            && languages.peer_source_mode == PeerSourceMode::Manual;
        let channel = if peer { Channel::Peer } else { Channel::Own };
        gemma_prefix(&convert::gemma_request(settings, channel))
    }
}

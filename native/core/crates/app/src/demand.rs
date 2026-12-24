use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use puripuly_base::{Channel, Failure, FailureCategory};
use puripuly_gemma::{GemmaHandle, Prefix, Selection, Status};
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
    preparing: usize,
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
            preparing: 0,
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

    pub async fn prepare(&self, download: bool) -> Result<Arc<Status>, Failure> {
        let (package, preparing, mut turn) = {
            let mut wish = self.wish();
            let selection = wish.selection.clone().ok_or_else(not_chosen)?;
            let package = selection.model().package();
            let preparing = self.gemma.prepare(selection, wish.prefix()?, download);
            (package, preparing, Preparation::of(self, &mut wish))
        };
        let prepared = preparing.await;
        turn.failed = prepared.is_err();
        drop(turn);
        if prepared.is_ok() {
            self.gemma.vacate(package).await;
        }
        prepared.map(|()| self.gemma.status())
    }

    fn wish(&self) -> MutexGuard<'_, Wish> {
        self.wish.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn change(&self, change: impl FnOnce(&mut Wish)) {
        let mut wish = self.wish();
        change(&mut wish);
        let Some(selection) = wish.selection.clone() else {
            if wish.told.take().is_some() {
                self.gemma.release(false);
            }
            return;
        };
        if !wish.needs_gemma() {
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
        let preparing = self.gemma.prepare(selection, prefix, true);
        tokio::spawn(async move {
            if let Err(failure) = preparing.await
                && !failure.code.ends_with("cancelled")
            {
                log::warn!("{failure}");
            }
        });
    }
}

struct Preparation<'a> {
    demand: &'a Demand,
    failed: bool,
}

impl<'a> Preparation<'a> {
    fn of(demand: &'a Demand, wish: &mut Wish) -> Self {
        wish.preparing += 1;
        Self {
            demand,
            failed: false,
        }
    }
}

impl Drop for Preparation<'_> {
    fn drop(&mut self) {
        let mut wish = self.demand.wish();
        wish.preparing -= 1;
        if !self.failed && wish.preparing == 0 && wish.told.is_none() {
            self.demand.gemma.call_off();
        }
    }
}

fn not_chosen() -> Failure {
    Failure::new(
        "model_assets",
        "gemma_prepare",
        "application_operation_failed",
        FailureCategory::Unknown,
    )
    .with("reason", "gemma_not_selected")
}

impl Wish {
    fn needs_gemma(&self) -> bool {
        let direct = |channel| self.settings.uses_direct_voice(channel);
        self.translating || self.listening && !direct(Channel::Own) && !direct(Channel::Peer)
    }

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

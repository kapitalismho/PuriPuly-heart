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
    asked: u64,
    failed: bool,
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
            asked: 0,
            failed: false,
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
            let prefix = wish.prefix()?;
            let preparing = wish.ask(&self.gemma, selection, prefix, download);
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
            let failed = std::mem::take(&mut wish.failed);
            if wish.told.take().is_some() || failed {
                self.gemma.release(false);
            }
            return;
        };
        if !wish.needs_gemma() {
            if wish.told.take().is_some() && !wish.failed {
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
        let preparing = wish.ask(&self.gemma, selection, prefix, true);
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
    asked: u64,
    failed: bool,
}

impl<'a> Preparation<'a> {
    fn of(demand: &'a Demand, wish: &mut Wish) -> Self {
        wish.preparing += 1;
        Self {
            demand,
            asked: wish.asked,
            failed: false,
        }
    }
}

impl Drop for Preparation<'_> {
    fn drop(&mut self) {
        let mut wish = self.demand.wish();
        wish.preparing -= 1;
        if self.failed {
            wish.failed |= wish.asked == self.asked;
        } else if wish.preparing == 0 && wish.told.is_none() {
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
    fn ask(
        &mut self,
        gemma: &GemmaHandle,
        selection: Selection,
        prefix: Arc<Prefix>,
        download: bool,
    ) -> impl Future<Output = Result<(), Failure>> + Send + use<> {
        self.asked += 1;
        self.failed = false;
        gemma.prepare(selection, prefix, download)
    }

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

#[cfg(test)]
#[allow(dead_code, unused_imports)]
mod tests {
    use puripuly_settings::VoiceRoute;

    use super::*;

    fn wish(settings: &Settings) -> Wish {
        Wish {
            settings: Arc::new(settings.clone()),
            translating: true,
            selection: None,
            talking: false,
            listening: true,
            told: None,
            preparing: 0,
            asked: 0,
            failed: false,
        }
    }

    #[test]
    fn the_prompt_of_the_other_side_is_warmed_only_when_nothing_else_is_said() {
        let mut settings = Settings::default();
        let languages = &mut settings.intent.languages;
        languages.source_language = "ko".into();
        languages.target_language = "en".into();
        languages.peer_source_language = "ja".into();
        languages.peer_target_language = "ko".into();
        languages.peer_source_mode = PeerSourceMode::Manual;
        let prefix = |channel| {
            let mut request = convert::gemma_request(&settings, channel);
            request.source.text = "Hello.".into();
            gemma_prefix(&request).unwrap()
        };
        let (own, peer) = (prefix(Channel::Own), prefix(Channel::Peer));
        assert_ne!(own, peer);
        assert_eq!(wish(&settings).prefix(), Ok(peer));
        let mut detected = settings.clone();
        detected.intent.languages.peer_source_mode = PeerSourceMode::Auto;
        let mut direct = settings.clone();
        direct.intent.translation.peer_voice_route = VoiceRoute::GeminiLiveTranslate;
        let without_translation = Wish {
            translating: false,
            ..wish(&settings)
        };
        let talking = Wish {
            talking: true,
            ..wish(&settings)
        };
        let deaf = Wish {
            listening: false,
            ..wish(&settings)
        };
        for wish in [
            without_translation,
            talking,
            deaf,
            wish(&detected),
            wish(&direct),
        ] {
            assert_eq!(wish.prefix(), Ok(own.clone()));
        }
    }
}

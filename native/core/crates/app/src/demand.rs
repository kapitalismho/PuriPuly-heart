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
        let (package, preparing) = {
            let mut wish = self.wish();
            let selection = wish.selection.clone().ok_or_else(not_chosen)?;
            let package = selection.model().package();
            let preparing = self.gemma.prepare(selection, wish.prefix()?, download);
            wish.preparing += 1;
            (package, preparing)
        };
        let prepared = preparing.await;
        let unused = {
            let mut wish = self.wish();
            wish.preparing -= 1;
            let unused = prepared.is_ok() && wish.preparing == 0 && wish.told.is_none();
            if unused {
                self.gemma.release(false);
            }
            unused
        };
        if unused {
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

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use puripuly_base::Clock;
    use puripuly_gemma::{Files, Found, Model, Programs, Setup, Trouble, Waiting};
    use puripuly_models::Package;
    use puripuly_settings::VoiceRoute;
    use puripuly_translation::HttpClients;

    use super::*;

    struct Loading;

    impl Files for Loading {
        fn model(&self, _: Model, _: bool) -> Waiting<Result<PathBuf, Trouble>> {
            Box::pin(std::future::pending())
        }

        fn cuda(&self, _: bool) -> Waiting<Result<Option<PathBuf>, Trouble>> {
            Box::pin(std::future::pending())
        }

        fn stop(&self, _: Package, _: bool) {}

        fn progress(&self, _: Package) -> Option<Found> {
            None
        }

        fn changed(&self) -> Waiting<()> {
            Box::pin(std::future::pending())
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Change {
        Translate(bool),
        Listen(bool),
        Direct(Channel, bool),
        Choose(Option<Model>),
    }

    #[derive(Clone, Default)]
    struct Wished {
        settings: Settings,
        translating: bool,
        listening: bool,
        chosen: Option<Selection>,
    }

    fn start() -> GemmaHandle {
        puripuly_gemma::start(Setup {
            files: Arc::new(Loading),
            programs: Programs {
                cpu: PathBuf::new(),
                vulkan: PathBuf::new(),
            },
            data: PathBuf::new(),
            clients: HttpClients::new(),
            clock: Clock::default(),
        })
    }

    impl Wished {
        fn change(&mut self, change: Change, demand: &Demand) {
            match change {
                Change::Listen(on) => {
                    self.listening = on;
                    return demand.listens(on);
                }
                Change::Choose(model) => {
                    self.chosen = model.map(|model| Selection::gpu(model, "auto"));
                    return demand.choose(self.chosen.clone());
                }
                Change::Translate(on) => self.translating = on,
                Change::Direct(channel, on) => {
                    let route = if on {
                        VoiceRoute::GeminiLiveTranslate
                    } else {
                        VoiceRoute::AsrLlm
                    };
                    let translation = &mut self.settings.intent.translation;
                    match channel {
                        Channel::Own => translation.self_voice_route = route,
                        Channel::Peer => translation.peer_voice_route = route,
                    }
                }
            }
            demand.configure(self.settings.clone().into(), self.translating);
        }

        fn wanted(&self) -> Option<Selection> {
            let translation = &self.settings.intent.translation;
            let direct = [translation.self_voice_route, translation.peer_voice_route]
                .contains(&VoiceRoute::GeminiLiveTranslate);
            let needed = self.translating || self.listening && !direct;
            self.chosen.clone().filter(|_| needed)
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn gemma_is_asked_for_only_while_needed_whatever_the_order() {
        let changes = [
            Change::Translate(true),
            Change::Translate(false),
            Change::Listen(true),
            Change::Listen(false),
            Change::Direct(Channel::Peer, true),
            Change::Direct(Channel::Peer, false),
            Change::Direct(Channel::Own, true),
            Change::Choose(None),
            Change::Choose(Some(Model::E4b)),
            Change::Choose(Some(Model::Moe26b)),
        ];
        let count = changes.len();
        for order in 0..count.pow(3) {
            let sequence =
                [order, order / count, order / count.pow(2)].map(|index| changes[index % count]);
            let gemma = start();
            let mut wished = Wished::default();
            let demand = Demand::new(gemma.clone(), Arc::default());
            wished.change(Change::Choose(Some(Model::E4b)), &demand);
            for change in sequence {
                wished.change(change, &demand);
            }
            gemma.vacate(Package::LlamaCuda).await;
            assert_eq!(gemma.status().selection, wished.wanted(), "{sequence:?}");
        }
    }
}

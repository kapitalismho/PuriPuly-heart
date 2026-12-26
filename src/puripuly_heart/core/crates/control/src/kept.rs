use std::sync::Arc;

use puripuly_base::Failure;
use puripuly_settings::{Keep, Settings, State};
use puripuly_view::project_settings;

use crate::core::{Core, Shared, internal};
use crate::runtime::Runtime;
use crate::schedule::{Event, KeepId, Save};

impl<R: Runtime> Core<R> {
    pub fn keep(&mut self, keep: Keep) {
        self.last_keep += 1;
        let id = KeepId(self.last_keep);
        self.keeps.insert(id, keep);
        self.feed(Event::KeepAsked(id));
    }

    fn kept(&mut self, before: &Arc<Settings>, settings: Arc<Settings>) {
        for known in [&mut self.running, &mut self.configured] {
            if known
                .as_ref()
                .is_some_and(|known| Arc::ptr_eq(known, before))
            {
                *known = Some(settings.clone());
            }
        }
        self.adopt(None, settings);
    }
}

impl<R: Runtime> Shared<R> {
    pub fn write_kept(self: &Arc<Self>, core: &mut Core<R>, id: KeepId) {
        let asked = core.keeps.remove(&id);
        let shared = self.clone();
        self.spawn(async move {
            let saving = shared.clone();
            let work = async move {
                let Keep { edit, kept } = asked?;
                let (save, saved) = saving.save_kept(edit).await;
                Some((save, kept, saved))
            };
            let done = tokio::spawn(work).await.ok().flatten();
            let save = done.as_ref().map_or(Save::Failed, |(save, ..)| *save);
            shared.change(|core| core.feed(Event::Kept { keep: id, save }));
            if let Some((_, kept, saved)) = done {
                let _ = kept.send(saved);
            }
        });
    }

    async fn save_kept(
        self: &Arc<Self>,
        edit: Box<dyn FnOnce(&mut State) + Send>,
    ) -> (Save, Result<Arc<Settings>, Failure>) {
        let before = self.look(|core| core.settings.clone());
        let mut settings = Settings::clone(&before);
        edit(&mut settings.state);
        settings.settle();
        if settings == *before {
            return (Save::Unchanged, Ok(before));
        }
        let settings = Arc::new(settings);
        if let Err(failure) = self.write(settings.clone()).await {
            return (Save::Failed, Err(failure));
        }
        self.change(|core| core.kept(&before, settings.clone()));
        let save = if only_photos_differ(&before.state, &settings.state) {
            Save::Unchanged
        } else {
            let visible = project_settings(&before) != project_settings(&settings);
            Save::Done { visible }
        };
        (save, Ok(settings))
    }

    pub async fn write(&self, settings: Arc<Settings>) -> Result<(), Failure> {
        let path = self.settings_path.clone();
        let write = tokio::task::spawn_blocking(move || puripuly_settings::save(&path, &settings));
        match write.await {
            Ok(saved) => saved.map_err(|error| error.failure()),
            Err(_) => Err(internal("save")),
        }
    }
}

fn only_photos_differ(before: &State, after: &State) -> bool {
    before.photo != after.photo
        && State {
            photo: after.photo.clone(),
            ..before.clone()
        } == *after
}

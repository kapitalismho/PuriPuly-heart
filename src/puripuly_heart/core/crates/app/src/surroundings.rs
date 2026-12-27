use std::sync::{Arc, Mutex, PoisonError};

use puripuly_base::{Failure, FailureCategory};
use puripuly_conversation::TypedLine;
use puripuly_helpers::ClipboardReport;
use puripuly_host::{Circumstances, Disposition, Failures, Severity};
use puripuly_link::contains_invitation;
use puripuly_photo::PhotoHandle;
use puripuly_scene::{Report, SceneHandle, Setup, Wanted};
use puripuly_settings::{CaptureTarget, Settings};
use tokio::sync::mpsc::UnboundedReceiver;

use crate::link::DirectLink;
use crate::turns::Turns;

pub struct Scene {
    handle: SceneHandle,
    wanted: Mutex<Wanted>,
}

impl Scene {
    pub fn configure(&self, settings: &Settings) {
        self.want(|wanted| Wanted {
            room: wanted.room,
            ..scene(settings)
        });
    }

    pub fn follow_room(&self, follows: bool) {
        self.want(|wanted| Wanted {
            room: follows,
            ..wanted.clone()
        });
    }

    pub fn status(&self) -> puripuly_scene::Status {
        self.handle.watch().borrow().clone()
    }

    pub async fn close(&self) {
        self.handle.close().await;
    }

    fn want(&self, change: impl FnOnce(&Wanted) -> Wanted) {
        let mut wanted = self.wanted.lock().unwrap_or_else(PoisonError::into_inner);
        *wanted = change(&wanted);
        self.handle.configure(wanted.clone());
    }
}

fn scene(settings: &Settings) -> Wanted {
    Wanted {
        room: false,
        photos: settings.intent.photo.enabled,
        program: match &settings.intent.desktop_audio.capture_target {
            CaptureTarget::Process(program) => Some(program.clone()),
            _ => None,
        },
    }
}

pub fn watch_scene(
    settings: &Settings,
    turns: &Turns,
    photos: &PhotoHandle,
    link: &DirectLink,
    failures: &Failures,
) -> Option<Arc<Scene>> {
    let wanted = scene(settings);
    match puripuly_scene::start(Setup::new(wanted.clone())) {
        Ok((handle, reports)) => {
            tokio::spawn(count_people(handle.clone(), turns.clone()));
            tokio::spawn(tell_scene(
                reports,
                photos.clone(),
                link.clone(),
                failures.clone(),
            ));
            let wanted = Mutex::new(wanted);
            Some(Arc::new(Scene { handle, wanted }))
        }
        Err(error) => {
            let category = FailureCategory::Unavailable;
            let failure = Failure::new("vrchat_scene", "start", "scene_unavailable", category)
                .with("detail", error.to_string());
            warn(failures, &failure);
            None
        }
    }
}

async fn count_people(scene: SceneHandle, turns: Turns) {
    let mut status = scene.watch();
    status.mark_changed();
    while status.changed().await.is_ok() {
        turns.people(status.borrow_and_update().crowd.people());
    }
}

async fn tell_scene(
    mut reports: UnboundedReceiver<Report>,
    photos: PhotoHandle,
    link: DirectLink,
    failures: Failures,
) {
    while let Some(report) = reports.recv().await {
        match report {
            Report::Screenshot(path) => photos.took(path),
            Report::Failed(failure) => warn(&failures, &failure),
            Report::Room(sight) => link.sees(sight),
        }
    }
}

pub async fn say_copied(
    mut reports: UnboundedReceiver<ClipboardReport>,
    turns: Turns,
    failures: Failures,
) {
    while let Some(report) = reports.recv().await {
        match report {
            ClipboardReport::Line(line) => {
                if let Some(line) = to_translate(&line) {
                    turns.submit(Some(line)).await;
                }
            }
            ClipboardReport::Failed(failure) => {
                failures.report(&failure);
            }
        }
    }
}

fn to_translate(copied: &str) -> Option<TypedLine> {
    let line = TypedLine::copied(copied)?;
    (!contains_invitation(copied)).then_some(line)
}

fn warn(failures: &Failures, failure: &Failure) {
    failures.report_as(
        failure,
        &Circumstances {
            severity: Severity::Warning,
            disposition: Disposition::Degraded,
            ..Circumstances::default()
        },
    );
}

#[cfg(test)]
mod tests {
    use super::to_translate;

    #[test]
    fn a_copied_invitation_is_not_translated() {
        let values = include_str!("../../../../../../protocol/values/link/invitations.json");
        let values: serde_json::Value = serde_json::from_str(values).unwrap();
        let code = values["code"].as_str().unwrap();
        assert!(to_translate("Nice to meet you").is_some());
        assert!(to_translate(code).is_none());
        assert!(to_translate(&format!("Join me: {code} !")).is_none());
    }
}

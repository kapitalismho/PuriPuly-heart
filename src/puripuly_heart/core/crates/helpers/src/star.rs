use std::sync::Arc;
use std::time::Duration;

use jiff::civil::DateTime;
use jiff::tz::TimeZone;
use jiff::{SignedDuration, Timestamp};
use puripuly_base::{Failure, FailureCategory};
use puripuly_settings::{GithubStarPrompt, Keeper, Settings};
use tokio::sync::watch;
use tokio::time::sleep;

const LAUNCHES: i64 = 5;
const REST: SignedDuration = SignedDuration::from_hours(14 * 24);
const DELAY: Duration = Duration::from_millis(2_500);

pub struct StarPrompt {
    pub keeper: Keeper,
    pub settings: watch::Receiver<Arc<Settings>>,
}

impl StarPrompt {
    pub async fn offer(&self, is_quiet: impl Fn() -> bool) -> Result<bool, Failure> {
        self.offer_at(Timestamp::now, is_quiet).await
    }

    pub async fn clicked(&self) -> Result<(), Failure> {
        self.keep("prompt_persist", |prompt| prompt.clicked = true)
            .await?;
        Ok(())
    }

    pub async fn translated(&self) -> Result<(), Failure> {
        if !self.prompt().translation_success_observed {
            self.keep("prompt_persist", |prompt| {
                prompt.translation_success_observed = true;
            })
            .await?;
        }
        Ok(())
    }

    async fn offer_at(
        &self,
        now: impl Fn() -> Timestamp,
        is_quiet: impl Fn() -> bool,
    ) -> Result<bool, Failure> {
        let mut prompt = self.prompt();
        if may_ask(&prompt) && !used_enough(&prompt) {
            prompt = self
                .keep("prompt_persist", |prompt| {
                    if may_ask(prompt) && !used_enough(prompt) {
                        prompt.eligible_launch_count = prompt.eligible_launch_count.max(0) + 1;
                    }
                })
                .await?;
        }
        if !is_quiet() || !is_due(&prompt, now()) {
            return Ok(false);
        }
        sleep(DELAY).await;
        if !is_quiet() || !is_due(&self.prompt(), now()) || !is_quiet() {
            return Ok(false);
        }
        let before = self.prompt();
        let shown_at = now().strftime("%Y-%m-%dT%H:%M:%SZ").to_string();
        self.keep("prompt_persist", |prompt| {
            prompt.last_shown_at = Some(shown_at);
            prompt.show_count = prompt.show_count.max(0) + 1;
        })
        .await?;
        if is_quiet() {
            return Ok(true);
        }
        self.keep("prompt_rollback", move |prompt| {
            prompt.last_shown_at = before.last_shown_at;
            prompt.show_count = before.show_count;
        })
        .await?;
        Ok(false)
    }

    fn prompt(&self) -> GithubStarPrompt {
        self.settings.borrow().state.github_star_prompt.clone()
    }

    async fn keep(
        &self,
        operation: &str,
        edit: impl FnOnce(&mut GithubStarPrompt) + Send + 'static,
    ) -> Result<GithubStarPrompt, Failure> {
        let kept = self
            .keeper
            .keep(|state| edit(&mut state.github_star_prompt))
            .await;
        match kept {
            Ok(settings) => Ok(settings.state.github_star_prompt.clone()),
            Err(cause) => Err(Failure::new(
                "github_star_prompt",
                operation,
                "github_star_prompt_save_failed",
                FailureCategory::Persistence,
            )
            .because(cause)),
        }
    }
}

fn may_ask(prompt: &GithubStarPrompt) -> bool {
    !prompt.clicked && prompt.translation_success_observed
}

fn used_enough(prompt: &GithubStarPrompt) -> bool {
    prompt.show_count > 0 || prompt.eligible_launch_count >= LAUNCHES
}

fn is_due(prompt: &GithubStarPrompt, now: Timestamp) -> bool {
    let shown_at = prompt.last_shown_at.as_deref().and_then(utc);
    may_ask(prompt)
        && used_enough(prompt)
        && shown_at.is_none_or(|shown_at| now.duration_since(shown_at) >= REST)
}

fn utc(text: &str) -> Option<Timestamp> {
    let text = text.trim();
    let clock = text.strip_suffix('Z').or(text.strip_suffix("+00:00"))?;
    let time: DateTime = clock.parse().ok()?;
    Some(time.to_zoned(TimeZone::UTC).ok()?.timestamp())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use serde::Deserialize;

    use super::*;
    use crate::stand_in::{exported, keeping};

    #[derive(Deserialize)]
    struct Case {
        before: GithubStarPrompt,
        noise_at: Option<usize>,
        shown: bool,
        after: GithubStarPrompt,
    }

    #[tokio::test(start_paused = true)]
    async fn the_prompt_is_shown_when_python_shows_it() {
        let now: Timestamp = "2026-08-05T12:00:00Z".parse().unwrap();
        for case in exported::<Vec<Case>>("star.json") {
            let mut settings = Settings::default();
            settings.state.github_star_prompt = case.before.clone();
            let (keeper, settings) = keeping(settings);
            let star = StarPrompt {
                keeper,
                settings: settings.clone(),
            };
            let looked = Cell::new(0);
            let is_quiet = || {
                let looks = looked.replace(looked.get() + 1);
                case.noise_at.is_none_or(|noise| looks < noise)
            };
            let shown = star.offer_at(|| now, is_quiet).await.unwrap();
            let after = settings.borrow().state.github_star_prompt.clone();
            assert_eq!(
                (shown, after),
                (case.shown, case.after),
                "{:?}",
                case.before
            );
        }
    }

    #[tokio::test]
    async fn a_click_and_a_translation_are_remembered() {
        let (keeper, settings) = keeping(Settings::default());
        let star = StarPrompt {
            keeper,
            settings: settings.clone(),
        };
        star.translated().await.unwrap();
        star.clicked().await.unwrap();
        let prompt = settings.borrow().state.github_star_prompt.clone();
        assert!(prompt.translation_success_observed && prompt.clicked);
        assert_eq!(prompt.show_count, 0);
    }
}

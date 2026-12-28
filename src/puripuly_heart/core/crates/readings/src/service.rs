use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use log::warn;
use lru::LruCache;
use puripuly_base::Failure;
use puripuly_base::speech::LanguageRun;
use tokio::sync::{Mutex as Turnstile, OwnedMutexGuard, watch};
use tokio::task::spawn_blocking;
use tokio_util::sync::CancellationToken;
use unicode_segmentation::UnicodeSegmentation;

use crate::annotation::Token;
use crate::dictionary::{DictionaryState, DictionaryStatus, Problem, Stamp, Store, UNIDIC_LITE};
use crate::japanese::Japanese;
use crate::resolution::{Run, resolve};
use crate::{Annotation, Language, chinese, korean};

const DOWNLOAD_SHARE: u16 = 30;
const CACHED: NonZeroUsize = NonZeroUsize::new(512).unwrap();

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Languages {
    pub japanese: bool,
    pub korean: bool,
    pub chinese: bool,
}

impl Languages {
    pub(crate) fn contains(self, language: Language) -> bool {
        match language {
            Language::Japanese => self.japanese,
            Language::Korean => self.korean,
            Language::Chinese => self.chinese,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    Unreadable,
    Now(Arc<Annotation>),
    Later,
}

#[derive(Clone)]
pub struct ReadingsHandle(Arc<Shared>);

struct Shared {
    state: Mutex<State>,
    store: Arc<Store>,
    client: Result<reqwest::Client, Failure>,
    changes: watch::Sender<()>,
    dictionary: watch::Sender<DictionaryState>,
    work: Arc<Turnstile<Work>>,
    closing: CancellationToken,
}

struct State {
    languages: Languages,
    china: bool,
    reader: Reader,
    cache: LruCache<(Arc<str>, Vec<Run>), Arc<Annotation>>,
    busy: bool,
    cancel: Option<CancellationToken>,
}

#[derive(Default)]
struct Work {
    refused: bool,
}

enum Reader {
    Absent,
    Opening,
    Ready(Arc<Japanese>, Stamp),
}

impl ReadingsHandle {
    pub fn start(models: &Path, client: Result<reqwest::Client, Failure>) -> Self {
        Self::with(Store::new(models, UNIDIC_LITE), client)
    }

    pub(crate) fn with(store: Store, client: Result<reqwest::Client, Failure>) -> Self {
        let handle = Self(Arc::new(Shared {
            state: Mutex::new(State {
                languages: Languages::default(),
                china: false,
                reader: Reader::Absent,
                cache: LruCache::new(CACHED),
                busy: false,
                cancel: None,
            }),
            store: Arc::new(store),
            client,
            changes: watch::Sender::new(()),
            dictionary: watch::Sender::default(),
            work: Arc::default(),
            closing: CancellationToken::new(),
        }));
        handle.refresh();
        handle
    }

    pub fn configure(&self, languages: Languages, locale: &str) {
        let locale = locale.trim().replace('_', "-").to_ascii_lowercase();
        let mut state = self.state();
        state.china = matches!(locale.as_str(), "zh-cn" | "zh-hk" | "zh-hant-hk");
        if languages == state.languages {
            return;
        }
        let opens = languages.japanese && !state.languages.japanese;
        state.languages = languages;
        state.cache.clear();
        if opens {
            state.reader = if state.busy {
                Reader::Absent
            } else {
                Reader::Opening
            };
            tokio::spawn(self.clone().ensure());
        } else if !languages.japanese {
            state.reader = Reader::Absent;
        }
        drop(state);
        self.0.changes.send_replace(());
    }

    pub fn annotate(&self, text: &Arc<str>, language: &str, heard: &[LanguageRun]) -> Answer {
        let (key, japanese) = {
            let mut state = self.state();
            let runs = resolve(text, language, heard, state.languages);
            if runs.is_empty() {
                return Answer::Unreadable;
            }
            let key = (text.clone(), runs);
            if let Some(annotation) = state.cache.get(&key) {
                return Answer::Now(annotation.clone());
            }
            let japanese = match &state.reader {
                Reader::Ready(japanese, _) => Some(japanese.clone()),
                Reader::Opening if key.1.iter().any(|run| run.language == Language::Japanese) => {
                    return Answer::Later;
                }
                Reader::Opening | Reader::Absent => None,
            };
            (key, japanese)
        };
        let annotation = Arc::new(read(text, &key.1, japanese.as_deref()));
        let mut state = self.state();
        let current = match (&state.reader, &japanese) {
            (Reader::Ready(now, _), Some(then)) => Arc::ptr_eq(now, then),
            (Reader::Ready(..), None) | (_, Some(_)) => false,
            _ => true,
        };
        if current {
            state.cache.put(key, annotation.clone());
        }
        Answer::Now(annotation)
    }

    pub fn changes(&self) -> watch::Receiver<()> {
        self.0.changes.subscribe()
    }

    pub fn dictionary(&self) -> watch::Receiver<DictionaryState> {
        self.0.dictionary.subscribe()
    }

    pub fn refresh(&self) {
        let handle = self.clone();
        tokio::spawn(async move {
            let mut work = handle.0.work.clone().lock_owned().await;
            work.refused = false;
            handle.recheck().await;
        });
    }

    pub async fn download(&self) -> Result<(), Failure> {
        let cancel = self.begin_install()?;
        let handle = self.clone();
        let task = tokio::spawn(async move {
            let work = handle.0.work.clone().lock_owned().await;
            handle.install(work, cancel).await
        });
        task.await
            .unwrap_or_else(|_| Err(Problem::Cancelled.failure("download")))
    }

    pub fn cancel(&self) -> bool {
        self.state().cancel.as_ref().is_some_and(|cancel| {
            cancel.cancel();
            true
        })
    }

    pub async fn delete(&self) -> Result<(), Failure> {
        if self.state().languages.japanese {
            let failure = Problem::InUse.failure("remove");
            self.0
                .dictionary
                .send_modify(|state| state.failure = Some(failure.clone()));
            return Err(failure);
        }
        self.begin("remove")?;
        let handle = self.clone();
        let task = tokio::spawn(async move {
            let mut work = handle.0.work.clone().lock_owned().await;
            work.refused = false;
            handle.0.dictionary.send_replace(DictionaryState {
                status: DictionaryStatus::Deleting,
                failure: None,
            });
            let store = handle.0.store.clone();
            let result = blocking(move || store.delete())
                .await
                .map_err(|problem| problem.failure("remove"));
            handle.inspect().await;
            handle
                .0
                .dictionary
                .send_modify(|state| state.failure = result.as_ref().err().cloned());
            handle.state().busy = false;
            result
        });
        task.await
            .unwrap_or_else(|_| Err(Problem::Cancelled.failure("remove")))
    }

    pub async fn close(&self) {
        self.0.closing.cancel();
        let _work = self.0.work.lock().await;
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.0.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn begin(&self, operation: &str) -> Result<(), Failure> {
        if std::mem::replace(&mut self.state().busy, true) {
            Err(Problem::Busy.failure(operation))
        } else {
            Ok(())
        }
    }

    fn begin_install(&self) -> Result<CancellationToken, Failure> {
        self.begin("download")?;
        let cancel = self.0.closing.child_token();
        self.state().cancel = Some(cancel.clone());
        Ok(cancel)
    }

    fn show(&self, status: DictionaryStatus) {
        self.0.dictionary.send_if_modified(|state| {
            let changed = state.status != status;
            state.status = status;
            changed
        });
    }

    async fn inspect(&self) {
        let store = self.0.store.clone();
        self.show(
            blocking(move || Ok(store.inspect()))
                .await
                .unwrap_or(DictionaryStatus::Invalid),
        );
    }

    fn wants_dictionary(&self) -> bool {
        let state = self.state();
        state.languages.japanese
            && !matches!(state.reader, Reader::Ready(..))
            && !self.0.closing.is_cancelled()
    }

    async fn ensure(self) {
        let waited = self.0.work.try_lock().is_err();
        let work = self.0.work.clone().lock_owned().await;
        if !self.wants_dictionary() {
            return;
        }
        self.recheck().await;
        if !self.wants_dictionary() || (waited && work.refused) {
            return;
        }
        if let Ok(cancel) = self.begin_install() {
            let _ = self.install(work, cancel).await;
        }
    }

    async fn load(&self) {
        let store = self.0.store.clone();
        let (reader, status) = match blocking(move || store.open()).await {
            Ok((japanese, stamp)) => (
                Reader::Ready(Arc::new(japanese), stamp),
                DictionaryStatus::Installed,
            ),
            Err(problem) => (Reader::Absent, problem.status()),
        };
        self.show(status);
        let mut state = self.state();
        if state.languages.japanese {
            state.reader = reader;
            state.cache.clear();
            drop(state);
            self.0.changes.send_replace(());
        }
    }

    async fn recheck(&self) {
        if self.0.closing.is_cancelled() {
            return;
        }
        let (japanese, opened) = {
            let state = self.state();
            let opened = match &state.reader {
                Reader::Ready(_, stamp) => Some(*stamp),
                Reader::Opening | Reader::Absent => None,
            };
            (state.languages.japanese, opened)
        };
        if !japanese {
            return self.inspect().await;
        }
        let store = self.0.store.clone();
        let found = blocking(move || Ok(store.stamp()?)).await.ok();
        if opened.is_some() && opened == found {
            self.show(DictionaryStatus::Installed);
        } else {
            self.load().await;
        }
    }

    async fn install(
        &self,
        mut work: OwnedMutexGuard<Work>,
        cancel: CancellationToken,
    ) -> Result<(), Failure> {
        self.0.dictionary.send_replace(DictionaryState {
            status: DictionaryStatus::Downloading { percent: 0 },
            failure: None,
        });
        let result = self.fetch(&cancel).await;
        self.state().cancel = None;
        work.refused = result.is_err();
        let store = self.0.store.clone();
        let _ = spawn_blocking(move || store.clean()).await;
        let result = result.map_err(|problem| {
            let failure = problem.failure("download");
            if !matches!(problem, Problem::Cancelled) {
                warn!("[ModelDownload] {failure}: {problem}");
                self.0
                    .dictionary
                    .send_modify(|state| state.failure = Some(failure.clone()));
            }
            failure
        });
        self.recheck().await;
        self.state().busy = false;
        result
    }

    async fn fetch(&self, cancel: &CancellationToken) -> Result<(), Problem> {
        let client = self
            .0
            .client
            .as_ref()
            .map_err(|failure| Problem::Client(failure.clone()))?;
        let china = self.state().china;
        let progress = |percent: u8| {
            let percent = (u16::from(percent) * DOWNLOAD_SHARE / 100) as u8;
            self.show(DictionaryStatus::Downloading { percent });
        };
        let archive = self
            .0
            .store
            .download(client, china, cancel, progress)
            .await?;
        let (handle, token) = (self.clone(), cancel.clone());
        blocking(move || {
            handle.0.store.convert(archive, &token, |percent| {
                let percent = DOWNLOAD_SHARE + u16::from(percent) * (100 - DOWNLOAD_SHARE) / 100;
                handle.show(DictionaryStatus::Downloading {
                    percent: percent as u8,
                });
            })
        })
        .await?;
        self.state().cancel = None;
        if cancel.is_cancelled() {
            return Err(Problem::Cancelled);
        }
        let store = self.0.store.clone();
        blocking(move || store.promote()).await
    }
}

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, Problem> + Send + 'static,
) -> Result<T, Problem> {
    spawn_blocking(work)
        .await
        .unwrap_or_else(|error| Err(Problem::Conversion(std::io::Error::other(error))))
}

pub(crate) fn read(text: &Arc<str>, runs: &[Run], japanese: Option<&Japanese>) -> Annotation {
    let boundaries: Vec<_> = text
        .grapheme_indices(true)
        .map(|(start, _)| start)
        .chain([text.len()])
        .collect();
    let mut tokens = Vec::new();
    for Run { bytes, language } in runs {
        let part = &text[bytes.clone()];
        let mut add = |range: std::ops::Range<usize>, reading: Box<str>| {
            let range = range.start + bytes.start..range.end + bytes.start;
            if [range.start, range.end]
                .iter()
                .all(|end| boundaries.binary_search(end).is_ok())
            {
                tokens.push(Token {
                    bytes: range,
                    reading,
                    language: *language,
                });
            }
        };
        match language {
            Language::Japanese => {
                for (range, reading) in japanese.map(|reader| reader.read(part)).unwrap_or_default()
                {
                    add(range, reading);
                }
            }
            Language::Chinese => {
                for (range, reading) in chinese::read(part) {
                    add(range, reading.into());
                }
            }
            Language::Korean => {
                for (range, reading) in korean::read(part) {
                    add(range, reading.into());
                }
            }
        }
    }
    Annotation::assemble(text.clone(), tokens)
}

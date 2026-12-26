use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard};

use indexmap::{IndexMap, IndexSet};
use puripuly_messages::{
    AccountsState, Alert, AppState, CaptionsState, ChatMessage, ChatMessagesUpdate, ChatState,
    ChoicesPart, ChoicesState, Collections, ConsentState, ConversationEntry, ConversationUpdate,
    CredentialsState, DashboardState, DirectLinkState, ExtensionsState, Feed, LaunchState,
    LiveState, ModelsState, NavigationState, Notice, Operation, OperationsUpdate, OscState,
    PhotoState, PresetsState, Sections, SettingsState, StateParts, StateUpdate, VoiceControlState,
};
use tokio::sync::watch;

#[derive(Clone)]
pub struct State {
    shared: Arc<Shared>,
}

struct Shared {
    store: Mutex<Store>,
    changes: watch::Sender<u64>,
}

struct Store {
    version: u64,
    sections: Slots,
    choices: ChoicesVersions,
    collections: Lists,
}

struct Slot<T> {
    held: Option<(Arc<T>, u64)>,
}

impl<T> Default for Slot<T> {
    fn default() -> Self {
        Self { held: None }
    }
}

struct List<T> {
    items: IndexMap<String, (Arc<T>, u64)>,
    reshaped: u64,
    version: u64,
}

struct SeenList {
    items: IndexSet<String>,
    version: u64,
}

impl<T> Default for List<T> {
    fn default() -> Self {
        Self {
            items: IndexMap::new(),
            reshaped: 0,
            version: 0,
        }
    }
}

#[derive(Default)]
struct ChoicesVersions {
    checked: u64,
    calibration: u64,
    gpu_discovered: u64,
    recent_languages: u64,
    fields: BTreeMap<String, u64>,
    withdrawn: u64,
}

pub trait Section: PartialEq + Sized + sealed::Section {}

pub trait Item: PartialEq + Sized + sealed::Item {}

mod sealed {
    use super::{Arc, List, Lists, Slot, Store};

    pub trait Section: Sized {
        #[expect(private_interfaces)]
        fn slot(store: &mut Store) -> &mut Slot<Self>;

        #[expect(private_interfaces)]
        fn compared(_store: &mut Store, _new: &Arc<Self>, _version: u64) {}
    }

    pub trait Item: Sized {
        fn id(&self) -> &str;

        #[expect(private_interfaces)]
        fn list(lists: &mut Lists) -> &mut List<Self>;
    }
}

macro_rules! sections {
    ($($name:ident: $kind:ty $(, $feed:ident)? $(=> $compare:expr)?;)*) => {
        #[derive(Default)]
        struct Slots {
            $($name: Slot<$kind>,)*
        }

        #[derive(Default)]
        struct SeenSections {
            $($name: Option<u64>,)*
        }

        $(
            impl Section for $kind {}

            impl sealed::Section for $kind {
                #[expect(private_interfaces)]
                fn slot(store: &mut Store) -> &mut Slot<Self> {
                    &mut store.sections.$name
                }

                $(
                    #[expect(private_interfaces)]
                    fn compared(store: &mut Store, new: &Arc<Self>, version: u64) {
                        $compare(store, new, version);
                    }
                )?
            }
        )*

        impl Slots {
            fn news(&self, seen: &mut SeenSections, feeds: &BTreeSet<Feed>) -> (Sections, bool) {
                let mut any = false;
                let sections = Sections {
                    $($name: {
                        let allowed = true $(&& feeds.contains(&Feed::$feed))?;
                        match &self.$name.held {
                            Some((value, version)) if allowed && seen.$name != Some(*version) => {
                                seen.$name = Some(*version);
                                any = true;
                                Some(value.clone())
                            }
                            _ => None,
                        }
                    },)*
                };
                (sections, any)
            }
        }

        impl SeenSections {
            fn forget_unwatched(&mut self, feeds: &BTreeSet<Feed>) {
                $($(if !feeds.contains(&Feed::$feed) {
                    self.$name = None;
                })?)*
            }
        }
    };
}

sections! {
    app: AppState;
    dashboard: DashboardState;
    notices: Vec<Notice>;
    alerts: Vec<Alert>;
    settings: SettingsState;
    choices: ChoicesState => Store::compare_choices;
    presets: PresetsState;
    models: ModelsState;
    extensions: ExtensionsState;
    credentials: CredentialsState;
    accounts: AccountsState;
    photo: PhotoState;
    captions: CaptionsState;
    voice_control: VoiceControlState;
    direct_link: DirectLinkState;
    osc: OscState;
    consent: ConsentState;
    launch: LaunchState;
    navigation: NavigationState;
    live: LiveState, Conversation;
    chat: ChatState, Chat;
}

macro_rules! collections {
    ($($name:ident: $kind:ident as $update:ident $(, $feed:ident)?;)*) => {
        #[derive(Default)]
        struct Lists {
            $($name: List<$kind>,)*
        }

        #[derive(Default)]
        struct SeenLists {
            $($name: Option<SeenList>,)*
        }

        $(
            impl Item for $kind {}

            impl sealed::Item for $kind {
                fn id(&self) -> &str {
                    &self.id
                }

                #[expect(private_interfaces)]
                fn list(lists: &mut Lists) -> &mut List<Self> {
                    &mut lists.$name
                }
            }
        )*

        impl Lists {
            fn news(&self, seen: &mut SeenLists, feeds: &BTreeSet<Feed>) -> (Collections, bool) {
                let mut any = false;
                let collections = Collections {
                    $($name: {
                        let allowed = true $(&& feeds.contains(&Feed::$feed))?;
                        allowed
                            .then(|| self.$name.news(&mut seen.$name))
                            .flatten()
                            .map(|News { reset, drop, put, order }| {
                                any = true;
                                $update { reset, drop, put, order }
                            })
                    },)*
                };
                (collections, any)
            }
        }

        impl SeenLists {
            fn forget_unwatched(&mut self, feeds: &BTreeSet<Feed>) {
                $($(if !feeds.contains(&Feed::$feed) {
                    self.$name = None;
                })?)*
            }
        }
    };
}

collections! {
    conversation: ConversationEntry as ConversationUpdate, Conversation;
    chat_messages: ChatMessage as ChatMessagesUpdate, Chat;
    operations: Operation as OperationsUpdate;
}

struct News<T> {
    reset: bool,
    drop: Vec<String>,
    put: Vec<Arc<T>>,
    order: Option<Vec<String>>,
}

impl<T: Item> List<T> {
    fn put(&mut self, value: Arc<T>, version: u64) -> bool {
        let id = value.id();
        match self.items.get_mut(id) {
            Some((held, _)) if *held == value => false,
            Some(slot) => {
                *slot = (value, version);
                true
            }
            None => {
                self.items.insert(id.to_owned(), (value, version));
                true
            }
        }
    }

    fn news(&self, seen: &mut Option<SeenList>) -> Option<News<T>> {
        if seen
            .as_ref()
            .is_some_and(|seen| seen.version == self.version)
        {
            return None;
        }
        let reset = seen.is_none();
        let seen = seen.get_or_insert_with(|| SeenList {
            items: IndexSet::with_capacity(self.items.len()),
            version: 0,
        });
        let put: Vec<_> = self
            .items
            .values()
            .filter(|(_, version)| *version > seen.version)
            .map(|(value, _)| value.clone())
            .collect();
        let mut drop = Vec::new();
        let mut order = None;
        if self.reshaped <= seen.version || reset {
            seen.items
                .extend(self.items.keys().skip(seen.items.len()).cloned());
        } else {
            seen.items.retain(|id| {
                let kept = self.items.contains_key(id);
                if !kept {
                    drop.push(id.clone());
                }
                kept
            });
            for id in self.items.keys() {
                if !seen.items.contains(id) {
                    seen.items.insert(id.clone());
                }
            }
            if seen.items.iter().ne(self.items.keys()) {
                order = Some(self.items.keys().cloned().collect());
                seen.items
                    .sort_by_cached_key(|id| self.items.get_index_of(id).unwrap());
            }
        }
        seen.version = self.version;
        (reset || !put.is_empty() || !drop.is_empty() || order.is_some()).then_some(News {
            reset,
            drop,
            put,
            order,
        })
    }
}

impl Default for State {
    fn default() -> Self {
        let store = Store {
            version: 0,
            sections: Slots::default(),
            choices: ChoicesVersions::default(),
            collections: Lists::default(),
        };
        Self {
            shared: Arc::new(Shared {
                store: Mutex::new(store),
                changes: watch::channel(0).0,
            }),
        }
    }
}

impl State {
    pub fn set<T: Section>(&self, value: impl Into<Arc<T>>) -> bool {
        let value = value.into();
        self.change(|store| {
            if T::slot(store)
                .held
                .as_ref()
                .is_some_and(|(held, _)| *held == value)
            {
                return false;
            }
            let version = store.version + 1;
            T::compared(store, &value, version);
            T::slot(store).held = Some((value, version));
            true
        })
    }

    pub fn section<T: Section>(&self) -> Option<Arc<T>> {
        T::slot(&mut self.store())
            .held
            .as_ref()
            .map(|(value, _)| value.clone())
    }

    pub fn put<T: Item>(&self, item: impl Into<Arc<T>>) -> bool {
        let item = item.into();
        self.change_list(|list, version| list.put(item, version))
    }

    pub fn remove<T: Item>(&self, id: &str) -> bool {
        self.change_list(|list: &mut List<T>, version| {
            if list.items.shift_remove(id).is_none() {
                return false;
            }
            list.reshaped = version;
            true
        })
    }

    pub fn replace<T: Item>(&self, items: impl IntoIterator<Item = Arc<T>>) -> bool {
        self.change_list(|list, version| {
            let before = std::mem::take(&mut list.items);
            let mut changed = false;
            let mut reordered = false;
            list.items.reserve(before.len());
            for (index, item) in items.into_iter().enumerate() {
                let id = item.id();
                let previous = before.get_full(id);
                reordered |= previous.is_some_and(|(old, _, _)| old != index);
                let stored = match previous {
                    Some((_, _, (held, when))) if *held == item => (held.clone(), *when),
                    _ => {
                        changed = true;
                        (item.clone(), version)
                    }
                };
                list.items.insert(id.to_owned(), stored);
            }
            if reordered || before.len() != list.items.len() || changed {
                list.reshaped = version;
                return true;
            }
            false
        })
    }

    fn change_list<T: Item>(&self, change: impl FnOnce(&mut List<T>, u64) -> bool) -> bool {
        self.change(|store| {
            let version = store.version + 1;
            let list = T::list(&mut store.collections);
            let changed = change(list, version);
            if changed {
                list.version = version;
            }
            changed
        })
    }

    fn change(&self, change: impl FnOnce(&mut Store) -> bool) -> bool {
        let mut store = self.store();
        let changed = change(&mut store);
        if changed {
            store.version += 1;
            self.shared.changes.send_replace(store.version);
        }
        changed
    }

    fn store(&self) -> MutexGuard<'_, Store> {
        self.shared
            .store
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(crate) fn changes(&self) -> watch::Receiver<u64> {
        self.shared.changes.subscribe()
    }
}

impl Store {
    fn compare_choices(&mut self, new: &Arc<ChoicesState>, version: u64) {
        let ChoicesState {
            checked,
            fields,
            calibration,
            gpu_discovered,
            recent_languages,
        } = &**new;
        let versions = &mut self.choices;
        let Some((old, _)) = &self.sections.choices.held else {
            versions.withdrawn = version;
            versions.fields = fields.keys().map(|name| (name.clone(), version)).collect();
            return;
        };
        for (seen, changed) in [
            (&mut versions.checked, old.checked != *checked),
            (&mut versions.calibration, old.calibration != *calibration),
            (
                &mut versions.gpu_discovered,
                old.gpu_discovered != *gpu_discovered,
            ),
            (
                &mut versions.recent_languages,
                old.recent_languages != *recent_languages,
            ),
        ] {
            if changed {
                *seen = version;
            }
        }
        for (name, rule) in fields {
            if old.fields.get(name) != Some(rule) {
                versions.fields.insert(name.clone(), version);
            }
        }
        if old.fields.keys().any(|name| !fields.contains_key(name)) {
            versions.withdrawn = version;
            versions.fields.retain(|name, _| fields.contains_key(name));
        }
    }

    fn choices_part(&self, seen: u64) -> Option<ChoicesPart> {
        let (choices, version) = self.sections.choices.held.as_ref()?;
        let versions = &self.choices;
        if *version <= seen || versions.withdrawn > seen {
            return None;
        }
        let fields: BTreeMap<_, _> = versions
            .fields
            .iter()
            .filter(|(_, version)| **version > seen)
            .filter_map(|(name, _)| Some((name.clone(), choices.fields.get(name)?.clone())))
            .collect();
        Some(ChoicesPart {
            checked: (versions.checked > seen).then_some(choices.checked),
            fields: (!fields.is_empty()).then_some(fields),
            calibration: (versions.calibration > seen).then(|| choices.calibration.clone()),
            gpu_discovered: (versions.gpu_discovered > seen).then_some(choices.gpu_discovered),
            recent_languages: (versions.recent_languages > seen)
                .then(|| choices.recent_languages.clone()),
        })
    }
}

pub(crate) struct View {
    feeds: BTreeSet<Feed>,
    version: Option<u64>,
    sections: SeenSections,
    collections: SeenLists,
}

impl View {
    pub(crate) fn new(feeds: BTreeSet<Feed>) -> Self {
        Self {
            feeds,
            version: None,
            sections: SeenSections::default(),
            collections: SeenLists::default(),
        }
    }

    pub(crate) fn feeds(&self) -> &BTreeSet<Feed> {
        &self.feeds
    }

    pub(crate) fn watch(&mut self, feeds: BTreeSet<Feed>) {
        self.sections.forget_unwatched(&feeds);
        self.collections.forget_unwatched(&feeds);
        self.feeds = feeds;
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new(std::mem::take(&mut self.feeds));
    }

    pub(crate) fn take(&mut self, state: &State) -> Option<StateUpdate> {
        let store = state.store();
        let choices = self
            .sections
            .choices
            .and_then(|seen| store.choices_part(seen));
        if choices.is_some() {
            self.sections.choices = store
                .sections
                .choices
                .held
                .as_ref()
                .map(|(_, version)| *version);
        }
        let (sections, sections_changed) = store.sections.news(&mut self.sections, &self.feeds);
        let (collections, collections_changed) =
            store.collections.news(&mut self.collections, &self.feeds);
        let previous = self.version;
        if previous.is_some() && !sections_changed && !collections_changed && choices.is_none() {
            return None;
        }
        self.version = Some(store.version);
        Some(StateUpdate {
            version: store.version,
            previous,
            sections,
            collections,
            parts: choices.map(|choices| {
                Box::new(StateParts {
                    choices: Some(choices),
                })
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use puripuly_messages::{CalibrationChoices, FieldRule, NumberRange, OperationStatus};
    use serde_json::json;

    fn operation(id: u64, progress: u8) -> Operation {
        Operation {
            id: id.to_string(),
            command: "trial".into(),
            status: OperationStatus::Running,
            progress_percent: Some(progress),
            code: None,
            message: None,
            field: None,
            needs: None,
            diagnostic_id: None,
        }
    }

    fn choices(checked: bool, fields: &BTreeMap<String, FieldRule>) -> ChoicesState {
        ChoicesState {
            checked,
            fields: fields.clone(),
            calibration: CalibrationChoices {
                anchors: Vec::new(),
                distance: NumberRange {
                    minimum: 0.0,
                    maximum: 1.0,
                },
                offset_step: 0.1,
                text_scales: Vec::new(),
            },
            gpu_discovered: false,
            recent_languages: Vec::new(),
        }
    }

    #[derive(Default)]
    struct Copy {
        version: Option<u64>,
        choices: Option<ChoicesState>,
        operations: IndexMap<String, Arc<Operation>>,
        parts: usize,
    }

    impl Copy {
        fn apply(&mut self, update: StateUpdate) {
            assert_eq!(update.previous, self.version);
            self.version = Some(update.version);
            if let Some(choices) = update.sections.choices {
                assert!(update.parts.is_none());
                self.choices = Some((*choices).clone());
            }
            if let Some(part) = update.parts.and_then(|parts| parts.choices) {
                let choices = self.choices.as_mut().unwrap();
                choices.checked = part.checked.unwrap_or(choices.checked);
                choices.fields.extend(part.fields.unwrap_or_default());
                self.parts += 1;
            }
            if let Some(update) = update.collections.operations {
                if update.reset {
                    self.operations.clear();
                }
                for id in update.drop {
                    self.operations.shift_remove(&id).unwrap();
                }
                for item in update.put {
                    self.operations.insert(item.id.clone(), item);
                }
                if let Some(order) = update.order {
                    self.operations = order
                        .iter()
                        .map(|id| (id.clone(), self.operations[id].clone()))
                        .collect();
                }
            }
        }
    }

    #[test]
    fn a_client_that_applies_every_update_has_the_same_state() {
        let mut number = 7u64;
        let mut pick = |most: u64| {
            number = number
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (number >> 33) % most
        };
        let state = State::default();
        let mut views = [View::new(BTreeSet::new()), View::new(BTreeSet::new())];
        let mut copies = [Copy::default(), Copy::default()];
        let mut fields: BTreeMap<String, FieldRule> = BTreeMap::new();
        for _ in 0..4_000 {
            match pick(10) {
                0..=2 => {
                    state.put(operation(pick(6), pick(3) as u8));
                }
                3 | 4 => {
                    state.remove::<Operation>(&pick(6).to_string());
                }
                5 => {
                    let first = pick(6);
                    let several = (0..pick(6)).map(|n| Arc::new(operation((first + n) % 6, 0)));
                    state.replace(several);
                }
                6 | 7 => {
                    let rule = json!({ "applies": true, "max_items": pick(3) });
                    let rule = serde_json::from_value(rule).unwrap();
                    fields.insert(pick(5).to_string(), rule);
                    state.set(choices(pick(2) == 0, &fields));
                }
                8 => {
                    fields.remove(&pick(5).to_string());
                    state.set(choices(true, &fields));
                }
                _ => {}
            }
            for (view, copy) in views.iter_mut().zip(&mut copies) {
                if pick(3) != 0 {
                    continue;
                }
                if pick(50) == 0 {
                    view.reset();
                    copy.version = None;
                }
                if let Some(update) = view.take(&state) {
                    copy.apply(update);
                }
                assert!(view.take(&state).is_none());
                assert_eq!(
                    copy.choices,
                    state.section::<ChoicesState>().map(|kept| (*kept).clone())
                );
                let store = state.store();
                let kept = &store.collections.operations.items;
                assert!(
                    copy.operations
                        .iter()
                        .eq(kept.iter().map(|(id, (item, _))| (id, item)))
                );
            }
        }
        assert!(copies.iter().all(|copy| copy.parts > 100));
    }

    #[test]
    fn a_private_feed_starts_whole_and_stops_when_unwatched() {
        let state = State::default();
        let line = json!({
            "id": "m", "kind": "user", "archived": false, "greets": false,
            "lines": ["hello"], "message": null, "status": [],
        });
        let mut view = View::new(BTreeSet::new());
        assert!(view.take(&state).is_some());
        let message: ChatMessage = serde_json::from_value(line).unwrap();
        state.put(message);
        assert!(view.take(&state).is_none());
        view.watch(BTreeSet::from([Feed::Chat]));
        let update = view
            .take(&state)
            .unwrap()
            .collections
            .chat_messages
            .unwrap();
        assert!(update.reset && update.put.len() == 1);
        view.watch(BTreeSet::new());
        state.remove::<ChatMessage>("m");
        assert!(view.take(&state).is_none());
        view.watch(BTreeSet::from([Feed::Chat]));
        let update = view
            .take(&state)
            .unwrap()
            .collections
            .chat_messages
            .unwrap();
        assert!(update.reset && update.put.is_empty());
    }
}

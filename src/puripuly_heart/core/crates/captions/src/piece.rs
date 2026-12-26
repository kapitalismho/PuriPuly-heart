use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use puripuly_base::{Piece, Time};

use crate::fragments::{Fragment, fragments};
use crate::speakers::Paint;
use crate::status::TextScale;

const SOURCE: usize = 0;
const TRANSLATION: usize = 1;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Slot {
    pub part: u32,
    pub order: u64,
    pub waits: bool,
    pub dormant: bool,
    pub since: Option<Time>,
    pub appearance: Option<u64>,
    pub changed: Option<Time>,
    pub upper: Option<Time>,
    pub protected: Option<Time>,
    places: [Option<usize>; 2],
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Shown {
    pub piece: Arc<Piece>,
    pub since: Time,
    pub last_visible: Option<Time>,
    pub from_source: bool,
    pub frozen: Option<bool>,
    pub pushed_out: bool,
    pub stopped: bool,
    pub paint: Paint,
    whole: bool,
    fragments: Vec<Fragment>,
    departed: [BTreeSet<usize>; 2],
    parts: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct View {
    pub now: Time,
    pub translating: bool,
    pub scale: TextScale,
}

impl Slot {
    pub fn new(part: u32, order: u64) -> Self {
        Self {
            part,
            order,
            waits: false,
            dormant: false,
            since: None,
            appearance: None,
            changed: None,
            upper: None,
            protected: None,
            places: [None; 2],
        }
    }
}

impl Shown {
    pub fn new(piece: Arc<Piece>, now: Time) -> Self {
        Self {
            piece,
            since: now,
            last_visible: None,
            from_source: false,
            frozen: None,
            pushed_out: false,
            stopped: false,
            paint: Paint::default(),
            whole: false,
            fragments: Vec::new(),
            departed: Default::default(),
            parts: 0,
        }
    }

    pub fn fragment(&self, slot: &Slot) -> Option<&Fragment> {
        self.fragments.get(self.place(slot)?)
    }

    pub fn first(&self, slot: &Slot) -> bool {
        self.place(slot) == Some(0)
    }

    pub fn cut(&self) -> bool {
        !self.whole
    }

    pub fn complete(&self, visible: impl Iterator<Item = u32>, slots: &[Slot]) -> bool {
        let places: BTreeSet<_> = visible
            .filter_map(|part| slots.iter().find(|slot| slot.part == part))
            .filter_map(|slot| self.place(slot))
            .collect();
        places.len() == self.fragments.len()
    }

    pub fn leave(&mut self, slot: &Slot) {
        for (departed, place) in self.departed.iter_mut().zip(slot.places) {
            departed.extend(place);
        }
    }

    pub fn hold(&mut self, slots: &mut Vec<Slot>, order: u64, registered: Option<Time>) {
        self.whole = true;
        self.from_source = true;
        self.fragments = whole(&self.piece.source.text);
        self.parts = 1;
        let mut slot = Slot::new(0, order);
        slot.waits = registered.is_some();
        slot.since = registered;
        slots.push(slot);
    }

    pub fn lay_out(
        &mut self,
        slots: &mut Vec<Slot>,
        orders: &mut u64,
        revised: bool,
        view: View,
        on_screen: impl Fn(u32) -> bool,
    ) -> bool {
        let piece = self.piece.clone();
        let from_source = !view.translating || piece.translation.is_none();
        let mut cuts = [
            fragments(&piece.source.text, view.scale.0),
            piece
                .translation
                .as_ref()
                .map(|text| fragments(text, view.scale.0))
                .unwrap_or_default(),
        ];
        let counts = [cuts[SOURCE].len(), cuts[TRANSLATION].len()];
        let side = side(from_source);
        let same_side = self.from_source == from_source;
        let mut removed = BTreeSet::new();
        let before: Vec<_> = slots.iter().map(|slot| slot.places).collect();
        if revised || same_side {
            for slot in slots.iter_mut() {
                if !slot.dormant
                    && same_side
                    && slot.places[side].is_some_and(|at| at >= counts[side])
                {
                    removed.insert(slot.part);
                }
                for (index, place) in slot.places.iter_mut().enumerate() {
                    if let Some(at) = place.take_if(|at| *at >= counts[index])
                        && slot.dormant
                    {
                        self.departed[index].insert(at);
                    }
                }
            }
        }

        for slot in slots.iter_mut().filter(|slot| slot.since.is_none()) {
            *orders += 1;
            slot.order = *orders;
            slot.since = Some(view.now);
            slot.waits = !on_screen(slot.part);
            slot.appearance = None;
            self.since = view.now;
        }

        let mut active: BTreeMap<_, _> = slots
            .iter()
            .filter(|slot| !removed.contains(&slot.part))
            .filter_map(|slot| Some((slot.places[side]?, slot.part)))
            .filter(|(at, _)| !self.departed[side].contains(at))
            .collect();
        let first_waiting = slots
            .iter()
            .filter(|slot| slot.waits && !slot.dormant)
            .min_by_key(|slot| slot.order)
            .filter(|_| !slots.iter().any(|slot| on_screen(slot.part)))
            .map(|slot| slot.part);
        let mut spare: Vec<_> = slots
            .iter()
            .filter(|slot| {
                !removed.contains(&slot.part)
                    && !active.values().any(|part| *part == slot.part)
                    && (on_screen(slot.part) || first_waiting == Some(slot.part))
            })
            .map(|slot| (slot.order, slot.part))
            .collect();
        spare.sort_unstable();
        let mut spare = spare.into_iter();
        for at in 0..counts[side] {
            if active.contains_key(&at) || self.departed[side].contains(&at) {
                continue;
            }
            let part = match spare.next() {
                Some((_, part)) => part,
                None => {
                    *orders += 1;
                    let mut slot = Slot::new(self.parts, *orders);
                    slot.waits = true;
                    slot.since = Some(view.now);
                    self.parts += 1;
                    slots.push(slot);
                    self.parts - 1
                }
            };
            active.insert(at, part);
        }

        let count = slots.len();
        let mut index = 0;
        slots.retain_mut(|slot| {
            let original = before.get(index).copied().unwrap_or_default();
            index += 1;
            let at = active
                .iter()
                .find(|(_, part)| **part == slot.part)
                .map(|(at, _)| *at);
            let stays = match at {
                Some(_) => true,
                None if slot.dormant || !revised => {
                    !removed.contains(&slot.part) && slot.places.iter().any(Option::is_some)
                }
                None => false,
            };
            if !stays {
                for (departed, place) in self.departed.iter_mut().zip(original) {
                    departed.extend(place);
                }
                return false;
            }
            slot.waits |= slot.dormant && at.is_some();
            slot.dormant = at.is_none();
            if at.is_some() {
                slot.places[side] = at;
            }
            true
        });
        self.whole = false;
        self.from_source = from_source;
        self.fragments = std::mem::take(&mut cuts[side]);
        slots.len() == count || slots.iter().any(|slot| !slot.dormant)
    }

    fn place(&self, slot: &Slot) -> Option<usize> {
        if self.whole {
            return Some(0);
        }
        slot.places[side(self.from_source)]
    }
}

fn side(from_source: bool) -> usize {
    if from_source { SOURCE } else { TRANSLATION }
}

fn whole(text: &Arc<str>) -> Vec<Fragment> {
    vec![Fragment {
        text: text.clone(),
        range: 0..text.len(),
        left_out: Vec::new(),
    }]
}

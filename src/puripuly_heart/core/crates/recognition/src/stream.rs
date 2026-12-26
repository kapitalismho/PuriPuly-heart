use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use puripuly_base::speech::{Block, Interruption, Position, SegmentId};

use crate::line::end_of;
use crate::machine::{Choice, SessionId};
use crate::service::Order;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stream {
    pub(crate) choice: Arc<Choice>,
    items: VecDeque<Order>,
    ordered: usize,
    session: Option<SessionId>,
}

impl Stream {
    pub(crate) fn new(choice: Arc<Choice>) -> Self {
        Self {
            choice,
            items: VecDeque::new(),
            ordered: 0,
            session: None,
        }
    }

    pub(crate) fn push(&mut self, item: Order) {
        self.items.push_back(item);
    }

    pub(crate) fn sound(&mut self, segment: Option<SegmentId>, block: Block) {
        self.push(Order::Sound { segment, block });
    }

    pub(crate) fn session(&self) -> Option<SessionId> {
        self.session
    }

    pub(crate) fn unsent(&self) -> bool {
        self.items.iter().take(self.ordered).any(is_sound)
    }

    pub(crate) fn unordered(&self) -> bool {
        self.items.iter().skip(self.ordered).any(is_sound)
    }

    pub(crate) fn first_unsent(&self) -> Option<Position> {
        self.items.iter().find_map(|item| match item {
            Order::Sound { block, .. } => Some(block.at),
            _ => None,
        })
    }

    pub(crate) fn samples(&self) -> usize {
        self.items.iter().map(samples).sum()
    }

    pub(crate) fn order_to(&mut self, session: SessionId) -> impl Iterator<Item = &Order> {
        if self.session != Some(session) {
            self.session = Some(session);
            self.ordered = 0;
        }
        let from = std::mem::replace(&mut self.ordered, self.items.len());
        self.items.range(from..)
    }

    pub(crate) fn give_back(&mut self) {
        self.session = None;
        self.ordered = 0;
    }

    pub(crate) fn sent(&mut self, up_to: Position) {
        let sent =
            self.items.iter().take(self.ordered).rposition(
                |item| matches!(item, Order::Sound { block, .. } if end_of(block) <= up_to),
            );
        if let Some(last) = sent {
            self.items.drain(..=last);
            self.ordered -= last + 1;
        }
    }

    pub(crate) fn settle_ordered(&mut self) {
        let kept = self
            .items
            .iter()
            .take(self.ordered)
            .rposition(is_sound)
            .map_or(0, |last| last + 1);
        self.items.drain(kept..self.ordered);
        self.ordered = kept;
    }

    pub(crate) fn cut(&mut self, segment: SegmentId) {
        let begin = self
            .items
            .iter()
            .position(
                |item| matches!(item, Order::Begin { segment: begun, .. } if *begun == segment),
            )
            .or_else(|| {
                self.items.iter().position(
                    |item| matches!(item, Order::Sound { segment: Some(of), .. } if *of == segment),
                )
            });
        if let Some(begin) = begin {
            self.items.truncate(begin);
            self.ordered = self.ordered.min(begin);
        }
    }

    pub(crate) fn ordered_within(&self, span: &Range<Position>) -> bool {
        self.items
            .iter()
            .take(self.ordered)
            .any(|item| within(item, span))
    }

    pub(crate) fn drop_segment(&mut self, segment: SegmentId, span: &Range<Position>) {
        let mut later = self.items.split_off(self.ordered);
        let mut dropped = 0;
        let mut kept = 0;
        later.retain(|item| {
            if within(item, span) {
                dropped += samples(item);
                return false;
            }
            let marks = matches!(
                item,
                Order::Begin { segment: of, .. } | Order::End { segment: of, .. } if *of == segment
            );
            kept += usize::from(!marks && dropped == 0);
            !marks
        });
        if dropped > 0 && self.ordered + kept > 0 {
            later.insert(kept, gap(dropped));
        }
        self.items.append(&mut later);
    }

    pub(crate) fn drop_ordered(&mut self) {
        self.items.drain(..self.ordered);
        self.give_back();
    }

    pub(crate) fn drop_oldest(&mut self, most: usize) {
        let mut held = self.samples();
        let mut dropped = 0;
        while held > most
            && let Some(item) = self.items.remove(self.ordered)
        {
            held -= samples(&item);
            dropped += samples(&item);
        }
        if dropped > 0 {
            self.items.insert(self.ordered, gap(dropped));
        }
    }
}

fn within(item: &Order, span: &Range<Position>) -> bool {
    matches!(item, Order::Sound { block, .. } if span.contains(&block.at))
}

fn gap(samples: usize) -> Order {
    Order::Interrupted(Interruption::Lost {
        samples: Some(samples as u64),
    })
}

fn is_sound(item: &Order) -> bool {
    matches!(item, Order::Sound { .. })
}

fn samples(item: &Order) -> usize {
    match item {
        Order::Sound { block, .. } => block.samples.len(),
        _ => 0,
    }
}

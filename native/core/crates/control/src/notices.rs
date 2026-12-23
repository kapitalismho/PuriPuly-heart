use std::sync::Arc;

use puripuly_base::{Channel, Failure, Turn, TurnId};
use puripuly_captions::Report;
use puripuly_catalog::{Diagnostic, Event as Happened, turn_identity};
use puripuly_host::Circumstances;
use puripuly_messages::AlertTone;
use puripuly_translation::message;
use puripuly_view::failure_message;

use crate::core::{Core, Plan, Shared};
use crate::edits;
use crate::publish::models;
use crate::runtime::{Notice, Runtime};

impl<R: Runtime> Shared<R> {
    pub fn heard(self: &Arc<Self>, notice: Notice) {
        self.change(|core| match notice {
            Notice::Captions(status) => core.captions = status,
            Notice::CaptionsReport(report) => core.captions_reported(report),
            Notice::Vrchat(status) => core.vrchat = status,
            Notice::OscDisabled(disabled) => core.osc_disabled = disabled,
            Notice::Dictionary(state) => {
                core.operations
                    .progress("models.download", state.status.percent());
                core.evidence_mut().models = models(&state);
                core.dictionary = state;
            }
            Notice::ReadingsChanged => core.redraw = true,
            Notice::Turn(turn) => self.turn_moved(core, &turn),
            Notice::Withdrawn(turn) => core.withdraw(turn),
            Notice::ChatboxSent(turn) => core.events.publish(Happened::ChatboxSent { turn }),
            Notice::Failed {
                failure,
                channel,
                turn,
            } => {
                self.failed(core, &failure, channel, turn);
            }
        });
    }

    fn turn_moved(&self, core: &mut Core<R>, turn: &Turn) {
        core.events.publish_turn(turn);
        if !turn.typed {
            let direct = core.settings.uses_direct_voice(turn.channel);
            core.live.show(turn, direct);
        }
        let before = core.history.entries().len();
        if core.history.apply(self.clock.now(), turn) {
            core.times
                .entry(turn.id)
                .or_insert_with(crate::start::time_of_day);
            core.redraw |= core.history.entries().len() < before;
            core.conversation_moved(turn.id, turn.channel);
        }
    }

    fn failed(
        &self,
        core: &mut Core<R>,
        failure: &Failure,
        channel: Option<Channel>,
        turn: Option<TurnId>,
    ) {
        let identity = turn.map(turn_identity);
        let recorded = Diagnostic(self.failures.report_as(
            failure,
            &Circumstances {
                channel,
                turn_id: identity.as_deref(),
                ..Circumstances::default()
            },
        ));
        core.events.publish(Happened::Error {
            channel,
            turn,
            failure: &recorded,
        });
        let id = recorded
            .0
            .get("diagnostic_id")
            .and_then(|id| id.as_str())
            .map(str::to_owned);
        core.alerts
            .add(failure_message(message(failure)), AlertTone::Error, id);
    }
}

impl<R: Runtime> Core<R> {
    fn withdraw(&mut self, turn: TurnId) {
        self.events.withdraw(turn);
        let channel = self
            .history
            .entries()
            .iter()
            .rev()
            .find(|entry| entry.id == turn)
            .map(|e| e.channel);
        if let Some(channel) = channel
            && self.history.withdraw(turn)
        {
            self.conversation_moved(turn, channel);
        }
        for channel in [Channel::Own, Channel::Peer] {
            self.live.withdraw(channel, turn);
        }
    }

    fn captions_reported(&mut self, report: Report) {
        let plan = match report {
            Report::WindowMoved(position) => Plan::change(move |held| {
                edits::edit_settings(held, |settings| edits::move_window(settings, position))
            }),
            Report::Calibrated(draft) => Plan::change(move |held| {
                edits::edit_settings(held, |settings| edits::place(settings, &draft))
            }),
        };
        self.submit_own("settings.apply", plan);
    }
}

use std::sync::Arc;

use puripuly_base::{Channel, Failure, Origin, Turn, TurnId};
use puripuly_captions::Report;
use puripuly_catalog::{Diagnostic, Event as Happened, turn_identity};
use puripuly_host::Circumstances;
use puripuly_messages::AlertTone;
use puripuly_translation::message;
use puripuly_view::failure_message;

use crate::core::{Core, Plan, Shared};
use crate::edits;
use crate::runtime::{Notice, Runtime};

impl<R: Runtime> Shared<R> {
    pub fn heard(self: &Arc<Self>, notice: Notice) {
        if let Notice::Level(channel, reading) = &notice {
            self.measured(*channel, reading);
            return;
        }
        if let Notice::Wish(ticket, wish) = notice {
            self.avatar_wants(ticket, wish);
            return;
        }
        if let Notice::Command(report) = notice {
            self.voice_reported(report);
            return;
        }
        self.change(|core| match notice {
            Notice::Voice(status) => core.voice.status = status,
            Notice::LinkMoved => core.link.moved(self.runtime.link_status()),
            Notice::LinkSpeech(speech) => core.link.said(speech),
            Notice::Captions(status) => core.captions = status,
            Notice::CaptionsReport(report) => core.captions_reported(report),
            Notice::Vrchat(status) => core.vrchat = status,
            Notice::OscDisabled(disabled) => core.osc_disabled = disabled,
            Notice::Dictionary(state) => {
                core.operations
                    .progress(puripuly_readings::DICTIONARY_ID, state.status.percent());
                core.dictionary = state;
                core.list_models();
            }
            Notice::ReadingsChanged => core.redraw = true,
            Notice::Listening(channel, state) => {
                let refused = state.refused.clone();
                let replaced = core.replaced.moved(channel, &state, &core.settings);
                let circumstances = Circumstances {
                    channel: Some(channel),
                    ..Circumstances::default()
                };
                let troubles = state.trouble.iter().map(|trouble| &*trouble.failure);
                for failure in troubles.chain(state.voices.iter().map(|voice| &voice.failure)) {
                    self.failures.report_as(failure, &circumstances);
                }
                if core.sound.set(channel, state) {
                    core.events.publish(Happened::Capture { channel });
                }
                if let Some(refused) = refused.filter(|_| replaced) {
                    core.put_back(channel, refused);
                }
            }
            Notice::Level(..) | Notice::Wish(..) | Notice::Command(_) => {}
            Notice::Microphone(state) => core.sound.microphone_moved(&self.failures, state),
            Notice::Loopback(captured) => core.sound.pc_sound_moved(&self.failures, captured),
            Notice::Microphones(listing) => core.list_microphones(listing),
            Notice::Models => core.models_moved(self.runtime.model_snapshot()),
            Notice::Processor(channel, status) => core.machines.moved(channel, status),
            Notice::Gpu(status) => core.gpus_moved(status),
            Notice::Gemma(status) => core.gemma_moved(&self.failures, status),
            Notice::Turn(turn) => self.turn_moved(core, &turn),
            Notice::Withdrawn(turn) => core.withdraw(turn),
            Notice::ChatboxSent(turn) => core.events.publish(Happened::ChatboxSent { turn }),
            Notice::Managed(status) => core.managed_moved(status),
            Notice::ManagedKeyChanged => {
                let shared = self.clone();
                self.spawn(async move {
                    shared.account_changed().await;
                });
            }
            Notice::TrialUsedUp => core.trial_used_up(),
            Notice::ChatGptMoved => core.chatgpt_moved(self.runtime.chatgpt()),
            Notice::PhotoMoved => {}
            Notice::ChatMoved => core.chat_moved = true,
            Notice::Failed {
                failure,
                channel,
                turn,
            } => {
                self.failed(core, &failure, channel, turn);
            }
        });
    }

    fn turn_moved(&self, core: &mut Core<R>, turn: &Arc<Turn>) {
        core.events.publish_turn(turn);
        if let Some(puri) = self.runtime.chat() {
            puri.heard(turn);
        }
        core.live.show(turn, turn.origin == Origin::Direct);
        let before = core.history.entries().len();
        if core.history.apply(self.clock.now(), turn) {
            let newest = core.history.entries().back().map(|entry| entry.id);
            let inserted = !core.times.contains_key(&turn.id) && newest != Some(turn.id);
            core.redraw |= inserted;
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
        let mut told = message(failure);
        if channel.is_some() && turn.is_none() {
            told.id = "stt.failure".to_owned();
        }
        core.alerts.add(failure_message(told), AlertTone::Error, id);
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
            Report::Drawn(turn, channel) => {
                self.events
                    .publish(Happened::CaptionShown { turn, channel });
                return;
            }
            Report::Seen(..) => return,
        };
        self.submit_own("settings.apply", plan);
    }
}

use puripuly_host::{Client, Follow, Handler, HostEvent, Reply};
use puripuly_messages::Feed;
use puripuly_messages::request::{Method, Subscription};

use crate::core::{Core, Shared};
use crate::runtime::Runtime;
use crate::schedule::SessionId;
use crate::start::Control;

fn session(client: &Client) -> SessionId {
    SessionId(client.number())
}

impl<R: Runtime> Shared<R> {
    fn tell_who_watches(&self, core: &Core<R>) {
        if let Some(puri) = self.runtime.chat() {
            let watches = |(_, client): &(SessionId, Client)| client.watches(Feed::Chat);
            puri.on_screen(core.sessions.iter().any(watches));
        }
    }
}

impl<R: Runtime> Handler for Control<R> {
    fn notify(&self, event: HostEvent) {
        match event {
            HostEvent::Joined(client) => self.shared.change(|core| {
                core.sessions.push((session(&client), client));
                self.shared.measure_wanted(core);
                self.shared.tell_who_watches(core);
            }),
            HostEvent::FeedsChanged => self.shared.change(|core| {
                self.shared.measure_wanted(core);
                self.shared.tell_who_watches(core);
            }),
            HostEvent::Left(client) => self.shared.change(|core| {
                let session = session(&client);
                core.sessions.retain(|(known, _)| *known != session);
                core.end_placement(session);
                self.shared.stop_dictation_of(core, session);
                self.shared.measure_wanted(core);
                self.shared.tell_who_watches(core);
            }),
            HostEvent::StopListening => self.shared.stop_listening(),
            HostEvent::Command { client, command } => {
                self.shared
                    .client_command(session(&client), command, |answer| match answer {
                        Ok(accepted) => client.post(accepted),
                        Err(refused) => client.post(refused),
                    });
            }
            HostEvent::Cancel { client, id } => {
                self.shared.client_cancel(id, |answer| match answer {
                    Ok(accepted) => client.post(accepted),
                    Err(refused) => client.post(refused),
                });
            }
            HostEvent::StopCore(_) => {
                self.shared.stop_asked.send_replace(true);
            }
        }
    }

    fn request(&self, method: Method) -> Reply {
        Box::pin(self.shared.clone().answer(method, None))
    }

    fn follow(&self, wanted: Subscription) -> Follow {
        Box::pin(std::future::ready(self.shared.follow_events(wanted)))
    }
}

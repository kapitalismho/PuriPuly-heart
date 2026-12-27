use std::pin::Pin;

use puripuly_host::{Client, Follow, Handler, HostEvent, Reply};
use puripuly_messages::Feed;
use puripuly_messages::request::{Method, Subscription};

use crate::core::{Core, Shared};
use crate::runtime::Runtime;
use crate::schedule::SessionId;
use crate::start::Control;

impl<R: Runtime> Control<R> {
    fn session(&self, client: &Client) -> SessionId {
        self.shared.change(|core| {
            let known = core
                .sessions
                .iter()
                .find(|(_, known)| known.id() == client.id());
            if let Some((session, _)) = known {
                return *session;
            }
            core.last_session += 1;
            let session = SessionId(core.last_session);
            core.sessions.push((session, client.clone()));
            session
        })
    }

    fn left(&self, client: &Client) {
        self.shared.change(|core| {
            let place = core
                .sessions
                .iter()
                .position(|(_, known)| known.id() == client.id());
            if let Some(place) = place {
                let (session, _) = core.sessions.remove(place);
                core.end_placement(session);
                self.shared.stop_dictation_of(core, session);
                self.shared.measure_wanted(core);
                self.shared.tell_who_watches(core);
            }
        });
    }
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
    fn prepare(&self) -> Pin<Box<dyn Future<Output = ()> + Send>> {
        Box::pin(std::future::ready(()))
    }

    fn notify(&self, event: HostEvent) {
        match event {
            HostEvent::Joined(client) | HostEvent::FeedsChanged(client) => {
                self.session(&client);
                self.shared.change(|core| {
                    self.shared.measure_wanted(core);
                    self.shared.tell_who_watches(core);
                });
            }
            HostEvent::Left(client) => self.left(&client),
            HostEvent::StopListening => self.shared.stop_listening(),
            HostEvent::Command { client, command } => {
                let session = self.session(&client);
                self.shared
                    .client_command(session, command, |answer| match answer {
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

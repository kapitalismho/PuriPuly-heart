use puripuly_base::Channel;
use puripuly_base::speech::Recognized;
use puripuly_control::runtime::Notice;
use puripuly_conversation::Event;
use puripuly_gemma::GemmaHandle;
use puripuly_listening::{News, Phase};
use puripuly_local::{Local, Model};
use puripuly_models::{Package, Release};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio::sync::watch;

use crate::demand::Demand;
use crate::greetings::Greetings;
use crate::link::DirectLink;
use crate::turns::Turns;

pub async fn tell_news(
    mut news: UnboundedReceiver<News>,
    mut greetings: Greetings,
    turns: Turns,
    demand: Demand,
    link: DirectLink,
    notices: UnboundedSender<Notice>,
) {
    while let Some(news) = news.recv().await {
        let notice = match news {
            News::Recognized(recognized) => {
                if !matches!(recognized, Recognized::Guess { .. }) {
                    link.link.recognized(recognized.clone());
                }
                turns.happened(Event::Recognized(recognized));
                continue;
            }
            News::Voiced(channel, voiced) => {
                turns.happened(Event::Voiced(channel, voiced));
                continue;
            }
            News::Connected(channel) => {
                greetings.connected(channel);
                continue;
            }
            News::Stopped(channel) => {
                turns.happened(Event::Stopped(channel));
                continue;
            }
            News::State(channel, state) => {
                greetings.moved(channel, &state);
                link.captures(channel, &state);
                match channel {
                    Channel::Own => demand.talks(state.phase == Phase::On),
                    Channel::Peer => demand.listens(state.wanted),
                }
                Notice::Listening(channel, state)
            }
            News::Level(channel, reading) => Notice::Level(channel, reading),
            News::Captured(captured) => Notice::Loopback(captured),
            News::Failed(channel, failure) => Notice::Failed {
                failure: failure.as_ref().clone(),
                channel: Some(channel),
                turn: None,
            },
        };
        if notices.send(notice).is_err() {
            return;
        }
    }
}

pub fn tell_changes<T: Clone + Send + Sync + 'static>(
    mut watched: watch::Receiver<T>,
    notices: UnboundedSender<Notice>,
    notice: impl Fn(T) -> Notice + Send + 'static,
) {
    tokio::spawn(async move {
        watched.mark_changed();
        while watched.changed().await.is_ok() {
            let now = watched.borrow_and_update().clone();
            if notices.send(notice(now)).is_err() {
                return;
            }
        }
    });
}

pub async fn let_go(mut asked: UnboundedReceiver<Release>, local: Local, gemma: GemmaHandle) {
    while let Some(Release { package, answer }) = asked.recv().await {
        let (local, gemma) = (local.clone(), gemma.clone());
        tokio::spawn(async move {
            let _ = answer.send(is_free(package, &local, &gemma).await);
        });
    }
}

async fn is_free(package: Package, local: &Local, gemma: &GemmaHandle) -> bool {
    let model = Model::ALL
        .into_iter()
        .find(|model| Package::from_id(model.id()) == Some(package));
    match model {
        Some(model) => local.release(model).await,
        None => gemma.vacate(package).await,
    }
}

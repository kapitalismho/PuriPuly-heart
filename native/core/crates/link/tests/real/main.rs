mod common;

use std::time::{Duration, Instant};

use common::{Network, PATIENCE, Person, Python};
use puripuly_link::{Program, Route};
use serde_json::json;

const SOON: Duration = Duration::from_secs(5);
const LONG_ENOUGH: Duration = Duration::from_secs(2);

async fn share(first: Program, second: Program) {
    let pair = ["usr_ada", "usr_bob"];
    let mut ada = Person::new("usr_ada", first).await;
    let mut bob = Person::new("usr_bob", second).await;
    let began = Instant::now();
    ada.link.start().await.expect("started");
    bob.link.start().await.expect("started");
    ada.enters("one", &pair);
    bob.enters("one", &pair);
    ada.direct().await;
    bob.direct().await;
    println!("both share after {:?}", began.elapsed());

    ada.says("좋은 아침이에요.");
    let heard = bob.hears(SOON).await.expect("the sentence of the other");
    assert_eq!(&*heard.text, "좋은 아침이에요.");
    bob.says("Good morning.");
    let heard = ada.hears(SOON).await.expect("the answer");
    assert_eq!(&*heard.text, "Good morning.");
    let shown = ada.link.status().participants;
    assert_eq!(shown.len(), 1);
    assert_eq!(shown[0].name.as_deref(), Some("bob"));

    bob.enters("two", &["usr_bob", "usr_eve"]);
    bob.until("shares no more", |status| status.route != Route::Direct)
        .await;
    bob.says("Not for the old room.");
    assert!(ada.hears(LONG_ENOUGH).await.is_none());
    ada.until("falls back", |status| status.route != Route::Direct)
        .await;

    bob.enters("one", &pair);
    let began = Instant::now();
    ada.direct().await;
    bob.direct().await;
    println!("both share again after {:?}", began.elapsed());

    let began = Instant::now();
    bob.link.stop().await.expect("stopped");
    println!("stopped after {:?}", began.elapsed());
    ada.until("falls back", |status| status.route != Route::Direct)
        .await;
    println!("noticed after {:?}", began.elapsed());
    ada.link.close().await;
    bob.link.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn two_of_ours_share_and_stop_sharing() {
    let network = Network::ours().await;
    share(network.ours_program(), network.ours_program()).await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PURIPULY_NODE and `npm ci` in native/p2p"]
async fn ours_shares_with_the_node_helper() {
    let network = Network::of_node();
    share(network.ours_program(), network.node_program()).await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PURIPULY_NODE and `npm ci` in native/p2p"]
async fn the_node_helper_shares_with_ours() {
    let network = Network::of_node();
    share(network.node_program(), network.ours_program()).await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PURIPULY_NODE and `npm ci` in native/p2p"]
async fn two_node_helpers_share() {
    let network = Network::of_node();
    share(network.node_program(), network.node_program()).await;
}

#[cfg(windows)]
#[tokio::test(flavor = "multi_thread")]
async fn a_killed_helper_is_noticed_and_comes_back() {
    let network = Network::ours().await;
    let copy = common::Copied::new();
    let pair = ["usr_ada", "usr_bob"];
    let mut ada = Person::new("usr_ada", copy.program(&network)).await;
    let mut bob = Person::new("usr_bob", network.ours_program()).await;
    ada.link.start().await.expect("started");
    bob.link.start().await.expect("started");
    ada.enters("one", &pair);
    bob.enters("one", &pair);
    ada.direct().await;
    bob.direct().await;
    copy.kill();
    let began = Instant::now();
    ada.until("falls back", |status| status.route != Route::Direct)
        .await;
    println!("its own side falls back after {:?}", began.elapsed());
    bob.until("falls back", |status| status.route != Route::Direct)
        .await;
    println!("the other side falls back after {:?}", began.elapsed());
    ada.direct().await;
    bob.direct().await;
    println!("both share again after {:?}", began.elapsed());
    assert!(began.elapsed() < Duration::from_secs(10));
    ada.says("Here again.");
    let heard = bob.hears(SOON).await.expect("the sentence");
    assert_eq!(&*heard.text, "Here again.");
    bob.says("Good.");
    assert!(ada.hears(SOON).await.is_some());
    ada.link.close().await;
    bob.link.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_invitation_brings_two_together_without_a_common_room() {
    let network = Network::ours().await;
    let mut ada = Person::new("usr_ada", network.ours_program()).await;
    let bob = Person::new("usr_bob", network.ours_program()).await;
    let invitation = ada.link.invite().await.expect("an invitation");
    assert!(bob.link.join(&invitation).await.expect("an answer"));
    ada.link.room(None, false);
    bob.link.room(None, false);
    ada.direct().await;
    bob.direct().await;
    ada.says("Hello.");
    let mut bob = bob;
    let heard = bob.hears(PATIENCE).await.expect("the sentence");
    assert_eq!(&*heard.text, "Hello.");
    ada.link.close().await;
    bob.link.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PURIPULY_PYTHON, PURIPULY_NODE and `npm ci` in native/p2p"]
async fn ours_shares_with_two_who_run_python() {
    let network = Network::of_node();
    let all = ["usr_ada", "usr_bob", "usr_cyd"];
    let mut ada = Person::new("usr_ada", network.ours_program()).await;
    let mut bob = Python::new("usr_bob", &network);
    let mut cyd = Python::new("usr_cyd", &network);
    ada.link.start().await.expect("started");
    ada.enters("one", &all);
    for python in [&mut bob, &mut cyd] {
        python.tell(&json!(["room", "one", all]));
    }
    let began = Instant::now();
    ada.direct().await;
    bob.until_direct(true).await;
    cyd.until_direct(true).await;
    println!("all three share after {:?}", began.elapsed());

    ada.says("좋은 아침이에요.");
    assert_eq!(bob.hears(SOON).await.as_deref(), Some("좋은 아침이에요."));
    assert_eq!(cyd.hears(SOON).await.as_deref(), Some("좋은 아침이에요."));
    bob.tell(&json!(["say", "Good \"morning\"."]));
    let heard = ada.hears(SOON).await.expect("bob's sentence");
    assert_eq!(&*heard.text, "Good \"morning\".");
    assert_eq!((heard.gap_ms, heard.at_pause), (Some(250), true));
    assert_eq!(cyd.hears(SOON).await.as_deref(), Some("Good \"morning\"."));
    cyd.tell(&json!(["say", "おはよう。"]));
    let other = ada.hears(SOON).await.expect("cyd's sentence");
    assert_eq!(&*other.text, "おはよう。");
    assert!(other.speaker != heard.speaker && other.color != heard.color);
    assert_eq!(bob.hears(SOON).await.as_deref(), Some("おはよう。"));

    cyd.tell(&json!(["room", "two", ["usr_cyd"]]));
    ada.until("falls back", |status| status.route != Route::Direct)
        .await;
    bob.until_direct(false).await;
    ada.says("Nobody else may read this.");
    assert_eq!(cyd.hears(LONG_ENOUGH).await, None);

    ada.enters("one", &all[..2]);
    bob.tell(&json!(["room", "one", all[..2]]));
    let began = Instant::now();
    ada.direct().await;
    bob.until_direct(true).await;
    println!("the two who stayed share after {:?}", began.elapsed());
    ada.says("Only us now.");
    assert_eq!(bob.hears(SOON).await.as_deref(), Some("Only us now."));
    assert_eq!(cyd.hears(LONG_ENOUGH).await, None);

    ada.link.stop().await.expect("stopped");
    bob.until_direct(false).await;
    ada.link.close().await;
}

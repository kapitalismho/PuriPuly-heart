use puripuly_secrets::Backend;

use super::*;
use crate::chatgpt::session::Tokens;

#[tokio::test]
async fn an_account_stored_by_another_program_is_seen_when_asked_for() {
    let folder = tempfile::tempdir().unwrap();
    let secrets = SecretStore::with_backend(Backend::EncryptedFile {
        path: folder.path().join("secrets"),
        passphrase: Secret::from("test".to_owned()),
    });
    let (chatgpt, _reports) = crate::chatgpt::start(crate::chatgpt::Setup {
        secrets: secrets.clone(),
        http: HttpClients::new(),
    });
    let signed_in = || chatgpt.watch().borrow().signed_in;
    chatgpt.look().await;
    assert_eq!(signed_in(), Some(false));
    for name in [CLIENT_ID, REFRESH_TOKEN] {
        let stored = secrets.set(name, Secret::from("someone".to_owned())).await;
        stored.unwrap();
    }
    chatgpt.look().await;
    assert_eq!(signed_in(), Some(true));
}

#[tokio::test]
async fn closing_waits_for_a_running_renewal_and_stores_its_token() {
    let folder = tempfile::tempdir().unwrap();
    let secrets = SecretStore::with_backend(Backend::EncryptedFile {
        path: folder.path().join("secrets"),
        passphrase: Secret::from("test".to_owned()),
    });
    for (name, value) in [(CLIENT_ID, "client"), (REFRESH_TOKEN, "spent")] {
        let stored = secrets.set(name, Secret::from(value.to_owned())).await;
        stored.unwrap();
    }
    let (reports, _reported) = mpsc::unbounded_channel();
    let (commands, inbox) = mpsc::unbounded_channel();
    let (status, mut looked) = watch::channel(Status::default());
    let mut owner = Owner::new(
        secrets.clone(),
        HttpClients::new(),
        reports,
        watch::channel(0).0,
        status,
    );
    owner.session.on_event(Event::Wanted { now: 0 });
    let account = owner.account().await.unwrap();
    owner.session.on_event(Event::Found(account));
    let (server_answers, answered) = oneshot::channel();
    owner
        .renewing
        .spawn(async move { Renewal::Granted(answered.await.unwrap()) });
    let (done, closed) = oneshot::channel();
    commands.send(Command::Close(done)).ok().unwrap();
    let running = tokio::spawn(owner.run(inbox));

    looked.changed().await.unwrap();
    assert!(!running.is_finished(), "closed without the renewal");
    let tokens = Tokens {
        access: Secret::from("access".to_owned()),
        refresh: Secret::from("renewed".to_owned()),
        ends_at: u64::MAX,
    };
    server_answers.send(tokens).unwrap();
    closed.await.unwrap();
    let kept = secrets.get(REFRESH_TOKEN).await.unwrap();
    assert_eq!(kept, Some(Secret::from("renewed".to_owned())));
}

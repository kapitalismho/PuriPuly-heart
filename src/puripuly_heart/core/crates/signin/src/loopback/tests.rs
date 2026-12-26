use puripuly_network::HttpClients;

use super::*;

async fn open(loopback: &str, query: &str) -> (u16, String) {
    let http = HttpClients::new();
    let response = http
        .nearby()
        .unwrap()
        .get(format!("{loopback}{query}"))
        .send()
        .await
        .unwrap();
    (response.status().as_u16(), response.text().await.unwrap())
}

fn anywhere(service: Service) -> Loopback {
    Loopback::bind_first(service, &[0], "en").unwrap()
}

#[tokio::test]
async fn a_wrong_or_old_state_is_refused_without_ending_the_sign_in() {
    for service in [Service::ChatGpt, Service::Discord, Service::OpenRouter] {
        refuses_what_was_not_asked_for(service).await;
    }
}

async fn refuses_what_was_not_asked_for(service: Service) {
    let loopback = anywhere(service);
    let uri = loopback.redirect_uri();
    let waiting = tokio::spawn(async move { loopback.wait("right").await });
    for query in [
        "?state=old&code=stolen",
        "?state=old&error=access_denied",
        "?code=stolen",
        "?state=right&state=right&code=stolen",
        "?state=right&code=a&error=b",
        "?state=right",
    ] {
        assert_eq!(open(&uri, query).await.0, 400, "{query}");
    }
    let elsewhere = uri.replace("callback", "elsewhere");
    assert_eq!(open(&elsewhere, "?state=right&code=stolen").await.0, 404);
    let (status, page) = open(&uri, "?state=right&code=a%2Fb+c&client_id=me").await;
    assert_eq!((status, page), (200, page::render("en")));
    let returned = waiting.await.unwrap();
    assert_eq!(returned.answer.as_deref(), Ok("a/b c"));
    assert_eq!(returned.client_id.as_deref(), Some("me"));
}

#[tokio::test]
async fn the_next_registered_address_is_used_when_a_port_is_taken() {
    let registered: [(Service, &[u16], &str); 3] = [
        (Service::ChatGpt, &[1455, 1456, 1457, 0], "/auth/callback"),
        (
            Service::Discord,
            &[62187, 62188, 62189],
            "/discord/callback",
        ),
        (Service::OpenRouter, &[3000], "/callback"),
    ];
    for (service, ports, path) in registered {
        assert_eq!((service.ports(), service.path()), (ports, path));
    }
    let holder = anywhere(Service::Discord);
    let taken = holder.port();
    let next = Loopback::bind_first(Service::Discord, &[taken, 0], "en").unwrap();
    assert_ne!(next.port(), taken);
    let uri = format!("http://127.0.0.1:{}/discord/callback", next.port());
    assert_eq!(next.redirect_uri(), uri);
    assert!(Loopback::bind_first(Service::Discord, &[taken], "en").is_err());
}

#[tokio::test]
async fn no_other_program_can_share_the_port() {
    let loopback = anywhere(Service::Discord);
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, loopback.port()));
    let intruder = TcpSocket::new_v4().unwrap();
    intruder.set_reuseaddr(true).unwrap();
    assert!(intruder.bind(address).is_err());
}

#[tokio::test]
async fn giving_up_closes_the_port() {
    let loopback = anywhere(Service::ChatGpt);
    let port = loopback.port();
    let waiting = tokio::spawn(async move { loopback.wait("right").await });
    tokio::task::yield_now().await;
    waiting.abort();
    assert!(waiting.await.err().unwrap().is_cancelled());
    exclusive(port).unwrap();
}

#[test]
fn the_page_is_the_one_python_shows() {
    for (locale, theirs) in crate::exported::values("pages.json").as_object().unwrap() {
        assert_eq!(page::render(locale), theirs.as_str().unwrap(), "{locale}");
    }
}

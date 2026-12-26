use puripuly_settings::Url;

pub type Origin = (&'static str, String, u16);

pub fn parse(text: &str) -> Option<Url> {
    Url::split(text).filter(|url| url.port().is_ok())
}

pub fn origin(url: &Url) -> Option<Origin> {
    let (scheme, default) = match url.scheme.as_str() {
        "http" | "ws" => ("http", 80),
        "https" | "wss" => ("https", 443),
        _ => return None,
    };
    let port = url.port().ok()?.unwrap_or(default);
    url.host().map(|host| (scheme, host, port))
}

pub fn plain(url: &Url, schemes: &[&str]) -> bool {
    schemes.contains(&url.scheme.as_str())
        && url.host().is_some()
        && url.sign_in() == ("", "")
        && url.query.is_empty()
        && url.fragment.is_empty()
}

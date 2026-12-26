use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustls::crypto::CryptoProvider;
use rustls::{ClientConfig, RootCertStore};
use url::Url;

use crate::TransportError;

const INTERNET_SETTINGS: &str = r"Software\Microsoft\Windows\CurrentVersion\Internet Settings";

pub(crate) const INVALID_TLS: &str = "invalid_tls_configuration";
const CLOSED_DOOR: &str = "http://127.0.0.1:0";
const INVALID_PROXY: &str = "invalid_proxy_configuration";
const UNSUPPORTED_PROXY: &str = "unsupported_proxy_configuration";

pub fn proxy_for(target: &Url) -> Result<Option<Url>, TransportError> {
    Proxies::now().proxy_for(target)
}

#[derive(Clone, PartialEq)]
pub(crate) struct Proxies {
    environment: Environment,
    system: SystemProxies,
}

#[derive(Clone, PartialEq)]
struct Environment(BTreeMap<String, String>);

#[derive(Clone, Default, PartialEq)]
struct SystemProxies {
    proxies: BTreeMap<String, String>,
    bypass: String,
}

impl Environment {
    fn read(variables: impl Iterator<Item = (String, String)>) -> Self {
        let proxies = variables.filter_map(|(name, value)| {
            let scheme = name.to_lowercase().strip_suffix("_proxy")?.to_owned();
            (!value.is_empty()).then(|| {
                let value = if scheme == "no" {
                    value
                } else {
                    with_scheme(&value)
                };
                (scheme, value)
            })
        });
        Self(proxies.collect())
    }
}

impl Proxies {
    pub(crate) fn now() -> Self {
        let variables = std::env::vars_os().filter_map(|(name, value)| {
            let name = name.into_string().ok()?;
            Some((name, value.to_string_lossy().into_owned()))
        });
        Self {
            environment: Environment::read(variables),
            system: SystemProxies::read(),
        }
    }

    pub(crate) fn door_to(&self, target: &Url) -> Option<Url> {
        self.proxy_for(target)
            .unwrap_or_else(|_| Some(Url::parse(CLOSED_DOOR).expect("a constant address")))
    }

    pub(crate) fn socket_door_to(&self, target: &Url) -> Option<Url> {
        let scheme = if target.scheme() == "http" {
            "ws"
        } else {
            "wss"
        };
        let mut target = target.clone();
        target
            .set_scheme(scheme)
            .expect("both are schemes with a host");
        self.door_to(&target)
    }

    fn proxy_for(&self, target: &Url) -> Result<Option<Url>, TransportError> {
        let Self {
            environment: Environment(variables),
            system,
        } = self;
        let host = target
            .host_str()
            .unwrap_or_default()
            .trim_matches(['[', ']'])
            .to_lowercase();
        let port = target.port_or_known_default().unwrap_or_default();
        if variables
            .get("no")
            .is_some_and(|excluded| excludes(excluded, &host, port))
        {
            return Ok(None);
        }
        let (socket, scheme): (&[&str], _) = match target.scheme() {
            "wss" => (&["wss", "socks"], "https"),
            "ws" => (&["ws", "socks"], "http"),
            scheme => (&[], scheme),
        };
        let chosen = socket
            .iter()
            .copied()
            .chain([scheme, "all"])
            .find_map(|name| variables.get(name));
        if let Some(proxy) = chosen {
            return usable(proxy).map(Some);
        }
        let chosen = [scheme, "all"]
            .into_iter()
            .find_map(|name| system.proxies.get(name));
        chosen
            .filter(|_| !system.bypasses(&host))
            .map(|proxy| usable(&with_scheme(proxy)))
            .transpose()
    }
}

fn with_scheme(proxy: &str) -> String {
    if proxy.contains("://") {
        proxy.to_owned()
    } else {
        format!("http://{proxy}")
    }
}

fn excludes(excluded: &str, host: &str, port: u16) -> bool {
    let authority = format!("{host}:{port}");
    excluded == "*"
        || excluded
            .split(',')
            .map(|name| name.trim().trim_start_matches('.').to_lowercase())
            .any(|name| {
                let suffix = format!(".{name}");
                !name.is_empty()
                    && (host == name
                        || authority == name
                        || host.ends_with(&suffix)
                        || authority.ends_with(&suffix))
            })
}

fn usable(proxy: &str) -> Result<Url, TransportError> {
    let url = Url::parse(proxy).map_err(|_| TransportError::Misconfigured(INVALID_PROXY))?;
    let is_address = url.has_host() && http::Uri::try_from(url.as_str()).is_ok();
    match url.scheme() {
        "http" | "https" | "socks5" | "socks5h" if !is_address => {
            Err(TransportError::Misconfigured(INVALID_PROXY))
        }
        "http" | "https" | "socks5h" => Ok(url),
        "socks5" => Url::parse(&format!("socks5h{}", &url.as_str()["socks5".len()..]))
            .map_err(|_| TransportError::Misconfigured(INVALID_PROXY)),
        _ => Err(TransportError::Misconfigured(UNSUPPORTED_PROXY)),
    }
}

#[cfg(test)]
impl Proxies {
    pub(crate) fn of_windows(server: &str) -> Self {
        Self {
            environment: Environment::read(std::iter::empty()),
            system: SystemProxies {
                proxies: SystemProxies::parse(server),
                bypass: String::new(),
            },
        }
    }
}

impl SystemProxies {
    fn read() -> Self {
        let Ok(settings) = windows_registry::CURRENT_USER.open(INTERNET_SETTINGS) else {
            return Self::default();
        };
        if settings.get_u32("ProxyEnable").unwrap_or_default() == 0 {
            return Self::default();
        }
        Self {
            proxies: Self::parse(&settings.get_string("ProxyServer").unwrap_or_default()),
            bypass: settings.get_string("ProxyOverride").unwrap_or_default(),
        }
    }

    fn parse(server: &str) -> BTreeMap<String, String> {
        if server.is_empty() {
            return BTreeMap::new();
        }
        if !server.contains(['=', ';']) {
            return ["http", "https"]
                .map(|scheme| (scheme.to_owned(), with_scheme(server)))
                .into();
        }
        let mut proxies: BTreeMap<String, String> = server
            .split(';')
            .map_while(|entry| entry.split_once('='))
            .map(|(scheme, address)| {
                let address = match scheme {
                    "socks" if !address.contains("://") => format!("socks4://{address}"),
                    _ => with_scheme(address),
                };
                (scheme.to_owned(), address)
            })
            .collect();
        if let Some(socks) = proxies.get("socks").cloned() {
            for scheme in ["http", "https"] {
                proxies
                    .entry(scheme.to_owned())
                    .or_insert_with(|| socks.clone());
            }
        }
        proxies
    }

    fn bypasses(&self, host: &str) -> bool {
        self.bypass
            .split(';')
            .map(|pattern| pattern.trim().to_lowercase())
            .any(|pattern| {
                pattern == "<local>" && !host.contains('.')
                    || !pattern.is_empty() && matches_wildcard(host.as_bytes(), pattern.as_bytes())
            })
    }
}

fn matches_wildcard(text: &[u8], pattern: &[u8]) -> bool {
    match pattern.split_first() {
        None => text.is_empty(),
        Some((b'*', rest)) => {
            (0..=text.len()).any(|skipped| matches_wildcard(&text[skipped..], rest))
        }
        Some((b'?', rest)) => !text.is_empty() && matches_wildcard(&text[1..], rest),
        Some((letter, rest)) => text.first() == Some(letter) && matches_wildcard(&text[1..], rest),
    }
}

pub(crate) fn system_trust() -> Result<ClientConfig, TransportError> {
    let provider = provider();
    let verifier = rustls_platform_verifier::Verifier::new(Arc::clone(&provider))
        .map_err(|_| TransportError::Misconfigured(INVALID_TLS))?;
    let builder = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|_| TransportError::Misconfigured(INVALID_TLS))?;
    Ok(speaking_http1(
        builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(verifier))
            .with_no_client_auth(),
    ))
}

pub(crate) fn environment_trust() -> Result<ClientConfig, TransportError> {
    let path = |name| {
        std::env::var_os(name)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    };
    if let Some(file) = path("SSL_CERT_FILE") {
        let certificates = rustls_native_certs::load_certs_from_paths(Some(&file), None).certs;
        return only(certificates)
            .filter(|_| file.is_file())
            .ok_or(TransportError::Misconfigured(INVALID_TLS));
    }
    if let Some(directory) = path("SSL_CERT_DIR") {
        let certificates =
            rustls_native_certs::load_certs_from_paths(None, Some(Path::new(&directory))).certs;
        return only(certificates)
            .filter(|_| directory.is_dir())
            .ok_or(TransportError::Misconfigured(INVALID_TLS));
    }
    system_trust()
}

fn only(certificates: Vec<rustls::pki_types::CertificateDer<'static>>) -> Option<ClientConfig> {
    let mut roots = RootCertStore::empty();
    let (added, _) = roots.add_parsable_certificates(certificates);
    let builder = ClientConfig::builder_with_provider(provider())
        .with_safe_default_protocol_versions()
        .ok()?;
    (added > 0).then(|| speaking_http1(builder.with_root_certificates(roots).with_no_client_auth()))
}

#[expect(deprecated, reason = "the other provider needs a C toolchain")]
fn provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn speaking_http1(mut config: ClientConfig) -> ClientConfig {
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    config
}

#[cfg(test)]
mod tests {
    use super::*;

    fn environment(variables: &[(&str, &str)]) -> Environment {
        Environment::read(
            variables
                .iter()
                .map(|(name, value)| (name.to_string(), value.to_string())),
        )
    }

    fn chosen(environment: &Environment, server: &str, bypass: &str, target: &str) -> String {
        let proxies = Proxies {
            environment: environment.clone(),
            system: SystemProxies {
                proxies: SystemProxies::parse(server),
                bypass: bypass.to_owned(),
            },
        };
        match proxies.proxy_for(&target.parse().unwrap()) {
            Ok(None) => "direct".to_owned(),
            Ok(Some(proxy)) => proxy.to_string(),
            Err(error) => error.reason().to_owned(),
        }
    }

    #[test]
    fn proxies_are_chosen_as_today() {
        const TARGET: &str = "https://openrouter.ai/api/v1";
        const SOCKET: &str = "wss://openrouter.ai/api/v1";
        type Case<'a> = (&'a [(&'a str, &'a str)], &'a str, &'a str, &'a str, &'a str);
        let cases: &[Case] = &[
            (&[], "", "", TARGET, "direct"),
            (
                &[("HTTPS_PROXY", "proxy:8080")],
                "",
                "",
                TARGET,
                "http://proxy:8080/",
            ),
            (&[("HTTP_PROXY", "proxy:8080")], "", "", TARGET, "direct"),
            (
                &[
                    ("WSS_PROXY", "voice:1"),
                    ("SOCKS_PROXY", "socks5://socks:2"),
                    ("HTTPS_PROXY", "proxy:3"),
                ],
                "",
                "",
                SOCKET,
                "http://voice:1/",
            ),
            (
                &[
                    ("WS_PROXY", "plain:1"),
                    ("SOCKS_PROXY", "socks5://socks:2"),
                    ("HTTPS_PROXY", "proxy:3"),
                ],
                "",
                "",
                SOCKET,
                "socks5h://socks:2",
            ),
            (
                &[("WS_PROXY", "plain:1"), ("HTTP_PROXY", "proxy:3")],
                "",
                "",
                "ws://openrouter.ai/",
                "http://plain:1/",
            ),
            (
                &[("HTTPS_PROXY", "proxy:3"), ("ALL_PROXY", "all:4")],
                "",
                "",
                SOCKET,
                "http://proxy:3/",
            ),
            (
                &[
                    ("WSS_PROXY", "voice:1"),
                    ("SOCKS_PROXY", "socks5://socks:2"),
                ],
                "",
                "",
                TARGET,
                "direct",
            ),
            (
                &[("WSS_PROXY", "voice:1"), ("NO_PROXY", "openrouter.ai:443")],
                "",
                "",
                SOCKET,
                "direct",
            ),
            (
                &[("SOCKS_PROXY", "socks4://socks:2")],
                "",
                "",
                SOCKET,
                UNSUPPORTED_PROXY,
            ),
            (
                &[],
                "http=plain:1;https=secure:2",
                "",
                SOCKET,
                "http://secure:2/",
            ),
            (
                &[("ALL_PROXY", "socks5://user:Pass@proxy:1080")],
                "",
                "",
                TARGET,
                "socks5h://user:Pass@proxy:1080",
            ),
            (
                &[
                    ("HTTPS_PROXY", "proxy:1"),
                    ("NO_PROXY", "a.b, .openrouter.ai"),
                ],
                "",
                "",
                TARGET,
                "direct",
            ),
            (
                &[
                    ("HTTPS_PROXY", "proxy:1"),
                    ("NO_PROXY", "openrouter.ai:443"),
                ],
                "",
                "",
                TARGET,
                "direct",
            ),
            (
                &[("HTTPS_PROXY", "proxy:1"), ("NO_PROXY", "router.ai")],
                "",
                "",
                TARGET,
                "http://proxy:1/",
            ),
            (
                &[("HTTPS_PROXY", "proxy:1"), ("NO_PROXY", "*")],
                "",
                "",
                TARGET,
                "direct",
            ),
            (
                &[("HTTPS_PROXY", "ftp://proxy:1")],
                "",
                "",
                TARGET,
                UNSUPPORTED_PROXY,
            ),
            (
                &[("HTTPS_PROXY", "http://proxy:port")],
                "",
                "",
                TARGET,
                INVALID_PROXY,
            ),
            (&[], "system:3128", "", TARGET, "http://system:3128/"),
            (
                &[],
                "http=plain:1;https=secure:2",
                "",
                TARGET,
                "http://secure:2/",
            ),
            (&[], "socks=old:1080", "", TARGET, UNSUPPORTED_PROXY),
            (&[], "system:3128", "<local>;*.ai", TARGET, "direct"),
            (
                &[],
                "system:3128",
                "<local>",
                "http://localhost:11434/v1",
                "direct",
            ),
            (&[], "system:3128", "<local>", TARGET, "http://system:3128/"),
            (
                &[("HTTPS_PROXY", "proxy:1")],
                "system:3128",
                "*",
                TARGET,
                "http://proxy:1/",
            ),
        ];
        for (variables, server, bypass, target, expected) in cases {
            let actual = chosen(&environment(variables), server, bypass, target);
            assert_eq!(
                &actual, expected,
                "{variables:?} {server:?} {bypass:?} {target}"
            );
        }
    }
}

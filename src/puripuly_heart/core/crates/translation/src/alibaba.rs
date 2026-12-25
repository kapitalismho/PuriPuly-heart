use crate::text::SplitUrl;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Region {
    Beijing,
    Singapore,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidApiHost;

impl Region {
    fn shared_host(self) -> &'static str {
        match self {
            Self::Beijing => "dashscope.aliyuncs.com",
            Self::Singapore => "dashscope-intl.aliyuncs.com",
        }
    }

    fn workspace_suffix(self) -> &'static str {
        match self {
            Self::Beijing => ".cn-beijing.maas.aliyuncs.com",
            Self::Singapore => ".ap-southeast-1.maas.aliyuncs.com",
        }
    }
}

pub fn shared_base_url(region: Region) -> String {
    compatible(region.shared_host())
}

pub fn workspace_base_url(region: Region, api_host: &str) -> Result<String, InvalidApiHost> {
    match normalize_api_host(api_host, region)?.as_str() {
        "" => Err(InvalidApiHost),
        host => Ok(compatible(host)),
    }
}

fn compatible(host: &str) -> String {
    format!("https://{host}/compatible-mode/v1")
}

pub(crate) fn normalize_api_host(value: &str, region: Region) -> Result<String, InvalidApiHost> {
    let candidate = crate::text::strip(value);
    if candidate.is_empty() {
        return Ok(String::new());
    }
    let host = if candidate.contains("://") {
        let url = SplitUrl::parse(candidate).ok_or(InvalidApiHost)?;
        let known_path = matches!(url.path, "" | "/" | "/api/v1" | "/compatible-mode/v1");
        if url.scheme != "https" || !known_path || !url.query.is_empty() || !url.fragment.is_empty()
        {
            return Err(InvalidApiHost);
        }
        url.authority
    } else {
        candidate
    }
    .to_lowercase();
    let workspace = host
        .strip_suffix(region.workspace_suffix())
        .ok_or(InvalidApiHost)?;
    let bytes = workspace.as_bytes();
    let alphanumeric = |byte: &u8| byte.is_ascii_lowercase() || byte.is_ascii_digit();
    let valid = (1..=63).contains(&bytes.len())
        && bytes.iter().all(|byte| alphanumeric(byte) || *byte == b'-')
        && bytes.first().is_some_and(alphanumeric)
        && bytes.last().is_some_and(alphanumeric);
    if valid { Ok(host) } else { Err(InvalidApiHost) }
}

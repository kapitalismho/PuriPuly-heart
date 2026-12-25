use std::time::Duration;

use reqwest::RequestBuilder;
use reqwest::header::HeaderMap;

use crate::TransportError;

const LONGEST_BODY: usize = 4 * 1024 * 1024;

#[derive(Debug)]
pub struct Answer {
    pub status: u16,
    pub headers: HeaderMap,
    pub body: Vec<u8>,
}

impl Answer {
    pub async fn of(
        request: RequestBuilder,
        proxied: bool,
        within: Option<Duration>,
    ) -> Result<Self, TransportError> {
        let exchange = async {
            let mut response = request.send().await?;
            let mut answer = Self {
                status: response.status().as_u16(),
                headers: std::mem::take(response.headers_mut()),
                body: Vec::new(),
            };
            while let Some(chunk) = response.chunk().await? {
                if answer.body.len() + chunk.len() > LONGEST_BODY {
                    answer.body.clear();
                    break;
                }
                answer.body.extend_from_slice(&chunk);
            }
            Ok(answer)
        };
        let result = match within {
            Some(within) => tokio::time::timeout(within, exchange)
                .await
                .map_err(|_| TransportError::Timeout)?,
            None => exchange.await,
        };
        result.map_err(|error: reqwest::Error| TransportError::of(&error, proxied))
    }
}

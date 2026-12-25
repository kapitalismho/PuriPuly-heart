use std::convert::Infallible;
use std::io;
use std::time::Duration;

use puripuly_messages::Map;
use puripuly_messages::request::{
    MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, Method, Outcome, Request, Subscription, decode_response,
};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::windows::named_pipe::NamedPipeClient;
use tokio::time::{sleep, timeout};
use uuid::Uuid;
use windows::Win32::Foundation::ERROR_PIPE_BUSY;

use crate::output::Error;
use crate::{Environment, Instance};

const BUSY_RETRY: Duration = Duration::from_millis(20);

pub trait Connection {
    async fn request(&self, method: Method, limit: Duration) -> Result<Map, Error>;

    async fn follow(
        &self,
        subscription: Subscription,
        on_event: impl FnMut(Map) -> Result<(), Error>,
    ) -> Result<Infallible, Error>;
}

pub struct Pipe<'a, E> {
    pub environment: &'a E,
    pub instance: &'a Instance,
    pub connect_limit: Duration,
}

impl<E: Environment> Connection for Pipe<'_, E> {
    async fn request(&self, method: Method, limit: Duration) -> Result<Map, Error> {
        let mut exchange = self.open(limit).await?;
        let answered = timeout(limit, async {
            exchange.send(method).await?;
            exchange.receive().await
        });
        match answered.await {
            Ok(Ok(Outcome::Result(result))) => Ok(result),
            Ok(Ok(_)) => Err(Error::malformed("Control result must be an object")),
            Ok(Err(error)) => Err(error),
            Err(_) => Err(Error::new(
                "unknown_execution",
                "Control request timed out; execution state is unknown, do not replay mutations",
            )),
        }
    }

    async fn follow(
        &self,
        subscription: Subscription,
        mut on_event: impl FnMut(Map) -> Result<(), Error>,
    ) -> Result<Infallible, Error> {
        let mut exchange = self.open(self.connect_limit).await?;
        exchange.send(Method::Subscribe(subscription)).await?;
        loop {
            if let Outcome::Event(event) = exchange.receive().await? {
                on_event(event)?;
            }
        }
    }
}

impl<E: Environment> Pipe<'_, E> {
    async fn open(&self, limit: Duration) -> Result<Exchange<'_>, Error> {
        let connecting = async {
            loop {
                match self.environment.connect(&self.instance.pipe) {
                    Err(error) if is_busy(&error) => sleep(BUSY_RETRY).await,
                    opened => return opened,
                }
            }
        };
        match timeout(limit, connecting).await {
            Ok(Ok(pipe)) => Ok(Exchange {
                pipe: BufReader::new(pipe),
                instance_id: &self.instance.instance_id,
                request_id: Uuid::new_v4().simple().to_string(),
            }),
            _ => Err(Error::new(
                "instance_unavailable",
                "Control host unavailable; rediscover the instance",
            )),
        }
    }
}

fn is_busy(error: &io::Error) -> bool {
    error.raw_os_error() == Some(ERROR_PIPE_BUSY.0 as i32)
}

struct Exchange<'a> {
    pipe: BufReader<NamedPipeClient>,
    instance_id: &'a str,
    request_id: String,
}

impl Exchange<'_> {
    async fn send(&mut self, method: Method) -> Result<(), Error> {
        let request = Request {
            request_id: Some(self.request_id.clone()),
            instance_id: Some(self.instance_id.to_owned()),
            method,
        };
        let mut line = request.to_line();
        line.push('\n');
        if line.len() > MAX_REQUEST_BYTES {
            return Err(Error::new(
                "request_too_large",
                "Control message exceeds the protocol limit",
            ));
        }
        self.pipe.write_all(line.as_bytes()).await.map_err(lost)
    }

    async fn receive(&mut self) -> Result<Outcome, Error> {
        let mut line = Vec::new();
        let mut bounded = (&mut self.pipe).take(MAX_RESPONSE_BYTES as u64);
        bounded.read_until(b'\n', &mut line).await.map_err(lost)?;
        if line.is_empty() {
            return Err(disconnected());
        }
        if line.last() != Some(&b'\n') {
            return Err(Error::new(
                "response_too_large",
                "Control response exceeds the protocol limit",
            ));
        }
        let response = std::str::from_utf8(&line)
            .ok()
            .and_then(|line| decode_response(line).ok())
            .ok_or_else(|| Error::malformed("Invalid control response"))?;
        if response.request_id.as_ref() != Some(&self.request_id) {
            return Err(Error::malformed("Control response identity mismatch"));
        }
        if response.instance_id != self.instance_id {
            return Err(Error::new(
                "stale_instance",
                "Control instance changed; rediscover it",
            ));
        }
        match response.outcome {
            Outcome::Error(error) => Err(Error::new(error.code, error.message)),
            outcome => Ok(outcome),
        }
    }
}

fn lost(_: io::Error) -> Error {
    disconnected()
}

fn disconnected() -> Error {
    Error::new(
        "connection_lost",
        "Control host disconnected; execution state may be unknown",
    )
}

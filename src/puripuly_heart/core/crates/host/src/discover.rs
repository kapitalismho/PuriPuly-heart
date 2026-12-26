use std::io;
use std::path::Path;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;
use tokio::net::windows::named_pipe::NamedPipeClient;

use crate::identity::{self, Identity};
use crate::line::{Line, Lines};
use crate::ownership::{Found, Phase};
use crate::pipe;

pub(crate) const QUESTION: &[u8] = b"{\"type\":\"instance\"}";
const LONGEST_ANSWER: usize = 128 * 1024;
const PATIENCE: Duration = Duration::from_secs(2);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instance {
    pub pipe: String,
    pub instance_id: String,
    pub settings_path: String,
    pub pid: u32,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Answer {
    pub(crate) instance_id: String,
    pub(crate) settings_path: String,
    pub(crate) pid: u32,
    pub(crate) phase: Phase,
}

pub async fn discover(settings: &Path) -> io::Result<Option<Instance>> {
    let identity = Identity::of(settings)?;
    serving(identity.pipe).await
}

pub async fn instances() -> io::Result<Vec<Instance>> {
    let mut found = Vec::new();
    for pipe in identity::pipes_of_current_user()? {
        if let Ok(Some(instance)) = serving(pipe).await {
            found.push(instance);
        }
    }
    found.sort_by(|one, other| one.settings_path.cmp(&other.settings_path));
    found.dedup();
    Ok(found)
}

pub(crate) async fn serving(pipe: String) -> io::Result<Option<Instance>> {
    Ok(match ask(&pipe).await? {
        Some(Answer {
            instance_id,
            settings_path,
            pid,
            phase: Phase::Serving,
        }) => Some(Instance {
            pipe,
            instance_id,
            settings_path,
            pid,
        }),
        _ => None,
    })
}

async fn ask(pipe: &str) -> io::Result<Option<Answer>> {
    let mut connection = match pipe::connect(pipe, PATIENCE).await {
        Ok(connection) => connection,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    tokio::time::timeout(PATIENCE, exchange(&mut connection)).await?
}

async fn exchange(connection: &mut NamedPipeClient) -> io::Result<Option<Answer>> {
    if connection
        .write_all(&[QUESTION, b"\n"].concat())
        .await
        .is_err()
    {
        return Ok(None);
    }
    match Lines::new(connection).next(LONGEST_ANSWER).await {
        Line::Text(line) => serde_json::from_slice(&line)
            .map(Some)
            .map_err(io::Error::from),
        Line::End => Ok(None),
        Line::TooLong => Err(io::ErrorKind::InvalidData.into()),
    }
}

pub(crate) async fn look(pipe: &str) -> (Found, Option<Answer>) {
    match ask(pipe).await {
        Ok(Some(answer)) => (Found::Owner(answer.phase), Some(answer)),
        Ok(None) => (Found::Gone, None),
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => (Found::Foreign, None),
        Err(_) => (Found::Silent, None),
    }
}

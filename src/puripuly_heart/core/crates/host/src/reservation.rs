use std::io;
use std::path::Path;
use std::time::Duration;

use tokio::net::windows::named_pipe::NamedPipeServer;
use tokio::time::{Instant, sleep};

use crate::discover;
use crate::identity::Identity;
use crate::pipe;

const LOOK_AGAIN: Duration = Duration::from_millis(50);

pub struct Reservation {
    _pipe: NamedPipeServer,
}

pub async fn reserve(settings: &Path, patience: Duration) -> io::Result<Option<Reservation>> {
    let identity = Identity::of(settings)?;
    let deadline = Instant::now() + patience;
    loop {
        match pipe::listen(&identity, true) {
            Ok(pipe) => return Ok(Some(Reservation { _pipe: pipe })),
            Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {}
            Err(error) => return Err(error),
        }
        if let Ok(Some(_)) = discover::serving(identity.pipe.clone()).await {
            return Ok(None);
        }
        if Instant::now() >= deadline {
            return Err(io::ErrorKind::ResourceBusy.into());
        }
        sleep(LOOK_AGAIN).await;
    }
}

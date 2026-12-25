use std::io;
use std::os::windows::io::{AsHandle, AsRawHandle, BorrowedHandle};
use std::time::Duration;

use tokio::net::windows::named_pipe::{
    ClientOptions, NamedPipeClient, NamedPipeServer, ServerOptions,
};
use tokio::time::Instant;
use windows::Win32::Foundation::ERROR_PIPE_BUSY;

use crate::identity::Identity;
use crate::security::{self, UserOnly};

const BUSY_PAUSE: Duration = Duration::from_millis(10);

pub(crate) fn listen(identity: &Identity, first: bool) -> io::Result<NamedPipeServer> {
    let security = UserOnly::new(&identity.user)?;
    let mut attributes = security.attributes();
    unsafe {
        ServerOptions::new()
            .first_pipe_instance(first)
            .reject_remote_clients(true)
            .create_with_security_attributes_raw(&identity.pipe, (&raw mut attributes).cast())
    }
}

pub fn open(pipe: &str) -> io::Result<NamedPipeClient> {
    let client = ClientOptions::new().open(pipe)?;
    let handle = unsafe { BorrowedHandle::borrow_raw(client.as_raw_handle()) };
    if security::owner(handle.as_handle())? != security::current_user()? {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "the pipe belongs to another user",
        ));
    }
    Ok(client)
}

pub(crate) fn is_busy(error: &io::Error) -> bool {
    error.raw_os_error() == Some(ERROR_PIPE_BUSY.0 as i32)
}

pub(crate) async fn connect(pipe: &str, patience: Duration) -> io::Result<NamedPipeClient> {
    let deadline = Instant::now() + patience;
    loop {
        match open(pipe) {
            Err(error) if is_busy(&error) && Instant::now() < deadline => {
                tokio::time::sleep(BUSY_PAUSE).await;
            }
            answer => return answer,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn only_the_first_core_and_only_this_user_get_the_pipe() {
        let folder = tempfile::tempdir().unwrap();
        let identity = Identity::of(&folder.path().join("settings.json")).unwrap();
        let owner = listen(&identity, true).unwrap();
        let second = listen(&identity, true).unwrap_err();
        assert_eq!(second.kind(), io::ErrorKind::PermissionDenied);
        let handle = unsafe { BorrowedHandle::borrow_raw(owner.as_raw_handle()) };
        let built_in_administrator = identity.user.ends_with("-500");
        let user = if built_in_administrator {
            "LA"
        } else {
            &identity.user
        };
        let access = security::description(handle).unwrap();
        assert_eq!(access, format!("O:{user}D:P(A;;FA;;;{user})"));
        let remote = identity.pipe.replace(r"\\.\", r"\\127.0.0.1\");
        assert!(std::fs::File::open(remote).is_err());
        assert!(open(&identity.pipe).is_ok());
    }
}

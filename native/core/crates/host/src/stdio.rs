use std::fs::{File, OpenOptions};
use std::io::{self, Read};
use std::os::windows::io::{AsHandle, AsRawHandle, IntoRawHandle};
use std::pin::Pin;
use std::task::{Context, Poll, ready};

use tokio::io::{AsyncRead, ReadBuf};
use tokio::sync::{mpsc, oneshot};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Console::{
    STD_ERROR_HANDLE, STD_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle,
};

const CHUNK: usize = 16 * 1024;
const CHUNKS: usize = 64;

unsafe extern "C" {
    fn _open_osfhandle(handle: isize, flags: i32) -> i32;
    fn _get_osfhandle(descriptor: i32) -> isize;
    fn _dup2(source: i32, target: i32) -> i32;
    fn _close(descriptor: i32) -> i32;
}

pub(crate) struct Stdio {
    pub(crate) input: Input,
    pub(crate) output: tokio::fs::File,
    pub(crate) closed: oneshot::Receiver<()>,
}

pub(crate) struct Input {
    chunks: mpsc::Receiver<Vec<u8>>,
    current: Vec<u8>,
    taken: usize,
}

impl Stdio {
    pub(crate) fn take() -> io::Result<Self> {
        let input = File::from(io::stdin().as_handle().try_clone_to_owned()?);
        let output = File::from(io::stdout().as_handle().try_clone_to_owned()?);
        redirect_standard_handles()?;
        let (chunk, chunks) = mpsc::channel(CHUNKS);
        let (ended, closed) = oneshot::channel();
        std::thread::Builder::new()
            .name("standard-input".to_owned())
            .spawn(move || forward(input, &chunk, ended))?;
        Ok(Self {
            input: Input {
                chunks,
                current: Vec::new(),
                taken: 0,
            },
            output: tokio::fs::File::from_std(output),
            closed,
        })
    }
}

fn forward(mut input: File, chunks: &mpsc::Sender<Vec<u8>>, ended: oneshot::Sender<()>) {
    let mut chunk = vec![0; CHUNK];
    while let Ok(count @ 1..) = input.read(&mut chunk) {
        if chunks.blocking_send(chunk[..count].to_vec()).is_err() {
            while matches!(input.read(&mut chunk), Ok(1..)) {}
            break;
        }
    }
    let _ = ended.send(());
}

fn redirect_standard_handles() -> io::Result<()> {
    let nothing = OpenOptions::new().read(true).write(true).open("NUL")?;
    let stderr_present = !io::stderr().as_handle().as_raw_handle().is_null();
    unsafe {
        let nothing = _open_osfhandle(nothing.into_raw_handle() as isize, 0);
        if nothing < 0 {
            return Err(io::Error::last_os_error());
        }
        if !stderr_present {
            point(nothing, 2, STD_ERROR_HANDLE)?;
        }
        point(nothing, 0, STD_INPUT_HANDLE)?;
        point(2, 1, STD_OUTPUT_HANDLE)?;
        _close(nothing);
    }
    Ok(())
}

unsafe fn point(source: i32, target: i32, standard: STD_HANDLE) -> io::Result<()> {
    unsafe {
        if _dup2(source, target) != 0 {
            return Err(io::Error::last_os_error());
        }
        SetStdHandle(standard, HANDLE(_get_osfhandle(target) as *mut _))?;
    }
    Ok(())
}

impl AsyncRead for Input {
    fn poll_read(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if self.taken == self.current.len() {
            match ready!(self.chunks.poll_recv(context)) {
                Some(chunk) => {
                    self.current = chunk;
                    self.taken = 0;
                }
                None => return Poll::Ready(Ok(())),
            }
        }
        let count = buffer.remaining().min(self.current.len() - self.taken);
        buffer.put_slice(&self.current[self.taken..self.taken + count]);
        self.taken += count;
        Poll::Ready(Ok(()))
    }
}

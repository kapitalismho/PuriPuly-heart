mod arguments;
mod commands;
mod connection;
mod host;
mod input;
mod output;
mod process;

use std::ffi::OsString;
use std::io;
use std::path::{Path, PathBuf};

use tokio::net::windows::named_pipe::NamedPipeClient;

use commands::Done;
use output::Error;

#[derive(Clone, Debug)]
pub struct Instance {
    pub pipe: String,
    pub instance_id: String,
}

#[derive(Clone, Debug)]
pub struct Running {
    pub settings_path: String,
    pub instance_id: String,
}

pub trait Environment {
    fn discover(&self, settings: &Path) -> impl Future<Output = io::Result<Option<Instance>>>;
    fn list(&self) -> impl Future<Output = io::Result<Vec<Running>>>;
    fn connect(&self, pipe: &str) -> io::Result<NamedPipeClient>;
    fn core_program(&self) -> PathBuf;
    fn end_children_with_this_process(&self) -> io::Result<()>;
    fn pass_close_requests_to(self, core: u32) -> io::Result<impl Sized>;
}

pub fn run(arguments: impl IntoIterator<Item = OsString>, environment: impl Environment) -> i32 {
    let arguments = match arguments::parse(arguments) {
        Ok(arguments) => arguments,
        Err(error) => {
            let _ = error.print();
            return error.exit_code();
        }
    };
    process::exit_on_interrupt();
    let done = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(Error::from)
        .and_then(|runtime| runtime.block_on(commands::execute(arguments, &environment)));
    match done {
        Ok(Done::Exit(code)) => code,
        Ok(Done::RunCore(settings)) => host::run_in_foreground(environment, &settings)
            .unwrap_or_else(|error| output::report(&error)),
        Err(error) => output::report(&error),
    }
}

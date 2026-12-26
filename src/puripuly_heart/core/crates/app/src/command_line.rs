use std::io;
use std::path::{Path, PathBuf};

use puripuly_base::paths;
use puripuly_cli::{Environment, Instance, Running};
use puripuly_host::{CloseWindow, HostConfig};
use tokio::net::windows::named_pipe::NamedPipeClient;

use crate::core;

const CORE: &str = "PuriPulyHeartCore.exe";

#[derive(Default)]
pub struct ThisUser {
    pub window: Option<CloseWindow>,
}

impl Environment for ThisUser {
    async fn discover(&self, settings: &Path) -> io::Result<Option<Instance>> {
        let found = puripuly_host::discover(settings).await?;
        Ok(found.map(|found| Instance {
            pipe: found.pipe,
            instance_id: found.instance_id,
        }))
    }

    async fn list(&self) -> io::Result<Vec<Running>> {
        let found = puripuly_host::instances().await?.into_iter();
        Ok(found
            .map(|found| Running {
                settings_path: found.settings_path,
                instance_id: found.instance_id,
            })
            .collect())
    }

    fn connect(&self, pipe: &str) -> io::Result<NamedPipeClient> {
        puripuly_host::open(pipe)
    }

    fn core_program(&self) -> PathBuf {
        paths::executable_directory().join(CORE)
    }

    fn run_core(self, settings: &Path) -> i32 {
        drop(self.window);
        core::run(HostConfig {
            settings: Some(settings.to_owned()),
            ..HostConfig::default()
        })
    }
}

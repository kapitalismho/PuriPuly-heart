use std::io;
use std::path::Path;

use puripuly_cli::{Environment, Instance, Running};
use puripuly_host::HostConfig;
use tokio::net::windows::named_pipe::NamedPipeClient;

use crate::core;

pub struct ThisUser;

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

    fn run_core(&self, settings: &Path) -> i32 {
        core::run(HostConfig {
            settings: Some(settings.to_owned()),
            ..HostConfig::default()
        })
    }
}

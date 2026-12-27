use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use jiff::{SignedDuration, Zoned};
use puripuly_scene::{Report, SceneHandle, Setup, Sight, Wanted, start};
use puripuly_settings::ProcessTarget;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::timeout;

const SELF: &str = "usr_11111111-1111-4111-8111-111111111111";
const PEER: &str = "usr_22222222-2222-4222-8222-222222222222";
const ROOM: &str = "wrld_12345678-1234-4234-8234-123456789012:1";

struct Game {
    process: Child,
    log: File,
}

impl Game {
    fn start(program: &Path, logs: &Path, second: i64) -> Result<Self> {
        Self::start_beside(program, logs, second, Stdio::null())
    }

    fn start_beside(program: &Path, logs: &Path, second: i64, other: Stdio) -> Result<Self> {
        let now = Zoned::now() + SignedDuration::from_secs(second);
        let name = now.strftime("output_log_%Y-%m-%d_%H-%M-%S.txt").to_string();
        let path = logs.join(name);
        let mut log = OpenOptions::new()
            .append(true)
            .create_new(true)
            .open(&path)?;
        let process = Command::new(program)
            .stdin(Stdio::piped())
            .stdout(log.try_clone()?)
            .stderr(other)
            .spawn()?;
        while !fs::read(&path)?.ends_with(b">") {
            std::thread::sleep(Duration::from_millis(20));
        }
        log.write_all(b"\r\n")?;
        Ok(Self { process, log })
    }

    fn write(&mut self, text: &str) -> Result<()> {
        Ok(self.log.write_all(text.as_bytes())?)
    }

    fn enter(&mut self, instance: &str, people: &[(&str, &str)]) -> Result<()> {
        self.write(&line("Entering Room: Testville"))?;
        self.write(&line(&format!("Joining {instance}")))?;
        for (name, id) in people {
            self.write(&joined(name, id))?;
        }
        self.write(&line(&format!(
            "Initialized PlayerAPI \"{}\" is local",
            people[0].0
        )))
    }
}

impl Drop for Game {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

fn line(payload: &str) -> String {
    format!("2026.09.07 01:48:58 Debug      -  [Behaviour] {payload}\r\n")
}

fn joined(name: &str, id: &str) -> String {
    line(&format!("OnPlayerJoined {name} ({id})"))
}

fn picture(path: &str) -> String {
    format!("2026.09.07 01:48:58 Debug      -  [VRC Camera] Took screenshot to: {path}\r\n")
}

async fn people(scene: &SceneHandle, wanted: Option<u32>) -> Result<()> {
    let mut status = scene.watch();
    let counted = timeout(
        Duration::from_secs(12),
        status.wait_for(|status| status.crowd.people() == wanted),
    )
    .await;
    counted.with_context(|| format!("{wanted:?} people never came"))??;
    Ok(())
}

async fn room(
    reports: &mut UnboundedReceiver<Report>,
    fits: impl Fn(&Sight) -> bool,
) -> Result<Sight> {
    let found = timeout(Duration::from_secs(12), async {
        while let Some(report) = reports.recv().await {
            match report {
                Report::Room(sight) if fits(&sight) => return Some(sight),
                Report::Failed(failure) => panic!("{failure}"),
                Report::Screenshot(path) => panic!("{path:?} once more"),
                _ => {}
            }
        }
        None
    });
    found.await?.context("the reader ended")
}

async fn taken(reports: &mut UnboundedReceiver<Report>) -> Result<PathBuf> {
    let found = timeout(Duration::from_secs(5), async {
        while let Some(report) = reports.recv().await {
            if let Report::Screenshot(path) = report {
                return Some(path);
            }
        }
        None
    });
    found.await?.context("the reader ended")
}

#[tokio::test]
async fn a_growing_log_serves_all_three_uses() -> Result<()> {
    let folder = tempfile::tempdir()?;
    let logs = folder.path().join("logs");
    fs::create_dir(&logs)?;
    let program = format!("puripuly-game-{}.exe", std::process::id());
    let executable = folder.path().join(&program);
    let shell = std::env::var_os("ComSpec").context("no ComSpec")?;
    fs::copy(shell, &executable)?;

    let old = logs.join("output_log_2026-09-07_01-48-58.txt");
    fs::write(&old, joined("Old", PEER) + &picture(r"C:\old.png"))?;
    let wanted = Wanted {
        room: true,
        photos: true,
        program: None,
    };
    let (scene, mut reports) = start(Setup {
        directory: logs.clone(),
        program,
        wanted: wanted.clone(),
    })?;
    let nobody = room(&mut reports, |sight| !sight.vrchat_required).await?;
    ensure!(nobody.room.is_none());

    let mut game = Game::start(&executable, &logs, 0)?;
    let private = format!("{ROOM}~private({SELF})");
    game.enter(&private, &[("Self", SELF), ("Peer", PEER)])?;
    let sight = room(&mut reports, |sight| {
        sight.room.as_ref().is_some_and(|room| room.own.is_some())
    })
    .await?;
    let seen = sight.room.context("no room")?;
    ensure!(*seen.instance == *private && seen.eligible && seen.members.len() == 2);
    ensure!(seen.own.as_deref() == Some(SELF) && &*seen.names[PEER] == "Peer");
    ensure!(!format!("{seen:?}").contains("Peer") && !format!("{seen:?}").contains("wrld"));
    people(&scene, Some(2)).await?;

    let leaving = line(&format!("OnPlayerLeft Peer ({PEER})"));
    let (first, rest) = leaving.split_at(60);
    game.write(first)?;
    tokio::time::sleep(Duration::from_millis(1_200)).await;
    ensure!(scene.watch().borrow().crowd.people() == Some(2));
    game.write(rest)?;
    people(&scene, Some(1)).await?;
    game.write(&picture(r"C:\one.png"))?;
    ensure!(taken(&mut reports).await? == Path::new(r"C:\one.png"));
    scene.configure(Wanted {
        room: false,
        ..wanted.clone()
    });
    room(&mut reports, |sight| sight.room.is_none()).await?;
    scene.configure(wanted.clone());
    room(&mut reports, |sight| sight.room.is_some()).await?;

    game.write(&line(&format!("Joining {ROOM}")))?;
    game.write(&joined("Self", SELF))?;
    room(&mut reports, |sight| {
        let room = sight.room.as_ref();
        room.is_some_and(|room| {
            &*room.instance == ROOM && !room.eligible && room.members.len() == 1
        })
    })
    .await?;

    game.write(&picture(r"C:\last.png"))?;
    drop(game);
    ensure!(taken(&mut reports).await? == Path::new(r"C:\last.png"));
    people(&scene, None).await?;
    room(&mut reports, |sight| sight.room.is_none()).await?;
    scene.configure(Wanted {
        room: false,
        ..wanted
    });

    let mut game = Game::start(&executable, &logs, 2)?;
    game.enter(ROOM, &[("Self", SELF)])?;
    game.write(&picture(r"C:\new.png"))?;
    people(&scene, Some(1)).await?;
    let mut pictures = Vec::new();
    while let Ok(report) = reports.try_recv() {
        if let Report::Screenshot(path) = report {
            pictures.push(path);
        }
    }
    ensure!(pictures.ends_with(&[PathBuf::from(r"C:\new.png")]));
    ensure!(!pictures.contains(&PathBuf::from(r"C:\old.png")));

    timeout(Duration::from_secs(2), scene.close()).await?;
    ensure!(scene.watch().borrow().crowd.people() == Some(1));
    ensure!(reports.recv().await.is_none());
    Ok(())
}

#[tokio::test]
async fn nobody_is_counted_while_the_log_of_the_game_is_uncertain() -> Result<()> {
    let folder = tempfile::tempdir()?;
    let logs = folder.path().join("logs");
    fs::create_dir(&logs)?;
    let program = format!("puripuly-games-{}.exe", std::process::id());
    let executable = folder.path().join(&program);
    let shell = std::env::var_os("ComSpec").context("no ComSpec")?;
    fs::copy(shell, &executable)?;
    let any = Wanted {
        room: true,
        ..Wanted::default()
    };
    let chosen = Wanted {
        program: Some(ProcessTarget::Vrchat(r"c:\games\vrchat.exe".into())),
        ..any.clone()
    };
    let (scene, mut reports) = start(Setup {
        directory: logs.clone(),
        program,
        wanted: any.clone(),
    })?;
    let absent = |sight: &Sight| sight.room.is_none() && sight.vrchat_required;
    room(&mut reports, |sight| !sight.vrchat_required).await?;
    scene.configure(chosen.clone());
    room(&mut reports, absent).await?;
    scene.configure(any.clone());
    room(&mut reports, |sight| !sight.vrchat_required).await?;

    let private = format!("{ROOM}~private({SELF})");
    let mut game = Game::start(&executable, &logs, 0)?;
    game.enter(&private, &[("Self", SELF), ("Peer", PEER)])?;
    room(&mut reports, |sight| sight.room.is_some()).await?;
    scene.configure(chosen);
    room(&mut reports, absent).await?;
    scene.configure(any);
    room(&mut reports, |sight| sight.room.is_some()).await?;

    let mut second = Game::start(&executable, &logs, 2)?;
    room(&mut reports, absent).await?;
    second.enter(&private, &[("Self", SELF)])?;
    people(&scene, Some(1)).await?;
    while let Ok(report) = reports.try_recv() {
        ensure!(!matches!(report, Report::Room(Sight { room: Some(_), .. })));
    }
    drop(second);
    room(&mut reports, |sight| sight.room.is_some()).await?;
    drop(game);
    room(&mut reports, |sight| !sight.vrchat_required).await?;

    let name = Zoned::now() + SignedDuration::from_secs(3);
    let name = name
        .strftime("output_log_%Y-%m-%d_%H-%M-%S.txt")
        .to_string();
    let other = File::create_new(logs.join(name))?;
    let mut game = Game::start_beside(&executable, &logs, 5, other.into())?;
    game.enter(&private, &[("Self", SELF), ("Peer", PEER)])?;
    people(&scene, Some(2)).await?;
    while let Ok(report) = reports.try_recv() {
        ensure!(!matches!(report, Report::Room(Sight { room: Some(_), .. })));
    }
    timeout(Duration::from_secs(2), scene.close()).await?;
    Ok(())
}

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use puripuly_scene::Crowd;
use puripuly_scene::machine::{Candidate, CrowdTracker, Line, RoomTracker, screenshot, select};
use serde::Deserialize;
use serde::de::DeserializeOwned;

#[derive(Deserialize)]
struct Lines {
    lines: Vec<String>,
    rooms: Vec<Shown>,
    runs: Vec<Run>,
}

#[derive(Debug, PartialEq, Deserialize)]
struct Shown {
    instance: String,
    members: Vec<String>,
    own: Option<String>,
    eligible: bool,
    names: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Run {
    steps: Vec<i32>,
    crowd: Vec<Counted>,
    rooms: Vec<Option<usize>>,
}

#[derive(Debug, PartialEq, Deserialize)]
#[serde(untagged)]
enum Counted {
    People(u32),
    Status(String),
}

#[derive(Deserialize)]
struct Selection {
    started: f64,
    now: f64,
    files: Vec<(String, f64, f64, f64)>,
    chosen: Option<String>,
}

fn exported<T: DeserializeOwned>(name: &str) -> T {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values/scene")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn lines_mean_what_they_mean_in_python() {
    let exported: Lines = exported("lines.json");
    for run in &exported.runs {
        let (mut crowd, mut room) = (CrowdTracker::default(), RoomTracker::default());
        for (place, step) in run.steps.iter().enumerate() {
            let line = usize::try_from(*step)
                .ok()
                .map(|step| &exported.lines[step]);
            match line {
                None => crowd.settle(),
                Some(text) => {
                    if let Some(line) = Line::read(text) {
                        crowd.on_line(&line);
                        room.on_line(&line);
                    }
                }
            }
            let so_far = &run.steps[..=place];
            let counted = match crowd.crowd() {
                Crowd::Ready(people) => Counted::People(people),
                crowd => Counted::Status(crowd.as_str().to_owned()),
            };
            assert_eq!(counted, run.crowd[place], "after {so_far:?}: {line:?}");
            let shown = room.room().map(|room| Shown {
                instance: room.instance.to_string(),
                members: room.members.iter().map(ToString::to_string).collect(),
                own: room.own.as_ref().map(ToString::to_string),
                eligible: room.eligible,
                names: room
                    .names
                    .iter()
                    .map(|(id, name)| (id.to_string(), name.to_string()))
                    .collect(),
            });
            let python = run.rooms[place].map(|room| &exported.rooms[room]);
            assert_eq!(shown.as_ref(), python, "after {so_far:?}: {line:?}");
        }
    }
}

#[test]
fn the_same_log_is_chosen_as_in_python() {
    for case in exported::<Vec<Selection>>("selection.json") {
        let candidates: Vec<_> = case
            .files
            .iter()
            .map(|(name, written, created, modified)| Candidate {
                path: PathBuf::from(name),
                written: *written,
                created: *created,
                modified: *modified,
            })
            .collect();
        let chosen = select(&candidates, case.started, case.now);
        let chosen = chosen.map(|candidate| candidate.path.display().to_string());
        assert_eq!(chosen, case.chosen, "{candidates:?} at {}", case.now);
    }
}

#[test]
fn a_screenshot_line_names_its_picture() {
    let line = |path: &str| {
        screenshot(&format!(
            "2026.09.07 01:48:58 Debug      -  [VRC Camera] Took screenshot to:{path}"
        ))
    };
    let picture = PathBuf::from(r"D:\사진 폴더\VRChat_1.png");
    assert_eq!(line(r" D:\사진 폴더\VRChat_1.png"), Some(picture.clone()));
    assert_eq!(line(" \"D:\\사진 폴더\\VRChat_1.png\"\r"), Some(picture));
    assert!(line(r" D:\pictures\VRChat_1.PNG").is_some());
    assert_eq!(line(r" pictures\VRChat_1.png"), None);
    assert_eq!(line(r" D:\pictures\VRChat_1.jpg"), None);
}

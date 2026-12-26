use std::path::Path;

use puripuly_audio::loopback::machine::{Output, Outputs, Wish};
use puripuly_audio::program::{Process, find, programs, supported_on};
use puripuly_settings::{CaptureTarget, ProcessTarget};
use serde::Deserialize;

#[derive(Deserialize)]
struct ProgramCase {
    processes: Vec<RunningProcess>,
    programs: Vec<Offered>,
    found: Vec<Found>,
}

#[derive(Deserialize)]
struct RunningProcess {
    pid: u32,
    parent: u32,
    path: Option<String>,
    own_user: bool,
    started: Option<u64>,
}

#[derive(Debug, PartialEq, Deserialize)]
struct Offered {
    target: CaptureTarget,
    name: String,
    count: Option<u32>,
    selectable: bool,
}

#[derive(Deserialize)]
struct Found {
    target: CaptureTarget,
    pid: Option<u32>,
    missing: Option<String>,
}

#[derive(Deserialize)]
struct OutputCase {
    outputs: Vec<String>,
    default: Option<String>,
    saved: String,
    captured: Option<String>,
    fallback: bool,
}

fn values<T: for<'a> Deserialize<'a>>(name: &str) -> Vec<T> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values/pcsound")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn program(target: CaptureTarget) -> ProcessTarget {
    match target {
        CaptureTarget::Process(program) => program,
        other => panic!("{other:?} is no program"),
    }
}

#[test]
fn programs_are_offered_and_found_as_in_python() {
    for (place, case) in values::<ProgramCase>("programs.json")
        .into_iter()
        .enumerate()
    {
        let processes: Vec<Process> = case
            .processes
            .into_iter()
            .map(|process| Process {
                pid: process.pid,
                parent: process.parent,
                path: process.path,
                own_user: process.own_user,
                started: process.started,
            })
            .collect();
        let offered: Vec<Offered> = programs(&processes)
            .into_iter()
            .map(|program| Offered {
                target: CaptureTarget::Process(program.target),
                name: program.name,
                count: program.count,
                selectable: program.selectable,
            })
            .collect();
        assert_eq!(offered, case.programs, "case {place}");
        for Found {
            target,
            pid,
            missing,
        } in case.found
        {
            let target = program(target);
            let (found, reason) = match find(&target, &processes) {
                Ok(instance) => (Some(instance.pid), None),
                Err(missing) => (None, Some(missing.as_str().to_owned())),
            };
            assert_eq!((found, reason), (pid, missing), "case {place}: {target:?}");
        }
    }
}

#[test]
fn a_missing_output_falls_back_as_in_python() {
    for case in values::<OutputCase>("outputs.json") {
        let outputs = Outputs {
            present: case
                .outputs
                .iter()
                .map(|name| Output {
                    id: name.as_str().into(),
                    name: name.clone(),
                })
                .collect(),
            default: case.default.as_deref().map(Into::into),
        };
        let choice = Wish::named(&case.saved).choose(&outputs);
        assert_eq!(
            choice.as_ref().is_some_and(|choice| choice.fallback),
            case.fallback
        );
        assert_eq!(choice.map(|choice| choice.output.name), case.captured);
    }
}

#[test]
fn one_program_needs_windows_build_20348() {
    assert!(!supported_on(20_347));
    assert!(supported_on(20_348));
}

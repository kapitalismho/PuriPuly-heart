use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use puripuly_base::Time;
use serde::Deserialize;
use serde_json::Value;

use crate::cache;
use crate::choice::{Model, Prefix, Reason, Route, Selection};
use crate::command::{Launch, Threads};
use crate::gpu::{self, Registered};
use crate::llama::{self, Reply};
use crate::machine::{Effect, Event, Examined, Job, Machine, Wanted};
use crate::slot::{Heard, Task};
use crate::trouble::Trouble;

const VALUES: &str = include_str!("../../../../../../protocol/values/gemma/decisions.json");
const NOW: Time = Time(1);

#[derive(Deserialize)]
struct Values {
    system: Arc<str>,
    home: PathBuf,
    card: String,
    launches: Vec<Launched>,
    starts: Vec<Start>,
    slots: Vec<Run>,
    requests: Vec<Request>,
    answers: Vec<Answer>,
    gpus: Vec<Gpus>,
    versions: Vec<Version>,
    threads: Vec<Cores>,
}

#[derive(Deserialize)]
struct Launched {
    model: String,
    route: String,
    device: Option<String>,
    command: Vec<String>,
    file: String,
}

#[derive(Debug, Deserialize)]
struct Start {
    model: String,
    backend: String,
    cuda: bool,
    no_start: Vec<String>,
    no_warm_up: Vec<String>,
    started: Vec<String>,
    effective: Option<String>,
    reason: Option<String>,
}

#[derive(Deserialize)]
struct Run {
    at_once: usize,
    steps: Vec<Step>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Step {
    Ask {
        ask: u64,
        prefix: Arc<str>,
        slot: usize,
        warmed: bool,
    },
    Finish {
        finish: u64,
    },
}

#[derive(Debug, PartialEq, Deserialize)]
struct Request {
    path: String,
    body: Value,
}

#[derive(Deserialize)]
struct Answer {
    payload: Value,
    reply: Option<Read>,
}

#[derive(Deserialize)]
struct Read {
    text: String,
    prompt_tokens: u64,
    cached: Option<u64>,
    completion_tokens: u64,
    prompt_ms: f64,
    generation_ms: f64,
    speed: f64,
    drafted: Option<u64>,
    accepted: Option<u64>,
}

#[derive(Deserialize)]
struct Gpus {
    listing: String,
    drivers: BTreeMap<String, String>,
    devices: Vec<(String, String)>,
    ids: Vec<Option<String>>,
    choices: Vec<Chosen>,
}

#[derive(Deserialize)]
struct Chosen {
    asked: String,
    device: Option<String>,
    name: Option<String>,
    cuda: Option<bool>,
    reason: Option<String>,
}

#[derive(Deserialize)]
struct Version {
    text: String,
    fits: bool,
}

#[derive(Deserialize)]
struct Cores {
    physical: usize,
    logical: usize,
    threads: u32,
    batch: u32,
}

fn values() -> Values {
    serde_json::from_str(VALUES).expect("exported values")
}

fn model(name: &str) -> Model {
    if name == "26b" {
        Model::Moe26b
    } else {
        Model::E4b
    }
}

fn route(name: &str) -> Route {
    [Route::Cpu, Route::Vulkan, Route::Cuda]
        .into_iter()
        .find(|route| route.as_str() == name)
        .expect("a route")
}

fn prefix(system: &Arc<str>) -> Arc<Prefix> {
    Arc::new(Prefix {
        source: "ko".into(),
        target: "en".into(),
        system: system.clone(),
    })
}

#[test]
fn command_lines_and_cache_names_are_pythons() {
    let values = values();
    for python in &values.launches {
        let route = route(&python.route);
        let launch = Launch {
            server: Path::new(&python.command[0]),
            model: model(&python.model),
            folder: &values.home.join("models"),
            route,
            device: python.device.as_deref().unwrap_or("none"),
            threads: Threads::for_cores(8, 16),
            cache: &values.home.join("gemma-prefix-cache"),
        };
        assert_eq!(launch.arguments(Some(38_191)), python.command[1..]);
        let profile = cache::profile(&launch, Some(&values.card));
        let identity = cache::identity(launch.model, route, &profile, &prefix(&values.system));
        assert_eq!(cache::file_name(&identity, route), python.file);
    }
}

#[test]
fn thread_counts_are_pythons() {
    for cores in values().threads {
        let ours = Threads::for_cores(cores.physical, cores.logical);
        assert_eq!(
            (ours.threads, ours.threads_batch),
            (cores.threads, cores.batch)
        );
    }
}

#[test]
fn a_saved_thread_count_wins_and_a_broken_file_is_replaced() {
    let folder = tempfile::tempdir().expect("a folder");
    let path = folder.path().join("llama_cpp_threads.json");
    let saved = "{\n  \"draft_threads\": 1,\n  \"threads\": 3,\n  \"threads_batch\": 7\n}\n";
    std::fs::write(&path, saved).expect("written");
    let threads = Threads::saved_or_detected(folder.path());
    assert_eq!((threads.threads, threads.threads_batch), (3, 7));
    std::fs::write(&path, "not json").expect("written");
    let detected = Threads::saved_or_detected(folder.path());
    let text = std::fs::read_to_string(&path).expect("read");
    assert_eq!(
        serde_json::from_str::<Threads>(&text).expect("json"),
        detected
    );
}

#[test]
fn only_the_pinned_build_is_accepted() {
    for version in values().versions {
        assert_eq!(
            cache::is_pinned_build(&version.text),
            version.fits,
            "{}",
            version.text
        );
    }
}

#[test]
fn the_same_prompt_and_sampling_are_sent_with_compact_replies() {
    let values = values();
    let user = "<context>\n[self] earlier\n</context>\n\n<input>\n물 한 잔\n</input>";
    let mut final_body = llama::completion_body("<templated>", 1, None, false);
    let mut early = llama::completion_body("<templated>", 1, None, true);
    assert_eq!(early["stream"], true);
    early["stream"] = false.into();
    assert_eq!(early, final_body);
    assert_eq!(
        final_body
            .as_object_mut()
            .unwrap()
            .remove("response_fields"),
        Some(serde_json::json!(["content", "stop", "timings"]))
    );
    let file = serde_json::json!({"filename": "a.bin"});
    let request = |path: &str, body: Value| Request {
        path: path.to_owned(),
        body,
    };
    let ours = [
        request("/slots/2?action=restore", file.clone()),
        request("/apply-template", llama::template_body(&values.system, " ")),
        request(
            "/completion",
            llama::completion_body("<templated>", 2, Some(1), false),
        ),
        request("/slots/2?action=save", file),
        request(
            "/apply-template",
            llama::template_body(&values.system, user),
        ),
        request("/completion", final_body),
    ];
    assert_eq!(ours[..], values.requests[..]);
}

#[test]
fn answers_are_read_as_python_reads_them() {
    for answer in values().answers {
        let ours = llama::read_reply(answer.payload.clone()).ok();
        let python = answer.reply.map(|read| Reply {
            text: read.text,
            prompt_tokens: read.prompt_tokens,
            cached_tokens: read.cached,
            completion_tokens: read.completion_tokens,
            prompt_ms: read.prompt_ms,
            generation_ms: read.generation_ms,
            tokens_per_second: read.speed,
            drafted: read.drafted,
            accepted: read.accepted,
        });
        assert_eq!(ours, python, "{}", answer.payload);
    }
}

#[test]
fn the_same_gpu_is_chosen() {
    for case in values().gpus {
        let devices = gpu::listed(&case.listing);
        let found: Vec<_> = devices
            .iter()
            .map(|device| (device.id.to_string(), device.name.to_string()))
            .collect();
        assert_eq!(found, case.devices);
        let registered = |name: &str| {
            let driver = case.drivers.get(name)?.clone();
            let key = format!("{{key-{name}}}");
            Some(Registered { key, driver })
        };
        let adapters = gpu::adapters(&devices, registered);
        for (adapter, python) in adapters.iter().zip(&case.ids) {
            if let Some(python) = python {
                assert_eq!(&*adapter.id, python);
            }
        }
        for python in case.choices {
            let picked = python.asked.strip_prefix("pick:");
            let asked = picked.map_or(python.asked.as_str(), |index| {
                &adapters[index.parse::<usize>().expect("an index")].id
            });
            let Ok(ours) = gpu::choose(&devices, asked, registered) else {
                assert_eq!(python.device, None, "{asked}");
                continue;
            };
            assert_eq!(Some(&*ours.device.id), python.device.as_deref(), "{asked}");
            assert_eq!(Some(&*ours.device.name), python.name.as_deref(), "{asked}");
            assert_eq!(Some(ours.cuda), python.cuda, "{asked}");
            assert_eq!(ours.identified, python.reason.is_none(), "{asked}");
        }
    }
}

#[test]
fn a_backend_that_fails_gives_way_as_in_python() {
    for python in values().starts {
        let selection = match python.backend.as_str() {
            "cpu" => Selection::cpu(),
            _ => Selection::gpu(model(&python.model), "auto"),
        };
        let mut machine = Machine::default();
        let mut events = vec![Event::Want(Wanted {
            selection,
            prefix: prefix(&"system".into()),
            download: true,
        })];
        let mut started = Vec::new();
        let mut result = None;
        let within =
            |names: &[String], route: Route| names.iter().any(|name| name == route.as_str());
        while let Some(event) = events.pop() {
            for effect in machine.on_event(NOW, event) {
                events.push(match effect {
                    Effect::Fetch { .. } => Event::Fetched(Ok(())),
                    Effect::Examine if python.cuda => Event::Examined(Ok(Examined::RunsCuda)),
                    Effect::Examine => Event::Examined(Ok(Examined::VulkanOnly)),
                    Effect::FetchCuda { .. } => Event::CudaFetched(Ok(true)),
                    Effect::Start(route) => {
                        started.push(route.as_str());
                        if within(&python.no_start, route) {
                            Event::Gone(Trouble::NotLaunched(None))
                        } else {
                            Event::Started
                        }
                    }
                    Effect::Kill => Event::Gone(Trouble::Exited(None)),
                    Effect::Do(slot, Task::Restore(_)) => Event::Heard(slot, Heard::Absent),
                    Effect::Do(slot, Task::Prime(_)) => {
                        let fails = within(&python.no_warm_up, machine.route());
                        Event::Heard(
                            slot,
                            if fails {
                                Heard::Refused(Trouble::Status(500))
                            } else {
                                Heard::Done
                            },
                        )
                    }
                    Effect::Do(slot, _) => Event::Heard(slot, Heard::Done),
                    Effect::Prepared(prepared) => {
                        result = Some(prepared.is_ok());
                        continue;
                    }
                    _ => continue,
                });
            }
        }
        assert_eq!(started, python.started, "{python:?}");
        assert_eq!(result, Some(python.effective.is_some()), "{python:?}");
        if let Some(effective) = &python.effective {
            assert_eq!(machine.route().as_str(), effective, "{python:?}");
            let reason = machine.reason().map(Reason::as_str);
            assert_eq!(reason, python.reason.as_deref(), "{python:?}");
        }
    }
}

#[test]
fn requests_get_the_slots_python_gives_them() {
    for run in values().slots {
        let selection = match run.at_once {
            1 => Selection::cpu(),
            _ => Selection::gpu(Model::E4b, "auto"),
        };
        let mut machine = Machine::default();
        let mut running = BTreeMap::new();
        for step in &run.steps {
            let mut warmed = false;
            let mut events = vec![match step {
                Step::Ask {
                    ask,
                    prefix: system,
                    ..
                } => Event::Ask(Job {
                    id: *ask,
                    selection: selection.clone(),
                    prefix: prefix(system),
                    preview: false,
                }),
                Step::Finish { finish } => {
                    let slot = running.remove(finish).expect("a slot");
                    Event::Heard(slot, Heard::Answered(Ok(Arc::default())))
                }
            }];
            while let Some(event) = events.pop() {
                for effect in machine.on_event(NOW, event) {
                    events.push(match effect {
                        Effect::Fetch { .. } => Event::Fetched(Ok(())),
                        Effect::Examine => Event::Examined(Ok(Examined::VulkanOnly)),
                        Effect::Start(_) => Event::Started,
                        Effect::Do(slot, Task::Prime(_)) => {
                            warmed = true;
                            Event::Heard(slot, Heard::Done)
                        }
                        Effect::Do(slot, Task::Restore(_)) => Event::Heard(slot, Heard::Absent),
                        Effect::Do(slot, Task::Complete(job)) => {
                            running.insert(job, slot);
                            continue;
                        }
                        Effect::Do(slot, _) => Event::Heard(slot, Heard::Done),
                        _ => continue,
                    });
                }
            }
            if let Step::Ask {
                ask,
                slot,
                warmed: python,
                ..
            } = step
            {
                assert_eq!(
                    (running.get(ask), warmed),
                    (Some(slot), *python),
                    "{step:?}"
                );
            }
        }
    }
}

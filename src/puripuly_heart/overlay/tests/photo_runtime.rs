use std::io::{BufRead, BufReader, Read, Write};
use std::process::{ChildStderr, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use puripuly_heart_overlay::photo::image::{
    PhotoImageBoundary, PhotoImageOutput, PhotoImageResult, PreparationStage,
};
use puripuly_heart_overlay::photo::setup::PhotoError;
use puripuly_heart_overlay::photo::state::{
    LayoutHint, Photo, PhotoBlock, PhotoImage, PhotoPhase, PhotoPreparation, PhotoState,
    SnapshotAdmission,
};
use serde_json::{json, Value};
fn photo() -> Photo {
    Photo {
        photo_id: "synthetic-photo-a".into(),
        path: "synthetic-metadata.png".into(),
        file_size: 123,
        expected_file_id: ["1".into(), "2".into()],
        shutter_unix_ms: 1,
        attempt_id: 0,
        target_language: None,
        phase: PhotoPhase::Offer,
        offer_open: true,
        visible: false,
        image: None,
        preparations: Vec::new(),
        blocks: Vec::new(),
        excluded_blocks: Vec::new(),
        failure_code: None,
        first_block_drawn: false,
    }
}

fn requested() -> Photo {
    Photo {
        attempt_id: 1,
        phase: PhotoPhase::Requesting,
        offer_open: false,
        visible: true,
        image: Some(PhotoImage {
            path: "synthetic-owned-snapshot.png".into(),
            width: 1920,
            height: 1080,
        }),
        ..photo()
    }
}

fn block(id: u64) -> PhotoBlock {
    PhotoBlock {
        block_id: id,
        bbox: [1.25, 2.5, 300.0, 100.0],
        source: "A\nB".into(),
        layout: Default::default(),
        font: Default::default(),
        translation: "가\n나".into(),
    }
}

#[test]
fn photo_block_layout_handles_old_and_unknown_values() {
    let mut wire = serde_json::to_value(block(0)).unwrap();
    assert!(wire.get("layout").is_none());
    let decode = |value: &Value| serde_json::from_value::<PhotoBlock>(value.clone()).unwrap();
    assert_eq!(decode(&wire).layout, LayoutHint::Auto);
    wire["layout"] = json!("future_style");
    assert_eq!(decode(&wire).layout, LayoutHint::Auto);
    wire["layout"] = json!("center");
    assert_eq!(decode(&wire).layout, LayoutHint::Center);
    let legacy = decode(&wire);
    wire["font"] = json!("future");
    assert_eq!(decode(&wire), legacy);
    wire["font"] = json!("serif");
    assert_eq!(decode(&wire), legacy);
    wire["font"] = json!("round");
    assert_eq!(serde_json::to_value(decode(&wire)).unwrap()["font"], "round");
}

#[test]
fn cumulative_state_preserves_independent_blocks_and_fences_replacements() {
    let mut state = PhotoState::default();
    let mut current = requested();
    current.blocks.push(block(0));
    assert_eq!(
        state.apply(1, Some(current.clone())),
        Ok(SnapshotAdmission::Applied)
    );
    current.blocks.push(block(1));
    assert_eq!(
        state.apply(2, Some(current.clone())),
        Ok(SnapshotAdmission::Applied)
    );
    assert_eq!(state.photo().unwrap().blocks.len(), 2);
    assert_eq!(state.apply(1, Some(photo())), Ok(SnapshotAdmission::Stale));
    let mut dropping = current.clone();
    dropping.blocks.remove(0);
    assert_eq!(state.apply(3, Some(dropping)), Err(PhotoError::Protocol));
    let mut altered = current.clone();
    altered.blocks[0].translation = "changed".into();
    assert_eq!(state.apply(3, Some(altered)), Err(PhotoError::Protocol));
    let mut realigned = current.clone();
    realigned.blocks[0].layout = LayoutHint::Right;
    assert_eq!(state.apply(3, Some(realigned)), Err(PhotoError::Protocol));
    current.attempt_id = 2;
    current.blocks.clear();
    assert_eq!(
        state.apply(3, Some(current.clone())),
        Ok(SnapshotAdmission::Applied)
    );
    assert!(state.photo().unwrap().blocks.is_empty());
    assert_eq!(
        state.apply(4, Some(requested())),
        Ok(SnapshotAdmission::Stale)
    );
    let mut replacement = photo();
    replacement.photo_id = "synthetic-photo-b".into();
    state.apply(4, Some(replacement)).unwrap();
    assert_eq!(state.apply(5, Some(current)), Ok(SnapshotAdmission::Stale));
    state.apply(5, None).unwrap();
    assert_eq!(state.apply(6, Some(photo())), Ok(SnapshotAdmission::Stale));
    assert!(state.photo().is_none());
}

#[test]
fn early_geometry_never_invents_source_lines_or_changes_completed_content() {
    let mut state = PhotoState::default();
    let mut current = requested();
    current.preparations.push(PhotoPreparation {
        block_id: 0,
        bbox: block(0).bbox,
        source: None,
        source_line_count: None,
    });
    state.apply(1, Some(current.clone())).unwrap();
    current.preparations[0].source = Some("A\nB".into());
    assert_eq!(
        state.apply(2, Some(current.clone())),
        Err(PhotoError::Protocol)
    );
    current.preparations[0].source_line_count = Some(1);
    assert_eq!(
        state.apply(2, Some(current.clone())),
        Err(PhotoError::Protocol)
    );
    current.preparations[0].source_line_count = Some(2);
    state.apply(2, Some(current.clone())).unwrap();
    current.blocks.push(block(0));
    state.apply(3, Some(current.clone())).unwrap();
    current.preparations[0].source_line_count = None;
    current.preparations[0].source = None;
    assert_eq!(state.apply(4, Some(current)), Err(PhotoError::Protocol));
}

#[tokio::test]
async fn asynchronous_image_boundary_coalesces_full_inputs_and_rejects_stale_results() {
    let (mut boundary, mut worker) = PhotoImageBoundary::channel();
    let mut state = PhotoState::default();
    let mut current = requested();
    current.preparations.push(PhotoPreparation {
        block_id: 0,
        bbox: block(0).bbox,
        source: None,
        source_line_count: None,
    });
    state.apply(1, Some(current.clone())).unwrap();
    boundary.publish(state.snapshot().unwrap());
    let bbox_input = worker.next_input().await.unwrap();
    assert!(bbox_input.photo.as_ref().unwrap().preparations[0]
        .source_line_count
        .is_none());
    current.preparations[0].source = Some("A\nB".into());
    current.preparations[0].source_line_count = Some(2);
    current.blocks.push(block(0));
    state.apply(2, Some(current.clone())).unwrap();
    boundary.publish(state.snapshot().unwrap());
    current.blocks.push(block(1));
    state.apply(3, Some(current.clone())).unwrap();
    boundary.publish(state.snapshot().unwrap());
    let input = worker.next_input().await.unwrap();
    assert_eq!(input.photo.as_ref().unwrap().blocks.len(), 2);
    assert_eq!(
        input.photo.as_ref().unwrap().preparations[0].source_line_count,
        Some(2)
    );
    worker
        .complete(PhotoImageResult {
            input: input.clone(),
            output: PhotoImageOutput::Prepared {
                block_id: 0,
                stage: PreparationStage::Source,
                elapsed_ms: 1.25,
            },
        })
        .await
        .ok()
        .unwrap();
    let result = boundary.next_result().await.unwrap();
    assert!(boundary.accept(&result, state.snapshot().unwrap()));
    assert!(!boundary.accept(&result, state.snapshot().unwrap()));
    current.attempt_id = 2;
    current.blocks.clear();
    current.preparations.clear();
    state.apply(4, Some(current)).unwrap();
    boundary.publish(state.snapshot().unwrap());
    assert!(worker.is_cancelled(&input));
    assert!(!boundary.accept(&result, state.snapshot().unwrap()));
    assert!(!boundary.accept(
        &PhotoImageResult {
            input: bbox_input,
            output: PhotoImageOutput::Prepared {
                block_id: 0,
                stage: PreparationStage::Bbox,
                elapsed_ms: 2.0
            }
        },
        state.snapshot().unwrap()
    ));
    boundary.close();
    assert!(worker.is_cancelled(&input));
    assert!(worker
        .complete(PhotoImageResult {
            input,
            output: PhotoImageOutput::Prepared {
                block_id: 0,
                stage: PreparationStage::Source,
                elapsed_ms: 2.0
            }
        })
        .await
        .is_err());
}

struct ChildGuard(std::process::Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Pipe {
    input: Option<ChildStdin>,
    said: mpsc::Receiver<Value>,
}

impl Pipe {
    fn send(&mut self, message: Value) {
        writeln!(self.input.as_mut().unwrap(), "{message}").unwrap();
    }

    fn receive(&mut self) -> Value {
        loop {
            let value = self.said.recv_timeout(Duration::from_secs(10)).unwrap();
            if value["type"] != "photo_image_timing" {
                return value;
            }
            assert_eq!(value.as_object().unwrap().len(), 6);
            assert!(matches!(
                value["stage"].as_str(),
                Some("mask" | "erase" | "typeset" | "roi_upload" | "compose_gpu")
            ));
            let duration = value["duration_ms"].as_f64().unwrap();
            assert!(duration.is_finite() && duration >= 0.0);
        }
    }

    fn leave(&mut self) {
        self.input = None;
    }
}

fn start(backend: &str) -> Value {
    json!({
        "type": "start", "contract": 1, "backend": backend, "model": "not-needed.onnx",
        "runtime": "not-needed.dll", "wrist_calibration": {"broken": true},
    })
}

fn start_child(start: Value) -> (ChildGuard, Pipe, ChildStderr) {
    let mut child = ChildGuard(
        Command::new(env!("CARGO_BIN_EXE_PuriPulyHeartOverlay"))
            .args(["--role", "photo"])
            .env(
                "PURIPULY_OVERLAY_QUIET_TAIL_PROFILE",
                "invalid-caption-only-setting",
            )
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let output = BufReader::new(child.0.stdout.take().unwrap());
    let (sender, said) = mpsc::channel();
    std::thread::spawn(move || {
        for line in output.lines() {
            let _ = sender.send(serde_json::from_str(&line.unwrap()).unwrap());
        }
    });
    let mut pipe = Pipe {
        input: child.0.stdin.take(),
        said,
    };
    pipe.send(start);
    let stderr = child.0.stderr.take().unwrap();
    (child, pipe, stderr)
}

fn test_directory(name: &str) -> std::path::PathBuf {
    let directory =
        std::env::temp_dir().join(format!("puri339-native-{}-{name}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    directory
}

#[test]
fn actual_photo_process_accumulates_pulls_replays_and_exits() {
    let mut retained = requested();
    retained.blocks = vec![block(0), block(1)];
    retained.blocks[0].layout = LayoutHint::Center;
    retained.phase = PhotoPhase::Completed;
    retained.first_block_drawn = true;
    for initial in [photo(), retained.clone()] {
        let (mut child, mut pipe, _stderr) = start_child(start("probe"));
        pipe.send(json!({"type":"photo_snapshot","revision":1,"photo":initial}));
        assert_eq!(
            pipe.receive(),
            json!({"type":"photo_state_received","photo_id":"synthetic-photo-a","attempt_id":initial.attempt_id,"revision":1,"block_count":initial.blocks.len()})
        );
        assert_eq!(pipe.receive(), json!({"type":"photo_ready"}));
        let pull = json!({"type":"photo_pull","photo_id":"synthetic-photo-a","event_id":"pull-1"});
        for (photo_id, event_id) in [
            ("wrong-photo", "wrong"),
            ("synthetic-photo-a", "pull-1"),
            ("synthetic-photo-a", "pull-1"),
        ] {
            pipe.send(json!({"type":"photo_probe_pull","photo_id":photo_id,"event_id":event_id}));
        }
        assert_eq!(pipe.receive(), pull);
        pipe.send(json!({"type":"photo_snapshot","revision":2,"photo":retained}));
        assert_eq!(pipe.receive()["block_count"], 2);
        pipe.send(json!({"type":"photo_snapshot","revision":1,"photo":null}));
        pipe.send(json!({"type":"photo_probe_hide","photo_id":"synthetic-photo-a"}));
        assert_eq!(
            pipe.receive(),
            json!({"type":"photo_hidden","photo_id":"synthetic-photo-a"})
        );
        pipe.leave();
        assert_eq!(pipe.receive(), json!({"type":"photo_shutdown_complete"}));
        assert!(child.0.wait().unwrap().success());
    }
}

#[test]
fn actual_photo_process_rejects_another_contract_and_unknown_messages() {
    let mut other = start("probe");
    other["contract"] = json!(2);
    for (first, second, code) in [
        (other, None, "manifest_invalid"),
        (start("probe"), Some(json!({"type":"shutdown"})), "protocol_invalid"),
        (start("probe"), Some(json!({"type":"photo_probe_hide","photo_id":"early"})), "protocol_invalid"),
    ] {
        let (mut child, mut pipe, mut stderr) = start_child(first);
        if let Some(second) = second {
            pipe.send(second);
        }
        assert!(!child.0.wait().unwrap().success());
        let mut said = String::new();
        stderr.read_to_string(&mut said).unwrap();
        assert!(said.contains(code), "{said}");
    }
}

#[tokio::test]
async fn decoded_source_transfers_once_to_current_attempt_and_drops_on_replacement() {
    let (mut boundary, mut worker) = PhotoImageBoundary::channel();
    let mut state = PhotoState::default();
    let mut current = requested();
    state.apply(1, Some(current.clone())).unwrap();
    let pixels = std::sync::Arc::new(image::RgbImage::new(1920, 1080));
    boundary.retain_original(
        current.photo_id.clone(),
        1,
        current.image.as_ref().unwrap().path.clone(),
        pixels.clone(),
        None,
    );
    boundary.publish(state.snapshot().unwrap());
    let input = worker.next_input().await.unwrap();
    let original = std::sync::Arc::downgrade(&pixels);
    drop(pixels);
    current.attempt_id = 2;
    state.apply(2, Some(current)).unwrap();
    boundary.publish(state.snapshot().unwrap());
    let retry_input = worker.next_input().await.unwrap();
    assert!(worker.is_cancelled(&input));
    assert!(worker.take_original(&input).is_none());
    let retained = worker.take_original(&retry_input).unwrap();
    let puripuly_heart_overlay::photo::image::SourcePixels::Original(pixels) = retained.pixels else {
        panic!("Unresized source must transfer to the worker");
    };
    assert!(std::sync::Arc::ptr_eq(&pixels, &original.upgrade().unwrap()));
    assert!(worker.take_original(&retry_input).is_none());
    boundary.retain_original(
        retained.photo_id, retained.attempt_id, retained.path, pixels, None,
    );
    state.apply(3, None).unwrap();
    boundary.publish(state.snapshot().unwrap());
    assert!(worker.take_original(&retry_input).is_none());
    assert!(original.upgrade().is_none());
}

#[test]
fn actual_photo_process_settles_retired_and_shutdown_preparations_before_exit() {
    for replace in [true, false] {
        let directory = test_directory(if replace {
            "prepare-retired"
        } else {
            "prepare-shutdown"
        });
        let (mut child, mut pipe, _stderr) = start_child(start("probe"));
        let source = directory.join("incomplete.png");
        std::fs::write(&source, b"incomplete").unwrap();
        let output = directory.join("output");
        std::fs::create_dir(&output).unwrap();
        let identity = puripuly_heart_overlay::photo::prepare::file_identity(
            &std::fs::File::open(&source).unwrap(),
        )
        .unwrap();
        let mut current = requested();
        current.path = source.to_str().unwrap().into();
        current.expected_file_id = identity.clone();
        current.phase = PhotoPhase::Preparing;
        current.image = None;
        pipe.send(json!({"type":"photo_snapshot","revision":1,"photo":current}));
        assert_eq!(pipe.receive()["type"], "photo_state_received");
        assert_eq!(pipe.receive()["type"], "photo_ready");
        pipe.send(json!({"type":"photo_prepare","photo_id":current.photo_id,"attempt_id":1,
            "source_path":source,"output_dir":output,"expected_file_id":identity}));
        if replace {
            let mut replacement = photo();
            replacement.photo_id = "replacement".into();
            pipe.send(json!({"type":"photo_snapshot","revision":2,"photo":replacement}));
            assert_eq!(pipe.receive()["revision"], 2);
        } else {
            pipe.leave();
        }
        assert_eq!(
            pipe.receive(),
            json!({"type":"photo_prepare_failed",
            "photo_id":current.photo_id,"attempt_id":1,"code":"preparation_cancelled"})
        );
        assert!(std::fs::read_dir(&output).unwrap().next().is_none());
        if replace {
            pipe.leave();
        }
        assert_eq!(
            pipe.receive(),
            json!({"type":"photo_shutdown_complete"})
        );
        assert!(child.0.wait().unwrap().success());
        std::fs::remove_dir_all(directory).unwrap();
    }
}

#[cfg(windows)]
async fn wait_export(directory: &std::path::Path, label: &str) -> (image::RgbaImage, Value) {
    let image = directory.join(format!("{label}.png"));
    let metadata = directory.join(format!("{label}.json"));
    tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            if let Ok(bytes) = std::fs::read(&metadata) {
                if let Ok(value) = serde_json::from_slice(&bytes) {
                    return (image::open(&image).unwrap().into_rgba8(), value);
                }
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap()
}

#[cfg(windows)]
async fn image_stage(
    receiver: &mut tokio::sync::mpsc::UnboundedReceiver<Value>,
    stage: &str,
    blocks: Option<u64>,
) -> Value {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let value = receiver
                .recv()
                .await
                .expect("native stdout ended before stage");
            if value["stage"] == stage && blocks.is_none_or(|blocks| value["block_count"] == blocks)
            {
                return value;
            }
        }
    })
    .await
    .unwrap()
}

#[cfg(windows)]
#[tokio::test]
#[ignore = "requires the developer-supplied selected mask and ONNX Runtime"]
async fn actual_offscreen_native_pipeline_reuses_decode_hides_erase_accumulates_and_clears_retry() {
    actual_native_pipeline().await;
}

#[cfg(windows)]
#[tokio::test]
#[ignore = "requires SteamVR; submits hidden textures without controller input"]
async fn actual_openvr_hidden_texture_submission_survives_surface_and_child_session_shutdown() {
    use puripuly_heart_overlay::openvr::OverlayTextureSubmitter;
    use puripuly_heart_overlay::photo::{
        compositor::PhotoCompositor, processing::WorkingPhoto, runtime::PhotoOpenVrSurfaces,
    };
    use windows::core::Interface;
    let mut surfaces = PhotoOpenVrSurfaces::new().unwrap();
    let adapter = surfaces.photo().unwrap().output_adapter();
    let mut compositor = PhotoCompositor::new(Some(&adapter)).unwrap();
    compositor
        .set_original(
            std::sync::Arc::new(
                WorkingPhoto::new(std::sync::Arc::new(image::RgbImage::new(8, 8)), [8, 8]).unwrap(),
            ),
            "hidden-session",
        )
        .unwrap();
    assert!(compositor.render(std::time::Instant::now(), false).unwrap());
    compositor.wait_for_completion().await.unwrap();
    let texture = compositor.completed_texture().unwrap();
    surfaces.close_icon();
    surfaces
        .photo()
        .unwrap()
        .set_overlay_texture(texture.texture().as_raw())
        .unwrap();
    let (mut child, mut pipe, _stderr) = start_child(start("openvr"));
    pipe.send(json!({"type":"photo_snapshot","revision":1,"photo":null}));
    assert_eq!(pipe.receive()["revision"], 1);
    assert_eq!(pipe.receive()["type"], "photo_ready");
    pipe.leave();
    assert_eq!(
        pipe.receive()["type"],
        "photo_shutdown_complete"
    );
    assert!(child.0.wait().unwrap().success());
    surfaces
        .photo()
        .unwrap()
        .set_overlay_texture(texture.texture().as_raw())
        .unwrap();
}

#[cfg(windows)]
async fn actual_native_pipeline() {
    let directory = test_directory("actual-image-pipeline");
    let exports = directory.join("exports");
    let mut start = start("offscreen");
    start["model"] = std::env::var("PURIPULY_PHOTO_MASK_MODEL")
        .expect("explicit external selected model required")
        .into();
    start["runtime"] = std::env::var("PURIPULY_PHOTO_ORT_RUNTIME")
        .expect("explicit external ONNX Runtime required")
        .into();
    start["export_directory"] = json!(exports);
    let (mut child, mut pipe, stderr) = start_child(start);
    let (stages, mut stage_receiver) = tokio::sync::mpsc::unbounded_channel();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines() {
            if let Ok(value) = serde_json::from_str::<Value>(&line.unwrap()) {
                let _ = stages.send(value);
            }
        }
    });
    let mut current = photo();
    current.shutter_unix_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    let source = directory.join("capture.png");
    let mut pixels = image::RgbImage::from_pixel(320, 180, image::Rgb([230, 230, 220]));
    for y in 45..65 {
        for x in 30..180 {
            pixels.put_pixel(x, y, image::Rgb([15, 15, 20]));
        }
    }
    pixels.save(&source).unwrap();
    current.path = source.to_string_lossy().into_owned();
    current.expected_file_id = puripuly_heart_overlay::photo::prepare::file_identity(
        &std::fs::File::open(&source).unwrap(),
    ).unwrap();
    pipe.send(json!({"type":"photo_snapshot","revision":1,"photo":current}));
    assert_eq!(pipe.receive()["revision"], 1);
    assert_eq!(pipe.receive()["type"], "photo_ready");
    assert!(!exports.exists());
    pipe.send(json!({"type":"photo_probe_pull","photo_id":current.photo_id,"event_id":"authorized-pull"}));
    assert_eq!(pipe.receive()["type"], "photo_pull");
    current.attempt_id = 1;
    current.phase = PhotoPhase::Preparing;
    current.visible = false;
    current.offer_open = false;
    pipe.send(json!({"type":"photo_snapshot","revision":2,"photo":current}));
    assert_eq!(pipe.receive()["revision"], 2);
    let output = directory.join("prepared");
    std::fs::create_dir(&output).unwrap();
    let identity = puripuly_heart_overlay::photo::prepare::file_identity(
        &std::fs::File::open(&source).unwrap(),
    )
    .unwrap();
    pipe.send(json!({"type":"photo_prepare","photo_id":current.photo_id,"attempt_id":1,"source_path":source,"output_dir":output,"expected_file_id":identity}));
    let prepared = pipe.receive();
    assert_eq!(prepared["type"], "photo_prepared");
    let retained_source = std::path::PathBuf::from(prepared["source_path"].as_str().unwrap());
    std::fs::remove_file(&source).unwrap();
    current.image = Some(PhotoImage {
        path: retained_source.to_string_lossy().into_owned(),
        width: 320,
        height: 180,
    });
    current.phase = PhotoPhase::Requesting;
    current.preparations.push(PhotoPreparation {
        block_id: 0,
        bbox: [25.0, 35.0, 200.0, 80.0],
        source: None,
        source_line_count: None,
    });
    pipe.send(json!({"type":"photo_snapshot","revision":3,"photo":current}));
    assert_eq!(pipe.receive()["revision"], 3);
    let display = image_stage(&mut stage_receiver, "display_source_ready", None).await;
    assert_eq!(display["recovered"], false);
    image_stage(&mut stage_receiver, "bbox_candidate", None).await;
    pipe.send(json!({"type":"photo_debug_export","photo_id":current.photo_id,"label":"bbox"}));
    let (original, bbox_metadata) = wait_export(&exports, "bbox").await;
    assert_eq!(bbox_metadata["blocks"].as_array().unwrap().len(), 0);
    current.preparations[0].source = Some("SOURCE".into());
    current.preparations[0].source_line_count = Some(1);
    pipe.send(json!({"type":"photo_snapshot","revision":4,"photo":current}));
    assert_eq!(pipe.receive()["revision"], 4);
    image_stage(&mut stage_receiver, "Source", None).await;
    pipe.send(json!({"type":"photo_debug_export","photo_id":current.photo_id,"label":"hidden-erase"}));
    let (hidden, hidden_metadata) = wait_export(&exports, "hidden-erase").await;
    assert_eq!(hidden, original);
    assert_eq!(hidden_metadata["blocks"].as_array().unwrap().len(), 0);
    current.blocks.push(PhotoBlock {
        block_id: 0,
        bbox: current.preparations[0].bbox,
        source: "SOURCE".into(),
        layout: LayoutHint::Left,
        font: Default::default(),
        translation: "Translated".into(),
    });
    pipe.send(json!({"type":"photo_snapshot","revision":5,"photo":current}));
    assert_eq!(pipe.receive()["revision"], 5);
    for id in 1..3 {
        current.blocks.push(PhotoBlock {
            block_id: id,
            bbox: [
                210.0,
                25.0 + id as f64 * 40.0,
                310.0,
                55.0 + id as f64 * 40.0,
            ],
            source: format!("SOURCE {id}"),
            layout: LayoutHint::Center,
            font: Default::default(),
            translation: format!("Result {id}"),
        });
        pipe.send(json!({"type":"photo_snapshot","revision":5+id,"photo":current}));
        assert_eq!(pipe.receive()["revision"], 5 + id);
    }
    let submitted = image_stage(&mut stage_receiver, "composed", Some(3)).await;
    assert_eq!(submitted["submitted"], false);
    tokio::time::sleep(Duration::from_millis(130)).await;
    pipe.send(json!({"type":"photo_debug_export","photo_id":current.photo_id,"label":"complete"}));
    let (complete, metadata) = wait_export(&exports, "complete").await;
    assert_ne!(complete, original);
    assert_eq!(
        metadata["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|block| block["block_id"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(metadata["original_uploads"], 1);
    assert!(metadata["composition_gpu_ms"].is_number());
    assert_eq!(metadata["font"]["family"], "Noto Sans");
    assert_eq!(metadata["font"]["source"], "BundledNotoMedium");
    assert!(metadata["font"]["ink_ratio"].as_f64().unwrap() > 0.0);
    current.phase = PhotoPhase::Completed;
    current.visible = true;
    pipe.send(json!({"type":"photo_snapshot","revision":8,"photo":current}));
    assert_eq!(pipe.receive()["revision"], 8);
    image_stage(&mut stage_receiver, "processing_released", None).await;
    current.visible = false;
    pipe.send(json!({"type":"photo_snapshot","revision":9,"photo":current}));
    assert_eq!(pipe.receive()["revision"], 9);
    current.visible = true;
    pipe.send(json!({"type":"photo_snapshot","revision":10,"photo":current}));
    assert_eq!(pipe.receive()["revision"], 10);
    current.attempt_id = 2;
    current.phase = PhotoPhase::Requesting;
    current.preparations.clear();
    current.blocks.clear();
    current.first_block_drawn = false;
    pipe.send(json!({"type":"photo_snapshot","revision":11,"photo":current}));
    assert_eq!(pipe.receive()["revision"], 11);
    let recovered = image_stage(&mut stage_receiver, "display_source_ready", None).await;
    assert_eq!(recovered["recovered"], true);
    pipe.send(json!({"type":"photo_debug_export","photo_id":current.photo_id,"label":"retry"}));
    let (retry, retry_metadata) = wait_export(&exports, "retry").await;
    assert_eq!(retry, original);
    assert_eq!(retry_metadata["blocks"].as_array().unwrap().len(), 0);
    assert_eq!(retry_metadata["original_uploads"], 1);
    current.visible = true;
    pipe.send(json!({"type":"photo_snapshot","revision":12,"photo":current}));
    assert_eq!(pipe.receive()["revision"], 12);
    pipe.send(json!({"type":"photo_probe_hide","photo_id":current.photo_id}));
    assert_eq!(pipe.receive()["type"], "photo_hidden");
    current.visible = false;
    pipe.send(json!({"type":"photo_snapshot","revision":13,"photo":current}));
    assert_eq!(pipe.receive()["revision"], 13);
    current.visible = true;
    pipe.send(json!({"type":"photo_snapshot","revision":14,"photo":current}));
    assert_eq!(pipe.receive()["revision"], 14);
    pipe.send(json!({"type":"photo_debug_export","photo_id":current.photo_id,"label":"reopen"}));
    assert_eq!(
        wait_export(&exports, "reopen").await.1["original_uploads"],
        1
    );
    current.blocks.push(PhotoBlock {
        block_id: 4,
        bbox: [25.0, 35.0, 200.0, 80.0],
        source: "Fresh source".into(),
        layout: Default::default(),
        font: Default::default(),
        translation: "Fresh result".into(),
    });
    pipe.send(json!({"type":"photo_snapshot","revision":15,"photo":current}));
    assert_eq!(pipe.receive()["revision"], 15);
    image_stage(&mut stage_receiver, "composed", Some(1)).await;
    pipe.send(json!({"type":"photo_debug_export","photo_id":current.photo_id,"label":"retry-complete"}));
    let (_, fresh_metadata) = wait_export(&exports, "retry-complete").await;
    let fresh_blocks = fresh_metadata["blocks"].as_array().unwrap();
    assert_eq!(fresh_blocks.len(), 1);
    assert_eq!(fresh_blocks[0]["block_id"], 4);
    assert_eq!(fresh_blocks[0]["kept"], false);
    pipe.leave();
    assert_eq!(
        pipe.receive()["type"],
        "photo_shutdown_complete"
    );
    assert!(child.0.wait().unwrap().success());
    reader.join().unwrap();
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn photo_protocol_requires_immutable_capture_identity() {
    let mut document = serde_json::to_value(photo()).unwrap();
    document.as_object_mut().unwrap().remove("expected_file_id");
    assert!(serde_json::from_value::<Photo>(document).is_err());
    let mut state = PhotoState::default();
    state.apply(1, Some(photo())).unwrap();
    let mut changed = photo();
    changed.expected_file_id[1] = "3".into();
    assert_eq!(state.apply(2, Some(changed)), Err(PhotoError::Protocol));
    let mut invalid = photo();
    invalid.expected_file_id[0] = "not-a-decimal-id".into();
    assert_eq!(PhotoState::default().apply(1, Some(invalid)), Err(PhotoError::Protocol));
}

#[tokio::test]
async fn local_original_survives_offer_preparing_and_matching_raw_image_only() {
    use puripuly_heart_overlay::photo::processing::WorkingPhoto;
    use std::sync::Arc;
    let (mut boundary, mut worker) = PhotoImageBoundary::channel();
    let mut state = PhotoState::default();
    let mut current = photo();
    state.apply(1, Some(current.clone())).unwrap();
    let pixels = Arc::new(image::RgbImage::new(640, 360));
    let working = Arc::new(WorkingPhoto::new(pixels.clone(), [320, 180]).unwrap());
    boundary.retain_original(current.photo_id.clone(), 0, current.path.clone(), pixels.clone(), Some(working.clone()));
    let original = Arc::downgrade(&pixels);
    drop(pixels);
    assert!(original.upgrade().is_none());
    boundary.publish(state.snapshot().unwrap());
    let offer = worker.next_input().await.unwrap();
    assert!(worker.take_original(&offer).is_none());
    current.attempt_id = 1;
    current.phase = PhotoPhase::Preparing;
    current.offer_open = false;
    state.apply(2, Some(current.clone())).unwrap();
    boundary.publish(state.snapshot().unwrap());
    let preparing = worker.next_input().await.unwrap();
    assert!(worker.take_original(&preparing).is_none());
    current.phase = PhotoPhase::Completed;
    current.image = Some(PhotoImage { path:current.path.clone(), width:640, height:360 });
    state.apply(3, Some(current.clone())).unwrap();
    boundary.publish(state.snapshot().unwrap());
    let completed = worker.next_input().await.unwrap();
    let retained = worker.take_original(&completed).unwrap();
    let puripuly_heart_overlay::photo::image::SourcePixels::Working(transferred) = retained.pixels else {
        panic!("Only display pixels must cross the image boundary");
    };
    assert!(Arc::ptr_eq(&transferred, &working));
    assert!(worker.take_original(&completed).is_none());
    current.attempt_id = 2;
    current.image.as_mut().unwrap().path = "different-source.png".into();
    state.apply(4, Some(current)).unwrap();
    boundary.publish(state.snapshot().unwrap());
    let different = worker.next_input().await.unwrap();
    assert!(worker.take_original(&different).is_none());
    state.apply(5, None).unwrap();
    boundary.publish(state.snapshot().unwrap());
    assert!(worker.take_original(&completed).is_none());
}

#[tokio::test]
async fn excluded_preparations_cannot_resurrect_or_publish_late_results() {
    let (mut boundary, mut worker) = PhotoImageBoundary::channel();
    let mut state = PhotoState::default();
    let mut current = requested();
    for id in [0, 1] {
        current.preparations.push(PhotoPreparation {
            block_id: id,
            bbox: block(id).bbox,
            source: Some("A\nB".into()),
            source_line_count: Some(2),
        });
    }
    state.apply(1, Some(current.clone())).unwrap();
    boundary.publish(state.snapshot().unwrap());
    let old_input = worker.next_input().await.unwrap();
    current.preparations.remove(0);
    assert_eq!(state.apply(2, Some(current.clone())), Err(PhotoError::Protocol));
    current.excluded_blocks.push(0);
    current.blocks.push(block(1));
    current.phase = PhotoPhase::Partial;
    state.apply(2, Some(current.clone())).unwrap();
    assert!(state.photo().unwrap().can_pull());
    boundary.publish(state.snapshot().unwrap());
    let late = PhotoImageResult {
        input: old_input,
        output: PhotoImageOutput::Prepared {
            block_id: 0,
            stage: PreparationStage::Source,
            elapsed_ms: 1.0,
        },
    };
    assert!(!boundary.accept(&late, state.snapshot().unwrap()));
    let mut resurrected = current.clone();
    resurrected.excluded_blocks.clear();
    resurrected.blocks.push(block(0));
    assert_eq!(state.apply(3, Some(resurrected)), Err(PhotoError::Protocol));
    let mut discarded_completed = current.clone();
    discarded_completed.excluded_blocks.push(1);
    assert_eq!(state.apply(3, Some(discarded_completed)), Err(PhotoError::Protocol));
    current.attempt_id += 1;
    current.excluded_blocks.clear();
    current.preparations.clear();
    current.blocks = vec![block(0)];
    current.phase = PhotoPhase::CompletedCorrected;
    state.apply(3, Some(current)).unwrap();
    assert!(state.photo().unwrap().can_pull());
    assert_eq!(state.photo().unwrap().blocks[0].block_id, 0);
}

#[test]
fn no_text_photo_remains_reopenable_without_a_translation_layer() {
    let mut state = PhotoState::default();
    let mut current = requested();
    current.phase = PhotoPhase::NoText;
    state.apply(1, Some(current)).unwrap();
    assert!(state.photo().unwrap().can_pull());
    assert!(state.photo().unwrap().blocks.is_empty());
}

#[cfg(windows)]
#[tokio::test]
async fn actual_same_photo_retry_with_a_distinct_equal_size_source_replaces_gpu_pixels() {
    let directory = test_directory("equal-size-source-retry");
    let exports = directory.join("exports");
    let mut start = start("offscreen");
    start["export_directory"] = json!(exports);
    let (mut child, mut pipe, stderr) = start_child(start);
    let (stages, mut stage_receiver) = tokio::sync::mpsc::unbounded_channel();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines() {
            if let Ok(value) = serde_json::from_str::<Value>(&line.unwrap()) {
                let _ = stages.send(value);
            }
        }
    });
    let first = directory.join("first.png");
    let second = directory.join("second.png");
    image::RgbImage::from_pixel(64, 48, image::Rgb([210, 30, 40])).save(&first).unwrap();
    image::RgbImage::from_pixel(64, 48, image::Rgb([20, 70, 220])).save(&second).unwrap();
    let mut current = photo();
    current.path = first.to_string_lossy().into_owned();
    current.file_size = std::fs::metadata(&first).unwrap().len();
    current.expected_file_id = puripuly_heart_overlay::photo::prepare::file_identity(
        &std::fs::File::open(&first).unwrap(),
    ).unwrap();
    current.shutter_unix_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64;
    current.phase = PhotoPhase::Completed;
    current.offer_open = false;
    current.visible = true;
    for (attempt, source, expected, label) in [
        (1, &first, [210, 30, 40, 255], "first"),
        (2, &second, [20, 70, 220, 255], "second"),
    ] {
        current.attempt_id = attempt;
        current.image = Some(PhotoImage {
            path: source.to_string_lossy().into_owned(), width: 64, height: 48,
        });
        pipe.send(json!({"type":"photo_snapshot","revision":attempt,"photo":current}));
        assert_eq!(pipe.receive()["revision"], attempt);
        if attempt == 1 {
            assert_eq!(pipe.receive()["type"], "photo_ready");
        }
        image_stage(&mut stage_receiver, "display_source_ready", None).await;
        pipe.send(json!({"type":"photo_debug_export","photo_id":current.photo_id,"label":label}));
        let (pixels, metadata) = wait_export(&exports, label).await;
        assert!(pixels.pixels().all(|pixel| pixel.0 == expected));
        assert_eq!(metadata["original_uploads"], attempt);
        assert_eq!(metadata["blocks"], json!([]));
    }
    pipe.leave();
    assert_eq!(pipe.receive()["type"], "photo_shutdown_complete");
    assert!(child.0.wait().unwrap().success());
    reader.join().unwrap();
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn limited_offer_is_never_pullable_and_cannot_claim_an_open_or_visible_request() {
    let mut limited = photo();
    limited.phase = PhotoPhase::Limited;
    limited.offer_open = false;
    assert!(!limited.can_pull());
    PhotoState::default().apply(1, Some(limited.clone())).unwrap();
    for invalid in [
        Photo { offer_open: true, ..limited.clone() },
        Photo { visible: true, ..limited.clone() },
        Photo { attempt_id: 1, ..limited },
    ] {
        assert_eq!(PhotoState::default().apply(1, Some(invalid)), Err(PhotoError::Protocol));
    }
}

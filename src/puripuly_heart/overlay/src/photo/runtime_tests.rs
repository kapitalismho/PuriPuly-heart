use super::*;
use super::super::setup::PhotoImageConfig;
use crate::runtime::tests::parent::Said;
use tokio::sync::mpsc;

const W: f32 = crate::photo::interaction::DEFAULT_PHOTO_WIDTH_M;

fn setup(backend: PhotoBackend) -> PhotoSetup {
    PhotoSetup {
        backend,
        image: PhotoImageConfig {
            debug_controls: true,
            ..Default::default()
        },
        interaction: Default::default(),
    }
}

struct Core {
    messages: mpsc::Sender<Result<ToPhoto, PhotoError>>,
    said: mpsc::UnboundedReceiver<Value>,
}

fn connection() -> (PhotoPipe, Core) {
    let (sender, messages) = mpsc::channel(8);
    let (output, said) = mpsc::unbounded_channel();
    let core = Core { messages: sender, said };
    (PhotoPipe::over(messages, Said(output)), core)
}

#[test]
fn feedback_requires_live_draw_and_is_once_per_attempt_even_after_snapshot_ack() {
    let (mut runtime, _worker) = PhotoRuntime::new(&setup(PhotoBackend::Probe)).unwrap();
    let photo = serde_json::from_value(json!({
        "photo_id":"synthetic", "path":"capture.png", "file_size":1, "shutter_unix_ms":1,
        "expected_file_id":["1","2"],
        "attempt_id":1,"phase":"completed","offer_open":false,"visible":true,
        "image":{"path":"snapshot.png","width":1280,"height":720},"preparations":[],
        "blocks":[{"block_id":0,"bbox":[1,2,100,50],"source":"A","translation":"B"}],
        "failure_code":null,"first_block_drawn":true,
        "excluded_blocks":[],
    }))
    .unwrap();
    runtime.state.apply(1, Some(photo)).unwrap();
    runtime.drawn_reported = true;
    runtime.grant_haptic("synthetic", 1, 0);
    assert!(!runtime.take_haptic_grant());
    runtime.live_drawn_block = Some(0);
    runtime.grant_haptic("old-photo", 1, 0);
    runtime.grant_haptic("synthetic", 2, 0);
    runtime.grant_haptic("synthetic", 1, 1);
    assert!(!runtime.take_haptic_grant());
    runtime.grant_haptic("synthetic", 1, 0);
    assert!(runtime.take_haptic_grant());
    runtime.grant_haptic("synthetic", 1, 0);
    assert!(!runtime.take_haptic_grant());
}

#[test]
fn feedback_tracks_first_drawable_block_after_kept_prefix() {
    let (mut runtime, _worker) = PhotoRuntime::new(&setup(PhotoBackend::Probe)).unwrap();
    let photo = serde_json::from_value(json!({
        "photo_id":"synthetic","path":"capture.png","file_size":1,"shutter_unix_ms":1,
        "expected_file_id":["1","2"],
        "attempt_id":1,"phase":"completed","offer_open":false,"visible":true,
        "image":{"path":"snapshot.png","width":1280,"height":720},"preparations":[],
        "excluded_blocks":[],
        "blocks":[
            {"block_id":0,"bbox":[1,2,100,50],"source":"Brand","translation":"Brand"},
            {"block_id":1,"bbox":[200,2,300,50],"source":"Source","translation":"Translation"}
        ],"failure_code":null,"first_block_drawn":false
    }))
    .unwrap();
    runtime.state.apply(1, Some(photo)).unwrap();
    runtime.live_drawn_block = Some(1);
    runtime.grant_haptic("synthetic", 1, 0);
    assert!(!runtime.take_haptic_grant());
    runtime.grant_haptic("synthetic", 1, 1);
    assert!(runtime.take_haptic_grant());
    runtime.grant_haptic("synthetic", 1, 1);
    assert!(!runtime.take_haptic_grant());
}

#[cfg(windows)]
async fn finish_render_frame(runtime: &mut PhotoRuntime, pipe: &mut PhotoPipe) -> Result<(), PhotoError> {
    if runtime.pending_frame.is_some() && !runtime.gpu_pending() {
        runtime.complete_gpu(pipe).await?;
    }
    runtime.render_frame(pipe).await?;
    loop {
        if runtime.gpu_pending() {
            runtime.compositor.as_mut().unwrap().wait_for_completion().await?;
        }
        runtime.complete_gpu(pipe).await?;
        runtime.render_frame(pipe).await?;
        if !runtime.gpu_pending()
            && !runtime.compositor.as_ref().unwrap().needs_frame(Instant::now())
        {
            return Ok(());
        }
    }
}

#[cfg(windows)]
fn synthetic_drawable() -> (
    std::sync::Arc<super::super::processing::WorkingPhoto>,
    super::super::processing::PreparedRegion,
) {
    use super::super::processing::{ErasePatch, PixelRect, PreparedRegion, Rect, WorkingPhoto};
    use std::sync::Arc;
    let working = Arc::new(
        WorkingPhoto::new(
            Arc::new(image::RgbImage::from_pixel(
                320,
                180,
                image::Rgb([35, 45, 60]),
            )),
            [320, 180],
        )
        .unwrap(),
    );
    let region = PreparedRegion {
        bbox: Rect {
            left: 30.0,
            top: 45.0,
            right: 290.0,
            bottom: 125.0,
        },
        roi: PixelRect {
            x: 30,
            y: 45,
            width: 260,
            height: 80,
        },
        recovered: image::GrayImage::from_pixel(260, 80, image::Luma([255])),
        core: image::GrayImage::from_pixel(260, 80, image::Luma([255])),
        glyph_size: 40.0,
        source_lines: 1,
        fill: [245, 245, 240],
        erase: Some(ErasePatch {
            rect: PixelRect {
                x: 30,
                y: 45,
                width: 260,
                height: 80,
            },
            pixels: image::RgbaImage::from_pixel(260, 80, image::Rgba([70, 90, 110, 255])),
        }),
        mask_ms: 0.0,
        erase_ms: 0.0,
    };
    (working, region)
}

#[cfg(windows)]
async fn next_photo_message(core: &mut Core, wait_ms: u64) -> Option<Value> {
    loop {
        let said = tokio::time::timeout(Duration::from_millis(wait_ms), core.said.recv());
        let value = said.await.ok()??;
        if value["type"] != "photo_interaction" {
            return Some(value);
        }
    }
}

#[cfg(windows)]
async fn next_source(runtime: &mut PhotoRuntime, pipe: &mut PhotoPipe) -> SourceCompletion {
    loop {
        match runtime.preparation.next_result().await.unwrap() {
            PreparationCompletion::Source(source) => return source,
            PreparationCompletion::Metadata(metadata) => runtime.source_metadata(metadata, pipe).await.unwrap(),
            PreparationCompletion::Prepared(_) => panic!("Local source completion required"),
        }
    }
}

#[cfg(windows)]
#[tokio::test]
async fn first_grab_local_pixels_and_late_source_results_preserve_hold_fences() {
    use super::super::interaction::{compose, PHOTO_LINGER};
    use super::super::prepare::file_identity;
    use super::super::state::{Photo, PhotoPhase};
    let directory = std::env::temp_dir().join(format!("puri341-grab-preview-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let source = directory.join("capture.png");
    let pixels = image::RgbImage::from_pixel(180, 320, image::Rgb([45, 125, 205]));
    pixels.save(&source).unwrap();
    let mut photo: Photo = serde_json::from_value(json!({
        "photo_id":"local-grab-a","path":source,"file_size":std::fs::metadata(&source).unwrap().len(),
        "expected_file_id":file_identity(&std::fs::File::open(&source).unwrap()).unwrap(),
        "shutter_unix_ms":unix_ms(),"attempt_id":0,"phase":"offer","offer_open":true,
        "visible":false,"image":null,"preparations":[],"blocks":[],"failure_code":null,"first_block_drawn":false,
        "excluded_blocks":[],
    })).unwrap();
    let (mut pipe, mut core) = connection();
    let first = ToPhoto::Snapshot { revision: 1, photo: Some(photo.clone()) };
    let mut setup = setup(PhotoBackend::Offscreen);
    setup.image.max_size = [320, 180];
    let (mut runtime, _worker) = PhotoRuntime::new(&setup).unwrap();
    runtime.receive(first, &mut pipe).await.unwrap();
    assert_eq!(next_photo_message(&mut core,2000).await.unwrap()["type"],"photo_state_received");
    let PreparationCompletion::Metadata(metadata) = runtime.preparation.next_result().await.unwrap() else {
        panic!("Photo dimensions must be available without a grab or pixel decode")
    };
    runtime.source_metadata(metadata, &mut pipe).await.unwrap();
    assert_eq!(runtime.source_dimensions, Some([180, 320]));
    assert!(runtime.compositor.as_ref().unwrap().dimensions().is_none());
    assert!(runtime.texture.is_none());
    let clock = Instant::now();
    let sample = |grip: bool, separation: f32| {
        let right = [[1.0,0.0,0.0,0.3],[0.0,0.0,-1.0,-0.2],[0.0,1.0,0.0,-0.4]];
        let right_handgrip = [[0.0,-1.0,0.0,0.11],[1.0,0.0,0.0,-0.04],[0.0,0.0,1.0,0.09]];
        let left_handgrip = [[1.0,0.0,0.0,0.14],[0.0,0.0,-1.0,-0.07],[0.0,1.0,0.0,0.03]];
        let wrist = compose(right, super::super::interaction::InteractionConfig::default().effective_wrist_transform(right_handgrip));
        let mut left = [[0.0,0.0,1.0,0.0],[0.0,1.0,0.0,0.0],[-1.0,0.0,0.0,0.0]];
        let pivot = compose(left, left_handgrip);
        let mut head = [[0.9800666,-0.19866933,0.0,0.0],[0.19866933,0.9800666,0.0,0.0],[0.0,0.0,1.0,0.0]];
        for i in 0..3 {
            left[i][3] = wrist[i][3] - pivot[i][3] + if i == 0 { separation } else { 0.0 };
            head[i][3] = wrist[i][3] + if i == 2 { 0.5 } else { 0.0 };
        }
        crate::openvr::LegacyVrInput {
            head,left,right,left_handgrip,right_handgrip,reference_epoch:7,left_index:3,right_index:8,grip,right_grip:false,
        }
    };
    for ms in [0,50,150,350] {
        runtime.interaction_input(Some(sample(false,0.0)),clock+Duration::from_millis(ms),&mut pipe).await.unwrap();
    }
    assert!(runtime.source_request.is_none());
    runtime.interaction_input(Some(sample(true,0.0)),clock+Duration::from_millis(360),&mut pipe).await.unwrap();
    assert!(runtime.interaction.frame.grab);
    assert!(runtime.source_request.is_some());
    runtime.interaction_input(Some(sample(true,0.06)),clock+Duration::from_millis(380),&mut pipe).await.unwrap();
    let pending_placement = runtime.interaction.frame.photo.unwrap();
    let completion = next_source(&mut runtime, &mut pipe).await;
    runtime.preview_source(completion,&mut pipe).await.unwrap();
    assert_eq!(runtime.interaction.frame.photo.unwrap().alpha,1.0);
    assert!((runtime.interaction.frame.photo.unwrap().width-W*180.0/320.0*0.5).abs()<0.00001);
    assert_eq!(runtime.interaction.frame.photo.unwrap().transform, pending_placement.transform);
    assert_eq!(runtime.interaction.frame.photo.unwrap().width, pending_placement.width);
    assert_eq!(runtime.pull_sequence,0);
    assert!(!runtime.preparation_started);
    let first_directory = std::env::var_os("PURIPULY_PHOTO341_EVIDENCE").map(std::path::PathBuf::from).unwrap_or_else(||directory.clone());
    std::fs::create_dir_all(&first_directory).unwrap();
    let first_path = first_directory.join("compiled-first-grab-before-pull.png");
    finish_render_frame(&mut runtime, &mut pipe).await.unwrap();
    let compositor = runtime.compositor.as_mut().unwrap();
    compositor.save(&first_path).unwrap();
    assert_eq!(image::open(first_path).unwrap().into_rgb8(),pixels);
    runtime.preparation.start_source(runtime.source_request.clone().unwrap()).unwrap();
    let late_release = next_source(&mut runtime, &mut pipe).await;
    runtime.interaction_input(Some(sample(false,0.06)),clock+Duration::from_millis(400),&mut pipe).await.unwrap();
    runtime.interaction_input(Some(sample(false,0.0)),clock+Duration::from_millis(550),&mut pipe).await.unwrap();
    assert!(runtime.interaction.frame.photo.is_some());
    let settled = clock + Duration::from_millis(400) + PHOTO_LINGER + Duration::from_secs(1);
    runtime.interaction_input(Some(sample(false,0.0)),settled,&mut pipe).await.unwrap();
    assert!(runtime.interaction.frame.photo.is_none());
    runtime.preview_source(late_release,&mut pipe).await.unwrap();
    assert!(runtime.texture.is_some());
    assert!(runtime.interaction.frame.photo.is_none());
    assert_eq!(runtime.pull_sequence,0);
    assert!(!runtime.preparation_started);
    for (ms,grip,separation) in [(75,false,0.0),(100,false,0.0),(110,true,0.0),(130,true,0.06)] {
        runtime.interaction_input(Some(sample(grip,separation)),settled+Duration::from_millis(ms),&mut pipe).await.unwrap();
    }
    let partial = runtime.interaction.frame;
    assert_eq!(partial.photo.unwrap().alpha,1.0);
    assert!((partial.photo.unwrap().width-W*180.0/320.0*0.5).abs()<0.00001);
    assert_eq!(runtime.pull_sequence,0);
    assert!(next_photo_message(&mut core,20).await.is_none());
    assert!(!runtime.drawn_reported);
    assert!(runtime.live_drawn_block.is_none());
    assert!(!runtime.take_haptic_grant());
    let evidence = std::env::var_os("PURIPULY_PHOTO341_EVIDENCE").map(std::path::PathBuf::from);
    let image_path = evidence.clone().unwrap_or_else(||directory.clone()).join("compiled-grab-before-pull.png");
    std::fs::create_dir_all(image_path.parent().unwrap()).unwrap();
    finish_render_frame(&mut runtime, &mut pipe).await.unwrap();
    let compositor = runtime.compositor.as_mut().unwrap();
    compositor.save(&image_path).unwrap();
    let rendered = image::open(&image_path).unwrap().into_rgb8();
    assert_eq!(rendered,pixels);
    assert_eq!(compositor.original_uploads,1);
    if let Some(evidence) = &evidence {
        std::fs::write(evidence.join("compiled-grab-before-pull.json"),serde_json::to_vec_pretty(&json!({
            "frame":partial,"attempt_id":runtime.state.photo().unwrap().attempt_id,
            "authorized_pulls":runtime.pull_sequence,"preparation_started":runtime.preparation_started,
            "input_boundary":"Synthetic nonidentity native poses through the production interaction_input function; not OpenVR/HMD input",
        })).unwrap()).unwrap();
    }
    runtime.interaction_input(Some(sample(true,0.121)),settled+Duration::from_millis(150),&mut pipe).await.unwrap();
    assert_eq!(next_photo_message(&mut core,2000).await.unwrap()["type"],"photo_pull");
    assert_eq!(runtime.interaction.frame.photo.unwrap().alpha,1.0);
    assert!(next_photo_message(&mut core,20).await.is_none());
    photo.attempt_id=1;
    photo.phase=PhotoPhase::Preparing;
    photo.offer_open=false;
    photo.visible=true;
    runtime.receive(ToPhoto::Snapshot { revision:2,photo:Some(photo.clone()) },&mut pipe).await.unwrap();
    assert_eq!(next_photo_message(&mut core,2000).await.unwrap()["type"],"photo_state_received");
    runtime.interaction_input(Some(sample(true,0.0)),settled+Duration::from_millis(170),&mut pipe).await.unwrap();
    assert!((runtime.interaction.frame.photo.unwrap().width-W*180.0/320.0).abs()<0.00001);
    assert_eq!(runtime.pull_sequence,1);
    assert_eq!(runtime.compositor.as_ref().unwrap().original_uploads,1);
    runtime.interaction_input(None,settled+Duration::from_millis(190),&mut pipe).await.unwrap();
    assert_eq!(next_photo_message(&mut core,2000).await.unwrap()["type"],"photo_hidden");
    assert!(runtime.interaction.frame.photo.is_none());
    runtime.preparation.start_source(runtime.source_request.clone().unwrap()).unwrap();
    let late = next_source(&mut runtime, &mut pipe).await;
    runtime.preview_source(late,&mut pipe).await.unwrap();
    assert!(runtime.interaction.frame.photo.is_none());
    assert_eq!(runtime.pull_sequence,1);
    runtime.preparation.start_source(runtime.source_request.clone().unwrap()).unwrap();
    let stale_a = next_source(&mut runtime, &mut pipe).await;
    let second = directory.join("second.png");
    image::RgbImage::from_pixel(320,180,image::Rgb([205,45,125])).save(&second).unwrap();
    let mut replacement = photo.clone();
    replacement.photo_id="local-grab-b".into();
    replacement.path=second.to_string_lossy().into_owned();
    replacement.expected_file_id=file_identity(&std::fs::File::open(&second).unwrap()).unwrap();
    replacement.attempt_id=0;
    replacement.phase=PhotoPhase::Offer;
    replacement.offer_open=true;
    replacement.visible=false;
    runtime.receive(ToPhoto::Snapshot { revision:3,photo:Some(replacement.clone()) },&mut pipe).await.unwrap();
    assert!(runtime.source_dimensions.is_none());
    assert_eq!(next_photo_message(&mut core,2000).await.unwrap()["type"],"photo_state_received");
    runtime.preview_source(stale_a,&mut pipe).await.unwrap();
    assert!(runtime.texture.is_none());
    assert_eq!(runtime.compositor.as_ref().unwrap().metadata()["width"],serde_json::Value::Null);
    runtime.enqueue_preview_source();
    let stale_b = next_source(&mut runtime, &mut pipe).await;
    replacement.phase=PhotoPhase::Expired;
    replacement.offer_open=false;
    runtime.receive(ToPhoto::Snapshot { revision:4,photo:Some(replacement) },&mut pipe).await.unwrap();
    assert_eq!(next_photo_message(&mut core,2000).await.unwrap()["type"],"photo_state_received");
    runtime.preview_source(stale_b,&mut pipe).await.unwrap();
    assert!(runtime.texture.is_none());
    assert!(runtime.interaction.frame.photo.is_none());
    std::fs::write(&source,b"incomplete").unwrap();
    photo.photo_id="local-grab-c".into();
    photo.attempt_id=0;
    photo.phase=PhotoPhase::Offer;
    photo.offer_open=true;
    photo.visible=false;
    photo.shutter_unix_ms=unix_ms();
    runtime.receive(ToPhoto::Snapshot { revision:5,photo:Some(photo) },&mut pipe).await.unwrap();
    assert_eq!(next_photo_message(&mut core,2000).await.unwrap()["type"],"photo_state_received");
    runtime.enqueue_preview_source();
    let failed = next_source(&mut runtime, &mut pipe).await;
    assert_eq!(failed.result.as_ref().err().copied(),Some("source_incomplete"));
    runtime.preview_source(failed,&mut pipe).await.unwrap();
    assert!(runtime.source_request.is_none());
    assert!(runtime.texture.is_none());
    assert!(!runtime.preparation_started);
    assert_eq!(runtime.pull_sequence,1);
    assert!(next_photo_message(&mut core,20).await.is_none());
    pixels.save(&source).unwrap();
    runtime.enqueue_preview_source();
    let recovered = next_source(&mut runtime, &mut pipe).await;
    runtime.preview_source(recovered,&mut pipe).await.unwrap();
    finish_render_frame(&mut runtime, &mut pipe).await.unwrap();
    assert!(runtime.texture.is_some());
    assert!(runtime.interaction.frame.photo.is_none());
    assert_eq!(runtime.pull_sequence,1);
    assert!(!runtime.preparation_started);
    runtime.preparation.shutdown().await;
    drop(runtime);
    std::fs::remove_dir_all(directory).unwrap();
}

#[cfg(windows)]
async fn pending_gpu_fixture() -> (
    PhotoRuntime,
    PhotoPipe,
    Core,
    super::super::state::Photo,
) {
    let photo: super::super::state::Photo = serde_json::from_value(json!({
        "photo_id":"pending-photo", "path":"synthetic.png", "file_size":1,
        "expected_file_id":["1","2"], "shutter_unix_ms":unix_ms(),
        "attempt_id":1, "phase":"requesting", "offer_open":false, "visible":true,
        "image":{"path":"synthetic.png","width":320,"height":180}, "preparations":[],
        "blocks":[], "excluded_blocks":[], "failure_code":null, "first_block_drawn":false,
    })).unwrap();
    let (mut pipe, mut core) = connection();
    let first = ToPhoto::Snapshot { revision: 1, photo: Some(photo.clone()) };
    let (mut runtime, _worker) = PhotoRuntime::new(&setup(PhotoBackend::Offscreen)).unwrap();
    runtime.compositor.as_mut().unwrap().wait_for_completion().await.unwrap();
    runtime.receive(first, &mut pipe).await.unwrap();
    assert_eq!(next_photo_message(&mut core, 2000).await.unwrap()["type"], "photo_state_received");
    (runtime, pipe, core, photo)
}

#[cfg(windows)]
#[tokio::test]
async fn pending_gpu_select_services_pipe_snapshot_hide_and_shutdown() {
    let (mut runtime, mut pipe, mut core, photo) = pending_gpu_fixture().await;
    runtime.compositor.as_mut().unwrap().set_original(synthetic_drawable().0, "synthetic.png").unwrap();
    runtime.compositor.as_mut().unwrap().hold_completion = true;
    runtime.render_frame(&mut pipe).await.unwrap();
    let submitted = runtime.pending_frame.as_ref().unwrap().started;
    let core = async {
        for message in [
            ToPhoto::Snapshot { revision: 2, photo: Some(photo.clone()) },
            ToPhoto::ProbeHide { photo_id: photo.photo_id.clone() },
        ] {
            core.messages.send(Ok(message)).await.unwrap();
        }
        let receipt = next_photo_message(&mut core, 2000).await.unwrap();
        assert_eq!(receipt["type"], "photo_state_received");
        assert_eq!(receipt["revision"], 2);
        assert_eq!(next_photo_message(&mut core, 2000).await.unwrap()["type"], "photo_hidden");
        core.messages = mpsc::channel(1).0;
    };
    let (outcome, ()) = tokio::join!(runtime.run_events(&mut pipe), core);
    outcome.unwrap();
    assert!(runtime.gpu_pending());
    assert_eq!(runtime.pending_frame.as_ref().unwrap().started, submitted);
    assert!(!runtime.compositor.as_ref().unwrap().needs_frame(Instant::now()));
    assert!(!runtime.drawn_reported);
    assert!(runtime.live_drawn_block.is_none());
    runtime.compositor.as_mut().unwrap().hold_completion = false;
    runtime.compositor.as_mut().unwrap().wait_for_completion().await.unwrap();
    runtime.preparation.shutdown().await;
}

#[cfg(windows)]
#[tokio::test]
async fn replaced_or_retried_attempt_cannot_publish_an_old_gpu_completion() {
    use super::super::typeset::PhotoTypesetter;
    for replacement in [false, true] {
        let (mut runtime, mut pipe, mut core, mut photo) = pending_gpu_fixture().await;
        runtime.compositor.as_mut().unwrap().set_original(synthetic_drawable().0, "synthetic.png").unwrap();
        runtime.compositor.as_mut().unwrap().hold_completion = true;
        runtime.render_frame(&mut pipe).await.unwrap();
        let submitted = runtime.pending_frame.as_ref().unwrap().started;
        photo.attempt_id = 2;
        if replacement {
            photo.photo_id = "replacement-photo".into();
        }
        runtime.receive(ToPhoto::Snapshot { revision:2, photo:Some(photo.clone()) }, &mut pipe).await.unwrap();
        assert_eq!(next_photo_message(&mut core, 2000).await.unwrap()["type"], "photo_state_received");
        assert!(runtime.gpu_pending());
        assert_eq!(runtime.pending_frame.as_ref().unwrap().started, submitted);
        assert!(runtime.texture.is_none());
        let (working, region) = synthetic_drawable();
        let text = PhotoTypesetter::new().unwrap().typeset(&working, &region, "New attempt").unwrap();
        let compositor = runtime.compositor.as_mut().unwrap();
        compositor.set_original(working, &photo.image.as_ref().unwrap().path).unwrap();
        compositor.add_block(1, Some(region), Some(text), 0.0, Instant::now() - super::super::compositor::BLOCK_FADE).unwrap();
        runtime.pending_gpu_blocks.push_back(1);
        compositor.hold_completion = false;
        compositor.wait_for_completion().await.unwrap();
        runtime.complete_gpu(&mut pipe).await.unwrap();
        assert!(runtime.pending_frame.is_none());
        assert!(runtime.texture.is_none());
        assert_eq!(runtime.pending_gpu_blocks.iter().copied().collect::<Vec<_>>(), vec![1]);
        assert!(runtime.compositor.as_ref().unwrap().needs_frame(Instant::now()));
        assert!(runtime.compositor.as_ref().unwrap().first_drawn_block_in([0.0, 0.0, 1.0, 1.0]).is_none());
        finish_render_frame(&mut runtime, &mut pipe).await.unwrap();
        assert!(runtime.texture.is_some());
        assert!(runtime.pending_gpu_blocks.is_empty());
        assert_eq!(next_photo_message(&mut core, 2000).await.unwrap()["block_id"], 1);
        assert_eq!(runtime.compositor.as_ref().unwrap().first_drawn_block_in([0.0, 0.0, 1.0, 1.0]), Some(1));
        assert_eq!(runtime.compositor.as_ref().unwrap().original_uploads, if replacement { 2 } else { 1 });
        assert!(!runtime.drawn_reported);
        runtime.grant_haptic(&photo.photo_id, photo.attempt_id, 1);
        assert!(!runtime.take_haptic_grant());
        runtime.preparation.shutdown().await;
    }
}

#[cfg(windows)]
#[tokio::test]
async fn blocks_arriving_behind_a_fence_keep_their_timings_and_draw_cutoff() {
    use super::super::typeset::PhotoTypesetter;
    let (mut runtime, mut pipe, mut core, _photo) = pending_gpu_fixture().await;
    runtime.compositor.as_mut().unwrap().set_original(synthetic_drawable().0, "synthetic.png").unwrap();
    runtime.compositor.as_mut().unwrap().hold_completion = true;
    runtime.render_frame(&mut pipe).await.unwrap();
    for block_id in [1, 2] {
        let (working, region) = synthetic_drawable();
        let text = PhotoTypesetter::new().unwrap().typeset(&working, &region, "Pending block").unwrap();
        runtime.compositor.as_mut().unwrap().add_block(
            block_id, Some(region), Some(text), 0.0,
            Instant::now() - super::super::compositor::BLOCK_FADE,
        ).unwrap();
        runtime.pending_gpu_blocks.push_back(block_id);
    }
    let compositor = runtime.compositor.as_mut().unwrap();
    compositor.hold_completion = false;
    compositor.wait_for_completion().await.unwrap();
    runtime.complete_gpu(&mut pipe).await.unwrap();
    assert!(runtime.texture.is_some());
    assert_eq!(runtime.pending_gpu_blocks.len(), 2);
    assert!(runtime.compositor.as_ref().unwrap().first_drawn_block_in([0.0, 0.0, 1.0, 1.0]).is_none());
    runtime.render_frame(&mut pipe).await.unwrap();
    finish_render_frame(&mut runtime, &mut pipe).await.unwrap();
    assert!(runtime.pending_gpu_blocks.is_empty());
    for block_id in [1, 2] {
        let timing = next_photo_message(&mut core, 2000).await.unwrap();
        assert_eq!(timing["block_id"], block_id);
        assert_eq!(timing["stage"], "compose_gpu");
    }
    assert_eq!(runtime.compositor.as_ref().unwrap().first_drawn_block_in([0.0, 0.0, 1.0, 1.0]), Some(1));
    runtime.preparation.shutdown().await;
}

#[cfg(windows)]
#[tokio::test]
async fn a_finished_photo_keeps_its_picture_without_what_it_was_drawn_from() {
    use super::super::compositor::{PhotoCompositor, BLOCK_FADE};
    use super::super::typeset::PhotoTypesetter;
    let directory = std::env::temp_dir().join(format!("puri-photo-finished-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let mut compositor = PhotoCompositor::new(None).unwrap();
    let (working, region) = synthetic_drawable();
    let text = PhotoTypesetter::new().unwrap().typeset(&working, &region, "Finished").unwrap();
    compositor.set_original(working.clone(), "finished.png").unwrap();
    compositor.render(Instant::now(), false).unwrap();
    compositor.wait_for_completion().await.unwrap();
    compositor.save(&directory.join("original.png")).unwrap();
    compositor.mark_presented(&compositor.completed_texture().unwrap());
    compositor.add_block(1, Some(region), Some(text), 0.0, Instant::now() - BLOCK_FADE).unwrap();
    while compositor.needs_frame(Instant::now()) {
        compositor.render(Instant::now(), false).unwrap();
        compositor.wait_for_completion().await.unwrap();
    }
    compositor.save(&directory.join("before.png")).unwrap();
    compositor.release_drawn_parts(1);
    assert!(compositor.holds_parts());
    compositor.mark_presented(&compositor.completed_texture().unwrap());
    compositor.release_drawn_parts(2);
    assert!(compositor.holds_parts());
    compositor.release_drawn_parts(1);
    assert!(!compositor.holds_parts());
    assert!(!compositor.needs_frame(Instant::now()));
    assert_eq!(compositor.dimensions(), Some([320, 180]));
    assert_eq!(compositor.first_drawn_block_in([0.0, 0.0, 1.0, 1.0]), Some(1));
    compositor.save(&directory.join("after.png")).unwrap();
    let read = |name: &str| image::open(directory.join(name)).unwrap().to_rgba8();
    assert_ne!(read("original.png"), read("before.png"));
    assert_eq!(read("before.png"), read("after.png"));
    compositor.clear_attempt();
    compositor.set_original(working, "finished.png").unwrap();
    compositor.render(Instant::now(), false).unwrap();
    compositor.wait_for_completion().await.unwrap();
    compositor.save(&directory.join("again.png")).unwrap();
    assert_eq!(read("original.png"), read("again.png"));
    assert_eq!(compositor.original_uploads, 2);
    std::fs::remove_dir_all(directory).unwrap();
}

#[cfg(windows)]
#[tokio::test]
async fn verified_preview_private_handoff_and_fresh_retry_keep_one_original_upload() {
    use std::sync::Arc;
    use super::super::prepare::{file_identity, recover_original, PrepareRequest};
    use super::super::processing::WorkingPhoto;
    use super::super::state::PhotoPhase;
    let directory = std::env::temp_dir().join(format!("puri-photo-private-handoff-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let camera_path = directory.join("camera.png");
    let pixels = image::RgbImage::from_pixel(320, 180, image::Rgb([17, 89, 203]));
    pixels.save(&camera_path).unwrap();
    let output_dir = directory.join("prepared");
    std::fs::create_dir(&output_dir).unwrap();
    let (mut runtime, mut pipe, mut core, mut photo) = pending_gpu_fixture().await;
    runtime.source_max_size = [320, 180];
    photo.photo_id = "verified-preview".into();
    photo.path = camera_path.to_string_lossy().into_owned();
    photo.file_size = std::fs::metadata(&camera_path).unwrap().len();
    photo.expected_file_id = file_identity(&std::fs::File::open(&camera_path).unwrap()).unwrap();
    photo.shutter_unix_ms = unix_ms();
    photo.attempt_id = 0;
    photo.phase = PhotoPhase::Offer;
    photo.offer_open = true;
    photo.visible = false;
    photo.image = None;
    runtime.receive(ToPhoto::Snapshot { revision:2, photo:Some(photo.clone()) }, &mut pipe).await.unwrap();
    assert_eq!(next_photo_message(&mut core, 2000).await.unwrap()["type"], "photo_state_received");
    runtime.enqueue_preview_source();
    let source = next_source(&mut runtime, &mut pipe).await;
    runtime.preview_source(source, &mut pipe).await.unwrap();
    finish_render_frame(&mut runtime, &mut pipe).await.unwrap();
    assert_eq!(runtime.compositor.as_ref().unwrap().original_uploads, 1);
    runtime.preparation.start_source(runtime.source_request.clone().unwrap()).unwrap();
    let late_source = next_source(&mut runtime, &mut pipe).await;
    photo.attempt_id = 1;
    photo.phase = PhotoPhase::Preparing;
    photo.offer_open = false;
    photo.visible = true;
    runtime.receive(ToPhoto::Snapshot { revision:3, photo:Some(photo.clone()) }, &mut pipe).await.unwrap();
    assert_eq!(next_photo_message(&mut core, 2000).await.unwrap()["type"], "photo_state_received");
    let request = PrepareRequest {
        photo_id: photo.photo_id.clone(),
        attempt_id: 1,
        source_path: photo.path.clone(),
        output_dir: output_dir.to_string_lossy().into_owned(),
        expected_file_id: photo.expected_file_id.clone(),
    };
    runtime.receive(ToPhoto::Prepare(request), &mut pipe).await.unwrap();
    let PreparationCompletion::Prepared(prepared) = runtime.preparation.next_result().await.unwrap() else {
        panic!("Identity- and signature-verified preparation required")
    };
    let private_path = prepared.result.as_ref().unwrap().source_path.clone();
    assert!(prepared.result.as_ref().unwrap().working.is_some());
    runtime.prepared(prepared, &mut pipe).await.unwrap();
    let receipt = next_photo_message(&mut core, 2000).await.unwrap();
    assert_eq!(receipt["type"], "photo_prepared");
    assert_eq!(receipt["source_path"], private_path.to_string_lossy().as_ref());
    photo.phase = PhotoPhase::Requesting;
    photo.image = Some(serde_json::from_value(json!({
        "path":private_path, "width":320, "height":180,
    })).unwrap());
    runtime.receive(ToPhoto::Snapshot { revision:4, photo:Some(photo.clone()) }, &mut pipe).await.unwrap();
    assert_eq!(next_photo_message(&mut core, 2000).await.unwrap()["type"], "photo_state_received");
    runtime.preview_source(late_source, &mut pipe).await.unwrap();
    for attempt_id in [1, 2] {
        if attempt_id == 2 {
            photo.attempt_id = attempt_id;
            runtime.receive(ToPhoto::Snapshot { revision:5, photo:Some(photo.clone()) }, &mut pipe).await.unwrap();
            assert_eq!(next_photo_message(&mut core, 2000).await.unwrap()["type"], "photo_state_received");
        }
        let working = Arc::new(WorkingPhoto::new(recover_original(&private_path).unwrap(), [320, 180]).unwrap());
        let input = Arc::new(runtime.state.snapshot().unwrap().clone());
        runtime.image_result(PhotoImageResult {
            input,
            output: PhotoImageOutput::Original { working, recovered:true },
        }, &mut pipe).await.unwrap();
        finish_render_frame(&mut runtime, &mut pipe).await.unwrap();
        assert_eq!(runtime.compositor.as_ref().unwrap().original_uploads, 1);
        assert!(!runtime.drawn_reported);
        assert!(runtime.live_drawn_block.is_none());
    }
    let saved = directory.join("private-retry.png");
    runtime.compositor.as_ref().unwrap().save(&saved).unwrap();
    assert_eq!(image::open(saved).unwrap().into_rgb8(), pixels);
    runtime.preparation.shutdown().await;
    drop(runtime);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn unavailable_icon_keeps_the_idle_shape_but_is_dimmer() {
    let idle = icon::pixels(IconState::Idle);
    let unavailable = icon::pixels(IconState::Unavailable);
    let mut inked = 0;
    for (idle, unavailable) in idle.chunks_exact(4).zip(unavailable.chunks_exact(4)) {
        assert_eq!(idle[3] > 0, unavailable[3] > 0);
        if idle[3] > 0 {
            inked += 1;
            assert!(unavailable[3] < idle[3] / 2);
            assert!(unavailable[..3].iter().all(|&channel| channel <= unavailable[3]));
            assert!(unavailable[0] <= unavailable[1] && unavailable[1] <= unavailable[2]);
        }
    }
    assert!(inked > 0);
}

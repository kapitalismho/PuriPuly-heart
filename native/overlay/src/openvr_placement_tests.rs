use std::cell::RefCell;
use std::rc::Rc;

use super::{
    OpenVrError, OpenVrOutputAdapter, OpenVrRuntimeLease, OverlayPlacementPolicy,
    PhotoHandReferences, SpatialReanchorOutcome, WindowsOpenVrOverlay, WindowsOpenVrSession,
    DEFAULT_OVERLAY_WIDTH_METERS,
};
use crate::presentation::AdapterIdentity;
use crate::state::OverlayCalibration;

#[derive(Debug, Clone, PartialEq)]
enum Call {
    Width(u64, f32),
    Relative(u64, u32, [[f32; 4]; 3]),
    Origin,
    Pose(openvr_sys::ETrackingUniverseOrigin),
    Absolute(u64, openvr_sys::ETrackingUniverseOrigin, [[f32; 4]; 3]),
}

struct ControlledApi {
    calls: Vec<Call>,
    counts: [usize; 5],
    fail_width: bool,
    fail_relative: bool,
    pose_valid: bool,
    pose_x: f32,
    width: Option<f32>,
    relative: Option<[[f32; 4]; 3]>,
    absolute: Option<[[f32; 4]; 3]>,
}

impl Default for ControlledApi {
    fn default() -> Self {
        Self {
            calls: Vec::new(),
            counts: [0; 5],
            fail_width: false,
            fail_relative: false,
            pose_valid: true,
            pose_x: 4.0,
            width: None,
            relative: None,
            absolute: None,
        }
    }
}

impl ControlledApi {
    fn record(&mut self, index: usize, call: Call) {
        self.counts[index] += 1;
        self.calls.push(call);
    }
}

thread_local! {
    static API: RefCell<ControlledApi> = RefCell::new(ControlledApi::default());
}

unsafe extern "C" fn set_width(handle: u64, width: f32) -> openvr_sys::EVROverlayError {
    API.with_borrow_mut(|api| {
        api.record(0, Call::Width(handle, width));
        if std::mem::take(&mut api.fail_width) {
            return openvr_sys::EVROverlayError_VROverlayError_InvalidHandle;
        }
        api.width = Some(width);
        openvr_sys::EVROverlayError_VROverlayError_None
    })
}

unsafe extern "C" fn set_relative(
    handle: u64,
    device: u32,
    matrix: *mut openvr_sys::HmdMatrix34_t,
) -> openvr_sys::EVROverlayError {
    let matrix = unsafe { (*matrix).m };
    API.with_borrow_mut(|api| {
        api.record(1, Call::Relative(handle, device, matrix));
        if std::mem::take(&mut api.fail_relative) {
            return openvr_sys::EVROverlayError_VROverlayError_InvalidHandle;
        }
        api.relative = Some(matrix);
        openvr_sys::EVROverlayError_VROverlayError_None
    })
}

unsafe extern "C" fn tracking_origin() -> openvr_sys::ETrackingUniverseOrigin {
    API.with_borrow_mut(|api| api.record(2, Call::Origin));
    openvr_sys::ETrackingUniverseOrigin_TrackingUniverseStanding
}

unsafe extern "C" fn get_pose(
    origin: openvr_sys::ETrackingUniverseOrigin,
    _prediction: f32,
    poses: *mut openvr_sys::TrackedDevicePose_t,
    count: u32,
) {
    API.with_borrow_mut(|api| {
        api.record(3, Call::Pose(origin));
        if count > 0 {
            unsafe {
                *poses = openvr_sys::TrackedDevicePose_t {
                    mDeviceToAbsoluteTracking: openvr_sys::HmdMatrix34_t {
                        m: [
                            [1.0, 0.0, 0.0, api.pose_x],
                            [0.0, 1.0, 0.0, 5.0],
                            [0.0, 0.0, 1.0, 6.0],
                        ],
                    },
                    bDeviceIsConnected: true,
                    bPoseIsValid: api.pose_valid,
                    ..Default::default()
                };
            }
        }
    });
}

unsafe extern "C" fn set_absolute(
    handle: u64,
    origin: openvr_sys::ETrackingUniverseOrigin,
    matrix: *mut openvr_sys::HmdMatrix34_t,
) -> openvr_sys::EVROverlayError {
    let matrix = unsafe { (*matrix).m };
    API.with_borrow_mut(|api| {
        api.record(4, Call::Absolute(handle, origin, matrix));
        api.absolute = Some(matrix);
    });
    openvr_sys::EVROverlayError_VROverlayError_None
}

unsafe extern "C" fn set_pid(_handle: u64, _pid: u32) -> openvr_sys::EVROverlayError {
    openvr_sys::EVROverlayError_VROverlayError_None
}

unsafe extern "C" fn set_flag(
    _handle: u64,
    _flag: openvr_sys::VROverlayFlags,
    _enabled: bool,
) -> openvr_sys::EVROverlayError {
    openvr_sys::EVROverlayError_VROverlayError_None
}

struct ControlledOwner {
    owner: WindowsOpenVrOverlay,
    _overlay: Box<openvr_sys::VR_IVROverlay_FnTable>,
    _system: Box<openvr_sys::VR_IVRSystem_FnTable>,
    _compositor: Box<openvr_sys::VR_IVRCompositor_FnTable>,
}

impl ControlledOwner {
    fn new(handle: u64) -> Self {
        let mut overlay: Box<openvr_sys::VR_IVROverlay_FnTable> =
            Box::new(unsafe { std::mem::zeroed() });
        overlay.SetOverlayWidthInMeters = Some(set_width);
        overlay.SetOverlayTransformTrackedDeviceRelative = Some(set_relative);
        overlay.SetOverlayTransformAbsolute = Some(set_absolute);
        overlay.SetOverlayRenderingPid = Some(set_pid);
        overlay.SetOverlayFlag = Some(set_flag);
        let mut system: Box<openvr_sys::VR_IVRSystem_FnTable> =
            Box::new(unsafe { std::mem::zeroed() });
        system.GetDeviceToAbsoluteTrackingPose = Some(get_pose);
        let mut compositor: Box<openvr_sys::VR_IVRCompositor_FnTable> =
            Box::new(unsafe { std::mem::zeroed() });
        compositor.GetTrackingSpace = Some(tracking_origin);
        let owner = WindowsOpenVrOverlay {
            overlay_api: &mut *overlay,
            system_api: &mut *system,
            compositor_api: Some(&mut *compositor),
            overlay_handle: handle,
            placement_policy: OverlayPlacementPolicy::default(),
            applied_placement_policy: None,
            tracked_presentation: None,
            card_presentation: None,
            submitted_frame_texture: RefCell::default(),
            visible: false,
            output_adapter: OpenVrOutputAdapter {
                identity: AdapterIdentity::Unavailable,
                requested_identity: AdapterIdentity::Unavailable,
                adapter: None,
            },
            _session: Rc::new(WindowsOpenVrSession {
                overlay_api: &mut *overlay,
                system_api: &mut *system,
                compositor_api: Some(&mut *compositor),
                output_adapter: OpenVrOutputAdapter {
                    identity: AdapterIdentity::Unavailable,
                    requested_identity: AdapterIdentity::Unavailable,
                    adapter: None,
                },
                hand_references: RefCell::new(PhotoHandReferences::default()),
                _runtime: OpenVrRuntimeLease { shutdown: || {} },
            }),
        };
        Self {
            owner,
            _overlay: overlay,
            _system: system,
            _compositor: compositor,
        }
    }
}

fn reset() {
    API.set(ControlledApi::default());
}

fn counts() -> [usize; 5] {
    API.with_borrow(|api| api.counts)
}

fn relative(calibration: &OverlayCalibration) -> [[f32; 4]; 3] {
    [
        [1.0, 0.0, 0.0, calibration.offset_x],
        [0.0, 1.0, 0.0, calibration.offset_y],
        [0.0, 0.0, 1.0, -calibration.distance.max(0.1)],
    ]
}

#[test]
fn placement_owner_skips_only_successful_effective_settings() {
    reset();
    let mut fixture = ControlledOwner::new(71);
    fixture.owner.configure_overlay().unwrap();
    let mut calibration = OverlayCalibration::default();
    fixture.owner.apply_calibration(&calibration).unwrap();
    calibration.background_alpha = 0.75;
    fixture.owner.apply_calibration(&calibration).unwrap();
    assert_eq!(counts(), [1, 1, 0, 0, 0]);

    for change in 0..4 {
        match change {
            0 => calibration.text_scale = 1.5,
            1 => calibration.offset_x = 0.25,
            2 => calibration.offset_y = -0.5,
            _ => calibration.distance = 1.5,
        }
        fixture.owner.apply_calibration(&calibration).unwrap();
        fixture.owner.apply_calibration(&calibration).unwrap();
        API.with_borrow(|api| {
            assert_eq!(
                api.width,
                Some(DEFAULT_OVERLAY_WIDTH_METERS * calibration.text_scale)
            );
            assert_eq!(api.relative, Some(relative(&calibration)));
        });
    }
    assert_eq!(counts(), [5, 5, 0, 0, 0]);
    API.with_borrow(|api| {
        for pair in api.calls.chunks_exact(2) {
            assert!(matches!(pair[0], Call::Width(71, _)));
            assert!(matches!(pair[1], Call::Relative(71, 0, _)));
        }
    });

    calibration.anchor = "unsupported".to_string();
    assert!(matches!(
        fixture.owner.apply_calibration(&calibration),
        Err(OpenVrError::Calibration(_))
    ));
    assert_eq!(counts(), [5, 5, 0, 0, 0]);
}

#[test]
fn placement_owner_retries_width_and_partial_transform_failures() {
    for fail_width in [true, false] {
        reset();
        let mut fixture = ControlledOwner::new(72);
        let calibration = OverlayCalibration::default();
        API.with_borrow_mut(|api| {
            api.fail_width = fail_width;
            api.fail_relative = !fail_width;
        });
        let error = fixture.owner.apply_calibration(&calibration).unwrap_err();
        let failure = error.native_failure();
        assert_eq!(failure.native_stage, "calibration");
        assert_eq!(failure.native_code, Some(openvr_sys::EVROverlayError_VROverlayError_InvalidHandle as i32));
        assert_eq!(counts(), [1, usize::from(!fail_width), 0, 0, 0]);
        fixture.owner.apply_calibration(&calibration).unwrap();
        fixture.owner.apply_calibration(&calibration).unwrap();
        assert_eq!(counts(), [2, 1 + usize::from(!fail_width), 0, 0, 0]);
        API.with_borrow(|api| {
            assert_eq!(api.width, Some(DEFAULT_OVERLAY_WIDTH_METERS));
            assert_eq!(api.relative, Some(relative(&calibration)));
        });
    }
}

#[test]
fn placement_owner_restores_earlier_policy_after_partial_failure() {
    reset();
    let mut fixture = ControlledOwner::new(73);
    let original = OverlayCalibration::default();
    let changed = OverlayCalibration {
        text_scale: 1.5,
        offset_x: 0.25,
        ..OverlayCalibration::default()
    };
    fixture.owner.apply_calibration(&original).unwrap();
    API.with_borrow_mut(|api| api.fail_relative = true);
    assert!(fixture.owner.apply_calibration(&changed).is_err());
    API.with_borrow(|api| {
        assert_eq!(api.width, Some(DEFAULT_OVERLAY_WIDTH_METERS * 1.5));
        assert_eq!(api.relative, Some(relative(&original)));
    });
    fixture.owner.apply_calibration(&original).unwrap();
    fixture.owner.apply_calibration(&original).unwrap();
    assert_eq!(counts(), [3, 3, 0, 0, 0]);
    API.with_borrow(|api| {
        assert_eq!(api.width, Some(DEFAULT_OVERLAY_WIDTH_METERS));
        assert_eq!(api.relative, Some(relative(&original)));
    });
}

#[test]
fn placement_owner_recreation_always_applies_even_for_reused_handle() {
    reset();
    for handle in [74, 75, 75] {
        let mut fixture = ControlledOwner::new(handle);
        fixture.owner.configure_overlay().unwrap();
        fixture
            .owner
            .apply_calibration(&OverlayCalibration::default())
            .unwrap();
    }
    assert_eq!(counts(), [3, 3, 0, 0, 0]);
    API.with_borrow(|api| {
        let handles: Vec<_> = api
            .calls
            .iter()
            .filter_map(|call| match call {
                Call::Width(handle, _) => Some(*handle),
                _ => None,
            })
            .collect();
        assert_eq!(handles, [74, 75, 75]);
    });
}

#[test]
fn placement_owner_keeps_explicit_reanchor_and_pose_recovery_independent() {
    reset();
    let mut fixture = ControlledOwner::new(76);
    let head = OverlayCalibration::default();
    let spatial = OverlayCalibration {
        anchor: "spatial_locked".to_string(),
        offset_x: 0.25,
        offset_y: -0.5,
        distance: 1.5,
        ..OverlayCalibration::default()
    };
    fixture.owner.apply_calibration(&head).unwrap();
    fixture.owner.apply_calibration(&spatial).unwrap();
    fixture.owner.apply_calibration(&spatial).unwrap();
    API.with_borrow_mut(|api| api.pose_valid = false);
    assert_eq!(
        fixture.owner.reanchor_spatial_locked().unwrap(),
        SpatialReanchorOutcome::PoseUnavailable
    );
    assert_eq!(counts(), [2, 1, 1, 1, 0]);
    API.with_borrow_mut(|api| api.pose_valid = true);
    fixture.owner.apply_calibration(&spatial).unwrap();
    assert_eq!(
        fixture.owner.reanchor_spatial_locked().unwrap(),
        SpatialReanchorOutcome::Applied
    );
    API.with_borrow(|api| {
        assert_eq!(
            api.absolute,
            Some([
                [1.0, 0.0, 0.0, 4.25],
                [0.0, 1.0, 0.0, 4.5],
                [0.0, 0.0, 1.0, 4.5],
            ])
        );
    });
    API.with_borrow_mut(|api| api.pose_x = 8.0);
    assert_eq!(
        fixture.owner.reanchor_spatial_locked().unwrap(),
        SpatialReanchorOutcome::Applied
    );
    API.with_borrow(|api| assert_eq!(api.absolute.unwrap()[0][3], 8.25));
    assert_eq!(counts(), [2, 1, 3, 3, 2]);
    fixture.owner.apply_calibration(&head).unwrap();
    assert_eq!(counts(), [3, 2, 3, 3, 2]);
    API.with_borrow(|api| assert_eq!(api.relative, Some(relative(&head))));
}

#[test]
fn caption_aspect_verifies_wide_or_restores_square_without_moving_the_panel() {
    use std::cell::Cell;
    thread_local! {
        static ACTUAL: Cell<f32> = const { Cell::new(1.) };
    }
    unsafe extern "C" fn set(handle: u64, aspect: f32) -> openvr_sys::EVROverlayError {
        ACTUAL.set(match handle {
            1 => aspect,
            2 => 1.,
            3 if aspect == 1. => 1.,
            _ => 0.75,
        });
        openvr_sys::EVROverlayError_VROverlayError_None
    }
    unsafe extern "C" fn get(_: u64, aspect: *mut f32) -> openvr_sys::EVROverlayError {
        unsafe { *aspect = ACTUAL.get() };
        openvr_sys::EVROverlayError_VROverlayError_None
    }
    reset();
    for handle in 1..=4 {
        ACTUAL.set(1.);
        let mut fixture = ControlledOwner::new(handle);
        fixture._overlay.SetOverlayTexelAspect = Some(set);
        assert!(!fixture.owner.configure_caption_aspect(0.5).unwrap());
        assert_eq!(ACTUAL.get(), 1.);
        fixture._overlay.GetOverlayTexelAspect = Some(get);
        let result = fixture.owner.configure_caption_aspect(0.5);
        if handle == 4 {
            assert!(matches!(result, Err(OpenVrError::Calibration(_))));
        } else {
            assert_eq!(result.unwrap(), handle == 1);
            assert_eq!(ACTUAL.get(), if handle == 1 { 0.5 } else { 1. });
        }
    }
    assert_eq!(counts(), [0; 5]);
}

#[tokio::test]
async fn basic_scroll_submits_compact_images_and_retains_only_successful_replacements() {
    use crate::basic_scroll::{Geometry, WIDTH};
    use crate::{
        CaptionBlock, CaptionLayoutPolicy, CaptionPresentation, CaptionRenderer,
        ReadinessCancellation, ReadinessOutcome,
    };
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D11::D3D11_TEXTURE2D_DESC;

    thread_local! {
        static PUBLISHED: RefCell<Option<(u64, usize)>> = const { RefCell::new(None) };
    }
    unsafe extern "C" fn publish(
        handle: u64,
        texture: *mut openvr_sys::Texture_t,
    ) -> openvr_sys::EVROverlayError {
        let texture = unsafe { &*texture };
        if texture.eType != openvr_sys::ETextureType_TextureType_DirectX {
            return openvr_sys::EVROverlayError_VROverlayError_InvalidTexture;
        }
        PUBLISHED.set(Some((handle, texture.handle as usize)));
        openvr_sys::EVROverlayError_VROverlayError_None
    }
    unsafe extern "C" fn reject(
        _: u64,
        _: *mut openvr_sys::Texture_t,
    ) -> openvr_sys::EVROverlayError {
        openvr_sys::EVROverlayError_VROverlayError_InvalidTexture
    }
    unsafe extern "C" fn destroy(_: u64) -> openvr_sys::EVROverlayError {
        openvr_sys::EVROverlayError_VROverlayError_None
    }

    reset();
    PUBLISHED.set(None);
    let mut fixture = ControlledOwner::new(77);
    fixture._overlay.DestroyOverlay = Some(destroy);
    fixture.owner.configure_overlay().unwrap();
    let renderer = CaptionRenderer::new_for_scroll_view(None, Geometry::new(1.0)).unwrap();
    for (scale, shift, clear) in [(1.0, 0.0, false), (1.2, -20.5, false), (1.2, 0.0, true)] {
        let g = Geometry::new(scale);
        fixture.owner.apply_calibration(&OverlayCalibration {
            text_scale: scale,
            ..Default::default()
        }).unwrap();
        let presentation = CaptionPresentation {
            text_scale: scale,
            speaker_divider: true,
            ..Default::default()
        };
        let (baseline_width, baseline_height) =
            CaptionLayoutPolicy::default().surface_size_for_presentation(&presentation);
        renderer.set_presentation(presentation);
        let mut turns = if clear { vec![] } else {
            vec![CaptionBlock::new("first", "First"), CaptionBlock::new("next", "Next")]
        };
        g.place(&mut turns);
        let source = renderer.prepare_scroll_source(turns, g).unwrap();
        let frame = renderer.compose_scroll_pose(&source, shift).unwrap();
        assert_eq!(frame.layout().speaker_divider.is_some(), !clear);
        assert_eq!(frame.is_fully_transparent(), clear);
        assert_eq!(
            renderer.prepare_frame_for_submission(&ReadinessCancellation::default()).await,
            ReadinessOutcome::Ready
        );

        let texture = frame.d3d11_texture().unwrap();
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { texture.GetDesc(&mut desc) };
        assert_eq!((desc.Width, desc.Height), (WIDTH / 2, g.height / 2));
        let composed = frame.composed_texture().unwrap();
        let mut panel = D3D11_TEXTURE2D_DESC::default();
        unsafe { composed.GetDesc(&mut panel) };
        assert_eq!((panel.Width, panel.Height), (WIDTH, g.height));
        assert_ne!(composed, texture);
        let width_m = API.with_borrow(|api| api.width.unwrap());
        let height_m = width_m * desc.Height as f32 / desc.Width as f32;
        let baseline_height_m =
            DEFAULT_OVERLAY_WIDTH_METERS * scale * baseline_height as f32 / baseline_width as f32;
        assert!((height_m - baseline_height_m).abs() <= width_m / desc.Width as f32);

        if let Some(old) = PUBLISHED.with_borrow(|published| *published) {
            fixture._overlay.SetOverlayTexture = Some(reject);
            assert!(fixture.owner.submit_frame(&frame).is_err());
            let held = fixture.owner.submitted_frame_texture.borrow();
            assert_eq!(held.as_ref().unwrap().as_raw() as usize, old.1);
            assert_ne!(old.1, texture.as_raw() as usize);
        }
        fixture._overlay.SetOverlayTexture = Some(publish);
        fixture.owner.submit_frame(&frame).unwrap();
        renderer.commit_scroll_frame(&frame);
        assert_eq!(PUBLISHED.with_borrow(|p| *p), Some((77, texture.as_raw() as usize)));
        if !clear {
            assert!(fixture.owner.set_overlay_visible(true).is_err());
            assert_eq!(fixture.owner.submitted_frame_texture.borrow().as_ref(), Some(texture));
            PUBLISHED.set(None);
            fixture.owner.submit_frame(&frame).unwrap();
            assert_eq!(PUBLISHED.with_borrow(|p| *p), Some((77, texture.as_raw() as usize)));
        }
        fixture.owner.set_overlay_visible(false).unwrap();
        assert_eq!(fixture.owner.submitted_frame_texture.borrow().as_ref(), Some(texture));
    }
    fixture.owner.release_resources().unwrap();
    assert!(fixture.owner.submitted_frame_texture.borrow().is_none());
}

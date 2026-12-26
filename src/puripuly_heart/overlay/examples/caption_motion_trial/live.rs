use super::{graphics::Gpu, model::WIDTH, Result};
use puripuly_heart_overlay::{
    basic_scroll::CaptionOutput,
    openvr::{OpenVrSession, OverlayTextureGeometry},
    OpenVrOverlay, OverlayCalibration, OverlayFrameSubmitter,
};
use serde_json::{json, Value};
use windows::{
    core::PWSTR,
    Win32::{
        Foundation::CloseHandle,
        System::{ProcessStatus::K32EnumProcesses, Threading::*},
    },
};

fn guard_running_runtime() -> Result<()> {
    let prohibit_children = 1u32;
    unsafe {
        SetProcessMitigationPolicy(
            ProcessChildProcessPolicy,
            (&prohibit_children as *const u32).cast(),
            4,
        )?;
    }
    let mut ids = vec![0u32; 2048];
    let mut used = 0;
    loop {
        let capacity = (ids.len() * 4) as u32;
        unsafe { K32EnumProcesses(ids.as_mut_ptr(), capacity, &mut used).ok()? };
        if used < capacity {
            break;
        }
        ids.resize(ids.len() * 2, 0);
    }
    let mut server = false;
    let mut compositor = false;
    let mut name = vec![0; 32768];
    for &id in &ids[..used as usize / 4] {
        let Ok(process) = (unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, id) })
        else {
            continue;
        };
        let mut n = name.len() as u32;
        let found = unsafe {
            QueryFullProcessImageNameW(
                process,
                PROCESS_NAME_WIN32,
                PWSTR(name.as_mut_ptr()),
                &mut n,
            )
        };
        unsafe { CloseHandle(process)? };
        if found.is_ok() {
            let file = name[..n as usize]
                .rsplit(|&c| c == 92 || c == 47)
                .next()
                .unwrap_or_default();
            let eq = |s: &str| {
                file.iter().copied().eq(s.encode_utf16())
                    || String::from_utf16_lossy(file).eq_ignore_ascii_case(s)
            };
            server |= eq("vrserver.exe");
            compositor |= eq("vrcompositor.exe");
            if server && compositor {
                return Ok(());
            }
        }
    }
    Err(format!("already-running SteamVR required (vrserver={server}, vrcompositor={compositor}); OpenVR not initialized").into())
}

fn matches_viewport(
    actual: &OverlayTextureGeometry,
    output: CaptionOutput,
    rows: u32,
    width_meters: f32,
) -> bool {
    actual.size == output.size(rows)
        && actual.texel_aspect == output.texel_aspect()
        && actual.bounds == [0., 0., 1., 1.]
        && (actual.width_meters - width_meters).abs() < 0.01
}

pub struct Live {
    pub text: OpenVrOverlay,
    pub hz: f32,
    calibration: OverlayCalibration,
    pub metadata: Value,
}
impl Live {
    pub fn new(scale: f32, output: CaptionOutput) -> Result<Self> {
        guard_running_runtime()?;
        let session = OpenVrSession::new()?;
        let key = format!("trial.{}", std::process::id());
        let mut text = OpenVrOverlay::in_session(&session, &key)?;
        let calibration = OverlayCalibration {
            text_scale: scale,
            offset_y: -0.45,
            ..Default::default()
        };
        if output.texel_aspect() == 1. {
            text.apply_calibration(&calibration)?;
        } else {
            text.set_card_presentation(
                Some(openvr_sys::k_unTrackedDeviceIndex_Hmd),
                [
                    [1., 0., 0., calibration.offset_x],
                    [0., 1., 0., calibration.offset_y],
                    [0., 0., 1., -calibration.distance],
                ],
                1.0667 * scale,
                1.,
                output.texel_aspect(),
                [0., 0., 1., 1.],
            )?;
        }
        let hz = text
            .display_refresh_rate_hz()
            .filter(|hz| (20.0..=360.0).contains(hz))
            .ok_or("HMD refresh rate unavailable")?;
        let metadata = json!({"steamvr_version":text.steamvr_version(),"refresh_hz":hz,"scene_app":format!("{:?}",text.steamvr_scene_app()),"geometry":[],"readbacks":0,"display_acknowledged":false});
        Ok(Self {
            text,
            hz,
            calibration,
            metadata,
        })
    }
    pub fn check_geometry(&mut self, g: &Gpu) -> Result<()> {
        let width = 1.0667 * self.calibration.text_scale;
        let height = width * g.geometry.height as f32 / WIDTH as f32;
        let actual = self.text.texture_geometry()?;
        let valid = matches_viewport(&actual, g.output, g.geometry.height, width);
        self.metadata["geometry"].as_array_mut().unwrap().push(json!({
            "texture_size": actual.size,
            "bounds": actual.bounds,
            "texel_aspect": actual.texel_aspect,
            "width_m": actual.width_meters,
            "expected_m": [width, height],
             "derived_height_m": valid.then(|| actual.width_meters * actual.size[1] as f32 / (actual.size[0] as f32 * actual.texel_aspect)),
        }));
        if !valid {
            return Err("OpenVR texture or calibrated viewport geometry changed".into());
        }
        Ok(())
    }
    pub fn cleanup(&mut self) -> Result<()> {
        let hide = self.text.set_overlay_visible(false);
        let release = self.text.release_resources();
        hide?;
        release?;
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn full_viewport_rejects_wrong_resource_even_with_matching_aspect() {
    let mut actual = OverlayTextureGeometry {
        size: [1536, 396],
        width_meters: 1.0667,
        texel_aspect: 1.,
        bounds: [0., 0., 1., 1.],
    };
    use CaptionOutput::*;
    assert!(matches_viewport(&actual, Half, 792, 1.0667));
    assert!(!matches_viewport(&actual, Half, 930, 1.28004));
    assert!(!matches_viewport(&actual, Half, 792, 1.28004));
    actual.size = [3072, 792];
    assert!(!matches_viewport(&actual, Half, 792, 1.0667));
    assert!(!matches_viewport(&actual, WideMax, 792, 1.0667));
    actual.size = [1536, 465];
    actual.width_meters = 1.28004;
    assert!(matches_viewport(&actual, Half, 930, 1.28004));
    actual.texel_aspect = 2.;
    assert!(!matches_viewport(&actual, Half, 930, 1.28004));
    actual.texel_aspect = 1.;
    actual.bounds[3] = 512. / 930.;
    assert!(!matches_viewport(&actual, Half, 930, 1.28004));
    actual.bounds[3] = 1.;
    actual.size = [3072, 465];
    assert!(!matches_viewport(&actual, WideMax, 930, 1.28004));
    actual.texel_aspect = 0.5;
    assert!(matches_viewport(&actual, WideMax, 930, 1.28004));
}

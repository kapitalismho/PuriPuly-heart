use super::{graphics::Gpu, model::WIDTH, Result};
use puripuly_heart_overlay::{
    openvr::OpenVrSession, OpenVrOverlay, OverlayCalibration, OverlayFrameSubmitter,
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

pub struct Live {
    pub text: OpenVrOverlay,
    last_bounds: Option<[f32; 4]>,
    pub hz: f32,
    scale: f32,
    pub metadata: Value,
}
impl Live {
    pub fn new(scale: f32) -> Result<Self> {
        guard_running_runtime()?;
        let session = OpenVrSession::new()?;
        let key = format!("trial.{}", std::process::id());
        let mut text = OpenVrOverlay::in_session(&session, &key)?;
        let calibration = OverlayCalibration {
            text_scale: scale,
            offset_y: -0.45,
            ..Default::default()
        };
        text.apply_calibration(&calibration)?;
        let hz = text
            .display_refresh_rate_hz()
            .filter(|hz| (20.0..=360.0).contains(hz))
            .ok_or("HMD refresh rate unavailable")?;
        let metadata = json!({"steamvr_version":text.steamvr_version(),"refresh_hz":hz,"scene_app":format!("{:?}",text.steamvr_scene_app()),"geometry":[],"readbacks":0,"display_acknowledged":false});
        Ok(Self {
            text,
            last_bounds: None,
            hz,
            scale,
            metadata,
        })
    }
    pub fn submit(&mut self, g: &mut Gpu, show: bool, row: f64) -> Result<()> {
        self.text.submit_frame(&g.frame)?;
        g.counts.openvr_submits += 1;
        g.renderer.flush_submitted_frame();
        if g.scroll {
            self.bounds(g, row)?;
        }
        self.text.set_overlay_visible(show)?;
        Ok(())
    }
    pub fn bounds(&mut self, g: &mut Gpu, row: f64) -> Result<()> {
        let uv = g.geometry.uv(row);
        self.text.request_scroll_bounds(g.geometry, row)?;
        if self.last_bounds != Some(uv) {
            g.counts.openvr_bounds_calls += 1;
            self.last_bounds = Some(uv);
        }
        Ok(())
    }
    pub fn check_geometry(&mut self, g: &Gpu, row: f64) -> Result<()> {
        let width = 1.0667 * self.scale;
        let height = width * g.geometry.height as f32 / WIDTH as f32;
        let points = [[0., 0.], [1., 0.], [0., 1.], [1., 1.]]
            .map(|p| self.text.tracking_point(p))
            .into_iter()
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let edge = |i: usize| {
            points[0]
                .iter()
                .zip(points[i])
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                .sqrt()
        };
        self.metadata["geometry"].as_array_mut().unwrap().push(json!({"crop_y":row,"runtime_corners_m":points,"width_m":edge(1),"height_m":edge(2),"expected_m":[width,height]}));
        if !((edge(1) - width).abs() < 0.01 && (edge(2) - height).abs() < 0.006) {
            return Err("calibrated viewport world geometry changed".into());
        }
        Ok(())
    }
    pub fn cleanup(&mut self) -> Result<()> {
        let mut errors = Vec::new();
        for overlay in std::iter::once(&mut self.text) {
            if let Err(e) = overlay.set_overlay_visible(false) {
                errors.push(e.to_string());
            }
            if let Err(e) = overlay.release_resources() {
                errors.push(e.to_string());
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors.join("; ").into())
        }
    }
}

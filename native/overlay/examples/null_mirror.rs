#[cfg(not(windows))]
fn main() -> Result<(), &'static str> {
    Err("The SteamVR mirror probe requires Windows")
}

#[cfg(windows)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    probe::run()
}

#[cfg(windows)]
mod probe {
    use std::{
        env,
        ffi::{c_void, CStr, CString},
        io::{self, BufRead, Write},
        ptr, slice, thread,
        time::Duration,
    };

    use openvr_sys as vr;
    use puripuly_heart_overlay::{
        openvr::{OpenVrSession, OverlayTextureSubmitter},
        AdapterIdentity, OpenVrOverlay, OverlayFrameSubmitter,
    };
    use serde_json::json;
    use windows::{
        core::Interface,
        Win32::{
            Foundation::{HMODULE, LUID},
            Graphics::{
                Direct3D::*,
                Direct3D11::*,
                Dxgi::{Common::*, *},
            },
        },
    };

    type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

    unsafe fn table<'a, T>(_: &'a OpenVrSession, version: &[u8]) -> Result<&'a T> {
        let version = CStr::from_bytes_with_nul(version)?.to_str()?;
        let name = CString::new(format!("FnTable:{version}"))?;
        let mut error = vr::EVRInitError_VRInitError_None;
        let raw = vr::VR_GetGenericInterface(name.as_ptr(), &mut error);
        if error != vr::EVRInitError_VRInitError_None || raw == 0 {
            return Err(format!("OpenVR {version}: {error}").into());
        }
        Ok(&*(raw as *const T))
    }

    fn check_headset(session: &OpenVrSession, expected: &str) -> Result<()> {
        let system = unsafe { table::<vr::VR_IVRSystem_FnTable>(session, vr::IVRSystem_Version)? };
        let get = system
            .GetStringTrackedDeviceProperty
            .ok_or("no HMD properties")?;
        for (key, value) in [
            (
                vr::ETrackedDeviceProperty_Prop_TrackingSystemName_String,
                "null",
            ),
            (vr::ETrackedDeviceProperty_Prop_ModelNumber_String, expected),
        ] {
            let mut bytes = [0u8; vr::k_unMaxPropertyStringSize as usize];
            let mut error = vr::ETrackedPropertyError_TrackedProp_Success;
            let n = unsafe {
                get(
                    vr::k_unTrackedDeviceIndex_Hmd,
                    key,
                    bytes.as_mut_ptr().cast(),
                    bytes.len() as u32,
                    &mut error,
                )
            };
            if error != vr::ETrackedPropertyError_TrackedProp_Success
                || CStr::from_bytes_with_nul(
                    bytes.get(..n as usize).ok_or("invalid HMD property")?,
                )?
                .to_bytes()
                    != value.as_bytes()
            {
                return Err("not the isolated Null Driver session; refusing capture".into());
            }
        }
        Ok(())
    }

    struct Mirror<'a> {
        api: &'a vr::VR_IVRCompositor_FnTable,
        raw: *mut c_void,
    }

    impl Drop for Mirror<'_> {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    self.api.ReleaseMirrorTextureD3D11.unwrap()(self.raw);
                }
            }
        }
    }

    impl<'a> Mirror<'a> {
        fn open(api: &'a vr::VR_IVRCompositor_FnTable, gpu: &Gpu, eye: vr::EVREye) -> Result<Self> {
            api.ReleaseMirrorTextureD3D11.ok_or("no mirror release")?;
            let get = api.GetMirrorTextureD3D11.ok_or("no mirror capture")?;
            let mut view = Self {
                api,
                raw: ptr::null_mut(),
            };
            let code = unsafe { get(eye, gpu.device.as_raw(), &mut view.raw) };
            if code != vr::EVRCompositorError_VRCompositorError_None || view.raw.is_null() {
                return Err(format!("mirror {eye}: {code}").into());
            }
            Ok(view)
        }

        fn texture(&self) -> Result<ID3D11Texture2D> {
            let view = unsafe { ID3D11ShaderResourceView::from_raw_borrowed(&self.raw) }
                .ok_or("no mirror view")?;
            let mut desc = D3D11_SHADER_RESOURCE_VIEW_DESC::default();
            unsafe { view.GetDesc(&mut desc) };
            if desc.ViewDimension != D3D_SRV_DIMENSION_TEXTURE2D
                || unsafe { desc.Anonymous.Texture2D.MostDetailedMip } != 0
            {
                return Err("expected a mip-zero Texture2D mirror".into());
            }
            Ok(unsafe { view.GetResource()? }.cast()?)
        }
    }

    struct Gpu {
        device: ID3D11Device,
        ctx: ID3D11DeviceContext,
    }

    impl Gpu {
        fn new(adapter: Option<IDXGIAdapter>) -> Result<Self> {
            let driver = if adapter.is_some() {
                D3D_DRIVER_TYPE_UNKNOWN
            } else {
                D3D_DRIVER_TYPE_HARDWARE
            };
            let (mut device, mut ctx) = (None, None);
            unsafe {
                D3D11CreateDevice(
                    adapter.as_ref(),
                    driver,
                    HMODULE::default(),
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    None,
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    None,
                    Some(&mut ctx),
                )?;
            }
            Ok(Self {
                device: device.ok_or("no D3D11 device")?,
                ctx: ctx.ok_or("no D3D11 context")?,
            })
        }

        fn marker(&self, reverse: bool) -> Result<ID3D11Texture2D> {
            let colors = [
                [0u8, 0, 255, 255],
                [0, 255, 0, 255],
                [255, 0, 0, 255],
                [0, 255, 255, 255],
            ];
            let mut pixels = [[0u8; 4]; 64 * 64];
            for (i, pixel) in pixels.iter_mut().enumerate() {
                let (x, y) = (i % 64, i / 64);
                let q = 2 * usize::from(y >= 32) + usize::from(x >= 32);
                *pixel = if !(4..60).contains(&x) || !(4..60).contains(&y) {
                    [255; 4]
                } else if reverse && ((30..34).contains(&x) || (30..34).contains(&y)) {
                    [0, 0, 0, 255]
                } else {
                    colors[if reverse { 3 - q } else { q }]
                };
            }
            let desc = D3D11_TEXTURE2D_DESC {
                Width: 64,
                Height: 64,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                ..Default::default()
            };
            let data = D3D11_SUBRESOURCE_DATA {
                pSysMem: pixels.as_ptr().cast(),
                SysMemPitch: 256,
                SysMemSlicePitch: 0,
            };
            let mut texture = None;
            unsafe {
                self.device
                    .CreateTexture2D(&desc, Some(&data), Some(&mut texture))?;
            }
            texture.ok_or_else(|| "no marker texture".into())
        }
    }

    struct Eye {
        source: ID3D11Texture2D,
        staging: ID3D11Texture2D,
        bgra: bool,
        image: image::RgbImage,
    }

    impl Eye {
        fn new(gpu: &Gpu, source: ID3D11Texture2D) -> Result<Self> {
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            unsafe { source.GetDesc(&mut desc) };
            let bgra = match desc.Format {
                DXGI_FORMAT_B8G8R8A8_TYPELESS
                | DXGI_FORMAT_B8G8R8A8_UNORM
                | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => true,
                DXGI_FORMAT_R8G8B8A8_TYPELESS
                | DXGI_FORMAT_R8G8B8A8_UNORM
                | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => false,
                other => return Err(format!("unsupported mirror format {other:?}").into()),
            };
            if desc.ArraySize != 1 || desc.SampleDesc.Count != 1 {
                return Err("unsupported array or multisampled mirror".into());
            }
            let stage = D3D11_TEXTURE2D_DESC {
                MipLevels: 1,
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                MiscFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                ..desc
            };
            let mut staging = None;
            unsafe {
                gpu.device
                    .CreateTexture2D(&stage, None, Some(&mut staging))?;
            }
            Ok(Self {
                source,
                staging: staging.ok_or("no staging texture")?,
                bgra,
                image: image::RgbImage::new(desc.Width, desc.Height),
            })
        }

        fn read(&mut self, gpu: &Gpu) -> Result<()> {
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            let row = self.image.width() as usize * 4;
            unsafe {
                gpu.ctx
                    .Map(&self.staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
                if mapped.pData.is_null() || (mapped.RowPitch as usize) < row {
                    gpu.ctx.Unmap(&self.staging, 0);
                    return Err("invalid mirror mapping".into());
                }
                for (y, pixels) in self.image.rows_mut().enumerate() {
                    let ptr = mapped.pData.cast::<u8>().add(y * mapped.RowPitch as usize);
                    for (dst, src) in pixels.zip(slice::from_raw_parts(ptr, row).chunks_exact(4)) {
                        dst.0 = if self.bgra {
                            [src[2], src[1], src[0]]
                        } else {
                            [src[0], src[1], src[2]]
                        };
                    }
                }
                gpu.ctx.Unmap(&self.staging, 0);
            }
            Ok(())
        }
    }

    fn capture(gpu: &Gpu, eyes: &mut [Eye; 2], tag: &str) -> Result<()> {
        for eye in eyes.iter() {
            unsafe {
                gpu.ctx
                    .CopySubresourceRegion(&eye.staging, 0, 0, 0, 0, &eye.source, 0, None)
            };
        }
        for (name, eye) in ["left", "right"].into_iter().zip(eyes) {
            eye.read(gpu)?;
            eye.image.save(format!("{tag}-{name}.png"))?;
        }
        Ok(())
    }

    fn emit(value: serde_json::Value) -> Result<()> {
        println!("mirror:{value}");
        Ok(io::stdout().flush()?)
    }

    pub fn run() -> Result<()> {
        let mut commands = io::stdin().lock().lines();
        let start = commands.next().ok_or("use scripts.steamvr_null")??;
        if start == "check" {
            let gpu = Gpu::new(None)?;
            let mut eyes = [
                Eye::new(&gpu, gpu.marker(false)?)?,
                Eye::new(&gpu, gpu.marker(true)?)?,
            ];
            capture(&gpu, &mut eyes, "check")?;
            return emit(json!({"event":"check"}));
        }
        let model = start.strip_prefix("start ").ok_or("expected start")?;
        if !model.starts_with("PuriNull-")
            || [
                "VR_OVERRIDE",
                "VR_PATHREG_OVERRIDE",
                "VR_CONFIG_PATH",
                "VR_LOG_PATH",
            ]
            .iter()
            .any(|key| env::var_os(key).is_none())
        {
            return Err("missing isolated profile".into());
        }
        let session = OpenVrSession::new()?;
        check_headset(&session, model)?;
        let mut overlay = OpenVrOverlay::in_session(&session, model)?;
        emit(
            json!({"event":"initialized", "model":model, "steamvr":overlay.steamvr_version(), "hz":overlay.display_refresh_rate_hz()}),
        )?;
        if commands.next().transpose()?.as_deref() != Some("calibrate") {
            return Err("expected calibration".into());
        }
        let AdapterIdentity::DxgiLuid { high, low } = overlay.output_adapter().identity() else {
            return Err("no compositor GPU".into());
        };
        let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory1()? };
        let gpu = Gpu::new(Some(unsafe {
            factory.EnumAdapterByLuid(LUID {
                HighPart: high,
                LowPart: low,
            })?
        }))?;
        let api =
            unsafe { table::<vr::VR_IVRCompositor_FnTable>(&session, vr::IVRCompositor_Version)? };
        let dashboard =
            unsafe { table::<vr::VR_IVROverlay_FnTable>(&session, vr::IVROverlay_Version)? }
                .IsDashboardVisible
                .ok_or("dashboard status unavailable")?;
        let left = Mirror::open(api, &gpu, vr::EVREye_Eye_Left)?;
        let right = Mirror::open(api, &gpu, vr::EVREye_Eye_Right)?;
        let mut eyes = [
            Eye::new(&gpu, left.texture()?)?,
            Eye::new(&gpu, right.texture()?)?,
        ];
        let markers = [gpu.marker(false)?, gpu.marker(true)?];
        let transform = [[1., 0., 0., 0.], [0., 1., 0., -0.45], [0., 0., 1., -1.1]];
        overlay.set_tracked_presentation(vr::k_unTrackedDeviceIndex_Hmd, transform, 0.4, 1.0)?;
        for (tag, marker) in [
            ("before", None),
            ("a", Some(&markers[0])),
            ("b", Some(&markers[1])),
            ("after", None),
        ] {
            if let Some(texture) = marker {
                overlay.set_overlay_texture(texture.as_raw())?;
                unsafe { gpu.ctx.Flush() };
            }
            overlay.set_overlay_visible(marker.is_some())?;
            thread::sleep(Duration::from_secs(1));
            capture(&gpu, &mut eyes, tag)?;
        }
        overlay.release_resources()?;
        emit(
            json!({"event":"ready", "dimensions":eyes.each_ref().map(|e| e.image.dimensions()), "dashboard":unsafe { dashboard() }}),
        )?;
        for command in commands {
            let tag = command?;
            if tag.is_empty() || !tag.bytes().all(|b| b.is_ascii_digit()) {
                return Err("expected a numeric sample id".into());
            }
            let visible = unsafe { dashboard() };
            capture(&gpu, &mut eyes, &tag)?;
            emit(json!({"event":tag, "dashboard":visible}))?;
        }
        Ok(())
    }
}

pub const WIDTH: u32 = 1024;
pub const HEIGHT: u32 = 256;
pub const WIDTH_M: f32 = 0.2;
pub const HEIGHT_M: f32 = WIDTH_M * HEIGHT as f32 / WIDTH as f32;

pub struct Image(pub Vec<u8>);

#[cfg(not(windows))]
pub fn render(_lines: &[String], _locale: &str) -> Result<Image, String> {
    Err("text needs Windows".into())
}

#[cfg(windows)]
pub fn render(lines: &[String], locale: &str) -> Result<Image, String> {
    draw(lines, locale).map_err(|error| error.to_string())
}

#[cfg(windows)]
fn draw(lines: &[String], locale: &str) -> windows::core::Result<Image> {
    use windows::{
        core::{w, HSTRING},
        Win32::{
            Graphics::{
                Direct2D::{Common::*, *},
                DirectWrite::*,
                Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM,
                Imaging::*,
            },
            System::Com::*,
        },
    };
    use windows_numerics::Vector2;

    const FONT_PX: f32 = 52.0;
    const OUTLINE_PX: f32 = 5.0;
    const MARGIN_PX: f32 = 12.0;
    let text: Vec<u16> = lines.join("\n").encode_utf16().collect();
    let (width, height) = (WIDTH as f32, HEIGHT as f32);
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let write: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)?;
        let layout = |size: f32| -> windows::core::Result<IDWriteTextLayout> {
            let format = write.CreateTextFormat(
                w!("Segoe UI"), None, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL, size, &HSTRING::from(locale),
            )?;
            format.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP)?;
            format.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER)?;
            format.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_FAR)?;
            write.CreateTextLayout(&text, &format, width - 2.0 * MARGIN_PX, height - 2.0 * MARGIN_PX)
        };
        let mut lettering = layout(FONT_PX)?;
        let mut metrics = DWRITE_TEXT_METRICS::default();
        lettering.GetMetrics(&mut metrics)?;
        let room = (metrics.layoutWidth / metrics.width).min(metrics.layoutHeight / metrics.height);
        if room < 1.0 {
            lettering = layout(FONT_PX * room)?;
        }
        let imaging: IWICImagingFactory = CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)?;
        let bitmap = imaging.CreateBitmap(WIDTH, HEIGHT, &GUID_WICPixelFormat32bppPBGRA, WICBitmapCacheOnLoad)?;
        let direct: ID2D1Factory = D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)?;
        let target = direct.CreateWicBitmapRenderTarget(&bitmap, &D2D1_RENDER_TARGET_PROPERTIES {
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpiX: 96.0,
            dpiY: 96.0,
            ..Default::default()
        })?;
        let brush = |level: f32| {
            target.CreateSolidColorBrush(&D2D1_COLOR_F { r: level, g: level, b: level, a: 1.0 }, None)
        };
        let (dark, light) = (brush(0.05)?, brush(1.0)?);
        let write_at = |x: f32, y: f32, ink: &ID2D1SolidColorBrush| {
            target.DrawTextLayout(
                Vector2 { X: MARGIN_PX + x, Y: MARGIN_PX + y }, &lettering, ink,
                D2D1_DRAW_TEXT_OPTIONS_NONE,
            );
        };
        target.BeginDraw();
        target.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
        target.Clear(None);
        for step in 0..24 {
            let (sin, cos) = (step as f32 * std::f32::consts::TAU / 24.0).sin_cos();
            write_at(cos * OUTLINE_PX, sin * OUTLINE_PX, &dark);
        }
        write_at(0.0, 0.0, &light);
        target.EndDraw(None, None)?;
        let mut pixels = vec![0; (WIDTH * HEIGHT * 4) as usize];
        bitmap.CopyPixels(std::ptr::null(), WIDTH * 4, &mut pixels)?;
        for pixel in pixels.chunks_exact_mut(4) { pixel.swap(0, 2); }
        Ok(Image(pixels))
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    fn ink(lines: &[&str], locale: &str) -> [usize; 4] {
        let lines: Vec<String> = lines.iter().map(|line| line.to_string()).collect();
        let Image(pixels) = render(&lines, locale).unwrap();
        let mut bounds = [WIDTH as usize, 0, HEIGHT as usize, 0];
        for (i, pixel) in pixels.chunks_exact(4).enumerate() {
            assert!(pixel[..3].iter().all(|value| *value <= pixel[3]));
            if pixel[3] > 0 {
                let (x, y) = (i % WIDTH as usize, i / WIDTH as usize);
                bounds = [bounds[0].min(x), bounds[1].max(x), bounds[2].min(y), bounds[3].max(y)];
            }
        }
        bounds
    }

    #[test]
    fn text_stays_inside_the_panel_centered_at_its_lower_edge() {
        let long = "Собеседник: автоматическое определение языка, слишком длинная строка";
        for (lines, locale) in [
            (vec!["말하기 · 동의 필요"], "ko"), (vec!["한국어 → 日本語", "말하기, 번역 켜짐"], "ko"),
            (vec!["聆听：需要在桌面端同意"], "zh-CN"), (vec![long, long], "ru"),
        ] {
            let [left, right, top, bottom] = ink(&lines, locale);
            let (width, height) = (WIDTH as usize, HEIGHT as usize);
            assert!(left > 0 && right < width - 1 && top > 0 && bottom < height - 1, "{lines:?}");
            assert!((left + right).abs_diff(width) < 24, "{lines:?} {left} {right}");
            assert!(bottom > height * 3 / 4, "{lines:?} {bottom}");
        }
        let [_, _, one, _] = ink(&["말하기"], "ko");
        let [_, _, two, _] = ink(&["말하기", "말하기"], "ko");
        assert!(two + 40 < one);
    }
}

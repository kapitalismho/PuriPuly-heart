use super::*;
#[cfg(test)]
use std::path::Path;

/// Differences in raw premultiplied BGRA, before straight-alpha PNG conversion.
#[derive(Default, serde::Serialize)]
pub(super) struct Difference {
    pub compared_bytes: usize,
    pub ink: usize,
    pub changed_pixels: usize,
    pub max_channel_delta: u8,
    lost_nonzero: usize,
    gained_nonzero: usize,
    lost_opaque: usize,
    gained_opaque: usize,
    changed_opaque_color: usize,
    bounds: Option<[usize; 4]>,
    first: Option<(usize, usize, [u8; 4], [u8; 4])>,
    strongest: Option<(usize, usize, [u8; 4], [u8; 4])>,
}
impl Difference {
    pub fn between(a: &[u8], b: &[u8], include: impl Fn(usize) -> bool) -> Self {
        assert_eq!(a.len(), b.len());
        let mut d = Self::default();
        let stride = WIDTH as usize * 4;
        for (y, (ra, rb)) in a
            .chunks_exact(stride)
            .zip(b.chunks_exact(stride))
            .enumerate()
        {
            if !include(y) {
                continue;
            }
            d.compared_bytes += stride;
            for (x, (a, b)) in ra.chunks_exact(4).zip(rb.chunks_exact(4)).enumerate() {
                d.ink += usize::from(a[3] != 0);
                if a == b {
                    continue;
                }
                let witness = (x, y, a.try_into().unwrap(), b.try_into().unwrap());
                d.first.get_or_insert(witness);
                d.changed_pixels += 1;
                let max = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
                if max > d.max_channel_delta {
                    d.max_channel_delta = max;
                    d.strongest = Some(witness);
                }
                let r = d.bounds.get_or_insert([x, y, x + 1, y + 1]);
                r[0] = r[0].min(x);
                r[1] = r[1].min(y);
                r[2] = r[2].max(x + 1);
                r[3] = r[3].max(y + 1);
                d.lost_nonzero += usize::from(a[3] > 0 && b[3] == 0);
                d.gained_nonzero += usize::from(a[3] == 0 && b[3] > 0);
                d.lost_opaque += usize::from(a[3] == 255 && b[3] < 255);
                d.gained_opaque += usize::from(a[3] < 255 && b[3] == 255);
                d.changed_opaque_color += usize::from(a[3] == 255 && b[3] == 255);
            }
        }
        d
    }
    #[cfg(test)]
    pub fn retain(&self, path: &Path, label: &str, a: &[u8], b: &[u8]) -> Result<()> {
        std::fs::create_dir_all(path)?;
        std::fs::write(path.join(format!("{label}-before.bgra")), a)?;
        std::fs::write(path.join(format!("{label}-after.bgra")), b)?;
        std::fs::write(
            path.join(format!("{label}-diff.json")),
            serde_json::to_vec_pretty(self)?,
        )?;
        Ok(())
    }
}
#[cfg(test)]
pub(super) fn exact(
    a: &[u8],
    b: &[u8],
    label: &str,
    include: impl Fn(usize) -> bool,
) -> Result<()> {
    let diff = Difference::between(a, b, include);
    if diff.changed_pixels != 0 {
        let dir = std::env::var_os("PURIPULY_TRIAL_DIFF_EVIDENCE")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::temp_dir().join(format!("viewport-diff-{}", std::process::id()))
            });
        diff.retain(&dir, label, a, b)?;
        return Err(format!(
            "{label}: {}, raw evidence {}",
            serde_json::to_string(&diff)?,
            dir.display()
        )
        .into());
    }
    Ok(())
}

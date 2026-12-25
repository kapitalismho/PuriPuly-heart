use super::{CaptionOutput, Result, WIDTH};

const FULL_STRIDE: usize = WIDTH as usize * 4;
const COMPACT_STRIDE: usize = FULL_STRIDE / 2;

#[derive(Default, serde::Serialize)]
pub struct Comparison {
    pub bytes: usize,
    pub differing_channels: usize,
    pub max_delta: u8,
    pub first: Option<String>,
}

impl Comparison {
    pub fn exact(self) -> Result<usize> {
        match self.first {
            Some(message) => Err(message.into()),
            None => Ok(self.bytes),
        }
    }
}

#[cfg(test)]
fn verify(full: &[u8], rows: u32, compact: &[u8], pitch: usize) -> Result<usize> {
    compare(CaptionOutput::Half, full, rows, compact, pitch)?.exact()
}

pub fn compare(
    output: CaptionOutput,
    full: &[u8],
    rows: u32,
    submitted: &[u8],
    pitch: usize,
) -> Result<Comparison> {
    if !(1..=16384).contains(&rows) || full.len() != rows as usize * FULL_STRIDE {
        return Err("invalid full viewport dimensions for output comparison".into());
    }
    let stride = match output {
        CaptionOutput::Half => COMPACT_STRIDE,
        CaptionOutput::WideMax => FULL_STRIDE,
    };
    let height = rows.div_ceil(2);
    let required = (height as usize - 1)
        .checked_mul(pitch)
        .and_then(|n| n.checked_add(stride))
        .ok_or("submitted readback size overflow")?;
    if pitch < stride || submitted.len() < required {
        return Err("incomplete submitted readback or invalid row pitch".into());
    }

    let mut result = Comparison {
        bytes: height as usize * stride,
        ..Default::default()
    };
    let source = |y: u32| &full[y as usize * FULL_STRIDE..][..FULL_STRIDE];
    for y in 0..height {
        let actual = &submitted[y as usize * pitch..][..stride];
        match output {
            CaptionOutput::WideMax if rows.is_multiple_of(2) => {
                let (top, bottom) = (source(y * 2), source(y * 2 + 1));
                compare_row(&mut result, y, actual, |x, c| {
                    let i = x * 4 + c;
                    (u32::from(top[i]) + u32::from(bottom[i])).div_ceil(2) as u8
                });
            }
            CaptionOutput::Half if rows.is_multiple_of(2) => {
                let (top, bottom) = (source(y * 2), source(y * 2 + 1));
                compare_row(&mut result, y, actual, |x, c| {
                    let i = x * 8 + c;
                    ((pair(top, i) + pair(bottom, i) + 2) / 4) as u8
                });
            }
            CaptionOutput::Half | CaptionOutput::WideMax => {
                let columns = if output == CaptionOutput::Half { 2 } else { 1 };
                let area = rows * columns;
                let start = y * rows;
                let end = start + rows;
                let first = start / height;
                let limit = end.div_ceil(height);
                let mut sources: [(&[u8], u32); 3] = [(&[], 0); 3];
                let sources = &mut sources[..(limit - first) as usize];
                for (k, slot) in (first..limit).zip(sources.iter_mut()) {
                    let overlap = end.min((k + 1) * height) - start.max(k * height);
                    *slot = (source(k), overlap);
                }
                compare_row(&mut result, y, actual, |x, c| {
                    let mut sum = 0;
                    for &(row, weight) in sources.iter() {
                        let sample = if columns == 2 {
                            pair(row, x * 8 + c)
                        } else {
                            u32::from(row[x * 4 + c])
                        };
                        sum += sample * weight;
                    }
                    ((sum + area / 2) / area) as u8
                });
            }
        }
    }
    Ok(result)
}

fn pair(row: &[u8], i: usize) -> u32 {
    u32::from(row[i]) + u32::from(row[i + 4])
}

fn compare_row(result: &mut Comparison, y: u32, row: &[u8], expected: impl Fn(usize, usize) -> u8) {
    for (x, pixel) in row.chunks_exact(4).enumerate() {
        for (channel, &actual) in pixel.iter().enumerate() {
            let expected = expected(x, channel);
            if actual != expected {
                let channel = ["B", "G", "R", "A"][channel];
                result.differing_channels += 1;
                result.max_delta = result.max_delta.max(expected.abs_diff(actual));
                result.first.get_or_insert_with(|| format!(
                    "submitted pixel ({x}, {y}) channel {channel}: expected {expected}, actual {actual}"
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_box_rounds_channels_once_and_skips_pitch_padding() {
        let mut full = vec![0; 4 * FULL_STRIDE];
        full[..8].copy_from_slice(&[1, 0, 0, 255, 0, 1, 0, 255]);
        full[FULL_STRIDE..FULL_STRIDE + 8].copy_from_slice(&[0, 0, 3, 255, 0, 1, 0, 253]);
        full[4 * FULL_STRIDE - 4..].copy_from_slice(&[5, 14, 27, 255]);

        let pitch = COMPACT_STRIDE + 64;
        let mut compact = vec![0; pitch + COMPACT_STRIDE];
        compact[..4].copy_from_slice(&[0, 1, 1, 255]);
        compact[COMPACT_STRIDE..pitch].fill(0xff);
        compact[pitch + COMPACT_STRIDE - 4..].copy_from_slice(&[1, 4, 7, 64]);
        assert_eq!(
            verify(&full, 4, &compact, pitch).unwrap(),
            2 * COMPACT_STRIDE
        );
        compact[3] = 254;
        assert!(verify(&full, 4, &compact, pitch).is_err());
    }

    #[test]
    fn detects_each_channel_at_transparent_bottom_right() {
        let full = vec![0; 4 * FULL_STRIDE];
        let mut compact = vec![0; 2 * COMPACT_STRIDE];
        let x = WIDTH / 2 - 1;
        for (i, channel) in ["B", "G", "R", "A"].iter().enumerate() {
            let index = 2 * COMPACT_STRIDE - 4 + i;
            compact[index] = 1;
            let error = verify(&full, 4, &compact, COMPACT_STRIDE).unwrap_err();
            assert!(error
                .to_string()
                .contains(&format!("({x}, 1) channel {channel}: expected 0, actual 1")));
            compact[index] = 0;
        }
    }

    #[test]
    fn odd_box_weights_shared_rows_and_includes_bottom_edge() {
        let mut full = vec![0; 5 * FULL_STRIDE];
        let pixels = [
            [100, 0, 0, 100],
            [0, 80, 0, 80],
            [0, 0, 55, 55],
            [0, 25, 0, 25],
            [55, 0, 0, 55],
        ];
        for (row, pixel) in full.chunks_exact_mut(FULL_STRIDE).zip(pixels) {
            row[4..8].copy_from_slice(&pixel);
        }
        full[4 * FULL_STRIDE..4 * FULL_STRIDE + 4].copy_from_slice(&[0, 0, 10, 10]);
        let mut compact = vec![0; 3 * COMPACT_STRIDE];
        compact[..4].copy_from_slice(&[30, 16, 0, 46]);
        compact[COMPACT_STRIDE..COMPACT_STRIDE + 4].copy_from_slice(&[0, 11, 17, 27]);
        compact[2 * COMPACT_STRIDE..2 * COMPACT_STRIDE + 4].copy_from_slice(&[17, 5, 3, 25]);
        assert_eq!(
            verify(&full, 5, &compact, COMPACT_STRIDE).unwrap(),
            3 * COMPACT_STRIDE
        );
    }

    #[test]
    fn single_row_averages_only_horizontal_neighbors() {
        let mut full = vec![0; FULL_STRIDE];
        full[..8].copy_from_slice(&[1, 2, 3, 4, 0, 0, 0, 1]);
        let mut compact = vec![0; COMPACT_STRIDE];
        compact[..4].copy_from_slice(&[1, 1, 2, 3]);
        assert_eq!(
            verify(&full, 1, &compact, COMPACT_STRIDE).unwrap(),
            COMPACT_STRIDE
        );
    }

    #[test]
    fn wide_max_preserves_neighboring_columns_and_averages_row_pairs() {
        let mut full = vec![0; 4 * FULL_STRIDE];
        full[..4].copy_from_slice(&[1, 2, 3, 7]);
        full[FULL_STRIDE + 4..FULL_STRIDE + 8].copy_from_slice(&[3, 1, 0, 6]);
        full[4 * FULL_STRIDE - 4..].copy_from_slice(&[5, 14, 27, 255]);
        let pitch = FULL_STRIDE + 64;
        let mut actual = vec![0; pitch + FULL_STRIDE];
        actual[..8].copy_from_slice(&[1, 1, 2, 4, 2, 1, 0, 3]);
        actual[FULL_STRIDE..pitch].fill(0xff);
        actual[pitch + FULL_STRIDE - 4..].copy_from_slice(&[3, 7, 14, 128]);
        let check = |a: &[u8]| compare(CaptionOutput::WideMax, &full, 4, a, pitch).unwrap();
        assert_eq!(check(&actual).exact().unwrap(), 2 * FULL_STRIDE);
        actual[1] = 4;
        actual[pitch + FULL_STRIDE - 1] = 118;
        let diff = check(&actual);
        assert_eq!((diff.differing_channels, diff.max_delta), (2, 10));
        assert!(diff.first.unwrap().contains("(0, 0) channel G"));
    }

    #[test]
    fn wide_max_odd_weights_include_the_last_row_without_mixing_columns() {
        let mut full = vec![0; 5 * FULL_STRIDE];
        full[FULL_STRIDE..FULL_STRIDE + 4].copy_from_slice(&[0, 80, 0, 80]);
        full[2 * FULL_STRIDE..2 * FULL_STRIDE + 4].copy_from_slice(&[50, 0, 0, 50]);
        full[5 * FULL_STRIDE - 4..].copy_from_slice(&[5, 14, 27, 255]);
        let mut actual = vec![0; 3 * FULL_STRIDE];
        actual[..4].copy_from_slice(&[0, 32, 0, 32]);
        actual[FULL_STRIDE..FULL_STRIDE + 4].copy_from_slice(&[30, 16, 0, 46]);
        actual[3 * FULL_STRIDE - 4..].copy_from_slice(&[3, 8, 16, 153]);
        compare(CaptionOutput::WideMax, &full, 5, &actual, FULL_STRIDE)
            .unwrap()
            .exact()
            .unwrap();
    }

    #[test]
    fn rejects_truncated_or_overlapping_rows() {
        let full = vec![0; 4 * FULL_STRIDE];
        let compact = vec![0; 2 * COMPACT_STRIDE];
        assert!(verify(&full, 4, &compact[1..], COMPACT_STRIDE).is_err());
        assert!(verify(&full, 4, &compact, COMPACT_STRIDE - 1).is_err());
        assert!(verify(&full[1..], 4, &compact, COMPACT_STRIDE).is_err());
    }
}

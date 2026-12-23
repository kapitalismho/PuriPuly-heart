pub(crate) fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|sample| {
            let scaled = (sample.clamp(-1.0, 1.0) * 32767.0).round_ties_even();
            (scaled as i16).to_le_bytes()
        })
        .collect()
}

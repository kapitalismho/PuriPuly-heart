use puripuly_settings::PhotoCoordinates;

use crate::answer::Block;

pub(crate) const MEASURING_PICTURE: [u32; 2] = [1280, 720];
const WORDS: [(&str, [f64; 4]); 3] = [
    ("NORTH", [80.0, 105.0, 352.0, 162.0]),
    ("RIVER", [916.0, 303.0, 1133.0, 359.0]),
    ("PARK", [362.0, 583.0, 558.0, 639.0]),
];
const OVERLAPS: f64 = 0.5;

pub type Box = [f64; 4];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coordinates {
    PixelXyxy,
    NormalizedXyxy,
    NormalizedYxyx,
}

impl Coordinates {
    pub const ALL: [Self; 3] = [Self::PixelXyxy, Self::NormalizedXyxy, Self::NormalizedYxyx];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::PixelXyxy => "pixel_xyxy",
            Self::NormalizedXyxy => "normalized_xyxy",
            Self::NormalizedYxyx => "normalized_yxyx",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.as_str() == name)
    }

    pub fn of(chosen: &PhotoCoordinates) -> Option<Self> {
        Self::parse(chosen.as_str())
    }

    pub(crate) fn to_pixels(self, stated: Box, size: [u32; 2]) -> Box {
        let [x0, y0, x1, y1] = match self {
            Self::PixelXyxy => return stated,
            Self::NormalizedXyxy => stated,
            Self::NormalizedYxyx => {
                let [y0, x0, y1, x1] = stated;
                [x0, y0, x1, y1]
            }
        };
        let [width, height] = size.map(f64::from);
        [
            x0 * width / 1000.0,
            y0 * height / 1000.0,
            x1 * width / 1000.0,
            y1 * height / 1000.0,
        ]
    }
}

pub(crate) fn measured(blocks: &[Block]) -> Option<Coordinates> {
    let mut found: Option<Coordinates> = None;
    let mut words = Vec::new();
    for block in blocks {
        let said = block.source.trim().to_uppercase();
        let Some((word, place)) = WORDS.iter().find(|(word, _)| *word == said) else {
            continue;
        };
        if !block.bbox.iter().all(|edge| (0.0..=1280.0).contains(edge)) {
            continue;
        }
        for mode in Coordinates::ALL {
            if overlap(mode.to_pixels(block.bbox, MEASURING_PICTURE), *place) < OVERLAPS {
                continue;
            }
            if found.is_some_and(|found| found != mode) {
                return None;
            }
            found = Some(mode);
            if !words.contains(word) {
                words.push(*word);
            }
        }
    }
    found.filter(|_| words.len() >= 2)
}

fn overlap(one: Box, other: Box) -> f64 {
    let width = one[2].min(other[2]) - one[0].max(other[0]);
    let height = one[3].min(other[3]) - one[1].max(other[1]);
    if width <= 0.0 || height <= 0.0 {
        return 0.0;
    }
    let area = |[left, top, right, bottom]: Box| (right - left) * (bottom - top);
    let shared = width * height;
    shared / (area(one) + area(other) - shared)
}

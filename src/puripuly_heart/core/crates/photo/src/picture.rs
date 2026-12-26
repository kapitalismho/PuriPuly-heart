use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use puripuly_messages::photo::PreparedFiles;

use crate::coordinates::{Box, Coordinates};

const LONG: u32 = 1280;
const SHORT: u32 = 720;
const TOLERATED: f64 = 2.0;
const KEPT: f64 = 0.95;

#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    pub path: PathBuf,
    pub jpeg_base64: Arc<str>,
    pub size: [u32; 2],
    pub scale: f64,
    pub offset: [u32; 2],
    pub preparation_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Service(Coordinates),
    Server(Coordinates),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    pub bbox: Box,
    pub corrected: bool,
}

pub fn send_size([width, height]: [u32; 2]) -> [u32; 2] {
    if height > width {
        [SHORT, LONG]
    } else {
        [LONG, SHORT]
    }
}

impl Picture {
    pub(crate) fn load(files: &PreparedFiles, folder: &Path) -> Result<Self, &'static str> {
        const INVALID: &str = "photo_preparation_invalid";
        const UNAVAILABLE: &str = "photo_prepared_image_unavailable";
        let folder = folder.canonicalize().map_err(|_| UNAVAILABLE)?;
        let within = |path: &Path| {
            let path = path.canonicalize().map_err(|_| UNAVAILABLE)?;
            if path.starts_with(&folder) && path.is_file() {
                Ok(path)
            } else {
                Err(INVALID)
            }
        };
        let source = within(&files.source_path)?;
        let sent = within(&files.jpeg_path)?;
        let size = [files.width, files.height];
        let offset = [files.offset_x, files.offset_y];
        let [send_width, send_height] = send_size(size);
        let placed = offset[0] < send_width && offset[1] < send_height;
        let scaled = files.scale.is_finite() && files.scale > 0.0;
        if source == sent || size.contains(&0) || !placed || !scaled {
            return Err(INVALID);
        }
        let jpeg = std::fs::read(sent).map_err(|_| UNAVAILABLE)?;
        if !jpeg.starts_with(b"\xff\xd8") || !jpeg.ends_with(b"\xff\xd9") {
            return Err("photo_prepared_image_incomplete");
        }
        Ok(Self {
            path: files.source_path.clone(),
            jpeg_base64: STANDARD.encode(jpeg).into(),
            size,
            scale: files.scale,
            offset,
            preparation_ms: files.preparation_ms,
        })
    }

    pub fn place(&self, stated: Box, space: Space) -> Result<Placed, &'static str> {
        const INVALID: &str = "photo_box_invalid";
        let sent = send_size(self.size);
        let [send_width, send_height] = sent.map(f64::from);
        let (Space::Service(coordinates) | Space::Server(coordinates)) = space;
        let whole = coordinates.to_pixels(stated, sent);
        let [left, top, right, bottom] = whole;
        if !whole.iter().all(|edge| edge.is_finite()) {
            return Err(INVALID);
        }
        let outside = left < -TOLERATED
            || top < -TOLERATED
            || right > send_width + TOLERATED
            || bottom > send_height + TOLERATED;
        if outside && matches!(space, Space::Server(_)) {
            return Err("photo_coordinate_space_mismatch");
        }
        if left >= right || top >= bottom {
            return Err(INVALID);
        }
        let [offset_x, offset_y] = self.offset.map(f64::from);
        let [width, height] = self.size.map(f64::from);
        let kept = [
            left.max(offset_x),
            top.max(offset_y),
            right.min(send_width).min(offset_x + width * self.scale),
            bottom.min(send_height).min(offset_y + height * self.scale),
        ];
        if kept[0] >= kept[2] || kept[1] >= kept[3] {
            return Err("photo_box_outside_image");
        }
        let cut = (kept[0] - left)
            .max(kept[1] - top)
            .max(right - kept[2])
            .max(bottom - kept[3]);
        let area = |[left, top, right, bottom]: Box| (right - left) * (bottom - top);
        if cut > TOLERATED || area(kept) < area(whole) * KEPT {
            return Err("photo_box_clipping_excessive");
        }
        Ok(Placed {
            bbox: [
                ((kept[0] - offset_x) / self.scale).max(0.0),
                ((kept[1] - offset_y) / self.scale).max(0.0),
                ((kept[2] - offset_x) / self.scale).min(width),
                ((kept[3] - offset_y) / self.scale).min(height),
            ],
            corrected: kept != whole,
        })
    }
}

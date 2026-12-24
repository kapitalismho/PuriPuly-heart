use std::collections::HashSet;
use std::sync::Arc;

use puripuly_messages::photo::MOST_BLOCKS;

use super::manifest::PhotoError;

pub use puripuly_messages::photo::{
    FontHint, LayoutHint, Photo, PhotoBlock, PhotoImage, PhotoPhase, PhotoPreparation,
};

fn validate(photo: &Photo) -> Result<(), PhotoError> {
    if photo.photo_id.is_empty()
        || photo.photo_id.len() > 256
        || photo.attempt_id > 2
        || photo.path.is_empty()
        || photo.blocks.len() > MOST_BLOCKS
        || !photo.expected_file_id.iter().all(|part| {
            !part.is_empty()
                && part.bytes().all(|byte| byte.is_ascii_digit())
                && part.parse::<u128>().is_ok()
        })
        || photo.preparations.len() > MOST_BLOCKS
        || photo.excluded_blocks.len() > MOST_BLOCKS
        || (photo.attempt_id == 0
            && (photo.image.is_some()
                || !photo.blocks.is_empty()
                || !photo.preparations.is_empty()
                || !photo.excluded_blocks.is_empty()
                || photo.first_block_drawn))
        || (photo.phase == PhotoPhase::Expired && (photo.offer_open || photo.visible))
        || (photo.phase == PhotoPhase::Limited
            && (photo.attempt_id != 0 || photo.offer_open || photo.visible))
    {
        return Err(PhotoError::Protocol);
    }
    if let Some(image) = &photo.image {
        if image.path.is_empty() || image.width == 0 || image.height == 0 {
            return Err(PhotoError::Protocol);
        }
    } else if !photo.blocks.is_empty() || !photo.preparations.is_empty() {
        return Err(PhotoError::Protocol);
    }
    let mut ids = HashSet::new();
    for id in &photo.excluded_blocks {
        if !ids.insert(*id) {
            return Err(PhotoError::Protocol);
        }
    }
    for preparation in &photo.preparations {
        validate_bbox(&preparation.bbox, photo.image.as_ref())?;
        if !ids.insert(preparation.block_id)
            || match (&preparation.source, preparation.source_line_count) {
                (None, None) => false,
                (Some(source), Some(count)) => count as usize != source.split('\n').count(),
                _ => true,
            }
        {
            return Err(PhotoError::Protocol);
        }
    }
    ids.clear();
    ids.extend(photo.excluded_blocks.iter().copied());
    for block in &photo.blocks {
        validate_bbox(&block.bbox, photo.image.as_ref())?;
        if !ids.insert(block.block_id) {
            return Err(PhotoError::Protocol);
        }
        if let Some(preparation) = photo
            .preparations
            .iter()
            .find(|preparation| preparation.block_id == block.block_id)
        {
            if preparation.bbox != block.bbox
                || preparation
                    .source
                    .as_ref()
                    .is_some_and(|source| source != &block.source)
            {
                return Err(PhotoError::Protocol);
            }
        }
    }
    Ok(())
}

fn validate_bbox(bbox: &[f64; 4], image: Option<&PhotoImage>) -> Result<(), PhotoError> {
    let Some(image) = image else {
        return Err(PhotoError::Protocol);
    };
    if bbox.iter().any(|value| !value.is_finite())
        || bbox[0] < 0.0
        || bbox[1] < 0.0
        || bbox[2] <= bbox[0]
        || bbox[3] <= bbox[1]
        || bbox[2] > f64::from(image.width)
        || bbox[3] > f64::from(image.height)
    {
        return Err(PhotoError::Protocol);
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct PhotoSnapshot {
    pub revision: u64,
    pub photo: Option<Arc<Photo>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotAdmission {
    Applied,
    Stale,
}

#[derive(Debug, Default)]
pub struct PhotoState {
    snapshot: Option<PhotoSnapshot>,
    retired_photos: HashSet<String>,
}

impl PhotoState {
    pub fn snapshot(&self) -> Option<&PhotoSnapshot> {
        self.snapshot.as_ref()
    }

    pub fn photo(&self) -> Option<&Photo> {
        self.snapshot.as_ref()?.photo.as_deref()
    }

    pub fn apply(
        &mut self,
        revision: u64,
        photo: Option<Photo>,
    ) -> Result<SnapshotAdmission, PhotoError> {
        if self
            .snapshot
            .as_ref()
            .is_some_and(|current| revision <= current.revision)
        {
            return Ok(SnapshotAdmission::Stale);
        }
        if let Some(next) = &photo {
            validate(next)?;
            if self.retired_photos.contains(&next.photo_id) {
                return Ok(SnapshotAdmission::Stale);
            }
            if let Some(current) = self
                .photo()
                .filter(|current| current.photo_id == next.photo_id)
            {
                if next.attempt_id < current.attempt_id {
                    return Ok(SnapshotAdmission::Stale);
                }
                if current.path != next.path
                    || current.shutter_unix_ms != next.shutter_unix_ms
                    || current.expected_file_id != next.expected_file_id
                {
                    return Err(PhotoError::Protocol);
                }
                if next.attempt_id == current.attempt_id {
                    validate_cumulative(current, next)?;
                }
            }
        }
        if let Some(current) = self.photo() {
            if photo.as_ref().map(|next| &next.photo_id) != Some(&current.photo_id) {
                self.retired_photos.insert(current.photo_id.clone());
            }
        }
        self.snapshot = Some(PhotoSnapshot {
            revision,
            photo: photo.map(Arc::new),
        });
        Ok(SnapshotAdmission::Applied)
    }
}

fn validate_cumulative(current: &Photo, next: &Photo) -> Result<(), PhotoError> {
    if !next.blocks.starts_with(&current.blocks)
        || (current.first_block_drawn && !next.first_block_drawn)
        || (current.image.is_some() && current.image != next.image)
        || current
            .excluded_blocks
            .iter()
            .any(|id| !next.excluded_blocks.contains(id))
        || (matches!(current.phase, PhotoPhase::Expired) && next.phase != PhotoPhase::Expired)
    {
        return Err(PhotoError::Protocol);
    }
    for old in &current.preparations {
        let Some(new) = next
            .preparations
            .iter()
            .find(|new| new.block_id == old.block_id)
        else {
            if next.excluded_blocks.contains(&old.block_id) {
                continue;
            }
            return Err(PhotoError::Protocol);
        };
        if old.bbox != new.bbox
            || (old.source.is_some()
                && (old.source != new.source || old.source_line_count != new.source_line_count))
        {
            return Err(PhotoError::Protocol);
        }
    }
    Ok(())
}

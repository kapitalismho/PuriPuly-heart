use std::collections::VecDeque;
use std::sync::Arc;

use puripuly_base::speech::{Block, Position};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tape {
    blocks: VecDeque<Block>,
    samples: usize,
}

impl Tape {
    pub fn push(&mut self, block: Block, keep: usize) {
        self.samples += block.samples.len();
        self.blocks.push_back(block);
        while let Some(first) = self.blocks.front()
            && self.samples - first.samples.len() >= keep
        {
            self.samples -= first.samples.len();
            self.blocks.pop_front();
        }
    }

    pub fn clear(&mut self) {
        self.blocks.clear();
        self.samples = 0;
    }

    pub fn last(&self, count: usize) -> Vec<Block> {
        let mut skip = self.samples.saturating_sub(count);
        let mut last = Vec::new();
        for block in &self.blocks {
            let length = block.samples.len();
            if skip >= length {
                skip -= length;
            } else if skip > 0 {
                last.push(Block {
                    at: Position(block.at.0 + skip as u64),
                    samples: Arc::from(&block.samples[skip..]),
                    ..block.clone()
                });
                skip = 0;
            } else {
                last.push(block.clone());
            }
        }
        last
    }

    pub fn window(&self, length: usize) -> Vec<f32> {
        let mut window = Vec::with_capacity(length);
        window.resize(length.saturating_sub(self.samples), 0.0);
        let mut skip = self.samples.saturating_sub(length);
        for block in &self.blocks {
            let from = skip.min(block.samples.len());
            skip -= from;
            window.extend_from_slice(&block.samples[from..]);
        }
        window
    }
}

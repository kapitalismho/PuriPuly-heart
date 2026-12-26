use std::collections::HashSet;

use crate::line::Line;
use crate::status::Crowd;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Outside,
    Syncing { local_ready: bool },
    Ready,
    Lost,
}

pub struct CrowdTracker {
    members: HashSet<String>,
    stage: Stage,
}

impl Default for CrowdTracker {
    fn default() -> Self {
        Self {
            members: HashSet::new(),
            stage: Stage::Syncing { local_ready: false },
        }
    }
}

impl CrowdTracker {
    pub fn begin(&mut self) {
        self.move_to(Stage::Syncing { local_ready: false });
    }

    pub fn lose(&mut self) {
        if self.stage != Stage::Outside {
            self.stage = Stage::Lost;
        }
    }

    pub fn settle(&mut self) {
        if self.stage == (Stage::Syncing { local_ready: true }) && !self.members.is_empty() {
            self.stage = Stage::Ready;
        }
    }

    pub fn on_line(&mut self, line: &Line) {
        match line {
            Line::Joining(_) | Line::Entering => self.begin(),
            Line::LeftRoom => self.move_to(Stage::Outside),
            Line::Joined { id, .. } => {
                if self.stage == Stage::Outside {
                    self.begin();
                }
                if self.stage != Stage::Lost {
                    self.members.insert(id.clone());
                }
            }
            Line::Left(id) => {
                if matches!(self.stage, Stage::Syncing { .. } | Stage::Ready)
                    && (!self.members.remove(id) || self.members.is_empty())
                {
                    self.stage = Stage::Lost;
                }
            }
            Line::LocalReady(_) => {
                if matches!(self.stage, Stage::Outside | Stage::Syncing { .. }) {
                    self.stage = Stage::Syncing { local_ready: true };
                }
            }
            Line::Nameless => self.lose(),
            Line::LoggedIn(_) | Line::Unreadable => {}
        }
    }

    pub fn crowd(&self) -> Crowd {
        match self.stage {
            Stage::Outside => Crowd::Unavailable,
            Stage::Syncing { .. } => Crowd::Syncing,
            Stage::Ready => Crowd::Ready(self.members.len() as u32),
            Stage::Lost => Crowd::Degraded,
        }
    }

    fn move_to(&mut self, stage: Stage) {
        self.members.clear();
        self.stage = stage;
    }
}

use std::time::{Duration, Instant};

pub const PULSE_DURATION: Duration = Duration::from_millis(40);
pub const PULSE_INTERVAL: Duration = Duration::from_millis(90);
pub const PULSE_FREQUENCY_HZ: f32 = 160.0;
pub const PULSE_AMPLITUDE: f32 = 0.3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HapticCue {
    Ready,
    Applied,
    Check,
}

impl HapticCue {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "ready" => Some(Self::Ready),
            "applied" => Some(Self::Applied),
            "check" => Some(Self::Check),
            _ => None,
        }
    }

    pub const fn pulses(self) -> usize {
        match self {
            Self::Ready => 1,
            Self::Applied => 2,
            Self::Check => 3,
        }
    }
}

#[derive(Debug, Default)]
pub struct Schedule {
    next: Option<(Instant, usize)>,
}

impl Schedule {
    pub fn clear(&mut self) {
        self.next = None;
    }

    pub fn cue(&mut self, cue: HapticCue, now: Instant) {
        self.next = Some((now, cue.pulses()));
    }

    pub fn fire_due(&mut self, now: Instant, mut emit: impl FnMut()) {
        while let Some((due, left)) = self.next.filter(|(due, _)| *due <= now) {
            emit();
            self.next = (left > 1).then(|| (due + PULSE_INTERVAL, left - 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cue_patterns_have_distinct_short_pulse_counts() {
        let now = Instant::now();
        for (cue, count) in [
            (HapticCue::Ready, 1),
            (HapticCue::Applied, 2),
            (HapticCue::Check, 3),
        ] {
            let mut schedule = Schedule::default();
            let mut fired = 0;
            schedule.cue(cue, now);
            for step in 0..=4 {
                schedule.fire_due(now + PULSE_INTERVAL * step, || fired += 1);
            }
            assert_eq!(fired, count);
            schedule.fire_due(now + PULSE_INTERVAL * 100, || fired += 1);
            assert_eq!(fired, count);
        }
        let total = PULSE_INTERVAL * (HapticCue::Check.pulses() as u32 - 1) + PULSE_DURATION;
        assert!(total < Duration::from_millis(450));
    }

    #[test]
    fn pulses_fire_at_scheduled_intervals_without_duplicates() {
        let now = Instant::now();
        let mut schedule = Schedule::default();
        let mut fired = 0;
        schedule.cue(HapticCue::Applied, now);
        schedule.fire_due(now - Duration::from_millis(1), || fired += 1);
        assert_eq!(fired, 0);
        schedule.fire_due(now + Duration::from_millis(10), || fired += 1);
        assert_eq!(fired, 1);
        schedule.fire_due(now + PULSE_INTERVAL - Duration::from_millis(1), || fired += 1);
        assert_eq!(fired, 1);
        schedule.fire_due(now + PULSE_INTERVAL, || fired += 1);
        assert_eq!(fired, 2);
        schedule.fire_due(now + PULSE_INTERVAL * 3, || fired += 1);
        assert_eq!(fired, 2);
        schedule.fire_due(now + PULSE_INTERVAL * 100, || fired += 1);
        assert_eq!(fired, 2);
    }

    #[test]
    fn newer_cue_cancels_remaining_pulses_of_older_cue() {
        let now = Instant::now();
        let mut schedule = Schedule::default();
        let mut fired = 0;
        schedule.cue(HapticCue::Check, now);
        schedule.fire_due(now, || fired += 1);
        schedule.fire_due(now + PULSE_INTERVAL, || fired += 1);
        assert_eq!(fired, 2);
        let replacement = now + PULSE_INTERVAL + Duration::from_millis(10);
        schedule.cue(HapticCue::Ready, replacement);
        schedule.fire_due(replacement, || fired += 1);
        assert_eq!(fired, 3);
        schedule.fire_due(now + PULSE_INTERVAL * 3, || fired += 1);
        assert_eq!(fired, 3);

        schedule.cue(HapticCue::Check, now);
        schedule.fire_due(now, || fired += 1);
        schedule.clear();
        schedule.fire_due(now + PULSE_INTERVAL * 2, || fired += 1);
        assert_eq!(fired, 4);
    }
}

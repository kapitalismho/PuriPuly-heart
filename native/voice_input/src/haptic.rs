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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HapticPulse {
    pub duration: Duration,
    pub frequency_hz: f32,
    pub amplitude: f32,
}

impl HapticPulse {
    pub const SOFT: Self = Self {
        duration: PULSE_DURATION,
        frequency_hz: PULSE_FREQUENCY_HZ,
        amplitude: PULSE_AMPLITUDE,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    Haptic(HapticCue),
}

pub fn parse_command(line: &str) -> Result<Command, String> {
    let value: serde_json::Value =
        serde_json::from_str(line).map_err(|error| format!("invalid stdin command: {error}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| "invalid stdin command".to_owned())?;
    match object.get("type").and_then(serde_json::Value::as_str) {
        Some("haptic") => {
            let cue = object
                .get("cue")
                .and_then(serde_json::Value::as_str)
                .and_then(HapticCue::parse)
                .ok_or_else(|| "invalid haptic cue".to_owned())?;
            Ok(Command::Haptic(cue))
        }
        _ => Err("unsupported stdin command".into()),
    }
}

#[derive(Debug, Default)]
pub struct Schedule {
    active: Option<Active>,
}

#[derive(Debug)]
struct Active {
    cue: HapticCue,
    started: Instant,
    fired: usize,
}

impl Schedule {
    pub fn clear(&mut self) {
        self.active = None;
    }

    pub fn cue(&mut self, cue: HapticCue, now: Instant) {
        self.active = Some(Active {
            cue,
            started: now,
            fired: 0,
        });
    }

    pub fn next_deadline(&self) -> Option<Instant> {
        self.active
            .as_ref()
            .map(|active| active.started + PULSE_INTERVAL * active.fired as u32)
    }

    pub fn fire_due(&mut self, now: Instant, mut emit: impl FnMut(HapticPulse)) {
        let Some(active) = self.active.as_ref() else {
            return;
        };
        let total = active.cue.pulses();
        let started = active.started;
        let mut fired = active.fired;
        while fired < total {
            let due = started + PULSE_INTERVAL * fired as u32;
            if now < due {
                break;
            }
            fired += 1;
            emit(HapticPulse::SOFT);
        }
        if fired >= total {
            self.active = None;
        } else if let Some(active) = self.active.as_mut() {
            active.fired = fired;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_supported_haptic_commands_and_rejects_invalid_input() {
        assert_eq!(
            parse_command("{\"type\":\"haptic\",\"cue\":\"ready\"}\n"),
            Ok(Command::Haptic(HapticCue::Ready))
        );
        assert_eq!(
            parse_command(" {\"cue\": \"applied\", \"type\": \"haptic\"} "),
            Ok(Command::Haptic(HapticCue::Applied))
        );
        assert_eq!(
            parse_command("{\"type\":\"haptic\",\"cue\":\"check\"}"),
            Ok(Command::Haptic(HapticCue::Check))
        );
        for invalid in [
            "",
            "not json",
            "[]",
            "{}",
            "{\"type\":\"haptic\"}",
            "{\"type\":\"haptic\",\"cue\":\"other\"}",
            "{\"type\":\"other\",\"cue\":\"ready\"}",
            "{\"type\":\"haptic\",\"cue\":1}",
        ] {
            assert!(parse_command(invalid).is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn cue_patterns_have_distinct_short_soft_pulse_counts() {
        let now = Instant::now();
        for (cue, count) in [
            (HapticCue::Ready, 1),
            (HapticCue::Applied, 2),
            (HapticCue::Check, 3),
        ] {
            let mut schedule = Schedule::default();
            let mut pulses = Vec::new();
            schedule.cue(cue, now);
            for step in 0..=4 {
                schedule.fire_due(now + PULSE_INTERVAL * step, |pulse| pulses.push(pulse));
            }
            assert_eq!(pulses.len(), count);
            assert!(pulses.iter().all(|pulse| {
                pulse == &HapticPulse::SOFT
                    && pulse.duration > Duration::ZERO
                    && pulse.frequency_hz.is_finite()
                    && pulse.frequency_hz > 0.0
                    && pulse.amplitude > 0.0
                    && pulse.amplitude < 0.5
            }));
            assert_eq!(schedule.next_deadline(), None);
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
        assert_eq!(schedule.next_deadline(), Some(now));
        schedule.fire_due(now, |_| fired += 1);
        assert_eq!(fired, 1);
        assert_eq!(schedule.next_deadline(), Some(now + PULSE_INTERVAL));
        schedule.fire_due(now + PULSE_INTERVAL - Duration::from_millis(1), |_| fired += 1);
        assert_eq!(fired, 1);
        schedule.fire_due(now + PULSE_INTERVAL, |_| fired += 1);
        assert_eq!(fired, 2);
        schedule.fire_due(now + PULSE_INTERVAL * 3, |_| fired += 1);
        assert_eq!(fired, 2);
        assert_eq!(schedule.next_deadline(), None);
    }

    #[test]
    fn newer_cue_cancels_remaining_pulses_of_older_cue() {
        let now = Instant::now();
        let mut schedule = Schedule::default();
        let mut fired = 0;
        schedule.cue(HapticCue::Check, now);
        schedule.fire_due(now, |_| fired += 1);
        schedule.fire_due(now + PULSE_INTERVAL, |_| fired += 1);
        assert_eq!(fired, 2);
        let replacement = now + PULSE_INTERVAL + Duration::from_millis(10);
        schedule.cue(HapticCue::Ready, replacement);
        schedule.fire_due(replacement, |_| fired += 1);
        assert_eq!(fired, 3);
        schedule.fire_due(now + PULSE_INTERVAL * 3, |_| fired += 1);
        assert_eq!(fired, 3);

        schedule.cue(HapticCue::Check, now);
        schedule.fire_due(now, |_| fired += 1);
        schedule.clear();
        schedule.fire_due(now + PULSE_INTERVAL * 2, |_| fired += 1);
        assert_eq!(fired, 4);
    }
}

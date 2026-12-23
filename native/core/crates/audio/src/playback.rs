use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

pub(crate) const BLOCKS_PER_SECOND: u32 = 50;
const LEAD_SECONDS: f64 = 0.6;

pub(crate) struct Recording {
    pub name: Arc<str>,
    pub rate: u32,
    pub channels: usize,
    pub sound: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NotUnderstood;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Span {
    from: Moment,
    to: Option<Moment>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Moment {
    seconds: f64,
    since_start: bool,
}

pub(crate) struct Origins {
    started: Instant,
    first_opened: OnceLock<Instant>,
}

impl Recording {
    pub fn read(path: Option<PathBuf>) -> Self {
        let name = path
            .as_ref()
            .and_then(|path| path.file_name())
            .map_or("silence".into(), |name| name.to_string_lossy().into());
        let (rate, channels, recorded) = path.map_or((48_000, 1, Vec::new()), |path| {
            samples(&path)
                .unwrap_or_else(|error| panic!("{} cannot be played: {error}", path.display()))
        });
        let lead = (LEAD_SECONDS * f64::from(rate)).round() as usize * channels;
        let mut sound = Vec::with_capacity(lead + recorded.len());
        sound.resize(lead, 0.0);
        sound.extend(recorded);
        Self {
            name,
            rate,
            channels,
            sound,
        }
    }

    pub fn mono(self) -> Self {
        let share = 1.0 / self.channels as f32;
        Self {
            sound: self
                .sound
                .chunks_exact(self.channels)
                .map(|frame| frame.iter().sum::<f32>() * share)
                .collect(),
            channels: 1,
            ..self
        }
    }
}

fn samples(path: &Path) -> Result<(u32, usize, Vec<f32>), hound::Error> {
    let mut wave = hound::WavReader::open(path)?;
    let form = wave.spec();
    let samples = match form.sample_format {
        hound::SampleFormat::Float => wave.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let most = 1.0 / (1_u64 << (form.bits_per_sample - 1)) as f32;
            wave.samples::<i32>()
                .map(|sample| Ok(sample? as f32 * most))
                .collect::<Result<_, hound::Error>>()?
        }
    };
    Ok((form.sample_rate, form.channels.into(), samples))
}

pub(crate) fn rules(text: &str) -> Result<Vec<(Span, Vec<&str>)>, NotUnderstood> {
    text.split(';')
        .filter(|rule| !rule.trim().is_empty())
        .map(|rule| {
            let mut words = rule.split_whitespace().peekable();
            let timed = words.next_if(|word| {
                word.starts_with(|first: char| first == '@' || first.is_ascii_digit())
            });
            let span = timed.map_or(Ok(Span::ALWAYS), Span::parse)?;
            Ok((span, words.collect()))
        })
        .collect()
}

impl Span {
    const ALWAYS: Self = Self {
        from: Moment {
            seconds: 0.0,
            since_start: true,
        },
        to: None,
    };

    fn parse(text: &str) -> Result<Self, NotUnderstood> {
        let (from, to) = match text.split_once('-') {
            Some((from, "")) => (from, None),
            Some((from, to)) => (from, Some(to)),
            None => (text, None),
        };
        Ok(Self {
            from: Moment::parse(from)?,
            to: to.map(Moment::parse).transpose()?,
        })
    }
}

impl Moment {
    fn parse(text: &str) -> Result<Self, NotUnderstood> {
        let (since_start, seconds) = match text.strip_prefix('@') {
            Some(seconds) => (true, seconds),
            None => (false, text),
        };
        Ok(Self {
            seconds: seconds.parse().map_err(|_| NotUnderstood)?,
            since_start,
        })
    }
}

impl Origins {
    pub fn new(started: Instant) -> Self {
        Self {
            started,
            first_opened: OnceLock::new(),
        }
    }

    pub fn opened(&self) -> Instant {
        *self.first_opened.get_or_init(Instant::now)
    }

    pub fn in_force(&self, span: &Span, now: Instant) -> bool {
        self.reached(span.from, now) && !span.to.is_some_and(|to| self.reached(to, now))
    }

    fn reached(&self, moment: Moment, now: Instant) -> bool {
        let origin = if moment.since_start {
            Some(self.started)
        } else {
            self.first_opened.get().copied()
        };
        origin.is_some_and(|origin| {
            now.saturating_duration_since(origin).as_secs_f64() >= moment.seconds
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_script_reads_as_written() {
        let moment = |seconds, since_start| Moment {
            seconds,
            since_start,
        };
        let span = |from, to| Span { from, to };
        assert_eq!(
            rules("0- refuse wasapi; 5-8.5 absent;@0-@2 other absent; 3 silent;"),
            Ok(vec![
                (span(moment(0.0, false), None), vec!["refuse", "wasapi"]),
                (
                    span(moment(5.0, false), Some(moment(8.5, false))),
                    vec!["absent"]
                ),
                (
                    span(moment(0.0, true), Some(moment(2.0, true))),
                    vec!["other", "absent"]
                ),
                (span(moment(3.0, false), None), vec!["silent"]),
            ])
        );
        assert_eq!(
            rules("refuse mme"),
            Ok(vec![(span(moment(0.0, true), None), vec!["refuse", "mme"])])
        );
        assert_eq!(rules("0-x silent"), Err(NotUnderstood));
    }
}

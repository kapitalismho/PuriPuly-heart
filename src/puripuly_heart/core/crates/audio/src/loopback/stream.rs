use puripuly_base::{Clock, Time};
use wasapi::{
    AudioCaptureClient, AudioClient, Device, Direction, SampleType, StreamMode, WasapiError,
    WaveFormat,
};
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};

use crate::{Format, Loss};

const HELD_MS: u64 = 2_000;
const TICKS_PER_MS: u64 = 10_000;
const TICKS_PER_SECOND: u64 = 1_000 * TICKS_PER_MS;
const LEAST_MISSING: u64 = 5 * TICKS_PER_MS;
const LATE: u64 = 25 * TICKS_PER_MS;
const PROGRAM_FORMAT: Format = Format {
    rate: 48_000,
    channels: 2,
};

pub(crate) struct Taken {
    pub lost: Option<Loss>,
    pub heard: Time,
}

pub(crate) trait Feed {
    fn format(&self) -> Format;

    fn take(&mut self, sound: &mut Vec<f32>) -> Result<Option<Taken>, WasapiError>;
}

pub(crate) struct Stream {
    client: AudioClient,
    capture: AudioCaptureClient,
    format: Format,
    follow: Follow,
    bytes: Vec<u8>,
    clock: Clock,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Follow {
    Position {
        next: Option<u64>,
        ended: Option<u64>,
    },
    Timestamps {
        ended: Option<u64>,
        emptied: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Packet {
    pub frames: u64,
    pub position: u64,
    pub start: Option<u64>,
    pub read: u64,
    pub flagged: bool,
}

impl Follow {
    pub fn lost_before(&mut self, packet: Packet, rate: u32) -> Option<Loss> {
        let end = packet
            .start
            .map(|start| start + length(packet.frames, rate));
        match self {
            Self::Position { next, ended } => {
                let missing = next.map_or(0, |next| packet.position.saturating_sub(next));
                let passed = ended
                    .zip(packet.start)
                    .map(|(ended, start)| start.saturating_sub(ended));
                *next = Some(packet.position + packet.frames);
                *ended = end;
                if missing > 0 {
                    log::debug!("[Capture] pc_sound_moved frames={missing} passed={passed:?}");
                }
                let lost = passed.map_or(packet.flagged, |passed| {
                    passed.abs_diff(length(missing, rate)) < LEAST_MISSING
                });
                (lost && missing > 0).then_some(Loss::Counted(missing))
            }
            Self::Timestamps { ended, emptied } => {
                let missing = ended
                    .zip(packet.start)
                    .map_or(0, |(ended, start)| start.saturating_sub(ended));
                *ended = end;
                if missing >= LEAST_MISSING {
                    log::debug!("[Capture] pc_sound_moved passed={missing}");
                }
                let late = packet.read.saturating_sub(*emptied) >= LATE;
                (late && missing >= LEAST_MISSING).then(|| {
                    let frames = missing * u64::from(rate) + TICKS_PER_SECOND / 2;
                    Loss::Counted(frames / TICKS_PER_SECOND)
                })
            }
        }
    }

    pub fn emptied(&mut self, at: u64) {
        if let Self::Timestamps { emptied, .. } = self {
            *emptied = at;
        }
    }
}

impl Stream {
    pub fn output(device: &Device, clock: Clock) -> Result<Self, WasapiError> {
        let mut client = device.get_iaudioclient()?;
        let mixed = client.get_mixformat()?;
        let format = Format {
            rate: mixed.get_samplespersec(),
            channels: mixed.get_nchannels(),
        };
        let float = matches!(mixed.get_subformat(), Ok(SampleType::Float))
            && mixed.get_bitspersample() == 32;
        let wanted = if float {
            mixed
        } else {
            waveform(format, Some(mixed.get_dwchannelmask()))
        };
        client.initialize_client(
            &wanted,
            Direction::Capture,
            StreamMode::PollingShared {
                autoconvert: !float,
                buffer_duration_hns: (HELD_MS * TICKS_PER_MS) as i64,
            },
            None,
        )?;
        let follow = Follow::Position {
            next: None,
            ended: None,
        };
        Self::start(client, format, follow, clock)
    }

    pub fn program(pid: u32, clock: Clock) -> Result<Self, WasapiError> {
        let mut client = AudioClient::new_application_loopback_client(pid, true)?;
        client.initialize_client(
            &waveform(PROGRAM_FORMAT, None),
            Direction::Capture,
            StreamMode::PollingShared {
                autoconvert: true,
                buffer_duration_hns: 0,
            },
            None,
        )?;
        let follow = Follow::Timestamps {
            ended: None,
            emptied: ticks(),
        };
        Self::start(client, PROGRAM_FORMAT, follow, clock)
    }

    fn start(
        client: AudioClient,
        format: Format,
        follow: Follow,
        clock: Clock,
    ) -> Result<Self, WasapiError> {
        let capture = client.get_audiocaptureclient()?;
        client.start_stream()?;
        Ok(Self {
            client,
            capture,
            format,
            follow,
            bytes: Vec::new(),
            clock,
        })
    }
}

impl Feed for Stream {
    fn format(&self) -> Format {
        self.format
    }

    fn take(&mut self, sound: &mut Vec<f32>) -> Result<Option<Taken>, WasapiError> {
        sound.clear();
        let frames = self.capture.get_next_packet_size()?.unwrap_or(0) as usize;
        if frames == 0 {
            self.follow.emptied(ticks());
            return Ok(None);
        }
        self.bytes.resize(
            frames * usize::from(self.format.channels) * size_of::<f32>(),
            0,
        );
        let (frames, packet) = self.capture.read_from_device(&mut self.bytes)?;
        let frames = u64::from(frames);
        let read = frames as usize * usize::from(self.format.channels) * size_of::<f32>();
        sound.extend(
            self.bytes[..read]
                .as_chunks()
                .0
                .iter()
                .map(|sample| f32::from_le_bytes(*sample)),
        );
        let now = self.clock.now();
        let read = ticks();
        let start = (!packet.flags.timestamp_error).then_some(packet.timestamp);
        let age = start.map_or(0, |start| {
            read.saturating_sub(start + length(frames, self.format.rate)) / TICKS_PER_MS
        });
        Ok(Some(Taken {
            lost: self.follow.lost_before(
                Packet {
                    frames,
                    position: packet.index,
                    start,
                    read,
                    flagged: packet.flags.data_discontinuity,
                },
                self.format.rate,
            ),
            heard: Time(now.0.saturating_sub(age)),
        }))
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Err(error) = self.client.stop_stream() {
            log::debug!("[Capture] pc_sound_stop_failed code={}", code(&error));
        }
    }
}

fn waveform(format: Format, mask: Option<u32>) -> WaveFormat {
    WaveFormat::new(
        32,
        32,
        SampleType::Float,
        format.rate as usize,
        format.channels.into(),
        mask,
    )
}

fn length(frames: u64, rate: u32) -> u64 {
    frames * TICKS_PER_SECOND / u64::from(rate)
}

fn ticks() -> u64 {
    let (mut count, mut frequency) = (0, 0);
    unsafe {
        let _ = QueryPerformanceCounter(&mut count);
        let _ = QueryPerformanceFrequency(&mut frequency);
    }
    (count as u128 * u128::from(TICKS_PER_SECOND) / frequency.max(1) as u128) as u64
}

pub(crate) fn code(error: &WasapiError) -> String {
    match error {
        WasapiError::Windows(error) | WasapiError::RegisterNotifications(error) => {
            format!("{:#010x}", error.code().0)
        }
        error => error.to_string(),
    }
}

use wasapi::{
    AudioCaptureClient, AudioClient, Device, DeviceEnumerator, Direction, SampleType, StreamMode,
    WasapiError, WaveFormat,
};

use super::opener::{Ending, Step};
use super::system::Stream;
use super::windows_devices::code;
use crate::{DeviceId, Format, Loss};

const BUFFER_100NS: i64 = 2_000_000;
const FEWEST_CHANNELS: u16 = 2;

pub struct Wasapi {
    client: AudioClient,
    capture: AudioCaptureClient,
    format: Format,
    samples: Samples,
    width: usize,
    bytes: Vec<u8>,
    sound: Vec<f32>,
    expected: Option<u64>,
}

#[derive(Clone, Copy)]
enum Samples {
    Float,
    Int16,
    Int24,
    Int32,
}

fn at(step: Step) -> impl Fn(WasapiError) -> Ending {
    move |error| Ending {
        step,
        code: code(error),
    }
}

impl Wasapi {
    pub fn open(id: &DeviceId, converted: bool) -> Result<Self, Ending> {
        let device = DeviceEnumerator::new()
            .and_then(|devices| devices.get_device(&id.0))
            .map_err(at(Step::Find))?;
        let own = device
            .get_iaudioclient()
            .and_then(|client| client.get_mixformat())
            .map_err(at(Step::Format))?;
        if !converted {
            return Self::open_as(&device, &own, false);
        }
        let float = |channels: u16| {
            let rate = own.get_samplespersec() as usize;
            WaveFormat::new(32, 32, SampleType::Float, rate, channels.into(), None)
        };
        let channels = own.get_nchannels();
        let opened = Self::open_as(&device, &float(channels), true);
        if opened.is_err() && channels > FEWEST_CHANNELS {
            return Self::open_as(&device, &float(FEWEST_CHANNELS), true);
        }
        opened
    }

    fn open_as(device: &Device, wave: &WaveFormat, converted: bool) -> Result<Self, Ending> {
        let mut client = device.get_iaudioclient().map_err(at(Step::Find))?;
        let samples = Samples::of(wave).map_err(at(Step::Format))?;
        client
            .initialize_client(
                wave,
                Direction::Capture,
                StreamMode::PollingShared {
                    autoconvert: converted,
                    buffer_duration_hns: BUFFER_100NS,
                },
                None,
            )
            .map_err(at(Step::Open))?;
        let capture = client.get_audiocaptureclient().map_err(at(Step::Open))?;
        Ok(Self {
            format: Format {
                rate: wave.get_samplespersec(),
                channels: wave.get_nchannels(),
            },
            samples,
            width: wave.get_blockalign() as usize,
            client,
            capture,
            bytes: Vec::new(),
            sound: Vec::new(),
            expected: None,
        })
    }
}

impl Stream for Wasapi {
    fn format(&self) -> Format {
        self.format
    }

    fn start(&mut self) -> Result<(), Ending> {
        self.client.start_stream().map_err(at(Step::Start))
    }

    fn read(&mut self, take: &mut dyn FnMut(Option<Loss>, &[f32])) -> Result<(), Ending> {
        loop {
            let frames = self
                .capture
                .get_next_packet_size()
                .map_err(at(Step::Read))?
                .unwrap_or(0) as usize;
            if frames == 0 {
                return Ok(());
            }
            self.bytes.resize(frames * self.width, 0);
            let (read, packet) = self
                .capture
                .read_from_device(&mut self.bytes)
                .map_err(at(Step::Read))?;
            if read == 0 {
                return Ok(());
            }
            let lost = self
                .expected
                .and_then(|expected| packet.index.checked_sub(expected))
                .filter(|lost| *lost > 0)
                .map(Loss::Counted);
            self.expected = Some(packet.index + u64::from(read));
            self.samples
                .decode(&self.bytes[..read as usize * self.width], &mut self.sound);
            take(lost, &self.sound);
        }
    }
}

impl Drop for Wasapi {
    fn drop(&mut self) {
        let _ = self.client.stop_stream();
    }
}

impl Samples {
    fn of(format: &WaveFormat) -> Result<Self, WasapiError> {
        Ok(
            match (format.get_subformat()?, format.get_bitspersample()) {
                (SampleType::Float, _) => Self::Float,
                (SampleType::Int, 16) => Self::Int16,
                (SampleType::Int, 24) => Self::Int24,
                (SampleType::Int, _) => Self::Int32,
            },
        )
    }

    fn decode(self, bytes: &[u8], sound: &mut Vec<f32>) {
        sound.clear();
        match self {
            Self::Float => {
                let (samples, _) = bytes.as_chunks::<4>();
                sound.extend(samples.iter().map(|sample| f32::from_le_bytes(*sample)));
            }
            Self::Int16 => {
                let (samples, _) = bytes.as_chunks::<2>();
                sound.extend(
                    samples
                        .iter()
                        .map(|sample| f32::from(i16::from_le_bytes(*sample)) / 32_768.0),
                );
            }
            Self::Int24 => {
                let (samples, _) = bytes.as_chunks::<3>();
                sound.extend(samples.iter().map(|[low, middle, high]| {
                    i32::from_le_bytes([0, *low, *middle, *high]) as f32 / 2_147_483_648.0
                }));
            }
            Self::Int32 => {
                let (samples, _) = bytes.as_chunks::<4>();
                sound.extend(
                    samples
                        .iter()
                        .map(|sample| i32::from_le_bytes(*sample) as f32 / 2_147_483_648.0),
                );
            }
        }
    }
}

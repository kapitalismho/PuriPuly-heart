use std::sync::atomic::{Ordering, fence};
use std::time::Instant;

use windows::Win32::Media::Audio::{
    CALLBACK_NULL, HWAVEIN, WAVE_FORMAT_PCM, WAVEFORMATEX, WAVEHDR, WAVERR_BADFORMAT, WHDR_DONE,
    waveInAddBuffer, waveInClose, waveInOpen, waveInPrepareHeader, waveInReset, waveInStart,
    waveInUnprepareHeader,
};
use windows::Win32::Media::MMSYSERR_BADDEVICEID;
use windows::core::PSTR;

use super::listing::Found;
use super::opener::{Ending, Step};
use super::system::Stream;
use super::windows_devices::mme_index;
use crate::{Format, Loss};

const RATE: u32 = 44_100;
const FEWER_CHANNELS: [u16; 2] = [2, 1];
const BUFFERS: usize = 16;
const BUFFER_FRAMES: usize = RATE as usize / 50;
const HEADER: u32 = size_of::<WAVEHDR>() as u32;

pub struct Mme {
    handle: HWAVEIN,
    format: Format,
    headers: Box<[WAVEHDR]>,
    _memory: Box<[i16]>,
    next: usize,
    sound: Vec<f32>,
    read_at: Option<Instant>,
}

fn checked(step: Step, code: u32) -> Result<(), Ending> {
    if code == 0 {
        Ok(())
    } else {
        Err(Ending { step, code })
    }
}

impl Mme {
    pub fn open(device: &Found) -> Result<Self, Ending> {
        let index = mme_index(device).ok_or(Ending {
            step: Step::Find,
            code: MMSYSERR_BADDEVICEID,
        })?;
        let mut channels = device.own.map_or(1, |own| own.channels.max(1));
        let mut opened = open_with(index, channels);
        for fewer in FEWER_CHANNELS {
            let refused = matches!(
                opened,
                Err(Ending {
                    code: WAVERR_BADFORMAT,
                    ..
                })
            );
            if refused && fewer < channels {
                channels = fewer;
                opened = open_with(index, channels);
            }
        }
        let handle = opened?;
        let size = BUFFER_FRAMES * usize::from(channels);
        let mut memory = vec![0_i16; size * BUFFERS].into_boxed_slice();
        let headers = memory
            .chunks_exact_mut(size)
            .map(|buffer| WAVEHDR {
                lpData: PSTR(buffer.as_mut_ptr().cast()),
                dwBufferLength: size_of_val(buffer) as u32,
                ..WAVEHDR::default()
            })
            .collect();
        Ok(Self {
            handle,
            format: Format {
                rate: RATE,
                channels,
            },
            headers,
            _memory: memory,
            next: 0,
            sound: Vec::with_capacity(size),
            read_at: None,
        })
    }

    fn queue(&mut self, index: usize) -> Result<(), Ending> {
        let header = &raw mut self.headers[index];
        checked(Step::Read, unsafe {
            waveInAddBuffer(self.handle, header, HEADER)
        })
    }

    fn done(&self, index: usize) -> bool {
        let flags = unsafe { (&raw const self.headers[index].dwFlags).read_volatile() };
        fence(Ordering::Acquire);
        flags & WHDR_DONE != 0
    }
}

fn open_with(index: u32, channels: u16) -> Result<HWAVEIN, Ending> {
    let width = channels * 2;
    let format = WAVEFORMATEX {
        wFormatTag: WAVE_FORMAT_PCM as u16,
        nChannels: channels,
        nSamplesPerSec: RATE,
        nAvgBytesPerSec: RATE * u32::from(width),
        nBlockAlign: width,
        wBitsPerSample: 16,
        cbSize: 0,
    };
    let mut handle = HWAVEIN::default();
    checked(Step::Open, unsafe {
        waveInOpen(Some(&mut handle), index, &format, None, None, CALLBACK_NULL)
    })?;
    Ok(handle)
}

impl Stream for Mme {
    fn format(&self) -> Format {
        self.format
    }

    fn start(&mut self) -> Result<(), Ending> {
        for index in 0..BUFFERS {
            let header = &raw mut self.headers[index];
            checked(Step::Start, unsafe {
                waveInPrepareHeader(self.handle, header, HEADER)
            })?;
            self.queue(index)?;
        }
        self.read_at = Some(Instant::now());
        checked(Step::Start, unsafe { waveInStart(self.handle) })
    }

    fn read(&mut self, take: &mut dyn FnMut(Option<Loss>, &[f32])) -> Result<(), Ending> {
        let now = Instant::now();
        let lost = self.read_at.replace(now).and_then(|before| {
            let passed = (now - before).as_secs_f64() * f64::from(RATE);
            (passed as u64).checked_sub((BUFFERS * BUFFER_FRAMES) as u64)
        });
        for _ in 0..BUFFERS {
            let index = self.next;
            if !self.done(index) {
                break;
            }
            let header = &mut self.headers[index];
            let samples = header.dwBytesRecorded as usize / 2;
            let recorded =
                unsafe { std::slice::from_raw_parts(header.lpData.0.cast::<i16>(), samples) };
            self.sound.clear();
            self.sound
                .extend(recorded.iter().map(|sample| f32::from(*sample) / 32_768.0));
            header.dwFlags &= !WHDR_DONE;
            header.dwBytesRecorded = 0;
            self.queue(index)?;
            self.next = (index + 1) % BUFFERS;
            if !self.sound.is_empty() {
                take(None, &self.sound);
            }
        }
        if let Some(lost) = lost {
            take(Some(Loss::Estimated(lost)), &[]);
        }
        Ok(())
    }
}

impl Drop for Mme {
    fn drop(&mut self) {
        unsafe {
            waveInReset(self.handle);
            for header in &mut self.headers {
                waveInUnprepareHeader(self.handle, header, HEADER);
            }
            waveInClose(self.handle);
        }
    }
}

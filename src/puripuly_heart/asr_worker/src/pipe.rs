use crate::engine::{ASREngine, ActivationResult, EngineError, VulkanDevice};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::sync::{mpsc, Mutex};
use std::thread;
use transcribe_cpp::{disable_logging, CancelToken};

const MAX_SAMPLES: usize = 16_000 * 600;

#[derive(Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Order {
    Look {},
    Load {
        model: PathBuf,
        backend: String,
        device: String,
        threads: i32,
        channel: Option<String>,
    },
    Recognize {
        id: u64,
        channel: String,
        language: Option<String>,
        samples: usize,
    },
    Cancel {
        id: u64,
    },
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum News {
    Gpus(Vec<VulkanDevice>),
    Loading(&'static str),
    Loaded(ActivationResult),
    Recognized {
        id: u64,
        text: String,
        language: Option<String>,
        audio_seconds: f64,
        decode_seconds: f64,
    },
    Failed {
        id: Option<u64>,
        code: &'static str,
        native_reason: Option<&'static str>,
        native_status: Option<i32>,
    },
}

impl News {
    fn failed(id: Option<u64>, error: &EngineError) -> Self {
        let cause = error.native_cause();
        Self::Failed {
            id,
            code: error.code(),
            native_reason: cause.map(|cause| cause.native_reason),
            native_status: cause.map(|cause| cause.native_status),
        }
    }
}

enum Work {
    Look,
    Load {
        model: PathBuf,
        backend: String,
        device: String,
        threads: i32,
        channel: Option<String>,
    },
    Recognize {
        id: u64,
        channel: String,
        language: Option<String>,
        samples: Vec<f32>,
        token: CancelToken,
    },
}

pub fn run() -> i32 {
    disable_logging();
    match claim_stdio().and_then(|(input, output)| serve(input, output)) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("pipe: {error}");
            15
        }
    }
}

fn serve(input: impl Read, output: impl Write + Send) -> io::Result<()> {
    let output = Mutex::new(output);
    let (orders, inbox) = mpsc::channel();
    thread::scope(|scope| {
        let working = scope.spawn(|| work(inbox, &output));
        let heard = listen(BufReader::new(input), orders);
        let worked = working
            .join()
            .unwrap_or_else(|_| Err(io::Error::other("worker_operation_panicked")));
        heard.and(worked)
    })
}

fn listen(mut input: impl BufRead, orders: mpsc::Sender<Work>) -> io::Result<()> {
    let mut line = String::new();
    let mut running: Option<(u64, CancelToken)> = None;
    let heard = loop {
        line.clear();
        match input.read_line(&mut line) {
            Ok(0) => break Ok(()),
            Ok(_) => {}
            Err(error) => break Err(error),
        }
        let order = match serde_json::from_str(&line) {
            Ok(order) => order,
            Err(error) => break Err(error.into()),
        };
        let work = match order {
            Order::Look {} => Work::Look,
            Order::Load {
                model,
                backend,
                device,
                threads,
                channel,
            } => Work::Load {
                model,
                backend,
                device,
                threads,
                channel,
            },
            Order::Recognize {
                id,
                channel,
                language,
                samples,
            } => {
                let samples = match read_samples(&mut input, samples) {
                    Ok(samples) => samples,
                    Err(error) => break Err(error),
                };
                let token = CancelToken::new();
                running = Some((id, token.clone()));
                Work::Recognize {
                    id,
                    channel,
                    language,
                    samples,
                    token,
                }
            }
            Order::Cancel { id } => {
                if let Some((_, token)) = running.as_ref().filter(|(running, _)| *running == id) {
                    token.cancel();
                }
                continue;
            }
        };
        if orders.send(work).is_err() {
            break Ok(());
        }
    };
    if let Some((_, token)) = running {
        token.cancel();
    }
    heard
}

fn read_samples(input: &mut impl Read, count: usize) -> io::Result<Vec<f32>> {
    if count > MAX_SAMPLES {
        return Err(io::Error::other("too many samples in one request"));
    }
    let mut samples = vec![0.0_f32; count];
    input.read_exact(bytemuck::cast_slice_mut(&mut samples))?;
    #[cfg(target_endian = "big")]
    for sample in &mut samples {
        *sample = f32::from_le_bytes(sample.to_ne_bytes());
    }
    Ok(samples)
}

fn work(orders: mpsc::Receiver<Work>, output: &Mutex<impl Write>) -> io::Result<()> {
    let mut engine = ASREngine::default();
    for order in orders {
        let news = match order {
            Work::Look => match ASREngine::discover() {
                Ok(gpus) => News::Gpus(gpus),
                Err(error) => News::failed(None, &error),
            },
            Work::Load {
                model,
                backend,
                device,
                threads,
                channel,
            } => {
                let loaded = engine.activate(
                    &model,
                    &device,
                    &backend,
                    channel.as_deref(),
                    threads,
                    |phase| {
                        let _ = tell(output, &News::Loading(phase));
                    },
                );
                match loaded {
                    Ok(loaded) => News::Loaded(loaded),
                    Err(error) => News::failed(None, &error),
                }
            }
            Work::Recognize {
                id,
                channel,
                language,
                samples,
                token,
            } => match engine.transcribe(&channel, &samples, language, &token) {
                Ok(result) => News::Recognized {
                    id,
                    text: result.text,
                    language: result.detected_language,
                    audio_seconds: result.audio_seconds,
                    decode_seconds: result.decode_seconds,
                },
                Err(error) => News::failed(Some(id), &error),
            },
        };
        tell(output, &news)?;
    }
    engine.unload();
    Ok(())
}

fn tell(output: &Mutex<impl Write>, news: &News) -> io::Result<()> {
    let mut line = serde_json::to_vec(news)?;
    line.push(b'\n');
    let mut output = output.lock().unwrap_or_else(|error| error.into_inner());
    output.write_all(&line)?;
    output.flush()
}

#[cfg(windows)]
fn claim_stdio() -> io::Result<(File, File)> {
    use std::ffi::c_void;
    use std::os::windows::io::AsHandle;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetStdHandle(which: u32) -> *mut c_void;
        fn SetStdHandle(which: u32, handle: *mut c_void) -> i32;
    }
    extern "C" {
        fn _dup2(from: i32, to: i32) -> i32;
    }

    const STD_OUTPUT_HANDLE: u32 = -11_i32 as u32;
    const STD_ERROR_HANDLE: u32 = -12_i32 as u32;

    let input = File::from(io::stdin().as_handle().try_clone_to_owned()?);
    let output = File::from(io::stdout().as_handle().try_clone_to_owned()?);
    unsafe {
        _dup2(2, 1);
        if SetStdHandle(STD_OUTPUT_HANDLE, GetStdHandle(STD_ERROR_HANDLE)) == 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok((input, output))
}

#[cfg(not(windows))]
fn claim_stdio() -> io::Result<(io::Stdin, io::Stdout)> {
    Ok((io::stdin(), io::stdout()))
}

#[cfg(test)]
mod tests {
    use super::{listen, serve, News, Work};
    use crate::engine::{EngineError, NativeCause};
    use std::io::{self, BufReader, Read};
    use std::sync::mpsc;
    use transcribe_cpp::CancelToken;

    struct Closing<'a> {
        orders: mpsc::Receiver<Work>,
        cancelled_before: &'a mut bool,
        token: &'a mut Option<CancelToken>,
    }

    impl Read for Closing<'_> {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            if let Ok(Work::Recognize { token, .. }) = self.orders.try_recv() {
                *self.cancelled_before = token.is_cancelled();
                *self.token = Some(token);
            }
            Ok(0)
        }
    }

    #[test]
    fn sound_follows_its_line_and_the_next_line_is_found_behind_it() {
        let mut input =
            br#"{"recognize":{"id":7,"channel":"self","language":"ko","samples":3}}"#.to_vec();
        input.push(b'\n');
        for sample in [0.5_f32, -1.0, 0.25] {
            input.extend(sample.to_le_bytes());
        }
        input.extend(b"{\"look\":{}}\n");
        let (orders, inbox) = mpsc::channel();
        listen(input.as_slice(), orders).unwrap();
        let mut heard = inbox.iter();
        assert!(matches!(
            heard.next(),
            Some(Work::Recognize { id: 7, samples, .. }) if samples == [0.5, -1.0, 0.25]
        ));
        assert!(matches!(heard.next(), Some(Work::Look)));
        assert!(heard.next().is_none());
    }

    #[test]
    fn only_the_named_request_is_cancelled_until_the_input_closes() {
        for (named, stopped) in [(7, true), (8, false)] {
            let lines = format!(
                "{{\"recognize\":{{\"id\":7,\"channel\":\"self\",\"language\":null,\"samples\":0}}}}\n{{\"cancel\":{{\"id\":{named}}}}}\n"
            );
            let (orders, inbox) = mpsc::channel();
            let (mut before, mut token) = (false, None);
            let end = Closing {
                orders: inbox,
                cancelled_before: &mut before,
                token: &mut token,
            };
            listen(BufReader::new(lines.as_bytes().chain(end)), orders).unwrap();
            assert_eq!(before, stopped);
            assert!(token.unwrap().is_cancelled());
        }
    }

    #[test]
    fn a_request_without_a_model_or_sound_is_refused_and_a_closed_input_ends_the_worker() {
        for (samples, sound, code) in [(1, "\0\0\0\0", "channel_rejected"), (0, "", "audio_invalid")] {
            let mut output = Vec::new();
            let input = format!(
                "{{\"recognize\":{{\"id\":3,\"channel\":\"peer\",\"language\":null,\"samples\":{samples}}}}}\n{sound}"
            );
            serve(input.as_bytes(), &mut output).unwrap();
            assert_eq!(
                String::from_utf8(output).unwrap(),
                format!("{{\"failed\":{{\"id\":3,\"code\":\"{code}\",\"native_reason\":null,\"native_status\":null}}}}\n")
            );
        }
        assert!(serve(&b"not json\n"[..], Vec::new()).is_err());
    }

    #[test]
    fn a_native_failure_keeps_its_reason() {
        let error = EngineError::Native {
            classification: "decode_failure",
            cause: NativeCause {
                native_reason: "output_repetition",
                native_status: 15,
            },
        };
        assert_eq!(
            serde_json::to_string(&News::failed(Some(1), &error)).unwrap(),
            "{\"failed\":{\"id\":1,\"code\":\"decode_failure\",\"native_reason\":\"output_repetition\",\"native_status\":15}}"
        );
    }
}

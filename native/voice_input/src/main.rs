mod clock;
mod stream;

use clock::Clock;
use puripuly_heart_voice_input::{gesture::Hand, Attached, Fault, NativeResult, Session, POLL, RETRY};
use std::{
    env, fs::File,
    io::{self, BufWriter, Read},
    path::{Path, PathBuf},
    process::ExitCode,
    sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender},
    thread,
    time::{Duration, Instant},
};
use stream::{Row, Stream, Unavailable};

const USAGE: &str = "PuriPulyHeartVoiceInput.exe --session <uuid> --hand left|right --actions <absolute actions.json>\nEmits ordered UTF-8 JSON Lines on stdout. Close stdin to stop. --help does not open SteamVR.";

struct Options {
    session: String,
    hand: Hand,
    actions: PathBuf,
}

fn uuid(s: &str) -> bool {
    match s.len() {
        32 => s.bytes().all(|c| c.is_ascii_hexdigit()),
        36 => s.bytes().enumerate().all(|(i, c)| {
            if matches!(i, 8 | 13 | 18 | 23) { c == b'-' } else { c.is_ascii_hexdigit() }
        }),
        _ => false,
    }
}

fn options(args: &[String]) -> Result<Options, String> {
    let (mut session, mut hand, mut actions) = (None, None, None);
    for pair in args.chunks(2) {
        let [flag, value] = pair else { return Err(USAGE.into()) };
        match flag.as_str() {
            "--session" if session.is_none() && uuid(value) => session = Some(value.clone()),
            "--hand" if hand.is_none() => hand = Some(match value.as_str() {
                "left" => Hand::Left, "right" => Hand::Right, _ => return Err(USAGE.into()),
            }),
            "--actions" if actions.is_none() && Path::new(value).is_absolute() => actions = Some(PathBuf::from(value)),
            _ => return Err(USAGE.into()),
        }
    }
    let actions = actions.ok_or(USAGE)?;
    if !actions.is_file() { return Err("action manifest file not found".into()); }
    Ok(Options { session: session.ok_or(USAGE)?, hand: hand.ok_or(USAGE)?, actions })
}

fn pause(stop: &Receiver<()>, delay: Duration) -> bool {
    !matches!(stop.recv_timeout(delay), Err(RecvTimeoutError::Timeout))
}

fn poll(hand: Hand, actions: &Path, clock: Clock, rows: SyncSender<Row>, stop: Receiver<()>) -> Result<(), String> {
    let (ms, clock_ms) = clock.sample().map_err(|e| e.to_string())?;
    let mut stream = Stream::start(ms, clock_ms, |row| {
        rows.try_send(row).map_err(|e| io::Error::other(format!("voice input event stream unavailable: {e}")))
    }).map_err(|e| e.to_string())?;
    loop {
        if pause(&stop, Duration::ZERO) { return Ok(()); }
        let attached = Session::attach().and_then(|session| -> NativeResult<()> {
            let mut device = Attached::new(&session, hand, actions)?;
            loop {
                match device.frame(&mut ()) {
                    Ok((buttons, distance)) => stream.sample(clock.sample()?.0, buttons, distance)?,
                    Err(Fault::Wait(_)) => stream.unavailable(clock.sample()?.0, Unavailable::Input)?,
                    Err(fault) => return Err(fault),
                }
                if pause(&stop, if stream.observing() { POLL } else { RETRY }) { return Ok(()); }
            }
        });
        let reason = match attached {
            Ok(()) => return Ok(()),
            Err(Fault::Detach(_) | Fault::NotInstalled) => Unavailable::Runtime,
            Err(Fault::Wait(_)) => Unavailable::Input,
            Err(Fault::Fatal(error)) => return Err(error),
        };
        let ms = clock.sample().map_err(|e| e.to_string())?.0;
        stream.unavailable(ms, reason).map_err(|e| e.to_string())?;
        if pause(&stop, RETRY) { return Ok(()); }
    }
}

fn output_file() -> io::Result<File> {
    #[cfg(windows)]
    use std::os::windows::io::AsHandle;
    #[cfg(unix)]
    use std::os::fd::AsFd;
    #[cfg(windows)]
    let handle = io::stdout().as_handle().try_clone_to_owned()?;
    #[cfg(unix)]
    let handle = io::stdout().as_fd().try_clone_to_owned()?;
    Ok(handle.into())
}

enum Done {
    Stdin(io::Result<usize>),
    Output(io::Result<()>),
    Sampler(Result<(), String>),
}

fn run(options: Options, clock: Clock) -> Result<(), String> {
    let out = output_file().map_err(|e| e.to_string())?;
    let (events, done) = mpsc::channel();
    let (stop, stop_rx) = mpsc::channel();
    let (rows, row_rx) = mpsc::sync_channel::<Row>(32);
    let stdin_done = events.clone();
    thread::spawn(move || {
        let _ = stdin_done.send(Done::Stdin(io::stdin().read(&mut [0; 1])));
    });
    let writer_done = events.clone();
    thread::spawn(move || {
        let mut out = BufWriter::new(out);
        let result = row_rx.into_iter().try_for_each(|row| row.write(&mut out, &options.session));
        let _ = writer_done.send(Done::Output(result));
    });
    thread::spawn(move || {
        let result = poll(options.hand, &options.actions, clock, rows, stop_rx);
        let _ = events.send(Done::Sampler(result));
    });
    let first = done.recv().map_err(|e| e.to_string())?;
    drop(stop);
    let deadline = Instant::now() + Duration::from_secs(1);
    let (mut sampler, mut output) = (false, false);
    let mut error = None;
    let mut event = first;
    loop {
        let result = match event {
            Done::Stdin(Ok(0)) => Ok(()),
            Done::Stdin(Ok(_)) => Err("unexpected stdin data; close the pipe to stop".into()),
            Done::Stdin(Err(e)) => Err(e.to_string()),
            Done::Output(result) => { output = true; result.map_err(|e| e.to_string()) }
            Done::Sampler(result) => { sampler = true; result }
        };
        if let Err(e) = result { error.get_or_insert(e); }
        if sampler && output { return error.map_or(Ok(()), Err); }
        event = done.recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .map_err(|_| error.take().unwrap_or_else(|| "voice input shutdown timed out".into()))?;
    }
}

fn main() -> ExitCode {
    let clock = Clock::start();
    let args: Vec<_> = env::args().skip(1).collect();
    if args.as_slice() == ["--help"] { println!("{USAGE}"); return ExitCode::SUCCESS; }
    match options(&args).and_then(|opts| run(opts, clock.map_err(|e| e.to_string())?)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("{e}"); ExitCode::FAILURE }
    }
}

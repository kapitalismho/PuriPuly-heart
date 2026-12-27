mod clock;
mod stream;

use clock::Clock;
use puripuly_heart_voice_input::{
    command::{parse_command, Command},
    gesture::{Hand, Pose},
    haptic::{HapticCue, Schedule},
    notice::{place, Notice},
    panel::Panel,
    server::Watch,
    text::{self, Image},
    Attached, Fault, Input, NativeResult, Session, POLL, RETRY,
};
use std::{
    env,
    fs::File,
    io::{self, BufRead, BufWriter},
    path::{Path, PathBuf},
    process::ExitCode,
    sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender, TryRecvError},
    thread,
    time::{Duration, Instant},
};
use stream::{Row, Stream, Unavailable};

const USAGE: &str = "PuriPulyHeartVoiceInput.exe --session <uuid> --hand left|right --actions <absolute actions.json>\nEmits ordered UTF-8 JSON Lines on stdout. Accepts JSON Lines commands on stdin; close stdin to stop. --help does not open SteamVR.";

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

enum Control {
    Haptic(HapticCue),
    Notice(Option<Image>),
    Stop,
}

#[derive(Default)]
struct Feedback {
    schedule: Schedule,
    notice: Option<Notice>,
}

impl Feedback {
    fn accept(&mut self, control: Control, observing: bool) -> bool {
        let now = Instant::now();
        match control {
            Control::Stop => return true,
            Control::Haptic(cue) => if observing { self.schedule.cue(cue, now) },
            Control::Notice(image) => self.notice = image.map(|image| Notice::new(image, now)),
        }
        false
    }

    fn present<'a>(
        &mut self, session: &'a Session, panel: &mut Option<Panel<'a>>,
        view: Option<(u32, Pose, Pose)>,
    ) -> NativeResult<()> {
        let now = Instant::now();
        let alpha = self.notice.as_ref().and_then(|notice| notice.alpha(now));
        if alpha.is_none() { self.notice = None; }
        if let (Some(notice), Some(alpha), Some((device, head, controller))) = (&mut self.notice, alpha, view) {
            if let Some(placement) = place(&head, &controller, text::HEIGHT_M) {
                notice.look(now, placement.looking);
                let panel = match panel {
                    Some(panel) => panel,
                    None => panel.insert(Panel::new(session)?),
                };
                return panel.show(notice, device, &placement, alpha);
            }
        }
        panel.as_mut().map_or(Ok(()), Panel::hide)
    }
}

fn fire_due(schedule: &mut Schedule, input: Option<&Input<'_>>) {
    schedule.fire_due(Instant::now(), |pulse| {
        if let Some(input) = input {
            let _ = input.trigger_haptic(pulse);
        }
    });
}

fn settle(control: &Receiver<Control>, feedback: &mut Feedback, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        match control.recv_timeout(remaining) {
            Ok(control) => if feedback.accept(control, false) { return true; },
            Err(RecvTimeoutError::Disconnected) => return true,
            Err(RecvTimeoutError::Timeout) => return false,
        }
    }
}

fn pump(
    control: &Receiver<Control>,
    feedback: &mut Feedback,
    input: Option<&Input<'_>>,
    observing: bool,
    timeout: Duration,
) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        loop {
            match control.try_recv() {
                Ok(control) => if feedback.accept(control, observing) { return true; },
                Err(TryRecvError::Disconnected) => return true,
                Err(TryRecvError::Empty) => break,
            }
        }
        if observing {
            fire_due(&mut feedback.schedule, input);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return false;
        }
        match control.recv_timeout(remaining) {
            Ok(control) => if feedback.accept(control, observing) { return true; },
            Err(RecvTimeoutError::Disconnected) => return true,
            Err(RecvTimeoutError::Timeout) => {
                if observing {
                    fire_due(&mut feedback.schedule, input);
                }
                return false;
            }
        }
    }
}

fn poll(
    hand: Hand,
    actions: &Path,
    clock: Clock,
    rows: SyncSender<Row>,
    control: Receiver<Control>,
) -> Result<(), String> {
    let (ms, clock_ms) = clock.sample().map_err(|e| e.to_string())?;
    let mut stream = Stream::start(ms, clock_ms, |row| {
        rows.try_send(row).map_err(|e| io::Error::other(format!("voice input event stream unavailable: {e}")))
    }).map_err(|e| e.to_string())?;
    let mut feedback = Feedback::default();
    let mut server = Watch::new("vrserver.exe");
    loop {
        if settle(&control, &mut feedback, Duration::ZERO) { return Ok(()); }
        let attached = Session::attach().and_then(|session| -> NativeResult<()> {
            let mut device = Attached::new(&session, hand, actions)?;
            let mut panel = None;
            loop {
                let observing = match device.frame(&mut ()) {
                    Ok((buttons, distance)) => {
                        stream.sample(clock.sample()?.0, buttons, distance)?;
                        stream.observing()
                    }
                    Err(Fault::Wait(_)) => {
                        stream.unavailable(clock.sample()?.0, Unavailable::Input)?;
                        false
                    }
                    Err(fault) => return Err(fault),
                };
                if !observing { feedback.schedule.clear(); }
                let view = if observing { device.view() } else { None };
                if feedback.present(&session, &mut panel, view).is_err() {
                    feedback.notice = None;
                    panel = None;
                }
                let timeout = if observing { POLL } else { RETRY };
                if pump(&control, &mut feedback, device.input.as_ref(), observing, timeout) {
                    return Ok(());
                }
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
        loop {
            if settle(&control, &mut feedback, RETRY) { return Ok(()); }
            if server.may_run() { break; }
        }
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
    Stdin(Result<(), String>),
    Output(io::Result<()>),
    Sampler(Result<(), String>),
}

fn read_commands(control: Sender<Control>, done: Sender<Done>) {
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => {
                let _ = done.send(Done::Stdin(Ok(())));
                return;
            }
            Ok(_) => match parse_command(&line) {
                Ok(command) => {
                    let command = match command {
                        Command::Haptic(cue) => Control::Haptic(cue),
                        Command::Notice { lines, .. } if lines.is_empty() => Control::Notice(None),
                        Command::Notice { lines, locale } => Control::Notice(text::render(&lines, &locale).ok()),
                    };
                    if control.send(command).is_err() { return; }
                }
                Err(error) => {
                    let _ = done.send(Done::Stdin(Err(error)));
                    return;
                }
            },
            Err(error) => {
                let _ = done.send(Done::Stdin(Err(error.to_string())));
                return;
            }
        }
    }
}

fn run(options: Options, clock: Clock) -> Result<(), String> {
    let out = output_file().map_err(|e| e.to_string())?;
    let (events, done) = mpsc::channel();
    let (control, control_rx) = mpsc::channel();
    let (rows, row_rx) = mpsc::sync_channel::<Row>(32);
    let stdin_done = events.clone();
    let stdin_control = control.clone();
    thread::spawn(move || read_commands(stdin_control, stdin_done));
    let writer_done = events.clone();
    thread::spawn(move || {
        let mut out = BufWriter::new(out);
        let result = row_rx.into_iter().try_for_each(|row| row.write(&mut out, &options.session));
        let _ = writer_done.send(Done::Output(result));
    });
    thread::spawn(move || {
        let result = poll(options.hand, &options.actions, clock, rows, control_rx);
        let _ = events.send(Done::Sampler(result));
    });
    let first = done.recv().map_err(|e| e.to_string())?;
    let _ = control.send(Control::Stop);
    drop(control);
    let deadline = Instant::now() + Duration::from_secs(1);
    let (mut sampler, mut output) = (false, false);
    let mut error = None;
    let mut event = first;
    loop {
        let result = match event {
            Done::Stdin(Ok(())) => Ok(()),
            Done::Stdin(Err(error)) => Err(error),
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

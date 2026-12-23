use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use puripuly_audio::loopback::{self, output_names};
use puripuly_audio::program::{processes, programs, supported};
use puripuly_base::Clock;
use puripuly_base::speech::{Arrival, RATE, SoundSource};
use puripuly_settings::{CaptureTarget, DiscordChannel, ProcessTarget};

const USAGE: &str = "pcsound list
pcsound output <name or empty for the default> <seconds> <file.wav>
pcsound program <path of the .exe, or discord:stable> <seconds> <file.wav>";

struct StandardError;

impl log::Log for StandardError {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.target().starts_with("puripuly")
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            eprintln!("{} {}", record.level(), record.args());
        }
    }

    fn flush(&self) {}
}

fn main() -> Result<()> {
    if log::set_logger(&StandardError).is_ok() {
        log::set_max_level(log::LevelFilter::Debug);
    }
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    match arguments.as_slice() {
        ["list"] => list(),
        ["output", name, seconds, file] => {
            let target = if name.is_empty() {
                CaptureTarget::DefaultOutput
            } else {
                CaptureTarget::NamedOutput((*name).to_owned())
            };
            capture(&target, seconds.parse()?, Path::new(file))
        }
        ["program", program, seconds, file] => {
            let target = CaptureTarget::Process(match program.strip_prefix("discord:") {
                Some(channel) => {
                    ProcessTarget::Discord(DiscordChannel::parse(channel).context(USAGE)?)
                }
                None => {
                    ProcessTarget::vrchat(program).or_else(|_| ProcessTarget::generic(program))?
                }
            });
            capture(&target, seconds.parse()?, Path::new(file))
        }
        _ => bail!(USAGE),
    }
}

fn list() -> Result<()> {
    let began = Instant::now();
    for name in output_names()? {
        println!("output  {name}");
    }
    println!("outputs took {:?}", began.elapsed());
    if !supported() {
        println!("this Windows cannot capture one program");
        return Ok(());
    }
    let began = Instant::now();
    let found = programs(&processes()?);
    let took = began.elapsed();
    for program in found {
        println!(
            "program {:<30} {:?} selectable={}",
            program.name, program.target, program.selectable
        );
    }
    println!("programs took {took:?}");
    Ok(())
}

fn capture(target: &CaptureTarget, seconds: f64, file: &Path) -> Result<()> {
    let clock = Clock::default();
    let form = hound::WavSpec {
        channels: 1,
        sample_rate: RATE as u32,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut wave = hound::WavWriter::create(file, form)?;
    let mut sound = loopback::open(target, "", clock)?;
    println!("{} opened", clock.now().0);
    let states = sound.state();
    let mut state = states.borrow().clone();
    println!("{} {state:?}", clock.now().0);
    let until = Instant::now() + Duration::from_secs_f64(seconds);
    let (mut next, mut heard, mut quiet) = (0, 0, true);
    while Instant::now() < until {
        let now = states.borrow().clone();
        if now != state {
            println!("{} {now:?}", clock.now().0);
            state = now;
        }
        match sound.next(Duration::from_millis(100)) {
            Arrival::Sound(piece) => {
                if quiet {
                    println!("{} sound from {}", clock.now().0, piece.at.0);
                }
                quiet = false;
                if piece.at.0 != next {
                    println!("{} jump from {next} to {}", clock.now().0, piece.at.0);
                }
                next = piece.at.0 + piece.samples.len() as u64;
                heard += piece.samples.len();
                for sample in piece.samples {
                    wave.write_sample(sample)?;
                }
            }
            Arrival::Interrupted(interruption) => {
                println!("{} {interruption:?}", clock.now().0);
            }
            Arrival::Nothing => {
                if !quiet {
                    println!("{} nothing after {next}", clock.now().0);
                }
                quiet = true;
            }
            Arrival::Ended(failure) => {
                println!("{} ended: {failure:?}", clock.now().0);
                break;
            }
        }
    }
    wave.finalize()?;
    let closing = Instant::now();
    drop(sound);
    println!(
        "{} samples in {:.3} s of sound, position {next}, closed in {:?}",
        heard,
        heard as f64 / RATE as f64,
        closing.elapsed()
    );
    Ok(())
}

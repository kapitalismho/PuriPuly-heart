use std::f64::consts::TAU;
use std::path::{Path, PathBuf};

use puripuly_audio::microphone::{Choice, Endpoint, Legacy, Listing, Way};
use puripuly_audio::{Converter, Format, Loss};
use puripuly_base::Time;
use puripuly_base::speech::{Interruption, Position};
use realfft::RealFftPlanner;

const SECONDS: f64 = 0.5;
const FORMATS: [(u32, u16); 10] = [
    (8_000, 1),
    (16_000, 2),
    (22_050, 1),
    (32_000, 1),
    (44_100, 1),
    (44_100, 2),
    (48_000, 1),
    (48_000, 2),
    (96_000, 2),
    (192_000, 1),
];

fn values() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../../protocol/values/microphone")
}

fn test_sound(rate: u32, channels: u16) -> Vec<f32> {
    let per_second = f64::from(rate);
    let highest = (per_second * 0.4).min(7_000.0);
    (0..(per_second * SECONDS).round() as usize)
        .flat_map(|index| {
            let at = index as f64 / per_second;
            let turns = 100.0 * at + (highest - 100.0) * at * at / (2.0 * SECONDS);
            let mut sweep = 0.4 * (TAU * turns).sin();
            if rate > 24_000 {
                sweep += 0.1 * (TAU * 9_500.0 * at).sin();
            }
            let tone = 0.2 * (TAU * 440.0 * at).sin();
            [sweep, tone].into_iter().take(channels.into())
        })
        .map(|sample| sample as f32)
        .collect()
}

fn converted(format: Format, sound: &[f32], blocks: usize) -> Vec<f32> {
    let mut converter = Converter::new(format);
    let mut heard = Vec::new();
    for block in sound.chunks(blocks * usize::from(format.channels)) {
        if let Some(piece) = converter.convert(block, Time::ZERO) {
            assert_eq!(piece.at, Position(heard.len() as u64));
            heard.extend(piece.samples);
        }
    }
    heard.extend(
        converter
            .finish(Time::ZERO)
            .into_iter()
            .flat_map(|piece| piece.samples),
    );
    heard
}

fn decibels(ratio: f64) -> f64 {
    20.0 * ratio.log10()
}

fn level(sound: &[f32]) -> f64 {
    let squares: f64 = sound.iter().map(|sample| f64::from(*sample).powi(2)).sum();
    (squares / sound.len() as f64).sqrt()
}

fn matched(one: &[f32], other: &[f32], shift: isize) -> f64 {
    one.iter()
        .enumerate()
        .filter_map(|(index, sample)| {
            let other = other.get(index.checked_add_signed(shift)?)?;
            Some(f64::from(*sample) * f64::from(*other))
        })
        .sum()
}

fn bands(sound: &[f32]) -> Vec<f64> {
    let transform = RealFftPlanner::<f32>::new().plan_fft_forward(sound.len());
    let mut sound = sound.to_vec();
    let mut spectrum = transform.make_output_vec();
    transform.process(&mut sound, &mut spectrum).unwrap();
    let width = sound.len() * 500 / 16_000;
    spectrum
        .chunks_exact(width)
        .map(|band| {
            band.iter()
                .map(|value| f64::from(value.norm_sqr()))
                .sum::<f64>()
                .sqrt()
        })
        .collect()
}

#[test]
fn sound_is_resampled_as_in_python() {
    for (rate, channels) in FORMATS {
        let name = format!("{rate}-{channels}");
        let expected: Vec<f32> = hound::WavReader::open(values().join(format!("{name}.wav")))
            .unwrap()
            .into_samples::<i16>()
            .map(|sample| f32::from(sample.unwrap()) / 32_767.0)
            .collect();
        let format = Format { rate, channels };
        let sound = test_sound(rate, channels);
        let heard = converted(format, &sound, rate as usize / 100);
        assert_eq!(heard.len(), 8_000, "{name}");
        assert!(expected.len().abs_diff(heard.len()) <= 1, "{name}");

        let louder = decibels(level(&heard) / level(&expected));
        assert!(louder.abs() < 0.1, "{name}: {louder:.3} dB");

        let best = (-40..=40)
            .max_by(|one, other| {
                matched(&heard, &expected, *one).total_cmp(&matched(&heard, &expected, *other))
            })
            .unwrap();
        assert_eq!(best, 0, "{name}: samples late");

        let length = heard.len().min(expected.len());
        let highest = (f64::from(rate) * 0.46875).min(7_500.0);
        for (index, (heard, expected)) in bands(&heard[..length])
            .into_iter()
            .zip(bands(&expected[..length]))
            .enumerate()
        {
            if (index + 1) as f64 * 500.0 <= highest {
                let louder = decibels(heard / expected);
                assert!(
                    louder.abs() < 0.5,
                    "{name}: {louder:.2} dB from {} Hz",
                    index * 500
                );
            }
        }

        let apart: Vec<f32> = heard
            .iter()
            .zip(&expected)
            .map(|(heard, expected)| heard - expected)
            .collect();
        let apart = decibels(level(&apart) / level(&expected));
        println!("{name}: {louder:+.3} dB, difference {apart:.1} dB");
        assert!(apart < -40.0, "{name}: difference {apart:.1} dB");

        assert_eq!(
            converted(format, &sound, 7),
            heard,
            "{name} in other blocks"
        );
    }
}

#[test]
fn lost_sound_moves_the_position() {
    let format = Format {
        rate: 48_000,
        channels: 1,
    };
    let block = vec![0.1; 4_800];
    let mut converter = Converter::new(format).starting(Position(1_000));
    let first = converter.convert(&block, Time(100)).unwrap();
    assert_eq!(first.at, Position(1_000));
    let end = first.at.0 + first.samples.len() as u64;
    let Interruption::Lost {
        samples: Some(lost),
    } = converter.lost(Loss::Counted(9_600))
    else {
        panic!("counted")
    };
    assert_eq!(end + lost, 1_000 + 1_600 + 3_200);
    assert_eq!(
        converter.convert(&block, Time(400)).unwrap().at,
        Position(5_800)
    );
    assert_eq!(
        converter.lost(Loss::Estimated(48)),
        Interruption::Lost { samples: None }
    );
}

fn listing() -> Listing {
    let endpoint = |id: &str, label: &str, adapter: &str| Endpoint {
        id: id.into(),
        name: format!("{label}({adapter})").into(),
        label: label.into(),
        adapter: adapter.into(),
        own: None,
    };
    let legacy = |id: Option<&str>, name: &str| Legacy {
        name: name.into(),
        id: id.map(Into::into),
    };
    Listing {
        endpoints: vec![
            endpoint("usb", "마이크", "2- fifine Microphone"),
            endpoint("cable", "CABLE Output", "VB-Audio Virtual Cable"),
            endpoint("array-b", "Microphone Array", "Intel Smart Sound B"),
            endpoint("array-a", "Microphone Array", "Intel Smart Sound A"),
        ],
        default: Some("cable".into()),
        mme: vec![
            legacy(None, "Microsoft Sound Mapper - Input"),
            legacy(Some("array-a"), "Microphone Array(Intel Smart So"),
            legacy(Some("array-b"), "Microphone Array(Intel Smart So"),
            legacy(Some("cable"), "CABLE Output(VB-Audio Virtual C"),
        ],
        directsound: vec![legacy(None, "Primary Sound Capture Driver")],
    }
}

#[test]
fn a_saved_name_finds_its_microphone() {
    let listing = listing();
    for (saved, id) in [
        ("", Some("cable")),
        ("CABLE Output(VB-Audio Virtual Cable)", Some("cable")),
        ("cable output(vb-audio virtual cable)", Some("cable")),
        ("CABLE Output(VB-Audio Virtual C", Some("cable")),
        ("Microphone Array(Intel Smart So", Some("array-a")),
        ("Microphone Array(Intel Smart Sound B)", Some("array-b")),
        ("Microsoft Sound Mapper - Input", Some("cable")),
        ("Primary Sound Capture Driver", Some("cable")),
        ("마이크 (fifine Microphone)", Some("usb")),
        ("CABLE Output", None),
        ("Headset", None),
    ] {
        let found = listing.find(saved).map(|found| found.id);
        assert_eq!(found, id.map(Into::into), "{saved}");
    }
}

#[test]
fn a_saved_choice_names_the_order_of_ways() {
    use Way::{Converted, Mme, Wasapi};
    for (saved, ways) in [
        ("Windows WASAPI", [Wasapi, Converted, Mme]),
        (
            "Windows WASAPI (Compatibility Mode)",
            [Wasapi, Converted, Mme],
        ),
        ("Windows DirectSound", [Converted, Wasapi, Mme]),
        ("MME", [Mme, Wasapi, Converted]),
        ("", [Mme, Wasapi, Converted]),
        ("Windows WDM-KS", [Mme, Wasapi, Converted]),
    ] {
        assert_eq!(*Choice::saved(saved, "").ways, ways, "{saved}");
    }
}

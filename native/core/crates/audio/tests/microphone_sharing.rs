use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use puripuly_audio::microphone::{
    Choice, Ending, Endpoint, Found, Listing, Microphone, Microphones, Purpose, Setup, Stream, Way,
};
use puripuly_audio::{Format, Listener, Loss};
use puripuly_base::Clock;
use puripuly_base::speech::{Arrival, Interruption, SoundSource};

const FORMAT: Format = Format {
    rate: 16_000,
    channels: 1,
};

#[derive(Default)]
struct Counting {
    open: Arc<AtomicUsize>,
    opened: AtomicUsize,
}

struct Steady {
    open: Arc<AtomicUsize>,
    began: Instant,
    given: u64,
}

impl Microphones for Counting {
    fn list(&self) -> Result<Listing, u32> {
        Ok(Listing {
            endpoints: vec![Endpoint {
                id: "one".into(),
                name: "one".into(),
                label: "".into(),
                adapter: "".into(),
                own: Some(FORMAT),
            }],
            default: Some("one".into()),
            ..Listing::default()
        })
    }

    fn open(&self, _: &Found, _: Way) -> Result<Box<dyn Stream>, Ending> {
        assert_eq!(self.open.fetch_add(1, Ordering::SeqCst), 0, "two streams");
        self.opened.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(Steady {
            open: self.open.clone(),
            began: Instant::now(),
            given: 0,
        }))
    }

    fn watch(&self, _: Box<dyn Fn() + Send + Sync>) -> Result<Box<dyn Send>, u32> {
        Ok(Box::new(()))
    }
}

impl Stream for Steady {
    fn format(&self) -> Format {
        FORMAT
    }

    fn start(&mut self) -> Result<(), Ending> {
        Ok(())
    }

    fn read(&mut self, take: &mut dyn FnMut(Option<Loss>, &[f32])) -> Result<(), Ending> {
        while self.began.elapsed().as_millis() as u64 >= self.given * 10 {
            self.given += 1;
            take(None, &[0.25; 160]);
        }
        Ok(())
    }
}

impl Drop for Steady {
    fn drop(&mut self) {
        self.open.fetch_sub(1, Ordering::SeqCst);
    }
}

fn hear(listener: &mut Listener, during: Duration) -> (usize, Vec<Interruption>, Vec<u64>) {
    let until = Instant::now() + during;
    let (mut sounds, mut interruptions, mut jumps) = (0, Vec::new(), Vec::new());
    let mut next = None;
    while Instant::now() < until {
        match listener.next(Duration::from_millis(5)) {
            Arrival::Sound(piece) => {
                sounds += 1;
                if next.is_some_and(|next| next != piece.at.0) {
                    jumps.push(piece.at.0 - next.unwrap());
                }
                next = Some(piece.at.0 + piece.samples.len() as u64);
            }
            Arrival::Interrupted(interruption) => interruptions.push(interruption),
            Arrival::Nothing => {}
            Arrival::Ended(failure) => panic!("ended {failure:?}"),
        }
    }
    (sounds, interruptions, jumps)
}

#[tokio::test(flavor = "multi_thread")]
async fn talk_and_a_voice_command_share_one_open_microphone() {
    let windows = Arc::new(Counting::default());
    let microphone = Microphone::start(Setup {
        choice: Choice::saved("Windows WASAPI", ""),
        clock: Clock::default(),
        microphones: windows.clone(),
    });
    let short = Duration::from_millis(200);
    let mut talk = microphone.open(Purpose::Talk).await.unwrap();
    let (sounds, interruptions, _) = hear(&mut talk, short);
    assert!(sounds > 5 && interruptions.is_empty());

    let asked = Instant::now();
    let mut command = microphone.open(Purpose::Command).await.unwrap();
    assert!(matches!(
        command.next(Duration::from_secs(1)),
        Arrival::Sound(_)
    ));
    assert!(asked.elapsed() < Duration::from_secs(1));
    let (_, interruptions, _) = hear(&mut talk, short);
    assert_eq!(interruptions, [Interruption::HandedOver]);
    assert_eq!(hear(&mut talk, short).0, 0);
    assert!(hear(&mut command, short).0 > 5);

    drop(command);
    let (sounds, interruptions, _) = hear(&mut talk, short);
    assert!(sounds > 5 && interruptions.is_empty());

    microphone.choose(Choice::saved("Windows WASAPI", ""));
    assert!(hear(&mut talk, short).1.is_empty());
    assert_eq!(windows.opened.load(Ordering::SeqCst), 1);

    microphone.choose(Choice::saved("MME", ""));
    let (sounds, interruptions, jumps) = hear(&mut talk, short);
    assert!(sounds > 5 && jumps.iter().sum::<u64>() < 16_000);
    assert_eq!(interruptions, [Interruption::Lost { samples: None }]);
    assert_eq!(windows.opened.load(Ordering::SeqCst), 2);

    drop(talk);
    microphone.close().await;
    assert_eq!(windows.open.load(Ordering::SeqCst), 0);
}

use super::gesture::{Continuity, Event, Gesture, Hand, Interruption};
use super::suite::{Suite, CASES};
use super::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const STARTUP_MS: u64 = 600_000;
const EXERCISE_MS: u64 = 240_000;
const GUIDE_INTERVAL_MS: u64 = 5_000;

static STOP: AtomicBool = AtomicBool::new(false);

#[cfg(windows)]
fn install_stop_handler() -> io::Result<()> {
    unsafe extern "system" fn stop(kind: u32) -> i32 {
        if kind > 1 { return 0; }
        STOP.store(true, Ordering::Relaxed);
        1
    }
    #[link(name = "Kernel32")]
    extern "system" {
        fn SetConsoleCtrlHandler(handler: unsafe extern "system" fn(u32) -> i32, add: i32) -> i32;
    }
    if unsafe { SetConsoleCtrlHandler(stop, 1) } == 0 { return Err(io::Error::last_os_error()); }
    Ok(())
}


struct Batch<W> {
    out: W,
    started: Option<u64>,
    epoch: u64,
    continuity: Continuity,
    guide_interval_start: Option<u64>,
    last_buttons: Option<(bool, bool)>,
    wait_reason: String,
    gesture: Gesture,
    events: Vec<Event>,
    suite: Suite,
    quiet_start: Option<(u64, u64)>,
    longest_quiet: (u64, u64),
}

impl<W: Write> Batch<W> {
    fn new(out: W) -> Self {
        Self { out, started: None, epoch: 0, continuity: Continuity::default(), last_buttons: None,
            guide_interval_start: None,
            wait_reason: String::new(), gesture: Gesture::default(), events: Vec::new(), suite: Suite::default(),
            quiet_start: None, longest_quiet: (0, 0) }
    }

    fn deadline(&self) -> u64 { self.started.map_or(STARTUP_MS, |ms| ms + EXERCISE_MS) }

    fn observe(&mut self, ms: u64, buttons: Option<(bool, bool)>, distance: Option<f32>) -> io::Result<()> {
        self.events.clear();
        self.gesture.observe(ms, buttons, distance, |event| self.events.push(event));
        if buttons != self.last_buttons || !self.events.is_empty() {
            let d = distance.map(|d| format!("{d:.3}")).unwrap_or_else(|| "unknown".into());
            if let Some((trigger, grip)) = buttons.filter(|_| buttons != self.last_buttons) {
                writeln!(self.out, "epoch={} ms={ms} trigger={trigger} grip={grip} temple_m={d}", self.epoch)?;
            }
            for e in &self.events {
                writeln!(self.out, "epoch={} turn={} ms={ms} event={:?} temple_m={d}", self.epoch, e.turn, e.kind)?;
            }
        }
        self.last_buttons = buttons;
        let mask = self.suite.mask();
        self.suite.sample(self.epoch, ms, buttons, distance, &self.events);
        let added = self.suite.mask() & !mask;
        if added != 0 {
            for (i, name) in CASES.iter().enumerate() {
                if added & (1 << i) != 0 { writeln!(self.out, "case_observed={name} epoch={} ms={ms}", self.epoch)?; }
            }
            self.out.flush()?;
        }
        Ok(())
    }

    fn waiting(&mut self, ms: u64, reason: &str) -> io::Result<()> {
        if self.continuity.retire() {
            self.observe(ms, None, None)?;
            self.gesture = Gesture::default();
            self.guide_interval_start = None;
            self.quiet_start = None;
            writeln!(self.out, "batch_interrupted epoch={} ms={ms} reason={reason}", self.epoch)?;
        } else if self.wait_reason != reason {
            writeln!(self.out, "batch_waiting ms={ms} reason={reason}")?;
        } else { return Ok(()); }
        self.wait_reason.clear();
        self.wait_reason.push_str(reason);
        self.out.flush()
    }

    fn sample(&mut self, ms: u64, buttons: (bool, bool), distance: Option<f32>) -> io::Result<()> {
        if ms >= self.deadline() { return Ok(()); }
        match self.continuity.interruption(ms) {
            Some(Interruption::SamplingGap) => self.waiting(ms, "sampling_gap")?,
            Some(Interruption::TrackingExpired) => {
                self.observe(ms, Some(buttons), None)?;
                self.waiting(ms, "tracking_grace_expired")?;
            }
            None => {}
        }
        if !self.continuity.observing() {
            if distance.is_none() { return self.waiting(ms, "standing_tracking_unavailable"); }
            if buttons != NEUTRAL { return self.waiting(ms, "waiting_for_full_release"); }
            self.epoch += 1;
            self.started.get_or_insert(ms);
            self.wait_reason.clear();
            writeln!(self.out, "batch_ready epoch={} ms={ms} deadline_ms={}", self.epoch, self.deadline())?;
            self.out.flush()?;
        }
        self.continuity.record(ms, distance.is_some());
        if buttons == NEUTRAL && distance.is_some() {
            let (since, count) = self.quiet_start.get_or_insert((ms, 0));
            *count += 1;
            self.longest_quiet = self.longest_quiet.max((ms - *since, *count));
        } else { self.quiet_start = None; }
        self.observe(ms, Some(buttons), distance)?;
        if distance.is_some() {
            let since = self.guide_interval_start.get_or_insert(ms);
            if ms - *since >= GUIDE_INTERVAL_MS && !self.suite.complete() {
                *since = ms;
                writeln!(self.out, "batch_guide_check epoch={} remaining_ms={}", self.epoch, self.deadline() - ms)?;
                self.out.flush()?;
            }
        } else {
            self.guide_interval_start = None;
        }
        Ok(())
    }

    fn finish(&mut self, ms: u64, reason: &str) -> io::Result<ExitCode> {
        let (status, code) = if self.suite.complete() {
            ("BATCH_COMPLETE", 0)
        } else if self.started.is_some() {
            if self.continuity.observing() { self.waiting(ms, reason)?; }
            ("BATCH_INCOMPLETE", 3)
        } else { ("BATCH_UNAVAILABLE", 2) };
        self.suite.report(&mut self.out)?;
        if let Some(start) = self.started {
            writeln!(self.out, "setup_ms={start} exercise_elapsed_ms={} longest_tracked_buttons_up_ms={} quiet_samples={} product_cpu=not_measured", ms - start, self.longest_quiet.0, self.longest_quiet.1)?;
        } else { writeln!(self.out, "setup_ms={ms} exercise=not_started product_cpu=not_measured")?; }
        writeln!(self.out, "status={status} reason={reason} epochs={}", self.epoch)?;
        self.out.flush()?;
        Ok(ExitCode::from(code))
    }
}


fn elapsed(start: Instant) -> u64 { start.elapsed().as_millis() as u64 }

fn stop_reason(batch: &Batch<impl Write>, ms: u64) -> Option<&'static str> {
    if batch.suite.complete() { Some("all_cases_observed") }
    else if STOP.load(Ordering::Relaxed) { Some("operator_interrupt") }
    else if ms >= batch.deadline() { Some(if batch.started.is_none() { "startup_deadline" } else { "exercise_deadline" }) }
    else { None }
}

fn pause(start: Instant, batch: &Batch<impl Write>, delay: Duration) {
    sleep(delay.min(Duration::from_millis(batch.deadline().saturating_sub(elapsed(start)))));
}

fn collect_attached(session: &Session, hand: Hand, batch: &mut Batch<impl Write>, start: Instant) -> NativeResult<&'static str> {
    let manifest = manifest_path()?;
    let mut device = Attached::new(session, hand, &manifest)?;
    let result = loop {
        if let Some(reason) = stop_reason(batch, elapsed(start)) { break Ok(reason); }
        let result = device.frame(&mut ProbeLog);
        let ms = elapsed(start);
        if let Some(reason) = stop_reason(batch, ms) { break Ok(reason); }
        match result {
            Ok((buttons, distance)) => batch.sample(ms, buttons, distance)?,
            Err(Fault::Wait(reason)) => batch.waiting(ms, &reason)?,
            Err(fault) => break Err(fault),
        }
        if !batch.suite.complete() { pause(start, batch, if batch.continuity.observing() { POLL } else { RETRY }); }
    };
    if !matches!(result, Err(Fault::Detach(_))) {
        if let Some(input) = device.input { input.report_bindings(&mut batch.out); }
    }
    result
}

pub(super) fn run(hand: Hand) -> ProbeResult<ExitCode> {
    let start = Instant::now();
    let session_id = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos();
    println!("batch_session={}-{} hand={} app_type=Background renderer=none global_override=none startup_ms={STARTUP_MS} exercise_ms={EXERCISE_MS} poll_ms={}", std::process::id(), session_id, match hand { Hand::Left => "left", Hand::Right => "right" }, POLL.as_millis());
    let mut batch = Batch::new(io::stdout().lock());
    #[cfg(windows)]
    if let Err(e) = install_stop_handler() {
        return batch.finish(elapsed(start), &format!("console_interrupt_handler_failed {e}")).map_err(|e| e.to_string());
    }
    let reason = loop {
        if let Some(reason) = stop_reason(&batch, elapsed(start)) { break reason.to_owned(); }
        match Session::attach().and_then(|session| collect_attached(&session, hand, &mut batch, start)) {
            Ok(reason) => break reason.to_owned(),
            Err(Fault::NotInstalled) => break "SteamVR_not_installed".into(),
            Err(Fault::Fatal(reason)) => break reason,
            Err(Fault::Wait(reason) | Fault::Detach(reason)) => {
                batch.waiting(elapsed(start), &reason).map_err(|e| e.to_string())?;
                pause(start, &batch, RETRY);
            }
        }
    };
    batch.finish(elapsed(start), &reason).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_neutral_starts_window_reconnect_requires_neutral_and_keeps_only_finished_cases() {
        let mut batch = Batch::new(Vec::new());
        let t = STARTUP_MS - 1;
        let near = Some(0.08);
        let held = (true, true);
        batch.waiting(0, "NoServerForBackgroundApp").unwrap();
        batch.sample(t - 1000, NEUTRAL, None).unwrap();
        batch.sample(t - 500, held, near).unwrap();
        assert_eq!(batch.deadline(), STARTUP_MS);
        assert!(batch.started.is_none());
        batch.sample(t, NEUTRAL, near).unwrap();
        batch.sample(t + 20, held, near).unwrap();
        batch.sample(t + 60, NEUTRAL, near).unwrap();
        batch.sample(t + 80, (true, false), near).unwrap();
        batch.sample(t + 100, held, near).unwrap();
        batch.waiting(t + 115, "runtime_shutdown").unwrap();
        batch.sample(t + 400, held, near).unwrap();
        batch.sample(t + 460, (false, true), near).unwrap();
        batch.sample(t + 480, NEUTRAL, near).unwrap();
        batch.sample(t + 500, held, near).unwrap();
        batch.sample(t + 710, (false, true), near).unwrap();
        assert_eq!(batch.deadline(), t + EXERCISE_MS);
        batch.sample(t + EXERCISE_MS, NEUTRAL, near).unwrap();
        assert_eq!(batch.finish(t + EXERCISE_MS, "exercise_deadline").unwrap(), ExitCode::from(3));
        let log = String::from_utf8(batch.out).unwrap();
        assert_eq!(log.matches("batch_ready epoch=").count(), 2);
        assert_eq!(log.matches("event=Candidate").count(), 3);
        assert!(!log.contains("event=Released"));
        assert_eq!(log.matches("case_observed=").count(), 1);
        assert!(log.contains("case_observed=brush epoch=1"));
        assert!(log.contains("case=brush status=observed epoch=1"));
        assert!(log.contains("case=ordered_release status=missing"));
        assert!(log.contains("batch_interrupted epoch=1") && log.contains("batch_interrupted epoch=2"));
        assert!(log.contains("exercise_elapsed_ms=240000") && log.contains("status=BATCH_INCOMPLETE"));
    }

    #[test]
    fn readiness_at_startup_expiry_is_not_an_exercise_window() {
        let mut batch = Batch::new(Vec::new());
        batch.sample(STARTUP_MS, NEUTRAL, Some(0.1)).unwrap();
        assert_eq!(stop_reason(&batch, STARTUP_MS), Some("startup_deadline"));
        assert_eq!(batch.finish(STARTUP_MS, "startup_deadline").unwrap(), ExitCode::from(2));
        let log = String::from_utf8(batch.out).unwrap();
        assert!(log.contains("exercise=not_started") && log.contains("status=BATCH_UNAVAILABLE"));
        assert!(!log.contains("batch_ready") && !log.contains("case_observed="));
    }

    #[test]
    fn silent_samples_tick_without_shortening_a_hold_or_extending_the_exercise() {
        let mut batch = Batch::new(Vec::new());
        let near = Some(0.08);
        let start = 7_000;
        for age in (0..=240_100).step_by(100) {
            let buttons = if (100..=6_100).contains(&age) { (true, true) } else { NEUTRAL };
            batch.sample(start + age, buttons, near).unwrap();
        }
        assert_eq!(stop_reason(&batch, start + 239_999), None);
        assert_eq!(stop_reason(&batch, start + 240_000), Some("exercise_deadline"));
        let log = String::from_utf8(batch.out).unwrap();
        let ticks = log.lines().filter(|l| l.starts_with("batch_guide_check")).collect::<Vec<_>>();
        let expected = (1..48).map(|n| format!("batch_guide_check epoch=1 remaining_ms={}", 240_000 - 5_000 * n)).collect::<Vec<_>>();
        assert_eq!(ticks, expected);
        assert!(log.contains("case_observed=hold_limit epoch=1"));
        assert_eq!(log.matches("case_observed=").count(), 1);
    }

    #[test]
    fn guide_requires_neutral_authority_and_restarts_its_interval_after_pose_or_input_loss() {
        let mut batch = Batch::new(Vec::new());
        let near = Some(0.08);
        batch.sample(0, NEUTRAL, None).unwrap();
        batch.sample(6_000, (true, true), near).unwrap();
        let t = 10_000;
        for age in (0..10_000).step_by(100) {
            batch.sample(t + age, NEUTRAL, near).unwrap();
        }
        batch.sample(t + 10_000, NEUTRAL, None).unwrap();
        for age in (10_100..=15_100).step_by(100) {
            batch.sample(t + age, NEUTRAL, near).unwrap();
        }
        batch.waiting(t + 15_120, "input_lost").unwrap();
        batch.sample(t + 25_000, (true, true), near).unwrap();
        batch.sample(t + 25_100, NEUTRAL, None).unwrap();
        for age in (25_200..=30_200).step_by(100) {
            batch.sample(t + age, NEUTRAL, near).unwrap();
        }
        let log = String::from_utf8(batch.out).unwrap();
        let ticks = log.lines().filter(|l| l.starts_with("batch_guide_check")).collect::<Vec<_>>();
        assert_eq!(ticks, [
            "batch_guide_check epoch=1 remaining_ms=235000",
            "batch_guide_check epoch=1 remaining_ms=224900",
            "batch_guide_check epoch=2 remaining_ms=209800",
        ]);
    }

}

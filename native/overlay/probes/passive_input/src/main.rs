use puripuly_heart_voice_input::*;
use std::env;
use std::path::PathBuf;
use std::io::{self, Write};
use std::mem::size_of;
use std::path::Path;
use std::process::ExitCode;
use std::thread::sleep;
use std::time::{Duration, Instant};

const DWELL: Duration = Duration::from_millis(80);

type ProbeResult<T> = Result<T, String>;


mod batch;
mod suite;

fn manifest_path() -> ProbeResult<PathBuf> {
    std::path::absolute(Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../src/puripuly_heart/data/voice_input/actions.json"))
        .map_err(|err| err.to_string())
}

struct ProbeLog;

impl Diagnostics for ProbeLog {
    fn authority(&mut self, a: &Authority<'_>, profile: &str) {
        let input_profile = a.property(vr::ETrackedDeviceProperty_Prop_InputProfilePath_String);
        println!("scene_pid={} compositor_focus_pid={} app_key=steam.app.438100 dashboard=closed controller_index={} controller_type={profile} input_profile={input_profile:?}", a.scene_pid, a.scene_pid, a.controller);
    }

    fn registered(&mut self) {
        println!("action_manifest=accepted default_profile=oculus_touch");
    }

    fn resolved(&mut self, input: &Input<'_>) {
        println!("handles=resolved set={} hand_source={} trigger={} grip={} priority=0", input.set.ulActionSet, input.set.ulRestrictedToDevice, input.trigger, input.grip);
    }
}

trait BindingReport {
    fn report_bindings(&self, out: &mut impl Write);
}

impl BindingReport for Input<'_> {
    fn report_bindings(&self, out: &mut impl Write) {
        for (name, handle) in [("trigger", self.trigger), ("grip", self.grip)] {
            let Some(query) = self.api.GetActionBindingInfo else {
                let _ = writeln!(out, "binding_query action={name} status=unknown reason=method_unavailable");
                continue;
            };
            let mut bindings = [vr::InputBindingInfo_t::default(); 8];
            let mut count = 0;
            let error = unsafe {
                query(handle, bindings.as_mut_ptr(), size_of::<vr::InputBindingInfo_t>() as u32,
                    bindings.len() as u32, &mut count)
            };
            if error != 0 {
                let _ = writeln!(out, "binding_query action={name} status=error error={error}");
            } else if count == 0 {
                let _ = writeln!(out, "binding_query action={name} status=empty count=0");
            } else {
                let rows = (count as usize).min(bindings.len());
                let _ = writeln!(out, "binding_query action={name} status=reported count={count} rows={rows}");
                for b in &bindings[..rows] {
                    let _ = writeln!(out, "binding action={name} device={} source={} mode={} slot={}",
                        String::from_utf8_lossy(bytes(&b.rchDevicePathName)),
                        String::from_utf8_lossy(bytes(&b.rchInputPathName)),
                        String::from_utf8_lossy(bytes(&b.rchModeName)),
                        String::from_utf8_lossy(bytes(&b.rchSlotName)));
                }
            }
        }
    }
}


const SEQUENCE: [Buttons; 5] = [Buttons::Up, Buttons::Trigger, Buttons::Chord, Buttons::Grip, Buttons::Up];

#[derive(Default)]
struct Evidence {
    progress: usize,
    last_valid: Option<Duration>,
    candidate: Option<(Buttons, Duration)>,
    stable: Option<Buttons>,
}

impl Evidence {
    fn observe(&mut self, now: Duration, sample: Option<Buttons>) -> Result<bool, &'static str> {
        if self.last_valid.is_some_and(|last| now - last >= MAX_GAP) {
            return Err("sampling_gap");
        }
        let Some(buttons) = sample else {
            return if self.last_valid.is_some() { Err("action_data_unknown") } else { Ok(false) };
        };
        self.last_valid = Some(now);
        match self.candidate {
            Some((candidate, since)) if candidate == buttons => {
                if now - since < DWELL || self.stable == Some(buttons) {
                    return Ok(false);
                }
            }
            _ => {
                self.candidate = Some((buttons, now));
                return Ok(false);
            }
        }
        self.stable = Some(buttons);
        self.progress = if SEQUENCE.get(self.progress) == Some(&buttons) {
            self.progress + 1
        } else {
            usize::from(buttons == Buttons::Up)
        };
        Ok(self.progress == SEQUENCE.len())
    }
}

fn sample(authority: &Authority<'_>, input: &mut Input<'_>, limit: Duration) -> ProbeResult<bool> {
    let start = Instant::now();
    let mut previous = None;
    let mut evidence = Evidence::default();
    println!("operator: keep VRChat focused; hold each step about half a second: both up, Trigger only, both down, Grip only, both up");
    println!("operator: keep second hand idle during the sequence and note any VRChat overlap separately");
    while start.elapsed() < limit {
        authority.check()?;
        let (trigger, grip) = input.update(authority.controller)?;
        authority.check()?;
        let now = start.elapsed();
        let buttons = Buttons::from_actions(trigger, grip);
        let complete = evidence.observe(now, buttons)
            .map_err(|reason| format!("{reason} elapsed_ms={} trigger={trigger:?} grip={grip:?}", now.as_millis()))?;
        let observation = (trigger, grip);
        if previous != Some(observation) {
            let chord = match buttons {
                Some(Buttons::Chord) => "DOWN",
                Some(_) => "UP",
                None => "UNKNOWN",
            };
            println!("elapsed_ms={} trigger={trigger:?} grip={grip:?} chord={chord}", now.as_millis());
            previous = Some(observation);
        }
        if complete {
            return Ok(now < limit);
        }
        sleep(POLL);
    }
    Ok(false)
}

fn finish_sampling(
    out: &mut impl Write,
    result: ProbeResult<bool>,
    input: &Input<'_>,
    scene_pid: u32,
    hand: &str,
) -> ExitCode {
    let status = match result {
        Ok(true) => {
            let _ = writeln!(out, "status=ORDERED_ACTION_SEQUENCE_OBSERVED scene_pid={scene_pid} hand={hand} correlate_with_physical_operator=true");
            ExitCode::SUCCESS
        }
        Ok(false) => {
            let _ = writeln!(out, "status=INCOMPLETE timed_out=true");
            ExitCode::from(3)
        }
        Err(reason) => {
            let _ = writeln!(out, "status=INTERRUPTED chord=UNKNOWN reason={reason}");
            ExitCode::from(4)
        }
    };
    let _ = out.flush();
    input.report_bindings(out);
    status
}

const USAGE: &str = "usage: puripuly-passive-input-probe --help | --preflight | --batch left|right | left|right [seconds=45, max=120]";

fn run() -> ProbeResult<ExitCode> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.as_slice() == ["--help"] {
        println!("{USAGE}\n--batch: wait up to 10 minutes for neutral focused input; then observe up to 4 minutes");
        return Ok(ExitCode::SUCCESS);
    }
    if let [flag, hand] = args.as_slice() {
        if flag == "--batch" {
            match hand.as_str() {
                "left" => return batch::run(gesture::Hand::Left),
                "right" => return batch::run(gesture::Hand::Right),
                _ => {}
            }
        }
    }
    if args.as_slice() == ["--preflight"] {
        let _session = Session::attach()?;
        println!("status=RUNTIME_ATTACHABLE app_type=Background actions_not_enrolled=true");
        return Ok(ExitCode::SUCCESS);
    }
    let (hand, seconds) = match args.as_slice() {
        [hand] => (hand.as_str(), 45),
        [hand, seconds] => (hand.as_str(), seconds.parse::<u64>().unwrap_or_default()),
        _ => ("", 0),
    };
    let selected = match hand {
        "left" => gesture::Hand::Left,
        "right" => gesture::Hand::Right,
        _ => { eprintln!("{USAGE}"); return Ok(ExitCode::from(64)); }
    };
    if !(1..=120).contains(&seconds) {
        eprintln!("{USAGE}");
        return Ok(ExitCode::from(64));
    }
    let session = Session::attach()?;
    println!("app_type=Background hand={hand} window_seconds={seconds} renderer=none global_override=none");
    let authority = Authority::establish(&session, controller_role(selected), &mut ProbeLog)?;
    authority.check()?;
    let mut input = Input::setup(&session, selected, &manifest_path()?, &mut ProbeLog)?;
    let result = sample(&authority, &mut input, Duration::from_secs(seconds));
    Ok(finish_sampling(&mut io::stdout().lock(), result, &input, authority.scene_pid, hand))
}

fn main() -> ExitCode {
    match run() {
        Ok(status) => status,
        Err(reason) => {
            println!("status=UNAVAILABLE chord=UNKNOWN reason={reason}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn binding_error_then_empty(
        action: u64,
        _bindings: *mut vr::InputBindingInfo_t,
        _row_size: u32,
        _capacity: u32,
        count: *mut u32,
    ) -> vr::EVRInputError {
        if action == 1 {
            vr::EVRInputError_VRInputError_NoData
        } else {
            unsafe { *count = 0 };
            vr::EVRInputError_VRInputError_None
        }
    }

    fn receipt(api: &vr::VR_IVRInput_FnTable, result: ProbeResult<bool>) -> (ExitCode, String) {
        let input = Input { api, set: Default::default(), trigger: 1, grip: 2, haptic: 3 };
        let mut output = Vec::new();
        let status = finish_sampling(&mut output, result, &input, 12, "left");
        (status, String::from_utf8(output).unwrap())
    }

    #[test]
    fn persistent_inactivity_reports_both_binding_results_without_changing_timeout() {
        let mut evidence = Evidence::default();
        let inactive = Buttons::from_actions(Digital::Up, Digital::Inactive);
        for ms in (0..2000).step_by(20) {
            assert!(!evidence.observe(Duration::from_millis(ms), inactive).unwrap());
        }
        let api = vr::VR_IVRInput_FnTable {
            GetActionBindingInfo: Some(binding_error_then_empty),
            ..Default::default()
        };
        let (code, log) = receipt(&api, Ok(false));
        assert_eq!(code, ExitCode::from(3));
        assert!(log.starts_with("status=INCOMPLETE timed_out=true\n"));
        assert!(log.contains("binding_query action=trigger status=error error=13\n"));
        assert!(log.contains("binding_query action=grip status=empty count=0\n"));
    }

    #[test]
    fn an_update_error_still_reports_unknown_binding_info_for_each_action() {
        let api = vr::VR_IVRInput_FnTable::default();
        let (code, log) = receipt(&api, Err("UpdateActionState error=13".into()));
        assert_eq!(code, ExitCode::from(4));
        assert!(log.starts_with("status=INTERRUPTED chord=UNKNOWN reason=UpdateActionState error=13\n"));
        assert!(log.contains("binding_query action=trigger status=unknown reason=method_unavailable\n"));
        assert!(log.contains("binding_query action=grip status=unknown reason=method_unavailable\n"));
    }

    fn dwell(evidence: &mut Evidence, start_ms: u64, buttons: Buttons) -> bool {
        assert!(!evidence.observe(Duration::from_millis(start_ms), Some(buttons)).unwrap());
        evidence.observe(Duration::from_millis(start_ms) + DWELL, Some(buttons)).unwrap()
    }

    #[test]
    fn observes_only_a_complete_ordered_sequence_after_neutral() {
        let mut evidence = Evidence::default();
        assert!(!dwell(&mut evidence, 0, Buttons::Chord));
        assert!(!dwell(&mut evidence, 100, Buttons::Grip));
        assert!(!dwell(&mut evidence, 200, Buttons::Up));
        assert!(!dwell(&mut evidence, 300, Buttons::Chord));
        assert!(!dwell(&mut evidence, 400, Buttons::Grip));
        assert!(!dwell(&mut evidence, 500, Buttons::Up));
        assert!(!dwell(&mut evidence, 600, Buttons::Trigger));
        assert!(!dwell(&mut evidence, 700, Buttons::Chord));
        assert!(!dwell(&mut evidence, 800, Buttons::Grip));
        let complete = dwell(&mut evidence, 900, Buttons::Up);
        let api = vr::VR_IVRInput_FnTable {
            GetActionBindingInfo: Some(binding_error_then_empty),
            ..Default::default()
        };
        let (code, log) = receipt(&api, Ok(complete));
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(log.starts_with("status=ORDERED_ACTION_SEQUENCE_OBSERVED "));
        assert!(log.contains("binding_query action=trigger status=error error=13\n"));
        assert!(log.contains("binding_query action=grip status=empty count=0\n"));
    }

    #[test]
    fn inactive_half_of_a_chord_is_not_a_release() {
        let mut evidence = Evidence::default();
        assert!(!dwell(&mut evidence, 0, Buttons::Up));
        assert!(!dwell(&mut evidence, 100, Buttons::Trigger));
        assert!(!dwell(&mut evidence, 200, Buttons::Chord));
        let unknown = Buttons::from_actions(Digital::Inactive, Digital::Down);
        assert_eq!(evidence.observe(Duration::from_millis(300), unknown), Err("action_data_unknown"));
    }

    #[test]
    fn an_unsampled_interval_cannot_end_with_a_successful_release() {
        let mut evidence = Evidence::default();
        assert!(!dwell(&mut evidence, 0, Buttons::Up));
        assert!(!dwell(&mut evidence, 100, Buttons::Trigger));
        assert!(!dwell(&mut evidence, 200, Buttons::Chord));
        assert!(!dwell(&mut evidence, 300, Buttons::Grip));
        assert_eq!(evidence.observe(Duration::from_millis(500), Some(Buttons::Up)), Err("sampling_gap"));
    }
}

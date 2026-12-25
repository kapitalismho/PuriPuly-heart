use std::cell::OnceCell;

use tokio::time::{sleep_until, Instant};
use windows::{
    core::{Owned, Result},
    Win32::System::Threading::{
        CancelWaitableTimer, CreateWaitableTimerExW, SetWaitableTimer,
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS,
    },
};

use crate::win_wait::ObjectWait;

#[derive(Default)]
pub(super) struct CaptionTimer(OnceCell<Option<ObjectWait>>);

impl CaptionTimer {
    fn create() -> Result<ObjectWait> {
        let handle = unsafe {
            Owned::new(CreateWaitableTimerExW(
                None,
                None,
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_ALL_ACCESS.0,
            )?)
        };
        ObjectWait::new(handle)
    }

    pub async fn wait(&mut self, deadline: Instant, precise: bool) {
        if precise {
            if let Some(timer) = self.0.get_or_init(|| Self::create().ok()) {
                loop {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return;
                    }
                    let due = -(remaining.as_nanos().div_ceil(100) as i64);
                    if unsafe { SetWaitableTimer(*timer.handle, &due, 0, None, None, false) }.is_err() {
                        break;
                    }
                    timer.arm(None);
                    let mut active = ActiveTimer(Some(timer));
                    timer.result().await;
                    active.0 = None;
                }
            }
        }
        sleep_until(deadline).await;
    }
}

struct ActiveTimer<'a>(Option<&'a ObjectWait>);

impl Drop for ActiveTimer<'_> {
    fn drop(&mut self) {
        if let Some(timer) = self.0 {
            unsafe {
                let _ = CancelWaitableTimer(*timer.handle);
            }
            timer.cancel();
        }
    }
}

#[cfg(test)]
#[tokio::test]
async fn interrupted_motion_wait_cannot_release_a_later_frame() {
    use futures_util::FutureExt;
    use std::time::Duration;

    let mut timer = CaptionTimer::default();
    let interrupted = Instant::now() + Duration::from_secs(1);
    assert!(timer.wait(interrupted, true).now_or_never().is_none());
    let next = Instant::now() + Duration::from_millis(25);
    timer.wait(next, true).await;
    assert!(Instant::now() >= next);
}

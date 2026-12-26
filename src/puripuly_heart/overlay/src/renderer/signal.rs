use crate::presentation::{ReadinessCancellation, ReadinessOutcome};
use crate::runtime_diagnostics::NativeFailure;
use crate::win_wait::ObjectWait;
use std::cell::Cell;
use windows::{
    core::{Interface, Owned, Result},
    Win32::{
        Foundation::{FILETIME, WAIT_OBJECT_0, WAIT_TIMEOUT},
        Graphics::Direct3D11::{
            ID3D11Device, ID3D11DeviceContext, ID3D11DeviceContext3, D3D11_CONTEXT_TYPE_ALL,
        },
        System::Threading::CreateEventW,
    },
};

#[derive(Clone, Copy, PartialEq)]
enum Fence {
    Idle,
    Waiting,
    TimedOut,
}

pub(super) struct Signal {
    context: ID3D11DeviceContext3,
    device: ID3D11Device,
    event: ObjectWait,
    fence: Cell<Fence>,
}

impl Signal {
    pub fn new(context: &ID3D11DeviceContext) -> Result<Self> {
        Ok(Self {
            device: unsafe { context.GetDevice()? },
            context: context.cast()?,
            event: gpu_event()?,
            fence: Cell::new(Fence::Idle),
        })
    }

    pub fn pending(&self) -> bool {
        self.fence.get() != Fence::Idle
    }

    pub async fn ready(&self, stop: &ReadinessCancellation) -> ReadinessOutcome {
        if stop.is_cancelled() {
            return ReadinessOutcome::Cancelled;
        }
        let previous = self.fence.replace(Fence::Waiting);
        if previous != Fence::Waiting {
            self.event.arm(Some(&GPU_TIMEOUT));
        }
        if previous == Fence::Idle {
            unsafe {
                self.context
                    .Flush1(D3D11_CONTEXT_TYPE_ALL, Some(*self.event.handle));
            }
        }
        let result = self.event.result().await;
        self.fence.set(Fence::Idle);
        if let Err(error) = unsafe { self.device.GetDeviceRemovedReason() } {
            return ReadinessOutcome::NativeFailed(NativeFailure::new(
                "gpu_event_wait", Some(error.code().0),
            ));
        }
        match result {
            WAIT_OBJECT_0 if stop.is_cancelled() => ReadinessOutcome::Cancelled,
            WAIT_OBJECT_0 => ReadinessOutcome::Ready,
            WAIT_TIMEOUT => {
                self.fence.set(Fence::TimedOut);
                ReadinessOutcome::TimedOut
            }
            _ => ReadinessOutcome::Failed,
        }
    }
}

const RELATIVE_50_MS: i64 = -50 * 10_000;
const GPU_TIMEOUT: FILETIME = FILETIME {
    dwLowDateTime: RELATIVE_50_MS as u32,
    dwHighDateTime: (RELATIVE_50_MS >> 32) as u32,
};

fn gpu_event() -> Result<ObjectWait> {
    ObjectWait::new(unsafe { Owned::new(CreateEventW(None, false, false, None)?) })
}

#[cfg(test)]
#[tokio::test]
async fn one_signal_cannot_release_two_draws() -> Result<()> {
    use windows::Win32::System::Threading::SetEvent;

    let event = gpu_event()?;
    unsafe { SetEvent(*event.handle)? };
    event.arm(Some(&GPU_TIMEOUT));
    assert_eq!(event.result().await, WAIT_OBJECT_0);
    event.arm(Some(&GPU_TIMEOUT));
    assert_eq!(event.result().await, WAIT_TIMEOUT);
    Ok(())
}

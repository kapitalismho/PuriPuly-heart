use std::{
    ffi::c_void,
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
};

use futures_util::FutureExt;
use tokio::sync::Notify;
use windows::{
    core::{Owned, Result},
    Win32::{
        Foundation::{FILETIME, HANDLE, WAIT_EVENT},
        System::Threading::{
            CloseThreadpoolWait, CreateThreadpoolWait, SetThreadpoolWait,
            WaitForThreadpoolWaitCallbacks, PTP_CALLBACK_INSTANCE, PTP_WAIT,
        },
    },
};

pub(crate) struct ObjectWait {
    pub handle: Owned<HANDLE>,
    wait: PTP_WAIT,
    completion: Arc<Completion>,
}

#[derive(Default)]
struct Completion {
    result: AtomicU32,
    done: Notify,
}

unsafe extern "system" fn complete(
    _: PTP_CALLBACK_INSTANCE,
    context: *mut c_void,
    _: PTP_WAIT,
    result: u32,
) {
    let completion = unsafe { &*context.cast::<Completion>() };
    completion.result.store(result, Ordering::Release);
    completion.done.notify_one();
}

impl ObjectWait {
    pub fn new(handle: Owned<HANDLE>) -> Result<Self> {
        let completion = Arc::new(Completion::default());
        let context = Arc::as_ptr(&completion).cast_mut().cast();
        let wait = unsafe { CreateThreadpoolWait(Some(complete), Some(context), None)? };
        Ok(Self { handle, wait, completion })
    }

    pub fn arm(&self, timeout: Option<&FILETIME>) {
        unsafe { SetThreadpoolWait(self.wait, Some(*self.handle), timeout.map(std::ptr::from_ref)) };
    }

    pub async fn result(&self) -> WAIT_EVENT {
        self.completion.done.notified().await;
        WAIT_EVENT(self.completion.result.load(Ordering::Acquire))
    }

    pub fn cancel(&self) {
        unsafe {
            SetThreadpoolWait(self.wait, None, None);
            WaitForThreadpoolWaitCallbacks(self.wait, true);
        }
        let _ = self.completion.done.notified().now_or_never();
    }
}

impl Drop for ObjectWait {
    fn drop(&mut self) {
        self.cancel();
        unsafe { CloseThreadpoolWait(self.wait) };
    }
}

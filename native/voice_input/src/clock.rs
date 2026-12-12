use std::io;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn QueryPerformanceFrequency(frequency: *mut i64) -> i32;
    fn QueryPerformanceCounter(counter: *mut i64) -> i32;
}

pub struct Clock {
    origin_ms: u64,
    #[cfg(windows)]
    frequency: u64,
}

impl Clock {
    pub fn start() -> io::Result<Self> {
        #[cfg(windows)]
        let frequency = {
            let mut value = 0;
            if unsafe { QueryPerformanceFrequency(&mut value) } == 0 || value <= 0 {
                return Err(io::Error::other("QPC frequency unavailable"));
            }
            value as u64
        };
        let mut clock = Self { origin_ms: 0, #[cfg(windows)] frequency };
        clock.origin_ms = clock.absolute_ms()?;
        Ok(clock)
    }

    #[cfg(windows)]
    fn absolute_ms(&self) -> io::Result<u64> {
        let mut ticks = 0;
        if unsafe { QueryPerformanceCounter(&mut ticks) } == 0 || ticks < 0 {
            return Err(io::Error::other("QPC counter unavailable"));
        }
        Ok(((ticks as u128 * 1000) / u128::from(self.frequency)) as u64)
    }

    #[cfg(unix)]
    fn absolute_ms(&self) -> io::Result<u64> {
        let mut t = std::mem::MaybeUninit::uninit();
        if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, t.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let t = unsafe { t.assume_init() };
        Ok(t.tv_sec as u64 * 1000 + t.tv_nsec as u64 / 1_000_000)
    }

    pub fn sample(&self) -> io::Result<(u64, u64)> {
        let absolute = self.absolute_ms()?;
        let elapsed = absolute.checked_sub(self.origin_ms)
            .ok_or_else(|| io::Error::other("monotonic clock predates launch"))?;
        Ok((elapsed, absolute))
    }
}

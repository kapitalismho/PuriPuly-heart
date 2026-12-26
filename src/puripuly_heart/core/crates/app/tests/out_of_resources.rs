use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use windows::Win32::Foundation::{ERROR_NO_SYSTEM_RESOURCES, STATUS_INSUFFICIENT_RESOURCES};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
use windows::core::PCWSTR;

type Pointer = *mut c_void;
type Control = unsafe extern "system" fn(
    Pointer,
    Pointer,
    Pointer,
    Pointer,
    Pointer,
    u32,
    Pointer,
    u32,
    Pointer,
    u32,
) -> i32;
type Take = unsafe extern "system" fn(Pointer, Pointer, u32, *mut u32, u32, i32) -> i32;
type Post = unsafe extern "system" fn(Pointer, u32, usize, Pointer) -> i32;

unsafe extern "system" {
    fn SetLastError(code: u32);
}

struct Call {
    name: &'static CStr,
    real: AtomicUsize,
    refusals: AtomicI32,
}

impl Call {
    const fn new(name: &'static CStr) -> Self {
        Self {
            name,
            real: AtomicUsize::new(0),
            refusals: AtomicI32::new(0),
        }
    }

    fn refused(&self) -> bool {
        self.refusals
            .try_update(SeqCst, SeqCst, |left| (left > 0).then(|| left - 1))
            .is_ok()
    }
}

static WATCH: Call = Call::new(c"NtDeviceIoControlFile");
static TAKE: Call = Call::new(c"GetQueuedCompletionStatusEx");
static POST: Call = Call::new(c"PostQueuedCompletionStatus");
const WATCH_SOCKET: u32 = 0x0001_2024;

unsafe extern "system" fn watch(
    file: Pointer,
    event: Pointer,
    routine: Pointer,
    context: Pointer,
    status: Pointer,
    code: u32,
    input: Pointer,
    input_length: u32,
    output: Pointer,
    output_length: u32,
) -> i32 {
    if code == WATCH_SOCKET && WATCH.refused() {
        return STATUS_INSUFFICIENT_RESOURCES.0;
    }
    unsafe {
        std::mem::transmute::<usize, Control>(WATCH.real.load(SeqCst))(
            file,
            event,
            routine,
            context,
            status,
            code,
            input,
            input_length,
            output,
            output_length,
        )
    }
}

unsafe extern "system" fn take(
    port: Pointer,
    entries: Pointer,
    count: u32,
    taken: *mut u32,
    timeout: u32,
    alertable: i32,
) -> i32 {
    unsafe {
        if TAKE.refused() {
            SetLastError(ERROR_NO_SYSTEM_RESOURCES.0);
            return 0;
        }
        std::mem::transmute::<usize, Take>(TAKE.real.load(SeqCst))(
            port, entries, count, taken, timeout, alertable,
        )
    }
}

unsafe extern "system" fn post(port: Pointer, bytes: u32, key: usize, overlapped: Pointer) -> i32 {
    unsafe {
        if POST.refused() {
            SetLastError(ERROR_NO_SYSTEM_RESOURCES.0);
            return 0;
        }
        std::mem::transmute::<usize, Post>(POST.real.load(SeqCst))(port, bytes, key, overlapped)
    }
}

unsafe fn stand_in_for(call: &Call, stand_in: usize) {
    unsafe {
        let base = GetModuleHandleW(PCWSTR::null()).unwrap().0 as *const u8;
        let header = base.add(base.add(0x3c).cast::<i32>().read() as usize);
        let imports = header.add(24 + 112 + 8).cast::<u32>().read() as usize;
        let mut library = base.add(imports).cast::<[u32; 5]>();
        while (*library)[3] != 0 {
            let mut name = base.add((*library)[0] as usize).cast::<u64>();
            let mut slot = base.add((*library)[4] as usize).cast::<usize>().cast_mut();
            while *name != 0 {
                if *name >> 63 == 0
                    && CStr::from_ptr(base.add(*name as usize + 2).cast()) == call.name
                {
                    call.real.store(slot.read(), SeqCst);
                    let mut before = Default::default();
                    VirtualProtect(slot.cast(), 8, PAGE_READWRITE, &mut before).unwrap();
                    slot.write(stand_in);
                    return;
                }
                name = name.add(1);
                slot = slot.add(1);
            }
            library = library.add(1);
        }
    }
    panic!("{:?} is not imported", call.name);
}

async fn answer(listener: TcpListener) {
    loop {
        let (mut line, _) = listener.accept().await.unwrap();
        tokio::spawn(async move {
            let mut word = [0; 5];
            while line.read_exact(&mut word).await.is_ok() {
                line.write_all(&word).await.unwrap();
            }
        });
    }
}

async fn talk(line: &mut TcpStream) {
    let mut word = [0; 5];
    line.write_all(b"hello").await.unwrap();
    line.read_exact(&mut word).await.unwrap();
    assert_eq!(&word, b"hello");
}

async fn hear_a_caller_that_nothing_else_announces() {
    let listener = loop {
        std::thread::sleep(Duration::from_millis(50));
        WATCH.refusals.store(1, SeqCst);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        if WATCH.refusals.load(SeqCst) == 0 {
            break listener;
        }
    };
    let address = listener.local_addr().unwrap();
    let caller = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        std::net::TcpStream::connect(address).unwrap()
    });
    listener.accept().await.unwrap();
    caller.join().unwrap();
}

async fn talk_while_windows_refuses() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(answer(listener));
    let mut old = TcpStream::connect(address).await.unwrap();
    talk(&mut old).await;
    for call in [&WATCH, &TAKE, &POST] {
        for refusals in [1, 1, 1, 1, 1, 1, 1, 1, 20] {
            tokio::time::sleep(Duration::from_millis(5)).await;
            call.refusals.store(refusals, SeqCst);
            let mut new = TcpStream::connect(address).await.unwrap();
            talk(&mut new).await;
            while call.refusals.load(SeqCst) > 0 {
                talk(&mut old).await;
                tokio::time::sleep(Duration::from_millis(1)).await;
                tokio::spawn(async {}).await.unwrap();
            }
        }
    }
}

#[test]
fn connections_survive_a_moment_without_system_resources() {
    unsafe {
        stand_in_for(&WATCH, watch as *const () as usize);
        stand_in_for(&TAKE, take as *const () as usize);
        stand_in_for(&POST, post as *const () as usize);
    }
    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || {
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            hear_a_caller_that_nothing_else_announces().await;
            talk_while_windows_refuses().await;
        });
        done.send(()).unwrap();
    });
    finished
        .recv_timeout(Duration::from_secs(30))
        .expect("the connections stopped");
}

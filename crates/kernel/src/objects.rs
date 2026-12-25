use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use xenrust_cpu::{CpuContext, GuestMemory};
use xenrust_xex::TlsInfo;

/// Common NTSTATUS values used by Xbox 360 kernel exports.
pub mod status {
    pub const SUCCESS: u32 = 0x0000_0000;
    pub const USER_APC: u32 = 0x0000_00C0;
    pub const TIMEOUT: u32 = 0x0000_0102;
    pub const PENDING: u32 = 0x0000_0103;
    pub const NO_MORE_FILES: u32 = 0x8000_0006;
    pub const FILE_IS_A_DIRECTORY: u32 = 0xC000_00BA;
    pub const UNSUCCESSFUL: u32 = 0xC000_0001;
    pub const NOT_IMPLEMENTED: u32 = 0xC000_0002;
    pub const INVALID_HANDLE: u32 = 0xC000_0008;
    pub const INVALID_PARAMETER: u32 = 0xC000_000D;
    pub const NO_SUCH_FILE: u32 = 0xC000_000F;
    pub const END_OF_FILE: u32 = 0xC000_0011;
    pub const NOT_SUPPORTED: u32 = 0xC000_00BB;
    pub const NO_MEMORY: u32 = 0xC000_0017;
    pub const OBJECT_NAME_NOT_FOUND: u32 = 0xC000_0034;
    pub const OBJECT_NAME_COLLISION: u32 = 0xC000_0035;
    pub const OBJECT_PATH_NOT_FOUND: u32 = 0xC000_003A;
    pub const CANCELLED: u32 = 0xC000_0120;
}

/// Recursive mutant (mutex) kernel object.
pub struct KernelMutant {
    state: Mutex<(u32, i32)>, // (owner_tid, recursion_count)
    cv: Condvar,
}

impl KernelMutant {
    pub fn new(initial_owner: Option<u32>) -> Self {
        let init = match initial_owner {
            Some(tid) => (tid, 1),
            None => (0, 0),
        };
        Self {
            state: Mutex::new(init),
            cv: Condvar::new(),
        }
    }

    pub fn acquire(&self, tid: u32, timeout: Option<Duration>) -> u32 {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.1 == 0 || s.0 == tid {
            s.0 = tid;
            s.1 += 1;
            return status::SUCCESS;
        }
        if timeout == Some(Duration::ZERO) {
            return status::TIMEOUT;
        }
        match timeout {
            Some(dur) => {
                let (mut guard, _) = self
                    .cv
                    .wait_timeout_while(s, dur, |st| st.1 > 0 && st.0 != tid)
                    .unwrap_or_else(|e| e.into_inner());
                if guard.1 == 0 || guard.0 == tid {
                    guard.0 = tid;
                    guard.1 += 1;
                    status::SUCCESS
                } else {
                    status::TIMEOUT
                }
            }
            None => {
                let mut guard = self
                    .cv
                    .wait_while(s, |st| st.1 > 0 && st.0 != tid)
                    .unwrap_or_else(|e| e.into_inner());
                guard.0 = tid;
                guard.1 += 1;
                status::SUCCESS
            }
        }
    }

    pub fn release(&self) -> i32 {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let prev = s.1;
        if s.1 > 0 {
            s.1 -= 1;
            if s.1 == 0 {
                s.0 = 0;
                self.cv.notify_one();
            }
        }
        prev
    }
}

/// Metadata for a guest thread (`X_KPCR` + `X_KTHREAD` + stack + TLS).
#[derive(Clone)]
pub struct KernelThread {
    pub thread_id: u32,
    pub pcr_addr: u32,
    pub kthread_addr: u32,
    pub stack_limit: u32,
    pub stack_base: u32,
    pub tls_static_addr: u32,
    pub tls_dynamic_addr: u32,
    pub xapi_startup: u32,
    pub start_addr: u32,
    pub start_param: u32,
    pub suspended: bool,
    pub started: bool,
    pub terminated: bool,
    pub priority: i32,
    pub affinity: u32,
}

impl std::fmt::Debug for KernelThread {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KernelThread")
            .field("thread_id", &self.thread_id)
            .field("start_addr", &format_args!("0x{:08X}", self.start_addr))
            .field("xapi_startup", &format_args!("0x{:08X}", self.xapi_startup))
            .field("suspended", &self.suspended)
            .field("started", &self.started)
            .field("terminated", &self.terminated)
            .finish()
    }
}

/// Open file handle backed by VFS/ISO or virtual directory listing.
#[derive(Debug, Clone)]
pub struct KernelFile {
    pub guest_path: String,
    pub iso_path: Option<String>,
    pub is_dir: bool,
    pub size: u64,
    pub cursor: u64,
    pub dir_entries: Vec<String>,
    pub dir_cursor: usize,
    /// The pattern the search began with; empty for all files.
    pub dir_mask: String,
    /// Set for a file in a host save folder (`save:\...`), which the game may also write.
    pub host_path: Option<std::path::PathBuf>,
}

impl KernelFile {
    /// The size now: a host save file may have grown since it was opened.
    pub fn current_size(&self) -> u64 {
        self.host_path
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok())
            .map_or(self.size, |m| m.len())
    }
}

/// Notification listener (`XamNotifyCreateListener`).
#[derive(Debug, Default)]
pub struct NotifyListener {
    pub areas: u64,
    pub queue: Vec<(u32, u32)>,
    /// Notification event the listener handle waits on: signalled while `queue` is not empty.
    pub event: u32,
}

impl NotifyListener {
    /// Queues `(id, data)` when the listener's area mask covers the id's area (`id >> 25`).
    pub fn push(&mut self, id: u32, data: u32) {
        if self.areas & (1 << ((id >> 25) & 0x3F)) != 0 {
            self.queue.push((id, data));
        }
    }

    /// `XNotifyGetNext`: the oldest notification, or the oldest with `match_id` when it is not 0.
    pub fn pop(&mut self, match_id: u32) -> Option<(u32, u32)> {
        let i = self
            .queue
            .iter()
            .position(|&(id, _)| match_id == 0 || id == match_id)?;
        Some(self.queue.remove(i))
    }
}

/// Any kernel object stored in the global handle table.
#[derive(Clone)]
pub enum KernelObject {
    /// Event, semaphore or mutant: the guest `DISPATCHER_HEADER` the dispatcher signals.
    Dispatcher(u32),
    Thread(Arc<Mutex<KernelThread>>),
    File(Arc<Mutex<KernelFile>>),
    NotifyListener(Arc<Mutex<NotifyListener>>),
    Enumerator(Arc<Mutex<u32>>),
    /// A content enumerator with packages to list: the `XCONTENT_DATA` left, last first.
    ContentEnumerator(Arc<Mutex<Vec<[u8; crate::content::CONTENT_DATA_SIZE]>>>),
    SymbolicLink(String),
}

/// Thread-safe handle table (`0x8000_0004`, `0x8000_0008`, ...).
pub struct HandleTable {
    next_handle: u32,
    entries: BTreeMap<u32, KernelObject>,
}

impl Default for HandleTable {
    fn default() -> Self {
        Self::new()
    }
}

impl HandleTable {
    pub fn new() -> Self {
        Self {
            next_handle: 0x8000_0004,
            entries: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, obj: KernelObject) -> u32 {
        let h = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(4);
        self.entries.insert(h, obj);
        h
    }

    pub fn get(&self, handle: u32) -> Option<&KernelObject> {
        self.entries.get(&handle)
    }

    pub fn remove(&mut self, handle: u32) -> bool {
        self.entries.remove(&handle).is_some()
    }

    pub fn notify_listeners(&self) -> impl Iterator<Item = &Arc<Mutex<NotifyListener>>> {
        self.entries.values().filter_map(|o| match o {
            KernelObject::NotifyListener(l) => Some(l),
            _ => None,
        })
    }
}

/// Allocates and initializes `X_KPCR` (`r13`), `X_KPRCB`, `X_KTHREAD`, static/dynamic TLS,
/// and guest stack matching Xenia's exact field offsets.
#[allow(clippy::too_many_arguments)]
pub fn setup_guest_thread(
    mem: &GuestMemory,
    thread_id: u32,
    stack_size: u32,
    tls_info: Option<TlsInfo>,
    xapi_startup: u32,
    start_addr: u32,
    start_param: u32,
    suspended: bool,
) -> Result<KernelThread, xenrust_cpu::MemoryError> {
    let (stack_limit, stack_base) = mem.alloc_stack(stack_size.max(0x4_0000))?;
    let pcr_addr = mem.alloc_system(0x2D8, 0x100)?;
    let kthread_addr = mem.alloc_system(0xAB0, 0x100)?;

    let (tls_raw_addr, tls_data_size, tls_raw_size, tls_slot_count) = match tls_info {
        Some(t) => (
            t.raw_data_address,
            t.data_size,
            t.raw_data_size,
            t.slot_count.max(1024),
        ),
        None => (0, 0, 0, 1024),
    };
    let tls_static_size = tls_data_size.max(0x100);
    let tls_total_size = tls_static_size + tls_slot_count * 4;
    let tls_static_addr = mem.alloc_system(tls_total_size, 0x100)?;
    let tls_dynamic_addr = tls_static_addr + tls_static_size;

    if tls_raw_addr != 0 && tls_raw_size > 0 {
        let raw = mem.read_bytes(tls_raw_addr, tls_raw_size as usize);
        mem.write_bytes(tls_static_addr, &raw)?;
    }

    // Populate X_KPCR (offsets from Xenia xthread.cc)
    mem.write_be_u32(pcr_addr, tls_static_addr); // +0x000 tls_ptr
    mem.write_be_u64(pcr_addr + 0x030, u64::from(pcr_addr)); // +0x030 pcr_ptr
    mem.write_be_u32(pcr_addr + 0x070, stack_base); // +0x070 stack_base_ptr
    mem.write_be_u32(pcr_addr + 0x074, stack_limit); // +0x074 stack_end_ptr
    mem.write_be_u32(pcr_addr + 0x100, kthread_addr); // +0x100 prcb.current_thread
    mem.write_u8(pcr_addr + 0x10C, (thread_id % 6) as u8); // +0x10C prcb.current_cpu
    mem.write_be_u32(pcr_addr + 0x110, 1 << (thread_id % 6)); // +0x110 prcb.processor_mask
    mem.write_be_u32(pcr_addr + 0x2A8, pcr_addr + 0x100); // +0x2A8 prcb

    // Populate X_KTHREAD (offsets from Xenia xthread.cc)
    mem.write_be_u32(kthread_addr + 0x05C, stack_base);
    mem.write_be_u32(kthread_addr + 0x060, stack_limit);
    mem.write_be_u32(kthread_addr + 0x064, stack_base.saturating_sub(240));
    mem.write_be_u32(kthread_addr + 0x068, tls_dynamic_addr);
    mem.write_be_u32(kthread_addr + 0x0D0, stack_limit);
    mem.write_be_u32(kthread_addr + 0x14C, thread_id);
    mem.write_be_u32(kthread_addr + 0x150, start_addr);
    // Waiting on a thread waits on its KTHREAD header, signaled when the thread exits.
    crate::dispatcher::write_header(mem, kthread_addr, crate::dispatcher::kind::THREAD, 0);

    Ok(KernelThread {
        thread_id,
        pcr_addr,
        kthread_addr,
        stack_limit,
        stack_base,
        tls_static_addr,
        tls_dynamic_addr,
        xapi_startup,
        start_addr,
        start_param,
        suspended,
        started: false,
        terminated: false,
        priority: 0,
        affinity: 0x3F,
    })
}

/// Initializes a `CpuContext` for running `thread` starting at `xapi_startup` (if non-zero)
/// or directly at `thread.start_addr`.
pub fn init_thread_context(ctx: &mut CpuContext, thread: &KernelThread) {
    ctx.r[1] = u64::from(thread.stack_base - 0x100);
    if thread.xapi_startup != 0 {
        ctx.r[3] = u64::from(thread.start_addr);
        ctx.r[4] = u64::from(thread.start_param);
        ctx.pc = thread.xapi_startup;
    } else {
        ctx.r[3] = u64::from(thread.start_param);
        ctx.pc = thread.start_addr;
    }
    ctx.r[13] = u64::from(thread.pcr_addr);
    ctx.lr = 0xFFFF_FFF0;
}

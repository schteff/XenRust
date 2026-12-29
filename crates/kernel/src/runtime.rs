use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

use xenrust_audio::AudioSystem;
use xenrust_cpu::{
    CpuContext, GuestMemory, InterpreterHooks, MemoryError, StepOutcome, step_instruction,
};
use xenrust_gpu::{CommandProcessor, Edram, GpuCommand};
use xenrust_input::InputSystem;
use xenrust_kinect::frame::SkeletonFrame;
use xenrust_ppc::{Opcode, decode};
use xenrust_xex::{ImportKind, TlsInfo, XexImage};

use crate::avatar::{self, AvatarProfile, Body};
use crate::dispatcher::Dispatcher;
use crate::jumps::{INDIRECT_DEPTH, call_catching_longjmp, finish_longjmp};
use crate::locale::XboxLanguage;
use crate::objects::{
    HandleTable, KernelFile, KernelMutant, KernelObject, KernelThread, NotifyListener,
    init_thread_context, setup_guest_thread,
};
use crate::vfs::VirtualFs;
use crate::xam::{JD2015_XAM_DYNAMIC_ORDINALS, dispatch_nui_hook, dispatch_xam};
use crate::xboxkrnl::dispatch_xboxkrnl;

/// Host stack reserved for each guest thread (address space; Windows commits what is used).
const GUEST_HOST_STACK: usize = 64 * 1024 * 1024;
/// Display registers the vblank handler touches: is the beam in the blank, and the next surface.
const D1MODE_VBLANK_STATUS: usize = 0x1951;
const D1GRPH_PRIMARY_SURFACE_ADDRESS: usize = 0x1844;

/// A timer's set count, kept after its 16-byte dispatcher header (`new_handle` allocates 32).
pub(crate) const TIMER_GENERATION: u32 = 0x10;

thread_local! {
    /// Where this host thread's stack was when it entered guest code, and the deepest MiB of host
    /// stack it has used since (reported once per new MiB).
    static HOST_STACK: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    /// The guest context this host thread runs (its first `execute_guest_entry`).
    static GUEST_CTX: std::cell::Cell<*const CpuContext> = const { std::cell::Cell::new(std::ptr::null()) };
    /// Completion routines `(routine, context, io_status_ptr)` that wait for this guest thread's
    /// next alertable wait. File I/O ends on the thread that asks for it, so none come from others.
    static USER_APCS: std::cell::RefCell<VecDeque<[u32; 3]>> = const { std::cell::RefCell::new(VecDeque::new()) };
    /// What a native worker keeps alive. It is here and not on the worker's stack because
    /// `ExTerminateThread` ends the thread without unwinding that stack.
    static WORKER: std::cell::RefCell<Option<Worker>> = const { std::cell::RefCell::new(None) };
}

/// The runtime a native worker runs in, and its thread object.
type Worker = (Arc<XenRuntime>, Arc<Mutex<KernelThread>>);

/// The calling host thread's guest context, null if it runs none: for crash reports.
pub fn current_guest_ctx() -> *const CpuContext {
    GUEST_CTX.with(std::cell::Cell::get)
}

/// Function signature of every Cranelift-recompiled Xbox 360 function.
pub type RecompiledFn = unsafe extern "C" fn(*mut CpuContext);

/// Entry in the static `XENRUST_FUNC_TABLE` emitted by `xenrust-recomp`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FuncTableEntry {
    pub guest_addr: u32,
    pub _pad: u32,
    /// C-ABI entry (the trampoline): what the runtime calls.
    pub host_fn: RecompiledFn,
    /// Cranelift `tail` entry, the target of a guest `bctr` tail call (ADR-041); null if none.
    pub tail_fn: usize,
}

/// Latest RGBA8 framebuffer produced by `PM4_XE_SWAP` / `VdSwap` for live window presentation.
#[derive(Debug, Clone)]
pub struct PresentedFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub frame_index: u64,
}

/// Which Xbox 360 Kinect system UI overlay is currently open in the host window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum KinectUiMode {
    #[default]
    None = 0,
    /// `XamShowNuiGuideUI` (`0x0356`): framing guide + manual tilt + auto tilt.
    Guide = 1,
    /// `XamShowNuiTroubleshooterUI` (`0x046B`): automatic tilt tuner only.
    Tuner = 2,
}

impl KinectUiMode {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Guide,
            2 => Self::Tuner,
            _ => Self::None,
        }
    }
}

/// Latest live camera preview and tilt/tuner telemetry shown inside the Kinect Guide/Tuner UI.
#[derive(Debug, Clone, Default)]
pub struct KinectPreview {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub has_motor: bool,
    pub tilt_deg: Option<f32>,
    pub tuner_status: String,
    pub tuner_running: bool,
    pub brightness: u8,
}

/// Motor / tuner command sent from the interactive Kinect Guide/Tuner UI to the camera thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KinectMotorCmd {
    /// Move tilt motor relative by `delta` degrees (clamped to `-TILT_MAX..=TILT_MAX`).
    TiltStep(i32),
    /// Level tilt motor to 0 degrees.
    Level,
    /// Start (or restart) automatic framing tilt.
    AutoTune,
    /// Stop an in-progress auto-tune and turn the LED back to green.
    CancelAutoTune,
}

/// Holds `VdSwap` to the console's 60 Hz display, like `D3DPRESENT_INTERVAL_ONE`: a swap comes
/// no sooner than one vblank after the previous one. A late swap goes at once and banks nothing.
#[derive(Debug, Default)]
pub struct SwapPacer {
    next: Option<Instant>,
}

impl SwapPacer {
    const FRAME: Duration = Duration::from_nanos(16_666_667);

    /// How long the swap at `now` must wait for its slot.
    pub fn delay(&mut self, now: Instant) -> Duration {
        let due = self.next.filter(|&n| n > now).unwrap_or(now);
        self.next = Some(due + Self::FRAME);
        due - now
    }
}

/// O(1) direct-indexed compiled function lookup table for contiguous `.text` ranges.
struct DirectFuncTable {
    base: u32,
    slots: Box<[Option<RecompiledFn>]>,
    tail_slots: Box<[usize]>,
}

/// Maximum guest code span (in 4-byte instruction slots = 32 MiB) covered by [`DirectFuncTable`].
const MAX_DIRECT_FUNC_SLOTS: usize = 8 * 1024 * 1024;

/// Lock-free handle cache size for fast `object_ptr(handle)` lookups on dispatcher objects
/// (`0x8000_0004 + 4 * slot`), eliminating global mutex contention across VP8 worker threads.
const FAST_DISPATCHER_HANDLES: usize = 16_384;
/// Number of shards for the `critical_sections` map (`RtlEnterCriticalSection`/`RtlLeaveCriticalSection`).
const CS_SHARDS: usize = 64;
/// Lock-free per-ordinal import counter table size per library (`xboxkrnl`, `xam`).
const IMPORT_HIST_SLOTS: usize = 0x1000;

#[inline]
fn fast_handle_slot(handle: u32) -> Option<usize> {
    let rel = handle.checked_sub(0x8000_0004)?;
    if rel & 3 != 0 {
        return None;
    }
    let idx = (rel >> 2) as usize;
    (idx < FAST_DISPATCHER_HANDLES).then_some(idx)
}

#[inline]
fn cs_shard(addr: u32) -> usize {
    ((addr >> 4).wrapping_mul(0x9E37_79B1) as usize) & (CS_SHARDS - 1)
}

/// Atomic NUI skeleton snapshot so skeleton frames and depth streams always observe one consistent
/// `(frame, frame_number, timestamp_ms)` and share the 320x240 depth rasterization.
#[derive(Default)]
struct NuiState {
    frame: SkeletonFrame,
    number: u32,
    ms: u64,
    depth_320_cache: Option<(u32, Vec<u16>)>,
    /// The cache holds the camera's own picture (measured by a Kinect, or a webcam player's
    /// outline), not a silhouette rasterized from the skeleton.
    measured: bool,
    /// The camera's newest picture, and whether it is as the colour stream delivers it already
    /// ([`color_rows`]) or still as the camera gave it.
    color: Option<(Arc<Vec<u8>>, bool)>,
}

/// A camera's 640x480 RGB picture as the colour stream delivers it: X8R8G8B8, big-endian, and
/// mirrored like the depth picture.
fn color_rows(rgb: &[u8]) -> Vec<u8> {
    let mut rows = vec![0u8; 640 * 480 * 4];
    let lines = rgb.as_chunks::<{ 640 * 3 }>().0;
    for (row, line) in rows.chunks_mut(640 * 4).zip(lines) {
        let pixels = line.as_chunks::<3>().0.iter().rev();
        for (px, [r, g, b]) in row.as_chunks_mut::<4>().0.iter_mut().zip(pixels) {
            *px = [255, *r, *g, *b];
        }
    }
    rows
}

/// Complete native runtime hosting a recompiled Xbox 360 title on Windows x64.
pub struct XenRuntime {
    pub memory: GuestMemory,
    pub vfs: VirtualFs,
    pub gpu: Mutex<CommandProcessor>,
    pub edram: Mutex<Edram>,
    pub audio: AudioSystem,
    /// Guest physical block of the 64-byte `XMA_CONTEXT_DATA` slots `XMACreateContext` hands out.
    pub xma_contexts: u32,
    pub input: Mutex<InputSystem>,
    handles: RwLock<HandleTable>,
    /// Lock-free mirror of `KernelObject::Dispatcher(ptr)` handles (`0` = empty or non-dispatcher).
    dispatcher_handles: Box<[AtomicU32]>,
    threads_by_tid: Mutex<BTreeMap<u32, Arc<Mutex<KernelThread>>>>,
    critical_sections: [RwLock<HashMap<u32, Arc<KernelMutant>>>; CS_SHARDS],
    /// Signals and waits for every guest `DISPATCHER_HEADER` (events, semaphores, mutants, threads).
    pub dispatcher: Dispatcher,
    tls_bitmap: Mutex<Vec<bool>>,
    next_tid: AtomicU32,
    start_time: Instant,
    nui_streaming: AtomicBool,
    nui_state: Mutex<NuiState>,
    /// Guest event the game set with `NuiSetFrameEndEvent` (0 = none); signalled per skeleton.
    nui_frame_event: AtomicU32,
    /// Guest event the game passed to `NuiSkeletonTrackingEnable` (0 = none); signalled per
    /// skeleton.
    nui_skeleton_event: AtomicU32,
    /// Threads that suspended themselves wait here for `NtResumeThread`.
    resume: (Mutex<()>, Condvar),
    /// IO completion ports: packets queued per port's dispatcher header.
    io_completions: Mutex<HashMap<u32, std::collections::VecDeque<[u32; 4]>>>,
    /// The game opened its Kinect tuner (pause menu "Kinect Config"): the camera thread tilts
    /// the Kinect to frame the player.
    kinect_tune: AtomicBool,
    /// True when running with a live host window (`--window`), allowing interactive system UIs.
    windowed: AtomicBool,
    /// Currently open Kinect Guide (`0x0356`) or Kinect Tuner (`0x046B`) overlay (`KinectUiMode`).
    kinect_ui: AtomicU8,
    /// Latest camera RGB + motor tilt + auto-tuner status rendered by the Kinect Guide/Tuner UI.
    kinect_preview: Mutex<KinectPreview>,
    /// Queued motor / tuner commands issued from the Kinect Guide/Tuner overlay.
    kinect_motor_cmds: Mutex<VecDeque<KinectMotorCmd>>,
    /// NUI depth streams: `handle -> (frame, pixels, skeleton frame number last delivered)`.
    pub nui_images: Mutex<BTreeMap<u32, (u32, u32, u32)>>,
    /// `LDICreateDecompression` streams (LZX).
    pub ldi: Mutex<crate::ldi::Ldi>,
    /// Probed guest functions: `addr -> (calls, ms of the first call, ms of the last call)`.
    probes: Mutex<BTreeMap<u32, (u64, u64, u64)>>,
    title_id: AtomicU32,
    game_region: AtomicU32,
    language: AtomicU32,
    country: AtomicU8,
    main_module_handle: AtomicU32,
    execution_id_addr: AtomicU32,
    tls_info: Mutex<Option<TlsInfo>>,
    sections: Mutex<BTreeMap<String, (u32, u32)>>,
    avatar_bodies: Mutex<Vec<Body>>,
    avatar_profile: Mutex<Option<AvatarProfile>>,
    xex_header_fields: Mutex<BTreeMap<u32, u32>>,
    static_func_table: OnceLock<Vec<FuncTableEntry>>,
    direct_func_table: OnceLock<DirectFuncTable>,
    func_table: Mutex<BTreeMap<u32, RecompiledFn>>,
    has_dynamic_funcs: AtomicBool,
    self_weak: OnceLock<Weak<XenRuntime>>,
    native_threads_enabled: AtomicBool,
    trace_imports: AtomicBool,
    gfx_interrupt_cb: Mutex<(u32, u32)>,
    /// `PM4_INTERRUPT`s waiting for the interrupt thread, the one it is running included.
    interrupt_queue: Mutex<Vec<xenrust_gpu::pm4::CpInterrupt>>,
    interrupt_cv: Condvar,
    interrupt_thread_started: AtomicBool,
    /// Async GPU Command Processor thread state (ADR-019): lock-free WPTR/RPTR and wake condvar.
    cp_thread_started: AtomicBool,
    cp_wptr: AtomicU32,
    cp_rptr: AtomicU32,
    cp_vblanks: AtomicU32,
    cp_wake_seq: Mutex<u64>,
    cp_wake_cv: Condvar,
    audio_thread_started: AtomicBool,
    latest_frame: Mutex<Option<Arc<PresentedFrame>>>,
    /// Where `LoadShader` microcode is saved (`--dump-shaders`), one file per distinct shader.
    shader_dump_dir: OnceLock<std::path::PathBuf>,
    /// Draw count per Xenos primitive type.
    prim_histogram: Mutex<BTreeMap<u8, u64>>,
    swap_count: AtomicU64,
    pub swap_pacer: Mutex<SwapPacer>,
    debug_log: Mutex<Vec<String>>,
    unhandled_imports: Mutex<Vec<(String, u16)>>,
    /// Calls to each indirect target with no compiled code.
    missing_targets: Mutex<BTreeMap<u32, u64>>,
    /// Guest addresses `XexGetProcedureAddress` handed out, by the xam ordinal they call.
    xam_procedures: Mutex<BTreeMap<u32, u16>>,
    spawned_threads: Mutex<Vec<(u32, u32, u32)>>,
    opened_files: Mutex<Vec<(String, bool)>>,
    /// Lock-free per-ordinal call counts for `xboxkrnl` (0) and `xam` (1), ordinals `< 0x1000`.
    import_counts: [Box<[AtomicU64]>; 2],
    /// Fallback histogram for out-of-range ordinals / unknown library ids.
    import_histogram_overflow: Mutex<BTreeMap<(u32, u16), u64>>,
    import_call_count: AtomicU64,
}

impl XenRuntime {
    pub fn new() -> Result<Self, MemoryError> {
        let memory = GuestMemory::new()?;
        let xma_contexts =
            memory.alloc_physical(xenrust_audio::MAX_XMA_CONTEXTS as u32 * 64, 256)?;
        Ok(Self {
            memory,
            vfs: VirtualFs::new(),
            gpu: Mutex::new(CommandProcessor::new()),
            edram: Mutex::new(Edram::new()),
            audio: AudioSystem::new(),
            xma_contexts,
            input: Mutex::new(InputSystem::default()),
            handles: RwLock::new(HandleTable::new()),
            dispatcher_handles: (0..FAST_DISPATCHER_HANDLES)
                .map(|_| AtomicU32::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            threads_by_tid: Mutex::new(BTreeMap::new()),
            critical_sections: std::array::from_fn(|_| RwLock::new(HashMap::new())),
            dispatcher: Dispatcher::new(),
            tls_bitmap: Mutex::new(vec![false; 256]),
            next_tid: AtomicU32::new(1),
            start_time: Instant::now(),
            nui_streaming: AtomicBool::new(false),
            nui_state: Mutex::new(NuiState::default()),
            nui_frame_event: AtomicU32::new(0),
            nui_skeleton_event: AtomicU32::new(0),
            resume: (Mutex::new(()), Condvar::new()),
            io_completions: Mutex::new(HashMap::new()),
            kinect_tune: AtomicBool::new(false),
            windowed: AtomicBool::new(false),
            kinect_ui: AtomicU8::new(KinectUiMode::None as u8),
            kinect_preview: Mutex::new(KinectPreview::default()),
            kinect_motor_cmds: Mutex::new(VecDeque::new()),
            nui_images: Mutex::new(BTreeMap::new()),
            ldi: Mutex::default(),
            probes: Mutex::new(BTreeMap::new()),
            title_id: AtomicU32::new(0),
            game_region: AtomicU32::new(0x00FF_FFFF),
            language: AtomicU32::new(
                std::env::var("XENRUST_LANGUAGE")
                    .ok()
                    .and_then(|s| XboxLanguage::parse(&s))
                    .unwrap_or(XboxLanguage::English)
                    .xam_id(),
            ),
            country: AtomicU8::new(
                std::env::var("XENRUST_LANGUAGE")
                    .ok()
                    .and_then(|s| XboxLanguage::parse(&s))
                    .unwrap_or(XboxLanguage::English)
                    .default_country(),
            ),
            main_module_handle: AtomicU32::new(0x8000_1000),
            execution_id_addr: AtomicU32::new(0),
            tls_info: Mutex::new(None),
            sections: Mutex::new(BTreeMap::new()),
            avatar_bodies: Mutex::new(Vec::new()),
            avatar_profile: Mutex::new(None),
            xex_header_fields: Mutex::new(BTreeMap::new()),
            static_func_table: OnceLock::new(),
            direct_func_table: OnceLock::new(),
            func_table: Mutex::new(BTreeMap::new()),
            has_dynamic_funcs: AtomicBool::new(false),
            self_weak: OnceLock::new(),
            native_threads_enabled: AtomicBool::new(false),
            trace_imports: AtomicBool::new(false),
            gfx_interrupt_cb: Mutex::new((0, 0)),
            interrupt_queue: Mutex::new(Vec::new()),
            interrupt_cv: Condvar::new(),
            interrupt_thread_started: AtomicBool::new(false),
            cp_thread_started: AtomicBool::new(false),
            cp_wptr: AtomicU32::new(0),
            cp_rptr: AtomicU32::new(0),
            cp_vblanks: AtomicU32::new(0),
            cp_wake_seq: Mutex::new(0),
            cp_wake_cv: Condvar::new(),
            audio_thread_started: AtomicBool::new(false),
            latest_frame: Mutex::new(None),
            shader_dump_dir: OnceLock::new(),
            prim_histogram: Mutex::new(BTreeMap::new()),
            swap_count: AtomicU64::new(0),
            swap_pacer: Mutex::new(SwapPacer::default()),
            debug_log: Mutex::new(Vec::new()),
            unhandled_imports: Mutex::new(Vec::new()),
            missing_targets: Mutex::new(BTreeMap::new()),
            xam_procedures: Mutex::new(BTreeMap::new()),
            spawned_threads: Mutex::new(Vec::new()),
            opened_files: Mutex::new(Vec::new()),
            import_counts: [
                (0..IMPORT_HIST_SLOTS)
                    .map(|_| AtomicU64::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
                (0..IMPORT_HIST_SLOTS)
                    .map(|_| AtomicU64::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ],
            import_histogram_overflow: Mutex::new(BTreeMap::new()),
            import_call_count: AtomicU64::new(0),
        })
    }

    /// Attaches an `Arc<XenRuntime>` self-reference and enables spawning real native OS threads
    /// for guest `ExCreateThread` / `NtResumeThread` calls.
    pub fn enable_native_threads(self: &Arc<Self>) {
        let _ = self.self_weak.set(Arc::downgrade(self));
        self.native_threads_enabled.store(true, Ordering::Release);
    }

    pub fn set_shader_dump_dir(&self, dir: std::path::PathBuf) {
        let _ = self.shader_dump_dir.set(dir);
    }

    pub fn prim_histogram(&self) -> BTreeMap<u8, u64> {
        self.prim_histogram
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn set_trace_imports(&self, enabled: bool) {
        self.trace_imports.store(enabled, Ordering::Relaxed);
    }

    pub fn is_tracing(&self) -> bool {
        self.trace_imports.load(Ordering::Relaxed)
    }

    /// Loads a parsed `XexImage` into guest memory, patches all kernel variable slots,
    /// prepares the HV header, and creates the main guest thread ready to enter `entry_point`.
    pub fn load_xex(&self, xex: &XexImage) -> Result<(KernelThread, CpuContext), MemoryError> {
        // 1. Copy decrypted PE image to its guest virtual base address (e.g. 0x8200_0000).
        let base = xex.base_address();
        self.memory.write_bytes(base, &xex.pe_image)?;

        // 2. Initialize HV / kernel info page at 0x8000_0000 (Xenia convention).
        self.memory.commit(0x8000_0000, 0x4_0000)?;
        self.memory.write_be_u32(0x8000_001C, 0x2A6E_3F38);

        // 3. Record metadata, PE sections, and execution ID struct in guest RAM.
        if let Some(exec) = xex.header.execution_info {
            self.title_id.store(exec.title_id, Ordering::Relaxed);
            let exec_va = self.memory.alloc_system(0x18, 16)?;
            self.memory.write_be_u32(exec_va, exec.media_id);
            self.memory.write_be_u32(exec_va + 4, exec.version.raw);
            self.memory.write_be_u32(exec_va + 8, exec.base_version.raw);
            self.memory.write_be_u32(exec_va + 12, exec.title_id);
            self.memory.write_u8(exec_va + 16, exec.platform);
            self.memory.write_u8(exec_va + 17, exec.executable_table);
            self.memory.write_u8(exec_va + 18, exec.disc_number);
            self.memory.write_u8(exec_va + 19, exec.disc_count);
            self.memory.write_be_u32(exec_va + 20, exec.savegame_id);
            self.execution_id_addr.store(exec_va, Ordering::Relaxed);
            let mut fields = self
                .xex_header_fields
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            fields.insert(xenrust_xex::opt_key::EXECUTION_INFO, exec_va);
        }
        self.game_region
            .store(xex.header.security_info.region, Ordering::Relaxed);
        *self.tls_info.lock().unwrap_or_else(|e| e.into_inner()) = xex.header.tls_info;

        {
            let mut secs = self.sections.lock().unwrap_or_else(|e| e.into_inner());
            secs.clear();
            for sec in &xex.pe_info.sections {
                secs.insert(sec.name.clone(), (sec.virtual_address, sec.virtual_size));
            }
            // XEX resources (`XexGetModuleSection`, e.g. Kinect Sports' "ShowOff" settings).
            for r in &xex.header.resources {
                secs.insert(r.name.clone(), (r.address, r.size));
            }
        }

        // 4. Patch all imported kernel data variables (`type 0` records with no thunk).
        self.patch_kernel_variables(xex)?;

        // 5. Create main thread (`r1` stack, `r13` PCR/KTHREAD/TLS, `pc = entry_point`).
        let stack_size = xex.header.default_stack_size.unwrap_or(0x4_0000);
        let tid = self.alloc_thread_id();
        let main_thread = setup_guest_thread(
            &self.memory,
            tid,
            stack_size,
            xex.header.tls_info,
            0,
            xex.entry_point(),
            0,
            false,
        )?;
        let main_arc = Arc::new(Mutex::new(main_thread.clone()));
        self.register_thread_by_tid(tid, main_arc);
        let mut ctx = CpuContext::new(
            self.memory.base_ptr(),
            (self as *const XenRuntime).cast_mut().cast(),
        );
        init_thread_context(&mut ctx, &main_thread);
        Ok((main_thread, ctx))
    }

    fn patch_kernel_variables(&self, xex: &XexImage) -> Result<(), MemoryError> {
        let mut var_addrs: BTreeMap<u16, u32> = BTreeMap::new();

        // Allocate clean guest structs for the 13 xboxkrnl.exe data variables used by Xbox 360 titles.
        let hw_info = self.memory.alloc_system(0x20, 16)?;
        self.memory.write_be_u32(hw_info, 0x0000_0020); // Flags: 6-core retail Xenon
        self.memory.write_u8(hw_info + 4, 6); // NumberOfProcessors
        var_addrs.insert(0x0156, hw_info); // XboxHardwareInfo

        let krnl_ver = self.memory.alloc_system(0x10, 16)?;
        self.memory.write_be_u16(krnl_ver, 2);
        self.memory.write_be_u16(krnl_ver + 2, 0);
        self.memory.write_be_u16(krnl_ver + 4, 21256);
        self.memory.write_be_u16(krnl_ver + 6, 0);
        var_addrs.insert(0x0158, krnl_ver); // XboxKrnlVersion

        let ts_bundle = self.memory.alloc_system(0x20, 16)?;
        self.start_kernel_clock(ts_bundle);
        var_addrs.insert(0x00AD, ts_bundle); // KeTimeStampBundle

        let gpu_mhz = self.memory.alloc_system(0x10, 16)?;
        self.memory.write_be_u32(gpu_mhz, 500);
        var_addrs.insert(0x01C0, gpu_mhz); // VdGpuClockInMHz

        let cmdline = self.memory.alloc_system(0x100, 16)?;
        let _ = self.memory.write_bytes(cmdline, b"default.xex\0");
        var_addrs.insert(0x01AE, cmdline); // ExLoadedCommandLine

        let mod_handle_slot = self.memory.alloc_system(0x10, 16)?;
        self.memory
            .write_be_u32(mod_handle_slot, self.main_module_handle());
        var_addrs.insert(0x0193, mod_handle_slot); // XexExecutableModuleHandle

        for ord in [0x000Eu16, 0x001B, 0x0059, 0x01BE, 0x01BF, 0x01C1, 0x0266] {
            let slot = self.memory.alloc_system(0x40, 16)?;
            var_addrs.insert(ord, slot);
        }

        for lib in &xex.import_libraries {
            if !lib.name.eq_ignore_ascii_case("xboxkrnl.exe") {
                continue;
            }
            for imp in &lib.imports {
                if imp.kind == ImportKind::Variable
                    && let Some(val_addr) = imp.value_address
                    && let Some(&target_va) = var_addrs.get(&imp.ordinal)
                {
                    self.memory.write_be_u32(val_addr, target_va);
                }
            }
        }
        Ok(())
    }

    /// Registers a static compiled function pointer table (`XENRUST_FUNC_TABLE`) for lock-free
    /// O(1) direct-indexed indirect dispatch (falling back to O(log N) binary search for sparse ranges).
    pub fn register_function_table(&self, entries: &[FuncTableEntry]) {
        let mut sorted = entries.to_vec();
        sorted.sort_unstable_by_key(|e| e.guest_addr);
        if let (Some(first), Some(last)) = (sorted.first(), sorted.last()) {
            let base = first.guest_addr;
            let span = last.guest_addr.wrapping_sub(base);
            let all_aligned = sorted
                .iter()
                .all(|e| e.guest_addr.wrapping_sub(base) & 3 == 0);
            let slot_count = (span >> 2) as usize + 1;
            if all_aligned && slot_count <= MAX_DIRECT_FUNC_SLOTS {
                let mut slots = vec![None; slot_count].into_boxed_slice();
                let mut tail_slots = vec![0usize; slot_count].into_boxed_slice();
                for e in &sorted {
                    let idx = (e.guest_addr.wrapping_sub(base) >> 2) as usize;
                    slots[idx] = Some(e.host_fn);
                    tail_slots[idx] = e.tail_fn;
                }
                let _ = self.direct_func_table.set(DirectFuncTable {
                    base,
                    slots,
                    tail_slots,
                });
            }
        }
        let _ = self.static_func_table.set(sorted);
    }

    /// Registers a single compiled function pointer for `guest_addr` (used by unit tests).
    pub fn register_function(&self, guest_addr: u32, host_fn: RecompiledFn) {
        let mut table = self.func_table.lock().unwrap_or_else(|e| e.into_inner());
        table.insert(guest_addr, host_fn);
        self.has_dynamic_funcs.store(true, Ordering::Release);
    }

    /// Lock-free O(1) lookup of a statically compiled guest function pointer.
    #[inline]
    pub fn lookup_compiled(&self, guest_addr: u32) -> Option<RecompiledFn> {
        if let Some(direct) = self.direct_func_table.get() {
            let rel = guest_addr.wrapping_sub(direct.base);
            if rel & 3 == 0
                && let Some(f) = direct.slots.get((rel >> 2) as usize).copied().flatten()
            {
                return Some(f);
            }
            if !self.has_dynamic_funcs.load(Ordering::Acquire) {
                return None;
            }
        } else if let Some(table) = self.static_func_table.get() {
            if let Ok(idx) = table.binary_search_by_key(&guest_addr, |e| e.guest_addr) {
                return Some(table[idx].host_fn);
            }
            if !self.has_dynamic_funcs.load(Ordering::Acquire) {
                return None;
            }
        }
        let table = self.func_table.lock().unwrap_or_else(|e| e.into_inner());
        table.get(&guest_addr).copied()
    }

    /// The `tail` entry of the statically compiled function at `guest_addr`, or 0 (then the
    /// caller goes through `handle_indirect`).
    #[inline]
    pub fn lookup_tail(&self, guest_addr: u32) -> usize {
        if let Some(direct) = self.direct_func_table.get() {
            let rel = guest_addr.wrapping_sub(direct.base);
            return if rel & 3 == 0 {
                direct
                    .tail_slots
                    .get((rel >> 2) as usize)
                    .copied()
                    .unwrap_or(0)
            } else {
                0
            };
        }
        self.static_func_table
            .get()
            .and_then(|t| {
                t.binary_search_by_key(&guest_addr, |e| e.guest_addr)
                    .ok()
                    .map(|i| t[i].tail_fn)
            })
            .unwrap_or(0)
    }

    pub fn compiled_function_count(&self) -> usize {
        if let Some(t) = self.static_func_table.get() {
            return t.len();
        }
        self.func_table
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Updates the latest native Kinect `SkeletonFrame` delivered by `crates/kinect`, stamping
    /// `liTimeStamp` from the exact camera capture instant `captured_at` so variable pose
    /// inference latency never distorts `dt` in the game's velocity/move classifier.
    pub fn update_skeleton_at(&self, frame: SkeletonFrame, captured_at: Instant) {
        self.update_kinect_at(frame, None, captured_at);
    }

    /// Like [`Self::update_skeleton_at`], with the 320x240 depth picture of a Kinect or of a webcam player
    /// (mm << 3 | player index) for the depth streams instead of a rasterized silhouette.
    pub fn update_kinect_at(
        &self,
        frame: SkeletonFrame,
        depth_320: Option<Vec<u16>>,
        captured_at: Instant,
    ) {
        {
            let mut st = self.nui_state.lock().unwrap_or_else(|e| e.into_inner());
            let raw_ms = captured_at
                .saturating_duration_since(self.start_time)
                .as_millis() as u64;
            let ms = raw_ms.max(st.ms.saturating_add(1));
            st.frame = frame;
            st.ms = ms;
            st.number = st.number.wrapping_add(1);
            st.measured = depth_320.is_some();
            st.depth_320_cache = depth_320.map(|d| (st.number, d));
        }
        for ev in [&self.nui_frame_event, &self.nui_skeleton_event] {
            let ev = ev.load(Ordering::Relaxed);
            if ev != 0 {
                self.dispatcher.set(&self.memory, ev);
            }
        }
    }

    /// The camera's 640x480 RGB picture, not mirrored, for the colour stream. The next skeleton
    /// update hands it to the game.
    ///
    /// Once a game has taken a picture, the next ones are converted here, on the camera's thread:
    /// Just Dance 2015 takes 30 a second on its main thread.
    pub fn set_nui_color(&self, rgb: Vec<u8>) {
        let state = || self.nui_state.lock().unwrap_or_else(|e| e.into_inner());
        let taken = matches!(state().color, Some((_, true)));
        let picture = Arc::new(if taken { color_rows(&rgb) } else { rgb });
        state().color = Some((picture, taken));
    }

    /// The picture of [`Self::set_nui_color`] as [`color_rows`], None without a camera.
    pub fn nui_color(&self) -> Option<Arc<Vec<u8>>> {
        let state = || self.nui_state.lock().unwrap_or_else(|e| e.into_inner());
        let (picture, ready) = state().color.clone()?;
        if ready {
            return Some(picture);
        }
        let rows = Arc::new(color_rows(&picture));
        state().color = Some((Arc::clone(&rows), true));
        Some(rows)
    }

    /// Updates the latest native Kinect `SkeletonFrame` using the current wall clock as capture time.
    pub fn update_skeleton(&self, frame: SkeletonFrame) {
        self.update_skeleton_at(frame, Instant::now());
    }

    /// The guest event object to signal after each new skeleton (`NuiSetFrameEndEvent`).
    pub fn set_nui_frame_event(&self, obj: u32) {
        self.nui_frame_event.store(obj, Ordering::Relaxed);
    }

    /// `NtSetTimerEx`: signals the timer's dispatcher header after `due`, then every `period`,
    /// until the timer is set again or cancelled (its generation word changes).
    pub fn arm_timer(&self, obj: u32, due: Duration, period: Option<Duration>) {
        let generation = self
            .memory
            .read_be_u32(obj + TIMER_GENERATION)
            .wrapping_add(1);
        self.memory.write_be_u32(obj + TIMER_GENERATION, generation);
        self.dispatcher.reset(&self.memory, obj);
        let Some(rt) = self.self_weak.get().and_then(Weak::upgrade) else {
            return;
        };
        let _ = std::thread::Builder::new()
            .name("xenrust-timer".into())
            .spawn(move || {
                let mut wait = due;
                loop {
                    std::thread::sleep(wait);
                    if rt.memory.read_be_u32(obj + TIMER_GENERATION) != generation {
                        return;
                    }
                    rt.dispatcher.set(&rt.memory, obj);
                    let Some(p) = period else { return };
                    wait = p;
                }
            });
    }

    /// Keeps `KeTimeStampBundle` current: interrupt and system time in 100 ns, then the
    /// milliseconds `GetTickCount` returns.
    pub fn start_kernel_clock(&self, bundle: u32) {
        let Some(rt) = self.self_weak.get().and_then(Weak::upgrade) else {
            return;
        };
        let _ = std::thread::Builder::new()
            .name("xenrust-clock".into())
            .spawn(move || {
                loop {
                    let up = rt.start_time.elapsed();
                    let mem = &rt.memory;
                    mem.write_be_u64(bundle, up.as_nanos() as u64 / 100);
                    mem.write_be_u64(bundle + 8, crate::xboxkrnl::filetime_now());
                    mem.write_be_u32(bundle + 16, up.as_millis() as u32);
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
    }

    /// `NtCancelTimer`: the pending signal of `arm_timer` never comes.
    pub fn cancel_timer(&self, obj: u32) {
        let generation = self.memory.read_be_u32(obj + TIMER_GENERATION);
        self.memory
            .write_be_u32(obj + TIMER_GENERATION, generation.wrapping_add(1));
    }

    /// `NtSetIoCompletion`: queues `(key, apc context, status, bytes)` on the port, whose
    /// dispatcher header is a semaphore counting the queue.
    pub fn post_io_completion(&self, port: u32, packet: [u32; 4]) {
        self.io_completions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(port)
            .or_default()
            .push_back(packet);
        self.dispatcher.release_semaphore(&self.memory, port, 1);
    }

    /// The packet `NtRemoveIoCompletion` takes after its wait on the port succeeded.
    pub fn take_io_completion(&self, port: u32) -> Option<[u32; 4]> {
        self.io_completions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(&port)?
            .pop_front()
    }

    /// The guest event object `NuiSkeletonTrackingEnable` asked to signal per skeleton.
    pub fn set_nui_skeleton_event(&self, obj: u32) {
        self.nui_skeleton_event.store(obj, Ordering::Relaxed);
    }

    /// Asks the camera thread to tilt the Kinect so the player is framed.
    pub fn request_kinect_tune(&self) {
        self.kinect_tune.store(true, Ordering::Release);
    }

    /// True once per request since the last call.
    pub fn take_kinect_tune_request(&self) -> bool {
        self.kinect_tune.swap(false, Ordering::AcqRel)
    }

    /// Records whether this run owns an interactive host window (`--window`).
    pub fn set_windowed(&self, windowed: bool) {
        self.windowed.store(windowed, Ordering::Release);
    }

    pub fn is_windowed(&self) -> bool {
        self.windowed.load(Ordering::Acquire)
    }

    /// Returns which Kinect system UI overlay is currently active (`None`, `Guide`, or `Tuner`).
    pub fn kinect_ui_mode(&self) -> KinectUiMode {
        KinectUiMode::from_u8(self.kinect_ui.load(Ordering::Acquire))
    }

    /// True while any Xbox 360 system UI overlay (`XamIsUIActive`) is shown.
    pub fn is_ui_active(&self) -> bool {
        self.kinect_ui_mode() != KinectUiMode::None
    }

    /// Opens the interactive Kinect Guide or Tuner overlay and broadcasts `XN_SYS_UI = 1`
    /// when transitioning from closed to open.
    pub fn open_kinect_ui(&self, mode: KinectUiMode) {
        if mode == KinectUiMode::None {
            self.close_kinect_ui();
            return;
        }
        let prev = self.kinect_ui.swap(mode as u8, Ordering::AcqRel);
        if prev == KinectUiMode::None as u8 {
            self.broadcast_notification(0x09, 1);
        }
    }

    /// Closes the interactive Kinect Guide or Tuner overlay, broadcasts `XN_SYS_UI = 0`,
    /// suppresses any still-held close key from leaking to the game, and cancels any pending
    /// auto-tune so the motor does not move after the user returns to gameplay.
    pub fn close_kinect_ui(&self) {
        let prev = self
            .kinect_ui
            .swap(KinectUiMode::None as u8, Ordering::AcqRel);
        if prev != KinectUiMode::None as u8 {
            self.input
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .suppress_currently_held();
            self.push_kinect_motor_cmd(KinectMotorCmd::CancelAutoTune);
            self.broadcast_notification(0x09, 0);
        }
    }

    /// Updates the camera preview and tilt/tuner telemetry shown by the Kinect Guide/Tuner UI.
    pub fn update_kinect_preview(&self, preview: KinectPreview) {
        *self
            .kinect_preview
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = preview;
    }

    /// Updates only lightweight motor/tuner telemetry without touching the RGB preview buffer.
    pub fn update_kinect_telemetry(
        &self,
        has_motor: bool,
        tilt_deg: Option<f32>,
        tuner_status: String,
        tuner_running: bool,
        brightness: u8,
    ) {
        let mut p = self
            .kinect_preview
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        p.has_motor = has_motor;
        p.tilt_deg = tilt_deg;
        p.tuner_status = tuner_status;
        p.tuner_running = tuner_running;
        p.brightness = brightness;
    }

    pub fn kinect_preview(&self) -> KinectPreview {
        self.kinect_preview
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// The camera's tilt in degrees, without a copy of the preview's pictures.
    pub fn kinect_tilt(&self) -> Option<f32> {
        self.kinect_preview
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tilt_deg
    }

    pub fn push_kinect_motor_cmd(&self, cmd: KinectMotorCmd) {
        self.kinect_motor_cmds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(cmd);
    }

    pub fn take_kinect_motor_cmds(&self) -> Vec<KinectMotorCmd> {
        self.kinect_motor_cmds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect()
    }

    /// Frame number and time stamp (ms, strictly increasing) of the latest skeleton.
    pub fn nui_frame_stamp(&self) -> (u32, u64) {
        let st = self.nui_state.lock().unwrap_or_else(|e| e.into_inner());
        (st.number, st.ms)
    }

    /// Atomic snapshot `(frame, frame_number, timestamp_ms)` of the latest skeleton.
    pub fn latest_skeleton_snapshot(&self) -> (SkeletonFrame, u32, u64) {
        let st = self.nui_state.lock().unwrap_or_else(|e| e.into_inner());
        (st.frame.clone(), st.number, st.ms)
    }

    /// Returns the 320x240 depth+player-index buffer for `number`, rasterizing once per skeleton
    /// frame and caching so Stream 0 (depth+index) and Stream 3 (depth-only) share the work.
    pub fn nui_depth_320(&self, number: u32, skel: &SkeletonFrame) -> Vec<u16> {
        {
            let st = self.nui_state.lock().unwrap_or_else(|e| e.into_inner());
            // The camera's own picture is newest-wins: never rasterize over it.
            if let Some((cached_num, ref buf)) = st.depth_320_cache
                && (cached_num == number || st.measured)
            {
                return buf.clone();
            }
        }
        let buf = xenrust_kinect::depth::player_depth(skel, 320, 240, true);
        let mut st = self.nui_state.lock().unwrap_or_else(|e| e.into_inner());
        if st.number == number {
            st.depth_320_cache = Some((number, buf.clone()));
        }
        buf
    }

    /// True while the depth streams carry the camera's own 320x240 picture: measured by a Kinect,
    /// or a webcam player's outline.
    pub fn nui_depth_measured(&self) -> bool {
        self.nui_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .measured
    }

    /// Counts one entry into the probed guest function `addr`.
    pub fn count_probe(&self, addr: u32) {
        let ms = self.start_time.elapsed().as_millis() as u64;
        let mut p = self.probes.lock().unwrap_or_else(|e| e.into_inner());
        let e = p.entry(addr).or_insert((0, ms, ms));
        e.0 += 1;
        e.2 = ms;
    }

    /// `(addr, calls, ms of the first call, ms of the last call)` per probed function, by address.
    pub fn probe_counts(&self) -> Vec<(u32, u64, u64, u64)> {
        let p = self.probes.lock().unwrap_or_else(|e| e.into_inner());
        p.iter()
            .map(|(&a, &(n, first, last))| (a, n, first, last))
            .collect()
    }

    pub fn latest_skeleton(&self) -> SkeletonFrame {
        self.nui_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .frame
            .clone()
    }

    pub fn alloc_thread_id(&self) -> u32 {
        self.next_tid.fetch_add(1, Ordering::Relaxed)
    }

    /// `NtSuspendThread`: marks the thread suspended and returns the previous count. A thread
    /// that suspends itself waits for `NtResumeThread` (Kinect Sports' idle job workers).
    // shortcut: another running thread is only marked, not stopped; stop it if a title needs that.
    pub fn suspend_thread(&self, t: &Arc<Mutex<KernelThread>>, current_kthread: u32) -> u32 {
        let (prev, is_self) = {
            let mut g = t.lock().unwrap_or_else(|e| e.into_inner());
            let prev = u32::from(g.suspended);
            g.suspended = true;
            (prev, g.started && g.kthread_addr == current_kthread)
        };
        if is_self {
            let (lock, cv) = &self.resume;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            let since = Instant::now();
            let mut reported = false;
            while t.lock().unwrap_or_else(|e| e.into_inner()).suspended {
                if !reported
                    && since.elapsed() > Duration::from_secs(5)
                    && std::env::var_os("XENRUST_WAIT_REPORT").is_some()
                {
                    reported = true;
                    eprintln!(
                        "[wait] {} suspended itself >5 s",
                        std::thread::current().name().unwrap_or("?")
                    );
                }
                guard = cv
                    .wait_timeout(guard, Duration::from_millis(10))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
        }
        prev
    }

    /// Wakes threads waiting in `suspend_thread` after a resume cleared their flag.
    pub fn notify_resume(&self) {
        let _g = self.resume.0.lock().unwrap_or_else(|e| e.into_inner());
        self.resume.1.notify_all();
    }

    pub fn insert_object(&self, obj: KernelObject) -> u32 {
        let fast_ptr = match &obj {
            KernelObject::Dispatcher(p) => *p,
            _ => 0,
        };
        let mut h = self.handles.write().unwrap_or_else(|e| e.into_inner());
        let handle = h.insert(obj);
        if fast_ptr != 0
            && let Some(slot) = fast_handle_slot(handle)
        {
            self.dispatcher_handles[slot].store(fast_ptr, Ordering::Release);
        }
        handle
    }

    /// `XamNotifyCreateListener`. Like Xenia, the first system listener starts with `XN_SYS_UI`
    /// off, `XN_SYS_SIGNINCHANGED` and `XN_SYS_STORAGEDEVICESCHANGED`: titles wait for them.
    pub fn create_notify_listener(&self, areas: u64) -> u32 {
        let mut h = self.handles.write().unwrap_or_else(|e| e.into_inner());
        let event = self.memory.alloc_system(0x20, 16).unwrap_or(0);
        let mut listener = NotifyListener {
            areas,
            queue: Vec::new(),
            event,
        };
        let first_system = areas & 1 != 0
            && h.notify_listeners()
                .all(|l| l.lock().unwrap_or_else(|e| e.into_inner()).areas & 1 == 0);
        if first_system {
            for (id, data) in [(0x09, 0), (0x0A, 1), (0x0B, 0)] {
                listener.push(id, data);
            }
        }
        if event != 0 {
            let signal = i32::from(!listener.queue.is_empty());
            self.dispatcher.init(
                &self.memory,
                event,
                crate::dispatcher::kind::NOTIFICATION_EVENT,
                signal,
            );
        }
        h.insert(KernelObject::NotifyListener(Arc::new(Mutex::new(listener))))
    }

    /// Queues a notification on every listener that takes its area.
    pub fn broadcast_notification(&self, id: u32, data: u32) {
        let h = self.handles.read().unwrap_or_else(|e| e.into_inner());
        for l in h.notify_listeners() {
            let mut l = l.lock().unwrap_or_else(|e| e.into_inner());
            l.push(id, data);
            if !l.queue.is_empty() && l.event != 0 {
                self.dispatcher.set(&self.memory, l.event);
            }
        }
    }

    /// `XNotifyGetNext` on a listener handle.
    pub fn next_notification(&self, handle: u32, match_id: u32) -> Option<(u32, u32)> {
        let h = self.handles.read().unwrap_or_else(|e| e.into_inner());
        match h.get(handle)? {
            KernelObject::NotifyListener(l) => {
                let mut l = l.lock().unwrap_or_else(|e| e.into_inner());
                let n = l.pop(match_id);
                if l.queue.is_empty() && l.event != 0 {
                    self.dispatcher.reset(&self.memory, l.event);
                }
                n
            }
            _ => None,
        }
    }

    pub fn close_handle(&self, handle: u32) -> bool {
        let mut h = self.handles.write().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = fast_handle_slot(handle) {
            self.dispatcher_handles[slot].store(0, Ordering::Release);
        }
        h.remove(handle)
    }

    /// The guest object a handle names: a dispatcher header, or a thread's KTHREAD.
    pub fn object_ptr(&self, handle: u32) -> Option<u32> {
        if let Some(slot) = fast_handle_slot(handle) {
            let p = self.dispatcher_handles[slot].load(Ordering::Acquire);
            if p != 0 {
                return Some(p);
            }
        }
        let h = self.handles.read().unwrap_or_else(|e| e.into_inner());
        match h.get(handle)? {
            KernelObject::Dispatcher(p) => Some(*p),
            KernelObject::Thread(t) => {
                Some(t.lock().unwrap_or_else(|e| e.into_inner()).kthread_addr)
            }
            // The guest X_KENUMERATOR an aggregate content enumerator carries (0 otherwise).
            KernelObject::Enumerator(e) => {
                Some(*e.lock().unwrap_or_else(|e| e.into_inner())).filter(|&p| p != 0)
            }
            // XNotify listeners wait on their notification event.
            KernelObject::NotifyListener(l) => {
                Some(l.lock().unwrap_or_else(|e| e.into_inner()).event).filter(|&p| p != 0)
            }
            _ => None,
        }
    }

    /// A second handle to the object `handle` names.
    pub fn duplicate_handle(&self, handle: u32) -> Option<u32> {
        let mut h = self.handles.write().unwrap_or_else(|e| e.into_inner());
        let obj = h.get(handle)?.clone();
        let fast_ptr = match &obj {
            KernelObject::Dispatcher(p) => *p,
            _ => 0,
        };
        let new_h = h.insert(obj);
        if fast_ptr != 0
            && let Some(slot) = fast_handle_slot(new_h)
        {
            self.dispatcher_handles[slot].store(fast_ptr, Ordering::Release);
        }
        Some(new_h)
    }

    pub fn get_thread(&self, handle: u32) -> Option<Arc<Mutex<KernelThread>>> {
        let h = self.handles.read().unwrap_or_else(|e| e.into_inner());
        match h.get(handle)? {
            KernelObject::Thread(t) => Some(Arc::clone(t)),
            _ => None,
        }
    }

    /// The packages a content enumerator has left to list.
    pub fn get_content_enumerator(
        &self,
        handle: u32,
    ) -> Option<Arc<Mutex<Vec<[u8; crate::content::CONTENT_DATA_SIZE]>>>> {
        let h = self.handles.read().unwrap_or_else(|e| e.into_inner());
        match h.get(handle)? {
            KernelObject::ContentEnumerator(e) => Some(Arc::clone(e)),
            _ => None,
        }
    }

    pub fn get_file(&self, handle: u32) -> Option<Arc<Mutex<KernelFile>>> {
        let h = self.handles.read().unwrap_or_else(|e| e.into_inner());
        match h.get(handle)? {
            KernelObject::File(f) => Some(Arc::clone(f)),
            _ => None,
        }
    }

    /// Returns (or creates) the host recursive mutex backing a guest `RTL_CRITICAL_SECTION` address.
    pub fn critical_section(&self, cs_addr: u32) -> Arc<KernelMutant> {
        let shard = &self.critical_sections[cs_shard(cs_addr)];
        if let Some(cs) = shard
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&cs_addr)
        {
            return Arc::clone(cs);
        }
        let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            map.entry(cs_addr)
                .or_insert_with(|| Arc::new(KernelMutant::new(None))),
        )
    }

    /// Drops the host mutex of a critical section the game initializes: an earlier one at the same
    /// address may have been freed while held.
    pub fn forget_critical_section(&self, cs_addr: u32) {
        self.critical_sections[cs_shard(cs_addr)]
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&cs_addr);
    }

    /// The guest thread whose KTHREAD is at `kthread`.
    pub fn thread_by_kthread(&self, kthread: u32) -> Option<Arc<Mutex<KernelThread>>> {
        let threads = self
            .threads_by_tid
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        threads
            .values()
            .find(|t| t.lock().unwrap_or_else(|e| e.into_inner()).kthread_addr == kthread)
            .cloned()
    }

    /// `(tid, start address, priority increment, affinity)` of every guest thread created.
    pub fn thread_priorities(&self) -> Vec<(u32, u32, i32, u32)> {
        let threads = self
            .threads_by_tid
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        threads
            .values()
            .map(|t| {
                let g = t.lock().unwrap_or_else(|e| e.into_inner());
                (g.thread_id, g.start_addr, g.priority, g.affinity)
            })
            .collect()
    }

    pub fn register_thread_by_tid(&self, tid: u32, thread: Arc<Mutex<KernelThread>>) {
        self.threads_by_tid
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(tid, thread);
    }

    pub fn mark_thread_terminated(&self, tid: u32) {
        let maybe_t = self
            .threads_by_tid
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&tid)
            .cloned();
        if let Some(t) = maybe_t {
            let mut g = t.lock().unwrap_or_else(|e| e.into_inner());
            g.terminated = true;
            self.dispatcher.set(&self.memory, g.kthread_addr);
        }
    }

    /// Spawns a real Windows OS thread executing a recompiled guest thread when native execution
    /// is enabled via `enable_native_threads`.
    pub fn maybe_spawn_guest_thread(&self, thread_arc: &Arc<Mutex<KernelThread>>) {
        if !self.native_threads_enabled.load(Ordering::Acquire) {
            return;
        }
        let Some(rt_arc) = self.self_weak.get().and_then(Weak::upgrade) else {
            return;
        };
        let thread_snap = {
            let mut g = thread_arc.lock().unwrap_or_else(|e| e.into_inner());
            if g.suspended || g.started || g.terminated {
                return;
            }
            g.started = true;
            g.clone()
        };
        let tid = thread_snap.thread_id;
        let entry = if thread_snap.xapi_startup != 0 {
            thread_snap.xapi_startup
        } else {
            thread_snap.start_addr
        };
        let thread_arc = Arc::clone(thread_arc);
        let _ = std::thread::Builder::new()
            .name(format!("xenrust-guest-{tid}"))
            .stack_size(GUEST_HOST_STACK)
            .spawn(move || {
                let rt = Arc::as_ptr(&rt_arc);
                WORKER.set(Some((rt_arc, thread_arc)));
                // SAFETY: WORKER keeps the runtime alive until the guest code has ended.
                let rt = unsafe { &*rt };
                let runtime = std::ptr::from_ref(rt).cast_mut().cast();
                let mut ctx = CpuContext::new(rt.memory.base_ptr(), runtime);
                init_thread_context(&mut ctx, &thread_snap);
                rt.execute_guest_entry(&mut ctx, entry);
                let Some((rt_arc, thread_arc)) = WORKER.take() else {
                    return;
                };
                let mut g = thread_arc.lock().unwrap_or_else(|e| e.into_inner());
                g.terminated = true;
                rt_arc.dispatcher.set(&rt_arc.memory, g.kthread_addr);
            });
    }

    /// Executes a guest function entry point using the statically compiled function table,
    /// transparently falling back to the hybrid interpreter if `entry` is uncompiled.
    pub fn execute_guest_entry(&self, ctx: &mut CpuContext, entry: u32) {
        GUEST_CTX.with(|c| {
            if c.get().is_null() {
                c.set(ctx);
                let marker = 0u8;
                HOST_STACK.with(|s| s.set((std::ptr::addr_of!(marker) as usize, 0)));
            }
        });
        if let Some(f) = self.lookup_compiled(entry) {
            // SAFETY: `f` was statically compiled by `xenrust-recomp` with matching C ABI.
            unsafe {
                f(ctx);
            }
        } else {
            self.handle_indirect(ctx, entry);
        }
    }

    /// Queues a file's completion routine for the calling guest thread. XAPI marks its own with
    /// the lowest bit.
    pub fn queue_user_apc(&self, routine: u32, context: u32, io_status: u32) {
        if routine & !1 != 0 {
            USER_APCS.with_borrow_mut(|q| q.push_back([routine & !1, context, io_status]));
        }
    }

    /// Runs the completion routines the calling guest thread has waiting, as an alertable wait
    /// does; false if there are none.
    pub fn run_user_apcs(&self, ctx: &mut CpuContext) -> bool {
        // What a guest function may change and the waiting one still needs.
        let (sp, lr, pc) = (ctx.r[1], ctx.lr, ctx.pc);
        let mut any = false;
        while ctx.halted == 0
            && let Some([routine, context, io_status]) =
                USER_APCS.with_borrow_mut(VecDeque::pop_front)
        {
            any = true;
            // Clear of what the waiting function may keep below its stack pointer.
            ctx.r[1] = sp.wrapping_sub(0x100);
            ctx.r[3..6].copy_from_slice(&[context, io_status, 0].map(u64::from));
            ctx.lr = 0xFFFF_FFF0;
            self.execute_guest_entry(ctx, routine);
            (ctx.r[1], ctx.lr, ctx.pc) = (sp, lr, pc);
        }
        any
    }

    pub fn tls_alloc(&self) -> u32 {
        let mut bm = self.tls_bitmap.lock().unwrap_or_else(|e| e.into_inner());
        for (i, used) in bm.iter_mut().enumerate() {
            if !*used {
                *used = true;
                return i as u32;
            }
        }
        u32::MAX
    }

    pub fn tls_free(&self, slot: u32) -> bool {
        let mut bm = self.tls_bitmap.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = bm.get_mut(slot as usize) {
            *entry = false;
            true
        } else {
            false
        }
    }

    pub fn timebase(&self) -> u64 {
        // 50 MHz Xbox 360 Xenon timebase clock.
        let ns = self.start_time.elapsed().as_nanos() as u64;
        ns / 20
    }

    pub fn title_id(&self) -> u32 {
        self.title_id.load(Ordering::Relaxed)
    }

    pub fn game_region(&self) -> u32 {
        self.game_region.load(Ordering::Relaxed)
    }

    pub fn language(&self) -> u32 {
        self.language.load(Ordering::Relaxed)
    }

    pub fn country(&self) -> u8 {
        self.country.load(Ordering::Relaxed)
    }

    /// Sets the active Xbox 360 system language and matching country code before booting a game.
    pub fn set_language(&self, lang: XboxLanguage) {
        self.language.store(lang.xam_id(), Ordering::Relaxed);
        self.country
            .store(lang.default_country(), Ordering::Relaxed);
    }

    /// Installs a user-supplied Xbox 360 avatar profile for `XamAvatar*` calls.
    pub fn set_avatar_profile(&self, profile: AvatarProfile) {
        *self
            .avatar_profile
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(profile);
    }

    pub fn avatar_profile(&self) -> Option<AvatarProfile> {
        self.avatar_profile
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// A callable guest address for a xam export XenRust implements (`XexGetProcedureAddress`):
    /// a `blr` stub that `handle_indirect` routes to `handle_import`.
    pub fn xam_procedure(&self, ordinal: u16) -> Option<u32> {
        if !crate::xam::is_handled_ordinal(ordinal)
            && !JD2015_XAM_DYNAMIC_ORDINALS.contains(&ordinal)
        {
            return None;
        }
        let mut procs = self
            .xam_procedures
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((&addr, _)) = procs.iter().find(|&(_, &o)| o == ordinal) {
            return Some(addr);
        }
        let addr = self.memory.alloc_system(4, 4).ok()?;
        self.memory.write_be_u32(addr, 0x4E80_0020); // blr
        procs.insert(addr, ordinal);
        Some(addr)
    }

    pub fn main_module_handle(&self) -> u32 {
        self.main_module_handle.load(Ordering::Relaxed)
    }

    pub fn execution_id_guest_addr(&self) -> u32 {
        self.execution_id_addr.load(Ordering::Relaxed)
    }

    pub fn tls_info(&self) -> Option<TlsInfo> {
        *self.tls_info.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The body in the title's avatar library, for an avatar the title itself puts the clothes
    /// `dressed` on; `None` until the library has unpacked it.
    pub fn avatar_body(&self, dressed: u32) -> Option<Body> {
        let mut bodies = self.avatar_bodies.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(body) = bodies.iter().find(|b| b.dressed == dressed) {
            return Some(body.clone());
        }
        let (start, len) = self.lookup_section(".data")?;
        let model = avatar::find_default_model(&self.memory, start, len)?;
        let body = Body::new(&self.memory, model, dressed)?;
        bodies.push(body.clone());
        Some(body)
    }

    pub fn lookup_section(&self, name: &str) -> Option<(u32, u32)> {
        self.sections
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .copied()
    }

    pub fn lookup_xex_header_field(&self, key: u32) -> u32 {
        self.xex_header_fields
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .copied()
            .unwrap_or(0)
    }

    pub fn nui_streaming(&self) -> bool {
        self.nui_streaming.load(Ordering::Relaxed)
    }

    pub fn set_nui_streaming(&self, streaming: bool) {
        self.nui_streaming.store(streaming, Ordering::Relaxed);
    }

    pub fn log_debug(&self, msg: &str) {
        // Live under --trace: a crash never reaches the summary that lists them.
        if self.is_tracing() {
            eprintln!("[DbgPrint] {}", msg.trim_end());
        }
        self.debug_log
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(msg.to_string());
    }

    pub fn record_unhandled_import(&self, lib: &str, ordinal: u16) {
        if self.is_tracing() {
            eprintln!("[unhandled] {lib} ordinal 0x{ordinal:04X}");
        }
        self.unhandled_imports
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((lib.to_string(), ordinal));
    }

    pub fn record_spawned_thread(&self, tid: u32, start: u32, param: u32) {
        self.spawned_threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((tid, start, param));
    }

    pub fn spawned_threads(&self) -> Vec<(u32, u32, u32)> {
        self.spawned_threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn record_file_open(&self, path: String, found: bool) {
        if self.trace_imports.load(Ordering::Relaxed) {
            eprintln!("[VFS] {} `{path}`", if found { "OPEN" } else { "MISS" });
        }
        self.opened_files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((path, found));
    }

    pub fn opened_files(&self) -> Vec<(String, bool)> {
        self.opened_files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// `VdSetGraphicsInterruptCallback`: from now on the game's callback runs at every vblank
    /// (source 0) and for every `PM4_INTERRUPT` (source 1), like Xenia's `MarkVblank`.
    pub fn set_gfx_interrupt_callback(&self, cb: u32, user_data: u32) {
        *self
            .gfx_interrupt_cb
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = (cb, user_data);
        self.start_interrupt_thread();
    }

    /// A guest store to a GPU register: may run ring packets, present a frame, raise interrupts.
    /// An MMIO read: the APU's XMA registers (ADR-017) or the GPU's.
    ///
    /// The vblank handler's display registers never wait for the command processor, which holds
    /// the GPU for as long as a frame takes.
    pub fn mmio_read32(&self, addr: u32) -> u32 {
        if addr & 0xFFFF_0000 == xenrust_audio::xma::APU_MMIO_BASE {
            return self.audio.apu.mmio_read32(addr, self.xma_contexts);
        }
        if self.cp_thread_started.load(Ordering::Acquire) {
            let idx = ((addr & 0xFFFF) / 4) as usize;
            if idx == xenrust_gpu::pm4::reg::CP_RB_RPTR {
                return self.cp_rptr.load(Ordering::Acquire);
            }
            if idx == xenrust_gpu::pm4::reg::CP_RB_WPTR {
                return self.cp_wptr.load(Ordering::Acquire);
            }
            if idx == D1MODE_VBLANK_STATUS {
                return 1;
            }
        }
        self.gpu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mmio_read32(addr)
    }

    /// An MMIO write: the APU's XMA registers (ADR-017) or the GPU's.
    pub fn mmio_write32(&self, addr: u32, val: u32) {
        if addr & 0xFFFF_0000 == xenrust_audio::xma::APU_MMIO_BASE {
            self.audio
                .apu
                .mmio_write32(&self.memory, addr, val, self.xma_contexts);
            return;
        }
        self.gpu_mmio_write32(addr, val);
    }

    pub fn gpu_mmio_write32(&self, addr: u32, val: u32) {
        let idx = ((addr & 0xFFFF) / 4) as usize;
        if idx == xenrust_gpu::pm4::reg::CP_RB_WPTR
            && self.cp_thread_started.load(Ordering::Acquire)
        {
            self.cp_wptr.store(val, Ordering::Release);
            self.wake_cp();
            return;
        }
        if idx == D1GRPH_PRIMARY_SURFACE_ADDRESS && self.cp_thread_started.load(Ordering::Acquire) {
            return; // `XE_SWAP` presents; nothing here reads it
        }
        let irqs = {
            let mut gpu = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
            gpu.mmio_write32(addr, val, &self.memory);
            gpu.take_interrupts()
        };
        self.process_gpu_commands();
        self.queue_gfx_interrupts(irqs);
    }

    /// Resets lock-free WPTR/RPTR mirrors after `VdInitializeRingBuffer`.
    pub fn reset_cp_ptrs(&self) {
        self.cp_wptr.store(0, Ordering::Release);
        self.cp_rptr.store(0, Ordering::Release);
    }

    /// Wakes the async Command Processor thread.
    pub fn wake_cp(&self) {
        let mut seq = self.cp_wake_seq.lock().unwrap_or_else(|e| e.into_inner());
        *seq = seq.wrapping_add(1);
        self.cp_wake_cv.notify_one();
    }

    /// Dedicated host thread that drains the PM4 ring buffer asynchronously so the guest PPC CPU
    /// never blocks on wgpu rendering or swap readback when writing `CP_RB_WPTR` (ADR-019).
    pub fn start_cp_thread(&self) {
        if !self.native_threads_enabled.load(Ordering::Acquire)
            || self.cp_thread_started.swap(true, Ordering::AcqRel)
        {
            return;
        }
        let Some(rt) = self.self_weak.get().and_then(Weak::upgrade) else {
            self.cp_thread_started.store(false, Ordering::Release);
            return;
        };
        let cp = Arc::clone(&rt);
        self.gpu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .on_interrupt = Some(Box::new(move |irq| cp.run_cp_interrupt(irq)));
        let _ = std::thread::Builder::new()
            .name("xenrust-gpu-cp".into())
            .stack_size(GUEST_HOST_STACK)
            .spawn(move || {
                let mut seen = 0u64;
                loop {
                    {
                        let seq = rt.cp_wake_seq.lock().unwrap_or_else(|e| e.into_inner());
                        let seq = rt
                            .cp_wake_cv
                            .wait_while(seq, |s| *s == seen)
                            .unwrap_or_else(|e| e.into_inner());
                        seen = *seq;
                    }
                    loop {
                        let wptr = rt.cp_wptr.load(Ordering::Acquire);
                        let vblanks = rt.cp_vblanks.swap(0, Ordering::AcqRel);
                        let (cmds, irqs, rptr) = {
                            let mut gpu = rt.gpu.lock().unwrap_or_else(|e| e.into_inner());
                            if vblanks > 0 {
                                gpu.add_vblanks(vblanks);
                            }
                            gpu.set_write_ptr(wptr);
                            gpu.drain_ring_buffer(&rt.memory);
                            (gpu.take_commands(), gpu.take_interrupts(), gpu.read_ptr())
                        };
                        rt.cp_rptr.store(rptr, Ordering::Release);
                        rt.handle_gpu_commands(cmds);
                        rt.queue_gfx_interrupts(irqs);
                        if rt.cp_wptr.load(Ordering::Acquire) == wptr
                            && rt.cp_vblanks.load(Ordering::Acquire) == 0
                        {
                            break;
                        }
                    }
                }
            });
    }

    /// Hands `PM4_INTERRUPT`s to the interrupt thread.
    pub fn queue_gfx_interrupts(&self, irqs: Vec<xenrust_gpu::pm4::CpInterrupt>) {
        if irqs.is_empty() {
            return;
        }
        self.interrupt_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(irqs);
        self.interrupt_cv.notify_all();
    }

    /// Runs the guest callback for one `PM4_INTERRUPT` on the interrupt thread and waits for it.
    fn run_cp_interrupt(&self, irq: xenrust_gpu::pm4::CpInterrupt) {
        if !self.interrupt_thread_started.load(Ordering::Acquire) {
            return; // no callback registered
        }
        self.queue_gfx_interrupts(vec![irq]);
        let q = self
            .interrupt_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // A handler that itself needs the command processor must not hang it for good.
        let _ = self
            .interrupt_cv
            .wait_timeout_while(q, Duration::from_millis(50), |q| !q.is_empty());
    }

    /// A guest stack and PCR for a host thread that runs guest callbacks: `(pcr, stack_top)`.
    fn system_guest_thread(&self) -> Option<(u32, u32)> {
        let tid = self.alloc_thread_id();
        let tls = *self.tls_info.lock().unwrap_or_else(|e| e.into_inner());
        let thread = match setup_guest_thread(&self.memory, tid, 0x4_0000, tls, 0, 0, 0, false) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[kernel] no guest stack for a system thread: {e:?}");
                return None;
            }
        };
        let pcr_stack = (thread.pcr_addr, thread.stack_base - 0x100);
        self.register_thread_by_tid(tid, Arc::new(Mutex::new(thread)));
        Some(pcr_stack)
    }

    /// Calls each XAudio render driver client's callback once, with its context word in r3.
    pub fn pump_audio_clients(&self, ctx: &mut CpuContext) {
        let (sp, pcr) = (ctx.r[1], ctx.r[13]);
        self.audio.call_clients(|callback, arg| {
            ctx.r[1] = sp;
            ctx.r[13] = pcr;
            ctx.r[3] = u64::from(arg);
            ctx.lr = 0xFFFF_FFF0;
            ctx.halted = 0;
            self.execute_guest_entry(ctx, callback);
        });
    }

    /// The audio hardware's clock: one host thread asks every render driver client for a frame
    /// of 256 samples at 48 kHz (every 5.333 ms), as the console does.
    // shortcut: paced by the wall clock, not the host device; `HostReader` catches up when the
    // queue grows, but a device with a faster clock empties it now and then.
    pub fn start_audio_thread(&self) {
        if !self.native_threads_enabled.load(Ordering::Acquire)
            || self.audio_thread_started.swap(true, Ordering::AcqRel)
        {
            return;
        }
        let Some(rt) = self.self_weak.get().and_then(Weak::upgrade) else {
            return;
        };
        let Some((pcr, stack_top)) = self.system_guest_thread() else {
            return;
        };
        let _ = std::thread::Builder::new()
            .name("xenrust-audio".into())
            .stack_size(GUEST_HOST_STACK)
            .spawn(move || {
                let period = Duration::from_nanos(5_333_333);
                let mut ctx =
                    CpuContext::new(rt.memory.base_ptr(), Arc::as_ptr(&rt).cast_mut().cast());
                let mut next = Instant::now();
                loop {
                    ctx.r[1] = u64::from(stack_top);
                    ctx.r[13] = u64::from(pcr);
                    rt.pump_audio_clients(&mut ctx);
                    next += period;
                    let now = Instant::now();
                    if next > now {
                        std::thread::sleep(next - now);
                    } else if now - next > Duration::from_millis(100) {
                        next = now; // fell far behind: drop the backlog instead of bursting
                    }
                }
            });
    }

    /// One host thread with its own guest stack and PCR plays the GPU interrupt DPC: 60 Hz
    /// vblanks (also retrying a ring stalled on `WAIT_REG_MEM`) and queued `PM4_INTERRUPT`s.
    fn start_interrupt_thread(&self) {
        if !self.native_threads_enabled.load(Ordering::Acquire)
            || self.interrupt_thread_started.swap(true, Ordering::AcqRel)
        {
            return;
        }
        let Some(rt) = self.self_weak.get().and_then(Weak::upgrade) else {
            return;
        };
        let Some((pcr, stack_top)) = self.system_guest_thread() else {
            return;
        };
        let _ = std::thread::Builder::new()
            .name("xenrust-gpu-interrupts".into())
            .stack_size(GUEST_HOST_STACK)
            .spawn(move || {
                let frame = Duration::from_nanos(16_666_667);
                let mut ctx =
                    CpuContext::new(rt.memory.base_ptr(), Arc::as_ptr(&rt).cast_mut().cast());
                let mut next_vblank = Instant::now() + frame;
                loop {
                    let irq = {
                        let q = rt.interrupt_queue.lock().unwrap_or_else(|e| e.into_inner());
                        let wait = next_vblank.saturating_duration_since(Instant::now());
                        let (q, _) = rt
                            .interrupt_cv
                            .wait_timeout_while(q, wait, |q| q.is_empty())
                            .unwrap_or_else(|e| e.into_inner());
                        q.first().cloned()
                    };
                    if let Some(irq) = irq {
                        irq.restore_scratch(&rt.memory);
                        rt.run_gfx_interrupt(&mut ctx, pcr, stack_top, 1, irq.cpu);
                        rt.interrupt_queue
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(0);
                        rt.interrupt_cv.notify_all();
                    }
                    let now = Instant::now();
                    if now >= next_vblank {
                        next_vblank += frame;
                        if now.saturating_duration_since(next_vblank) > Duration::from_millis(100) {
                            next_vblank = now + frame;
                        }
                        if rt.cp_thread_started.load(Ordering::Acquire) {
                            rt.cp_vblanks.fetch_add(1, Ordering::AcqRel);
                            rt.wake_cp();
                        } else {
                            let irqs = {
                                let mut gpu = rt.gpu.lock().unwrap_or_else(|e| e.into_inner());
                                gpu.vblank();
                                gpu.drain_ring_buffer(&rt.memory);
                                gpu.take_interrupts()
                            };
                            rt.process_gpu_commands();
                            rt.queue_gfx_interrupts(irqs);
                        }
                        rt.run_gfx_interrupt(&mut ctx, pcr, stack_top, 0, 2);
                    }
                }
            });
    }

    /// Calls the guest interrupt callback `cb(source, user_data)` as if on CPU `cpu`.
    fn run_gfx_interrupt(
        &self,
        ctx: &mut CpuContext,
        pcr: u32,
        stack_top: u32,
        source: u32,
        cpu: u32,
    ) {
        let (cb, user_data) = self.gfx_interrupt_callback();
        if cb == 0 {
            return;
        }
        if source == 1 && self.is_tracing() {
            eprintln!("[gfx-int] CP interrupt on cpu {cpu} -> 0x{cb:08X}");
        }
        self.memory.write_u8(pcr + 0x10C, cpu as u8); // prcb.current_cpu
        ctx.r[1] = u64::from(stack_top);
        ctx.r[13] = u64::from(pcr);
        ctx.r[3] = u64::from(source);
        ctx.r[4] = u64::from(user_data);
        ctx.lr = 0xFFFF_FFF0;
        ctx.halted = 0;
        self.execute_guest_entry(ctx, cb);
    }

    pub fn gfx_interrupt_callback(&self) -> (u32, u32) {
        *self
            .gfx_interrupt_cb
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub fn swap_count(&self) -> u64 {
        self.swap_count.load(Ordering::Relaxed)
    }

    pub fn latest_frame(&self) -> Option<Arc<PresentedFrame>> {
        self.latest_frame
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn debug_log_snapshot(&self) -> Vec<String> {
        self.debug_log
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn import_histogram(&self) -> BTreeMap<(u32, u16), u64> {
        let mut out = self
            .import_histogram_overflow
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        for (lib_id, slots) in self.import_counts.iter().enumerate() {
            for (ord, counter) in slots.iter().enumerate() {
                let n = counter.load(Ordering::Relaxed);
                if n > 0 {
                    *out.entry((lib_id as u32, ord as u16)).or_default() += n;
                }
            }
        }
        out
    }

    pub fn import_call_count(&self) -> u64 {
        self.import_call_count.load(Ordering::Relaxed)
    }

    /// `(target, calls)` of each indirect target with no compiled code, most called first.
    pub fn missing_targets(&self) -> Vec<(u32, u64)> {
        let mut v: Vec<(u32, u64)> = self
            .missing_targets
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(&a, &n)| (a, n))
            .collect();
        v.sort_by_key(|&(a, n)| (std::cmp::Reverse(n), a));
        v
    }

    /// Drains queued PM4 `GpuCommand`s from `CommandProcessor`, updating the live RGBA8
    /// framebuffer on `GpuCommand::Swap` for window presentation.
    pub fn process_gpu_commands(&self) {
        let cmds = {
            let mut gpu = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
            gpu.take_commands()
        };
        self.handle_gpu_commands(cmds);
    }

    fn handle_gpu_commands(&self, cmds: Vec<GpuCommand>) {
        for cmd in cmds {
            match &cmd {
                GpuCommand::LoadShader { stage, dwords } => {
                    if let Some(dir) = self.shader_dump_dir.get() {
                        dump_shader(dir, *stage, dwords);
                    }
                }
                GpuCommand::Draw { prim_type, .. } => {
                    *self
                        .prim_histogram
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .entry(*prim_type)
                        .or_default() += 1;
                }
                GpuCommand::Swap { .. } => {}
            }
            if let GpuCommand::Swap {
                fetch,
                frontbuffer_phys,
                width,
                height,
                frame_index,
                frame,
            } = cmd
            {
                let tex = xenrust_gpu::texture::TextureFetch::decode(fetch);
                {
                    // Rare (on change only): tells a black screen from an unread front buffer.
                    static LAST: Mutex<(u32, u32, bool)> = Mutex::new((0, 0, false));
                    let now = (frontbuffer_phys, tex.format, frame.is_some());
                    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
                    if *last != now {
                        eprintln!(
                            "[swap] frame {frame_index}: frontbuffer 0x{frontbuffer_phys:08X} format {} {}x{} rendered={}",
                            tex.format, tex.width, tex.height, now.2
                        );
                        *last = now;
                    }
                }
                let (w, h, rgba) = match frame.or_else(|| {
                    xenrust_gpu::texture::read_rgba8(&self.memory, &tex)
                        .map(|rgba| (tex.width, tex.height, rgba))
                }) {
                    Some(f) => f,
                    None => {
                        let (w, h) = (width.clamp(16, 1920), height.clamp(16, 1080));
                        (w, h, self.capture_frontbuffer_rgba(frontbuffer_phys, w, h))
                    }
                };
                *self.latest_frame.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(Arc::new(PresentedFrame {
                        width: w,
                        height: h,
                        rgba,
                        frame_index,
                    }));
                self.swap_count.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn capture_frontbuffer_rgba(&self, phys: u32, width: u32, height: u32) -> Vec<u8> {
        let pixel_count = (width as usize) * (height as usize);
        let mut rgba = vec![0u8; pixel_count * 4];
        if phys != 0 {
            let va = self.memory.physical_to_virtual(phys);
            if self.memory.is_committed(va) {
                let raw = self.memory.read_bytes(va, pixel_count * 4);
                // Xbox 360 frontbuffers are typically big-endian A8R8G8B8 / X8R8G8B8.
                for (dst, src) in rgba
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(raw.as_chunks::<4>().0.iter())
                {
                    dst[0] = src[1]; // R
                    dst[1] = src[2]; // G
                    dst[2] = src[3]; // B
                    dst[3] = 0xFF; // A
                }
                return rgba;
            }
        }
        // Fall back to resolving directly from the 10 MiB EDRAM render target.
        let edram = self.edram.lock().unwrap_or_else(|e| e.into_inner());
        edram.resolve_rgba8(0, width, height)
    }

    /// Dispatches an import call (`lib_id`: 0 = `xboxkrnl.exe`, 1 = `xam.xex`).
    pub fn handle_import(&self, ctx: &mut CpuContext, lib_id: u32, ordinal: u16) {
        // Host stack each guest thread uses: tail calls between guest functions are host calls,
        // so a guest loop of them grows it until the thread overflows.
        HOST_STACK.with(|s| {
            let (top, deepest) = s.get();
            let here = &top as *const usize as usize;
            let mib = top.saturating_sub(here) >> 20;
            if top != 0 && mib > deepest {
                s.set((top, mib));
                eprintln!(
                    "[stack] {} uses {mib} MiB of host stack (guest LR 0x{:08X})",
                    std::thread::current().name().unwrap_or("?"),
                    ctx.lr as u32
                );
            }
        });
        let n = self.import_call_count.fetch_add(1, Ordering::Relaxed);
        if (lib_id as usize) < self.import_counts.len() && (ordinal as usize) < IMPORT_HIST_SLOTS {
            self.import_counts[lib_id as usize][ordinal as usize].fetch_add(1, Ordering::Relaxed);
        } else {
            let mut hist = self
                .import_histogram_overflow
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *hist.entry((lib_id, ordinal)).or_insert(0) += 1;
        }
        let trace = self.trace_imports.load(Ordering::Relaxed);
        let should_log = trace
            && (lib_id != 0
                || !matches!(
                    ordinal,
                    0x0125 | 0x0130 | 0x0141 | 0x0154 | 0x0155 | 0x00CC | 0x00DC | 0x005A | 0x0101
                ));
        if should_log {
            let lib = if lib_id == 0 { "xboxkrnl" } else { "xam" };
            eprintln!(
                "[import #{n}] {lib}!0x{ordinal:04X} (r3=0x{:X} r4=0x{:X} r5=0x{:X} r6=0x{:X} r7=0x{:X} r8=0x{:X} r9=0x{:X} r10=0x{:X}) LR=0x{:08X} PCR=0x{:X}",
                ctx.r[3],
                ctx.r[4],
                ctx.r[5],
                ctx.r[6],
                ctx.r[7],
                ctx.r[8],
                ctx.r[9],
                ctx.r[10],
                ctx.lr,
                ctx.r[13]
            );
        }
        match lib_id {
            0 => dispatch_xboxkrnl(self, ctx, ordinal),
            1 => dispatch_xam(self, ctx, ordinal),
            _ => self.record_unhandled_import("unknown", ordinal),
        }
        if should_log {
            eprintln!("  -> r3=0x{:X}", ctx.r[3]);
        }
    }

    /// Dispatches an indirect call (`bctrl`/`bctr`) through the lock-free static compiled table,
    /// seamlessly falling back to a hybrid interpreter trampoline for unseeded mid-function targets.
    pub fn handle_indirect(&self, ctx: &mut CpuContext, target: u32) {
        let depth = INDIRECT_DEPTH.with(|d| {
            let v = d.get() + 1;
            d.set(v);
            v
        });
        if depth > 400 {
            if depth == 401 {
                eprintln!(
                    "[GUARD] indirect call recursion depth > 400 at target=0x{target:08X}, LR=0x{:08X}, SP=0x{:08X}",
                    ctx.lr, ctx.r[1] as u32
                );
            }
            ctx.pc = target;
            ctx.halted = 1;
            INDIRECT_DEPTH.with(|d| d.set(d.get() - 1));
            return;
        }
        let trace = self.trace_imports.load(Ordering::Relaxed);
        if trace && depth > 395 {
            eprintln!(
                "[indirect depth={depth}] target=0x{target:08X} LR=0x{:08X} SP=0x{:08X}",
                ctx.lr, ctx.r[1] as u32
            );
        }
        if let Some(f) = self.lookup_compiled(target) {
            // SAFETY: `f` was statically compiled by `xenrust-recomp` with matching C ABI.
            unsafe {
                f(ctx);
            }
            INDIRECT_DEPTH.with(|d| d.set(d.get() - 1));
            return;
        }
        let xam_ordinal = self
            .xam_procedures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&target)
            .copied();
        if let Some(ordinal) = xam_ordinal {
            self.handle_import(ctx, 1, ordinal);
            INDIRECT_DEPTH.with(|d| d.set(d.get() - 1));
            return;
        }
        // Interpreting data trashes every register and crashes later, somewhere else. 64 KiB past
        // the last function's start still belongs to that function.
        let is_code = self
            .direct_func_table
            .get()
            .is_none_or(|t| (target.wrapping_sub(t.base) >> 2) as usize <= t.slots.len() + 0x4000);
        if target == 0 || target == 0xFFFF_FFF0 || !is_code || !self.memory.is_committed(target) {
            ctx.pc = target;
            ctx.halted = 1;
            let mut missing = self
                .missing_targets
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let calls = missing.entry(target).or_default();
            *calls += 1;
            if *calls == 1 {
                eprintln!(
                    "[cpu] call to 0x{target:08X}, which is not code: LR=0x{:08X} SP=0x{:08X}",
                    ctx.lr as u32, ctx.r[1] as u32
                );
            }
            INDIRECT_DEPTH.with(|d| d.set(d.get() - 1));
            return;
        }
        *self
            .missing_targets
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(target)
            .or_default() += 1;
        self.execute_interpreted_until_return(ctx, target);
        INDIRECT_DEPTH.with(|d| d.set(d.get() - 1));
    }

    /// Hybrid trampoline: executes an unseeded guest target (e.g. a dynamic vtable thunk or
    /// undetected switch arm) using `xenrust-cpu`'s interpreter until it returns to our caller,
    /// immediately re-entering native compiled code on any `bl` or tail `b` to a compiled function.
    fn execute_interpreted_until_return(&self, ctx: &mut CpuContext, start_pc: u32) {
        let mut hooks = RuntimeInterpreterHooks { runtime: self };
        let mut pc = start_pc;
        let mut depth = 0usize;
        // Native code runs on after a halt, so what it calls next must run too.
        ctx.halted = 0;

        // No instruction limit: leaving halfway hands the caller this code's stack and registers.
        while ctx.halted == 0 && pc != 0xFFFF_FFF0 {
            if !self.memory.is_committed(pc) {
                ctx.pc = pc;
                ctx.halted = 1;
                break;
            }
            let raw = self.memory.read_be_u32(pc);
            let insn = decode(raw);

            // Fast re-entry into native compiled code on calls (`bl`, `bctrl`) and tail jumps
            // (`b`, `bctr`).
            let target = match insn.opcode {
                Opcode::B => insn.branch_target(pc),
                Opcode::Bcctr if insn.is_unconditional_bo() => Some(ctx.ctr as u32 & !3),
                _ => None,
            };
            if let Some(compiled) = target.and_then(|t| self.lookup_compiled(t)) {
                if insn.lk() {
                    ctx.lr = u64::from(pc.wrapping_add(4));
                    pc = if call_catching_longjmp(compiled, ctx) {
                        ctx.lr as u32 & !3
                    } else {
                        pc.wrapping_add(4)
                    };
                    continue;
                }
                // Tail call into a compiled function returns straight to our caller if depth == 0.
                // SAFETY: `compiled` was statically compiled with matching C ABI.
                unsafe {
                    compiled(ctx);
                }
                if depth == 0 {
                    return;
                }
                depth -= 1;
                pc = (ctx.lr as u32) & !3;
                continue;
            }

            let is_call = matches!(
                insn.opcode,
                Opcode::B | Opcode::Bc | Opcode::Bcctr | Opcode::Bclr
            ) && insn.lk();
            let is_ret = insn.opcode == Opcode::Bclr && !insn.lk();

            match step_instruction(ctx, &self.memory, &mut hooks, pc, raw) {
                StepOutcome::Continue(next) => {
                    if is_ret && next == ((ctx.lr as u32) & !3) {
                        if depth == 0 {
                            return;
                        }
                        depth -= 1;
                    } else if is_call && next != pc.wrapping_add(4) {
                        depth += 1;
                    }
                    pc = next;
                }
                StepOutcome::Syscall { .. } | StepOutcome::Trap { .. } => {
                    ctx.pc = pc;
                    ctx.halted = 1;
                    break;
                }
            }
        }
    }
}

/// Bridges `XenRuntime` into `xenrust-cpu`'s reference interpreter for diagnostics and testing.
pub struct RuntimeInterpreterHooks<'a> {
    pub runtime: &'a XenRuntime,
}

impl InterpreterHooks for RuntimeInterpreterHooks<'_> {
    fn mmio_read32(&mut self, addr: u32) -> u32 {
        self.runtime.mmio_read32(addr)
    }

    fn mmio_write32(&mut self, addr: u32, val: u32) {
        self.runtime.mmio_write32(addr, val);
    }

    fn timebase(&self) -> u64 {
        self.runtime.timebase()
    }
}

// =========================================================================
// C-ABI entry points linked directly by Cranelift-recompiled `.obj` files
// =========================================================================

/// # Safety
/// `ctx` must point to an active `CpuContext` whose `runtime` points to a live `XenRuntime`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xenrust_call_import(ctx: *mut CpuContext, lib_id: u32, ordinal: u32) {
    // SAFETY: Caller passes valid thread `CpuContext` with initialized `runtime`.
    let ctx_ref = unsafe { &mut *ctx };
    if ctx_ref.runtime.is_null() {
        return;
    }
    let rt = unsafe { &*(ctx_ref.runtime.cast::<XenRuntime>()) };
    rt.handle_import(ctx_ref, lib_id, ordinal as u16);
    // ExTerminateThread never returns on the console, so recompiled code has nothing sensible
    // after the call. The handler already marked the thread terminated and signalled it; end the
    // host thread of a native worker here instead of running on into the next function.
    #[cfg(windows)]
    if lib_id == 0
        && ordinal == 0x0019
        && let Some(worker) = WORKER.take()
    {
        drop(worker);
        unsafe extern "system" {
            fn ExitThread(code: u32) -> !;
        }
        // SAFETY: no locks are held here; the thread's kernel bookkeeping is already done.
        unsafe { ExitThread(0) }
    }
}

/// # Safety
/// `ctx` must point to an active `CpuContext` whose `runtime` points to a live `XenRuntime`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xenrust_call_indirect(ctx: *mut CpuContext, target: u32) {
    // SAFETY: Caller passes valid thread `CpuContext` with initialized `runtime`.
    let ctx_ref = unsafe { &mut *ctx };
    if ctx_ref.runtime.is_null() {
        ctx_ref.halted = 1;
        return;
    }
    let rt = unsafe { &*(ctx_ref.runtime.cast::<XenRuntime>()) };
    rt.handle_indirect(ctx_ref, target);
}

/// Runs the guest function at `addr` in the interpreter: one that calls `setjmp`, so that a
/// `longjmp` can go on in the middle of it.
///
/// # Safety
/// `ctx` must point to an active `CpuContext` whose `runtime` is null or a live `XenRuntime`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xenrust_call_interpreted(ctx: *mut CpuContext, addr: u32) {
    // SAFETY: Caller passes valid thread `CpuContext`.
    let ctx = unsafe { &mut *ctx };
    if ctx.runtime.is_null() {
        return;
    }
    // SAFETY: a non-null `runtime` is the live `XenRuntime` this context runs under.
    let rt = unsafe { &*ctx.runtime.cast::<XenRuntime>() };
    rt.execute_interpreted_until_return(ctx, addr);
}

/// Runs the guest's own `longjmp` at `addr`, which restores the registers `setjmp` saved, then
/// goes on where that `setjmp` returned. It only returns when that function is not on the stack.
///
/// # Safety
/// As `xenrust_call_interpreted`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xenrust_longjmp(ctx: *mut CpuContext, addr: u32) {
    // SAFETY: the caller's promise.
    unsafe {
        xenrust_call_interpreted(ctx, addr);
        finish_longjmp(&*ctx);
        eprintln!(
            "[cpu] longjmp to a function that is not running: LR=0x{:08X} SP=0x{:08X}",
            (*ctx).lr as u32,
            (*ctx).r[1] as u32
        );
    }
}

/// The `tail` entry for a guest `bctr` tail call to `target` (0: use `xenrust_call_indirect`).
///
/// # Safety
/// `ctx` must point to an active `CpuContext` whose `runtime` is null or a live `XenRuntime`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xenrust_resolve_tail(ctx: *mut CpuContext, target: u32) -> u64 {
    // SAFETY: Caller passes valid thread `CpuContext`.
    let runtime = unsafe { (*ctx).runtime };
    if runtime.is_null() {
        return 0;
    }
    // SAFETY: a non-null `runtime` is the live `XenRuntime` this context runs under.
    unsafe { &*runtime.cast::<XenRuntime>() }.lookup_tail(target) as u64
}

/// # Safety
/// `ctx` must point to an active `CpuContext` whose `runtime` points to a live `XenRuntime`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xenrust_call_hook(ctx: *mut CpuContext, hook_id: u32) {
    // SAFETY: Caller passes valid thread `CpuContext` with initialized `runtime`.
    let ctx_ref = unsafe { &mut *ctx };
    if ctx_ref.runtime.is_null() {
        return;
    }
    let rt = unsafe { &*(ctx_ref.runtime.cast::<XenRuntime>()) };
    if hook_id >= 0x8000_0000 {
        rt.count_probe(hook_id);
        return;
    }
    dispatch_nui_hook(rt, ctx_ref, hook_id);
}

/// # Safety
/// `ctx` must point to an active `CpuContext` whose `runtime` points to a live `XenRuntime`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xenrust_mmio_read32(ctx: *mut CpuContext, addr: u32) -> u32 {
    // SAFETY: Caller passes valid thread `CpuContext` with initialized `runtime`.
    let ctx_ref = unsafe { &mut *ctx };
    if ctx_ref.runtime.is_null() {
        return 0;
    }
    let rt = unsafe { &*(ctx_ref.runtime.cast::<XenRuntime>()) };
    rt.mmio_read32(addr)
}

/// # Safety
/// `ctx` must point to an active `CpuContext` whose `runtime` points to a live `XenRuntime`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xenrust_mmio_write32(ctx: *mut CpuContext, addr: u32, val: u32) {
    // SAFETY: Caller passes valid thread `CpuContext` with initialized `runtime`.
    let ctx_ref = unsafe { &mut *ctx };
    if ctx_ref.runtime.is_null() {
        return;
    }
    let rt = unsafe { &*(ctx_ref.runtime.cast::<XenRuntime>()) };
    rt.mmio_write32(addr, val);
}

/// # Safety
/// `ctx` must point to an active `CpuContext` whose `runtime` points to a live `XenRuntime`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xenrust_timebase(ctx: *mut CpuContext) -> u64 {
    // SAFETY: Caller passes valid thread `CpuContext` with initialized `runtime`.
    let ctx_ref = unsafe { &mut *ctx };
    if ctx_ref.runtime.is_null() {
        return 0;
    }
    let rt = unsafe { &*(ctx_ref.runtime.cast::<XenRuntime>()) };
    rt.timebase()
}

/// Saves shader microcode as little-endian dwords, named by stage and content hash, once.
fn dump_shader(dir: &std::path::Path, stage: xenrust_gpu::ShaderStage, dwords: &[u32]) {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    dwords.hash(&mut h);
    let prefix = match stage {
        xenrust_gpu::ShaderStage::Vertex => "vs",
        xenrust_gpu::ShaderStage::Pixel => "ps",
    };
    let path = dir.join(format!("{prefix}_{:016x}.bin", h.finish()));
    if !path.exists() {
        let bytes: Vec<u8> = dwords.iter().flat_map(|d| d.to_le_bytes()).collect();
        let _ = std::fs::create_dir_all(dir).and_then(|_| std::fs::write(path, bytes));
    }
}

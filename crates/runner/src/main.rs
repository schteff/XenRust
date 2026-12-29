//! XenRust native Xbox 360 static port toolchain and runtime launcher.
//!
//! Commands:
//! - `xenrust analyze [xex-or-iso]`: inspects XEX2, ISO, PPC decode rate, and NUI/ST hooks.
//! - `xenrust recompile [xex-or-iso] [--fast] [--out generated/<title>.obj] [--probe A,B]`:
//!   recompiles all PPC functions into a Windows x64 COFF `.obj`; probed functions (hex guest
//!   addresses) count their calls, printed at the end of `run`.
//! - `xenrust link [obj-path] [--out generated/<title>_native.exe]`: links the recompiled `.obj`
//!   against the pure-Rust runtime to produce a standalone native Windows x64 game executable.
//! - `xenrust run [xex-or-iso] [--window] [--webcam|--kinect] [--trace] [--timeout-secs N]`:
//!   executes the linked native x86-64 game (with optional live `winit`/`wgpu` 1280x720 window,
//!   and the webcam Kinect or a real Kinect for Xbox 360 over WinUSB, docs/KINECT_USB.md).
//! - `xenrust boot [xex-or-iso] [--steps N] [--webcam] [--trace]`: runs the reference interpreter
//!   boot verifier for step-by-step diagnostics.

#[cfg_attr(
    not(xenrust_linked_game),
    expect(dead_code, reason = "only a build with the linked game samples it")
)]
mod sampler;

mod game_probe;
mod kinect_ui;
mod launcher;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowId};

use xenrust_cpu::{CpuContext, StepOutcome, run_until, step_instruction, xenrust_exec_fallback};
use xenrust_gpu::{SurfacePresenter, WgpuBackend};
use xenrust_iso::Xdvdfs;
use xenrust_kernel::{
    AvatarProfile, KinectMotorCmd, KinectPreview, KinectUiMode, PresentedFrame,
    RuntimeInterpreterHooks, XboxLanguage, XenRuntime, init_thread_context, nui_hook,
    xenrust_call_hook, xenrust_call_import, xenrust_call_indirect, xenrust_call_interpreted,
    xenrust_longjmp, xenrust_mmio_read32, xenrust_mmio_write32, xenrust_resolve_tail,
    xenrust_timebase,
};
use xenrust_ppc::{BinaryAnalysis, analyze_binary, decode, locate_nui_functions};
use xenrust_recomp::{RecompileOptions, compile_to_object_file, import_library_id};
use xenrust_xex::XexImage;

/// Ensures the linker retains every C-ABI runtime symbol referenced by a statically linked `.obj`.
#[inline(never)]
fn anchor_runtime_symbols() {
    let syms: [*const (); 10] = [
        xenrust_resolve_tail as *const (),
        xenrust_exec_fallback as *const (),
        xenrust_call_import as *const (),
        xenrust_call_indirect as *const (),
        xenrust_call_hook as *const (),
        xenrust_call_interpreted as *const (),
        xenrust_longjmp as *const (),
        xenrust_mmio_read32 as *const (),
        xenrust_mmio_write32 as *const (),
        xenrust_timebase as *const (),
    ];
    let _ = std::hint::black_box(syms);
}

#[cfg(windows)]
static GUEST_MEM_BASE_DIAG: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static HOST_RIP_TABLE: std::sync::OnceLock<Vec<(usize, u32)>> = std::sync::OnceLock::new();

#[cfg(windows)]
unsafe extern "system" fn guest_fault_veh(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_CONTINUE_SEARCH;
    if !info.is_null() {
        let rec = unsafe { &*(*info).ExceptionRecord };
        if rec.ExceptionCode as u32 == 0xC000_0005 && rec.NumberParameters >= 2 {
            let is_write = rec.ExceptionInformation[0];
            let fault_addr = rec.ExceptionInformation[1];
            let rip = rec.ExceptionAddress as usize;
            let fn_desc = HOST_RIP_TABLE
                .get()
                .and_then(|t| {
                    let idx = t.partition_point(|&(addr, _)| addr <= rip);
                    idx.checked_sub(1).map(|i| {
                        let (base_rip, gaddr) = t[i];
                        format!("sub_{gaddr:08X}+0x{:X}", rip.saturating_sub(base_rip))
                    })
                })
                .unwrap_or_else(|| "unknown".into());
            let base = GUEST_MEM_BASE_DIAG.load(Ordering::Relaxed);
            let tname = std::thread::current()
                .name()
                .unwrap_or("unnamed")
                .to_string();
            if base != 0 && fault_addr >= base && fault_addr < base.saturating_add(0x1_0000_0000) {
                let guest_va = (fault_addr - base) as u32;
                eprintln!(
                    "[GUEST FAULT] thread={tname} 0xC0000005 {} guest_va=0x{guest_va:08X} in {fn_desc} (host_rip=0x{rip:X})",
                    if is_write != 0 { "WRITE" } else { "READ" },
                );
                let cptr = xenrust_kernel::current_guest_ctx();
                if !cptr.is_null() {
                    let c = unsafe { &*cptr };
                    eprintln!(
                        "  LR=0x{:08X} CTR=0x{:08X} SP=0x{:08X} r3=0x{:X} r4=0x{:X} r5=0x{:X} r6=0x{:X} r7=0x{:X} r8=0x{:X} r9=0x{:X} r10=0x{:X} r11=0x{:X} r28=0x{:X} r29=0x{:X} r30=0x{:X} r31=0x{:X}",
                        c.lr as u32,
                        c.ctr as u32,
                        c.r[1] as u32,
                        c.r[3],
                        c.r[4],
                        c.r[5],
                        c.r[6],
                        c.r[7],
                        c.r[8],
                        c.r[9],
                        c.r[10],
                        c.r[11],
                        c.r[28],
                        c.r[29],
                        c.r[30],
                        c.r[31]
                    );
                    // Guest back chain: [sp] = caller's sp, saved LR at caller sp - 8.
                    let rd = |a: u32| {
                        // SAFETY: only called on stack addresses inside the 4 GiB reservation,
                        // between this frame's sp and 1 MiB above it (committed guest stack).
                        u32::from_be_bytes(unsafe {
                            *(base as *const [u8; 4]).byte_add(a as usize)
                        })
                    };
                    let (mut sp, mut chain) = (c.r[1] as u32, String::new());
                    for _ in 0..24 {
                        let next = rd(sp);
                        if next <= sp || next.wrapping_sub(sp) > 0x10_0000 || next >= 0x8000_0000 {
                            break;
                        }
                        chain += &format!(" 0x{:08X}", rd(next - 8));
                        sp = next;
                    }
                    eprintln!("  guest back chain:{chain}");
                    // XENRUST_FAULT_DUMP=ADDR:LEN,...: guest words to look at when it fails.
                    for spec in std::env::var("XENRUST_FAULT_DUMP")
                        .unwrap_or_default()
                        .split(',')
                    {
                        let Some((a, n)) = spec.split_once(':') else {
                            continue;
                        };
                        let hex = |v: &str| u32::from_str_radix(v.trim_start_matches("0x"), 16);
                        // A register (`r28:10`) dumps from where it points.
                        let a = match a.strip_prefix('r').map(str::parse::<usize>) {
                            Some(Ok(r)) if r < 32 => Ok(c.r[r] as u32),
                            _ => hex(a),
                        };
                        let (Ok(a), Ok(n)) = (a, hex(n)) else {
                            continue;
                        };
                        let words: Vec<String> = (0..n / 4)
                            .map(|i| format!("{:08X}", rd(a + i * 4)))
                            .collect();
                        eprintln!("  0x{a:08X}: {}", words.join(" "));
                    }
                }
            } else {
                eprintln!(
                    "[HOST FAULT] thread={tname} 0xC0000005 {} host_addr=0x{fault_addr:X} in {fn_desc} (host_rip=0x{rip:X})",
                    if is_write != 0 { "WRITE" } else { "READ" },
                );
            }
        }
    }
    EXCEPTION_CONTINUE_SEARCH
}

#[cfg(windows)]
fn install_fault_diagnostics(mem_base: *mut u8) {
    GUEST_MEM_BASE_DIAG.store(mem_base as usize, Ordering::Relaxed);
    #[cfg(xenrust_linked_game)]
    {
        // SAFETY: `XENRUST_FUNC_TABLE` is emitted statically by `xenrust-recomp`.
        unsafe {
            let count = std::ptr::read_volatile(std::ptr::addr_of!(XENRUST_FUNC_COUNT)) as usize;
            let ptr = std::ptr::addr_of!(XENRUST_FUNC_TABLE);
            let slice = std::slice::from_raw_parts(ptr, count);
            let mut by_rip: Vec<(usize, u32)> = slice
                .iter()
                .flat_map(|e| {
                    [
                        (e.host_fn as usize, e.guest_addr),
                        (e.tail_fn, e.guest_addr),
                    ]
                })
                .filter(|&(rip, _)| rip != 0)
                .collect();
            by_rip.sort_unstable_by_key(|&(rip, _)| rip);
            let _ = HOST_RIP_TABLE.set(by_rip);
        }
    }
    // SAFETY: `guest_fault_veh` only reads exception records and prints diagnostics.
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(
            1,
            Some(guest_fault_veh),
        );
    }
}

#[cfg(xenrust_linked_game)]
unsafe extern "C" {
    static XENRUST_FUNC_TABLE: xenrust_kernel::FuncTableEntry;
    static XENRUST_FUNC_COUNT: u64;
    static XENRUST_ENTRY_POINT: u32;
}

#[cfg(xenrust_linked_game)]
fn register_linked_game_table(rt: &XenRuntime) -> (usize, u32) {
    // SAFETY: Emitted by `xenrust-recomp` with exact `XENRUST_FUNC_COUNT` entries.
    unsafe {
        let count = std::ptr::read_volatile(std::ptr::addr_of!(XENRUST_FUNC_COUNT)) as usize;
        let entry = std::ptr::read_volatile(std::ptr::addr_of!(XENRUST_ENTRY_POINT));
        let ptr = std::ptr::addr_of!(XENRUST_FUNC_TABLE);
        let slice = std::slice::from_raw_parts(ptr, count);
        rt.register_function_table(slice);
        sampler::start(slice.iter().map(|e| (e.guest_addr, e.host_fn as usize)));
        (count, entry)
    }
}

fn load_xex_from_arg(
    path: &Path,
) -> Result<(XexImage, Option<PathBuf>), Box<dyn std::error::Error>> {
    if path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("iso"))
    {
        let mut iso = Xdvdfs::open_file(path)?;
        let bytes = iso.read_file("default.xex")?;
        let xex = XexImage::load(&bytes)?;
        Ok((xex, Some(path.to_path_buf())))
    } else {
        let xex = XexImage::load_file(path)?;
        // Auto-detect companion ISO in standard layout (`../iso/*.iso`).
        let iso_guess = path
            .parent()
            .and_then(Path::parent)
            .and_then(Path::parent)
            .and_then(|p| std::fs::read_dir(p.join("iso")).ok())
            .and_then(|dir| {
                dir.flatten()
                    .map(|e| e.path())
                    .find(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("iso")))
            });
        Ok((xex, iso_guess))
    }
}

/// Mounts what the game reads its files from: its `.iso`, or without one the folder of an unpacked
/// `default.xex` (an extracted disc or XBLA package).
fn mount_game(
    rt: &mut XenRuntime,
    path: &Path,
    iso: Option<&Path>,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(iso) = iso {
        rt.vfs.mount_iso(iso)?;
        println!("Mounted ISO VFS: {}", iso.display());
    } else if let Some(dir) = path.parent().filter(|d| d.join("default.xex").is_file()) {
        rt.vfs.mount_host_dir(dir.to_path_buf());
        println!("Mounted game folder VFS: {}", dir.display());
    }
    Ok(())
}

/// What differs between the games XenRust runs (ADR-039): file names, where the game is, and
/// the XDK NUI functions the recompiler replaces with `crates/kinect` (ADR-016).
struct Title {
    id: u32,
    /// Shown in the launcher.
    name: &'static str,
    /// `generated/<stem>.obj` and `generated/<stem>_native.exe`.
    stem: &'static str,
    entry: u32,
    /// The game a linked executable of this title runs when given none.
    default_path: &'static str,
    nui_hooks: &'static [(u32, u32)],
}

const TITLES: &[Title] = &[
    Title {
        id: 0x5553_08CD,
        name: "Just Dance 2015",
        stem: "jd2015",
        entry: 0x82B7_B178,
        default_path: "../Native-port/Just Dance 2015/out/extracted/default.xex",
        // Read off the game's KinectAdapter_x360 setup (0x82CD5DC8) and frame update
        // (0x82CD5B90). The real NuiInitialize fails without a Kinect, so the adapter never
        // starts; these hooks feed it from crates/kinect instead (ADR-007).
        nui_hooks: &[
            (0x82AE_1EA0, nui_hook::NUI_INITIALIZE),
            (0x82AE_2F18, nui_hook::SET_FRAME_END_EVENT),
            (0x82AE_4820, nui_hook::SKELETON_TRACKING_ENABLE),
            // Only called by the library's own NuiShutdown (0x82ADFA40), which ignores its result.
            (0x82AE_4048, nui_hook::SKELETON_TRACKING_DISABLE),
            (0x82AE_3C00, nui_hook::IMAGE_STREAM_OPEN),
            (0x82AE_2FC0, nui_hook::IMAGE_STREAM_GET_NEXT_FRAME),
            (0x82AE_49C0, nui_hook::SKELETON_GET_NEXT_FRAME),
        ],
    },
    Title {
        id: 0x4D53_08C9,
        name: "Kinect Sports",
        stem: "kinect_sports",
        entry: 0x82A7_8010,
        default_path: "../Native-port/Kinect Sports Temp 1/iso/Kinect Sports (World) (En,Ja,Fr,De,Es,It,Nl,Pt,Zh,Ko,Pl,Ru) (Rev 1).iso",
        // The same library functions as JD2015's (`matchfn`, similarity 1.00), called from the
        // game's Kinect setup (0x82F8EB80) and thread (0x82F8DF70). This older library has no
        // NuiSetFrameEndEvent: the thread waits on the event it passes to TrackingEnable.
        nui_hooks: &[
            (0x82A0_89B0, nui_hook::NUI_INITIALIZE),
            (0x82A0_B310, nui_hook::SKELETON_TRACKING_ENABLE),
            (0x82A0_AB28, nui_hook::SKELETON_TRACKING_DISABLE),
            (0x82A0_A6E0, nui_hook::IMAGE_STREAM_OPEN),
            (0x82A0_9AA0, nui_hook::IMAGE_STREAM_GET_NEXT_FRAME),
            (0x82A0_B4B0, nui_hook::SKELETON_GET_NEXT_FRAME),
        ],
    },
];

fn title(id: u32) -> Option<&'static Title> {
    TITLES.iter().find(|t| t.id == id)
}

/// The name of a title's files in `generated/`: its title ID when it has no entry in `TITLES`.
fn stem(id: u32) -> String {
    title(id).map_or(format!("{id:08X}"), |t| t.stem.to_string())
}

/// The title this executable's linked game is, if there is one and `TITLES` has it.
fn linked_title() -> Option<&'static Title> {
    #[cfg(xenrust_linked_game)]
    // SAFETY: emitted by `xenrust-recomp` into the linked object.
    let entry = Some(unsafe { std::ptr::read_volatile(std::ptr::addr_of!(XENRUST_ENTRY_POINT)) });
    #[cfg(not(xenrust_linked_game))]
    let entry = None;
    TITLES.iter().find(|t| Some(t.entry) == entry)
}

fn default_game_path() -> PathBuf {
    if let Ok(p) = std::env::var("XENRUST_XEX") {
        return PathBuf::from(p);
    }
    let rel = linked_title().unwrap_or(&TITLES[0]).default_path;
    let direct = PathBuf::from(rel);
    if direct.exists() {
        return direct;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for base in [dir, dir.parent().unwrap_or(dir)] {
            let cand = base.join(rel);
            if cand.exists() {
                return cand;
            }
        }
    }
    let from_src = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel);
    if from_src.exists() {
        return from_src;
    }
    direct
}

/// Locates the ONNX pose `models/` directory regardless of the working directory (whether
/// launched from the repo root, double-clicked inside `generated/`, or copied next to `models/`).
fn find_models_dir() -> PathBuf {
    let has_models = |d: &Path| d.join("pose_detector.onnx").is_file();
    let cwd = PathBuf::from("models");
    if has_models(&cwd) {
        return cwd;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for cand in [dir.join("models"), dir.join("..").join("models")] {
            if has_models(&cand) {
                return cand;
            }
        }
    }
    let from_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    if has_models(&from_src) {
        return from_src;
    }
    cwd
}

/// The folder with the pose models: `--models <folder>`, or [`find_models_dir`].
fn models_dir_from(args: &[String]) -> PathBuf {
    args.windows(2)
        .find(|w| w[0] == "--models")
        .map(|w| PathBuf::from(&w[1]))
        .unwrap_or_else(find_models_dir)
}

/// Executes one manual tilt move (`Some(delta)` degrees, or `None` to level to 0°).
fn apply_manual_tilt(
    k: &xenrust_kinect::kinect360::Kinect360,
    step: Option<i32>,
    last: &mut Option<(i32, Instant)>,
) -> (Option<f32>, String) {
    let now = match *last {
        Some((t, at)) if at.elapsed() < Duration::from_secs(2) => t,
        _ => k.motor_state().map_or(0, |m| m.tilt_deg.round() as i32),
    };
    let max = xenrust_kinect::kinect360::TILT_MAX;
    let target = step.map_or(0, |s| (now + s).clamp(-max, max));
    match k.set_tilt(target) {
        Ok(()) => {
            println!(
                "[kinect] tilt {target} degrees (PageUp/PageDown in the game window, Home levels)"
            );
            *last = Some((target, Instant::now()));
            (Some(target as f32), format!("TILT SET TO {target:+} DEG"))
        }
        Err(e) => {
            println!("[kinect] tilt: {e}");
            (None, format!("TILT ERROR: {e}"))
        }
    }
}

/// Manual Kinect tilt from the game window: PageUp / PageDown move it 2 degrees, Home levels it.
/// `held` is each key's state last frame; `last` the tilt last asked for (the motor reads its
/// angle late while it moves).
fn manual_tilt(
    kinect: &xenrust_kinect::Kinect,
    held: &mut [bool; 3],
    last: &mut Option<(i32, Instant)>,
    suppress_hotkeys: bool,
) -> Option<(Option<f32>, String)> {
    use xenrust_input::keys::{HOME, PAGE_DOWN, PAGE_UP};
    let k = kinect.sensor()?;
    let mut updated = None;
    for (i, (key, step)) in [(PAGE_UP, Some(2)), (PAGE_DOWN, Some(-2)), (HOME, None)]
        .into_iter()
        .enumerate()
    {
        let down = !suppress_hotkeys && xenrust_input::game_key_down(key);
        if down && !held[i] {
            updated = Some(apply_manual_tilt(k, step, last));
        }
        held[i] = down;
    }
    updated
}

/// One step of the Kinect tuner: tilts the Kinect toward the player (the motor is slow: one move,
/// then the caller waits), waits for the player until `give_up`, then levels it. Returns
/// `(Some(moves made) while continuing, human-readable status)`.
fn tune_step(
    kinect: &xenrust_kinect::Kinect,
    skel: &xenrust_kinect::frame::SkeletonFrame,
    moves: u32,
    give_up: Instant,
) -> (Option<u32>, String) {
    use xenrust_kinect::kinect360::Led;
    let Some(k) = kinect.sensor() else {
        let msg = "WEBCAM HAS NO MOTOR; RUN WITH --KINECT".to_string();
        println!("[kinect] Kinect tuner: {msg}");
        return (None, msg);
    };
    let done = |msg: String| {
        println!("[kinect] Kinect tuner: {msg}");
        let _ = k.set_led(Led::Green);
        (None, msg)
    };
    let now = match k.motor_state() {
        Ok(m) => m.tilt_deg,
        Err(e) => return done(e.to_string()),
    };
    let Some(target) = xenrust_kinect::centring_tilt(skel, now) else {
        if Instant::now() < give_up {
            return (
                Some(moves),
                "WAITING FOR PLAYER (STAND 2-3M IN FRONT OF KINECT)".into(),
            );
        }
        let _ = k.set_tilt(0);
        return done("NOBODY STEPPED IN FRONT; LEVELLED THE KINECT".into());
    };
    if (target as f32 - now).abs() < 2.0 || moves >= 4 {
        return done(format!("{now:.0} DEGREES FRAMES THE PLAYER"));
    }
    let msg = format!("TILTING {now:+.0} -> {target:+} DEGREES...");
    println!("[kinect] Kinect tuner: {msg}");
    if let Err(e) = k.set_tilt(target) {
        return done(e.to_string());
    }
    (Some(moves + 1), msg)
}

fn maybe_start_webcam(rt: &Arc<XenRuntime>, enable_webcam: bool, camera_index: u32) {
    if let Some(fake) = std::env::var_os("XENRUST_FAKE_PLAYER") {
        let hand = fake == "hand";
        let fake = fake.to_string_lossy().into_owned();
        // `@file` drives a run by hand: the file's text (`x/y/z` or `down`) is the next place
        // each time it changes.
        let live = fake.strip_prefix('@').map(String::from);
        let mut steps = if live.is_some() {
            "0:down".into()
        } else {
            fake
        };
        let mut script = xenrust_kinect::HandScript::parse(&steps);
        println!(
            "Fake Kinect player standing 2.5 m away{} (XENRUST_FAKE_PLAYER)",
            match &script {
                Some(_) => ", hand following the script",
                None if hand => ", right hand up",
                None => "",
            }
        );
        let rt = Arc::clone(rt);
        let rt_start = std::time::Instant::now();
        // A test picture for the colour stream: red across, green down, and the player on it.
        let (w, h) = (xenrust_kinect::pose::WIDTH, xenrust_kinect::pose::HEIGHT);
        let pixel = |i| [(i % w * 255 / w) as u8, (i / w * 255 / h) as u8, 96];
        let background: Vec<u8> = (0..w * h).flat_map(pixel).collect();
        std::thread::spawn(move || {
            let mut status = "SIMULATED PLAYER - NO KINECT MOTOR".to_string();
            rt.update_kinect_telemetry(false, None, status.clone(), false, 128);
            loop {
                let t = rt_start.elapsed().as_secs_f32();
                let turns = t * std::f32::consts::TAU;
                if let Some(place) = live.as_ref().and_then(|f| std::fs::read_to_string(f).ok())
                    && !steps.ends_with(&format!(":{}", place.trim()))
                {
                    let next = format!("{steps},{t}:{}", place.trim());
                    if let Some(parsed) = xenrust_kinect::HandScript::parse(&next) {
                        (steps, script) = (next, Some(parsed));
                    }
                }
                if rt.take_kinect_tune_request() || !rt.take_kinect_motor_cmds().is_empty() {
                    status = "SIMULATED PLAYER - NO REAL KINECT MOTOR".into();
                    rt.update_kinect_telemetry(false, None, status.clone(), false, 128);
                }
                let frame = if let Some(script) = &script {
                    script.player(t)
                } else if hand {
                    xenrust_kinect::hand_up_player(turns / 8.0)
                } else {
                    xenrust_kinect::standing_player(turns)
                };
                let mut picture = background.clone();
                xenrust_kinect::depth::draw_players(&mut picture, &frame, w);
                rt.set_nui_color(picture);
                rt.update_skeleton(frame);
                std::thread::sleep(Duration::from_millis(33));
            }
        });
        return;
    }
    if !enable_webcam {
        return;
    }
    let models_dir = models_dir_from(&std::env::args().collect::<Vec<_>>());
    let rt_cam = Arc::clone(rt);
    let opened = if std::env::args().any(|a| a == "--kinect") {
        xenrust_kinect::Kinect::open_sensor(&models_dir).or_else(|e| {
            eprintln!("Kinect for Xbox 360 unavailable ({e}); using the webcam");
            xenrust_kinect::Kinect::open(camera_index, &models_dir)
        })
    } else {
        xenrust_kinect::Kinect::open(camera_index, &models_dir)
    };
    match opened {
        Ok(mut kinect) => {
            let motor_err = kinect
                .sensor()
                .and_then(|k| k.motor_error().map(str::to_string));
            let has_motor = kinect.sensor().is_some() && motor_err.is_none();
            if kinect.sensor().is_some() {
                println!("Kinect for Xbox 360 active over WinUSB, measured depth (ADR-032)");
                if let Some(err) = &motor_err {
                    eprintln!("[kinect] motor unavailable ({err})");
                }
            } else {
                println!("Native webcam Kinect active (ADR-003/ADR-007)");
            }
            std::thread::spawn(move || {
                use xenrust_kinect::kinect360::Led;
                let (mut since, mut frames) = (Instant::now(), 0u32);
                let mut lat_ms: Vec<f32> = Vec::with_capacity(64);
                // Kinect tuner in progress: moves made, next check (the motor settling), and
                // until when it waits for someone to step in front.
                let mut tune: Option<(u32, Instant, Instant)> = None;
                let (mut keys_held, mut last_tilt) = ([false; 3], None);
                let mut cached_tilt: Option<f32> = None;
                let mut last_tilt_poll = Instant::now() - Duration::from_secs(5);
                let mut tuner_status = if has_motor {
                    "KINECT 360 READY".to_string()
                } else if let Some(err) = &motor_err {
                    format!("MOTOR UNAVAILABLE: {err}")
                } else {
                    "WEBCAM ACTIVE (NO TILT MOTOR)".to_string()
                };
                loop {
                    match kinect.next_frame() {
                        Ok(frame) => {
                            let ui_open = rt_cam.is_ui_active();
                            if let Some((deg, msg)) =
                                manual_tilt(&kinect, &mut keys_held, &mut last_tilt, ui_open)
                            {
                                if deg.is_some() {
                                    cached_tilt = deg;
                                }
                                tuner_status = msg;
                            }
                            let mut start_tune = rt_cam.take_kinect_tune_request();
                            for cmd in rt_cam.take_kinect_motor_cmds() {
                                match cmd {
                                    KinectMotorCmd::TiltStep(delta) => {
                                        if tune.take().is_some()
                                            && let Some(k) = kinect.sensor()
                                        {
                                            let _ = k.set_led(Led::Green);
                                        }
                                        if let Some(k) = kinect.sensor() {
                                            let (deg, msg) =
                                                apply_manual_tilt(k, Some(delta), &mut last_tilt);
                                            if deg.is_some() {
                                                cached_tilt = deg;
                                            }
                                            tuner_status = msg;
                                        } else {
                                            tuner_status =
                                                "MOTOR CONTROL NEEDS A REAL KINECT 360 (--KINECT)"
                                                    .into();
                                        }
                                    }
                                    KinectMotorCmd::Level => {
                                        if tune.take().is_some()
                                            && let Some(k) = kinect.sensor()
                                        {
                                            let _ = k.set_led(Led::Green);
                                        }
                                        if let Some(k) = kinect.sensor() {
                                            let (deg, msg) =
                                                apply_manual_tilt(k, None, &mut last_tilt);
                                            if deg.is_some() {
                                                cached_tilt = deg;
                                            }
                                            tuner_status = msg;
                                        } else {
                                            tuner_status =
                                                "MOTOR CONTROL NEEDS A REAL KINECT 360 (--KINECT)"
                                                    .into();
                                        }
                                    }
                                    KinectMotorCmd::AutoTune => start_tune = true,
                                    KinectMotorCmd::CancelAutoTune => {
                                        if tune.take().is_some() {
                                            if let Some(k) = kinect.sensor() {
                                                let _ = k.set_led(Led::Green);
                                            }
                                            tuner_status = "AUTO TILT STOPPED".into();
                                        }
                                    }
                                }
                            }
                            if start_tune {
                                if let Some(k) = kinect.sensor() {
                                    println!(
                                        "[kinect] Kinect tuner: stand 2-3 m in front of the Kinect; it tilts to frame you"
                                    );
                                    let _ = k.set_led(Led::Yellow);
                                    let now = Instant::now();
                                    tune = Some((0, now, now + Duration::from_secs(15)));
                                    tuner_status =
                                        "STAND 2-3M IN FRONT OF KINECT; AUTO-TILTING...".into();
                                } else {
                                    tuner_status = "WEBCAM HAS NO MOTOR; RUN WITH --KINECT".into();
                                    println!("[kinect] Kinect tuner: {tuner_status}");
                                }
                            }
                            if let Some((moves, at, give_up)) = tune
                                && Instant::now() >= at
                            {
                                let (next_moves, msg) =
                                    tune_step(&kinect, &frame.skeletons, moves, give_up);
                                tuner_status = msg;
                                tune = next_moves.map(|m| {
                                    let wait = if m > moves { 1500 } else { 500 };
                                    (m, Instant::now() + Duration::from_millis(wait), give_up)
                                });
                                last_tilt_poll = Instant::now() - Duration::from_secs(5);
                            }
                            if let Some(k) = kinect.sensor()
                                && (cached_tilt.is_none()
                                    || last_tilt_poll.elapsed() >= Duration::from_millis(500))
                            {
                                if let Ok(m) = k.motor_state() {
                                    cached_tilt = Some(m.tilt_deg);
                                }
                                last_tilt_poll = Instant::now();
                            }
                            // Mean brightness (strided sample for negligible CPU cost).
                            let (mut lsum, mut lcnt) = (0u64, 0u64);
                            for &v in frame.rgb.iter().step_by(16) {
                                lsum += u64::from(v);
                                lcnt += 1;
                            }
                            let light = (lsum / lcnt.max(1)).min(255) as u8;
                            if ui_open {
                                rt_cam.update_kinect_preview(KinectPreview {
                                    rgb: frame.rgb.clone(),
                                    width: xenrust_kinect::pose::WIDTH,
                                    height: xenrust_kinect::pose::HEIGHT,
                                    has_motor,
                                    tilt_deg: cached_tilt,
                                    tuner_status: tuner_status.clone(),
                                    tuner_running: tune.is_some(),
                                    brightness: light,
                                });
                            } else {
                                rt_cam.update_kinect_telemetry(
                                    has_motor,
                                    cached_tilt,
                                    tuner_status.clone(),
                                    tune.is_some(),
                                    light,
                                );
                            }
                            frames += 1;
                            lat_ms.push(frame.latency.as_secs_f32() * 1000.0);
                            if since.elapsed() >= Duration::from_secs(2) {
                                let fps = frames as f32 / since.elapsed().as_secs_f32();
                                lat_ms.sort_by(f32::total_cmp);
                                let med_lat = lat_ms.get(lat_ms.len() / 2).copied().unwrap_or(0.0);
                                let seen = xenrust_kinect::describe(&frame.skeletons);
                                let dark = if light < 30 {
                                    " (too dark: open the lens cover or turn on a light)"
                                } else {
                                    ""
                                };
                                println!(
                                    "[kinect] {fps:.0} fps, latency {med_lat:.0} ms, brightness {light}/255{dark}, {seen}"
                                );
                                (since, frames) = (Instant::now(), 0);
                                lat_ms.clear();
                            }
                            rt_cam.set_nui_color(frame.rgb);
                            rt_cam.update_kinect_at(frame.skeletons, frame.depth, frame.arrived);
                        }
                        Err(e) => {
                            eprintln!("[kinect] {e}");
                            std::thread::sleep(Duration::from_millis(500));
                        }
                    }
                }
            });
        }
        Err(e) => {
            eprintln!("Webcam Kinect unavailable ({e}); continuing with empty skeleton frames");
            rt_cam.update_kinect_telemetry(false, None, format!("KINECT ERROR: {e}"), false, 0);
            std::thread::spawn(move || {
                wait_until_plugged_in(|| {
                    std::thread::sleep(Duration::from_secs(2));
                    let cameras = xenrust_kinect::camera::list_webcams();
                    cameras.iter().any(|c| c.index == camera_index)
                });
                maybe_start_webcam(&rt_cam, true, camera_index);
            });
        }
    }
}

/// Waits for a webcam to come, by a look now and then whether it is `there`. One that is there
/// from the start did not open: it is in use or broken, and has to go and come back.
fn wait_until_plugged_in(mut there: impl FnMut() -> bool) {
    while there() {}
    while !there() {}
    there(); // the host lists it before it is ready
}

fn cmd_analyze(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let (xex, iso_path) = load_xex_from_arg(path)?;
    let exec = xex.header.execution_info;
    println!("=== XenRust Static Analysis ===");
    println!("Input:        {}", path.display());
    if let Some(iso) = &iso_path {
        println!("ISO mounted:  {}", iso.display());
    }
    if let Some(e) = exec {
        println!(
            "Title ID:     0x{:08X}  Media ID: 0x{:08X}",
            e.title_id, e.media_id
        );
    }
    println!(
        "PE Image:     {} bytes, base 0x{:08X}, entry 0x{:08X}",
        xex.pe_image.len(),
        xex.base_address(),
        xex.entry_point()
    );
    let analysis = analyze_binary(&xex);
    let nui = locate_nui_functions(&xex, &analysis);
    println!(
        "Functions:    {} total ({} .pdata, {} import thunks)",
        analysis.functions.len(),
        analysis.pdata_entries.len(),
        analysis.import_thunks.len(),
    );
    for (label, funcs) in &nui.string_xrefs {
        println!("NUI string {label:?}: {funcs:08X?}");
    }
    println!(
        "NUI camera callers {:08X?}, LDIDecompress callers {:08X?}",
        nui.camera_request_callers, nui.ldi_decompress_callers
    );
    for s in &nui.nui_message_sites {
        println!(
            "NUI msg 0x{:X} at 0x{:08X} in 0x{:08X}",
            s.msg_id, s.site_addr, s.func_start
        );
    }
    println!(
        "NUI/ST Hooks: submit={:?}, shutdown={:?}, consumers={:?}",
        nui.skeleton_frame_submit_funcs
            .iter()
            .map(|a| format!("0x{a:08X}"))
            .collect::<Vec<_>>(),
        nui.nui_shutdown_funcs
            .iter()
            .map(|a| format!("0x{a:08X}"))
            .collect::<Vec<_>>(),
        nui.skeleton_consumer_candidates
            .iter()
            .map(|a| format!("0x{a:08X}"))
            .collect::<Vec<_>>(),
    );
    // A new title's imports the kernel does not know yet: each one ends in `record_unhandled_import`.
    for lib in &xex.import_libraries {
        let handled: fn(u16) -> bool = match lib.name.to_ascii_lowercase().as_str() {
            "xboxkrnl.exe" => xenrust_kernel::xboxkrnl::is_handled_ordinal,
            "xam.xex" => xenrust_kernel::xam::is_handled_ordinal,
            _ => |_| false,
        };
        let missing: Vec<String> = lib
            .imports
            .iter()
            .filter(|i| !handled(i.ordinal))
            .map(|i| format!("0x{:04X}", i.ordinal))
            .collect();
        println!(
            "Imports {}: {} ({} not handled: {})",
            lib.name,
            lib.imports.len(),
            missing.len(),
            missing.join(" ")
        );
    }
    println!("Completed in {:.2}s", t0.elapsed().as_secs_f64());
    Ok(())
}

/// The NUI hooks of a game that is not in `TITLES`: each stored signature's best match.
fn find_nui_hooks(xex: &XexImage, analysis: &BinaryAnalysis) -> Vec<(u32, u32)> {
    use xenrust_ppc::{nui_signatures as sig, similar::best_matches};
    // The same function scores 1.00; the most alike other one in the known games, 0.66.
    const MIN_SIMILARITY: f32 = 0.8;
    let mut hooks = Vec::new();
    for (name, hook, signature) in [
        (
            "NuiInitialize",
            nui_hook::NUI_INITIALIZE,
            sig::NUI_INITIALIZE,
        ),
        (
            "NuiSetFrameEndEvent",
            nui_hook::SET_FRAME_END_EVENT,
            sig::NUI_SET_FRAME_END_EVENT,
        ),
        (
            "NuiSkeletonTrackingEnable",
            nui_hook::SKELETON_TRACKING_ENABLE,
            sig::NUI_SKELETON_TRACKING_ENABLE,
        ),
        (
            "NuiSkeletonTrackingDisable",
            nui_hook::SKELETON_TRACKING_DISABLE,
            sig::NUI_SKELETON_TRACKING_DISABLE,
        ),
        (
            "NuiImageStreamOpen",
            nui_hook::IMAGE_STREAM_OPEN,
            sig::NUI_IMAGE_STREAM_OPEN,
        ),
        (
            "NuiImageStreamGetNextFrame",
            nui_hook::IMAGE_STREAM_GET_NEXT_FRAME,
            sig::NUI_IMAGE_STREAM_GET_NEXT_FRAME,
        ),
        (
            "NuiSkeletonGetNextFrame",
            nui_hook::SKELETON_GET_NEXT_FRAME,
            sig::NUI_SKELETON_GET_NEXT_FRAME,
        ),
    ] {
        let signature = signature.iter().copied().collect();
        let Some(&(addr, score)) = best_matches(xex, analysis, &signature, 1).first() else {
            continue;
        };
        if score >= MIN_SIMILARITY {
            println!("{name}: 0x{addr:08X} (similarity {score:.2})");
            hooks.push((addr, hook));
        } else {
            println!("{name}: not found (best 0x{addr:08X}, similarity {score:.2})");
        }
    }
    for (name, hook) in [
        ("NuiInitialize", nui_hook::NUI_INITIALIZE),
        ("NuiSkeletonGetNextFrame", nui_hook::SKELETON_GET_NEXT_FRAME),
    ] {
        if !hooks.iter().any(|h| h.1 == hook) {
            eprintln!("WARNING: {name} not found: the Kinect may not work in this game");
        }
    }
    hooks
}

fn cmd_recompile(
    path: &Path,
    out_obj: Option<PathBuf>,
    fast: bool,
    max_funcs: Option<usize>,
    probes: std::collections::BTreeSet<u32>,
) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let (xex, _) = load_xex_from_arg(path)?;
    let analysis = analyze_binary(&xex);
    let nui = locate_nui_functions(&xex, &analysis);

    let mut hooks = BTreeMap::new();
    for &addr in &nui.nui_init_funcs {
        hooks.insert(addr, nui_hook::NUI_INITIALIZE);
    }
    for &addr in &nui.nui_shutdown_funcs {
        hooks.insert(addr, nui_hook::NUI_SHUTDOWN);
    }
    // The title's own XDK NUI entry points: from `TITLES`, else found by signature.
    let title_id = xex.header.execution_info.map_or(0, |e| e.title_id);
    let out_obj =
        out_obj.unwrap_or_else(|| PathBuf::from(format!("generated/{}.obj", stem(title_id))));
    let out_obj = out_obj.as_path();
    let title_hooks =
        title(title_id).map_or_else(|| find_nui_hooks(&xex, &analysis), |t| t.nui_hooks.to_vec());
    for (addr, hook) in title_hooks {
        if analysis.functions.contains_key(&addr) {
            hooks.insert(addr, hook);
        }
    }
    println!("NUI hooks: {hooks:08X?}");

    let opts = RecompileOptions {
        opt_level: if fast { "none" } else { "speed" },
        max_functions: max_funcs,
        hook_overrides: hooks,
        probes,
    };
    let report = compile_to_object_file(&xex, &analysis, out_obj, &opts)?;
    let native_pct =
        report.stats.native_insns as f64 / report.stats.total_insns.max(1) as f64 * 100.0;
    println!(
        "Compiled {} -> {} ({:.2} MiB) in {:.2}s",
        path.display(),
        out_obj.display(),
        report.object_bytes as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "Functions: {} ({} import thunks, {} NUI hooks), Insns: {} ({:.2}% native Cranelift IR, {} fallback)",
        report.functions_compiled,
        report.import_thunks_compiled,
        report.hooks_installed,
        report.stats.total_insns,
        native_pct,
        report.stats.fallback_insns,
    );
    Ok(())
}

/// Puts the `DirectML.dll` the pose models are built with (cargo leaves it beside `built`) beside
/// `out_exe`. Without it the game loads the one in Windows, on Windows 10 a version from 2020
/// that runs them much slower.
fn copy_directml(built: &Path, out_exe: &Path) -> std::io::Result<()> {
    let from = built.with_file_name("DirectML.dll");
    if !from.is_file() {
        return Ok(());
    }
    let to = out_exe.with_file_name("DirectML.dll");
    // Already there: the same folder, or another game's, which may be running and hold the file.
    let dll = std::fs::read(&from)?;
    if std::fs::read(&to).is_ok_and(|there| there == dll) {
        return Ok(());
    }
    std::fs::copy(&from, &to).map(|_| ())
}

/// Puts Microsoft's DirectX 12 shader compiler, from the newest Windows SDK in `kits_bin` that has
/// it, beside the game, where `wgpu` looks for it. Without it `wgpu` uses the old FXC, which takes
/// much longer. Returns whether the game has one.
fn copy_dxc(kits_bin: &Path, out_exe: &Path) -> bool {
    let newest = (std::fs::read_dir(kits_bin).into_iter().flatten().flatten())
        .map(|version| version.path().join("x64"))
        .filter(|dir| dir.join("dxcompiler.dll").is_file())
        .max();
    if let Some(sdk) = newest {
        // Compilers before 1.8.2502 need dxil.dll to sign the shaders. A copy fails while the game
        // runs, with the DLL of an earlier link in place.
        for dll in ["dxil.dll", "dxcompiler.dll"] {
            let _ = std::fs::copy(sdk.join(dll), out_exe.with_file_name(dll));
        }
    }
    out_exe.with_file_name("dxcompiler.dll").is_file()
}

fn cmd_link(obj_path: &Path, out_exe: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    if !obj_path.exists() {
        return Err(format!("object file not found: {}", obj_path.display()).into());
    }
    let abs_obj = std::fs::canonicalize(obj_path)?;
    let abs_str = abs_obj.to_string_lossy();
    let clean_obj = abs_str.strip_prefix(r"\\?\").unwrap_or(&abs_str);

    println!(
        "Linking native Windows x64 executable from {} -> {} ...",
        clean_obj,
        out_exe.display()
    );

    let status = Command::new("cargo")
        .args([
            "build",
            "--release",
            "-p",
            "xenrust-runner",
            "--target-dir",
            "target/linked",
        ])
        .env("XENRUST_LINK_OBJ", clean_obj)
        .status()?;

    if !status.success() {
        return Err(format!("cargo link failed with exit status {status}").into());
    }

    let built = PathBuf::from("target/linked/release/xenrust.exe");
    if let Some(parent) = out_exe.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::copy(&built, out_exe)?;
    // Symbols for crash reports and `XENRUST_SAMPLE_CPU`; the executable names `xenrust.pdb`.
    let _ = std::fs::copy(
        built.with_extension("pdb"),
        out_exe.with_file_name("xenrust.pdb"),
    );
    if let Err(e) = copy_directml(&built, out_exe) {
        // On stdout: the launcher's log cuts stderr short, which cargo fills.
        println!(
            "WARNING: could not copy DirectML.dll beside {} ({e}). Without it, Windows' own, \
             older one may run the pose models much slower.",
            out_exe.display()
        );
    }
    let kits = std::env::var_os("ProgramFiles(x86)").map_or_else(PathBuf::new, PathBuf::from);
    if !copy_dxc(&kits.join(r"Windows Kits\10\bin"), out_exe) {
        println!(
            "No dxcompiler.dll in the Windows SDK: on DirectX 12 the game will load its scenes \
             slowly. Install a newer Windows SDK or choose Vulkan."
        );
    }
    let size_mib = std::fs::metadata(out_exe)?.len() as f64 / (1024.0 * 1024.0);
    println!(
        "Linked native executable {} ({:.2} MiB) in {:.2}s",
        out_exe.display(),
        size_mib,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Renders a dark neon-cyan diagnostic standby frame + live Kinect skeleton overlay before
/// the first `PM4_XE_SWAP` arrives from the Xbox 360 title.
fn render_standby_frame(rt: &XenRuntime, width: u32, height: u32, tick: u64) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        let grad = ((y * 36) / h.max(1)) as u8;
        for x in 0..w {
            let off = (y * w + x) * 4;
            rgba[off] = 10 + (grad / 3);
            rgba[off + 1] = 14 + (grad / 2);
            rgba[off + 2] = 28 + grad;
            rgba[off + 3] = 255;
        }
    }
    // Animated progress scan bar showing live guest runtime activity.
    let bar_x = ((tick * 12) as usize) % w.max(1);
    let bar_y0 = h.saturating_sub(24);
    for y in bar_y0..h.saturating_sub(14) {
        for dx in 0..140usize {
            let x = (bar_x + dx) % w.max(1);
            let off = (y * w + x) * 4;
            rgba[off] = 0;
            rgba[off + 1] = 220;
            rgba[off + 2] = 255;
            rgba[off + 3] = 255;
        }
    }
    // Draw live tracked Kinect skeleton joints if the webcam is active.
    let skel_frame = rt.latest_skeleton();
    for skel in &skel_frame.skeletons {
        if skel.state == 0 {
            continue;
        }
        for joint in &skel.joints {
            if joint[2] <= 0.1 {
                continue;
            }
            let px = ((0.5 + (joint[0] / joint[2]) * 0.65) * w as f32) as isize;
            let py = ((0.5 - (joint[1] / joint[2]) * 0.65) * h as f32) as isize;
            for dy in -5..=5isize {
                for dx in -5..=5isize {
                    let x = px + dx;
                    let y = py + dy;
                    if x >= 0 && x < w as isize && y >= 0 && y < h as isize {
                        let off = ((y as usize) * w + (x as usize)) * 4;
                        rgba[off] = 0;
                        rgba[off + 1] = 255;
                        rgba[off + 2] = 190;
                        rgba[off + 3] = 255;
                    }
                }
            }
        }
    }
    rgba
}

struct WindowApp {
    title: String,
    rt: Arc<XenRuntime>,
    window: Option<Arc<Window>>,
    presenter: Option<SurfacePresenter>,
    tick: u64,
    last_presented_frame: Option<u64>,
    last_seen_swap: u64,
    /// Set when the game's main thread has ended: the window closes, as `run` without one does.
    done: Arc<AtomicBool>,
    /// `--timeout-secs`: when to close anyway.
    deadline: Option<Instant>,
    dump: Option<FrameDump>,
    needs_present: bool,
    last_standby: Instant,
    overlay: kinect_ui::KinectOverlayState,
    overlay_rgba: Vec<u8>,
    last_overlay_draw: Instant,
    last_ui_mode: KinectUiMode,
    window_size: (u32, u32),
    initial_size: (u32, u32),
    fullscreen: bool,
    cursor_phys: (f32, f32),
}

impl WindowApp {
    fn frame_dims(&self) -> (u32, u32) {
        self.rt
            .latest_frame()
            .map_or((1280, 720), |f| (f.width.max(1), f.height.max(1)))
    }

    fn cursor_in_frame(&self) -> (f32, f32) {
        let (fw, fh) = self.frame_dims();
        let (ww, wh) = (
            self.window_size.0.max(1) as f32,
            self.window_size.1.max(1) as f32,
        );
        (
            self.cursor_phys.0 * fw as f32 / ww,
            self.cursor_phys.1 * fh as f32 / wh,
        )
    }

    fn apply_overlay_action(&mut self, action: kinect_ui::OverlayAction) {
        match action {
            kinect_ui::OverlayAction::None => {}
            kinect_ui::OverlayAction::Close => {
                self.rt.close_kinect_ui();
                self.needs_present = true;
            }
            kinect_ui::OverlayAction::Motor(cmd) => {
                self.rt.push_kinect_motor_cmd(cmd);
                self.needs_present = true;
            }
        }
    }
}

impl ApplicationHandler for WindowApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let (iw, ih) = self.initial_size;
        let mut attrs = Window::default_attributes()
            .with_title(self.title.clone())
            .with_inner_size(LogicalSize::new(iw.max(640), ih.max(360)));
        if self.fullscreen {
            attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(None)));
        }
        // The executable's own icon (`build.rs` embeds it as resource 1).
        #[cfg(windows)]
        let attrs = {
            use winit::platform::windows::IconExtWindows;
            attrs.with_window_icon(winit::window::Icon::from_resource(1, None).ok())
        };
        let win = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let size = win.inner_size();
        self.window_size = (size.width.max(1), size.height.max(1));
        match SurfacePresenter::new(Arc::clone(&win), size.width, size.height) {
            Ok(p) => {
                println!(
                    "Windowed wgpu presenter active on GPU: {} ({:?})",
                    p.adapter_name,
                    p.present_mode()
                );
                self.presenter = Some(p);
                self.needs_present = true;
            }
            Err(e) => {
                eprintln!("Failed to initialize windowed wgpu presenter: {e}");
            }
        }
        self.window = Some(win);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                self.window_size = (new_size.width.max(1), new_size.height.max(1));
                if let Some(p) = &mut self.presenter {
                    p.resize(new_size.width, new_size.height);
                    self.needs_present = true;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_phys = (position.x as f32, position.y as f32);
                if self.rt.is_ui_active() {
                    self.overlay.hover = Some(self.cursor_in_frame());
                    self.needs_present = true;
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                let mode = self.rt.kinect_ui_mode();
                if mode != KinectUiMode::None {
                    self.overlay.sync_mode(mode);
                    let (fw, fh) = self.frame_dims();
                    let (fx, fy) = self.cursor_in_frame();
                    let action = self.overlay.handle_click(mode, fw, fh, fx, fy);
                    self.apply_overlay_action(action);
                    self.needs_present = true;
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                let mode = self.rt.kinect_ui_mode();
                if event.physical_key == PhysicalKey::Code(KeyCode::F1) {
                    if mode == KinectUiMode::None {
                        self.rt.open_kinect_ui(KinectUiMode::Guide);
                    } else {
                        self.rt.close_kinect_ui();
                    }
                    self.needs_present = true;
                    return;
                }
                if mode != KinectUiMode::None {
                    self.overlay.sync_mode(mode);
                    let action = match event.physical_key {
                        PhysicalKey::Code(KeyCode::Escape | KeyCode::Backspace) => {
                            kinect_ui::OverlayAction::Close
                        }
                        PhysicalKey::Code(KeyCode::Digit1) => {
                            self.overlay.select_tab(mode, kinect_ui::GuideTab::Guide);
                            kinect_ui::OverlayAction::None
                        }
                        PhysicalKey::Code(KeyCode::Digit2) => {
                            self.overlay.select_tab(mode, kinect_ui::GuideTab::Manual);
                            kinect_ui::OverlayAction::None
                        }
                        PhysicalKey::Code(KeyCode::Digit3) => {
                            self.overlay.select_tab(mode, kinect_ui::GuideTab::Auto);
                            kinect_ui::OverlayAction::None
                        }
                        PhysicalKey::Code(KeyCode::ArrowLeft) => {
                            self.overlay.select_tab(mode, self.overlay.tab.prev());
                            kinect_ui::OverlayAction::None
                        }
                        PhysicalKey::Code(KeyCode::ArrowRight) => {
                            self.overlay.select_tab(mode, self.overlay.tab.next());
                            kinect_ui::OverlayAction::None
                        }
                        PhysicalKey::Code(KeyCode::ArrowUp) => {
                            self.overlay.move_selection(mode, -1);
                            kinect_ui::OverlayAction::None
                        }
                        PhysicalKey::Code(KeyCode::ArrowDown) => {
                            self.overlay.move_selection(mode, 1);
                            kinect_ui::OverlayAction::None
                        }
                        PhysicalKey::Code(KeyCode::Enter | KeyCode::Space) => {
                            self.overlay.activate_selected(mode)
                        }
                        PhysicalKey::Code(KeyCode::PageUp) if mode == KinectUiMode::Guide => {
                            kinect_ui::OverlayAction::Motor(KinectMotorCmd::TiltStep(2))
                        }
                        PhysicalKey::Code(KeyCode::PageDown) if mode == KinectUiMode::Guide => {
                            kinect_ui::OverlayAction::Motor(KinectMotorCmd::TiltStep(-2))
                        }
                        PhysicalKey::Code(KeyCode::Home) if mode == KinectUiMode::Guide => {
                            kinect_ui::OverlayAction::Motor(KinectMotorCmd::Level)
                        }
                        _ => kinect_ui::OverlayAction::None,
                    };
                    self.apply_overlay_action(action);
                    self.needs_present = true;
                }
            }
            WindowEvent::RedrawRequested => {
                if let Some(p) = &mut self.presenter {
                    let mode = self.rt.kinect_ui_mode();
                    self.overlay.sync_mode(mode);
                    if mode != KinectUiMode::None {
                        let (w, h) = if let Some(frame) = self.rt.latest_frame() {
                            self.overlay_rgba.clear();
                            self.overlay_rgba.extend_from_slice(&frame.rgba);
                            self.last_presented_frame = Some(frame.frame_index);
                            (frame.width, frame.height)
                        } else {
                            self.tick = self.tick.wrapping_add(1);
                            self.overlay_rgba =
                                render_standby_frame(&self.rt, 1280, 720, self.tick);
                            (1280, 720)
                        };
                        self.overlay.tick = self.overlay.tick.wrapping_add(1);
                        let preview = self.rt.kinect_preview();
                        let skel = self.rt.latest_skeleton();
                        kinect_ui::render_overlay(
                            &mut self.overlay_rgba,
                            w,
                            h,
                            mode,
                            &self.overlay,
                            &preview,
                            &skel,
                        );
                        let _ = p.present_rgba(w, h, &self.overlay_rgba);
                        self.needs_present = false;
                    } else if let Some(frame) = self.rt.latest_frame() {
                        if self.needs_present
                            || self.last_presented_frame != Some(frame.frame_index)
                        {
                            let _ = p.present_rgba(frame.width, frame.height, &frame.rgba);
                            self.last_presented_frame = Some(frame.frame_index);
                            self.needs_present = false;
                        }
                    } else {
                        self.tick = self.tick.wrapping_add(1);
                        let standby = render_standby_frame(&self.rt, 640, 360, self.tick);
                        let _ = p.present_rgba(640, 360, &standby);
                        self.needs_present = false;
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.done.load(Ordering::Acquire) || self.deadline.is_some_and(|d| Instant::now() >= d) {
            event_loop.exit();
            return;
        }
        if let Some(dump) = &mut self.dump
            && let Err(e) = dump.save_if_due(&self.rt)
        {
            eprintln!("No more frames are saved: {e}");
            self.dump = None;
        }
        let mode = self.rt.kinect_ui_mode();
        if mode != self.last_ui_mode {
            self.last_ui_mode = mode;
            self.overlay.sync_mode(mode);
            // Capture already-held gamepad buttons on entry so the button that opened the UI
            // does not trigger an action inside it on the first poll.
            self.overlay.last_pad_buttons = xenrust_input::poll_xinput_buttons(0);
            self.needs_present = true;
        }
        if mode != KinectUiMode::None {
            use xenrust_input::buttons;
            let cur = xenrust_input::poll_xinput_buttons(0);
            let pressed = cur & !self.overlay.last_pad_buttons;
            self.overlay.last_pad_buttons = cur;
            if pressed != 0 {
                let mut action = kinect_ui::OverlayAction::None;
                if pressed & buttons::DPAD_UP != 0 {
                    self.overlay.move_selection(mode, -1);
                } else if pressed & buttons::DPAD_DOWN != 0 {
                    self.overlay.move_selection(mode, 1);
                } else if pressed & (buttons::DPAD_LEFT | buttons::LEFT_SHOULDER) != 0 {
                    self.overlay.select_tab(mode, self.overlay.tab.prev());
                } else if pressed & (buttons::DPAD_RIGHT | buttons::RIGHT_SHOULDER) != 0 {
                    self.overlay.select_tab(mode, self.overlay.tab.next());
                } else if pressed & buttons::A != 0 {
                    action = self.overlay.activate_selected(mode);
                } else if pressed & (buttons::B | buttons::BACK) != 0 {
                    action = kinect_ui::OverlayAction::Close;
                } else if pressed & buttons::X != 0 {
                    action = kinect_ui::OverlayAction::Motor(KinectMotorCmd::AutoTune);
                }
                self.apply_overlay_action(action);
                self.needs_present = true;
            }
        }
        let swaps = self.rt.swap_count();
        let has_new_frame = swaps != self.last_seen_swap;
        let standby_due = swaps == 0 && self.last_standby.elapsed() >= Duration::from_millis(33);
        let overlay_due = mode != KinectUiMode::None
            && self.last_overlay_draw.elapsed() >= Duration::from_millis(33);
        if has_new_frame || standby_due || overlay_due || self.needs_present {
            self.last_seen_swap = swaps;
            if standby_due {
                self.last_standby = Instant::now();
            }
            if overlay_due {
                self.last_overlay_draw = Instant::now();
                self.needs_present = true;
            }
            if let Some(w) = &self.window {
                w.request_redraw();
            }
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(
            Instant::now() + Duration::from_millis(4),
        ));
    }
}

fn print_runtime_summary(rt: &XenRuntime, elapsed: Duration) {
    let hist = rt.import_histogram();
    let threads = rt.spawned_threads();
    let files = rt.opened_files();
    let missing = rt.missing_targets();
    let logs = rt.debug_log_snapshot();
    let (packets, draws, swaps) = {
        let g = rt.gpu.lock().unwrap_or_else(|e| e.into_inner());
        (g.packets_processed, g.draws_processed, rt.swap_count())
    };
    println!(
        "=== Native Execution Summary ({:.2}s) ===",
        elapsed.as_secs_f64()
    );
    println!("Compiled funcs:  {}", rt.compiled_function_count());
    println!(
        "Kernel/XAM calls: {} total ({} distinct ordinals)",
        rt.import_call_count(),
        hist.len()
    );
    for ((lib_id, ord), count) in &hist {
        let lib = if *lib_id == 0 {
            "xboxkrnl.exe"
        } else {
            "xam.xex"
        };
        println!("  {lib} ordinal 0x{ord:04X} x {count}");
    }
    println!("Guest threads:   {} spawned", threads.len());
    for (tid, start, param) in threads.iter().take(20) {
        println!("  tid={tid} start=0x{start:08X} param=0x{param:08X}");
    }
    // What each thread asked for with KeSetBasePriorityThread / KeSetAffinityThread.
    for (tid, start, prio, aff) in rt.thread_priorities() {
        if prio != 0 || aff != 0x3F {
            println!(
                "  priority tid={tid} start=0x{start:08X} increment={prio} affinity=0x{aff:02X}"
            );
        }
    }
    for (addr, calls, first_ms, last_ms) in rt.probe_counts() {
        println!("Probe 0x{addr:08X}: {calls} calls, first at {first_ms} ms, last at {last_ms} ms");
    }
    let mut by_op: BTreeMap<String, u64> = BTreeMap::new();
    for (raw, n) in xenrust_cpu::fallback_hits() {
        *by_op
            .entry(format!("{:?}", decode(raw).opcode))
            .or_default() += n;
    }
    let mut by_op: Vec<_> = by_op.into_iter().collect();
    by_op.sort_by_key(|e| std::cmp::Reverse(e.1));
    for (op, n) in by_op.iter().take(25) {
        println!("Fallback {op}: {n}");
    }
    println!("XMA context kicks: {}", rt.audio.apu.kicks());
    println!("XMA PCM decoded: {} bytes", rt.audio.apu.decoded_bytes());
    let peaks: Vec<String> = rt
        .audio
        .mix_peaks()
        .iter()
        .map(|p| format!("{p:.2}"))
        .collect();
    println!("Game mix peak per second: {}", peaks.join(" "));
    println!(
        "Host audio gaps: {}",
        rt.audio
            .host_underruns
            .load(std::sync::atomic::Ordering::Relaxed)
    );
    println!("VFS file opens:  {} attempts", files.len());
    for (p, ok) in files.iter().take(30) {
        println!("  [{}] {p}", if *ok { "OK" } else { "MISS" });
    }
    println!("GPU PM4 packets: {packets}, draws: {draws}, frame swaps: {swaps}");
    println!("Draws by primitive type: {:?}", rt.prim_histogram());
    {
        let g = rt.gpu.lock().unwrap_or_else(|e| e.into_inner());
        // read != write means the ring is parked on an unmet WAIT_REG_MEM.
        println!("PM4 ring read/write: {} / {}", g.read_ptr, g.write_ptr);
        println!("Constant packets [opcode, first register] x count:");
        for (k, n) in &g.constant_packets {
            println!("  {:02X} {:04X} x {n}", k[0], k[1]);
        }
        println!("Draw targets [surface, color, depth, modecontrol] x count:");
        for (k, n) in &g.draw_targets {
            println!("  {:08X?} x {n}", k);
        }
        println!(
            "Resolves [surface, color, depth, copy_ctl, dest_info, dest_pitch, win_off, rect0, rect1] x count:"
        );
        for (k, n) in &g.resolve_states {
            println!("  {:08X?} x {n}", k);
        }
        if let Some(r) = &g.renderer {
            let s = &r.stats;
            println!(
                "Rendered: {} draws, {} resolves; skipped: {:?}",
                s.draws, s.resolves, s.skipped
            );
            println!(
                "  placeholder textures (format, dim): {:?}",
                s.fallback_textures
            );
            println!("  texture uploads by format: {:?}", s.uploads);
            println!(
                "  vertex bytes: {} MiB; memexport draws: {}; time: {:?}",
                s.vertex_bytes >> 20,
                s.memexport_draws,
                s.time
            );
            println!("  shaders, pipelines compiled: {:?}", r.cache_sizes());
            for ((prim, vs, ps, surface, mask), (n, most)) in &s.unsupported {
                println!(
                    "  unsupported prim {prim} vs {vs:016x} ps {ps:016x} surface {surface:08X} mask {mask:X}: {n} draws, up to {most} indices"
                );
            }
            if !s.snapshots.is_empty() {
                let dir = Path::new("generated/draws");
                let _ = std::fs::create_dir_all(dir);
                for (name, w, h, rgba) in &s.snapshots {
                    if let Some(img) = image::RgbaImage::from_raw(*w, *h, rgba.clone()) {
                        let _ = img.save(dir.join(format!("{name}.png")));
                    }
                }
                println!(
                    "  {} draw snapshots in {}",
                    s.snapshots.len(),
                    dir.display()
                );
            }
        }
    }
    if !missing.is_empty() {
        println!(
            "Unseeded indirect targets ({}): {:?}",
            missing.len(),
            missing
                .iter()
                .take(24)
                .map(|(a, n)| format!("0x{a:08X} x{n}"))
                .collect::<Vec<_>>()
        );
    }
    if !logs.is_empty() {
        println!("DbgPrint ({} messages):", logs.len());
        for line in logs.iter().take(20) {
            println!("  {line}");
        }
    }
}

/// Runs guest function `addr` in the reference interpreter and as linked native code from the
/// same start state, then compares r3 and a 4 KiB scratch area: finds recompiler bugs.
/// Arguments go to r3.. as hex; `@N` is a pointer to scratch + N. `N=W,W..` fills scratch + N with
/// words first (`@N` again a pointer), `vN=W,W,W,W` and `fN=1.5` set registers.
fn cmd_diffcall(addr: u32, args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    anchor_runtime_symbols();
    let (xex, _) = load_xex_from_arg(&default_game_path())?;
    let rt = XenRuntime::new()?;
    #[cfg(xenrust_linked_game)]
    register_linked_game_table(&rt);
    let rt = Arc::new(rt);
    let (thread, _) = rt.load_xex(&xex)?;
    let scratch = rt.memory.alloc_system(0x1000, 16)?;
    let value = |a: &str| match a.strip_prefix('@') {
        Some(off) => {
            u64::from(scratch) + u64::from_str_radix(off.trim_start_matches("0x"), 16).unwrap_or(0)
        }
        None => u64::from_str_radix(a.trim_start_matches("0x"), 16).unwrap_or(0),
    };
    let (set, regs): (Vec<&String>, Vec<&String>) = args.iter().partition(|a| a.contains('='));
    let regs: Vec<u64> = regs.iter().map(|a| value(a)).collect();
    let run = |native: bool| {
        let _ = rt.memory.write_bytes(scratch, &[0u8; 0x1000]);
        let mut ctx = CpuContext::new(rt.memory.base_ptr(), Arc::as_ptr(&rt).cast_mut().cast());
        init_thread_context(&mut ctx, &thread);
        for (i, &v) in regs.iter().enumerate() {
            ctx.r[3 + i] = v;
        }
        for (to, words) in set.iter().filter_map(|a| a.split_once('=')) {
            let n = |r: &str| r.parse::<usize>().ok();
            let words = words.split(',');
            if let Some(f) = to.strip_prefix('f').and_then(n).filter(|&n| n < 32) {
                ctx.f[f] = words.filter_map(|w| w.parse().ok()).next().unwrap_or(0.0);
            } else if let Some(v) = to.strip_prefix('v').and_then(n).filter(|&n| n < 128) {
                for (lane, w) in words.take(4).enumerate() {
                    ctx.vr[v][lane] = value(w) as u32;
                }
            } else {
                let at = scratch + u32::from_str_radix(to, 16).unwrap_or(0);
                for (i, w) in words.enumerate() {
                    rt.memory.write_be_u32(at + i as u32 * 4, value(w) as u32);
                }
            }
        }
        ctx.lr = 0xFFFF_FFF0;
        if native {
            rt.handle_indirect(&mut ctx, addr);
        } else {
            let mut hooks = RuntimeInterpreterHooks { runtime: &rt };
            let (_, steps) = run_until(
                &mut ctx,
                &rt.memory,
                &mut hooks,
                addr,
                0xFFFF_FFF0,
                50_000_000,
            );
            println!("interpreter: {steps} steps");
        }
        let mut mem = vec![0u8; 0x1000];
        for (i, b) in mem.iter_mut().enumerate() {
            *b = rt.memory.read_u8(scratch + i as u32);
        }
        (ctx.r[3], mem)
    };
    let (ri, mi) = run(false);
    let (rn, mn) = run(true);
    println!("r3 interpreter 0x{ri:X}, native 0x{rn:X}");
    for row in (0..mn.len()).step_by(0x20) {
        if mn[row..row + 0x20].iter().any(|&b| b != 0) {
            println!(
                "  native scratch+0x{row:03X}: {:02X?}",
                &mn[row..row + 0x20]
            );
        }
    }
    let diffs: Vec<usize> = (0..mi.len()).filter(|&i| mi[i] != mn[i]).collect();
    for &i in diffs.iter().take(32) {
        println!(
            "  scratch+0x{i:03X}: interpreter {:02X}, native {:02X}",
            mi[i], mn[i]
        );
    }
    println!(
        "{}",
        if ri == rn && diffs.is_empty() {
            "SAME"
        } else {
            "DIFFERENT"
        }
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_run(
    path: &Path,
    windowed: bool,
    enable_webcam: bool,
    camera_index: u32,
    trace: bool,
    timeout_secs: Option<u64>,
    dump_dir: Option<PathBuf>,
    shader_dir: Option<PathBuf>,
    dlc_dir: Option<PathBuf>,
    saves_dir: Option<PathBuf>,
    language: Option<XboxLanguage>,
    avatar_path: Option<PathBuf>,
    initial_size: (u32, u32),
    fullscreen: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    anchor_runtime_symbols();
    let (xex, iso_path) = load_xex_from_arg(path)?;

    let mut rt = XenRuntime::new()?;
    if let Some(lang) = language {
        rt.set_language(lang);
        println!(
            "Xbox 360 system language: {} (id={}, country={})",
            lang.code(),
            lang.xam_id(),
            lang.default_country()
        );
    }
    if let Some(av_path) = avatar_path {
        match AvatarProfile::load_file(&av_path) {
            Ok(profile) => {
                println!(
                    "Loaded Xbox 360 Avatar '{}' ({:?}) from {}",
                    profile.name,
                    profile.format,
                    av_path.display()
                );
                rt.set_avatar_profile(profile);
            }
            Err(e) => eprintln!("Avatar file ignored ({}): {e}", av_path.display()),
        }
    }
    mount_game(&mut rt, path, iso_path.as_deref())?;
    // Saved games live in `--saves <dir>` when provided, or `saves/` next to the executable (ADR-024).
    let saves = saves_dir.unwrap_or_else(|| {
        std::env::current_exe()
            .unwrap_or_default()
            .with_file_name("saves")
    });
    println!("Saves: {}", saves.display());
    if let Some(dir) = dlc_dir {
        // Downloadable content: each STFS package is unpacked once into the saves, where the
        // title's content enumerator and XamContentCreateEx find it.
        let title_id = xex.header.execution_info.map_or(0, |e| e.title_id);
        let found = xenrust_iso::stfs::find_packages(&dir, title_id, 2);
        println!("DLC: {} package(s) in {}", found.len(), dir.display());
        for (path, info) in found {
            match xenrust_kernel::content::install_dlc(&saves, &path) {
                Ok(true) => println!("  installed {}", info.display_name),
                Ok(false) => {}
                Err(e) => eprintln!("  {} not installed: {e}", path.display()),
            }
        }
    }
    rt.vfs.set_save_root(saves);
    rt.set_windowed(windowed);
    rt.set_trace_imports(trace);
    if let Some(dir) = shader_dir {
        rt.set_shader_dump_dir(dir);
    }

    #[cfg(xenrust_linked_game)]
    let (linked_count, linked_entry) = {
        let (c, e) = register_linked_game_table(&rt);
        println!("Linked native x86-64 game table: {c} functions, entry 0x{e:08X}");
        (c, e)
    };
    #[cfg(not(xenrust_linked_game))]
    let (linked_count, linked_entry) = {
        eprintln!(
            "Note: this `xenrust` binary has no statically linked game `.obj`. Run `xenrust recompile` + `xenrust link` to build `generated/<title>_native.exe`."
        );
        (0usize, xex.entry_point())
    };

    match xenrust_gpu::xenos::XenosRenderer::new() {
        Ok(mut r) => {
            println!("Xenos renderer on GPU: {}", r.adapter_name);
            // Next to the executable, like the saves: made of the game's shaders, so local only.
            let title_id = xex.header.execution_info.map_or(0, |e| e.title_id);
            let path = std::env::current_exe()?.with_file_name("pipelines");
            match r.remember_pipelines(&path.join(format!("{title_id:08X}.bin"))) {
                Ok(n) => println!("Pipelines of earlier runs: {n}"),
                Err(e) => eprintln!("Pipelines are not remembered: {e}"),
            }
            rt.gpu.lock().unwrap_or_else(|e| e.into_inner()).renderer = Some(Box::new(r));
        }
        Err(e) => eprintln!("No Xenos renderer, draws are not rendered: {e}"),
    }
    rt.audio.start_host_output();
    let mix_wav = std::env::var_os("XENRUST_MIX_WAV").map(PathBuf::from);
    if mix_wav.is_some() {
        rt.audio.record_mix();
    }

    let rt = Arc::new(rt);
    #[cfg(windows)]
    let _timer_guard = HighResTimerGuard::new();
    #[cfg(windows)]
    raise_process_priority();
    #[cfg(windows)]
    install_fault_diagnostics(rt.memory.base_ptr());
    rt.enable_native_threads();
    maybe_start_webcam(&rt, enable_webcam, camera_index);
    if std::env::var_os("XENRUST_PROFILE_FALLBACKS").is_some() {
        xenrust_cpu::FALLBACK_PROFILE.store(true, Ordering::Relaxed);
    }

    if linked_count > 0 && linked_entry != xex.entry_point() {
        return Err(format!(
            "this executable was built for the game with entry 0x{linked_entry:08X}, not {} (0x{:08X}); give its ISO or XEX",
            path.display(),
            xex.entry_point()
        )
        .into());
    }
    let (main_thread, _) = rt.load_xex(&xex)?;
    let entry = if linked_count > 0 {
        linked_entry
    } else {
        main_thread.start_addr
    };
    println!(
        "Launching Title 0x{:08X} at entry 0x{:08X} (stack 0x{:08X}, PCR 0x{:08X}, mode={})...",
        rt.title_id(),
        entry,
        main_thread.stack_base,
        main_thread.pcr_addr,
        if linked_count > 0 {
            "NATIVE x86-64"
        } else {
            "INTERPRETER"
        }
    );

    let t0 = Instant::now();
    let done = Arc::new(AtomicBool::new(false));
    let done_bg = Arc::clone(&done);
    let rt_bg = Arc::clone(&rt);

    let _guest_main = std::thread::Builder::new()
        .name("xenrust-guest-main".into())
        // Address space only (Windows commits what is used): guest recursion runs on it (ADR-041).
        .stack_size(256 * 1024 * 1024)
        .spawn(move || {
            let mut ctx = CpuContext::new(
                rt_bg.memory.base_ptr(),
                Arc::as_ptr(&rt_bg).cast_mut().cast(),
            );
            init_thread_context(&mut ctx, &main_thread);
            rt_bg.execute_guest_entry(&mut ctx, entry);
            done_bg.store(true, Ordering::Release);
            println!(
                "Guest main thread exited cleanly (PC=0x{:08X}, LR=0x{:08X}, r3=0x{:X}, halted={})",
                ctx.pc, ctx.lr, ctx.r[3], ctx.halted
            );
        })?;

    let mut dump = dump_dir.map(FrameDump::new);
    if windowed {
        let title = format!("XenRust Native Port — Title 0x{:08X}", rt.title_id());
        let event_loop = EventLoop::new()?;
        let mut app = WindowApp {
            title,
            rt: Arc::clone(&rt),
            window: None,
            presenter: None,
            tick: 0,
            last_presented_frame: None,
            last_seen_swap: 0,
            done,
            deadline: timeout_secs.map(|s| Instant::now() + Duration::from_secs(s)),
            dump,
            needs_present: true,
            last_standby: Instant::now(),
            overlay: kinect_ui::KinectOverlayState::default(),
            overlay_rgba: Vec::new(),
            last_overlay_draw: Instant::now(),
            last_ui_mode: KinectUiMode::None,
            window_size: initial_size,
            initial_size,
            fullscreen,
            cursor_phys: (0.0, 0.0),
        };
        event_loop.run_app(&mut app)?;
    } else {
        let deadline = Instant::now() + Duration::from_secs(timeout_secs.unwrap_or(5));
        // XENRUST_VIDEO_FPS: k_8 planes uploaded each second (3 per VP8 video frame: Y, U, V).
        let video_fps = std::env::var_os("XENRUST_VIDEO_FPS").is_some();
        let (mut next_count, mut last_planes, mut last_swaps) =
            (Instant::now() + Duration::from_secs(1), 0, 0);
        // Other textures uploaded and texture decode time: drops follow CPU bursts.
        let (mut last_other, mut last_decode) = (0, Duration::ZERO);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
            if video_fps && Instant::now() >= next_count {
                next_count += Duration::from_secs(1);
                let g = rt.gpu.lock().unwrap_or_else(|e| e.into_inner());
                let stats = g.renderer.as_ref().map(|r| &r.stats);
                let planes = stats.map_or(0, |s| s.uploads.get(&2).copied().unwrap_or(0));
                let other = stats.map_or(0, |s| s.uploads.values().sum::<u64>()) - planes;
                let decode = stats
                    .and_then(|s| s.time.get("texture decode").copied())
                    .unwrap_or_default();
                let swaps = stats.map_or(0, |s| s.swaps);
                println!(
                    "[video] {}s: {} k_8 planes, {} swaps, {} other uploads, {} ms texture decode",
                    t0.elapsed().as_secs(),
                    planes - last_planes,
                    swaps - last_swaps,
                    other - last_other,
                    (decode - last_decode).as_millis(),
                );
                last_planes = planes;
                last_swaps = swaps;
                (last_other, last_decode) = (other, decode);
            }
            if let Some(dump) = &mut dump {
                dump.save_if_due(&rt)?;
            }
        }
    }

    print_runtime_summary(&rt, t0.elapsed());
    if let Some(path) = mix_wav {
        write_wav(&path, &rt.audio.take_mix_recording())?;
        println!("Game mix written to {}", path.display());
    }
    Ok(())
}

/// Writes interleaved 16-bit stereo PCM at 48 kHz as a WAV file.
fn write_wav(path: &Path, pcm: &[i16]) -> std::io::Result<()> {
    let data = u32::try_from(pcm.len() * 2).unwrap_or(u32::MAX);
    let mut out = Vec::with_capacity(44 + pcm.len() * 2);
    out.extend(b"RIFF");
    out.extend((36 + data).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes()); // PCM
    out.extend(2u16.to_le_bytes());
    out.extend(48_000u32.to_le_bytes());
    out.extend((48_000u32 * 4).to_le_bytes());
    out.extend(4u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(data.to_le_bytes());
    for s in pcm {
        out.extend(s.to_le_bytes());
    }
    std::fs::write(path, out)
}

/// `--dump-frames`: the folder, and when the next frame is saved there.
struct FrameDump {
    dir: PathBuf,
    next: Instant,
}

impl FrameDump {
    fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            next: Instant::now(),
        }
    }

    /// Saves the latest frame once a second. A file `burst` in the folder asks for every frame
    /// this is called for.
    fn save_if_due(&mut self, rt: &XenRuntime) -> Result<(), Box<dyn std::error::Error>> {
        if (Instant::now() >= self.next || self.dir.join("burst").exists())
            && let Some(frame) = rt.latest_frame()
        {
            self.next = Instant::now() + Duration::from_secs(1);
            dump_frame_png(&self.dir, &frame)?;
        }
        Ok(())
    }
}

/// Saves a presented frame as `frame_NNNNN.png`, numbered by swap, for checking output offline.
fn dump_frame_png(dir: &Path, frame: &PresentedFrame) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join(format!("frame_{:05}.png", frame.frame_index));
    image::save_buffer(
        &path,
        &frame.rgba,
        frame.width,
        frame.height,
        image::ExtendedColorType::Rgba8,
    )?;
    Ok(())
}

fn cmd_boot(
    path: &Path,
    max_steps: usize,
    enable_webcam: bool,
    trace: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let (xex, iso_path) = load_xex_from_arg(path)?;
    let analysis = analyze_binary(&xex);

    let mut rt = XenRuntime::new()?;
    mount_game(&mut rt, path, iso_path.as_deref())?;

    if let Ok(gpu) = WgpuBackend::new_headless() {
        println!("Initialized wgpu backend on GPU: {}", gpu.adapter_name);
    }

    let rt = Arc::new(rt);
    maybe_start_webcam(&rt, enable_webcam, 0);

    let (main_thread, mut ctx) = rt.load_xex(&xex)?;
    ctx.runtime = Arc::as_ptr(&rt).cast_mut().cast();
    println!(
        "Booting Title 0x{:08X} at entry 0x{:08X} (stack 0x{:08X}, PCR 0x{:08X})...",
        rt.title_id(),
        main_thread.start_addr,
        main_thread.stack_base,
        main_thread.pcr_addr
    );

    // Map import thunk addresses -> (lib_id, ordinal) so boot stepping dispatches real kernel/XAM calls.
    let mut thunk_map: BTreeMap<u32, (u32, u16)> = BTreeMap::new();
    for (&addr, (lib, ord)) in &analysis.import_thunks {
        thunk_map.insert(addr, (import_library_id(lib), *ord));
    }

    let mut hooks = RuntimeInterpreterHooks { runtime: &rt };
    let mut pc = ctx.pc;
    let mut steps = 0usize;
    let mut called_imports: BTreeMap<(u32, u16), u64> = BTreeMap::new();

    while steps < max_steps && ctx.halted == 0 && pc != 0xFFFF_FFF0 {
        if let Some(&(lib_id, ord)) = thunk_map.get(&pc) {
            *called_imports.entry((lib_id, ord)).or_insert(0) += 1;
            if trace {
                let lib = if lib_id == 0 { "xboxkrnl" } else { "xam" };
                println!(
                    "[step {steps}] IMPORT {lib}!0x{ord:04X} (r3=0x{:X} r4=0x{:X} r5=0x{:X} r6=0x{:X}) LR=0x{:08X}",
                    ctx.r[3], ctx.r[4], ctx.r[5], ctx.r[6], ctx.lr
                );
            }
            rt.handle_import(&mut ctx, lib_id, ord);
            if trace {
                println!("  -> r3=0x{:X}", ctx.r[3]);
            }
            pc = (ctx.lr as u32) & !3;
            steps += 1;
            continue;
        }
        if !rt.memory.is_committed(pc) {
            println!(
                "[step {steps}] Uncommitted PC 0x{pc:08X} (LR=0x{:08X}, CTR=0x{:08X}, r3=0x{:X})",
                ctx.lr, ctx.ctr, ctx.r[3]
            );
            break;
        }
        let raw = rt.memory.read_be_u32(pc);
        if trace && steps >= max_steps.saturating_sub(40) {
            println!(
                "[step {steps}] 0x{pc:08X}: {} (r3=0x{:X} r11=0x{:X} r31=0x{:X})",
                decode(raw),
                ctx.r[3],
                ctx.r[11],
                ctx.r[31]
            );
        }
        match step_instruction(&mut ctx, &rt.memory, &mut hooks, pc, raw) {
            StepOutcome::Continue(next) => pc = next,
            StepOutcome::Syscall { lev, cia } => {
                println!("Syscall lev={lev} at 0x{cia:08X}");
                break;
            }
            StepOutcome::Trap { cia, raw } => {
                let insn = decode(raw);
                println!("Trap at 0x{cia:08X}: {insn}");
                break;
            }
        }
        steps += 1;
    }

    println!(
        "Executed {steps} guest instructions, PC=0x{pc:08X}, {} total kernel/XAM import calls ({} distinct):",
        rt.import_call_count(),
        called_imports.len(),
    );
    for ((lib_id, ord), count) in &called_imports {
        let lib = if *lib_id == 0 {
            "xboxkrnl.exe"
        } else {
            "xam.xex"
        };
        println!("  {lib} ordinal 0x{ord:04X} x {count}");
    }
    Ok(())
}

#[cfg(windows)]
/// The game outranks normal-priority programs (builds, browsers, other games): VP8's three
/// decode threads wait on each other's macroblock rows, so one of them preempted for a Windows
/// quantum stalls the frame and Pleo drops it (ADR-036).
fn raise_process_priority() {
    use windows_sys::Win32::System::Threading::{
        ABOVE_NORMAL_PRIORITY_CLASS, GetCurrentProcess, SetPriorityClass,
    };
    // SAFETY: the current-process pseudo-handle is always valid.
    unsafe { SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS) };
}

#[cfg(windows)]
/// Requests 1 ms Windows system timer resolution for the duration of a game run so `VdSwap`
/// pacing, XAudio 5.3 ms frames, and `KeDelayExecutionThread(1ms)` do not oversleep to 15.6 ms.
struct HighResTimerGuard(bool);

#[cfg(windows)]
impl HighResTimerGuard {
    fn new() -> Self {
        #[link(name = "winmm")]
        unsafe extern "system" {
            fn timeBeginPeriod(uPeriod: u32) -> u32;
        }
        // SAFETY: `timeBeginPeriod(1)` is a process-local Win32 multimedia timer request paired
        // with `timeEndPeriod(1)` in `Drop`.
        Self(unsafe { timeBeginPeriod(1) } == 0)
    }
}

#[cfg(windows)]
impl Drop for HighResTimerGuard {
    fn drop(&mut self) {
        if self.0 {
            #[link(name = "winmm")]
            unsafe extern "system" {
                fn timeEndPeriod(uPeriod: u32) -> u32;
            }
            // SAFETY: Paired with a successful `timeBeginPeriod(1)` in `HighResTimerGuard::new`.
            unsafe {
                timeEndPeriod(1);
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // A linked game opened with no arguments (a double click) shows the launcher.
    if (cfg!(xenrust_linked_game) && args.is_empty())
        || args.first().is_some_and(|a| a == "launcher")
    {
        let section = args
            .windows(2)
            .find(|w| w[0] == "--section")
            .map(|w| w[1].as_str());
        if let Some(out) = args
            .windows(2)
            .find(|w| w[0] == "--render-screenshot")
            .map(|w| PathBuf::from(&w[1]))
        {
            let width = args
                .windows(2)
                .find(|w| w[0] == "--width")
                .and_then(|w| w[1].parse::<u32>().ok())
                .unwrap_or(1140);
            let height = args
                .windows(2)
                .find(|w| w[0] == "--height")
                .and_then(|w| w[1].parse::<u32>().ok())
                .unwrap_or(730);
            let yaw = args
                .windows(2)
                .find(|w| w[0] == "--yaw")
                .and_then(|w| w[1].parse::<f32>().ok())
                .unwrap_or(22.0);
            return launcher::render_offscreen_png(section, &out, width, height, yaw);
        }
        return launcher::run(section);
    }
    let default_cmd = if cfg!(xenrust_linked_game) {
        "run"
    } else {
        "analyze"
    };
    let cmd = args.first().map(String::as_str).unwrap_or(default_cmd);
    let path = args
        .get(1)
        .filter(|a| !a.starts_with("--"))
        .map(PathBuf::from)
        .unwrap_or_else(default_game_path);

    match cmd {
        "kinect-view" => {
            let prefer_kinect = args.iter().any(|a| a == "--kinect");
            let camera_index = args
                .windows(2)
                .find(|w| w[0] == "--camera" || w[0] == "--camera-index")
                .and_then(|w| w[1].parse::<u32>().ok())
                .unwrap_or(0);
            let models_dir = models_dir_from(&args);
            launcher::kinect_preview::run(prefer_kinect, camera_index, models_dir)
        }
        "analyze" => cmd_analyze(&path),
        "recompile" => {
            let fast = args.iter().any(|a| a == "--fast");
            let out_obj = args
                .windows(2)
                .find(|w| w[0] == "--out")
                .map(|w| PathBuf::from(&w[1]));
            let max_funcs = args
                .windows(2)
                .find(|w| w[0] == "--max-funcs")
                .and_then(|w| w[1].parse::<usize>().ok());
            let probes = args
                .windows(2)
                .find(|w| w[0] == "--probe")
                .map(|w| {
                    w[1].split(',')
                        .filter_map(|a| u32::from_str_radix(a.trim_start_matches("0x"), 16).ok())
                        .collect()
                })
                .unwrap_or_default();
            cmd_recompile(&path, out_obj, fast, max_funcs, probes)
        }
        "link" => {
            let obj_path = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("generated/jd2015.obj"));
            let out_exe = args
                .windows(2)
                .find(|w| w[0] == "--out")
                .map(|w| PathBuf::from(&w[1]))
                .unwrap_or_else(|| {
                    let stem = obj_path.file_stem().unwrap_or_default().to_string_lossy();
                    obj_path.with_file_name(format!("{stem}_native.exe"))
                });
            cmd_link(&obj_path, &out_exe)
        }
        "run" => {
            let windowed = args.iter().any(|a| a == "--window");
            let webcam = args.iter().any(|a| a == "--webcam" || a == "--kinect");
            let trace = args.iter().any(|a| a == "--trace");
            let timeout_secs = args
                .windows(2)
                .find(|w| w[0] == "--timeout-secs")
                .and_then(|w| w[1].parse::<u64>().ok());
            let dump_dir = args
                .windows(2)
                .find(|w| w[0] == "--dump-frames")
                .map(|w| PathBuf::from(&w[1]));
            let shader_dir = args
                .windows(2)
                .find(|w| w[0] == "--dump-shaders")
                .map(|w| PathBuf::from(&w[1]));
            let dlc_dir = args
                .windows(2)
                .find(|w| w[0] == "--dlc")
                .map(|w| PathBuf::from(&w[1]));
            let saves_dir = args
                .windows(2)
                .find(|w| w[0] == "--saves")
                .map(|w| PathBuf::from(&w[1]));
            let camera_index = args
                .windows(2)
                .find(|w| w[0] == "--camera-index")
                .and_then(|w| w[1].parse::<u32>().ok())
                .unwrap_or(0);
            let language = args
                .windows(2)
                .find(|w| w[0] == "--lang")
                .and_then(|w| XboxLanguage::parse(&w[1]));
            let avatar_path = args
                .windows(2)
                .find(|w| w[0] == "--avatar")
                .map(|w| PathBuf::from(&w[1]));
            let width = args
                .windows(2)
                .find(|w| w[0] == "--width")
                .and_then(|w| w[1].parse::<u32>().ok())
                .unwrap_or(1280);
            let height = args
                .windows(2)
                .find(|w| w[0] == "--height")
                .and_then(|w| w[1].parse::<u32>().ok())
                .unwrap_or(720);
            let fullscreen = args.iter().any(|a| a == "--fullscreen");
            cmd_run(
                &path,
                windowed,
                webcam,
                camera_index,
                trace,
                timeout_secs,
                dump_dir,
                shader_dir,
                dlc_dir,
                saves_dir,
                language,
                avatar_path,
                (width, height),
                fullscreen,
            )
        }
        "boot" => {
            let max_steps = args
                .windows(2)
                .find(|w| w[0] == "--steps")
                .and_then(|w| w[1].parse::<usize>().ok())
                .unwrap_or(50_000);
            let webcam = args.iter().any(|a| a == "--webcam" || a == "--kinect");
            let trace = args.iter().any(|a| a == "--trace");
            cmd_boot(&path, max_steps, webcam, trace)
        }
        "disasm" => {
            let addr = args
                .get(1)
                .and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok())
                .unwrap_or(0x82B8_0768);
            let count = args
                .get(2)
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(64);
            let (xex, _) = load_xex_from_arg(&default_game_path())?;
            for i in 0..count {
                let pc = addr + i * 4;
                if let Some(s) = xex.guest_slice(pc, 4) {
                    let raw = u32::from_be_bytes([s[0], s[1], s[2], s[3]]);
                    println!("0x{pc:08X}: {raw:08X}  {}", decode(raw));
                }
            }
            Ok(())
        }
        "diffcall" => {
            let addr = args
                .get(1)
                .and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok())
                .ok_or("usage: diffcall 0xADDR [r3 r4 ...] (hex, or @N for scratch+N)")?;
            cmd_diffcall(addr, &args[2..])
        }
        "extract" => {
            // extract <iso> <dir>: the disc's default.xex and its decrypted PE image (for capstone,
            // Ghidra), as Native-port\Just Dance 2015\out has them.
            let (Some(iso), Some(dir)) = (args.get(1), args.get(2)) else {
                return Err("usage: extract <iso> <dir>".into());
            };
            let mut disc = Xdvdfs::open_file(Path::new(iso))?;
            let raw = disc.read_file("default.xex")?;
            let xex = XexImage::load(&raw)?;
            let dir = Path::new(dir);
            std::fs::create_dir_all(dir)?;
            let inventory: String = disc
                .entries()
                .iter()
                .map(|e| format!("{:>10} {:>12X} {}\n", e.size, e.data_offset, e.path))
                .collect();
            std::fs::write(dir.join("iso_inventory.txt"), inventory)?;
            std::fs::write(dir.join("default.xex"), &raw)?;
            std::fs::write(dir.join("default_pe.bin"), &xex.pe_image)?;
            println!(
                "{}: default.xex {} bytes, default_pe.bin {} bytes (base 0x{:08X})",
                dir.display(),
                raw.len(),
                xex.pe_image.len(),
                xex.base_address()
            );
            Ok(())
        }
        "callers" => {
            // callers <xex-or-iso> A,B,...: the functions with a `bl` to each address.
            let (Some(target), Some(addrs)) = (args.get(1), args.get(2)) else {
                return Err("usage: callers <xex-or-iso> 0xA,0xB,...".into());
            };
            let (xex, _) = load_xex_from_arg(Path::new(target))?;
            let analysis = analyze_binary(&xex);
            for a in addrs.split(',') {
                let addr = u32::from_str_radix(a.trim_start_matches("0x"), 16)?;
                let callers: Vec<String> = analysis
                    .functions
                    .values()
                    .filter(|f| f.direct_calls.contains(&addr))
                    .map(|f| format!("0x{:08X}", f.start))
                    .collect();
                println!("0x{addr:08X} <- {}", callers.join(" "));
            }
            Ok(())
        }
        "matchfn" => {
            // matchfn <reference xex-or-iso> <target xex-or-iso> A,B,...: where the reference's
            // functions at A, B... are in the target (same XDK library, ADR-039).
            let (Some(reference), Some(target), Some(addrs)) =
                (args.get(1), args.get(2), args.get(3))
            else {
                return Err("usage: matchfn <reference> <target> 0xA,0xB,...".into());
            };
            let (ref_xex, _) = load_xex_from_arg(Path::new(reference))?;
            let (tgt_xex, _) = load_xex_from_arg(Path::new(target))?;
            let (ref_an, tgt_an) = (analyze_binary(&ref_xex), analyze_binary(&tgt_xex));
            for a in addrs.split(',') {
                let addr = u32::from_str_radix(a.trim_start_matches("0x"), 16)?;
                let Some(f) = ref_an.functions.get(&addr) else {
                    println!("0x{addr:08X}: not a function start in the reference");
                    continue;
                };
                let sig = xenrust_ppc::similar::shingles(&ref_xex, f.start, f.end);
                let best = xenrust_ppc::similar::best_matches(&tgt_xex, &tgt_an, &sig, 3);
                let best: Vec<String> = best
                    .iter()
                    .map(|(s, score)| format!("0x{s:08X} ({score:.2})"))
                    .collect();
                println!(
                    "0x{addr:08X} ({} insns): {}",
                    (f.end - f.start) / 4,
                    best.join(", ")
                );
            }
            Ok(())
        }
        other => {
            eprintln!("Unknown command `{other}`. Use: analyze | recompile | link | run | boot");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jd2015_live_boot_executes_real_crt_and_kernel_imports() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../Native-port/Just Dance 2015/out/extracted/default.xex");
        if !path.exists() {
            return;
        }
        // Boot Just Dance 2015 from its real entry point 0x82B7_B178 for 25,000 instructions!
        cmd_boot(&path, 25_000, false, false).expect("JD2015 boot smoke test must succeed");
    }

    #[test]
    fn an_unpacked_game_reads_its_files_from_the_folder_of_its_xex() {
        let top = std::env::temp_dir().join(format!("xenrust-unpacked-{}", std::process::id()));
        let dir = top.join("game");
        std::fs::create_dir_all(dir.join("media")).unwrap();
        std::fs::write(top.join("private.txt"), b"not the game's").unwrap();
        std::fs::write(dir.join("default.xex"), b"XEX2").unwrap();
        std::fs::write(dir.join("media/song.bin"), b"abcdef").unwrap();
        let mut rt = XenRuntime::new().expect("runtime");
        mount_game(&mut rt, &dir.join("default.xex"), None).unwrap();
        let found = rt.vfs.stat("game:\\media\\song.bin");
        let mut buf = [0u8; 3];
        let read = rt.vfs.read_at("media/song.bin", 2, &mut buf);
        let absolute = top.join("private.txt").display().to_string();
        let outside = ["..\\private.txt", "media\\..\\..\\private.txt", &absolute].map(|p| {
            let disc_path = rt.vfs.resolve_to_disc_path(p);
            let mut buf = [0u8; 3];
            rt.vfs.stat(p).is_some() || rt.vfs.read_at(&disc_path, 0, &mut buf).is_some()
        });
        let listed = rt.vfs.list_dir("game:\\..");
        let _ = std::fs::remove_dir_all(&top);
        assert_eq!(
            found.map(|(_, is_dir, size)| (is_dir, size)),
            Some((false, 6))
        );
        assert_eq!((read, &buf), (Some(3), b"cde"));
        assert_eq!(outside, [false; 3], "read outside the game's folder");
        assert!(listed.is_empty(), "listed the folder above the game's");
    }

    #[test]
    fn each_title_is_found_by_its_id_and_hooks_each_function_once() {
        for t in TITLES {
            assert_eq!(title(t.id).unwrap().stem, t.stem);
            let mut addrs: Vec<u32> = t.nui_hooks.iter().map(|h| h.0).collect();
            addrs.sort_unstable();
            addrs.dedup();
            assert_eq!(addrs.len(), t.nui_hooks.len(), "{}", t.stem);
        }
        assert!(title(0x1234_5678).is_none());
    }

    /// Real games: the stored signatures alone find every NUI hook of `TITLES`.
    #[test]
    fn nui_signatures_find_the_hooks_of_each_title() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for t in TITLES {
            let path = root.join(t.default_path);
            if !path.exists() {
                continue;
            }
            let (xex, _) = load_xex_from_arg(&path).unwrap();
            let mut found = find_nui_hooks(&xex, &analyze_binary(&xex));
            let mut expected = t.nui_hooks.to_vec();
            found.sort_unstable();
            expected.sort_unstable();
            assert_eq!(found, expected, "{}: {found:08X?}", t.name);
        }
    }

    /// Real games: Kinect Sports' NUI hooks are the very functions JD2015 hooks (`matchfn`).
    #[test]
    fn kinect_sports_nui_hooks_are_jd2015_s_library_functions() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let (jd, ks) = (
            root.join(TITLES[0].default_path),
            root.join(TITLES[1].default_path),
        );
        if !jd.exists() || !ks.exists() {
            return;
        }
        let (jd_xex, _) = load_xex_from_arg(&jd).unwrap();
        let (ks_xex, _) = load_xex_from_arg(&ks).unwrap();
        assert_eq!(ks_xex.entry_point(), TITLES[1].entry);
        let (jd_an, ks_an) = (analyze_binary(&jd_xex), analyze_binary(&ks_xex));
        for (jd_addr, ks_addr) in [
            (0x82AE_1EA0, 0x82A0_89B0), // NuiInitialize
            (0x82AE_4820, 0x82A0_B310), // NuiSkeletonTrackingEnable
            (0x82AE_3C00, 0x82A0_A6E0), // NuiImageStreamOpen
            (0x82AE_2FC0, 0x82A0_9AA0), // NuiImageStreamGetNextFrame
            (0x82AE_49C0, 0x82A0_B4B0), // NuiSkeletonGetNextFrame
        ] {
            let f = &jd_an.functions[&jd_addr];
            let sig = xenrust_ppc::similar::shingles(&jd_xex, f.start, f.end);
            let best = xenrust_ppc::similar::best_matches(&ks_xex, &ks_an, &sig, 1);
            assert_eq!(best[0].0, ks_addr, "JD2015 0x{jd_addr:08X}");
            assert!(best[0].1 > 0.9);
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_game_run_outranks_normal_priority_programs() {
        use windows_sys::Win32::System::Threading::{
            ABOVE_NORMAL_PRIORITY_CLASS, GetCurrentProcess, GetPriorityClass,
        };
        raise_process_priority();
        // SAFETY: the current-process pseudo-handle is always valid.
        let class = unsafe { GetPriorityClass(GetCurrentProcess()) };
        assert_eq!(class, ABOVE_NORMAL_PRIORITY_CLASS);
    }

    #[test]
    fn a_linked_game_gets_the_directml_it_was_built_with() {
        let dir = std::env::temp_dir().join(format!("xenrust-link-{}", std::process::id()));
        let (built, game) = (dir.join("built"), dir.join("game"));
        std::fs::create_dir_all(&built).unwrap();
        std::fs::create_dir_all(&game).unwrap();
        let (exe, out) = (built.join("xenrust.exe"), game.join("game_native.exe"));
        let (from, to) = (built.join("DirectML.dll"), game.join("DirectML.dll"));

        // None was built: nothing to copy, and the link goes on.
        copy_directml(&exe, &out).unwrap();
        assert!(!to.exists());
        // An older one is replaced.
        std::fs::write(&from, "new").unwrap();
        std::fs::write(&to, "old").unwrap();
        copy_directml(&exe, &out).unwrap();
        assert_eq!(std::fs::read(&to).unwrap(), b"new");
        // The same one may be in use, and linking into the build folder leaves it whole.
        let mut read_only = std::fs::metadata(&to).unwrap().permissions();
        read_only.set_readonly(true);
        std::fs::set_permissions(&to, read_only.clone()).unwrap();
        copy_directml(&exe, &out).unwrap();
        copy_directml(&exe, &exe).unwrap();
        assert_eq!(std::fs::read(&from).unwrap(), b"new");
        // Another one that can't be replaced is told about.
        std::fs::write(&from, "newer").unwrap();
        let refused = copy_directml(&exe, &out);
        #[expect(clippy::permissions_set_readonly_false, reason = "to delete it")]
        read_only.set_readonly(false);
        std::fs::set_permissions(&to, read_only).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(refused.is_err());
    }

    #[test]
    fn a_linked_game_gets_the_newest_sdk_s_shader_compiler() {
        let root = std::env::temp_dir().join(format!("xenrust-dxc-{}", std::process::id()));
        let (kits, exe) = (root.join("bin"), root.join("game.exe"));
        for (version, dll) in [
            ("10.0.22621.0", Some("old")),
            ("10.0.26100.0", Some("new")),
            ("10.0.28000.0", None),
        ] {
            let x64 = kits.join(version).join("x64");
            std::fs::create_dir_all(&x64).unwrap();
            if let Some(text) = dll {
                std::fs::write(x64.join("dxcompiler.dll"), text).unwrap();
            }
        }
        let without_sdk = copy_dxc(&root.join("none"), &exe);
        let with_sdk = copy_dxc(&kits, &exe);
        let copied = std::fs::read_to_string(root.join("dxcompiler.dll"));
        std::fs::remove_dir_all(&root).unwrap();
        assert!(!without_sdk && with_sdk);
        assert_eq!(copied.unwrap(), "new");
    }

    #[test]
    fn a_webcam_is_taken_when_it_comes_and_not_while_it_stays() {
        for (looks, taken_after) in [
            // Not there, then plugged in.
            (&[false, false, true, true, true][..], 4),
            // There and in use, then unplugged and back.
            (&[true, true, false, true, true, true][..], 5),
        ] {
            let mut n = 0;
            wait_until_plugged_in(|| {
                n += 1;
                looks[n - 1]
            });
            assert_eq!(n, taken_after, "{looks:?}");
        }
    }

    #[test]
    fn a_models_folder_on_the_command_line_goes_first() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let run = args(&[
            "run",
            "default.xex",
            "--webcam",
            "--models",
            "D:/pose models",
        ]);
        assert_eq!(models_dir_from(&run), Path::new("D:/pose models"));
        assert_eq!(
            models_dir_from(&args(&["run", "--models"])),
            find_models_dir()
        );
    }

    #[test]
    fn find_models_dir_locates_pose_models() {
        let dir = find_models_dir();
        assert!(
            dir.join("pose_detector.onnx").is_file(),
            "models dir not found: {}",
            dir.display()
        );
    }
}

<div align="center">
  <img src="assets/logo.png?v=2" alt="XenRust Logo" width="180" />
  <h1>XenRust</h1>
</div>

**[☕ Support on Ko-fi](https://ko-fi.com/chagui68)**

XenRust runs **Xbox 360 Kinect games** natively on Windows x64 by static recompilation, written completely in Rust. Instead of emulating the PowerPC console at runtime, XenRust translates the game's PowerPC code to native x86-64 once ahead of time (via Cranelift COFF `.obj`) and replaces the Xbox 360 system layer (kernel, XAM, Xenos GPU on `wgpu`, XAudio2/XMA2 audio, XInput, XDVDFS ISO & STFS DLC, Xbox avatars, and Kinect via a real Kinect for Xbox 360 over WinUSB or webcam + BlazePose ONNX) with native Rust implementations.

**This repository contains no original game files, game code, game assets, saves, caches, or proprietary SDK binaries.** Supply your own copy (`.xex` or `.iso`) of the Xbox 360 title.

The goal is any Kinect title, not one game. Where each one is:

| Title | Title ID | State |
| --- | --- | --- |
| **Just Dance 2015** | `555308CD` | Playable end to end: **60 Hz** rendering, **25.0 fps** VP8 video, XMA2 music (`0` audio gaps), saves, STFS DLC (verified with *"Happy"* and DLC *"Break Free"*), physical memory quarantine (`0` OOMs), real Kinect 360 or webcam |
| **Kinect Sports** | `4D5308C9` | Playable end to end from the title screen through the stadium plaza (**59–60 fps**), HD intro video (**35–45 fps**), and matches in **Table Tennis** (**57–60 fps**), **Bowling** (**59.7–60.1 fps**, ~5 s warmed load), and **Boxing** (**30–60 fps**) with animated avatars, points/lines, XMA2 music, and persistent GPU pipeline cache. Soccer, Track & Field, and Beach Volleyball remain to be tested |

Any other title can be added to the launcher and recompiled. `recompile` finds its Kinect functions by itself, by comparing the game with stored signatures of the Xbox 360 Kinect library (hashes, no game code), and prints each one with its similarity. If it warns that `NuiInitialize` or `NuiSkeletonGetNextFrame` was not found, the game uses a library version without a signature yet and the Kinect may not work in it.

## Requirements

- **Windows 10 or 11 x64** and an **x86-64-v2** CPU (SSE4.2 + POPCNT).
- **Direct3D 12 / Vulkan GPU** supported by `wgpu` (tested on NVIDIA GeForce GTX 1650).
- **Kinect for Xbox 360** (over WinUSB via Zadig — no proprietary SDK required, with measured depth, tilt motor, and LED) **or a Webcam** (640×480 @ 30 fps) for native tracking via `crates/kinect` (BlazePose ONNX + DirectML).
- **Your own dump** of the Xbox 360 game (`.iso` or extracted `default.xex`).
- *(Optional, for XMA2 music)* FFmpeg runtime DLLs (`avcodec-62.dll`, `avutil-60.dll`, `swresample-6.dll`) placed beside the game's native executable or in `XENRUST_FFMPEG_DIR`.

## Quick start

Open PowerShell in the XenRust folder. Set `XENRUST_XEX` if your game dump is not at the default path, or pass the path to `.xex` / `.iso` directly:

```powershell
# 1. Analyze the XEX and locate NUI/Kinect hooks
cargo run --release -p xenrust-runner -- analyze

# 2. Statically recompile all PowerPC functions to an x86-64 COFF object in generated/
cargo run --release -p xenrust-runner -- recompile --out generated/jd2015.obj

# 3. Link the recompiled object with the Rust runtime into a native Windows x64 executable
cargo run --release -p xenrust-runner -- link generated/jd2015.obj --out generated/jd2015_native.exe

# 4. Run the native executable in a 1280x720 wgpu window with Kinect 360 (falls back to webcam)
.\generated\jd2015_native.exe run --window --kinect
```

### Launcher, pipeline cache, and DLC

Double-click any game's native executable (or run `xenrust launcher`) to open the Xbox-360-styled launcher. It keeps a library of games: add an `.iso`, a `default.xex` or its folder and XenRust recognises the title. Each game runs in its own `<title>_native.exe`; one that has none yet shows **Preparar**, which recompiles and links it (needs this source tree and Rust, once). Pick an optional folder with downloadable content and the camera (Kinect sensor, webcam or none), then press **Jugar**. Choices are saved in `xenrust_launcher.ini` next to the executable, and `models/` is located automatically regardless of the working directory.

`link` also puts Microsoft's `dxcompiler.dll` and `dxil.dll`, from the installed Windows SDK, next to the game's executable. Keep them together: without them DirectX 12 falls back to an older shader compiler that fails on some of a game's shaders, so part of the picture is missing (Vulkan does not need them).

Compiled GPU pipelines are saved per title in `pipelines/<TITLEID>.bin` next to the executable (compiled in parallel on first visit and replayed on subsequent runs so loading screens stay fast).

The launcher reads each game's disc for the languages it ships and whether it uses DLC or Xbox avatars, lists the GPUs (DirectX 12 / Vulkan), webcams, Kinect sensor and controllers it finds, and passes the choices to the game. From the command line, `run` takes the same options: `--lang <es|en|fr|...>` (system language and country the game sees), `--avatar <file>` (an avatar preset or `XAVATAR_METADATA` for the local player), `--camera-index N`, `--saves <folder>`, `--width W --height H` and `--fullscreen`. The renderer honours `XENRUST_GPU=auto|dgpu|igpu|<part of the name>`, `XENRUST_GPU_BACKEND=dx12|vulkan`, `XENRUST_PRESENT_MODE=fifo|immediate` (default: the lowest-latency mode available) and `XENRUST_SCALING=nearest`. What a game started from the launcher prints, its crash report included, is kept in `last_run.log` next to its executable until the next run.

DLC are standard Xbox 360 STFS packages (`LIVE`/`PIRS`/`CON `), e.g. `Content\0000000000000000\555308CD\00000002\<package>`; any folder containing them works, and `.zip` archives holding them can be extracted directly from the launcher. Each package is unpacked once into `saves\<title id>\00000002\` and enumerated like on the console. From the command line: `run <game> --window --kinect --dlc <folder>`.

### Other commands

```powershell
# Timed headless verification with kernel/VFS/GPU/thread summary
.\generated\jd2015_native.exe run --timeout-secs 12

# Live Kinect / webcam skeleton viewer (verifies FPS, latency, depth, and framing)
cargo run --release -p xenrust-kinect --bin kinect-view -- --kinect
```

## Controls & Kinect

- **Keyboard fallback** (when no Xbox controller is connected): `Enter` = `A`, `Esc` = `B`, `Space` = `Start`, `Backspace` = `Back`, `X` = `X`, `Y` = `Y`, `Arrow keys` = D-pad.
- **Kinect Guide & Kinect Tuner overlays**:
  - **Kinect Guide** (`XamShowNuiGuideUI` / `0x0356`, or press **`F1`** anytime in windowed mode): native Xbox-360-styled overlay with **3 tabs** — *1 Guide* (mirrored live camera + 20-joint skeleton + framing checklist), *2 Manual* (`-31°..+31°` tilt gauge and motor controls), and *3 Auto* (automatic player-framing tilt). Navigable with mouse, keyboard (`Arrows`, `Enter`, `1`–`3`, `PageUp`/`PageDown`/`Home`, `Esc`), or an Xbox controller (`D-Pad`, `LB`/`RB`, `A`, `B`, `X`).
  - **Kinect Tuner** (`XamShowNuiTroubleshooterUI` / `0x046B`, opened by pressing **`Y`** on Kinect Sports' title screen or from pause-menu Troubleshooter): automatic tilt configuration mode.
- **Direct tilt hotkeys**: `PageUp` / `PageDown` tilt the Kinect 360 motor by ±2°, and `Home` levels it to 0°.
- **Kinect 360 / Webcam tracking**: stand ~2–3 m from the sensor with good lighting. Measured depth uses per-bone 3D capsules and strict floor/knee edge filtering so objects near the feet stay out of the player silhouette, paired with anatomical proportion checks (`fusion::is_person`) and single-player tracking lock. Those strict checks only decide who becomes the player: once tracked, the player is kept in any pose (bending over to bowl, an arm hiding the hips) while their hips stay within 0.4 m of where they were (`fusion::is_player`).
- **Unattended test scripts**: `XENRUST_FAKE_PLAYER=1` stands a simulated player in front of the sensor; `XENRUST_FAKE_PLAYER=44:-0.2/-0.95,52:down` scripts hand motion; `XENRUST_PRESS='28:Y'` scripts controller presses.
- **GPU debugging**: `XENOS_TRACE_FILE=<path>` traces every draw (textures, constants, vertices) of each frame while that file exists, so it can be switched on mid-game; `XENOS_TRACE_VS=<hash>` limits it to one vertex shader. `XENOS_SKIP_FILE=<path>` leaves out every draw using a shader hash listed in that file, read each frame, to find which draw paints what.
- **Kinect recordings**: `XENRUST_KINECT_RECORD=session.bin` records what the Kinect's cameras see (about 46 MB/s; it shows whoever is in the room), and `XENRUST_KINECT_REPLAY=session.bin` plays that in place of a Kinect. Both work with `--kinect`, in the game and in `kinect-view`.
- **Pose backend override**: `XENRUST_POSE_BACKEND=auto|dgpu|igpu|cpu|cpu:N` (defaults to `auto` = DirectML dGPU).

## Performance

Measured on **NVIDIA GeForce GTX 1650** (Intel Core i5-10300H, Windows 11 x64):

| Metric | Measured Result |
| --- | --- |
| **Just Dance 2015 ("Happy" & DLC "Break Free")** | **60.0 swaps/s**, **25.0 fps** native VP8 (`75.0 k_8 planes/s`, `0` drops), **0** audio gaps, **0** OOMs |
| **Kinect Sports (Plaza, Table Tennis, Bowling)** | **59–60 fps** steady gameplay (3 min of bowling with no frame gaps), **~5 s** warmed Bowling load (`394` cached pipelines), **0** audio gaps; the hand cursor's ring fills smoothly over ~30 frames |
| **Kinect Sports HD intro video (WMV/XMV)** | **34.8–45.2 fps** native x86-64 (0 audio gaps) |
| **Real Kinect 360 + BlazePose DirectML** | **30 fps** colour + measured depth, **5–13 ms** inference latency |
| **Native x86-64 coverage** | **JD2015:** 56,558 funcs (**99.88%** Cranelift IR) · **Kinect Sports:** 55,570 funcs (**99.91%** Cranelift IR) |

## Workspace architecture (12 crates)

| Crate | Responsibility |
| --- | --- |
| `crates/kinect` | Native Kinect 360 WinUSB driver (colour, depth, motor, LED) + webcam → `NUI_SKELETON_FRAME` with BlazePose DirectML, per-bone 3D silhouette & `is_person` validation, stillness damper, and `kinect-view` |
| `crates/xex` | XEX2 reader, AES-128-CBC decryption, basic & LZX decompression (`crates/lzxd`), PowerPC PE validation, and imports |
| `crates/lzxd` | LZXD decompressor for LZX XEX images and the kernel's LDI/XCTD streams: Lonami Exo's `lzxd` 0.2.7 (MIT/Apache-2.0) with two fixes for uncompressed blocks that end a frame or are followed by padding |
| `crates/iso` | Streaming XDVDFS reader (XGD1/XGD2/XGD3/XISO) and Xbox 360 STFS (`LIVE`/`PIRS`/`CON `) DLC package reader |
| `crates/ppc` | Full Xenon PowerPC decoder (integer, FPU, AltiVec, VMX128), `.pdata`/switch/jump-table analysis, and signature-based NUI hook matcher |
| `crates/cpu` | C-ABI `CpuContext`, 4 GiB big-endian `VirtualAlloc` address space, lock-free `commit`/`physical_to_virtual`, physical memory quarantine, and reference interpreter |
| `crates/recomp` | Static PowerPC → x86-64 COFF `.obj` recompiler using Cranelift with 128-bit VMX128 SIMD, `PreserveAll` cold MMIO/fallback trampolines, uniform splat shifts, real tail calls, and `XENRUST_FUNC_TABLE` |
| `crates/gpu` | PM4 command processor, Xenos microcode → WGSL translator, 10 MiB EDRAM, `wgpu` renderer (2D/3D/cube, points/lines, depth/`k_8` resolves), async submission thread, persistent pipeline cache, static vertices/indices checked once per batch (UI geometry rewritten mid-frame stays current), and `SurfacePresenter` |
| `crates/audio` | Multi-client XAudio2 mixer over `cpal` (WASAPI), XMA2 context manager (runtime FFmpeg DLL), and video frame pipeline |
| `crates/input` | Native Windows XInput + big-endian keyboard fallback (including `X`/`Y`/`Back`) and press-script driver |
| `crates/kernel` | `xboxkrnl.exe` + `xam.xex` (incl. LDI, XCTD, Xbox avatars, STFS DLC enumeration, `NtQueryDirectoryFile`, Kinect Guide/Tuner UI notifications), native OS threads, sharded critical sections, bucketed `Dispatcher`, and NUI hooks |
| `crates/runner` | `xenrust` CLI (`analyze`, `recompile`, `link`, `run`, `boot`, `disasm`, `diffcall`, `extract`, `callers`), Xbox-360-styled `egui` launcher with embedded icon, and interactive Kinect Guide/Tuner overlay |

## Contributing

Pull requests are welcome. Read [AGENTS.md](AGENTS.md) first, and test everything on the branch you send.

Thanks to [Stefan (schteff)](https://github.com/schteff) for the first pull request, [gpu: free replaced textures](https://github.com/Chagui68/XenRust/pull/1). It was explained and measured so well that the [pull request template](.github/pull_request_template.md) follows its structure.

## License

Licensed under the **GNU General Public License v3.0 (GPL-3.0)**.

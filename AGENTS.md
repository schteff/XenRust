# AGENTS.md

Guide for AI agents, and the people using them, who work on XenRust.

## What the project is

XenRust runs Xbox 360 Kinect games natively on Windows x64. It is not an emulator: it translates a game's PowerPC code to x86-64 once, ahead of time, and replaces the console's system layer (kernel, XAM, GPU, audio, input, Kinect) with Rust code.

The goal is any Kinect title, not one game. Keep code, UI and docs free of assumptions about a single title.

How a game gets to run:

1. `analyze` reads the `.xex` or `.iso` and finds its functions and Kinect hooks.
2. `recompile` translates the PowerPC code to an x86-64 `.obj` with Cranelift.
3. `link` joins that object with the Rust runtime into a native `.exe`.
4. `run` starts it, with a real Kinect for Xbox 360 or a webcam.

[README.md](README.md) has the commands, options, requirements and the state of each game.

## Where things are

| Path | What it does |
| --- | --- |
| `crates/xex`, `crates/iso`, `crates/lzxd` | Read and decompress game executables, discs and DLC packages |
| `crates/ppc` | Decodes PowerPC, finds functions, switch tables and Kinect hooks |
| `crates/recomp` | Translates PowerPC to x86-64 |
| `crates/cpu` | CPU state, guest memory and the reference interpreter |
| `crates/kernel` | `xboxkrnl` and `xam`: threads, files, language, avatars, Kinect calls |
| `crates/gpu` | Xenos GPU on `wgpu`: commands, shaders, textures, EDRAM |
| `crates/audio`, `crates/input` | XAudio2/XMA2 sound; controllers and keyboard |
| `crates/kinect` | Kinect 360 driver, webcam, pose detection and skeleton tracking |
| `crates/runner` | The `xenrust` command line, the launcher and the Kinect Guide |

## Rules

- **Never commit game files** or anything derived from them: `.iso`, `.xex`, recompiled objects, assets, saves, shader dumps. No proprietary SDK files either.
- Never commit camera recordings: they show the person playing.
- Guest memory is big-endian. Use the `GuestMemory` helpers.
- Read the code you change and everything that calls it. Fix the cause, not the symptom.
- Keep each change small and about one thing. Do not add dependencies for a few lines of code.
- Comments explain why, not what. Mark a known limit with `shortcut: <the limit>, <when to lift it>`.
- Commit messages start with the crate: `gpu: free replaced textures`.

## Test before you open a pull request

Run all three; they must pass with no warnings:

```powershell
cargo fmt --all -- --check
cargo clippy --release --workspace --all-targets
cargo test --release --workspace
```

- A bug fix or new logic comes with a test that fails without the change.
- Two tests, `matches_mediapipe_on_recorded_frames` and `find_models_dir_locates_pose_models`, need the pose models `pose_detector.onnx` and `pose_landmarks_detector.onnx` in `models/`, which is not in git. Without them, only those two may fail.
- GitHub runs the same three checks on every pull request, without those two tests and one of `crates/gpu` that needs `dxcompiler.dll`. It has no Kinect and no games, so it does not replace your own testing.
- Changes to graphics, audio, input or tracking also need a real game run. Test the exact branch you send, not another build that contains the same fix.
- Say plainly what you did not test. Never report a test you did not run.

Then fill in the [pull request template](.github/pull_request_template.md), including which AI model was used. For a good example, read [pull request 1](https://github.com/Chagui68/XenRust/pull/1) by [Stefan (schteff)](https://github.com/schteff): the template follows its structure.

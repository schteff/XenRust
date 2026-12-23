<!--
Please test everything on this exact branch before you open the pull request. See AGENTS.md.

(required)          always fill it in
(if it applies)     fill it in, or write in one line why it does not apply
(optional)          delete the section if you do not need it

This template follows the pull request Stefan (schteff) wrote, a good example to copy:
https://github.com/Chagui68/XenRust/pull/1
-->

## How it was made (required)

**AI model:** <!-- Name and version, and what it did: wrote the code, reviewed it, only the text... "None" if you used no AI. -->

**Human review** (if it applies: code written with AI)

- [ ] A person read and understood all the code
- [ ] A person read part of it (say which part)
- [ ] Only an AI reviewed it

## Problem (required)

<!-- What goes wrong, in which game, and what the player sees. For a new feature: what is missing and who needs it. -->

## Cause (required)

<!-- Why it happens, in the code. For a new feature: write "New feature". -->

## Fix (required)

<!-- What you changed, in a few sentences. -->

**Files changed**

| File | What changed and why |
| --- | --- |
| `path/to/file.rs` | |

## Proof

**Machine (required):** <!-- Graphics card and driver, DirectX 12 or Vulkan, Windows version, rustc version. -->

### 1. Before and after (optional)

<!-- Same measurement without and with your change: FPS, memory, load time, a screenshot. Say how many runs. No game files, and nobody's face without their consent. -->

| | Before | After |
| --- | --- | --- |
| | | |

### 2. Repeating it (if it applies)

<!-- Exact steps or commands so someone else sees the problem and the fix. Say whether it needs a game or a Kinect. -->

### 3. Tests (required)

<!-- Tick only what you did on this exact branch. -->

**How was it checked?**

- [ ] Only by reading the code: nothing was run
- [ ] Automated tests
- [ ] By running a game

**Automated checks**

- [ ] `cargo fmt --all -- --check` is clean
- [ ] `cargo clippy --release --workspace --all-targets` gives no warnings
- [ ] `cargo test --release --workspace`: ___ passed, ___ failed
- [ ] I added or updated a test, and it fails without my change

**In a game:** <!-- Which game, and how long you played. -->

- [ ] With a real Kinect for Xbox 360
- [ ] With a webcam
- [ ] With a controller, keyboard or simulated player
- [ ] DirectX 12
- [ ] Vulkan

### 4. Not tested (required)

<!-- Say it plainly: games, graphics cards or cases you did not try. Also say if you tested another build instead of this branch. -->

## Risk (optional)

<!-- Other games or parts of XenRust this could affect. -->

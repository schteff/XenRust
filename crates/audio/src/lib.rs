//! Native XAudio2 render driver, XMA2 hardware context decoder, and song video frame
//! converter for XenRust (Steps 7.1 & 7.2).

pub mod ffmpeg;
pub mod xma;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

/// Xbox 360 XAudio2 hardware frame geometry: 256 samples x 6 channels (`f32` BE) at 48 kHz.
pub const XAUDIO_SAMPLE_RATE: u32 = 48_000;
pub const XAUDIO_FRAME_SAMPLES: usize = 256;
pub const XAUDIO_CHANNELS: usize = 6;
pub const XAUDIO_FRAME_BYTES: usize = XAUDIO_FRAME_SAMPLES * XAUDIO_CHANNELS * 4;

/// Stereo frames (40 ms at 48 kHz) the host output waits for before it plays, and again after
/// an underrun: the game hands over 256 samples every 5.3 ms, the device takes ~10 ms at a time.
pub const HOST_CUSHION_FRAMES: usize = 1_920;

/// Reads the 48 kHz stereo queue for the host device: waits for a cushion, then resamples
/// linearly to the device rate.
#[derive(Debug)]
pub struct HostReader {
    step: f64,
    frac: f64,
    prev: [f32; 2],
    next: [f32; 2],
    primed: bool,
    /// Times the queue ran dry while playing: each one is an audible gap.
    pub underruns: u64,
}

impl HostReader {
    pub fn new(device_rate: u32) -> Self {
        Self {
            step: f64::from(XAUDIO_SAMPLE_RATE) / f64::from(device_rate.max(1)),
            frac: 0.0,
            prev: [0.0; 2],
            next: [0.0; 2],
            primed: false,
            underruns: 0,
        }
    }

    /// Fills interleaved `out` (`channels` per frame, left and right first, the rest silent).
    pub fn fill(&mut self, q: &mut VecDeque<f32>, out: &mut [f32], channels: usize) {
        let pop = |q: &mut VecDeque<f32>| Some([q.pop_front()?, q.pop_front()?]);
        for frame in out.chunks_mut(channels.max(1)) {
            frame.fill(0.0);
            if !self.primed {
                if q.len() < 2 * HOST_CUSHION_FRAMES {
                    continue;
                }
                self.prev = pop(q).unwrap_or_default();
                self.next = pop(q).unwrap_or_default();
                self.frac = 0.0;
                self.primed = true;
            }
            let t = self.frac as f32;
            for (s, (a, b)) in frame.iter_mut().zip(self.prev.iter().zip(&self.next)) {
                *s = a + (b - a) * t;
            }
            self.frac += self.step;
            while self.frac >= 1.0 {
                self.frac -= 1.0;
                self.prev = self.next;
                match pop(q) {
                    Some(n) => self.next = n,
                    None => {
                        self.primed = false;
                        self.underruns += 1;
                        break;
                    }
                }
            }
        }
    }
}

/// Calls `open` again each time the stream it gave is lost, and until it gives one, `pause` apart.
fn keep_open<S>(pause: Duration, mut open: impl FnMut(Sender<()>) -> Result<S, String>) {
    let mut said = String::new();
    loop {
        let (lost, is_lost) = channel();
        match open(lost) {
            Ok(_stream) => {
                said.clear();
                let _ = is_lost.recv();
            }
            Err(e) if e != said => {
                eprintln!("[audio] no host output: {e}");
                said = e;
            }
            Err(_) => {}
        }
        std::thread::sleep(pause);
    }
}

/// Maximum concurrent hardware XMA2 contexts supported by Xbox 360 (`256`).
pub const MAX_XMA_CONTEXTS: usize = 256;

/// One registered XAudio2 render driver client (game voice engine).
#[derive(Debug, Clone)]
pub struct AudioClient {
    pub id: u32,
    pub callback_guest_addr: u32,
    pub callback_arg: u32,
    pub frames_submitted: u64,
    /// Frames other clients queued that this one has not added its sound to yet.
    behind: usize,
}

/// Shared stereo PCM ring buffer feeding the host audio output device.
#[derive(Debug)]
pub struct AudioSystem {
    clients: Mutex<Vec<AudioClient>>,
    next_client_id: Mutex<u32>,
    /// The client whose callback is running, and the sign that it ended.
    calling: Mutex<Option<u32>>,
    called: Condvar,
    pcm_stereo_queue: Arc<Mutex<VecDeque<f32>>>,
    xma_allocated: Mutex<[bool; MAX_XMA_CONTEXTS]>,
    driver_tic: Mutex<u32>,
    speaker_config: u32,
    /// The XMA registers at `0x7FEA_0000` (ADR-017).
    pub apu: xma::Apu,
    /// Gaps in the host output (`HostReader::underruns`).
    pub host_underruns: Arc<AtomicU64>,
    /// Samples mixed so far in the current second and their peak, then the peak of each
    /// second, to check a run's sound without listening.
    mix_meter: Mutex<(usize, f32, Vec<f32>)>,
    /// The mix as 16-bit stereo, once `record_mix` turns it on.
    mix_recording: Mutex<Option<Vec<i16>>>,
}

impl Default for AudioSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioSystem {
    pub fn new() -> Self {
        Self {
            clients: Mutex::new(Vec::new()),
            next_client_id: Mutex::new(1),
            calling: Mutex::new(None),
            called: Condvar::new(),
            pcm_stereo_queue: Arc::new(Mutex::new(VecDeque::with_capacity(48_000))),
            xma_allocated: Mutex::new([false; MAX_XMA_CONTEXTS]),
            driver_tic: Mutex::new(0),
            speaker_config: 0x0001_0001, // Stereo
            apu: xma::Apu::default(),
            host_underruns: Arc::new(AtomicU64::new(0)),
            mix_meter: Mutex::new((0, 0.0, Vec::new())),
            mix_recording: Mutex::new(None),
        }
    }

    /// Starts keeping the game's stereo mix, for `XENRUST_MIX_WAV`.
    pub fn record_mix(&self) {
        *self.mix_recording.lock().unwrap_or_else(|e| e.into_inner()) = Some(Vec::new());
    }

    /// The mix kept so far (interleaved 16-bit stereo at 48 kHz); empty when not recording.
    pub fn take_mix_recording(&self) -> Vec<i16> {
        let mut r = self.mix_recording.lock().unwrap_or_else(|e| e.into_inner());
        r.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// The loudest stereo sample of each second the game mixed.
    pub fn mix_peaks(&self) -> Vec<f32> {
        self.mix_meter
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .2
            .clone()
    }

    pub const fn speaker_config(&self) -> u32 {
        self.speaker_config
    }

    /// Registers a game XAudio2 render callback (`XAudioRegisterRenderDriverClient`).
    pub fn register_client(&self, callback_guest_addr: u32, callback_arg: u32) -> u32 {
        let mut next = self
            .next_client_id
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let id = *next;
        *next = next.wrapping_add(1).max(1);
        let mut clients = self.clients.lock().unwrap_or_else(|e| e.into_inner());
        clients.push(AudioClient {
            id,
            callback_guest_addr,
            callback_arg,
            frames_submitted: 0,
            behind: 0,
        });
        id
    }

    /// Hands the callback and r3 argument of each registered client to `call`, for the audio
    /// thread to run.
    pub fn call_clients(&self, mut call: impl FnMut(u32, u32)) {
        let ids: Vec<u32> = (self.clients.lock().unwrap_or_else(|e| e.into_inner()))
            .iter()
            .map(|c| c.id)
            .collect();
        for id in ids {
            let mut calling = self.calling.lock().unwrap_or_else(|e| e.into_inner());
            let client = (self.clients.lock().unwrap_or_else(|e| e.into_inner()))
                .iter()
                .find(|c| c.id == id)
                .map(|c| (c.callback_guest_addr, c.callback_arg));
            let Some((callback, arg)) = client else {
                continue;
            };
            *calling = Some(id);
            drop(calling);
            call(callback, arg);
            *self.calling.lock().unwrap_or_else(|e| e.into_inner()) = None;
            self.called.notify_all();
        }
    }

    /// Unregisters a client (`XAudioUnregisterRenderDriverClient`). Its callback does not run
    /// after this: the game frees what it uses. A callback that never ends is left after 1 s.
    pub fn unregister_client(&self, client_id: u32) -> bool {
        let found = {
            let mut clients = self.clients.lock().unwrap_or_else(|e| e.into_inner());
            let before = clients.len();
            clients.retain(|c| c.id != client_id);
            clients.len() != before
        };
        let calling = self.calling.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self
            .called
            .wait_timeout_while(calling, Duration::from_secs(1), |c| *c == Some(client_id));
        found
    }

    /// Submits one 6-channel x 256-sample big-endian `f32` XAudio2 frame, downmixing 5.1 -> stereo.
    /// Clients play at the same time: a frame is added to the one another client already queued
    /// for the same tick (Kinect Sports has two clients, one of them mostly silent).
    pub fn submit_render_frame(&self, client_id: u32, frame_be_bytes: &[u8]) {
        if frame_be_bytes.len() < XAUDIO_FRAME_BYTES {
            return;
        }
        // Xbox 360 XAudio2 layout: 6 channel planes of 256 BE floats (FL, FR, C, LFE, BL, BR)
        // or interleaved depending on title; downmix planar 6x256 cleanly into stereo pairs.
        let mut samples = [0.0f32; XAUDIO_FRAME_SAMPLES * XAUDIO_CHANNELS];
        for (i, chunk) in frame_be_bytes[..XAUDIO_FRAME_BYTES]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            samples[i] = f32::from_bits(u32::from_be_bytes(*chunk));
        }

        let mut q = self
            .pcm_stereo_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut peak = 0.0f32;
        let mut recording = self.mix_recording.lock().unwrap_or_else(|e| e.into_inner());
        // Cap latency at ~200 ms (48000 * 2 * 0.2 = 19200 floats).
        while q.len() > 19_200 {
            let _ = q.pop_front();
            let _ = q.pop_front();
        }
        const FRAME: usize = 2 * XAUDIO_FRAME_SAMPLES;
        let mut clients = self.clients.lock().unwrap_or_else(|e| e.into_inner());
        let client = clients.iter().position(|c| c.id == client_id);
        // Frames already played are gone: a client that stalled joins the oldest one still queued.
        let behind = client.map_or(0, |i| clients[i].behind.min(q.len() / FRAME));
        if behind == 0 {
            let end = q.len() + FRAME;
            q.resize(end, 0.0);
            if let Some(r) = recording.as_mut() {
                r.resize(r.len() + FRAME, 0);
            }
            for c in clients.iter_mut() {
                c.behind += 1;
            }
        }
        if let Some(i) = client {
            clients[i].behind = behind.saturating_sub(1);
            clients[i].frames_submitted += 1;
        }
        let back = behind.max(1) * FRAME;
        let at = q.len() - back;
        for s in 0..XAUDIO_FRAME_SAMPLES {
            let fl = samples[s];
            let fr = samples[XAUDIO_FRAME_SAMPLES + s];
            let c = samples[2 * XAUDIO_FRAME_SAMPLES + s];
            let bl = samples[4 * XAUDIO_FRAME_SAMPLES + s];
            let br = samples[5 * XAUDIO_FRAME_SAMPLES + s];
            let side = [fl + 0.707 * c + 0.5 * bl, fr + 0.707 * c + 0.5 * br];
            for (i, v) in side.into_iter().enumerate() {
                let out = &mut q[at + 2 * s + i];
                *out = (*out + v).clamp(-1.0, 1.0);
                peak = peak.max(out.abs());
                // A recording started later than the queued frame has no room for it.
                if let Some(r) = recording.as_mut()
                    && let Some(at) = r.len().checked_sub(back)
                {
                    r[at + 2 * s + i] = (*out * 32767.0) as i16;
                }
            }
        }
        let mut m = self.mix_meter.lock().unwrap_or_else(|e| e.into_inner());
        if behind == 0 {
            m.0 += XAUDIO_FRAME_SAMPLES;
        }
        m.1 = m.1.max(peak);
        if m.0 >= 48_000 {
            let second_peak = m.1;
            m.2.push(second_peak);
            (m.0, m.1) = (m.0 - 48_000, 0.0);
        }

        let mut tic = self.driver_tic.lock().unwrap_or_else(|e| e.into_inner());
        *tic = tic.wrapping_add(1);
    }

    /// Drains interleaved stereo `f32` samples for host playback or verification.
    pub fn drain_stereo_pcm(&self, out: &mut [f32]) -> usize {
        let mut q = self
            .pcm_stereo_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut n = 0;
        for slot in out.iter_mut() {
            if let Some(v) = q.pop_front() {
                *slot = v;
                n += 1;
            } else {
                *slot = 0.0;
            }
        }
        n
    }

    pub fn driver_tic(&self) -> u32 {
        *self.driver_tic.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Plays the mix on the host's default device (WASAPI on Windows via `cpal`) from a thread of
    /// its own, which opens the device again when it is lost, or waits for one to be there.
    pub fn start_host_output(&self) {
        let queue = Arc::clone(&self.pcm_stereo_queue);
        let underruns = Arc::clone(&self.host_underruns);
        let _ = std::thread::Builder::new()
            .name("xenrust-sound-out".into())
            .spawn(move || {
                keep_open(Duration::from_millis(500), |lost| {
                    Self::open_host_output(&queue, &underruns, lost)
                });
            });
    }

    /// A stream that drains the stereo ring buffer, and says on `lost` when it can't go on.
    fn open_host_output(
        queue: &Arc<Mutex<VecDeque<f32>>>,
        underruns: &Arc<AtomicU64>,
        lost: Sender<()>,
    ) -> Result<cpal::Stream, String> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| "no host audio output device found".to_string())?;
        let config = device.default_output_config().map_err(|e| e.to_string())?;
        let channels = usize::from(config.channels());
        let rate = config.sample_rate().0;
        eprintln!("[audio] host output: {rate} Hz, {channels} channels");
        let (queue, underruns) = (Arc::clone(queue), Arc::clone(underruns));
        // Sound from while there was no device would only delay what comes now.
        queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let mut reader = HostReader::new(rate);
        let mut lost = Some(lost);
        let stream = device
            .build_output_stream(
                &config.into(),
                move |data: &mut [f32], _| {
                    let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
                    reader.fill(&mut q, data, channels);
                    underruns.store(reader.underruns, Ordering::Relaxed);
                },
                move |err| {
                    // Only the first: ALSA can go on reporting it without end.
                    if let Some(lost) = lost.take() {
                        eprintln!("[audio] host output lost: {err}");
                        let _ = lost.send(());
                    }
                },
                None,
            )
            .map_err(|e| e.to_string())?;
        stream.play().map_err(|e| e.to_string())?;
        Ok(stream)
    }

    /// Allocates one of the 256 hardware XMA2 context indices (`XMACreateContext`).
    pub fn alloc_xma_context(&self) -> Option<u32> {
        let mut slots = self.xma_allocated.lock().unwrap_or_else(|e| e.into_inner());
        for (i, used) in slots.iter_mut().enumerate() {
            if !*used {
                *used = true;
                return Some(i as u32);
            }
        }
        None
    }

    /// Releases a previously allocated XMA2 context (`XMAReleaseContext`).
    pub fn free_xma_context(&self, idx: u32) {
        let mut slots = self.xma_allocated.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = slots.get_mut(idx as usize) {
            *slot = false;
        }
    }
}

/// Detected song video container formats used in Xbox 360 titles (Just Dance 2015 uses Bink/WMV).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoFormat {
    Bink1,
    Bink2,
    WmvAsf,
    Unknown,
}

/// Identifies a video stream header from its magic bytes.
pub fn detect_video_format(header: &[u8]) -> VideoFormat {
    if header.len() >= 4 {
        match &header[0..4] {
            b"BIKi" | b"BIKb" | b"BIKf" | b"BIKg" | b"BIKh" => return VideoFormat::Bink1,
            b"KB2i" | b"KB2j" | b"KB2k" | b"KB2n" => return VideoFormat::Bink2,
            [0x30, 0x26, 0xB2, 0x75] => return VideoFormat::WmvAsf,
            _ => {}
        }
    }
    VideoFormat::Unknown
}

/// Converts a YUV420p video frame (BT.601) into tightly packed RGBA8 pixels for `wgpu` upload.
pub fn yuv420p_to_rgba8(
    width: usize,
    height: usize,
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
) -> Vec<u8> {
    let mut rgba = vec![0u8; width * height * 4];
    let uv_w = width.div_ceil(2);
    for y in 0..height {
        for x in 0..width {
            let y_val = f32::from(y_plane[y * width + x]);
            let uv_idx = (y / 2) * uv_w + (x / 2);
            let u_val = f32::from(u_plane[uv_idx]) - 128.0;
            let v_val = f32::from(v_plane[uv_idx]) - 128.0;
            let r = (y_val + 1.402 * v_val).clamp(0.0, 255.0) as u8;
            let g = (y_val - 0.344_136 * u_val - 0.714_136 * v_val).clamp(0.0, 255.0) as u8;
            let b = (y_val + 1.772 * u_val).clamp(0.0, 255.0) as u8;
            let dst = (y * width + x) * 4;
            rgba[dst] = r;
            rgba[dst + 1] = g;
            rgba[dst + 2] = b;
            rgba[dst + 3] = 255;
        }
    }
    rgba
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unregistering_a_client_waits_for_its_callback() {
        let audio = AudioSystem::new();
        let id = audio.register_client(1, 2);
        let ended = std::sync::atomic::AtomicBool::new(false);
        let (started, start) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(|| {
                audio.call_clients(|_, _| {
                    started.send(()).expect("test thread");
                    std::thread::sleep(Duration::from_millis(50));
                    ended.store(true, Ordering::Release);
                });
            });
            start.recv().expect("callback");
            assert!(audio.unregister_client(id));
            assert!(ended.load(Ordering::Acquire), "still running");
        });
        audio.call_clients(|_, _| panic!("called after it was unregistered"));
    }

    #[test]
    fn xaudio_downmixes_be_frame_and_drains_stereo() {
        let audio = AudioSystem::new();
        let id = audio.register_client(0x8200_1000, 0x1000);
        let mut frame = vec![0u8; XAUDIO_FRAME_BYTES];
        // Write 0.5 to FL channel (plane 0) and 0.25 to FR channel (plane 1)
        for s in 0..XAUDIO_FRAME_SAMPLES {
            frame[s * 4..s * 4 + 4].copy_from_slice(&0.5f32.to_be_bytes());
            let fr_off = (XAUDIO_FRAME_SAMPLES + s) * 4;
            frame[fr_off..fr_off + 4].copy_from_slice(&0.25f32.to_be_bytes());
        }
        audio.submit_render_frame(id, &frame);
        assert_eq!(audio.driver_tic(), 1);
        let mut out = [0.0f32; 8];
        let n = audio.drain_stereo_pcm(&mut out);
        assert_eq!(n, 8);
        assert!((out[0] - 0.5).abs() < 1e-6);
        assert!((out[1] - 0.25).abs() < 1e-6);
        assert!(audio.unregister_client(id));
    }

    #[test]
    fn two_clients_are_mixed_into_the_same_frames_not_queued_one_after_the_other() {
        let audio = AudioSystem::new();
        let a = audio.register_client(0x8200_1000, 0x1000);
        let b = audio.register_client(0x8200_2000, 0x2000);
        let frame = |v: f32| {
            let mut f = vec![0u8; XAUDIO_FRAME_BYTES];
            for s in f[..XAUDIO_FRAME_SAMPLES * 4].as_chunks_mut::<4>().0 {
                *s = v.to_be_bytes();
            }
            f
        };
        audio.record_mix();
        for _ in 0..2 {
            audio.submit_render_frame(a, &frame(0.5));
            audio.submit_render_frame(b, &frame(0.25));
        }
        let mut out = vec![9.0f32; 4 * XAUDIO_FRAME_SAMPLES + 2];
        let n = audio.drain_stereo_pcm(&mut out);
        assert_eq!(
            n,
            4 * XAUDIO_FRAME_SAMPLES,
            "two ticks are two frames of sound"
        );
        assert!(out[..n].chunks(2).all(|f| f == [0.75, 0.0]));
        assert_eq!(audio.take_mix_recording().len(), n);

        // A client that stops does not hold the other back, and joins at the newest sound.
        for _ in 0..500 {
            audio.submit_render_frame(a, &frame(0.5));
        }
        audio.drain_stereo_pcm(&mut vec![0.0; 48_000]);
        audio.submit_render_frame(a, &frame(0.5));
        audio.submit_render_frame(b, &frame(0.25));
        let n = audio.drain_stereo_pcm(&mut out);
        assert_eq!((n, out[0]), (2 * XAUDIO_FRAME_SAMPLES, 0.75));
    }

    #[test]
    fn the_mix_peak_is_kept_for_each_second() {
        let audio = AudioSystem::new();
        let silent = vec![0u8; XAUDIO_FRAME_BYTES];
        let mut loud = silent.clone();
        loud[..4].copy_from_slice(&(-0.5f32).to_be_bytes());
        // 188 frames of 256 samples pass one second at 48 kHz.
        for _ in 0..188 {
            audio.submit_render_frame(1, &silent);
        }
        for _ in 0..188 {
            audio.submit_render_frame(1, &loud);
        }
        assert_eq!(audio.mix_peaks(), [0.0, 0.5]);
    }

    #[test]
    fn a_recorded_mix_is_16_bit_stereo() {
        let audio = AudioSystem::new();
        let mut frame = vec![0u8; XAUDIO_FRAME_BYTES];
        frame[..4].copy_from_slice(&0.5f32.to_be_bytes());
        audio.submit_render_frame(1, &frame);
        assert!(audio.take_mix_recording().is_empty(), "off by default");
        audio.record_mix();
        audio.submit_render_frame(1, &frame);
        let pcm = audio.take_mix_recording();
        assert_eq!(pcm.len(), 2 * XAUDIO_FRAME_SAMPLES);
        assert_eq!(&pcm[..3], &[16383, 0, 0]);
    }

    #[test]
    fn a_lost_sound_device_is_opened_again() {
        struct Stream(Sender<&'static str>);
        impl Drop for Stream {
            fn drop(&mut self) {
                let _ = self.0.send("closed");
            }
        }
        let (say, said) = channel();
        std::thread::spawn(move || {
            let (mut tries, mut kept) = (0, Vec::new());
            keep_open(Duration::from_millis(1), |lost| {
                tries += 1;
                if tries == 2 {
                    let _ = say.send("no device");
                    return Err("no device".into());
                }
                let _ = say.send("open");
                if tries == 1 {
                    let _ = lost.send(());
                }
                kept.push(lost); // the last one plays on
                Ok(Stream(say.clone()))
            });
        });
        let next = || said.recv_timeout(Duration::from_secs(5)).expect("in time");
        assert_eq!(
            [(); 4].map(|()| next()),
            ["open", "closed", "no device", "open"]
        );
        let more = said.recv_timeout(Duration::from_millis(50));
        assert!(more.is_err(), "a stream that plays is left alone: {more:?}");
    }

    fn ramp(frames: usize) -> VecDeque<f32> {
        (0..frames).flat_map(|i| [i as f32, -(i as f32)]).collect()
    }

    #[test]
    fn host_reader_waits_for_a_cushion_before_playing() {
        let mut reader = HostReader::new(48_000);
        let mut q = ramp(HOST_CUSHION_FRAMES - 1);
        let mut out = [1.0f32; 64];
        reader.fill(&mut q, &mut out, 2);
        assert!(
            out.iter().all(|&s| s == 0.0),
            "silence while the cushion fills"
        );
        assert_eq!(q.len(), 2 * (HOST_CUSHION_FRAMES - 1), "nothing consumed");
    }

    #[test]
    fn host_reader_passes_48khz_through_and_fills_extra_channels_with_silence() {
        let mut reader = HostReader::new(48_000);
        let mut q = ramp(HOST_CUSHION_FRAMES + 100);
        let mut out = [9.0f32; 4 * 100];
        reader.fill(&mut q, &mut out, 4);
        for (i, f) in out.chunks(4).enumerate() {
            assert_eq!(f, [i as f32, -(i as f32), 0.0, 0.0]);
        }
    }

    #[test]
    fn host_reader_resamples_to_44100_without_dropping_the_stream_rate() {
        let mut reader = HostReader::new(44_100);
        let mut q = ramp(HOST_CUSHION_FRAMES + 2_000);
        let before = q.len() / 2;
        let mut out = vec![0.0f32; 2 * 1_470];
        reader.fill(&mut q, &mut out, 2);
        // 1,470 frames at 44.1 kHz are 1,600 frames of the 48 kHz stream.
        let used = before - q.len() / 2;
        assert!((1_599..=1_602).contains(&used), "consumed {used}");
        // Linear interpolation of the ramp: output frame k sits at input position k * 48/44.1.
        let k = 1_000;
        let want = k as f32 * 48_000.0 / 44_100.0;
        assert!((out[2 * k] - want).abs() < 1e-2, "{} vs {want}", out[2 * k]);
    }

    #[test]
    fn host_reader_goes_silent_on_underrun_and_waits_for_the_cushion_again() {
        let mut reader = HostReader::new(48_000);
        let mut q = ramp(HOST_CUSHION_FRAMES + 10);
        let mut out = [1.0f32; 2 * (HOST_CUSHION_FRAMES + 40)];
        reader.fill(&mut q, &mut out, 2);
        assert!(
            out[2 * (HOST_CUSHION_FRAMES + 20)..]
                .iter()
                .all(|&s| s == 0.0)
        );
        q.extend(ramp(10));
        let mut again = [1.0f32; 8];
        reader.fill(&mut q, &mut again, 2);
        assert!(
            again.iter().all(|&s| s == 0.0),
            "a short refill waits for the cushion"
        );
        assert_eq!(q.len(), 20);
        assert_eq!(reader.underruns, 1);
    }

    #[test]
    fn xma_context_allocation_reuses_freed_slots() {
        let audio = AudioSystem::new();
        let idx = audio.alloc_xma_context().expect("alloc slot 0");
        assert_eq!(idx, 0);
        audio.free_xma_context(idx);
        assert_eq!(audio.alloc_xma_context(), Some(0));
    }

    #[test]
    fn video_format_detection_and_yuv420p_conversion() {
        assert_eq!(detect_video_format(b"BIKi\x00\x00"), VideoFormat::Bink1);
        assert_eq!(detect_video_format(b"KB2i\x00\x00"), VideoFormat::Bink2);
        assert_eq!(
            detect_video_format(&[0x30, 0x26, 0xB2, 0x75, 0x8E]),
            VideoFormat::WmvAsf
        );
        // Pure neutral white Y=255, U=128, V=128 -> RGBA (255,255,255,255)
        let rgba = yuv420p_to_rgba8(2, 2, &[255; 4], &[128], &[128]);
        assert_eq!(&rgba[0..4], &[255, 255, 255, 255]);
    }
}

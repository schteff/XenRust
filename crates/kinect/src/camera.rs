//! Webcam capture, copied from the Just Dance 2015 bridge: 640x480 RGB frames as the camera
//! delivers them (not mirrored), each with the moment it arrived.

use std::error::Error;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType};
use nokhwa::{Buffer, Camera};

use crate::pose::{HEIGHT, WIDTH};

/// The newest frame the camera thread took and when it arrived, until read() takes it.
type Slot = Arc<(Mutex<Option<(Instant, Result<Buffer, String>)>>, Condvar)>;

pub struct Webcam {
    slot: Slot,
}

/// One camera frame: 640x480 RGB, and when the camera thread received it (for latency).
pub struct CameraFrame {
    pub rgb: Vec<u8>,
    pub arrived: Instant,
}

/// One camera device reported by the host OS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebcamInfo {
    pub index: u32,
    pub name: String,
}

/// Enumerates connected webcams without starting any capture stream.
pub fn list_webcams() -> Vec<WebcamInfo> {
    let Ok(devs) = nokhwa::query(nokhwa::utils::ApiBackend::Auto) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (fallback_idx, dev) in devs.into_iter().enumerate() {
        let index = match dev.index() {
            CameraIndex::Index(i) => *i,
            CameraIndex::String(_) => fallback_idx as u32,
        };
        let name = dev.human_name();
        out.push(WebcamInfo {
            index,
            name: if name.trim().is_empty() {
                format!("Webcam #{index}")
            } else {
                name
            },
        });
    }
    out
}

/// Opens camera `index` at 640x480 30 FPS in the first pixel format it offers there,
/// else at whatever it offers (frames are then resized).
fn open_camera(index: u32) -> Result<Camera, String> {
    let wanted = [FrameFormat::MJPEG, FrameFormat::YUYV, FrameFormat::NV12].map(|f| {
        RequestedFormatType::Closest(CameraFormat::new_from(WIDTH as u32, HEIGHT as u32, f, 30))
    });
    let mut last = None;
    for req in wanted
        .into_iter()
        .chain([RequestedFormatType::AbsoluteHighestFrameRate])
    {
        match Camera::new(
            CameraIndex::Index(index),
            RequestedFormat::new::<RgbFormat>(req),
        ) {
            Ok(mut cam) => {
                cam.open_stream().map_err(|e| e.to_string())?;
                return Ok(cam);
            }
            Err(e) => last = Some(e),
        }
    }
    Err(format!(
        "unable to open camera index {index}: {}",
        last.expect("tried at least once")
    ))
}

impl Webcam {
    /// Opens camera `index` on a thread of its own, which takes every frame as it comes in
    /// and keeps only the newest. When pose estimation is slower than the camera (Xenia
    /// busy), the driver otherwise queues ~4 frames and the game gets the motion ~130 ms late.
    pub fn open(index: u32) -> Result<Self, Box<dyn Error>> {
        let slot = Slot::default();
        let (opened, result) = mpsc::channel();
        let s = slot.clone();
        // shortcut: the camera is never dropped. nokhwa 0.10.11's MediaFoundationDevice::drop
        // shuts Media Foundation and COM down before its source reader is released, which
        // crashes at exit when a window (--preview) pumps messages. The thread never ends,
        // so the camera lives until the process ends; end it if nokhwa fixes the order. One that
        // was unplugged is forgotten, not dropped, for the same reason.
        std::thread::spawn(move || {
            let mut cam = match open_camera(index) {
                Ok(cam) => cam,
                Err(e) => return opened.send(Err(e)).unwrap_or(()),
            };
            opened.send(Ok(())).unwrap_or(());
            let name = cam.info().human_name();
            let mut failing = None;
            loop {
                let frame = cam.frame().map_err(|e| e.to_string());
                let arrived = Instant::now();
                let failed = frame.is_err();
                let (m, cv) = &*s;
                *m.lock().unwrap() = Some((arrived, frame));
                cv.notify_one();
                if !failed {
                    failing = None;
                    continue;
                }
                std::thread::sleep(Duration::from_millis(30)); // a dead camera must not spin
                if failing.get_or_insert(arrived).elapsed() < Duration::from_secs(2) {
                    continue;
                }
                failing = None; // the next try in 2 s
                // Its own name: while it is away, `index` may be another camera.
                if let Some(back) = list_webcams().into_iter().find(|c| c.name == name)
                    && let Ok(again) = open_camera(back.index)
                {
                    std::mem::forget(std::mem::replace(&mut cam, again));
                }
            }
        });
        result.recv().map_err(|_| "camera thread ended")??;
        Ok(Webcam { slot })
    }

    /// Newest frame as 640x480 RGB (blocks until the camera delivers one not read yet).
    pub fn read(&mut self) -> Result<CameraFrame, Box<dyn Error>> {
        let (m, cv) = &*self.slot;
        let (arrived, frame) = cv
            .wait_while(m.lock().map_err(|_| "camera thread died")?, |f| f.is_none())
            .map_err(|_| "camera thread died")?
            .take()
            .expect("waited for a frame");
        let img = frame?.decode_image::<RgbFormat>()?;
        let (w, h) = (img.width() as usize, img.height() as usize);
        let rgb = if (w, h) == (WIDTH, HEIGHT) {
            img.into_raw()
        } else {
            resize(img.as_raw(), w, h)
        };
        Ok(CameraFrame { rgb, arrived })
    }
}

/// Bilinear resize to 640x480 with pixel-centre alignment, like cv2.INTER_LINEAR.
fn resize(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; WIDTH * HEIGHT * 3];
    let coord = |d: usize, from: usize, to: usize| {
        let s = ((d as f32 + 0.5) * from as f32 / to as f32 - 0.5).clamp(0.0, (from - 1) as f32);
        let i = (s as usize).min(from.saturating_sub(2));
        (i, s - i as f32)
    };
    for y in 0..HEIGHT {
        let (y0, fy) = coord(y, h, HEIGHT);
        let y1 = (y0 + 1).min(h - 1);
        for x in 0..WIDTH {
            let (x0, fx) = coord(x, w, WIDTH);
            let x1 = (x0 + 1).min(w - 1);
            for c in 0..3 {
                let p = |xx: usize, yy: usize| f32::from(src[(yy * w + xx) * 3 + c]);
                let top = p(x0, y0) + (p(x1, y0) - p(x0, y0)) * fx;
                let bot = p(x0, y1) + (p(x1, y1) - p(x0, y1)) * fx;
                out[(y * WIDTH + x) * 3 + c] = (top + (bot - top) * fy).round() as u8;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_keeps_flat_colour_and_edges() {
        let (w, h) = (1280, 720);
        let mut src = vec![0u8; w * h * 3];
        src.as_chunks_mut::<3>().0.fill([10, 200, 99]);
        let out = resize(&src, w, h);
        assert_eq!(out.len(), WIDTH * HEIGHT * 3);
        assert!(out.as_chunks::<3>().0.iter().all(|p| *p == [10, 200, 99]));
        // a tiny source (2x2) must not index out of bounds
        assert_eq!(
            resize(&[0, 0, 0, 255, 255, 255, 0, 0, 0, 255, 255, 255], 2, 2)[..3],
            [0, 0, 0]
        );
    }

    /// Needs a webcam: a reader slower than the camera (Xenia busy) must get the newest
    /// frame, not one that waited in a queue. Waiting in read() ~0 ms every time means
    /// queued, old frames.
    #[test]
    #[ignore]
    fn slow_reader_gets_fresh_frames() {
        let mut cam = Webcam::open(0).unwrap();
        for _ in 0..10 {
            cam.read().unwrap();
        }
        let mut waits: Vec<f32> = (0..60)
            .map(|_| {
                std::thread::sleep(std::time::Duration::from_millis(45));
                let t = std::time::Instant::now();
                cam.read().unwrap();
                t.elapsed().as_secs_f32() * 1000.0
            })
            .collect();
        waits.sort_by(f32::total_cmp);
        println!(
            "read() wait ms: p10 {:.1} median {:.1} p90 {:.1}",
            waits[6], waits[30], waits[54]
        );
        // Frames already waiting: read back to back until one has to be waited for.
        let backlog = (0..30)
            .take_while(|_| {
                let t = std::time::Instant::now();
                cam.read().unwrap();
                t.elapsed().as_millis() < 10
            })
            .count();
        println!("frames waiting: {backlog} (~{} ms old)", backlog * 33);
        assert!(backlog <= 1, "the camera hands over queued frames");
    }
}

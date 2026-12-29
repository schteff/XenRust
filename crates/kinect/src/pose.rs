//! BlazePose on ONNX Runtime: a port of MediaPipe v1.3.0's PoseLandmarker graph in VIDEO
//! mode, so the Rust bridge gets the landmarks the Python bridge got from `mediapipe`.
//! Each step names the MediaPipe calculator it reproduces; the models are the ones inside
//! `pose_landmarker_full.task`, converted by `tools/convert_pose_models.py` in the Just Dance
//! 2015 project (Native-port\Just Dance 2015\models), whose bridge this file is copied from.

use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::value::TensorRef;

pub const WIDTH: usize = 640;
pub const HEIGHT: usize = 480;

/// One image landmark: x, y normalized to the frame, z relative depth, visibility 0..1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Landmark {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub visibility: f32,
}

/// One detected person: 33 image landmarks and 33 world landmarks (metres, origin mid-hip, y down).
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    pub image: [Landmark; 33],
    pub world: [[f32; 3]; 33],
}

const IMG_W: f32 = WIDTH as f32;
const IMG_H: f32 = HEIGHT as f32;
const DET: usize = 224; // detector input
const LM: usize = 256; // landmark model input
const HM: usize = 64; // landmark heatmap size
const NUM_BOXES: usize = 2254;
const NUM_LANDMARKS: usize = 39; // 33 pose + 2 auxiliary (next-frame ROI) + 4 unused
// PoseLandmarkerOptions of the Python bridge, and the graph default for suppression
const MIN_DETECTION: f32 = 0.4;
const MIN_PRESENCE: f32 = 0.4;
const MIN_TRACKING: f32 = 0.4;
const MIN_SUPPRESSION: f32 = 0.5;

/// A wrist the landmark model marks at least this clearly needs no closer look (0 to 1).
const CLEAR: f32 = 0.8;
/// An arm taken from the closer look stays there until the other look marks its wrist this much
/// more clearly, so that it doesn't go back and forth.
const KEEP_CLOSER: f32 = 0.1;
/// Closer looks stop when a picture would take this many milliseconds with them, on average over the
/// last pictures: the camera's next one comes after 33, and the skeleton is still to be made.
const TOO_LATE: f32 = 30.0;
/// They start again when it would take less than this. The arms are not in quite the same place in
/// the two looks, so going back and forth between them would make the arms shake.
const IN_TIME: f32 = 25.0;
/// The most milliseconds one picture counts for, so that a second of loading doesn't stop them.
const ONE_PICTURE: f32 = 100.0;
/// The closer look found someone else if a shoulder is further than this from where the look at
/// the whole person has it, in torso lengths. For the same person it is mostly 0.05.
const SAME_SHOULDER: f32 = 0.5;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// NormalizedRect: centre and size relative to the frame, rotation in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub xc: f32,
    pub yc: f32,
    pub w: f32,
    pub h: f32,
    pub rot: f32,
}

impl Rect {
    /// (xmin, ymin, w, h), rotation ignored (AssociationNormRectCalculator::GetRectangle).
    fn bbox(&self) -> [f32; 4] {
        let half = |c: f32, s: f32| (f64::from(c) - f64::from(s) / 2.0) as f32;
        [half(self.xc, self.w), half(self.yc, self.h), self.w, self.h]
    }
}

/// Rectangle_f intersection over union, as NMS and the ROI association compute it.
fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let (ax1, ay1, bx1, by1) = (a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]);
    let empty = |r: [f32; 4]| r[2] < 0.0 || r[3] < 0.0;
    if empty(a) || empty(b) || bx1 < a[0] || ax1 < b[0] || by1 < a[1] || ay1 < b[1] {
        return 0.0;
    }
    let inter = (ax1.min(bx1) - a[0].max(b[0])) * (ay1.min(by1) - a[1].max(b[1]));
    let union = a[2] * a[3] + b[2] * b[3] - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn normalize_radians(a: f32) -> f32 {
    use std::f64::consts::PI;
    let a = f64::from(a);
    (a - 2.0 * PI * ((a + PI) / (2.0 * PI)).floor()) as f32
}

/// AlignmentPointsRectsCalculator (centre kp0, scale kp1, target 90 degrees) followed by
/// RectTransformationCalculator (square_long, scale 1.25).
fn align_rect(kp0: [f32; 2], kp1: [f32; 2]) -> Rect {
    let (x0, y0) = (kp0[0] * IMG_W, kp0[1] * IMG_H);
    let (x1, y1) = (kp1[0] * IMG_W, kp1[1] * IMG_H);
    let size = (f64::from(((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0)).sqrt()) * 2.0) as f32;
    let target = (std::f64::consts::PI * 90.0 / 180.0) as f32;
    let rot = normalize_radians(target - (-(y1 - y0)).atan2(x1 - x0));
    let long = (size / IMG_W * IMG_W).max(size / IMG_H * IMG_H);
    Rect {
        xc: x0 / IMG_W,
        yc: y0 / IMG_H,
        w: long / IMG_W * 1.25,
        h: long / IMG_H * 1.25,
        rot,
    }
}

/// `round_ties_even` for |v| < 2^51. Without SSE4.1 at build time that is a library call, and two
/// per pixel took most of [`warp`]'s time.
#[inline]
fn round_even(v: f64) -> i64 {
    // 1.5 * 2^52: the sum's last mantissa bit is worth 1, so the addition itself rounds.
    const SHIFT: f64 = 6_755_399_441_055_744.0;
    (v + SHIFT).to_bits() as i64 - SHIFT.to_bits() as i64
}

#[inline]
fn sample_rgb(rgb: &[u8], x: i64, y: i64, replicate: bool) -> [i64; 3] {
    let (w, h) = (WIDTH as i64, HEIGHT as i64);
    let (x, y) = if replicate {
        (x.clamp(0, w - 1), y.clamp(0, h - 1))
    } else if x < 0 || y < 0 || x >= w || y >= h {
        return [0, 0, 0];
    } else {
        (x, y)
    };
    let i = (y as usize * WIDTH + x as usize) * 3;
    [
        i64::from(rgb[i]),
        i64::from(rgb[i + 1]),
        i64::from(rgb[i + 2]),
    ]
}

/// ImageToTensorOpenCvConverter: corners of the rotated ROI (pixels: cx, cy, w, h, rad) ->
/// warpPerspective INTER_LINEAR to size x size RGB u8 -> convertTo(scale, offset), as NCHW.
fn warp(
    rgb: &[u8],
    roi: [f32; 5],
    size: usize,
    replicate: bool,
    scale: f32,
    offset: f32,
) -> Vec<f32> {
    let [cx, cy, w, h, rot] = roi;
    // cv::RotatedRect::points; destination corners are p1 (0,0), p2 (size,0), p0 (0,size)
    let ang = f64::from(rot * 180.0 / std::f32::consts::PI).to_radians();
    let (b, a) = (ang.cos() as f32 * 0.5, ang.sin() as f32 * 0.5);
    let p0 = [cx - a * h - b * w, cy + b * h - a * w];
    let p1 = [cx + a * h - b * w, cy - b * h - a * w];
    let p2 = [2.0 * cx - p0[0], 2.0 * cy - p0[1]];
    let s = size as f64;
    let du = [f64::from(p2[0] - p1[0]) / s, f64::from(p2[1] - p1[1]) / s];
    let dv = [f64::from(p0[0] - p1[0]) / s, f64::from(p0[1] - p1[1]) / s];
    let plane = size * size;
    let mut out = vec![0f32; 3 * plane];
    let (r_out, gb_out) = out.split_at_mut(plane);
    let (g_out, b_out) = gb_out.split_at_mut(plane);
    let (w_lim, h_lim) = (WIDTH as i64 - 1, HEIGHT as i64 - 1);
    let row_stride = WIDTH * 3;
    for v in 0..size {
        let base_x = f64::from(p1[0]) + v as f64 * dv[0];
        let base_y = f64::from(p1[1]) + v as f64 * dv[1];
        let dst_row = v * size;
        for u in 0..size {
            let sx = base_x + u as f64 * du[0];
            let sy = base_y + u as f64 * du[1];
            // OpenCV fixed point: source position in 1/32 px, 15-bit bilinear weights
            let (xq, yq) = (round_even(sx * 32.0), round_even(sy * 32.0));
            let (x0, y0, ax, ay) = (xq >> 5, yq >> 5, xq & 31, yq & 31);
            let w00 = (32 - ax) * (32 - ay);
            let w10 = ax * (32 - ay);
            let w01 = (32 - ax) * ay;
            let w11 = ax * ay;
            let (p00, p10, p01, p11) = if x0 >= 0 && x0 < w_lim && y0 >= 0 && y0 < h_lim {
                let i00 = y0 as usize * row_stride + x0 as usize * 3;
                let i01 = i00 + row_stride;
                (
                    [
                        i64::from(rgb[i00]),
                        i64::from(rgb[i00 + 1]),
                        i64::from(rgb[i00 + 2]),
                    ],
                    [
                        i64::from(rgb[i00 + 3]),
                        i64::from(rgb[i00 + 4]),
                        i64::from(rgb[i00 + 5]),
                    ],
                    [
                        i64::from(rgb[i01]),
                        i64::from(rgb[i01 + 1]),
                        i64::from(rgb[i01 + 2]),
                    ],
                    [
                        i64::from(rgb[i01 + 3]),
                        i64::from(rgb[i01 + 4]),
                        i64::from(rgb[i01 + 5]),
                    ],
                )
            } else {
                (
                    sample_rgb(rgb, x0, y0, replicate),
                    sample_rgb(rgb, x0 + 1, y0, replicate),
                    sample_rgb(rgb, x0, y0 + 1, replicate),
                    sample_rgb(rgb, x0 + 1, y0 + 1, replicate),
                )
            };
            let idx = dst_row + u;
            let vr = ((p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11) * 32 + (1 << 14))
                >> 15;
            let vg = ((p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11) * 32 + (1 << 14))
                >> 15;
            let vb = ((p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11) * 32 + (1 << 14))
                >> 15;
            r_out[idx] = vr.clamp(0, 255) as f32 * scale + offset;
            g_out[idx] = vg.clamp(0, 255) as f32 * scale + offset;
            b_out[idx] = vb.clamp(0, 255) as f32 * scale + offset;
        }
    }
    out
}

/// LowPassFilter (mediapipe/util/filtering), float state like the original.
#[derive(Clone, Copy, Default)]
struct LowPass {
    raw: f32,
    stored: f32,
    init: bool,
}

impl LowPass {
    fn apply(&mut self, value: f32, alpha: f32) -> f32 {
        let r = if self.init {
            (f64::from(alpha * value) + (1.0 - f64::from(alpha)) * f64::from(self.stored)) as f32
        } else {
            self.init = true;
            value
        };
        self.raw = value;
        self.stored = r;
        r
    }
}

/// OneEuroFilter (mediapipe/util/filtering), timestamps in nanoseconds.
#[derive(Clone, Copy)]
struct OneEuro {
    freq: f64,
    min_cutoff: f64,
    beta: f64,
    x: LowPass,
    dx: LowPass,
    last_ns: i64,
}

impl OneEuro {
    fn new(min_cutoff: f64, beta: f64) -> Self {
        // frequency: proto default, only used when the stream starts at timestamp 0
        OneEuro {
            freq: 30.0,
            min_cutoff,
            beta,
            x: LowPass::default(),
            dx: LowPass::default(),
            last_ns: -1,
        }
    }

    fn alpha(&self, cutoff: f64) -> f32 {
        let te = 1.0 / self.freq;
        let tau = 1.0 / (2.0 * std::f64::consts::PI * cutoff);
        (1.0 / (1.0 + tau / te)) as f32
    }

    fn apply(&mut self, ns: i64, value: f64, value_scale: f64) -> f64 {
        if self.last_ns >= ns {
            return value;
        }
        if self.last_ns != 0 && ns != 0 {
            self.freq = 1.0 / ((ns - self.last_ns) as f64 * 1e-9);
        }
        self.last_ns = ns;
        let dvalue = if self.x.init {
            (value - f64::from(self.x.raw)) * value_scale * self.freq
        } else {
            0.0
        };
        let edvalue = self.dx.apply(dvalue as f32, self.alpha(1.0)); // derivate_cutoff 1.0
        let cutoff = self.min_cutoff + self.beta * f64::from(edvalue).abs();
        f64::from(self.x.apply(value as f32, self.alpha(cutoff)))
    }
}

/// Per-person smoothing of the landmarker graph: visibility low-pass (alpha 0.1), One-Euro
/// on image landmarks in pixels scaled by the ROI size, One-Euro on world landmarks.
#[derive(Default)]
struct Smoother {
    /// Which arms (left, right) the last picture took from the closer look.
    from_closer: [bool; 2],
    vis: Vec<LowPass>,
    img: Vec<[OneEuro; 3]>,
    world: Vec<[OneEuro; 3]>,
}

impl Smoother {
    fn apply(&mut self, p: &mut Pose, roi: Rect, ts_ms: i64) {
        let ns = ts_ms * 1_000_000;
        if self.img.is_empty() {
            self.vis = vec![LowPass::default(); 33];
            self.img = vec![[OneEuro::new(0.05, 80.0); 3]; 33];
            self.world = vec![[OneEuro::new(0.1, 40.0); 3]; 33];
        }
        for (l, f) in p.image.iter_mut().zip(&mut self.vis) {
            l.visibility = f.apply(l.visibility, 0.1);
        }
        let object_scale = (roi.w * IMG_W + roi.h * IMG_H) / 2.0;
        if object_scale >= 1e-6 {
            let vs = f64::from(1.0 / object_scale);
            for (l, f) in p.image.iter_mut().zip(&mut self.img) {
                l.x = f[0].apply(ns, f64::from(l.x * IMG_W), vs) as f32 / IMG_W;
                l.y = f[1].apply(ns, f64::from(l.y * IMG_H), vs) as f32 / IMG_H;
                l.z = f[2].apply(ns, f64::from(l.z * IMG_W), vs) as f32 / IMG_W;
            }
        }
        // No scale ROI for world landmarks: GetObjectScale(LandmarkList), the mean x/y extent
        let extent = |a: usize| {
            let (lo, hi) = p.world.iter().fold((f32::MAX, f32::MIN), |(lo, hi), w| {
                (lo.min(w[a]), hi.max(w[a]))
            });
            hi - lo
        };
        let object_scale = (extent(0) + extent(1)) / 2.0;
        if object_scale >= 1e-6 {
            let vs = f64::from(1.0 / object_scale);
            for (w, f) in p.world.iter_mut().zip(&mut self.world) {
                for (v, f) in w.iter_mut().zip(f) {
                    *v = f.apply(ns, f64::from(*v), vs) as f32;
                }
            }
        }
    }
}

/// RefineLandmarksFromHeatmapCalculator, kernel 7, min confidence 0.5; heatmap is NCHW.
fn refine(heat: &[f32], i: usize, x: f32, y: f32) -> (f32, f32) {
    let n = HM as i32;
    let (col, row) = ((x * HM as f32) as i32, (y * HM as f32) as i32);
    if col < 0 || col >= n || row < 0 || row >= n {
        return (x, y);
    }
    let (mut sum, mut wc, mut wr, mut max) = (0f32, 0f32, 0f32, 0f32);
    for r in (row - 3).max(0)..(row + 4).min(n) {
        for c in (col - 3).max(0)..(col + 4).min(n) {
            let conf = sigmoid(heat[i * HM * HM + r as usize * HM + c as usize]);
            sum += conf;
            max = max.max(conf);
            wc += c as f32 * conf;
            wr += r as f32 * conf;
        }
    }
    if max >= 0.5 && sum > 0.0 {
        (wc / HM as f32 / sum, wr / HM as f32 / sum)
    } else {
        (x, y)
    }
}

/// What the landmark model found in one region.
struct Look {
    pose: Pose,
    /// The region for the next picture.
    next: Rect,
    /// How clearly the model marks each landmark: the peak of its heatmap, 0 to 1. Unlike the
    /// visibility, it drops when the model mixes up two people's arms.
    clear: [f32; 33],
    /// The person's shape, with [`PoseEstimator::keep_outline`].
    outline: Option<Outline>,
}

/// The shape of a person in the camera's picture, as the landmark model sees it.
pub struct Outline {
    /// The region the model looked at.
    roi: Rect,
    /// How sure it is that each of its [`LM`] x [`LM`] pixels shows the person, 0 to 1.
    mask: Vec<f32>,
}

impl Outline {
    /// Whether the person is at pixel `(u, v)` of the 640x480 picture.
    pub fn holds(&self, u: f32, v: f32) -> bool {
        let roi = &self.roi;
        let (sin, cos) = roi.rot.sin_cos();
        let (x, y) = (
            (u - roi.xc * IMG_W) / (roi.w * IMG_W),
            (v - roi.yc * IMG_H) / (roi.h * IMG_H),
        );
        let side = LM as f32;
        let (x, y) = (cos * x + sin * y, cos * y - sin * x);
        let [x, y] = [x, y].map(|p| (p + 0.5) * side - 0.5);
        if !(0.0..side - 1.0).contains(&x) || !(0.0..side - 1.0).contains(&y) {
            return false;
        }
        let (i, fx, fy) = (y as usize * LM + x as usize, x.fract(), y.fract());
        let along = |i: usize| self.mask[i] * (1.0 - fx) + self.mask[i + 1] * fx;
        along(i) * (1.0 - fy) + along(i + LM) * fy > 0.5
    }
}

fn in_pixels(p: &Pose, i: usize) -> [f32; 2] {
    [p.image[i].x * IMG_W, p.image[i].y * IMG_H]
}

/// The middle of `p`'s chest and the length from the shoulders to the hips, in pixels.
fn torso(p: &Pose) -> ([f32; 2], f32) {
    let mid = |a: usize, b: usize| {
        let (a, b) = (in_pixels(p, a), in_pixels(p, b));
        [0, 1].map(|k| (a[k] + b[k]) / 2.0)
    };
    let (shoulders, hips) = (mid(11, 12), mid(23, 24));
    let length = (shoulders[0] - hips[0]).hypot(shoulders[1] - hips[1]);
    let chest = [0, 1].map(|k| shoulders[k] + (hips[k] - shoulders[k]) * 0.3);
    (chest, length.max(20.0))
}

/// The upper body of `p` with room for the arms. In a region of the whole person a hand is only a
/// few pixels of the model's input, and gets lost beside someone else's arm.
fn upper_body(p: &Pose, rot: f32) -> Rect {
    let (centre, torso) = torso(p);
    let mut lo = centre.map(|v| v - torso * 1.5);
    let mut hi = centre.map(|v| v + torso * 1.5);
    for arm in (13..17).map(|i| in_pixels(p, i)) {
        for k in 0..2 {
            lo[k] = lo[k].min(arm[k] - torso * 0.4);
            hi[k] = hi[k].max(arm[k] + torso * 0.4);
        }
    }
    let size = (hi[0] - lo[0]).max(hi[1] - lo[1]);
    Rect {
        xc: (lo[0] + hi[0]) / 2.0 / IMG_W,
        yc: (lo[1] + hi[1]) / 2.0 / IMG_H,
        w: size / IMG_W,
        h: size / IMG_H,
        rot,
    }
}

/// Takes each arm (elbow, wrist and fingers) from the closer look `near` if that marks the wrist
/// more clearly than `far`, the look at the whole person. Neither if `near` found someone else.
fn take_arms(far: &mut Look, near: &Look, from_closer: &mut [bool; 2]) {
    let (_, torso) = torso(&far.pose);
    let same = (11..13).all(|i| {
        let (f, n) = (in_pixels(&far.pose, i), in_pixels(&near.pose, i));
        (f[0] - n[0]).hypot(f[1] - n[1]) < SAME_SHOULDER * torso
    });
    if !same {
        *from_closer = [false; 2];
        return;
    }
    // World landmarks start between the hips, which the closer look may not see: line up the
    // shoulders.
    let shift: [f32; 3] = std::array::from_fn(|a| {
        let mid = |p: &Pose| (p.world[11][a] + p.world[12][a]) / 2.0;
        mid(&far.pose) - mid(&near.pose)
    });
    for (side, closer) in from_closer.iter_mut().enumerate() {
        let wrist = 15 + side;
        let ahead = if *closer { KEEP_CLOSER } else { 0.0 };
        *closer = near.clear[wrist] + ahead > far.clear[wrist];
        if *closer {
            for i in (13 + side..23).step_by(2) {
                far.pose.image[i] = near.pose.image[i];
                far.pose.world[i] = std::array::from_fn(|a| near.pose.world[i][a] + shift[a]);
            }
        }
    }
}

/// Whether the closer looks keep up with the camera. Better none than pictures missed. It is about
/// the computer and not the people, so it goes on from where it was when someone new comes.
#[derive(Default)]
struct Pace {
    /// What a picture takes with closer looks, in milliseconds, over about the last ten pictures.
    mean: Option<f32>,
    keeps_up: bool,
}

impl Pace {
    /// After the looks at the whole people, which took `looks` and ended `spent` into the picture:
    /// whether to look closer too. That takes about as long again. One slow picture changes little.
    fn keeps_up(&mut self, spent: Duration, looks: Duration) -> bool {
        let ms = ((spent + looks).as_secs_f32() * 1000.0).min(ONE_PICTURE);
        let mean = self.mean.map_or(ms, |mean| mean + 0.1 * (ms - mean));
        self.mean = Some(mean);
        self.keeps_up = mean < if self.keeps_up { TOO_LATE } else { IN_TIME };
        self.keeps_up
    }
}

struct Detection {
    score: f32,
    bbox: [f32; 4],
    kp: [[f32; 2]; 4],
}

pub struct PoseEstimator {
    detector: Session,
    landmarker: Session,
    /// Look closer at the arms while a wrist is not clear, which MediaPipe doesn't do.
    pub look_closer: bool,
    /// Keep the first person's shape in [`Self::outline`].
    pub keep_outline: bool,
    /// The first person's shape in the last picture.
    pub outline: Option<Outline>,
    pace: Pace,
    anchors: Vec<[f32; 2]>,
    num_poses: usize,
    /// Next frame's ROI of each tracked person, with that person's smoothing.
    prev: Vec<(Rect, Smoother)>,
    smooth: bool,
    frame: u64,
    /// Where the player was last seen and on which frame, and the same one frame earlier.
    last: Option<(Rect, u64)>,
    before: Option<(Rect, u64)>,
    /// The detector's last scan showed someone who could take over.
    rival_seen: bool,
    /// Regions found to hold no person, skipped by the detector until the frame given.
    ignored: Vec<(Rect, u64)>,
}

/// Detector re-scan interval (frames) while at least one tracking slot is free.
const DETECT_EVERY: u64 = 10;
/// Detector re-scan interval (frames) once all `num_poses` slots are actively tracked:
/// checking every ~2 s avoids periodic +7..25 ms detector spikes during single-player dancing
/// while still letting a new player stepping into the centre take over.
const DETECT_EVERY_FULL: u64 = 60;

fn should_detect(frame: u64, tracked: usize, num_poses: usize) -> bool {
    if tracked == 0 {
        return true;
    }
    let period = if tracked >= num_poses {
        DETECT_EVERY_FULL
    } else {
        DETECT_EVERY
    };
    frame.is_multiple_of(period)
}

/// How much a person stands in the play area: big in the camera (near it) and central.
fn play_score(r: &Rect) -> f32 {
    r.w * (1.0 - 2.0 * (r.xc - 0.5).abs()).max(0.05)
}

fn overlaps(rois: &[(Rect, Smoother)], r: &Rect) -> bool {
    rois.iter()
        .any(|(o, _)| iou(r.bbox(), o.bbox()) > MIN_TRACKING) // NaN keeps the ROI, as in C++
}

/// How far from the middle of the picture the play area ends.
const PLAY_AREA: f32 = 0.25;
/// Frames a lost player is looked for where they were before anyone else may play (2 s).
const LOOK_FOR: u64 = 60;

/// Whether `r` stands clearly more in the play area than the tracked person `o`, who left it.
fn takes_over(r: &Rect, o: &Rect) -> bool {
    (o.xc - 0.5).abs() > PLAY_AREA && play_score(r) > 1.3 * play_score(o)
}

/// Whether the detector sees someone nobody tracks who could take over from a tracked person.
fn rival(tracked: &[(Rect, Smoother)], det: &[Rect]) -> bool {
    det.iter()
        .any(|r| !overlaps(tracked, r) && tracked.iter().any(|(o, _)| takes_over(r, o)))
}

/// The detections that may be the player, likeliest first: those where the player was `last`
/// seen, or without one whoever stands most in the play area (the detector's own order is how
/// sure it is of each person, so someone sitting at the back could come first).
fn by_likelihood(mut det: Vec<Rect>, last: Option<Rect>) -> Vec<Rect> {
    let Some(l) = last else {
        det.sort_by(|a, b| play_score(b).total_cmp(&play_score(a)));
        return det;
    };
    let far = |r: &Rect| (r.xc - l.xc).hypot(r.yc - l.yc);
    det.retain(|r| far(r) < 0.75 * l.w.max(0.3));
    det.sort_by(|a, b| far(a).total_cmp(&far(b)));
    det
}

/// AssociationNormRectCalculator, except that a tracked person keeps their ROI (MediaPipe lets a
/// detection replace the tracked ROI it overlaps: with a free slot, a jumpier detector ROI every
/// frame). A person nobody tracks takes a free slot or, when `take_over`, the slot of whoever
/// left the play area: a new player who steps in is read afresh (own ROI and smoothing) instead
/// of the camera staying on someone who stepped aside.
fn associate(
    tracked: Vec<(Rect, Smoother)>,
    det: Vec<Rect>,
    num_poses: usize,
    take_over: bool,
) -> Vec<(Rect, Smoother)> {
    let mut rois: Vec<(Rect, Smoother)> = Vec::new();
    for (r, sm) in tracked {
        if !overlaps(&rois, &r) {
            rois.push((r, sm));
        }
    }
    rois.truncate(num_poses);
    for r in det {
        if overlaps(&rois, &r) {
            continue;
        }
        if rois.len() < num_poses {
            rois.push((r, Smoother::default()));
        } else if let Some(weakest) = rois
            .iter_mut()
            .min_by(|a, b| play_score(&a.0).total_cmp(&play_score(&b.0)))
            && take_over
            && takes_over(&r, &weakest.0)
        {
            *weakest = (r, Smoother::default());
        }
    }
    rois
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// Try DirectML on the high-performance (discrete) GPU first; fall back to CPU if DirectML
    /// is unavailable. Benchmarked on this laptop: GTX 1650 takes ~9-12 ms/frame vs ~37-45 ms
    /// on the Intel UHD iGPU and ~21 ms on CPU(2).
    Auto,
    /// DirectML on a specific DXGI adapter index (or MinimumPower if None).
    DirectMl(Option<i32>),
    /// CPU execution provider with the given intra-op thread count.
    Cpu(usize),
}

impl Backend {
    /// Selects a backend from `XENRUST_POSE_BACKEND` (`auto`/`dgpu`, `igpu`, `dml:N`, `cpu`,
    /// `cpu:N`), defaulting to [`Backend::Auto`].
    pub fn from_env() -> Self {
        let Ok(raw) = std::env::var("XENRUST_POSE_BACKEND") else {
            return Self::Auto;
        };
        Self::parse_spec(&raw)
    }

    fn parse_spec(spec: &str) -> Self {
        let s = spec.trim().to_ascii_lowercase();
        match s.as_str() {
            "" | "auto" | "dgpu" => Self::Auto,
            "igpu" | "dml" => Self::DirectMl(None),
            "cpu" => Self::Cpu(2),
            _ if s.starts_with("dml:") => s[4..]
                .parse::<i32>()
                .map_or(Self::DirectMl(None), |id| Self::DirectMl(Some(id))),
            _ if s.starts_with("cpu:") => {
                let n = s[4..].parse::<usize>().unwrap_or(2).clamp(1, 8);
                Self::Cpu(n)
            }
            _ => Self::Auto,
        }
    }
}

impl PoseEstimator {
    /// Loads `pose_detector.onnx` and `pose_landmarks_detector.onnx` from `models` on CPU (2 threads).
    #[allow(dead_code)]
    pub fn new(models: &Path, num_poses: usize) -> Res<Self> {
        Self::new_with_backend(models, num_poses, Backend::Cpu(2))
    }

    /// Loads `pose_detector.onnx` and `pose_landmarks_detector.onnx` using the chosen backend.
    pub fn new_with_backend(models: &Path, num_poses: usize, backend: Backend) -> Res<Self> {
        // ONNX Runtime allows one environment per process
        static ENV: OnceLock<Environment> = OnceLock::new();
        if ENV.get().is_none() {
            let _ = ENV.set(ort::init().with_name("webcam-kinect-bridge").build()?);
        }
        let env = ENV.get().expect("set above");
        let open_cpu = |path: &Path, threads: usize| -> Res<Session> {
            Session::builder(env)?
                .with_intra_threads(threads)?
                .commit_from_file(path)
                .map_err(|e| format!("{}: {e}", path.display()).into())
        };
        let open_dml = |path: &Path,
                        device: Result<i32, ep::directml::PerformancePreference>|
         -> Res<Session> {
            let dml = match device {
                Ok(id) => ep::DirectML::default().with_device_id(id).build(),
                Err(preference) => ep::DirectML::default()
                    .with_performance_preference(preference)
                    .build(),
            };
            Session::builder(env)?
                .with_memory_pattern(false)?
                .with_parallel_execution(false)?
                .with_intra_threads(1)?
                .with_execution_providers([dml])?
                .commit_from_file(path)
                .map_err(|e| format!("{}: {e}", path.display()).into())
        };
        let mut active_backend = "CPU";
        let open = |file: &str, active: &mut &str| -> Res<Session> {
            let path = models.join(file);
            match backend {
                Backend::Cpu(threads) => {
                    *active = "CPU";
                    open_cpu(&path, threads)
                }
                Backend::DirectMl(id) => {
                    *active = "DirectML";
                    open_dml(
                        &path,
                        id.ok_or(ep::directml::PerformancePreference::MinimumPower),
                    )
                }
                Backend::Auto => match open_dml(
                    &path,
                    Err(ep::directml::PerformancePreference::HighPerformance),
                ) {
                    Ok(s) => {
                        *active = "DirectML(fast GPU)";
                        Ok(s)
                    }
                    Err(e) => {
                        eprintln!("DirectML unavailable ({e}), falling back to CPU (1 thread)");
                        *active = "CPU(fallback)";
                        open_cpu(&path, 1)
                    }
                },
            }
        };
        // SsdAnchorsCalculator: strides 8,16,32,32,32 at 224 px, 2 fixed-size anchors per layer
        let mut anchors = Vec::with_capacity(NUM_BOXES);
        for (stride, per_cell) in [(8, 2), (16, 2), (32, 6)] {
            let n = DET.div_ceil(stride);
            for y in 0..n {
                for x in 0..n {
                    for _ in 0..per_cell {
                        anchors.push([(x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32]);
                    }
                }
            }
        }
        let detector = open("pose_detector.onnx", &mut active_backend)?;
        let landmarker = open("pose_landmarks_detector.onnx", &mut active_backend)?;
        println!("PoseEstimator backend: {active_backend}");
        Ok(PoseEstimator {
            detector,
            landmarker,
            look_closer: false,
            keep_outline: false,
            outline: None,
            pace: Pace::default(),
            anchors,
            num_poses,
            prev: Vec::new(),
            // MediaPipe smooths only a single pose; each tracked person here keeps their own
            // smoothing, or a second player's avatar shakes.
            smooth: true,
            frame: 0,
            last: None,
            before: None,
            rival_seen: false,
            ignored: Vec::new(),
        })
    }

    /// Drops the people being tracked as not people (a wreath or a picture on the wall, as the
    /// caller's depth check found) and skips their regions for 5 s, so the detector looks for
    /// the real player instead of finding them again.
    pub fn reject(&mut self) {
        let until = self.frame + 150;
        self.ignored
            .extend(self.prev.drain(..).map(|(r, _)| (r, until)));
    }

    /// Drops the person being tracked, who is not the player (the caller's position check found),
    /// and looks for the player where they were before.
    pub fn release(&mut self) {
        self.prev.clear();
        self.last = self.before;
    }

    /// PoseDetectorGraph: whole frame -> expanded pose ROIs, best detection first.
    fn detect(&mut self, rgb: &[u8]) -> Res<Vec<Rect>> {
        // PadRoi keep_aspect_ratio: 640x480 letterboxed into a 640x640 square, BORDER_ZERO, range [-1, 1]
        let pad = (1.0 - (IMG_H / IMG_W) / 1.0) / 2.0;
        let tensor = warp(
            rgb,
            [IMG_W / 2.0, IMG_H / 2.0, IMG_W, IMG_W, 0.0],
            DET,
            false,
            2.0 / 255.0,
            -1.0,
        );
        let out = self.detector.run(ort::inputs![TensorRef::from_array_view((
            [1usize, 3, DET, DET],
            &*tensor
        ))?])?;
        let (_, boxes) = out["Identity"].try_extract_tensor::<f32>()?;
        let (_, scores) = out["Identity_1"].try_extract_tensor::<f32>()?;

        // TensorsToDetectionsCalculator: XYWH boxes and 4 keypoints scaled by 224, sigmoid score
        let mut dets = Vec::new();
        for (i, (r, &[ax, ay])) in boxes
            .as_chunks::<12>()
            .0
            .iter()
            .zip(&self.anchors)
            .enumerate()
        {
            let score = sigmoid(scores[i].clamp(-100.0, 100.0));
            if score < MIN_DETECTION {
                continue;
            }
            let (xc, yc, w, h) = (
                r[0] / 224.0 + ax,
                r[1] / 224.0 + ay,
                r[2] / 224.0,
                r[3] / 224.0,
            );
            let (xmin, ymin) = (xc - w / 2.0, yc - h / 2.0);
            let (bw, bh) = (xc + w / 2.0 - xmin, yc + h / 2.0 - ymin);
            if !(bw >= 0.0 && bh >= 0.0) {
                continue;
            }
            let kp =
                std::array::from_fn(|k| [r[4 + 2 * k] / 224.0 + ax, r[5 + 2 * k] / 224.0 + ay]);
            dets.push(Detection {
                score,
                bbox: [xmin, ymin, bw, bh],
                kp,
            });
        }

        // NonMaxSuppressionCalculator: WEIGHTED, intersection over union
        let mut order: Vec<usize> = (0..dets.len()).collect();
        order.sort_by(|&a, &b| dets[b].score.total_cmp(&dets[a].score));
        let mut rects = Vec::new();
        while let Some(&top) = order.first() {
            let (cand, rest): (Vec<usize>, Vec<usize>) = order
                .iter()
                .partition(|&&i| iou(dets[i].bbox, dets[top].bbox) > MIN_SUPPRESSION);
            let mut kp = dets[top].kp;
            if !cand.is_empty() {
                let total: f32 = cand.iter().map(|&i| dets[i].score).sum();
                for (k, p) in kp.iter_mut().enumerate() {
                    for (a, v) in p.iter_mut().enumerate() {
                        *v = cand
                            .iter()
                            .map(|&i| dets[i].kp[k][a] * dets[i].score)
                            .sum::<f32>()
                            / total;
                    }
                }
            }
            // DetectionLetterboxRemovalCalculator, then the ROI from keypoints 0 and 1
            let unpad = |p: [f32; 2]| [p[0], (p[1] - pad) / (1.0 - 2.0 * pad)];
            rects.push(align_rect(unpad(kp[0]), unpad(kp[1])));
            if rest.len() == order.len() {
                break;
            }
            order = rest;
        }
        Ok(rects)
    }

    /// PoseLandmarksDetectorGraph for one ROI: the pose and next frame's ROI, or None when
    /// the presence score is not above the threshold.
    #[expect(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "NaN must fail the checks, as with C++ `>`"
    )]
    fn landmarks(&mut self, rgb: &[u8], roi: Rect) -> Res<Option<Look>> {
        if !(roi.w > 0.0 && roi.h > 0.0) {
            return Ok(None); // ValidateRoi would reject it
        }
        // ImageToTensor: rotated ROI, no letterbox, BORDER_REPLICATE, range [0, 1]
        let px = [
            roi.xc * IMG_W,
            roi.yc * IMG_H,
            roi.w * IMG_W,
            roi.h * IMG_H,
            roi.rot,
        ];
        let tensor = warp(rgb, px, LM, true, 1.0 / 255.0, 0.0);
        let out = self
            .landmarker
            .run(ort::inputs![TensorRef::from_array_view((
                [1usize, 3, LM, LM],
                &*tensor
            ))?])?;
        let (_, presence) = out["Identity_1"].try_extract_tensor::<f32>()?;
        if !(presence[0] > MIN_PRESENCE) {
            return Ok(None);
        }
        let (_, raw) = out["Identity"].try_extract_tensor::<f32>()?;
        let (_, heat) = out["Identity_3"].try_extract_tensor::<f32>()?;
        let (_, world_raw) = out["Identity_4"].try_extract_tensor::<f32>()?;

        // TensorsToLandmarks (sigmoid visibility) + heatmap refinement, ROI-relative
        let lms: [[f32; 4]; NUM_LANDMARKS] = std::array::from_fn(|i| {
            let r = &raw[i * 5..i * 5 + 5];
            let (x, y) = refine(heat, i, r[0] / LM as f32, r[1] / LM as f32);
            [x, y, r[2] / LM as f32, sigmoid(r[3])]
        });
        // LandmarkProjectionCalculator (NORM_RECT only) and WorldLandmarkProjectionCalculator
        let (sin, cos) = roi.rot.sin_cos();
        let project = |l: [f32; 4]| {
            let (x, y) = (l[0] - 0.5, l[1] - 0.5);
            Landmark {
                x: (cos * x - sin * y) * roi.w + roi.xc,
                y: (sin * x + cos * y) * roi.h + roi.yc,
                z: l[2] * roi.w,
                visibility: l[3],
            }
        };
        let pose = Pose {
            image: std::array::from_fn(|i| project(lms[i])),
            world: std::array::from_fn(|i| {
                let w = &world_raw[i * 3..i * 3 + 3];
                [cos * w[0] - sin * w[1], sin * w[0] + cos * w[1], w[2]]
            }),
        };
        // Auxiliary landmarks 33/34 -> LandmarksToDetection -> next frame's ROI
        let (a0, a1) = (project(lms[33]), project(lms[34]));
        let peak = |i: usize| {
            let heat = &heat[i * HM * HM..(i + 1) * HM * HM];
            sigmoid(heat.iter().copied().fold(f32::MIN, f32::max))
        };
        let outline = if self.keep_outline {
            let (_, mask) = out["Identity_2"].try_extract_tensor::<f32>()?;
            let mask = mask.iter().copied().map(sigmoid).collect();
            Some(Outline { roi, mask })
        } else {
            None
        };
        Ok(Some(Look {
            pose,
            next: align_rect([a0.x, a0.y], [a1.x, a1.y]),
            clear: std::array::from_fn(peak),
            outline,
        }))
    }

    /// PoseLandmarkerGraph in stream mode for one 640x480 RGB frame at `ts_ms`
    /// (strictly increasing, like `detect_for_video`).
    pub fn process(&mut self, rgb: &[u8], ts_ms: i64) -> Res<Vec<Pose>> {
        let start = Instant::now();
        // The detector runs while nobody is tracked, and every DETECT_EVERY frames to find
        // people who step in (even with every slot taken).
        self.frame += 1;
        let scan = should_detect(self.frame, self.prev.len(), self.num_poses);
        let mut det = if scan { self.detect(rgb)? } else { Vec::new() };
        let frame = self.frame;
        self.ignored.retain(|&(_, until)| frame < until);
        det.retain(|r| {
            !self
                .ignored
                .iter()
                .any(|(o, _)| iou(r.bbox(), o.bbox()) > MIN_TRACKING)
        });
        if self.prev.is_empty() && self.num_poses == 1 {
            let last = self.last.filter(|&(_, seen)| frame < seen + LOOK_FOR);
            det = by_likelihood(det, last.map(|(r, _)| r));
        }
        // Twice running: the player may only have stepped to the side for a moment.
        let rival = scan && rival(&self.prev, &det);
        let take_over = rival && self.rival_seen;
        if scan {
            self.rival_seen = rival;
        }
        self.before = self.last;
        let rois = associate(
            std::mem::take(&mut self.prev),
            det,
            self.num_poses,
            take_over,
        );
        let before = start.elapsed();
        let mut looks = Vec::new();
        for (roi, sm) in rois {
            // A person the landmarker loses drops their smoothing with their ROI.
            if let Some(look) = self.landmarks(rgb, roi)? {
                looks.push((look, sm));
            }
        }
        let spent = start.elapsed();
        let closer =
            self.look_closer && !looks.is_empty() && self.pace.keeps_up(spent, spent - before);
        let mut poses = Vec::new();
        self.outline = None;
        for (mut look, mut sm) in looks {
            let unclear = look.clear[15].min(look.clear[16]) < CLEAR;
            let arms = (closer && unclear).then(|| upper_body(&look.pose, look.next.rot));
            // One that fails changes nothing.
            match arms.and_then(|arms| self.landmarks(rgb, arms).ok().flatten()) {
                Some(near) => take_arms(&mut look, &near, &mut sm.from_closer),
                None => sm.from_closer = [false; 2],
            }
            let Look {
                mut pose,
                next,
                outline,
                ..
            } = look;
            if self.smooth {
                sm.apply(&mut pose, next, ts_ms);
            }
            poses.push(pose);
            if poses.len() == 1 {
                self.last = Some((next, frame));
                self.outline = outline;
            }
            self.prev.push((next, sm));
        }
        Ok(poses)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Max |rust - mediapipe| over a recording: (poses, image xy, world xyz, visibility),
    /// counting only landmarks MediaPipe sees (visibility > 0.5) for the coordinates.
    fn compare(golden: &Path, file: &str, still: bool) -> Option<(usize, f32, f32, f32)> {
        let text = std::fs::read_to_string(golden.join(file)).ok()?;
        let frames = std::fs::read(golden.join("frames.rgb")).unwrap();
        let mut lines = text.lines();
        let players: usize = lines
            .next()
            .unwrap()
            .strip_prefix("players ")
            .unwrap()
            .parse()
            .unwrap();
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let mut est = PoseEstimator::new(&models, players).unwrap();
        if still {
            est.smooth = false; // IMAGE mode: no smoothing, detector on every frame
        }
        let (mut n, mut d_xy, mut d_world, mut d_vis) = (0, 0f32, 0f32, 0f32);
        for (line, rgb) in lines.zip(frames.as_chunks::<{ WIDTH * HEIGHT * 3 }>().0) {
            let v: Vec<f64> = line.split(' ').map(|s| s.parse().unwrap()).collect();
            if still {
                est.prev.clear();
            }
            let poses = est.process(rgb, v[0] as i64).unwrap();
            assert_eq!(
                poses.len(),
                v[1] as usize,
                "{file}: pose count at ts {}",
                v[0]
            );
            for (p, g) in poses.iter().zip(v[2..].as_chunks::<{ 33 * 7 }>().0) {
                for i in 0..33 {
                    let (l, gi, gw) = (
                        p.image[i],
                        &g[i * 4..i * 4 + 4],
                        &g[132 + i * 3..135 + i * 3],
                    );
                    d_vis = d_vis.max((l.visibility - gi[3] as f32).abs());
                    if gi[3] > 0.5 {
                        d_xy = d_xy
                            .max((l.x - gi[0] as f32).abs())
                            .max((l.y - gi[1] as f32).abs());
                        for a in 0..3 {
                            d_world = d_world.max((p.world[i][a] - gw[a] as f32).abs());
                        }
                    }
                }
                n += 1;
            }
        }
        eprintln!(
            "{file}: {n} poses, max diff on visible landmarks: image xy {d_xy:.5}, world {d_world:.5}; visibility {d_vis:.5}"
        );
        Some((n, d_xy, d_world, d_vis))
    }

    /// A look that finds [`crate::joints::synthetic`], marking every landmark `clear`ly.
    fn look(du: f32, clear: f32) -> Look {
        let pose = crate::joints::synthetic(2.5, du);
        let next = upper_body(&pose, 0.0);
        let clear = [clear; 33];
        Look {
            pose,
            next,
            clear,
            outline: None,
        }
    }

    #[test]
    fn an_outline_is_where_the_model_saw_the_person() {
        // A region of 300 pixels around (200, 260), turned a quarter: its right is the picture's
        // down. The person fills the right half of it.
        let roi = Rect {
            xc: 200.0 / IMG_W,
            yc: 260.0 / IMG_H,
            w: 300.0 / IMG_W,
            h: 300.0 / IMG_H,
            rot: std::f32::consts::FRAC_PI_2,
        };
        let mask = (0..LM * LM).map(|i| f32::from(u8::from(i % LM >= LM / 2)));
        let outline = Outline {
            roi,
            mask: mask.collect(),
        };
        for (u, v, person) in [
            (200.0, 262.0, true),
            (200.0, 258.0, false),
            (340.0, 400.0, true),
            (60.0, 400.0, true),
            (60.0, 120.0, false),
            // Outside the region.
            (360.0, 400.0, false),
            (200.0, 420.0, false),
        ] {
            assert_eq!(outline.holds(u, v), person, "({u}, {v})");
        }
    }

    #[test]
    fn an_arm_comes_from_the_look_that_marks_its_wrist_best() {
        let (mut far, mut near) = (look(0.0, 0.6), look(30.0, 0.7));
        near.clear[16] = 0.5;
        // The closer look has its own idea of where the hips are.
        near.pose.world = near
            .pose
            .world
            .map(|w| [w[0] + 0.1, w[1] - 0.2, w[2] + 0.3]);
        near.pose.world[15][1] -= 0.4;
        let whole = far.pose.clone();
        take_arms(&mut far, &near, &mut [false; 2]);
        for i in 0..33 {
            let left_arm = matches!(i, 13 | 15 | 17 | 19 | 21);
            let from = if left_arm { &near.pose } else { &whole };
            assert_eq!(far.pose.image[i], from.image[i], "landmark {i}");
            let raised = if i == 15 { 0.4 } else { 0.0 };
            let [x, y, z] = whole.world[i];
            for (got, want) in far.pose.world[i].into_iter().zip([x, y - raised, z]) {
                assert!(
                    (got - want).abs() < 1e-5,
                    "landmark {i}: {got} is not {want}"
                );
            }
        }
    }

    #[test]
    fn a_closer_look_at_someone_else_gives_no_arms() {
        // Someone 40 cm to the side, whose wrists are clearer.
        let (mut far, near) = (look(0.0, 0.6), look(85.0, 0.9));
        let whole = far.pose.clone();
        let mut from_closer = [true; 2];
        take_arms(&mut far, &near, &mut from_closer);
        assert_eq!(from_closer, [false; 2]);
        for i in 0..33 {
            assert_eq!(far.pose.image[i], whole.image[i], "landmark {i}");
            assert_eq!(far.pose.world[i], whole.world[i], "landmark {i}");
        }
        // One shoulder in the right place is not enough.
        let mut turned = look(0.0, 0.9);
        turned.pose.image[11].x += 85.0 / IMG_W;
        take_arms(&mut far, &turned, &mut from_closer);
        assert_eq!(from_closer, [false; 2]);
        // The same person, found a little to the side.
        take_arms(&mut far, &look(20.0, 0.9), &mut from_closer);
        assert_eq!(from_closer, [true; 2]);
    }

    #[test]
    fn an_arm_does_not_go_back_and_forth_between_the_looks() {
        let near = look(30.0, 0.6);
        let mut from_closer = [false; 2];
        // About as clear in both, once clearer here and once there: it stays where it is.
        for (far, closer) in [
            (0.62, false),
            (0.58, true),
            (0.64, true),
            (0.68, true),
            (0.72, false),
        ] {
            take_arms(&mut look(0.0, far), &near, &mut from_closer);
            assert_eq!(
                from_closer, [closer; 2],
                "{far} in the look at the whole person"
            );
        }
    }

    #[test]
    fn closer_looks_stop_while_they_would_be_late() {
        let ms = Duration::from_millis;
        let mut pace = Pace::default();
        // A graphics card with time to spare; one slow picture, also with the detector in it.
        assert!((0..30).all(|_| pace.keeps_up(ms(9), ms(9))));
        assert!(pace.keeps_up(ms(60), ms(40)));
        assert!((0..30).all(|_| pace.keeps_up(ms(9), ms(9))));
        // A game that keeps the graphics card busy: they stop soon, and not before the limit.
        assert!((0..60).all(|_| pace.keeps_up(ms(15), ms(14))));
        assert!((0..30).any(|_| !pace.keeps_up(ms(20), ms(20))));
        // Close to the limit they stay away, and come back when there is time again.
        assert!((0..60).all(|_| !pace.keeps_up(ms(14), ms(13))));
        assert!((0..30).any(|_| pace.keeps_up(ms(9), ms(9))));
        // A second of loading changes nothing. If it is the first picture, or there are several, they
        // start again by themselves within a second.
        assert!((0..60).any(|_| pace.keeps_up(ms(9), ms(9)) && pace.mean < Some(18.5)));
        assert!(pace.keeps_up(ms(1000), ms(990)));
        assert!((0..30).all(|_| pace.keeps_up(ms(9), ms(9))));
        for mut pace in [Pace::default(), pace] {
            assert!((0..5).any(|_| !pace.keeps_up(ms(1000), ms(990))));
            assert!((0..30).any(|_| pace.keeps_up(ms(9), ms(9))));
        }
        // The models on a slow processor: never.
        let mut slow = Pace::default();
        assert!((0..60).all(|_| !slow.keeps_up(ms(24), ms(24))));
    }

    #[test]
    fn the_closer_look_has_the_arms_in_it_and_not_the_legs() {
        let mut p = crate::joints::synthetic(2.5, 0.0);
        let inside = |r: &Rect, l: Landmark| {
            (l.x - r.xc).abs() < r.w / 2.0 && (l.y - r.yc).abs() < r.h / 2.0
        };
        let r = upper_body(&p, 0.0);
        assert!((r.w * IMG_W - r.h * IMG_H).abs() < 0.01, "square");
        assert!(
            (7..25).all(|i| inside(&r, p.image[i])),
            "head, arms and hips"
        );
        assert!(
            !inside(&r, p.image[27]) && !inside(&r, p.image[28]),
            "no feet"
        );
        // One arm stretched out to the side, further than the region was.
        p.image[13].x = r.xc + r.w * 0.4;
        p.image[15].x = r.xc + r.w * 0.7;
        assert!(!inside(&r, p.image[15]));
        assert!((7..25).all(|i| inside(&upper_body(&p, 0.0), p.image[i])));
    }

    #[test]
    fn a_new_player_in_the_play_area_takes_over() {
        let r = |xc: f32, w: f32| Rect {
            xc,
            yc: 0.5,
            w,
            h: w * IMG_W / IMG_H,
            rot: 0.0,
        };
        // A smoother that has run: the person it belongs to was tracked before.
        let old = |xc: f32, w: f32| {
            (
                r(xc, w),
                Smoother {
                    vis: vec![LowPass::default(); 33],
                    ..Default::default()
                },
            )
        };
        let got = |out: Vec<(Rect, Smoother)>| -> Vec<(f32, bool)> {
            out.iter().map(|(r, s)| (r.xc, !s.vis.is_empty())).collect()
        };
        // One slot. The old player stepped aside, a new one is in the middle: read the new one,
        // once the detector has seen it so twice running.
        assert!(rival(&[old(0.85, 0.5)], &[r(0.5, 0.5)]));
        assert_eq!(
            got(associate(vec![old(0.85, 0.5)], vec![r(0.5, 0.5)], 1, false)),
            [(0.85, true)]
        );
        assert_eq!(
            got(associate(vec![old(0.85, 0.5)], vec![r(0.5, 0.5)], 1, true)),
            [(0.5, false)]
        );
        // The player is still in the play area: someone nearer the camera does not take over.
        assert!(!rival(&[old(0.6, 0.4)], &[r(0.3, 0.9)]));
        assert_eq!(
            got(associate(vec![old(0.6, 0.4)], vec![r(0.3, 0.9)], 1, true)),
            [(0.6, true)]
        );
        // The player stays in the middle; someone at the side does not take over.
        assert_eq!(
            got(associate(vec![old(0.5, 0.5)], vec![r(0.85, 0.5)], 1, true)),
            [(0.5, true)]
        );
        // The detector sees the tracked player again: keep their ROI and smoothing.
        assert_eq!(
            got(associate(vec![old(0.5, 0.5)], vec![r(0.52, 0.5)], 1, true)),
            [(0.5, true)]
        );
        // Two slots: the second person is added.
        assert_eq!(
            got(associate(vec![old(0.5, 0.4)], vec![r(0.85, 0.4)], 2, true)),
            [(0.5, true), (0.85, false)]
        );
        // Two slots taken by the player and someone at the edge: a new player near the middle
        // replaces the one at the edge.
        assert_eq!(
            got(associate(
                vec![old(0.5, 0.4), old(0.1, 0.3)],
                vec![r(0.8, 0.4)],
                2,
                true
            )),
            [(0.5, true), (0.8, false)]
        );
    }

    #[test]
    fn a_lost_player_is_looked_for_where_they_were() {
        let r = |xc: f32, w: f32| Rect {
            xc,
            yc: 0.5,
            w,
            h: w * IMG_W / IMG_H,
            rot: 0.0,
        };
        let order = |last: Option<Rect>, det: Vec<Rect>| -> Vec<f32> {
            by_likelihood(det, last).iter().map(|r| r.xc).collect()
        };
        // The detector is surer of the person at the side, but the player was in the middle.
        assert_eq!(
            order(Some(r(0.5, 0.4)), vec![r(0.9, 0.7), r(0.55, 0.4)]),
            [0.55]
        );
        // Nobody near where the player was: wait for them instead of taking someone else.
        assert!(order(Some(r(0.2, 0.3)), vec![r(0.9, 0.7)]).is_empty());
        // No player yet: whoever stands most in the play area, not the detector's favourite.
        assert_eq!(order(None, vec![r(0.9, 0.3), r(0.5, 0.5)]), [0.5, 0.9]);
    }

    /// Cost per frame of tracking 2 people vs 1 on the recording, with the runtime backend:
    /// `cargo test --release -- --ignored --nocapture time_players`.
    #[test]
    #[ignore]
    fn time_players() {
        let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/pose_golden");
        let Ok(frames) = std::fs::read(golden.join("frames.rgb")) else {
            return;
        };
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let frames = frames.as_chunks::<{ WIDTH * HEIGHT * 3 }>().0;
        for players in [1, 2] {
            let mut est = PoseEstimator::new_with_backend(&models, players, Backend::Auto).unwrap();
            est.process(&frames[0], 0).unwrap(); // warm-up
            let t = std::time::Instant::now();
            for (i, rgb) in frames.iter().enumerate().skip(1) {
                est.process(rgb, i as i64 * 33).unwrap();
            }
            let ms = t.elapsed().as_secs_f64() * 1000.0 / (frames.len() - 1) as f64;
            eprintln!("{players} player(s): {ms:.1} ms/frame");
        }
    }

    /// Benchmark `detect()` and `landmarks()` separately across DirectML (dGPU vs iGPU) and CPU
    /// without opening a webcam:
    /// `cargo test --release -p xenrust-kinect -- --ignored benchmark_backends --nocapture`.
    #[test]
    #[ignore]
    fn benchmark_backends() {
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        // Synthetic 640x480 RGB image with non-trivial gradient pattern.
        let mut rgb = vec![0u8; WIDTH * HEIGHT * 3];
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let i = (y * WIDTH + x) * 3;
                rgb[i] = (x & 0xFF) as u8;
                rgb[i + 1] = (y & 0xFF) as u8;
                rgb[i + 2] = ((x ^ y) & 0xFF) as u8;
            }
        }
        let roi = Rect {
            xc: 0.5,
            yc: 0.5,
            w: 0.5,
            h: 0.65,
            rot: 0.0,
        };
        for backend in [
            Backend::Auto,
            Backend::DirectMl(None),
            Backend::DirectMl(Some(0)),
            Backend::DirectMl(Some(1)),
            Backend::Cpu(2),
            Backend::Cpu(4),
        ] {
            let Ok(mut est) = PoseEstimator::new_with_backend(&models, 1, backend) else {
                eprintln!("{backend:?}: unavailable");
                continue;
            };
            // Warm up both sessions.
            let _ = est.detect(&rgb);
            let _ = est.landmarks(&rgb, roi);
            let n = 30usize;
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                let _ = est.detect(&rgb);
            }
            let det_ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
            let t1 = std::time::Instant::now();
            for _ in 0..n {
                let _ = est.landmarks(&rgb, roi);
            }
            let lm_ms = t1.elapsed().as_secs_f64() * 1000.0 / n as f64;
            let steady_10 = lm_ms + det_ms / 10.0;
            let steady_60 = lm_ms + det_ms / 60.0;
            eprintln!(
                "{backend:?}: detect={det_ms:.1} ms, landmarks={lm_ms:.1} ms, steady(every10)={steady_10:.1} ms, steady(every60)={steady_60:.1} ms"
            );
        }
    }

    #[test]
    fn detector_rescans_less_frequently_when_all_slots_are_tracked() {
        assert!(should_detect(1, 0, 1), "always detect when nobody tracked");
        assert!(!should_detect(10, 1, 1), "skip frame 10 when 1/1 tracked");
        assert!(should_detect(60, 1, 1), "re-scan every 60 frames when full");
        assert!(should_detect(10, 1, 2), "re-scan every 10 when slot free");
    }

    #[test]
    fn backend_spec_parses_env_overrides() {
        assert_eq!(Backend::parse_spec("auto"), Backend::Auto);
        assert_eq!(Backend::parse_spec("dgpu"), Backend::Auto);
        assert_eq!(Backend::parse_spec("igpu"), Backend::DirectMl(None));
        assert_eq!(Backend::parse_spec("dml:1"), Backend::DirectMl(Some(1)));
        assert_eq!(Backend::parse_spec("cpu"), Backend::Cpu(2));
        assert_eq!(Backend::parse_spec("cpu:4"), Backend::Cpu(4));
    }

    #[test]
    fn round_even_is_round_ties_even() {
        for i in -200_000i64..200_000 {
            for v in [i as f64 / 8.0, i as f64 * 0.137] {
                assert_eq!(round_even(v), v.round_ties_even() as i64, "{v}");
            }
        }
    }

    #[test]
    fn fast_warp_matches_reference_bilinear_for_rotated_and_bordered_rois() {
        let mut rgb = vec![0u8; WIDTH * HEIGHT * 3];
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let i = (y * WIDTH + x) * 3;
                rgb[i] = ((x * 3 + y) & 0xFF) as u8;
                rgb[i + 1] = ((x ^ (y * 5)) & 0xFF) as u8;
                rgb[i + 2] = ((y * 7 + 13) & 0xFF) as u8;
            }
        }
        let ref_warp =
            |roi: [f32; 5], size: usize, replicate: bool, scale: f32, offset: f32| -> Vec<f32> {
                let [cx, cy, w, h, rot] = roi;
                let ang = f64::from(rot * 180.0 / std::f32::consts::PI).to_radians();
                let (b, a) = (ang.cos() as f32 * 0.5, ang.sin() as f32 * 0.5);
                let p0 = [cx - a * h - b * w, cy + b * h - a * w];
                let p1 = [cx + a * h - b * w, cy - b * h - a * w];
                let p2 = [2.0 * cx - p0[0], 2.0 * cy - p0[1]];
                let s = size as f64;
                let du = [f64::from(p2[0] - p1[0]) / s, f64::from(p2[1] - p1[1]) / s];
                let dv = [f64::from(p0[0] - p1[0]) / s, f64::from(p0[1] - p1[1]) / s];
                let px = |x: i64, y: i64, ch: usize| -> i64 {
                    let (w, h) = (WIDTH as i64, HEIGHT as i64);
                    let (x, y) = if replicate {
                        (x.clamp(0, w - 1), y.clamp(0, h - 1))
                    } else if x < 0 || y < 0 || x >= w || y >= h {
                        return 0;
                    } else {
                        (x, y)
                    };
                    i64::from(rgb[(y as usize * WIDTH + x as usize) * 3 + ch])
                };
                let mut out = vec![0f32; 3 * size * size];
                for v in 0..size {
                    for u in 0..size {
                        let sx = f64::from(p1[0]) + u as f64 * du[0] + v as f64 * dv[0];
                        let sy = f64::from(p1[1]) + u as f64 * du[1] + v as f64 * dv[1];
                        let (xq, yq) = (
                            (sx * 32.0).round_ties_even() as i64,
                            (sy * 32.0).round_ties_even() as i64,
                        );
                        let (x0, y0, ax, ay) = (xq >> 5, yq >> 5, xq & 31, yq & 31);
                        for ch in 0..3 {
                            let val = px(x0, y0, ch) * (32 - ax) * (32 - ay)
                                + px(x0 + 1, y0, ch) * ax * (32 - ay)
                                + px(x0, y0 + 1, ch) * (32 - ax) * ay
                                + px(x0 + 1, y0 + 1, ch) * ax * ay;
                            let val = ((val * 32 + (1 << 14)) >> 15).clamp(0, 255);
                            out[ch * size * size + v * size + u] = val as f32 * scale + offset;
                        }
                    }
                }
                out
            };
        for &(roi, size, rep, sc, off) in &[
            (
                [320.0, 240.0, 640.0, 640.0, 0.0],
                32,
                false,
                2.0 / 255.0,
                -1.0,
            ),
            (
                [310.0, 230.0, 420.0, 420.0, 0.35],
                32,
                true,
                1.0 / 255.0,
                0.0,
            ),
            ([10.0, 10.0, 200.0, 200.0, -0.2], 24, true, 1.0 / 255.0, 0.0),
        ] {
            assert_eq!(
                warp(&rgb, roi, size, rep, sc, off),
                ref_warp(roi, size, rep, sc, off),
                "warp mismatch for roi={roi:?} rep={rep}"
            );
        }
    }

    /// Against MediaPipe Python on frames recorded by `tools/record_pose_golden.py`. Webcam
    /// recordings show the user, so they stay local (gitignored); without a recording the
    /// test only checks that the models load.
    #[test]
    fn matches_mediapipe_on_recorded_frames() {
        let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/pose_golden");
        let Some(video) = compare(&golden, "mediapipe.txt", false) else {
            PoseEstimator::new(&golden.join("../../../../models"), 1).expect("models load");
            eprintln!("no recording: run tools/record_pose_golden.py for the full check");
            return;
        };
        let (n, d_xy, d_world, d_vis) =
            compare(&golden, "mediapipe_image.txt", true).expect("IMAGE-mode recording");
        assert!(n > 0, "the recording has no person in it");
        assert!(
            d_xy < 0.01 && d_world < 0.01 && d_vis < 0.05,
            "IMAGE mode differs from MediaPipe"
        );
        // VIDEO mode crops each frame around the previous frame's landmarks, which amplifies
        // ONNX-vs-TFLite rounding (a 0.1 px ROI shift moves landmarks up to 0.04 within two
        // tracked frames), so only a gross divergence there is a bug.
        let (_, d_xy, d_world, d_vis) = video;
        assert!(
            d_xy < 0.1 && d_world < 0.15 && d_vis < 0.2,
            "VIDEO mode diverges from MediaPipe"
        );
    }
}

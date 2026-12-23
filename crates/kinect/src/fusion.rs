//! Kinect colour plus Kinect depth: MediaPipe finds the joints in the colour picture and the
//! depth camera measures how far each one is, instead of guessing it from body size. The depth
//! picture also gives the player's real silhouette for the game's depth streams.

use crate::frame::{Skeleton, joint};
use crate::joints::{VISIBLE, skeleton_from_points};
use crate::kinect360::{HEIGHT, WIDTH};
use crate::pose::Pose;

/// Intrinsics of an average Kinect 360 (Nicolas Burrus's calibration), 640x480: focal lengths
/// and centres of the depth (IR) camera and the colour camera, and where the colour camera
/// sits from the depth camera in metres (rotation taken as none). shortcut: per-unit
/// calibration would add a few millimetres of accuracy.
const D_F: [f32; 2] = [594.21, 591.04];
const D_C: [f32; 2] = [339.31, 242.74];
const C_F: [f32; 2] = [529.22, 525.56];
const C_C: [f32; 2] = [328.94, 267.48];
const T: [f32; 3] = [0.019_985, -0.000_744, -0.010_917];
/// A measured joint more than this off where the body model puts it hit something else (an arm
/// behind the back, the wall through a gap): the model's depth is used instead.
const OCCLUDED_M: f32 = 0.35;
/// A measured joint within this of its depth a frame ago is on the same surface, wherever the
/// body model puts it: while bowling, MediaPipe's depth of a still hand jumped 0.25 m between
/// frames and took the joint with it each time it crossed `OCCLUDED_M`.
const SAME_SURFACE_M: f32 = 0.15;

/// Each landmark's last two depths (0: none yet), so the next frame keeps a joint on the surface
/// it was on and drops a one-frame spike.
pub struct DepthHistory([[f32; 2]; 33]);

impl Default for DepthHistory {
    fn default() -> Self {
        Self([[0.0; 2]; 33])
    }
}

impl DepthHistory {
    /// [`skeleton`] for the next frame of the same run.
    pub fn skeleton(&mut self, p: &Pose, depth_mm: &[u16]) -> Option<Skeleton> {
        fuse(p, depth_mm, self)
    }
}

fn median3(a: f32, b: f32, c: f32) -> f32 {
    a.max(b).min(a.min(b).max(c))
}
/// Neighbouring silhouette pixels differ by less than this (millimetres) on torso/arms.
const EDGE_MM: i32 = 60;
/// Tighter depth step (millimetres) below knee height so objects touching a foot do not bleed in.
const LOWER_EDGE_MM: i32 = 35;

/// Depth (millimetres, depth camera picture) seen from the colour camera: each colour pixel
/// gets the nearest depth that lands on it, 0 where none does.
pub fn registered(depth_mm: &[u16]) -> Vec<u16> {
    let mut out = vec![0u16; WIDTH * HEIGHT];
    for (i, &d) in depth_mm.iter().enumerate() {
        if d == 0 {
            continue;
        }
        let z = f32::from(d) / 1000.0;
        let (u, v) = ((i % WIDTH) as f32, (i / WIDTH) as f32);
        let p = [
            (u - D_C[0]) / D_F[0] * z + T[0],
            (v - D_C[1]) / D_F[1] * z + T[1],
            z + T[2],
        ];
        let (cu, cv) = (p[0] / p[2] * C_F[0] + C_C[0], p[1] / p[2] * C_F[1] + C_C[1]);
        if !(0.0..WIDTH as f32).contains(&cu) || !(0.0..HEIGHT as f32).contains(&cv) {
            continue;
        }
        let o = &mut out[cv as usize * WIDTH + cu as usize];
        if *o == 0 || d < *o {
            *o = d;
        }
    }
    out
}

/// How far (metres) the middle of a found person's torso is from the depth camera, in `reg`
/// (from [`registered`]); None where the depth camera sees nothing there. While two people
/// overlap, the one in front is nearer: that tells them apart when their colours and places
/// do not.
pub fn torso_depth(p: &Pose, reg: &[u16]) -> Option<f32> {
    let torso = [11, 12, 23, 24].map(|i| p.image[i]);
    let u = torso.iter().map(|l| l.x).sum::<f32>() / 4.0 * WIDTH as f32;
    let v = torso.iter().map(|l| l.y).sum::<f32>() / 4.0 * HEIGHT as f32;
    depth_at(reg, u, v)
}

/// Median depth in metres around colour pixel (`u`, `v`), None if nothing was measured there.
fn depth_at(reg: &[u16], u: f32, v: f32) -> Option<f32> {
    let (x, y) = (u as i32, v as i32);
    let mut near: Vec<u16> = (-4..=4)
        .flat_map(|dy| (-4..=4).map(move |dx| (x + dx, y + dy)))
        .filter(|&(x, y)| (0..WIDTH as i32).contains(&x) && (0..HEIGHT as i32).contains(&y))
        .map(|(x, y)| reg[y as usize * WIDTH + x as usize])
        .filter(|&d| d != 0)
        .collect();
    if near.is_empty() {
        return None;
    }
    near.sort_unstable();
    Some(f32::from(near[near.len() / 2]) / 1000.0)
}

/// The colour pixel (`u`, `v`) at `z` metres from the depth camera, in Kinect space (depth
/// camera origin, x toward the player's right, y up).
fn kinect_point(u: f32, v: f32, z: f32) -> [f32; 3] {
    let zc = z + T[2];
    let (x, y) = (
        (u - C_C[0]) / C_F[0] * zc - T[0],
        (v - C_C[1]) / C_F[1] * zc - T[1],
    );
    [-x, -y, z]
}

/// The skeleton of `p` (found in the Kinect's colour picture) with each joint at its measured
/// depth; None when the torso has no depth (too near, too far, or out of the depth camera's view).
/// One frame on its own: a run of frames goes through [`DepthHistory::skeleton`].
pub fn skeleton(p: &Pose, depth_mm: &[u16]) -> Option<Skeleton> {
    fuse(p, depth_mm, &mut DepthHistory::default())
}

fn fuse(p: &Pose, depth_mm: &[u16], history: &mut DepthHistory) -> Option<Skeleton> {
    let reg = registered(depth_mm);
    let px = |i: usize| (p.image[i].x * WIDTH as f32, p.image[i].y * HEIGHT as f32);
    let measured: [Option<f32>; 33] = std::array::from_fn(|i| {
        let (u, v) = px(i);
        depth_at(&reg, u, v)
    });
    let torso = [11, 12, 23, 24];
    let mut seen: Vec<(f32, f32)> = torso
        .iter()
        .filter_map(|&i| measured[i].map(|z| (z, p.world[i][2])))
        .collect();
    if seen.is_empty() {
        return None;
    }
    seen.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Body model: the torso's measured depth plus MediaPipe's depth of each joint from it.
    // Lower median: a torso joint on the silhouette's edge reads the wall, always behind.
    let (body_z, body_w) = seen[(seen.len() - 1) / 2];
    let mut confirmed = [false; 33];
    let points = std::array::from_fn(|i| {
        let model = body_z + (p.world[i][2] - body_w);
        let [older, last] = history.0[i];
        let z = match measured[i] {
            Some(m)
                if (m - model).abs() < OCCLUDED_M
                    || (last > 0.0 && (m - last).abs() < SAME_SURFACE_M) =>
            {
                confirmed[i] = true;
                m
            }
            _ => model,
        };
        history.0[i] = [last, z];
        // The median of the last three: a one-frame spike goes, a real move shows a frame later.
        let z = if older > 0.0 {
            median3(older, last, z)
        } else {
            z
        };
        let (u, v) = px(i);
        kinect_point(u, v, z)
    });
    // A landmark in the picture whose depth the camera confirms is seen, whatever light MediaPipe
    // had: in a dim room it rated the throwing hand under 0.5 for seconds and the hand froze.
    let in_picture =
        |i: usize| (0.0..1.0).contains(&p.image[i].x) && (0.0..1.0).contains(&p.image[i].y);
    let visibility = std::array::from_fn(|i| {
        let v = p.image[i].visibility;
        if in_picture(i) && confirmed[i] {
            v.max(VISIBLE)
        } else {
            v
        }
    });
    Some(skeleton_from_points(&points, &visibility))
}

/// Depth camera pixel of a Kinect-space point (not mirrored).
fn depth_pixel(p: [f32; 3]) -> (i32, i32) {
    let z = p[2].max(0.1);
    (
        (-p[0] / z * D_F[0] + D_C[0]) as i32,
        (-p[1] / z * D_F[1] + D_C[1]) as i32,
    )
}

/// The game's 320x240 depth picture: every pixel's depth in mm << 3, mirrored like the
/// console's, with player index `slot + 1` in the low 3 bits where `s`'s silhouette is: the
/// depth region connected to the player's torso, cut at the feet so the floor stays out. `up` is
/// up in camera space (the accelerometer's): a tilted camera's own y is not height.
pub fn nui_depth(depth_mm: &[u16], s: Option<&Skeleton>, slot: usize, up: [f32; 3]) -> Vec<u16> {
    let mut mask = vec![false; WIDTH * HEIGHT];
    if let Some(s) = s {
        silhouette(depth_mm, s, up, &mut mask);
    }
    let index = slot as u16 + 1;
    let (w, h) = (WIDTH / 2, HEIGHT / 2);
    let mut out = vec![0u16; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = 2 * y * WIDTH + 2 * x;
            let d = depth_mm[i].min(8191) << 3;
            out[y * w + (w - 1 - x)] = if mask[i] { d | index } else { d };
        }
    }
    out
}

/// Skeleton bones and the maximum 3D distance (metres) a silhouette pixel may sit from each
/// bone's centerline: wide enough on the torso for chest and clothing, tight on shins and feet
/// so floor clutter or furniture touching a foot stays out of the player's Kinect image.
const BONES: [(usize, usize, f32); 19] = [
    (joint::HIP_CENTER, joint::SPINE, 0.28),
    (joint::SPINE, joint::SHOULDER_CENTER, 0.28),
    (joint::SHOULDER_CENTER, joint::HEAD, 0.22),
    (joint::SHOULDER_CENTER, joint::SHOULDER_L, 0.24),
    (joint::SHOULDER_L, joint::ELBOW_L, 0.17),
    (joint::ELBOW_L, joint::WRIST_L, 0.14),
    (joint::WRIST_L, joint::HAND_L, 0.14),
    (joint::SHOULDER_CENTER, joint::SHOULDER_R, 0.24),
    (joint::SHOULDER_R, joint::ELBOW_R, 0.17),
    (joint::ELBOW_R, joint::WRIST_R, 0.14),
    (joint::WRIST_R, joint::HAND_R, 0.14),
    (joint::HIP_CENTER, joint::HIP_L, 0.24),
    (joint::HIP_L, joint::KNEE_L, 0.17),
    (joint::KNEE_L, joint::ANKLE_L, 0.115),
    (joint::ANKLE_L, joint::FOOT_L, 0.08),
    (joint::HIP_CENTER, joint::HIP_R, 0.24),
    (joint::HIP_R, joint::KNEE_R, 0.17),
    (joint::KNEE_R, joint::ANKLE_R, 0.115),
    (joint::ANKLE_R, joint::FOOT_R, 0.08),
];

/// True when Kinect-space point `p` is within the bone's body radius of one of `s`'s bones.
fn near_bone(s: &Skeleton, p: [f32; 3]) -> bool {
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    BONES.iter().any(|&(a, b, r)| {
        // Distal foot bones whose tip was only guessed (occluded / off-frame) tighten slightly so
        // nearby objects do not attach to an inferred foot position.
        let radius = if (b == joint::FOOT_L || b == joint::FOOT_R) && s.joint_states[b] != 2 {
            0.06
        } else {
            r
        };
        let (a, b) = (s.joints[a], s.joints[b]);
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
        let t = (dot(ap, ab) / dot(ab, ab).max(1e-6)).clamp(0.0, 1.0);
        let off = [ap[0] - t * ab[0], ap[1] - t * ab[1], ap[2] - t * ab[2]];
        dot(off, off) < radius * radius
    })
}

/// Marks in `mask` (every 2nd pixel, what the 320x240 picture samples) the depth region
/// connected to `s`'s torso and close to its bones.
fn silhouette(depth_mm: &[u16], s: &Skeleton, up: [f32; 3], mask: &mut [bool]) {
    let height = |p: [f32; 3]| p[0] * up[0] + p[1] * up[1] + p[2] * up[2];
    // Cut off the floor (and low objects resting on it): prefer tracked feet, else fall back to
    // tracked ankles minus an ankle-to-sole offset so occluded feet still get a floor bound.
    let floor_cut = [joint::FOOT_L, joint::FOOT_R]
        .into_iter()
        .filter(|&j| s.joint_states[j] == 2)
        .map(|j| height(s.joints[j]) + 0.015)
        .reduce(f32::min)
        .or_else(|| {
            [joint::ANKLE_L, joint::ANKLE_R]
                .into_iter()
                .filter(|&j| s.joint_states[j] == 2)
                .map(|j| height(s.joints[j]) - 0.08)
                .reduce(f32::min)
        });
    let lower_y = [joint::KNEE_L, joint::KNEE_R]
        .into_iter()
        .map(|j| height(s.joints[j]))
        .reduce(f32::max);
    let body_z = s.joints[joint::SPINE][2];
    let pixel_point = |i: usize| -> Option<[f32; 3]> {
        let d = depth_mm[i];
        let z = f32::from(d) / 1000.0;
        if d == 0 || (z - body_z).abs() > 1.0 {
            return None;
        }
        // Kinect-space point of this pixel (depth_pixel inverted).
        let x = -((i % WIDTH) as f32 - D_C[0]) / D_F[0] * z;
        let y = -((i / WIDTH) as f32 - D_C[1]) / D_F[1] * z;
        Some([x, y, z])
    };
    let fits = |i: usize| {
        let Some(p) = pixel_point(i) else {
            return false;
        };
        floor_cut.is_none_or(|cut| height(p) > cut) && near_bone(s, p)
    };
    let mut todo: Vec<usize> = [joint::SPINE, joint::SHOULDER_CENTER, joint::HIP_CENTER]
        .into_iter()
        .map(|j| depth_pixel(s.joints[j]))
        .filter(|&(x, y)| (0..WIDTH as i32).contains(&x) && (0..HEIGHT as i32).contains(&y))
        .map(|(x, y)| (y as usize & !1) * WIDTH + (x as usize & !1))
        .filter(|&i| fits(i))
        .collect();
    for &i in &todo {
        mask[i] = true;
    }
    while let Some(i) = todo.pop() {
        let (x, y) = (i % WIDTH, i / WIDTH);
        let edge_mm = if lower_y
            .zip(pixel_point(i))
            .is_some_and(|(ky, p)| height(p) < ky)
        {
            LOWER_EDGE_MM
        } else {
            EDGE_MM
        };
        for (nx, ny) in [
            (x.wrapping_sub(2), y),
            (x + 2, y),
            (x, y.wrapping_sub(2)),
            (x, y + 2),
        ] {
            if nx >= WIDTH || ny >= HEIGHT {
                continue;
            }
            let n = ny * WIDTH + nx;
            if !mask[n]
                && fits(n)
                && (i32::from(depth_mm[n]) - i32::from(depth_mm[i])).abs() < edge_mm
            {
                mask[n] = true;
                todo.push(n);
            }
        }
    }
}

/// True when the joint was seen (not guessed) by MediaPipe.
pub fn seen(p: &Pose, i: usize) -> bool {
    p.image[i].visibility >= VISIBLE
}

/// Torso length (shoulder centre to hip centre, metres) of a real person, child to tall adult.
/// MediaPipe took a wreath on the wall for a person: measured, its torso was 0.19 m.
const TORSO_M: std::ops::Range<f32> = 0.28..0.82;
/// Shoulder span (left to right shoulder, metres) of a real person (even angled sideways).
const SHOULDERS_M: std::ops::Range<f32> = 0.16..0.72;
/// Distance from shoulder centre to head (metres) of a real person.
const HEAD_M: std::ops::Range<f32> = 0.10..0.42;
/// Play-area depth range (metres) where a real player stands in front of the Kinect.
const DEPTH_M: std::ops::Range<f32> = 0.55..4.8;

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt()
}

/// How far (metres) the hips may move from where the player last was and still be the player.
const SAME_PLAYER_M: f32 = 0.4;

/// True for a person ([`is_person`]), and for the player already tracked, whose hips were at
/// `player_hips`, in any pose: bowling, a player bends over and the swinging arm hides the hips,
/// and dropping them for that lost them for the 5 s their place is then skipped.
pub fn is_player(s: &Skeleton, player_hips: Option<[f32; 3]>) -> bool {
    let hips = s.joints[joint::HIP_CENTER];
    is_person(s)
        || player_hips.is_some_and(|p| dist3(hips, p) < SAME_PLAYER_M && DEPTH_M.contains(&hips[2]))
}

/// True when the skeleton, measured with depth, has the proportions, posture, and visibility of a
/// real person rather than furniture, a wall decoration, or a hallucinated background pose.
pub fn is_person(s: &Skeleton) -> bool {
    let sh_c = s.joints[joint::SHOULDER_CENTER];
    let hip_c = s.joints[joint::HIP_CENTER];
    let head = s.joints[joint::HEAD];
    let sh_l = s.joints[joint::SHOULDER_L];
    let sh_r = s.joints[joint::SHOULDER_R];

    // Core upper-body landmarks must be genuinely observed, not purely guessed.
    let core_seen = [
        joint::HEAD,
        joint::SHOULDER_L,
        joint::SHOULDER_R,
        joint::HIP_L,
        joint::HIP_R,
    ]
    .into_iter()
    .filter(|&j| s.joint_states[j] == 2)
    .count();
    let shoulder_seen =
        s.joint_states[joint::SHOULDER_L] == 2 || s.joint_states[joint::SHOULDER_R] == 2;
    if core_seen < 3 || !shoulder_seen {
        return false;
    }

    let torso = dist3(sh_c, hip_c);
    let shoulders = dist3(sh_l, sh_r);
    let head_neck = dist3(head, sh_c);
    let ratio = torso / shoulders.max(1e-3);

    TORSO_M.contains(&torso)
        && SHOULDERS_M.contains(&shoulders)
        && HEAD_M.contains(&head_neck)
        && (0.55..=3.0).contains(&ratio)
        && DEPTH_M.contains(&hip_c[2])
        && head[1] > hip_c[1] + 0.15
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joints::synthetic;

    /// A flat wall `wall` mm away with a box-shaped person at `body` mm covering the depth
    /// pixels where the synthetic pose stands (x 220..420, y 60..460).
    fn scene(wall: u16, body: u16) -> Vec<u16> {
        let mut d = vec![wall; WIDTH * HEIGHT];
        for y in 60..460 {
            for x in 220..420 {
                d[y * WIDTH + x] = body;
            }
        }
        d
    }

    #[test]
    fn registration_lands_depth_near_its_colour_pixel() {
        let reg = registered(&vec![2000; WIDTH * HEIGHT]);
        // The colour camera is 2.5 cm beside the depth camera: centre depth lands near centre.
        let at = |u: usize, v: usize| reg[v * WIDTH + u];
        assert_eq!(at(320, 260), 2000);
        assert_eq!(
            at(0, 0),
            0,
            "the colour camera sees wider than the depth camera"
        );
    }

    #[test]
    fn joints_take_their_measured_depth() {
        let p = synthetic(2.5, 0.0);
        let s = skeleton(&p, &scene(4000, 2100)).unwrap();
        let hip = s.joints[joint::HIP_CENTER];
        assert!(
            (hip[2] - 2.1).abs() < 0.02,
            "measured, not 2.5 m from body size: {hip:?}"
        );
        assert!(hip[0].abs() < 0.1 && hip[1].abs() < 0.15, "{hip:?}");
        let (l, r) = (s.joints[joint::SHOULDER_L], s.joints[joint::SHOULDER_R]);
        assert!(l[0] < r[0], "player's right is +x: {l:?} {r:?}");
    }

    /// `scene(4000, 2100)` with the right hand's colour pixels `off_mm` behind the body.
    fn hand_off_body(p: &Pose, off_mm: u16) -> Vec<u16> {
        let mut d = scene(4000, 2100);
        for i in [16, 18, 20] {
            let (u, v) = (p.image[i].x * WIDTH as f32, p.image[i].y * HEIGHT as f32);
            for y in (v as usize).saturating_sub(12)..(v as usize + 12).min(HEIGHT) {
                for x in (u as usize).saturating_sub(12)..(u as usize + 12).min(WIDTH) {
                    d[y * WIDTH + x] = 2100 + off_mm;
                }
            }
        }
        d
    }

    #[test]
    fn a_measured_hand_stays_put_when_the_body_model_jumps() {
        // Recorded bowling: MediaPipe's depth of a still hand jumped 0.25 m from frame to frame
        // while the depth camera read it steady. The joint follows the measurement.
        let p = synthetic(2.5, 0.0);
        let d = hand_off_body(&p, 50);
        let mut h = DepthHistory::default();
        let first = h.skeleton(&p, &d).unwrap().joints[joint::HAND_R][2];
        let mut jumped = p.clone();
        for i in [16, 18, 20] {
            jumped.world[i][2] -= 0.40;
        }
        for _ in 0..3 {
            let z = h.skeleton(&jumped, &d).unwrap().joints[joint::HAND_R][2];
            assert!((z - first).abs() < 0.02, "{first} then {z}");
        }
        // With no frame before it, a depth 0.40 m off the model is something else.
        let fresh = skeleton(&jumped, &d).unwrap().joints[joint::HAND_R][2];
        assert!((fresh - first).abs() > 0.2, "{first} then {fresh}");
    }

    #[test]
    fn a_one_frame_depth_spike_is_dropped_and_a_real_move_kept() {
        let p = synthetic(2.5, 0.0);
        let mut h = DepthHistory::default();
        let mut z =
            |off: u16| h.skeleton(&p, &hand_off_body(&p, off)).unwrap().joints[joint::HAND_R][2];
        let still = [z(50), z(50)][1];
        let spike = z(250);
        assert!(
            (spike - still).abs() < 0.02,
            "one frame 0.2 m off is noise: {still} {spike}"
        );
        z(50);
        z(50);
        let (a, b) = (z(250), z(250));
        assert!((a - still).abs() < 0.02, "{still} {a}");
        assert!(
            (b - still - 0.2).abs() < 0.03,
            "a real move shows a frame later: {still} {b}"
        );
    }

    #[test]
    fn depth_that_confirms_a_joint_marks_it_seen_in_dim_light() {
        // In a dim room MediaPipe rated the throwing hand under 0.5 for seconds at a time and
        // the tracker froze it; the depth camera, which needs no light, still measured it.
        let mut p = synthetic(2.5, 0.0);
        for i in [16, 18, 20] {
            p.image[i].visibility = 0.2;
        }
        let s = skeleton(&p, &hand_off_body(&p, 50)).unwrap();
        assert_eq!(
            s.joint_states[joint::HAND_R],
            2,
            "measured where the model puts it"
        );
        // Only the torso is measured; the hand falls on the wall 4 m away.
        let mut wall = vec![4000; WIDTH * HEIGHT];
        for y in 60..330 {
            for x in 270..370 {
                wall[y * WIDTH + x] = 2100;
            }
        }
        let s = skeleton(&p, &wall).unwrap();
        assert_eq!(
            s.joint_states[joint::HAND_R],
            1,
            "the depth there is something else"
        );
        p.image[16].x = -0.1;
        let s = skeleton(&p, &hand_off_body(&p, 50)).unwrap();
        assert_eq!(
            s.joint_states[joint::HAND_R],
            1,
            "a wrist out of the picture stays a guess"
        );
    }

    #[test]
    fn a_joint_over_the_background_keeps_the_body_depth() {
        let p = synthetic(2.5, 0.0);
        // Only the torso is measured; the hands fall on the wall 4 m away.
        let mut d = vec![4000; WIDTH * HEIGHT];
        for y in 60..330 {
            for x in 270..370 {
                d[y * WIDTH + x] = 2100;
            }
        }
        let s = skeleton(&p, &d).unwrap();
        assert!(
            (s.joints[joint::HAND_R][2] - 2.1).abs() < 0.1,
            "{:?}",
            s.joints[joint::HAND_R]
        );
        assert!(
            skeleton(&p, &vec![0; WIDTH * HEIGHT]).is_none(),
            "nothing measured"
        );
    }

    #[test]
    fn torso_depth_is_measured_on_the_body() {
        let mut d = vec![4000u16; WIDTH * HEIGHT];
        for y in 60..460 {
            d[y * WIDTH + 200..y * WIDTH + 440].fill(2100);
        }
        let p = synthetic(2.5, 0.0);
        assert_eq!(torso_depth(&p, &registered(&d)), Some(2.1));
        assert_eq!(torso_depth(&p, &vec![0; WIDTH * HEIGHT]), None);
    }

    #[test]
    fn silhouette_is_the_body_region_mirrored_with_its_player_index() {
        let p = synthetic(2.5, 0.0);
        let mut d = scene(4000, 2100);
        let s = skeleton(&p, &d).unwrap();
        // A hand out past the body box on the depth picture's right, at body depth, and a side
        // wall at the same depth touching it: the hand is the player, the wall is not.
        let (hx, hy) = depth_pixel(s.joints[joint::HAND_L]);
        let (hx, hy) = (hx as usize, hy as usize);
        assert!(hx < 420, "the hand starts inside the body box: {hx}");
        for y in hy - 10..hy + 10 {
            for x in 420..450 {
                d[y * WIDTH + x] = 2100;
            }
        }
        for y in 0..HEIGHT {
            for x in 450..WIDTH {
                d[y * WIDTH + x] = 2100;
            }
        }
        let out = nui_depth(&d, Some(&s), 0, [0.0, 1.0, 0.0]);
        assert_eq!(out.len(), 320 * 240);
        let at = |x: usize, y: usize| out[(y / 2) * 320 + 319 - x / 2];
        let chest = out[120 * 320 + 160];
        assert_eq!((chest & 7, chest >> 3), (1, 2100), "player 1 at 2.1 m");
        let wall = out[10 * 320 + 160];
        assert_eq!(
            (wall & 7, wall >> 3),
            (0, 4000),
            "background keeps its depth, no index"
        );
        // Mirrored: the hand at depth column 430 lands at column 319 - 215, not 215.
        assert_eq!(at(430, hy) & 7, 1, "the hand past the body box");
        assert_eq!(out[(hy / 2) * 320 + 215] & 7, 0);
        assert_eq!(
            (at(600, 100) & 7, at(600, 100) >> 3),
            (0, 2100),
            "a side wall touching the player keeps its depth without the player's index"
        );
        assert!(
            nui_depth(&d, None, 0, [0.0, 1.0, 0.0])
                .iter()
                .all(|v| v & 7 == 0),
            "nobody: no index"
        );
    }

    #[test]
    fn a_tilted_camera_keeps_the_floor_around_the_feet_out_of_the_silhouette() {
        // The Kinect pitched 12 degrees down (Kinect Config), a player 2.5 m away.
        let t = 12f32.to_radians();
        let up = [0.0, t.cos(), -t.sin()];
        let cam = |p: [f32; 3]| {
            [
                p[0],
                p[1] * t.cos() + p[2] * t.sin(),
                -p[1] * t.sin() + p[2] * t.cos(),
            ]
        };
        let world = crate::joints::skeleton_from_pose(&synthetic(2.5, 0.0));
        let foot = world.joints[joint::FOOT_L];
        let mut s = world;
        for j in &mut s.joints {
            *j = cam(*j);
        }
        // Depth picture: floor at the feet's height, a wall 4 m away, and the body as a torso
        // box and a narrow legs box on an upright plane at the player's distance (the feet
        // stand on the floor, so their depth meets the floor's).
        let px = |j: usize| depth_pixel(s.joints[j]);
        let (hip, head) = (px(joint::HIP_CENTER), px(joint::HEAD));
        let (sl, sr, fl) = (
            px(joint::SHOULDER_L),
            px(joint::SHOULDER_R),
            px(joint::FOOT_L),
        );
        let body_z = world.joints[joint::HIP_CENTER][2];
        let mut d = vec![0u16; WIDTH * HEIGHT];
        for v in 0..HEIGHT as i32 {
            for u in 0..WIDTH as i32 {
                let r = [-(u as f32 - D_C[0]) / D_F[0], -(v as f32 - D_C[1]) / D_F[1]];
                let down = r[1] * t.cos() - t.sin();
                let upright = |zw: f32| zw / (r[1] * t.sin() + t.cos());
                let floor = if down < 0.0 { foot[1] / down } else { f32::MAX };
                let torso = (sr.0.min(sl.0) - 10..sr.0.max(sl.0) + 10).contains(&u)
                    && (head.1 - 10..hip.1).contains(&v);
                let legs = (hip.0 - 28..hip.0 + 28).contains(&u) && (hip.1..fl.1).contains(&v);
                // The feet (the legs' last rows) rest on the floor: their depth is the floor's,
                // so the floor around them touches the player as in a real picture.
                let z = if legs && v >= fl.1 - 24 {
                    floor
                } else if torso || legs {
                    upright(body_z).min(floor)
                } else {
                    upright(4.0).min(floor)
                };
                d[v as usize * WIDTH + u as usize] = (z * 1000.0) as u16;
            }
        }
        let out = nui_depth(&d, Some(&s), 0, up);
        let at = |p: [f32; 3]| {
            let (x, y) = depth_pixel(p);
            out[(y as usize / 2) * 320 + 319 - x as usize / 2]
        };
        assert_eq!(at(s.joints[joint::SPINE]) & 7, 1, "the body is the player");
        // Floor 0.25 m behind and 0.1 m outside the foot: near the foot bone, and higher than
        // the foot along the tilted camera's own y.
        let behind = cam([foot[0] + 0.1 * foot[0].signum(), foot[1], foot[2] + 0.25]);
        assert_eq!(
            at(behind) & 7,
            0,
            "the floor around the feet is not the player"
        );
    }

    #[test]
    fn a_person_sized_thing_is_a_person_and_a_wreath_is_not() {
        let p = synthetic(2.5, 0.0);
        let s = skeleton(&p, &scene(4000, 2100)).unwrap();
        assert!(is_person(&s));
        // The same shape a third the size on a wall 1.9 m away: a decoration, not a player.
        let mut small = p.clone();
        for l in &mut small.image {
            l.x = 0.5 + (l.x - 0.5) * 0.3;
            l.y = 0.5 + (l.y - 0.5) * 0.3;
        }
        let wall = skeleton(&small, &vec![1900; WIDTH * HEIGHT]).unwrap();
        assert!(!is_person(&wall), "{:?}", wall.joints[joint::SPINE]);
    }

    #[test]
    fn object_touching_the_foot_stays_out_of_the_silhouette() {
        let p = synthetic(2.5, 0.0);
        let mut d = scene(4000, 2100);
        let s = skeleton(&p, &d).unwrap();
        let foot = s.joints[joint::FOOT_L];
        // A solid object sitting at body depth right beside/touching the player's left foot
        // (from the foot outward to 0.28 m laterally and 0.03..0.22 m above the foot).
        let (fx, fy) = depth_pixel(foot);
        let (ox, _oy) = depth_pixel([foot[0] - 0.16, foot[1] + 0.08, foot[2]]);
        let (x0, x1) = (fx.min(ox) as usize, fx.max(ox) as usize + 16);
        let (y0, y1) = ((fy - 50).max(0) as usize, fy as usize);
        for y in y0..y1 {
            for x in x0..x1.min(WIDTH) {
                d[y * WIDTH + x] = 2100;
            }
        }
        let out = nui_depth(&d, Some(&s), 0, [0.0, 1.0, 0.0]);
        let at = |pt: [f32; 3]| {
            let (x, y) = depth_pixel(pt);
            out[(y as usize / 2) * 320 + 319 - x as usize / 2]
        };
        // The player's shin/ankle just above the foot stays in the silhouette.
        let shin = [foot[0], foot[1] + 0.08, foot[2]];
        assert_eq!(at(shin) & 7, 1, "player's lower leg stays in silhouette");
        // An object 0.16 m beside the foot (previously swallowed by 0.30 m BODY_M) stays out.
        let obj = [foot[0] - 0.16, foot[1] + 0.08, foot[2]];
        assert_eq!(
            at(obj) & 7,
            0,
            "object touching the foot must not bleed into the player silhouette"
        );
    }

    #[test]
    fn is_person_rejects_furniture_upside_down_and_hallucinated_poses() {
        let base = skeleton(&synthetic(2.5, 0.0), &scene(4000, 2100)).unwrap();
        assert!(is_person(&base), "normal adult");

        // Leaning sideways / forward ~35 deg still counts as a person.
        let mut leaning = base;
        leaning.joints[joint::HEAD][0] += 0.12;
        leaning.joints[joint::HEAD][1] -= 0.06;
        assert!(is_person(&leaning), "leaning player");

        // Oversized wardrobe / doorway (torso > 0.82 m).
        let mut door = base;
        door.joints[joint::SHOULDER_CENTER][1] += 0.50;
        door.joints[joint::HEAD][1] += 0.50;
        assert!(!is_person(&door), "oversized doorway");

        // Wide flat furniture (shoulders > 0.72 m).
        let mut sofa = base;
        sofa.joints[joint::SHOULDER_L][0] = -0.50;
        sofa.joints[joint::SHOULDER_R][0] = 0.50;
        assert!(!is_person(&sofa), "wide sofa");

        // Skinny pole / lamp (shoulders < 0.16 m).
        let mut pole = base;
        pole.joints[joint::SHOULDER_L][0] = -0.04;
        pole.joints[joint::SHOULDER_R][0] = 0.04;
        assert!(!is_person(&pole), "skinny pole");

        // Upside-down / horizontal false detection.
        let mut flipped = base;
        flipped.joints[joint::HEAD][1] = flipped.joints[joint::HIP_CENTER][1] - 0.20;
        assert!(!is_person(&flipped), "upside-down detection");

        // Hallucinated pose where MediaPipe only guessed core joints.
        let mut ghost = base;
        ghost.joint_states = [1; 20];
        assert!(!is_person(&ghost), "hallucinated low-visibility pose");
    }

    #[test]
    fn the_player_bowling_is_not_taken_for_an_object() {
        let base = skeleton(&synthetic(2.5, 0.0), &scene(4000, 2100)).unwrap();
        // Bent over with the swinging arm in front of the hips: MediaPipe only guesses them.
        let mut bowling = base;
        for j in [joint::HIP_L, joint::HIP_R, joint::SHOULDER_R] {
            bowling.joint_states[j] = 1;
        }
        assert!(!is_person(&bowling), "a stranger in that pose is not taken");
        let hips = base.joints[joint::HIP_CENTER];
        assert!(
            is_player(&bowling, Some(hips)),
            "the player stays the player"
        );

        // Something that is no person, half a metre from where the player was, stays out.
        let mut shelf = bowling;
        shelf.joints.iter_mut().for_each(|j| j[0] += 0.6);
        assert!(!is_player(&shelf, Some(hips)));
        assert!(!is_player(&bowling, None), "nobody tracked yet");
    }

    /// Live: one Kinect frame to generated/scratch/kinect_snapshot.ppm. Left: the colour picture
    /// MediaPipe gets, with its joints (green seen, red guessed). Right: depth registered to the
    /// colour picture (near bright, no reading blue), same joints.
    /// `cargo test --release -p xenrust-kinect -- --ignored kinect_snapshot --nocapture`
    #[test]
    #[ignore]
    fn kinect_snapshot() {
        use crate::kinect360::Kinect360;
        use crate::pose::{Backend, PoseEstimator};
        use std::time::Duration;
        let k = Kinect360::open().unwrap();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut est =
            PoseEstimator::new_with_backend(&root.join("models"), 1, Backend::from_env()).unwrap();
        let (mut last, mut got, mut seen) = (None, None, 0);
        for i in 0..60 {
            let (rgb, t, d) = k.next(last, Duration::from_secs(1)).unwrap();
            last = Some(t);
            let poses = est.process(&rgb, i * 33).unwrap();
            seen += usize::from(!poses.is_empty());
            if let Some(d) = d {
                got = Some((rgb, d, poses));
            }
        }
        let (rgb, d, poses) = got.unwrap();
        println!("person found in {seen} of 60 frames");
        let reg = registered(&d);
        let mut img = vec![0u8; 2 * WIDTH * HEIGHT * 3];
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let (i, o) = (y * WIDTH + x, (y * 2 * WIDTH + x) * 3);
                img[o..o + 3].copy_from_slice(&rgb[i * 3..i * 3 + 3]);
                let px = match reg[i] {
                    0 => [0, 0, 120],
                    mm => [(255 - (u32::from(mm) / 20).min(235)) as u8; 3],
                };
                img[o + WIDTH * 3..o + WIDTH * 3 + 3].copy_from_slice(&px);
            }
        }
        if let Some(p) = poses.first() {
            for (i, l) in p.image.iter().enumerate() {
                let (u, v) = (l.x * WIDTH as f32, l.y * HEIGHT as f32);
                let c = if seen_joint(p, i) {
                    [0, 255, 0]
                } else {
                    [255, 0, 0]
                };
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        let (x, y) = (u as i32 + dx, v as i32 + dy);
                        if (0..WIDTH as i32).contains(&x) && (0..HEIGHT as i32).contains(&y) {
                            for panel in [0, WIDTH] {
                                let o = (y as usize * 2 * WIDTH + x as usize + panel) * 3;
                                img[o..o + 3].copy_from_slice(&c);
                            }
                        }
                    }
                }
            }
            for i in [11, 12, 23, 24, 15, 16] {
                let (u, v) = (p.image[i].x * WIDTH as f32, p.image[i].y * HEIGHT as f32);
                println!(
                    "joint {i}: pixel ({u:.0}, {v:.0}) depth {:?}",
                    depth_at(&reg, u, v)
                );
            }
            println!("hip: {:?}", skeleton(p, &d).map(|s| s.position));
        }
        let path = root.join("generated/scratch/kinect_snapshot.ppm");
        let mut out = format!("P6 {} {} 255\n", 2 * WIDTH, HEIGHT).into_bytes();
        out.extend_from_slice(&img);
        std::fs::write(&path, out).unwrap();
        println!("wrote {}", path.display());
    }

    fn seen_joint(p: &Pose, i: usize) -> bool {
        seen(p, i)
    }
}

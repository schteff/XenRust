//! Frame to frame: which tracking id the player has, and where the floor is.

use crate::frame::{Skeleton, SkeletonFrame, joint};
use crate::joints::skeleton_from_pose;
use crate::pose::Pose;

/// Gravity normal of a level camera: up, like the floor normal (Kinect Adventures takes it as
/// (-x, y, z) of the accelerometer, y > 0 when level). The game levels each skeleton with it
/// before the hand cursor; pointing down turned them upside down and froze the cursor.
pub const GRAVITY: [f32; 4] = [0.0, 1.0, 0.0, 0.0];
/// Time constant of the floor height smoothing, in seconds.
pub const FLOOR_TAU_S: f32 = 1.0;
/// How long the player must not be seen before their tracking id is released. Pose tracking
/// drops frames on fast moves, or reads someone who walks past; the game must not see a new
/// player for that (Kinect Sports asks who plays again, in the middle of a match).
pub const LOST_AFTER_S: f32 = 2.0;
/// Nobody moves this far (metres, over the floor) between two frames: it is another person.
const JUMP_M: f32 = 0.7;
/// Hip depth (Z) jitter deadband (metres): `px_per_m` pixel noise easily swings raw Z by 5-12 cm
/// frame-to-frame when standing still; damping below this eliminates whole-body depth pumping.
const Z_DEADBAND_M: f32 = 0.15;
/// Above this sustained Z delta (metres), depth tracks large steps forward/backward faster.
const Z_FAST_M: f32 = 0.40;
/// Maximum whole-body Z change per second (m/s) when damping noise: humans in a play area do not
/// oscillate 3 m/s toward and away from the camera every 33 ms.
const MAX_Z_SPEED_MPS: f32 = 1.8;
/// Per-joint 3D step (metres) below which only the One Euro filter applies: standing still must
/// not create fake joint velocity (which caused false OK/Good in Just Dance).
const STILL_LO_M: f32 = 0.018;
/// Per-joint 3D displacement (metres) where smoothing ramps all the way to `alpha = 1.0` so real
/// dance motions pass through with zero added lag.
const STILL_HI_M: f32 = 0.042;

/// One Euro filter of seen joints (Casiez et al. 2012): a joint at rest is smoothed with this
/// cutoff (Hz), and every m/s of steady speed raises it by `SPEED_CUTOFF_HZ`. Jitter goes back
/// and forth, so its averaged speed stays near zero and it is smoothed; a hand gliding to a button
/// keeps its direction and is followed closely. The speed itself is averaged at `SPEED_AVG_HZ`.
const REST_CUTOFF_HZ: f32 = 1.0;
const SPEED_CUTOFF_HZ: f32 = 10.0;
const SPEED_AVG_HZ: f32 = 1.0;

/// The share of the way to a new sample that a low-pass filter at `cutoff_hz` moves in `dt` s.
fn low_pass(cutoff_hz: f32, dt: f32) -> f32 {
    let tau = 1.0 / (std::f32::consts::TAU * cutoff_hz);
    dt / (dt + tau)
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Default)]
pub struct Tracker {
    /// Id of the player in view; None once nobody was seen for LOST_AFTER_S.
    tracking_id: Option<u32>,
    last_id: u32,
    missing_s: f32,
    /// The last frame showed someone who is not the player: look for the player again.
    pub lost_to_other: bool,
    /// Floor height below the camera (plane d), once someone was seen.
    floor_d: Option<f32>,
    /// Filtered hip depth (metres) for the currently tracked player.
    filt_z: Option<f32>,
    /// Filtered 20 Kinect joints (metres) for the currently tracked player.
    filt_joints: Option<[[f32; 3]; 20]>,
    /// Their averaged velocity (m/s), for the One Euro filter.
    joint_speed: [[f32; 3]; 20],
}

impl Tracker {
    /// A tracker whose players get tracking ids from `first` + 1 on: a second player's tracker
    /// must not hand the game the first one's ids.
    pub fn numbered_from(first: u32) -> Self {
        Self {
            last_id: first,
            ..Self::default()
        }
    }

    /// The skeleton frame for these poses, `dt_s` seconds after the previous one.
    pub fn frame(&mut self, poses: &[Pose], dt_s: f32) -> SkeletonFrame {
        // shortcut: only poses[0], in slot 0; with 2 players, one slot and id per person.
        let up = [GRAVITY[0], GRAVITY[1], GRAVITY[2]];
        self.track(poses.first().map(skeleton_from_pose), dt_s, true, up)
    }

    /// The skeleton frame for this player (None: nobody seen), `dt_s` seconds after the
    /// previous one. `z_filter` smooths the hip depth, for depth estimated from body size. `up`
    /// is the up direction in camera space (a tilted Kinect's accelerometer), for the game's
    /// gravity and the floor.
    pub fn track(
        &mut self,
        s: Option<Skeleton>,
        dt_s: f32,
        z_filter: bool,
        up: [f32; 3],
    ) -> SkeletonFrame {
        let mut f = SkeletonFrame {
            gravity: [up[0], up[1], up[2], 0.0],
            ..Default::default()
        };
        let dt = dt_s.clamp(0.001, 0.25);
        let known = self.tracking_id.and(self.filt_joints);
        self.lost_to_other = s.is_some_and(|s| {
            known.is_some_and(|j| {
                let at = j[joint::HIP_CENTER];
                (s.position[0] - at[0]).hypot(s.position[2] - at[2]) > JUMP_M
            })
        });
        if let Some(mut s) = s.filter(|_| !self.lost_to_other) {
            self.missing_s = 0.0;
            s.tracking_id = *self.tracking_id.get_or_insert_with(|| {
                self.last_id += 1;
                self.last_id
            });
            // 1. Velocity-adaptive hip depth filter: stops 2D torso pixel jitter from pumping Z
            //    (and all 20 joints + the 320x240 depth silhouette) while standing still.
            let raw_hip = s.position;
            let raw_z = raw_hip[2].max(0.1);
            let z_filt = match self.filt_z {
                Some(prev_z) if z_filter => {
                    let dz = raw_z - prev_z;
                    let base = (dt / 0.50).clamp(0.02, 0.12);
                    let blend = smoothstep(Z_DEADBAND_M, Z_FAST_M, dz.abs());
                    let alpha = base + (0.45 - base) * blend;
                    let max_step = MAX_Z_SPEED_MPS * dt;
                    prev_z + (dz * alpha).clamp(-max_step, max_step)
                }
                _ => raw_z,
            };
            self.filt_z = Some(z_filt);
            // Re-anchor all joints to `z_filt` while keeping projected camera (u, v) invariant.
            let z_ratio = z_filt / raw_z;
            let shift = [
                raw_hip[0] * (z_ratio - 1.0),
                raw_hip[1] * (z_ratio - 1.0),
                z_filt - raw_z,
            ];
            for j in &mut s.joints {
                j[0] += shift[0];
                j[1] += shift[1];
                j[2] += shift[2];
            }

            // 2. Per-joint One Euro filter: smooths jitter (never freezing the skeleton) and
            //    follows steady moves closely; real dance moves (>= 4.2 cm/frame) pass at
            //    alpha = 1.0 with zero lag.
            //    Joints MediaPipe only guesses (out of frame, hidden) never move on their own: a
            //    webcam test with the hands out of view measured guesses jumping 18 cm a frame
            //    there and back, which the game scored as dancing. They follow the body (the
            //    hip's filtered step) and drift slowly toward the guess.
            if let Some(prev) = &mut self.filt_joints {
                let still_alpha = (dt / 0.65).clamp(0.025, 0.07);
                let old_hip = prev[joint::HIP_CENTER];
                let seen = |i: usize| s.joint_states[i] == 2;
                let mut out = s.joints;
                let speed_alpha = low_pass(SPEED_AVG_HZ, dt);
                for i in (0..20).filter(|&i| seen(i)) {
                    let v = &mut self.joint_speed[i];
                    for a in 0..3 {
                        v[a] += ((out[i][a] - prev[i][a]) / dt - v[a]) * speed_alpha;
                    }
                    let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                    let follow = low_pass(REST_CUTOFF_HZ + SPEED_CUTOFF_HZ * speed, dt);
                    let dist = (0..3)
                        .map(|a| (out[i][a] - prev[i][a]).powi(2))
                        .sum::<f32>()
                        .sqrt();
                    let blend = smoothstep(STILL_LO_M, STILL_HI_M, dist);
                    let alpha = follow + (1.0 - follow) * blend;
                    for a in 0..3 {
                        prev[i][a] += (out[i][a] - prev[i][a]) * alpha;
                    }
                    out[i] = prev[i];
                }
                let hip_step: [f32; 3] =
                    std::array::from_fn(|a| prev[joint::HIP_CENTER][a] - old_hip[a]);
                for i in (0..20).filter(|&i| !seen(i)) {
                    for a in 0..3 {
                        prev[i][a] += hip_step[a];
                        prev[i][a] += (out[i][a] - prev[i][a]) * still_alpha;
                    }
                    out[i] = prev[i];
                }
                s.joints = out;
            } else {
                self.filt_joints = Some(s.joints);
            }
            s.position = s.joints[joint::HIP_CENTER];

            // Only feet the camera sees: with the legs out of frame MediaPipe guesses them.
            // Height along `up`: a tilted camera's own y is not height.
            let lowest = [joint::FOOT_L, joint::FOOT_R]
                .into_iter()
                .filter(|&j| s.joint_states[j] == 2)
                .map(|j| (0..3).map(|a| s.joints[j][a] * up[a]).sum::<f32>())
                .reduce(f32::min);
            if let Some(y) = lowest {
                let d = self.floor_d.get_or_insert(-y);
                *d += (-y - *d) * (dt_s / FLOOR_TAU_S).min(1.0);
            }
            f.skeletons[0] = s;
        } else {
            self.missing_s += dt_s;
            if self.missing_s > LOST_AFTER_S {
                self.tracking_id = None;
                self.filt_z = None;
                self.filt_joints = None;
                self.joint_speed = [[0.0; 3]; 20];
            }
        }
        if let Some(d) = self.floor_d {
            f.floor = [up[0], up[1], up[2], d];
        }
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joints::{FOCAL_PX, synthetic};

    #[test]
    fn nobody_gives_empty_slots_and_keeps_floor() {
        let mut t = Tracker::default();
        let f = t.frame(&[], 0.033);
        assert!(f.skeletons.iter().all(|s| s.state == 0));
        assert_eq!((f.floor, f.gravity), ([0.0; 4], GRAVITY));
        let seen = t.frame(&[synthetic(2.5, 0.0)], 0.033).floor;
        assert!((seen[3] - 0.85).abs() < 0.01);
        assert_eq!(t.frame(&[], 0.033).floor, seen);
    }

    #[test]
    fn gravity_normal_points_up_like_the_floor_normal() {
        let f = Tracker::default().frame(&[synthetic(2.5, 0.0)], 0.033);
        let dot: f32 = (0..3).map(|i| f.gravity[i] * f.floor[i]).sum();
        assert!(dot > 0.99, "gravity {:?} floor {:?}", f.gravity, f.floor);
    }

    #[test]
    fn id_holds_while_seen_and_changes_after_leaving() {
        let mut t = Tracker::default();
        let p = [synthetic(2.5, 0.0)];
        let a = t.frame(&p, 0.033).skeletons[0].tracking_id;
        assert_eq!(t.frame(&p, 0.033).skeletons[0].tracking_id, a);
        t.frame(&[], LOST_AFTER_S);
        t.frame(&[], 0.3);
        let b = t.frame(&p, 0.033).skeletons[0].tracking_id;
        assert!(a != 0 && b != 0 && b != a);
    }

    #[test]
    fn someone_else_in_view_is_not_the_player() {
        // One frame the pose model reads the person who walks past instead of the player.
        let mut t = Tracker::default();
        let (player, passer) = (synthetic(2.5, 0.0), synthetic(3.6, 0.0));
        let id = t.frame(std::slice::from_ref(&player), 0.033).skeletons[0].tracking_id;
        let f = t.frame(std::slice::from_ref(&passer), 0.033);
        assert_eq!(
            f.skeletons[0].state, 0,
            "the game must not see the player jump"
        );
        assert!(t.lost_to_other, "the camera looks for the player again");
        let f = t.frame(std::slice::from_ref(&player), 0.033);
        assert_eq!((f.skeletons[0].state, f.skeletons[0].tracking_id), (2, id));
        assert!(!t.lost_to_other);
        // The player left for good: the other person plays, as someone new.
        let mut f = t.frame(std::slice::from_ref(&passer), 0.033);
        for _ in 0..80 {
            f = t.frame(std::slice::from_ref(&passer), 0.033);
        }
        assert_eq!(f.skeletons[0].state, 2);
        assert_ne!(f.skeletons[0].tracking_id, id);
    }

    #[test]
    fn brief_loss_keeps_the_id() {
        // MediaPipe drops a frame or two when the player moves fast; the game must not see
        // a new player for that.
        let mut t = Tracker::default();
        let p = [synthetic(2.5, 0.0)];
        let a = t.frame(&p, 0.033).skeletons[0].tracking_id;
        assert_eq!(t.frame(&[], 0.033).skeletons[0].state, 0);
        t.frame(&[], 0.033);
        assert_eq!(t.frame(&p, 0.033).skeletons[0].tracking_id, a);
    }

    #[test]
    fn floor_ignores_guessed_feet() {
        // Laptop on a desk: legs out of frame, MediaPipe guesses the feet.
        let mut t = Tracker::default();
        let mut guessed = synthetic(2.5, 0.0);
        for l in &mut guessed.image[25..33] {
            l.visibility = 0.1;
        }
        assert_eq!(t.frame(&[guessed.clone()], 0.033).floor, [0.0; 4]);
        let seen = t.frame(&[synthetic(2.5, 0.0)], 0.033).floor;
        for w in &mut guessed.world {
            w[1] += 0.3;
        }
        assert_eq!(t.frame(&[guessed], 1.0).floor, seen);
    }

    #[test]
    fn floor_moves_smoothly() {
        let mut t = Tracker::default();
        t.frame(&[synthetic(2.5, 0.0)], 0.033);
        let mut lower = synthetic(2.5, 0.0);
        for w in &mut lower.world {
            w[1] += 0.1;
        }
        let d = t.frame(&[lower], 0.1).floor[3];
        assert!(
            (d - (0.85 + 0.1 * 0.1)).abs() < 0.005,
            "a tenth of the way in 0.1 s"
        );
    }

    #[test]
    fn standing_still_with_pixel_jitter_stays_rock_solid() {
        let mut t = Tracker::default();
        let dt = 1.0 / 30.0;
        let base = synthetic(2.5, 0.0);
        let mut prev = t.frame(std::slice::from_ref(&base), dt).skeletons[0];
        let mut max_raw_vel = 0.0f32;
        let mut max_filt_vel = 0.0f32;
        let mut max_filt_dz = 0.0f32;
        let mut any_drift = false;
        let mut prev_raw = skeleton_from_pose(&base);

        // Simulate 60 frames of realistic BlazePose standing jitter: +/-2 px on shoulders/hips
        // (which pumps raw Z by ~5-10 cm) plus +/-8 mm hand noise.
        for i in 1..=60 {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let mut p = base.clone();
            // Alternating torso scale noise -> raw Z pumps every frame.
            for idx in [11, 12, 23, 24] {
                let sx = if idx == 11 || idx == 23 { 1.0 } else { -1.0 };
                p.image[idx].x += sign * sx * (2.0 / 640.0);
                p.image[idx].y += sign * (if idx < 20 { -1.5 } else { 1.5 }) / 480.0;
            }
            // Small wrist/hand world jitter (~8 mm).
            for idx in [15, 16, 17, 18, 19, 20] {
                p.world[idx][0] += sign * 0.006;
                p.world[idx][1] -= sign * 0.006;
            }
            let raw = skeleton_from_pose(&p);
            let filt = t.frame(&[p], dt).skeletons[0];
            for j in 0..20 {
                let vel = |a: [f32; 3], b: [f32; 3]| {
                    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
                    (dx * dx + dy * dy + dz * dz).sqrt() / dt
                };
                max_raw_vel = max_raw_vel.max(vel(raw.joints[j], prev_raw.joints[j]));
                max_filt_vel = max_filt_vel.max(vel(filt.joints[j], prev.joints[j]));
                if (filt.joints[j][0] - prev.joints[j][0]).abs() > 1e-6 {
                    any_drift = true;
                }
            }
            max_filt_dz = max_filt_dz.max((filt.position[2] - 2.5).abs());
            prev_raw = raw;
            prev = filt;
        }
        assert!(
            max_raw_vel > 1.5,
            "test fixture should create strong raw jitter (got {max_raw_vel:.2} m/s)"
        );
        assert!(
            max_filt_vel < 0.15,
            "filtered standing jitter must stay quiet (got {max_filt_vel:.3} m/s vs raw {max_raw_vel:.2} m/s)"
        );
        assert!(
            max_filt_dz < 0.01,
            "filtered hip Z must stay within 1 cm while standing (got {max_filt_dz:.4} m)"
        );
        assert!(
            any_drift,
            "stillness filter must not bit-freeze the skeleton (auto-pause protection)"
        );
    }

    #[test]
    fn fast_dance_motion_passes_through_without_lag() {
        let mut t = Tracker::default();
        let dt = 1.0 / 30.0;
        let base = synthetic(2.5, 0.0);
        for _ in 0..20 {
            t.frame(std::slice::from_ref(&base), dt);
        }
        // Sudden right-hand dance sweep: 25 cm upward + 15 cm outward in one frame.
        let mut move_pose = base.clone();
        for idx in [16, 18, 20] {
            move_pose.world[idx][0] -= 0.15;
            move_pose.world[idx][1] -= 0.25;
        }
        let expected_hand = skeleton_from_pose(&move_pose).joints[joint::HAND_R];
        let got_hand = t.frame(&[move_pose], dt).skeletons[0].joints[joint::HAND_R];
        let err = (0..3)
            .map(|k| (got_hand[k] - expected_hand[k]).powi(2))
            .sum::<f32>()
            .sqrt();
        assert!(
            err < 0.005,
            "real dance swing should pass with zero lag (err={err:.4} m, got {got_hand:?}, want {expected_hand:?})"
        );
    }

    #[test]
    fn a_hand_moving_slowly_to_a_button_is_followed_closely() {
        // The menu cursor: the hand glides 1 cm a frame for 2/3 s, then stops on the button.
        let mut t = Tracker::default();
        let dt = 1.0 / 30.0;
        let base = synthetic(2.5, 0.0);
        for _ in 0..20 {
            t.frame(std::slice::from_ref(&base), dt);
        }
        let hand_at = |k: usize| {
            let mut p = base.clone();
            for idx in [16, 18, 20] {
                p.world[idx][0] -= 0.01 * k as f32;
            }
            p
        };
        let lag = |t: &mut Tracker, k: usize| {
            let want = skeleton_from_pose(&hand_at(k)).joints[joint::HAND_R][0];
            (t.frame(&[hand_at(k)], dt).skeletons[0].joints[joint::HAND_R][0] - want).abs()
        };
        let moving = (1..=20).map(|k| lag(&mut t, k)).fold(0.0, f32::max);
        assert!(
            moving < 0.015,
            "the cursor trails the hand by {moving:.3} m"
        );
        // Stopped: within 1 cm a quarter of a second later, not drifting in for a second.
        let settled = (0..8).map(|_| lag(&mut t, 20)).last().unwrap_or(1.0);
        assert!(settled < 0.005, "still {settled:.3} m off after stopping");
    }

    #[test]
    fn a_tilted_kinect_gives_the_game_its_gravity_and_the_floor_along_it() {
        // Pitched 10 degrees down: the same player, seen in the tilted camera's axes.
        let t = 10f32.to_radians();
        let up = [0.0, t.cos(), -t.sin()];
        let mut s = skeleton_from_pose(&synthetic(2.5, 0.0));
        for j in &mut s.joints {
            *j = [
                j[0],
                j[1] * t.cos() + j[2] * t.sin(),
                -j[1] * t.sin() + j[2] * t.cos(),
            ];
        }
        let f = Tracker::default().track(Some(s), 0.033, false, up);
        assert_eq!(f.gravity, [up[0], up[1], up[2], 0.0]);
        assert_eq!(&f.floor[..3], &up[..]);
        assert!(
            (f.floor[3] - 0.85).abs() < 0.01,
            "camera height: {:?}",
            f.floor
        );
    }

    #[test]
    fn guessed_hands_follow_the_body_without_jumping() {
        let mut t = Tracker::default();
        let dt = 1.0 / 30.0;
        let mut p = synthetic(2.5, 0.0);
        for i in [15, 16, 17, 18, 19, 20] {
            p.image[i].visibility = 0.1; // hands out of view: MediaPipe guesses them
        }
        let hand = |f: &SkeletonFrame| f.skeletons[0].joints[joint::HAND_R];
        let mut last = hand(&t.frame(std::slice::from_ref(&p), dt));
        for k in 0..30 {
            // The guess jumps 18 cm there and back every frame.
            let mut q = p.clone();
            for i in [16, 18, 20] {
                q.world[i][1] += if k % 2 == 0 { 0.18 } else { -0.18 };
            }
            let now = hand(&t.frame(&[q], dt));
            let step = (0..3)
                .map(|a| (now[a] - last[a]).powi(2))
                .sum::<f32>()
                .sqrt();
            assert!(step < 0.015, "frame {k}: a guessed hand moved {step:.3} m");
            last = now;
        }
        // The whole player steps 30 cm to the side: the guessed hand goes along.
        let before = hand(&t.frame(std::slice::from_ref(&p), dt));
        let side = synthetic(2.5, 0.3 * FOCAL_PX / 2.5);
        let mut side_p = side.clone();
        for i in [15, 16, 17, 18, 19, 20] {
            side_p.image[i].visibility = 0.1;
        }
        let after = hand(&t.frame(&[side_p], dt));
        assert!(
            (after[0] - before[0]).abs() > 0.25,
            "the hand must stay on the body: {before:?} -> {after:?}"
        );
    }

    /// Live, someone standing still in front of the webcam: per-frame hand and wrist movement
    /// before and after the tracker. Prints numbers only; no picture is kept.
    /// `cargo test --release -p xenrust-kinect -- --ignored webcam_jitter --nocapture`
    #[test]
    #[ignore]
    fn webcam_jitter() {
        use crate::camera::Webcam;
        use crate::pose::{Backend, PoseEstimator};
        let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let mut est = PoseEstimator::new_with_backend(&models, 1, Backend::from_env()).unwrap();
        let mut cam = Webcam::open(0).unwrap();
        let mut t = Tracker::default();
        let ends = [joint::HAND_L, joint::HAND_R, joint::WRIST_L, joint::WRIST_R];
        let (start, mut last) = (std::time::Instant::now(), None);
        let (mut prev_raw, mut prev_out): (Option<Skeleton>, Option<Skeleton>) = (None, None);
        // Per frame, the largest hand/wrist step (cm): raw xy, raw z, tracked 3D.
        let (mut xy, mut z, mut out) = (vec![], vec![], vec![]);
        let (mut spikes, mut seen_spikes, mut seen) = (0, 0, 0);
        let mut last_raw_step = [[0f32; 3]; 4];
        for _ in 0..300 {
            let f = cam.read().unwrap();
            let dt = last.map_or(0.033, |l| f.arrived.duration_since(l).as_secs_f32());
            last = Some(f.arrived);
            let ts = f.arrived.duration_since(start).as_millis() as i64;
            let poses = est.process(&f.rgb, ts).unwrap();
            let raw = poses.first().map(skeleton_from_pose);
            let tracked = t.frame(&poses, dt).skeletons[0];
            if let (Some(r), Some(pr), Some(po)) = (&raw, &prev_raw, &prev_out) {
                let (mut mxy, mut mz, mut mo) = (0f32, 0f32, 0f32);
                for (k, &j) in ends.iter().enumerate() {
                    // Relative to the hip: the hip's own depth is filtered separately.
                    let d: [f32; 3] = std::array::from_fn(|a| {
                        (r.joints[j][a] - r.position[a]) - (pr.joints[j][a] - pr.position[a])
                    });
                    mxy = mxy.max(d[0].hypot(d[1]) * 100.0);
                    mz = mz.max(d[2].abs() * 100.0);
                    let o: f32 = (0..3)
                        .map(|a| (tracked.joints[j][a] - po.joints[j][a]).powi(2))
                        .sum::<f32>()
                        .sqrt();
                    mo = mo.max(o * 100.0);
                    let back: f32 = (0..3).map(|a| d[a] * last_raw_step[k][a]).sum();
                    let size = |v: [f32; 3]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    let visible = r.joint_states[j] == 2;
                    seen += usize::from(visible);
                    if size(d) > STILL_HI_M && size(last_raw_step[k]) > STILL_HI_M && back < 0.0 {
                        spikes += 1;
                        seen_spikes += usize::from(visible);
                    }
                    last_raw_step[k] = d;
                }
                xy.push(mxy);
                z.push(mz);
                out.push(mo);
            }
            prev_raw = raw;
            prev_out = (tracked.state == 2).then_some(tracked);
        }
        if out.is_empty() {
            println!("nobody in view");
            return;
        }
        let pct = |v: &mut Vec<f32>| {
            v.sort_by(f32::total_cmp);
            let at = |p: f32| v[((v.len() - 1) as f32 * p) as usize];
            format!(
                "p50 {:.1} p90 {:.1} p99 {:.1} max {:.1}",
                at(0.5),
                at(0.9),
                at(0.99),
                at(1.0)
            )
        };
        let over = |v: &[f32]| v.iter().filter(|&&d| d > STILL_HI_M * 100.0).count();
        let n = out.len();
        let (oxy, oz, oo) = (over(&xy), over(&z), over(&out));
        println!("{n} frames with a person; largest hand/wrist step per frame (cm):");
        println!("raw xy    {} ; {oxy} frames > 4.2 cm", pct(&mut xy));
        println!("raw z     {} ; {oz} frames > 4.2 cm", pct(&mut z));
        println!("tracked   {} ; {oo} frames > 4.2 cm", pct(&mut out));
        println!("there-and-back spikes > 4.2 cm (raw): {spikes}, {seen_spikes} on seen joints");
        println!("hand/wrist seen in {seen} of {} joint-frames", 4 * n);
    }
}

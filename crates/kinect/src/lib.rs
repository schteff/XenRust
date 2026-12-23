//! XenRust's native Kinect: a webcam, or a real Kinect for Xbox 360 over WinUSB, to Xbox 360
//! Kinect skeleton frames.

pub mod camera;
pub mod depth;
pub mod frame;
pub mod fusion;
pub mod joints;
pub mod kinect360;
pub mod pose;
mod record;
pub mod tracker;
pub mod usb;

use std::error::Error;
use std::path::Path;
use std::time::{Duration, Instant};

use camera::Webcam;
use frame::SkeletonFrame;
use kinect360::Kinect360;
use pose::{Backend, PoseEstimator};
use tracker::Tracker;

/// Where the pictures come from.
enum Source {
    Webcam(Webcam),
    /// The Kinect and the arrival of its last colour frame.
    Sensor(Box<Kinect360>, Option<Instant>),
    /// What a Kinect saw earlier (`XENRUST_KINECT_REPLAY`).
    Recording(record::Player),
}

/// The native Kinect: camera, pose estimation and tracker, one skeleton frame per camera frame.
pub struct Kinect {
    source: Source,
    pose: PoseEstimator,
    tracker: Tracker,
    start: Instant,
    last_ts_ms: i64,
    last_arrived: Option<Instant>,
    /// Up in camera space (the Kinect's accelerometer once it tilts) and when it was read.
    up: [f32; 3],
    up_read: Option<Instant>,
    /// The player's hips when last seen, and the frames since.
    player_hips: Option<([f32; 3], u8)>,
    /// With `XENRUST_KINECT_RECORD`.
    recorder: Option<record::Recorder>,
    /// Each joint's last measured depths, for the next frame's.
    depth: fusion::DepthHistory,
}

/// One result: the skeleton frame, the camera image it came from, the camera capture instant,
/// and how long after the camera delivered that image the skeleton was ready.
pub struct KinectFrame {
    pub skeletons: SkeletonFrame,
    pub rgb: Vec<u8>,
    /// With a Kinect: the game's 320x240 depth picture (mm << 3 | player index), measured.
    pub depth: Option<Vec<u16>>,
    pub arrived: Instant,
    pub latency: Duration,
}

impl Kinect {
    /// Opens camera `camera` (0 = the laptop's own) and the pose models in `models`, for one
    /// person, using `XENRUST_POSE_BACKEND` if set or [`Backend::Auto`] otherwise.
    pub fn open(camera: u32, models: &Path) -> Result<Self, Box<dyn Error>> {
        // Models first: the camera thread never ends once started.
        let pose = PoseEstimator::new_with_backend(models, 1, Backend::from_env())?;
        Ok(Self::with(Source::Webcam(Webcam::open(camera)?), pose))
    }

    /// Opens a Kinect for Xbox 360 on the WinUSB driver (docs/KINECT_USB.md): its colour
    /// camera finds the joints, its depth camera measures how far away they are.
    ///
    /// `XENRUST_KINECT_RECORD=<new file>` records what they see, and `XENRUST_KINECT_REPLAY=<file>`
    /// plays that in place of a Kinect (see record.rs).
    pub fn open_sensor(models: &Path) -> Result<Self, Box<dyn Error>> {
        let pose = PoseEstimator::new_with_backend(models, 1, Backend::from_env())?;
        let file = |name| std::env::var_os(name).map(std::path::PathBuf::from);
        let source = if let Some(path) = file("XENRUST_KINECT_REPLAY") {
            println!("[kinect] playing {} in place of a Kinect", path.display());
            Source::Recording(record::Player::open(&path)?)
        } else {
            Source::Sensor(Box::new(Kinect360::open()?), None)
        };
        let mut kinect = Self::with(source, pose);
        if let Some(path) = file("XENRUST_KINECT_RECORD") {
            println!("[kinect] recording to {}", path.display());
            kinect.recorder = Some(record::Recorder::create(&path)?);
        }
        Ok(kinect)
    }

    fn with(source: Source, pose: PoseEstimator) -> Self {
        Kinect {
            source,
            pose,
            tracker: Tracker::default(),
            start: Instant::now(),
            last_ts_ms: -1,
            last_arrived: None,
            up: [0.0, 1.0, 0.0],
            up_read: None,
            player_hips: None,
            recorder: None,
            depth: fusion::DepthHistory::default(),
        }
    }

    /// The Kinect, for its motor and LED; None with a webcam or a recording.
    pub fn sensor(&self) -> Option<&Kinect360> {
        match &self.source {
            Source::Sensor(k, _) => Some(k),
            Source::Webcam(_) | Source::Recording(_) => None,
        }
    }

    /// Waits for the next camera frame and returns its skeleton frame.
    pub fn next_frame(&mut self) -> Result<KinectFrame, Box<dyn Error>> {
        let (rgb, arrived, depth_mm) = match &mut self.source {
            Source::Webcam(cam) => {
                let f = cam.read()?;
                (f.rgb, f.arrived, None)
            }
            Source::Sensor(k, last) => {
                let (rgb, t, depth) = k.next(*last, Duration::from_secs(2))?;
                *last = Some(t);
                (rgb, t, depth)
            }
            Source::Recording(r) => {
                let p = r.next()?;
                let t = self.start + p.at;
                std::thread::sleep(t.saturating_duration_since(Instant::now()));
                self.up = p.up;
                (p.rgb, t, p.depth_mm)
            }
        };
        let since_start = arrived.saturating_duration_since(self.start).as_millis();
        // Pose tracking needs strictly increasing timestamps.
        let ts_ms = (since_start as i64).max(self.last_ts_ms + 1);
        self.last_ts_ms = ts_ms;
        let dt_s = self
            .last_arrived
            .map_or(0.0, |t| arrived.saturating_duration_since(t).as_secs_f32());
        self.last_arrived = Some(arrived);
        let poses = self.pose.process(&rgb, ts_ms)?;
        let (skeletons, depth) = match &depth_mm {
            None => (self.tracker.frame(&poses, dt_s), None),
            Some(d) => {
                // Measured depth needs no hip depth smoothing; a torso the depth camera cannot
                // see (too close, too far) falls back to the size estimate. Something not the
                // size of a person (a wreath on the wall) is dropped so the real player is found.
                let hips = self.player_hips.map(|(h, _)| h);
                let s = match poses.first().map(|p| (p, self.depth.skeleton(p, d))) {
                    Some((_, Some(s))) if fusion::is_player(&s, hips) => Some(s),
                    Some((p, None)) => {
                        let s = joints::skeleton_from_pose(p);
                        if fusion::is_player(&s, hips) {
                            Some(s)
                        } else {
                            self.pose.reject();
                            None
                        }
                    }
                    Some((_, Some(_))) => {
                        self.pose.reject();
                        None
                    }
                    None => None,
                };
                // Where the player is, for a second after they were last seen.
                self.player_hips = match (&s, self.player_hips) {
                    (Some(s), _) => Some((s.joints[frame::joint::HIP_CENTER], 0)),
                    (None, Some((h, n))) if n < 30 => Some((h, n + 1)),
                    (None, _) => None,
                };
                if s.is_none() {
                    // Whoever steps in next starts from their own depths.
                    self.depth = fusion::DepthHistory::default();
                }
                // Once a second: the motor may have tilted the camera (Kinect Config).
                if let Source::Sensor(k, _) = &self.source
                    && self
                        .up_read
                        .is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
                {
                    if let Ok(m) = k.motor_state() {
                        self.up = m.up();
                    }
                    self.up_read = Some(Instant::now());
                }
                let f = self.tracker.track(s, dt_s, false, self.up);
                let player = &f.skeletons[0];
                let nui = fusion::nui_depth(d, (player.state == 2).then_some(player), 0, self.up);
                (f, Some(nui))
            }
        };
        if self.tracker.lost_to_other {
            self.pose.release();
        }
        if let Some(r) = &self.recorder {
            r.push(record::Picture {
                at: arrived.saturating_duration_since(self.start),
                up: self.up,
                rgb: rgb.clone(),
                depth_mm,
            });
        }
        Ok(KinectFrame {
            skeletons,
            rgb,
            depth,
            arrived,
            latency: arrived.elapsed(),
        })
    }
}

/// One frame with a person standing 2.5 m in front of the camera, swaying 1 cm sideways with
/// `phase` (radians): lets the game start a song with nobody at the webcam (unattended runs,
/// `XENRUST_FAKE_PLAYER`). The game pauses a song whose dancer misses every move and resumes by
/// itself: a frozen skeleton pauses about 4 s in, this sway (2.2 px is 1 cm at 2.5 m) about 24 s.
pub fn standing_player(phase: f32) -> SkeletonFrame {
    Tracker::default().frame(&[joints::synthetic(2.5, 2.2 * phase.sin())], 0.033)
}

/// Kinect motor tilt (degrees from level, as [`Kinect360::set_tilt`] takes) that centres the
/// tracked player, head to feet, in the camera's view from `current_deg`; None with nobody
/// tracked. Feet the camera does not see are MediaPipe's guess, close enough to aim.
pub fn centring_tilt(f: &SkeletonFrame, current_deg: f32) -> Option<i32> {
    use frame::joint::{FOOT_L, FOOT_R, HEAD};
    let s = f.skeletons.iter().find(|s| s.state == 2)?;
    let up = |p: [f32; 3]| p[1].atan2(p[2].max(0.1)).to_degrees();
    let centre = (up(s.joints[HEAD]) + (up(s.joints[FOOT_L]) + up(s.joints[FOOT_R])) / 2.0) / 2.0;
    let max = (kinect360::TILT_MAX - 4) as f32;
    Some((current_deg + centre).round().clamp(-max, max) as i32)
}

/// One line on what the game gets from the camera (`--webcam` runs): distance, floor, and where
/// each hand is from its shoulder in Kinect space; the menu cursor needs a hand well in front.
pub fn describe(f: &SkeletonFrame) -> String {
    use frame::joint::{HAND_L, HAND_R, SHOULDER_L, SHOULDER_R};
    let Some(s) = f.skeletons.iter().find(|s| s.state == 2) else {
        return "nobody in view".into();
    };
    let floor = if f.floor[3] > 0.0 {
        format!("floor {:.2} m below the camera", f.floor[3])
    } else {
        "no floor (feet not seen)".into()
    };
    let hand = |name: &str, h: usize, sh: usize| {
        let (hj, sj) = (s.joints[h], s.joints[sh]);
        let seen = if s.joint_states[h] == 2 {
            ""
        } else {
            " (guessed)"
        };
        format!(
            "{name} hand {:+.2} m in front, {:+.2} m above its shoulder{seen}",
            sj[2] - hj[2],
            hj[1] - sj[1]
        )
    };
    format!(
        "player {:.1} m away, {floor}; {}; {}",
        s.position[2],
        hand("right", HAND_R, SHOULDER_R),
        hand("left", HAND_L, SHOULDER_L)
    )
}

/// A fake player's hand over time (`XENRUST_FAKE_PLAYER=45:-0.2/-0.95,50:down`): from each second
/// on, the right hand goes to `x/y` or `x/y/z` as in [`hand_at_player`], or hangs down; three more
/// numbers place the left hand.
#[derive(Debug, Clone, PartialEq)]
pub struct HandScript(Vec<(f32, Option<[f32; 6]>)>);

/// Both hands down, right then left.
const HANGING: [f32; 6] = [-0.25, 0.1, 0.0, 0.25, 0.1, 0.0];

impl HandScript {
    pub fn parse(text: &str) -> Option<Self> {
        let step = |s: &str| {
            let (t, place) = s.split_once(':')?;
            let place = if place == "down" {
                None
            } else {
                let at: Vec<f32> = place
                    .split('/')
                    .map(|v| v.parse().ok())
                    .collect::<Option<_>>()?;
                match at[..] {
                    [x, y] => Some([x, y, -0.33, HANGING[3], HANGING[4], HANGING[5]]),
                    [x, y, z] => Some([x, y, z, HANGING[3], HANGING[4], HANGING[5]]),
                    [x, y, z, lx, ly, lz] => Some([x, y, z, lx, ly, lz]),
                    _ => return None,
                }
            };
            Some((t.parse().ok()?, place))
        };
        text.split(',').map(step).collect::<Option<_>>().map(Self)
    }

    /// The player `t` seconds in. The hand takes half a second to reach its next place.
    pub fn player(&self, t: f32) -> SkeletonFrame {
        let n = self.0.partition_point(|s| s.0 <= t);
        let sway = standing_player(t * std::f32::consts::TAU);
        let Some(&(since, to)) = n.checked_sub(1).map(|i| &self.0[i]) else {
            return sway;
        };
        let from = n.checked_sub(2).and_then(|i| self.0[i].1);
        let k = ((t - since) / 0.5).min(1.0);
        if to.is_none() && (from.is_none() || k >= 1.0) {
            return sway;
        }
        let (a, b) = (from.unwrap_or(HANGING), to.unwrap_or(HANGING));
        // A still hand shakes a little, like a real one.
        let shake = 0.005 * (t * 5.0).sin();
        let mut at = std::array::from_fn(|i| a[i] + (b[i] - a[i]) * k);
        at[0] += shake;
        hand_at_player(at)
    }
}

/// The standing player with the right hand up in front of the chest, circling once per
/// `2 * PI` of `phase` (`XENRUST_FAKE_PLAYER=hand`): the gesture that takes the menu cursor.
pub fn hand_up_player(phase: f32) -> SkeletonFrame {
    let (x, y) = (-0.25 + 0.2 * phase.cos(), -0.45 + 0.2 * phase.sin());
    hand_at_player([x, y, -0.33, HANGING[3], HANGING[4], HANGING[5]])
}

/// The standing player with the right hand at `x`, `y`, `z`: metres from the hips, `x` negative to
/// the person's right, `y` negative up (the shoulders are at -0.5, the top of the head at about
/// -0.8), `z` negative towards the camera. Then the same for the left hand.
pub fn hand_at_player(at: [f32; 6]) -> SkeletonFrame {
    let mut pose = joints::synthetic(2.5, 0.0);
    // MediaPipe right arm: elbow 14, wrist 16, hand points 18/20/22; x < 0 is the person's right.
    // The left arm's points are the odd numbers before them.
    for (arm, out) in [(1, -1.0), (0, 1.0)] {
        let hand = &at[(1 - arm) * 3..];
        let (x, y, z) = (hand[0], hand[1], hand[2]);
        // The elbow hangs below the middle of the arm as far as 28 cm bones let it.
        let (sx, sy) = (-0.2 * out, -0.5);
        let reach = ((x - sx).powi(2) + (y - sy).powi(2) + z * z) / 4.0;
        let drop = (0.28f32.powi(2) - reach).max(0.0).sqrt();
        let elbow = ((sx - x) / 2.0 * out, (sy - y) / 2.0 + drop);
        for (i, dx, dy, z) in [
            (13, elbow.0, elbow.1, z * 0.5),
            (15, 0.0, 0.0, z * 0.9),
            (17, 0.0, -0.08, z),
            (19, 0.0, -0.08, z),
            (21, -0.02, -0.05, z),
        ] {
            let (wx, wy) = (x + dx * out, y + dy);
            pose.world[i + arm] = [wx, wy, z];
            pose.image[i + arm].x = (320.0 + wx * joints::FOCAL_PX / 2.5) / pose::WIDTH as f32;
            pose.image[i + arm].y = (240.0 + wy * joints::FOCAL_PX / 2.5) / pose::HEIGHT as f32;
        }
    }
    Tracker::default().frame(&[pose], 0.033)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standing_player_is_one_tracked_skeleton_on_the_floor() {
        let f = standing_player(0.0);
        assert_eq!(f.skeletons[0].state, 2);
        assert_ne!(f.skeletons[0].tracking_id, 0);
        assert!(f.skeletons[1..].iter().all(|s| s.state == 0));
        assert!(f.floor[3] > 0.5, "floor below the camera: {:?}", f.floor);
    }

    #[test]
    fn the_standing_player_sways_so_the_game_never_sees_a_frozen_skeleton() {
        // A bit-identical skeleton every frame pauses the song about 4 s in.
        let x =
            |phase: f32| standing_player(phase).skeletons[0].joints[frame::joint::HIP_CENTER][0];
        let sway = (x(std::f32::consts::FRAC_PI_2) - x(-std::f32::consts::FRAC_PI_2)).abs();
        assert!((0.01..0.05).contains(&sway), "sway {sway} m");
    }

    #[test]
    fn describe_says_where_each_hand_is_from_its_shoulder() {
        let line = describe(&hand_up_player(0.0));
        assert!(
            line.starts_with("player 2.5 m away, floor 0.85 m below"),
            "{line}"
        );
        assert!(
            line.contains("right hand +0.33 m in front, +0.03 m above"),
            "{line}"
        );
        assert_eq!(describe(&SkeletonFrame::default()), "nobody in view");
    }

    #[test]
    fn a_hand_script_raises_the_hand_above_the_head_and_lowers_it() {
        use frame::joint::{HAND_R, HEAD};
        assert_eq!(HandScript::parse("hand"), None);
        assert_eq!(HandScript::parse("3:0.1"), None);
        let script = HandScript::parse("3:-0.2/-0.95,5:down").unwrap();
        let above = |t: f32| {
            let s = script.player(t).skeletons[0];
            s.joints[HAND_R][1] - s.joints[HEAD][1]
        };
        assert!(above(2.9) < -0.5, "hanging at first");
        assert!(above(3.6) > 0.1, "up: {}", above(3.6));
        assert!(above(5.6) < -0.5, "down again");
    }

    #[test]
    fn the_fake_hand_circles_in_front_of_the_right_shoulder() {
        use frame::joint::{HAND_R, SHOULDER_R};
        let hands: Vec<[f32; 3]> = (0..4)
            .map(|q| {
                let s = hand_up_player(q as f32 * std::f32::consts::FRAC_PI_2).skeletons[0];
                assert!(
                    s.joints[HAND_R][2] < s.joints[SHOULDER_R][2] - 0.2,
                    "in front"
                );
                s.joints[HAND_R]
            })
            .collect();
        let span = |i: usize| {
            hands.iter().map(|h| h[i]).fold(f32::MIN, f32::max)
                - hands.iter().map(|h| h[i]).fold(f32::MAX, f32::min)
        };
        assert!(span(0) > 0.3 && span(1) > 0.3, "circles: {hands:?}");
    }

    #[test]
    fn the_tuner_tilts_toward_the_player_and_holds_when_centred() {
        let f = standing_player(0.0);
        let level = centring_tilt(&f, 0.0).unwrap();
        assert!(
            level.abs() <= 2,
            "a player 0.85 m below a level camera is centred: {level}"
        );
        // The same player 0.5 m higher at 2.5 m: about 11 degrees up, from wherever it was.
        let mut up = f;
        for j in &mut up.skeletons[0].joints {
            j[1] += 0.5;
        }
        assert_eq!(centring_tilt(&up, 5.0), Some(5 + 11 + level));
        assert_eq!(centring_tilt(&SkeletonFrame::default(), 3.0), None);
    }

    fn median(mut v: Vec<f32>) -> f32 {
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    }

    /// Needs the webcam: where each frame's time goes (camera interval, waiting plus JPEG
    /// decode in read(), pose) on each pose backend.
    /// `cargo test --release -p xenrust-kinect -- --ignored pipeline_timing --nocapture`
    #[test]
    #[ignore]
    fn pipeline_timing() {
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let mut cam = Webcam::open(0).unwrap();
        let start = Instant::now();
        let mut ts = 0;
        for backend in [
            Backend::Auto,
            Backend::DirectMl(Some(0)),
            Backend::DirectMl(Some(1)),
        ] {
            let mut pose = PoseEstimator::new_with_backend(&models, 1, backend).unwrap();
            let (mut interval, mut read, mut process, mut latency) =
                (vec![], vec![], vec![], vec![]);
            let mut last = None;
            for _ in 0..120 {
                let t0 = Instant::now();
                let f = cam.read().unwrap();
                let t1 = Instant::now();
                ts = (f.arrived.duration_since(start).as_millis() as i64).max(ts + 1);
                pose.process(&f.rgb, ts).unwrap();
                let t2 = Instant::now();
                if let Some(l) = last.replace(f.arrived) {
                    interval.push(f.arrived.duration_since(l).as_secs_f32() * 1000.0);
                }
                read.push((t1 - t0).as_secs_f32() * 1000.0);
                process.push((t2 - t1).as_secs_f32() * 1000.0);
                latency.push((t2 - f.arrived).as_secs_f32() * 1000.0);
            }
            println!(
                "{backend:?}: camera every {:.1} ms, read {:.1} ms, pose {:.1} ms, latency {:.1} ms",
                median(interval),
                median(read),
                median(process),
                median(latency)
            );
        }
    }

    /// Needs a Kinect on WinUSB: 4 s of skeletons, counting frames with a tracked player and
    /// where. With nobody in front, decorations on the wall must not count.
    /// `cargo test --release -p xenrust-kinect -- --ignored sensor_players_live --nocapture`
    #[test]
    #[ignore]
    fn sensor_players_live() {
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let mut k = Kinect::open_sensor(&models).unwrap();
        let (mut frames, mut tracked, mut z) = (0, 0, vec![]);
        while frames < 120 {
            let f = k.next_frame().unwrap();
            frames += 1;
            let s = &f.skeletons.skeletons[0];
            if s.state == 2 {
                tracked += 1;
                z.push(s.position[2]);
            }
        }
        let zs = if z.is_empty() {
            "-".to_string()
        } else {
            format!("{:.2} m", median(z))
        };
        println!("{tracked} of {frames} frames with a player, median distance {zs}");
    }
}

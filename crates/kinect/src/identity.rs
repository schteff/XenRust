//! Who is who among the people the pose models find. The models track regions of the picture,
//! not people: when one person walks past another, the region of the one in front can end up on
//! the one behind, and the one behind comes back as someone new. Here each person seen gets an id
//! and is remembered by the colour of their torso, where they were heading and, with a Kinect,
//! how far from it they stand (the one in front of a crossing is nearer; the Kinect's own player
//! segmentation goes by depth too), so after a crossing each id goes back to the same body.

use crate::pose::{HEIGHT, Pose, WIDTH};

/// Frames someone out of sight is remembered (10 s at 30 fps): long enough to step out of view
/// and come back.
const FORGET_AFTER: u64 = 300;
/// Torso colour difference (chromaticity, see [`colour`]) worth one unit of cost. Two people in
/// different tops measured about 0.08 apart; one person frame to frame about 0.01, but up to
/// 0.06 from one side of a room to the other (lighting).
const COLOUR_SCALE: f32 = 0.04;
/// Colour counts at most this much: arms in front of the torso (waving, boxing) change it a lot
/// for a moment, and then where someone is says more.
const LOOK_MAX: f32 = 4.0;
/// Distance from where someone was heading (share of the picture width) worth one unit of cost.
const PLACE_SCALE: f32 = 0.2;
/// Cost of calling someone a new person instead of one remembered: more than colour alone can
/// cost, so someone remembered is only replaced by a new id when they are also far from where
/// they were heading.
const NEW_COST: f32 = 8.0;
/// The same while someone remembered is out of sight: whoever comes in is most likely them,
/// back (a 2-player game has no third), even with all clues a little off.
const NEW_COST_MISSING: f32 = 14.0;
/// Hips closer than this (share of the picture width) to someone else's: the torso colour may
/// show the other person too, so it does not update what this person looks like.
const APART: f32 = 0.12;
/// How far someone's remembered colour moves toward each new clear look at them.
const COLOUR_ALPHA: f32 = 0.1;
/// How much of their speed someone out of sight keeps from one frame to the next: people
/// crossing slow down and stop soon after, so the prediction comes to rest at most 1/(1 - this)
/// frames of movement (10) ahead.
const KEEP_SPEED: f32 = 0.9;
/// Distance from the camera (metres) worth one unit of cost: people passing each other are
/// usually half a metre or more apart in depth.
const DEPTH_SCALE: f32 = 0.25;
/// Depth counts at most this much: someone walking toward or away from the camera while hidden
/// changes it, and then the other clues decide.
const DEPTH_MAX: f32 = 3.0;
/// Someone not seen for up to this many frames may still be hidden where they were heading:
/// whoever is found there is not a clear look at anyone.
const HIDDEN_FOR: u64 = 90;

/// Someone seen: what their torso looks like, where their hips were and how they moved.
#[derive(Clone, Debug)]
struct Person {
    id: u32,
    colour: [f32; 3],
    hip: [f32; 2],
    /// Hip movement per frame (picture widths and heights).
    vel: [f32; 2],
    /// Distance of the torso from the Kinect (metres) at the last clear look, when measured.
    z: Option<f32>,
    seen: u64,
}

impl Person {
    /// Where the hips should be on `frame`, keeping the last movement for a while.
    fn hip_at(&self, frame: u64) -> [f32; 2] {
        let ahead = (1.0 - KEEP_SPEED.powi((frame - self.seen) as i32)) / (1.0 - KEEP_SPEED);
        [
            self.hip[0] + self.vel[0] * ahead,
            self.hip[1] + self.vel[1] * ahead,
        ]
    }
}

/// The people seen lately, for giving each found pose the id of the same person as before.
#[derive(Default)]
pub struct People {
    known: Vec<Person>,
    next_id: u32,
}

/// A found pose's hips, torso colour and torso distance from the Kinect.
type Look = ([f32; 2], Option<[f32; 3]>, Option<f32>);

/// Middle of the hips, in picture units (0-1).
fn hip(p: &Pose) -> [f32; 2] {
    let (l, r) = (&p.image[23], &p.image[24]);
    [(l.x + r.x) / 2.0, (l.y + r.y) / 2.0]
}

/// The colour of the middle of the torso (between shoulders and hips) as red and green shares of
/// the brightness, and the brightness (0-1): the shares stay alike when the light changes.
fn colour(rgb: &[u8], p: &Pose) -> Option<[f32; 3]> {
    let pts = [11, 12, 23, 24].map(|i| (p.image[i].x * WIDTH as f32, p.image[i].y * HEIGHT as f32));
    let cx = pts.iter().map(|p| p.0).sum::<f32>() / 4.0;
    let cy = pts.iter().map(|p| p.1).sum::<f32>() / 4.0;
    let span = |f: fn(&(f32, f32)) -> f32| {
        let max = pts.iter().map(f).fold(f32::MIN, f32::max);
        let min = pts.iter().map(f).fold(f32::MAX, f32::min);
        max - min
    };
    let (w, h) = (span(|p| p.0) / 4.0, span(|p| p.1) / 4.0);
    let x0 = (cx - w).max(0.0) as usize;
    let x1 = ((cx + w).max(0.0) as usize).min(WIDTH);
    let y0 = (cy - h).max(0.0) as usize;
    let y1 = ((cy + h).max(0.0) as usize).min(HEIGHT);
    let mut sum = [0u64; 3];
    for y in y0..y1 {
        for x in x0..x1 {
            for (c, s) in sum.iter_mut().enumerate() {
                *s += u64::from(rgb[(y * WIDTH + x) * 3 + c]);
            }
        }
    }
    let n = ((x1.saturating_sub(x0)) * (y1.saturating_sub(y0))) as f32;
    let total = (sum[0] + sum[1] + sum[2]) as f32;
    (n >= 4.0 && total > 0.0).then(|| {
        [
            sum[0] as f32 / total,
            sum[1] as f32 / total,
            total / n / 3.0 / 255.0,
        ]
    })
}

fn colour_gap(a: [f32; 3], b: [f32; 3]) -> f32 {
    // Brightness counts less: a person turning or stepping into shadow changes it most.
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (0.3 * (a[2] - b[2])).powi(2)).sqrt()
}

impl People {
    /// `a` and `b` are each other: they were taken for one another while hidden.
    pub fn swap(&mut self, a: u32, b: u32) {
        for k in &mut self.known {
            k.id = match k.id {
                id if id == a => b,
                id if id == b => a,
                id => id,
            };
        }
    }

    /// The id of the person each of `poses` (found in `rgb` on frame `frame`) shows, in their
    /// order; `depth` is each pose's torso distance from the Kinect, where measured. Someone new
    /// gets the next free id. The order is left alone: the tracker follows the first pose, whose
    /// region moves smoothly, and would take a reordering for a jump.
    pub fn assign(
        &mut self,
        rgb: &[u8],
        depth: &[Option<f32>],
        frame: u64,
        poses: &[Pose],
    ) -> Vec<u32> {
        self.known.retain(|k| frame - k.seen <= FORGET_AFTER);
        let looks: Vec<Look> = poses
            .iter()
            .enumerate()
            .map(|(i, p)| (hip(p), colour(rgb, p), depth.get(i).copied().flatten()))
            .collect();
        // Cost of pose i as known person k.
        let cost = |i: usize, k: &Person| {
            let (h, c, z) = looks[i];
            let at = k.hip_at(frame);
            let place = (h[0] - at[0]).hypot(h[1] - at[1]) / PLACE_SCALE;
            let look = c.map_or(1.0, |c| {
                (colour_gap(c, k.colour) / COLOUR_SCALE).min(LOOK_MAX)
            });
            let far = match (z, k.z) {
                (Some(z), Some(kz)) => ((z - kz).abs() / DEPTH_SCALE).min(DEPTH_MAX),
                _ => 0.0,
            };
            place + look + far
        };
        let new_cost = if self.known.iter().any(|k| k.seen + 1 < frame) {
            NEW_COST_MISSING
        } else {
            NEW_COST
        };
        // Every way to match the poses to remembered people or to no one (new), cheapest first:
        // at most 4 poses and a few people, so trying them all is cheap.
        let n = poses.len();
        let mut best: (f32, Vec<Option<usize>>) = (f32::MAX, vec![None; n]);
        let mut pick = vec![None; n];
        fn search(
            i: usize,
            spent: f32,
            pick: &mut Vec<Option<usize>>,
            best: &mut (f32, Vec<Option<usize>>),
            known: &[Person],
            cost: &dyn Fn(usize, &Person) -> f32,
            new_cost: f32,
        ) {
            if spent >= best.0 {
                return;
            }
            if i == pick.len() {
                *best = (spent, pick.clone());
                return;
            }
            pick[i] = None;
            search(i + 1, spent + new_cost, pick, best, known, cost, new_cost);
            for (k, person) in known.iter().enumerate() {
                if !pick[..i].contains(&Some(k)) {
                    pick[i] = Some(k);
                    search(
                        i + 1,
                        spent + cost(i, person),
                        pick,
                        best,
                        known,
                        cost,
                        new_cost,
                    );
                }
            }
            pick[i] = None;
        }
        search(0, 0.0, &mut pick, &mut best, &self.known, &cost, new_cost);

        // Where the people not found on this frame should be.
        let hidden: Vec<[f32; 2]> = self
            .known
            .iter()
            .enumerate()
            .filter(|(k, p)| !best.1.contains(&Some(*k)) && frame - p.seen <= HIDDEN_FOR)
            .map(|(_, p)| p.hip_at(frame))
            .collect();
        let mut ids = Vec::with_capacity(n);
        for (i, m) in best.1.iter().enumerate() {
            let (h, c, z) = looks[i];
            // A clear look: nobody else's hips close by, seen or hidden (a pose found while two
            // people overlap may show the one in front, or both).
            let clear = looks
                .iter()
                .enumerate()
                .all(|(j, l)| j == i || (l.0[0] - h[0]).abs() > APART)
                && !hidden.iter().any(|at| (at[0] - h[0]).abs() <= APART);
            match *m {
                Some(k) => {
                    let p = &mut self.known[k];
                    let gone = (frame - p.seen).max(1) as f32;
                    for a in 0..2 {
                        let v = (h[a] - p.hip[a]) / gone;
                        p.vel[a] = p.vel[a] * 0.5 + v * 0.5;
                    }
                    p.hip = h;
                    // Depth like colour: with someone close by it may measure them instead.
                    if let Some(z) = z.filter(|_| clear) {
                        p.z = Some(p.z.map_or(z, |old| old + (z - old) * 0.3));
                    }
                    p.seen = frame;
                    if let Some(c) = c.filter(|_| clear) {
                        for a in 0..3 {
                            p.colour[a] += (c[a] - p.colour[a]) * COLOUR_ALPHA;
                        }
                    }
                    ids.push(p.id);
                }
                None => {
                    self.next_id += 1;
                    self.known.push(Person {
                        id: self.next_id,
                        colour: c.unwrap_or([1.0 / 3.0, 1.0 / 3.0, 0.5]),
                        hip: h,
                        vel: [0.0; 2],
                        z,
                        seen: frame,
                    });
                    ids.push(self.next_id);
                }
            }
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl People {
        fn assign_rgb(&mut self, rgb: &[u8], frame: u64, poses: &[Pose]) -> Vec<u32> {
            self.assign(rgb, &[], frame, poses)
        }
    }
    use crate::pose::Landmark;

    /// A pose with its torso around (`x`, 0.5).
    fn person(x: f32) -> Pose {
        let mut p = crate::joints::synthetic(2.5, 0.0);
        let lm = |x: f32, y: f32| Landmark {
            x,
            y,
            z: 0.0,
            visibility: 1.0,
        };
        p.image[11] = lm(x - 0.04, 0.35);
        p.image[12] = lm(x + 0.04, 0.35);
        p.image[23] = lm(x - 0.03, 0.6);
        p.image[24] = lm(x + 0.03, 0.6);
        p
    }

    /// A picture with a grey top at `grey_x` and a red one at `red_x`.
    fn picture(grey_x: f32, red_x: f32) -> Vec<u8> {
        let mut rgb = vec![0u8; WIDTH * HEIGHT * 3];
        for (cx, c) in [(grey_x, [90u8, 90, 90]), (red_x, [140, 60, 40])] {
            if !(0.05..=0.95).contains(&cx) {
                continue; // out of the picture
            }
            let x0 = ((cx - 0.05) * WIDTH as f32) as usize;
            for y in (0.3 * HEIGHT as f32) as usize..(0.65 * HEIGHT as f32) as usize {
                for x in x0..x0 + (0.1 * WIDTH as f32) as usize {
                    rgb[(y * WIDTH + x) * 3..][..3].copy_from_slice(&c);
                }
            }
        }
        rgb
    }

    /// A picture with grey tops at `a` and `b`.
    fn two_grey(a: f32, b: f32) -> Vec<u8> {
        let mut rgb = picture(a, 2.0);
        for (o, m) in rgb.iter_mut().zip(picture(b, 2.0)) {
            *o = (*o).max(m);
        }
        rgb
    }

    #[test]
    fn ids_follow_the_people_through_a_crossing() {
        let mut people = People::default();
        // Grey on the left, red on the right.
        let ids = people.assign_rgb(&picture(0.3, 0.7), 1, &[person(0.3), person(0.7)]);
        assert_eq!(ids, [1, 2]);
        // They walk toward each other and one hides the other.
        for (f, (g, r)) in [(0.35, 0.65), (0.4, 0.6), (0.45, 0.55)]
            .into_iter()
            .enumerate()
        {
            people.assign_rgb(&picture(g, r), 2 + f as u64, &[person(g), person(r)]);
        }
        people.assign_rgb(&picture(0.5, 2.0), 5, &[person(0.5)]);
        // They come out swapped, and the pose models list them by their old places: red is now
        // on the left, listed first, grey on the right. The ids follow the tops.
        let ids = people.assign_rgb(&picture(0.7, 0.3), 12, &[person(0.3), person(0.7)]);
        assert_eq!(ids, [2, 1]);
    }

    #[test]
    fn arms_in_front_of_the_torso_keep_the_id() {
        let mut people = People::default();
        people.assign_rgb(&picture(0.3, 0.7), 1, &[person(0.3), person(0.7)]);
        // A punch: the grey torso shows nothing grey for a frame, in the same place.
        let ids = people.assign_rgb(&picture(2.0, 0.7), 2, &[person(0.3), person(0.7)]);
        assert_eq!(ids, [1, 2]);
    }

    #[test]
    fn someone_back_after_stepping_out_keeps_their_id() {
        let mut people = People::default();
        people.assign_rgb(&picture(0.3, 0.7), 1, &[person(0.3), person(0.7)]);
        for f in 2..150 {
            people.assign_rgb(&picture(0.3, 2.0), f, &[person(0.3)]);
        }
        let ids = people.assign_rgb(&picture(0.3, 0.75), 150, &[person(0.3), person(0.75)]);
        assert_eq!(ids, [1, 2]);
    }

    /// Ids after two people, seen standing still, changed places unseen: `before` and `after` are
    /// the picture and the two distances, left person first.
    fn ids_after_changing_places(
        before: (&[u8], [Option<f32>; 2]),
        after: (&[u8], [Option<f32>; 2]),
    ) -> Vec<u32> {
        let mut people = People::default();
        let poses = [person(0.4), person(0.6)];
        for f in 1..=20 {
            assert_eq!(people.assign(before.0, &before.1, f, &poses), [1, 2]);
        }
        people.assign(after.0, &after.1, 30, &poses)
    }

    #[test]
    fn colour_alone_tells_people_apart() {
        let (before, after) = (picture(0.4, 0.6), picture(0.6, 0.4));
        let ids = ids_after_changing_places((&before, [None; 2]), (&after, [None; 2]));
        assert_eq!(ids, [2, 1]);
    }

    #[test]
    fn distance_alone_tells_people_apart() {
        // Both in the same grey, one at 2 m, one at 3 m.
        let rgb = two_grey(0.4, 0.6);
        let (near, far) = (Some(2.0), Some(3.0));
        let ids = ids_after_changing_places((&rgb, [near, far]), (&rgb, [far, near]));
        assert_eq!(ids, [2, 1]);
    }

    #[test]
    fn movement_alone_tells_people_apart() {
        // Both in the same grey, walking toward each other, then unseen while they pass.
        let mut people = People::default();
        for f in 1..=8 {
            let (l, r) = (0.28 + 0.02 * f as f32, 0.72 - 0.02 * f as f32);
            let ids = people.assign_rgb(&two_grey(l, r), f, &[person(l), person(r)]);
            assert_eq!(ids, [1, 2]);
        }
        let ids = people.assign_rgb(&two_grey(0.42, 0.58), 18, &[person(0.42), person(0.58)]);
        assert_eq!(ids, [2, 1]);
    }

    #[test]
    fn a_passer_by_is_not_remembered_as_who_they_hide() {
        let mut people = People::default();
        let poses = [person(0.46), person(0.6)];
        for f in 1..=20 {
            people.assign_rgb(&picture(0.46, 0.6), f, &poses);
        }
        // Someone in green stands in front of both for 2 s and is taken for the grey one.
        let mut green = picture(0.52, 2.0);
        for px in green.as_chunks_mut::<3>().0 {
            *px = [px[0] / 3, px[1], px[2] / 3];
        }
        for f in 21..=80 {
            assert_eq!(people.assign_rgb(&green, f, &[person(0.52)]), [1]);
        }
        // The grey one is still known by their grey top, also where the other one was.
        let ids = people.assign_rgb(&picture(0.58, 2.0), 81, &[person(0.58)]);
        assert_eq!(ids, [1]);
    }

    #[test]
    fn close_together_nobody_is_remembered_as_the_other() {
        // Told apart by colour alone, then by distance alone.
        let near_far = [Some(2.0), Some(3.0)];
        let far_near = [Some(3.0), Some(2.0)];
        for (apart, swapped, before, close, after) in [
            (
                picture(0.4, 0.6),
                picture(0.6, 0.4),
                [None; 2],
                [None; 2],
                [None; 2],
            ),
            (
                two_grey(0.4, 0.6),
                two_grey(0.4, 0.6),
                near_far,
                [Some(2.0); 2],
                far_near,
            ),
        ] {
            let mut people = People::default();
            let poses = [person(0.4), person(0.6)];
            for f in 1..=20 {
                people.assign(&apart, &before, f, &poses);
            }
            // The one in front, grey and near, is all that shows where both are.
            for f in 21..=60 {
                people.assign(
                    &two_grey(0.46, 0.54),
                    &close,
                    f,
                    &[person(0.46), person(0.54)],
                );
            }
            assert_eq!(people.assign(&swapped, &after, 70, &poses), [2, 1]);
        }
    }

    #[test]
    fn someone_new_gets_a_new_id() {
        let mut people = People::default();
        assert_eq!(
            people.assign_rgb(&picture(0.3, 2.0), 1, &[person(0.3)]),
            [1]
        );
        assert_eq!(
            people.assign_rgb(&picture(0.3, 0.7), 2, &[person(0.3), person(0.7)]),
            [1, 2]
        );
    }
}

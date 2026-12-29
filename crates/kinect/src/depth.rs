//! The players as a Kinect depth image, drawn from their skeletons: what the game shows as each
//! player's silhouette (player select, the Kinect corner view).

use crate::frame::SkeletonFrame;
use crate::frame::joint::*;
use crate::joints::FOCAL_PX;

/// Depth camera pixels per unit of x/z at 320x240 (NUI_CAMERA_SKELETON_TO_DEPTH_IMAGE_MULTIPLIER).
pub const FOCAL_320: f32 = 285.63;

/// The body as capsules between two joints (the same joint twice: a ball), radius in metres.
const BONES: [(usize, usize, f32); 21] = [
    (HEAD, HEAD, 0.11),
    (SHOULDER_CENTER, HEAD, 0.06),
    (SHOULDER_CENTER, HIP_CENTER, 0.15),
    (SHOULDER_L, HIP_L, 0.07),
    (SHOULDER_R, HIP_R, 0.07),
    (SHOULDER_L, SHOULDER_R, 0.06),
    (SHOULDER_L, ELBOW_L, 0.05),
    (ELBOW_L, WRIST_L, 0.04),
    (WRIST_L, HAND_L, 0.05),
    (SHOULDER_R, ELBOW_R, 0.05),
    (ELBOW_R, WRIST_R, 0.04),
    (WRIST_R, HAND_R, 0.05),
    (HIP_L, HIP_R, 0.08),
    (HIP_L, KNEE_L, 0.07),
    (KNEE_L, ANKLE_L, 0.055),
    (ANKLE_L, FOOT_L, 0.045),
    (HIP_R, KNEE_R, 0.07),
    (KNEE_R, ANKLE_R, 0.055),
    (ANKLE_R, FOOT_R, 0.045),
    (HAND_L, HAND_L, 0.06),
    (HAND_R, HAND_R, 0.06),
];

/// Where a Kinect-space point lands in a `width` x `height` depth picture, mirrored like the
/// Kinect's own (NuiTransformSkeletonToDepthImage): the player's right (+x) on the right.
pub fn depth_pixel(p: [f32; 3], width: usize, height: usize) -> [f32; 2] {
    let f = FOCAL_320 * width as f32 / 320.0 / p[2].max(0.1);
    [
        width as f32 / 2.0 + p[0] * f,
        height as f32 / 2.0 - p[1] * f,
    ]
}

/// Each pixel holds depth in mm << 3, plus with `index` the player index (slot + 1) in the low
/// 3 bits; 0 where nobody is (the Kinect's "unknown"). Nearest body part wins.
pub fn player_depth(f: &SkeletonFrame, width: usize, height: usize, index: bool) -> Vec<u16> {
    let mut out = vec![0u16; width * height];
    let mut mm = vec![u16::MAX; width * height];
    let scale = FOCAL_320 * width as f32 / 320.0;
    for (slot, s) in f.skeletons.iter().enumerate().filter(|(_, s)| s.state == 2) {
        let player_bits = if index { slot as u16 + 1 } else { 0 };
        for (a, b, radius) in BONES {
            let (ja, jb) = (s.joints[a], s.joints[b]);
            let (pa, pb) = (
                depth_pixel(ja, width, height),
                depth_pixel(jb, width, height),
            );
            let z = (ja[2] + jb[2]) * 0.5;
            let r = radius * scale / z.max(0.1);
            let r2 = r * r;
            let (dx, dy) = (pb[0] - pa[0], pb[1] - pa[1]);
            let inv_len2 = 1.0 / (dx * dx + dy * dy).max(1e-6);
            let dz = jb[2] - ja[2];
            let x0 = (pa[0].min(pb[0]) - r).floor().max(0.0) as usize;
            let x1 = ((pa[0].max(pb[0]) + r).ceil().max(0.0) as usize).min(width);
            let y0 = (pa[1].min(pb[1]) - r).floor().max(0.0) as usize;
            let y1 = ((pa[1].max(pb[1]) + r).ceil().max(0.0) as usize).min(height);
            for y in y0..y1 {
                let py = y as f32 + 0.5 - pa[1];
                let row = y * width;
                let py_dy = py * dy;
                for x in x0..x1 {
                    let px = x as f32 + 0.5 - pa[0];
                    let t = ((px * dx + py_dy) * inv_len2).clamp(0.0, 1.0);
                    let (ex, ey) = (px - t * dx, py - t * dy);
                    if ex * ex + ey * ey > r2 {
                        continue;
                    }
                    let d = ((ja[2] + dz * t) * 1000.0).clamp(400.0, 8000.0) as u16;
                    let i = row + x;
                    if d < mm[i] {
                        mm[i] = d;
                        out[i] = (d << 3) | player_bits;
                    }
                }
            }
        }
    }
    out
}

/// How far (metres) a player's outline may be from the capsules: hair and loose clothes.
const LOOSE_M: f32 = 0.25;

/// [`player_depth`] of a webcam's player at 320x240, in the shape the player has in the picture:
/// `seen` is whether they are at a pixel of the 640x480 picture. What the capsules leave out gets
/// the distance of what is next to it. None if the two do not fit together.
pub fn outlined(f: &SkeletonFrame, seen: impl Fn(f32, f32) -> bool) -> Option<Vec<u16>> {
    const W: usize = 320;
    const H: usize = 240;
    let z = f.skeletons.iter().find(|s| s.state == 2)?.joints[HIP_CENTER][2];
    let capsules = player_depth(f, W, H, true);
    let zoom = FOCAL_PX / FOCAL_320;
    let seen = |i: usize| {
        let (x, y) = ((i % W) as f32 + 0.5, (i / W) as f32 + 0.5);
        let (x, y) = (x - W as f32 / 2.0, y - H as f32 / 2.0);
        seen(W as f32 - x * zoom, H as f32 + y * zoom)
    };
    let mut out = vec![0u16; W * H];
    let mut edge: Vec<usize> = (0..W * H)
        .filter(|&i| capsules[i] != 0 && seen(i))
        .collect();
    if edge.len() * 2 < capsules.iter().filter(|d| **d != 0).count() {
        return None;
    }
    for &i in &edge {
        out[i] = capsules[i];
    }
    // From the capsules outwards, a pixel at a time: someone else in the picture stays out.
    for _ in 0..(LOOSE_M * FOCAL_320 / z.max(0.1)) as usize {
        let mut next = Vec::new();
        for i in edge {
            let (x, y) = (i % W, i / W);
            for (there, n) in [
                (x > 0, i.wrapping_sub(1)),
                (x + 1 < W, i + 1),
                (y > 0, i.wrapping_sub(W)),
                (y + 1 < H, i + W),
            ] {
                if there && out[n] == 0 && seen(n) {
                    out[n] = out[i];
                    next.push(n);
                }
            }
        }
        edge = next;
    }
    Some(out)
}

/// Draws the players on a camera picture of `width` pixels a row (RGB), each in their own colour.
/// A camera's picture isn't mirrored, unlike the depth picture.
pub fn draw_players(rgb: &mut [u8], f: &SkeletonFrame, width: usize) {
    const COLOURS: [[u8; 3]; 2] = [[230, 120, 60], [60, 120, 230]];
    let depth = player_depth(f, width, rgb.len() / 3 / width, true);
    for (row, line) in rgb.chunks_mut(width * 3).zip(depth.chunks(width)) {
        for (px, d) in row.chunks_mut(3).rev().zip(line).filter(|(_, d)| **d != 0) {
            px.copy_from_slice(&COLOURS[(d & 7) as usize % 2]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::joint;

    fn at(d: &[u16], w: usize, h: usize, p: [f32; 3]) -> u16 {
        let [u, v] = depth_pixel(p, w, h);
        d[v as usize * w + u as usize]
    }

    #[test]
    fn the_standing_player_is_a_silhouette_at_their_distance() {
        let f = crate::standing_player(0.0);
        let s = &f.skeletons[0];
        let d = player_depth(&f, 320, 240, true);
        let chest = at(&d, 320, 240, s.joints[joint::SPINE]);
        assert_eq!(chest & 7, 1, "player 1");
        assert!((2350..2650).contains(&(chest >> 3)), "{} mm", chest >> 3);
        assert_eq!((d[0], d[320 * 240 - 1]), (0, 0), "nobody in the corners");
        let rows = (0..240).filter(|y| d[y * 320..(y + 1) * 320].iter().any(|&v| v != 0));
        // 1.7 m tall at 2.5 m: about 190 of 240 rows at 285.63 px per metre per metre.
        assert!((170..230).contains(&rows.count()));
    }

    #[test]
    fn a_webcam_player_has_the_shape_they_have_in_the_picture() {
        let f = crate::hand_up_player(0.0);
        let capsules = player_depth(&f, 320, 240, true);
        // Where the capsules are in the camera's picture, which is not mirrored.
        let zoom = FOCAL_PX / FOCAL_320;
        let capsule = |u: f32, v: f32| {
            let (x, y) = (160.0 - (u - 320.0) / zoom, 120.0 + (v - 240.0) / zoom);
            let there = (0.0..320.0).contains(&x) && (0.0..240.0).contains(&y);
            there && capsules[y as usize * 320 + x as usize] != 0
        };
        assert!(outlined(&f, capsule).is_some_and(|d| d == capsules));
        assert!(outlined(&f, |u, v| capsule(u + 200.0, v)).is_none());

        // Six pixels wider to both sides, without what is above the hips' height, and someone else.
        let hips = f.skeletons[0].joints[joint::HIP_CENTER];
        let [_, cut] = depth_pixel(hips, 320, 240);
        let cut_v = 240.0 + (cut - 120.0) * zoom;
        let wide = |u: f32, v: f32| {
            v > cut_v - 120.0 && [-6.0, 0.0, 6.0].iter().any(|d| capsule(u + d * zoom, v))
        };
        let d = outlined(&f, |u, v| wide(u, v) || u < 40.0).expect("a shape");
        let row = |d: &[u16], y: usize| {
            let row = &d[y * 320..(y + 1) * 320];
            let at = |v: &u16| *v != 0;
            (row.iter().position(at), row.iter().rposition(at))
        };
        let y = cut as usize - 5;
        let ((l, r), (wl, wr)) = (row(&capsules, y), row(&d, y));
        assert_eq!((wl, wr), (l.map(|l| l - 6), r.map(|r| r + 6)));
        assert_eq!(d[y * 320 + wl.unwrap()], capsules[y * 320 + l.unwrap()]);
        assert_eq!(row(&d, cut as usize - 64), (None, None), "not in the shape");
    }

    #[test]
    fn a_player_drawn_on_the_camera_picture_is_not_mirrored() {
        let f = crate::hand_up_player(0.0);
        let mut rgb = vec![9; 640 * 480 * 3];
        draw_players(&mut rgb, &f, 640);
        let depth = player_depth(&f, 640, 480, true);
        let drawn: Vec<bool> = rgb.chunks(3).map(|px| px != [9; 3]).collect();
        let shape: Vec<bool> = depth.iter().map(|d| *d != 0).collect();
        assert_ne!(drawn, shape, "one hand is up, so mirrored looks different");
        for (row, line) in drawn.chunks(640).zip(shape.chunks(640)) {
            assert!(row.iter().rev().eq(line));
        }
    }

    #[test]
    fn the_picture_is_mirrored_like_the_kinects() {
        let f = crate::hand_up_player(0.0);
        let s = &f.skeletons[0];
        let [u, _] = depth_pixel(s.joints[joint::HAND_R], 320, 240);
        assert!(u > 160.0, "the player's right hand on the right: {u}");
        assert_ne!(
            at(
                &player_depth(&f, 320, 240, true),
                320,
                240,
                s.joints[joint::HAND_R]
            ),
            0
        );
    }

    #[test]
    fn plain_depth_has_no_player_index_and_scales_with_the_picture() {
        let f = crate::standing_player(0.0);
        let s = &f.skeletons[0];
        let d = player_depth(&f, 80, 60, false);
        let chest = at(&d, 80, 60, s.joints[joint::SPINE]);
        assert!(chest != 0 && chest & 7 == 0, "{chest:#x}");
        assert!(
            player_depth(&SkeletonFrame::default(), 80, 60, true)
                .iter()
                .all(|&v| v == 0)
        );
    }
}

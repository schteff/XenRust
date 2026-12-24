//! The players as a Kinect depth image, drawn from their skeletons: what the game shows as each
//! player's silhouette (player select, the Kinect corner view).

use crate::frame::SkeletonFrame;
use crate::frame::joint::*;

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

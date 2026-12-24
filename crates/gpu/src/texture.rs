//! Xenos textures in guest memory: fetch constants, Xenia's `Tiled2D` addressing and conversion
//! of the base level to host RGBA8 with the fetch constant's swizzle applied (Step 6.3).

/// Byte offset of block (`x`, `y`) in a 2D tiled surface, exactly like Xenia's `Tiled2D`.
/// `pitch_aligned` is in blocks and a multiple of 32; `bpb_log2` is log2 of bytes per block.
pub fn tiled_2d(x: u32, y: u32, pitch_aligned: u32, bpb_log2: u32) -> u32 {
    let outer = ((y >> 5) * (pitch_aligned >> 5) + (x >> 5)) << 6;
    let inner = (((y >> 1) & 7) << 3) | (x & 7);
    let oib = (outer | inner) << bpb_log2;
    let bank = (y >> 4) & 1;
    let pipe = ((x >> 3) & 3) ^ (((y >> 3) & 1) << 1);
    ((y & 1) << 4)
        | (pipe << 6)
        | (bank << 11)
        | (oib & 0xF)
        | (((oib >> 4) & 1) << 5)
        | (((oib >> 5) & 7) << 8)
        | ((oib >> 8) << 12)
}

/// Byte offset of block (`x`, `y`, `z`) in a 3D tiled volume (`32x16x4` macro tiles, `32`-block
/// aligned pitch and height), matching Xenos hardware 3D tiling.
pub fn tiled_3d(
    x: u32,
    y: u32,
    z: u32,
    pitch_aligned: u32,
    height_aligned: u32,
    bpb_log2: u32,
) -> u32 {
    let outer =
        (((z >> 2) * (height_aligned >> 4) + (y >> 4)) * (pitch_aligned >> 5) + (x >> 5)) << 7;
    let inner = ((z & 3) << 5) | (((y >> 1) & 3) << 3) | (x & 7);
    let oib = (outer | inner) << bpb_log2;
    let bank = ((y >> 3) ^ (z >> 2)) & 1;
    let pipe = ((x >> 3) & 3) ^ ((((y >> 3) ^ (z >> 2)) & 1) << 1);
    ((y & 1) << 4)
        | (pipe << 6)
        | (bank << 11)
        | (oib & 0xF)
        | (((oib >> 4) & 1) << 5)
        | (((oib >> 5) & 7) << 8)
        | ((oib >> 8) << 12)
}

/// Converts IEEE `f32` to Xenos 20e4 unsigned 24-bit depth float (`k_24_8_FLOAT`, range `[0, 2)`).
pub fn f32_to_f24(v: f32) -> u32 {
    if v.is_nan() || v <= 0.0 {
        return 0;
    }
    if v >= f24_to_f32(0xFF_FFFF) {
        return 0xFF_FFFF;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let man = bits & 0x7F_FFFF;
    if exp <= 0 {
        let shift = (1 - exp + 3) as u32;
        if shift >= 25 {
            return 0;
        }
        let sig = man | 0x80_0000;
        let round = 1u32 << (shift - 1);
        ((sig + round) >> shift).min(0xFF_FFFF)
    } else {
        (((exp as u32) << 20) + ((man + 4) >> 3)).min(0xFF_FFFF)
    }
}

/// Converts Xenos 20e4 unsigned 24-bit depth float (`k_24_8_FLOAT`) to IEEE `f32`.
pub fn f24_to_f32(v: u32) -> f32 {
    let v = v & 0xFF_FFFF;
    let e = v >> 20;
    let m = v & 0xF_FFFF;
    if e == 0 {
        (m as f32) * 2f32.powi(-34)
    } else {
        f32::from_bits(((e + 112) << 23) | (m << 3))
    }
}

/// The fields of a 6-dword texture fetch constant that the decoder needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TextureFetch {
    pub format: u32,
    pub endian: u32,
    pub tiled: bool,
    /// Physical base address of the base level.
    pub base: u32,
    /// Row pitch in pixels.
    pub pitch: u32,
    pub width: u32,
    pub height: u32,
    /// Depth slices for 3D (`dimension == 2`), `6` for cube (`dimension == 3`), `1` for 1D/2D.
    pub depth: u32,
    /// 0 = 1D, 1 = 2D, 2 = 3D, 3 = cube.
    pub dimension: u32,
    /// Four 3-bit selectors (0-3 = XYZW, 4 = 0, 5 = 1).
    pub swizzle: u32,
    /// Small mip levels share one packed tail tile; see `base_offset`.
    pub packed_mips: bool,
    /// The mip level the other fields describe: 1 while the base level is not loaded.
    pub level: u32,
    /// `num_format`: samples are whole numbers (0..65535 for k_16), not 0..1.
    pub integer: bool,
}

impl TextureFetch {
    pub fn decode(d: [u32; 6]) -> Self {
        let dimension = (d[5] >> 9) & 3;
        let (width, height, depth) = match dimension {
            0 => ((d[2] & 0xFF_FFFF) + 1, 1, 1),
            2 => (
                (d[2] & 0x7FF) + 1,
                ((d[2] >> 11) & 0x7FF) + 1,
                ((d[2] >> 22) & 0x3FF) + 1,
            ),
            3 => ((d[2] & 0x1FFF) + 1, ((d[2] >> 13) & 0x1FFF) + 1, 6),
            _ => ((d[2] & 0x1FFF) + 1, ((d[2] >> 13) & 0x1FFF) + 1, 1),
        };
        // Games that stream textures give the base level the mips' address, and 1 as the least
        // level, until it is loaded (Xenia's GetSubresourcesFromFetchConstant).
        let (base, mips) = (d[1] & 0xFFFF_F000, d[5] & 0xFFFF_F000);
        let (least, most) = ((d[4] >> 2) & 0xF, (d[4] >> 6) & 0xF);
        let streaming = dimension == 1 && mips != 0 && most > 0 && (base == mips || least > 0);
        let pitch = ((d[0] >> 22) & 0x1FF) << 5;
        // shortcut: level 1 stands for every mip; read the rest when minification shimmers.
        let (base, width, height, pitch) = if streaming {
            let half = |v: u32| (v >> 1).max(1);
            // Mips are stored as if the texture had power of two sides.
            let pitch = half(width.next_power_of_two());
            (mips, half(width), half(height), pitch)
        } else {
            (base, width, height, pitch)
        };
        Self {
            // The `_AS_16_16_16_16` formats are stored like the plain ones; the console only
            // filters them at 16 bits per channel.
            format: match d[1] & 0x3F {
                50 => 6,                 // 8_8_8_8
                f @ 51..=53 => f - 33,   // DXT1, DXT2_3, DXT4_5
                54 => 7,                 // 2_10_10_10
                f @ (55 | 56) => f - 39, // 10_11_11, 11_11_10
                f => f,
            },
            endian: (d[1] >> 6) & 3,
            tiled: d[0] >> 31 != 0,
            base,
            pitch,
            width,
            height,
            depth,
            dimension,
            swizzle: (d[3] >> 1) & 0xFFF,
            packed_mips: (d[5] >> 11) & 1 != 0,
            level: u32::from(streaming),
            integer: d[3] & 1 != 0,
        }
    }

    /// Number of 2D slices or cube faces stored in the base level.
    pub fn layers(&self) -> u32 {
        match self.dimension {
            2 => self.depth.max(1),
            3 => 6,
            _ => 1,
        }
    }

    /// Block offset of the level: with packed mips and a side of 16 texels or less it sits in the
    /// tail tile, down when wider than tall, else right: 16 texels for the first level there, 8
    /// for the next (Xenia's `GetPackedMipOffset` for mips 0 and 1).
    pub(crate) fn base_offset(&self, bw: u32) -> (u32, u32) {
        let log2 = |v: u32| v.next_power_of_two().ilog2() + self.level;
        let (lw, lh) = (log2(self.width), log2(self.height));
        let least = lw.min(lh);
        if !self.packed_mips || least > 4 + self.level {
            return (0, 0);
        }
        let first = least.saturating_sub(4);
        let at = (16 >> (self.level - first)) / bw;
        if lw > lh { (0, at) } else { (at, 0) }
    }

    /// `(block width in texels, log2 bytes per block)`, `None` for unsupported formats.
    fn block(&self) -> Option<(u32, u32)> {
        Some(match self.format {
            2 | 8 | 9 => (1, 0),
            3 | 4 | 5 | 10 | 15 | 24 | 30 => (1, 1),
            6 | 7 | 14 | 16 | 17 | 22 | 23 | 25 | 31 | 36 => (1, 2),
            26 | 32 | 37 => (1, 3),
            38 => (1, 4),
            18 | 58 | 59 => (4, 3),
            19 | 20 | 49 => (4, 4),
            _ => return None,
        })
    }

    /// Byte stride between slices for cube maps (4 KiB aligned per face) and linear 3D volumes.
    pub fn slice_stride(&self) -> Option<usize> {
        let (bw, bpb_log2) = self.block()?;
        let rows = (self.height.div_ceil(bw) + self.base_offset(bw).1).next_multiple_of(32);
        let pitch = self.pitch.max(self.width).div_ceil(bw);
        let raw = if self.tiled {
            ((pitch.next_multiple_of(32) * rows) << bpb_log2) as usize
        } else {
            ((pitch << bpb_log2).next_multiple_of(256) * rows) as usize
        };
        Some(if self.dimension == 3 {
            raw.next_multiple_of(4096)
        } else {
            raw
        })
    }

    /// Bytes of guest memory the base level spans, from `base`.
    pub fn guest_extent(&self) -> Option<usize> {
        let (bw, bpb_log2) = self.block()?;
        let rows = self.height.div_ceil(bw) + self.base_offset(bw).1;
        let pitch = self.pitch.max(self.width).div_ceil(bw);
        match self.dimension {
            2 => Some(if self.tiled {
                ((pitch.next_multiple_of(32)
                    * rows.next_multiple_of(32)
                    * self.layers().next_multiple_of(4))
                    << bpb_log2) as usize
            } else {
                self.slice_stride()? * self.layers() as usize
            }),
            3 => Some(self.slice_stride()? * 6),
            // Tiled texels are spread over whole 4 KiB pages, however few they are.
            _ => Some(if self.tiled {
                ((pitch.next_multiple_of(32) * rows.next_multiple_of(32)) << bpb_log2)
                    .next_multiple_of(4096) as usize
            } else {
                ((pitch << bpb_log2).next_multiple_of(256) * rows) as usize
            }),
        }
    }
}

/// Reads the base level of `t` from guest memory as RGBA8.
pub fn read_rgba8(mem: &xenrust_cpu::GuestMemory, t: &TextureFetch) -> Option<Vec<u8>> {
    let extent = t.guest_extent()?;
    let va = mem.physical_to_virtual(t.base);
    if t.base == 0 || !mem.is_committed(va) {
        return None;
    }
    to_rgba8(&mem.read_bytes(va, extent), t)
}

/// Converts the base level stored in `data` (guest bytes from `base`) to RGBA8, row by row.
/// `None` for formats the decoder does not handle yet.
// shortcut: base level only, signed and gamma formats read as unsigned; upgrade when a texture
// shows wrong.
pub fn to_rgba8(data: &[u8], t: &TextureFetch) -> Option<Vec<u8>> {
    let (w, h, layers) = (t.width as usize, t.height as usize, t.layers() as usize);
    let mut out = vec![0u8; w * h * layers * 4];
    if t.block()? == (1, 0) {
        // One byte per texel (e.g. 1280x720 Y and 640x360 U/V video planes):
        // in linear, `tiled_2d`, and `tiled_3d` (bpb_log2 = 0), every 8 horizontally aligned pixels
        // `(x8..x8+8, y)` are 8 contiguous bytes in guest RAM, so compute the address once per 8 px.
        let lut: [[u8; 4]; 256] =
            std::array::from_fn(|v| swizzle(texel(t.format, &[v as u8]), t.swizzle, 0, 255));
        let pitch = t.pitch.max(t.width);
        let pitch_aligned = pitch.next_multiple_of(32);
        let row_bytes = (pitch as usize).next_multiple_of(256);
        let (ox, oy) = t.base_offset(1);
        let height_aligned = (t.height + oy).next_multiple_of(32);
        let slice_stride = t.slice_stride().unwrap_or(0);
        debug_assert!(ox.is_multiple_of(8));
        for z in 0..layers {
            let slice_out = &mut out[z * h * w * 4..(z + 1) * h * w * 4];
            let face_base = if t.dimension >= 2 {
                z * slice_stride
            } else {
                0
            };
            if t.tiled && t.dimension != 2 {
                for y in 0..h {
                    let gy = y as u32 + oy;
                    let row_out = &mut slice_out[y * w * 4..(y + 1) * w * 4];
                    let mut x = 0usize;
                    while x < w {
                        let off =
                            face_base + tiled_2d(x as u32 + ox, gy, pitch_aligned, 0) as usize;
                        let count = (w - x).min(8);
                        if let Some(src) = data.get(off..off + count) {
                            let dst = &mut row_out[x * 4..(x + count) * 4];
                            for (px, &b) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
                                *px = lut[usize::from(b)];
                            }
                        }
                        x += 8;
                    }
                }
            } else {
                for y in 0..h {
                    let gy = y as u32 + oy;
                    let row_out = &mut slice_out[y * w * 4..(y + 1) * w * 4];
                    let mut x = 0usize;
                    while x < w {
                        let gx = x as u32 + ox;
                        let off = if t.tiled {
                            tiled_3d(gx, gy, z as u32, pitch_aligned, height_aligned, 0) as usize
                        } else {
                            face_base + gy as usize * row_bytes + gx as usize
                        };
                        let count = (w - x).min(8);
                        if let Some(src) = data.get(off..off + count) {
                            let dst = &mut row_out[x * 4..(x + count) * 4];
                            for (px, &b) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
                                *px = lut[usize::from(b)];
                            }
                        }
                        x += 8;
                    }
                }
            }
        }
        return Some(out);
    }
    let (bw, bpb_log2) = t.block()?;
    // Large 2D textures (e.g. 512x512..2048x2048 DXT1/DXT5/RGBA8 loaded at song scene changes):
    // decode horizontal block strips in parallel across CPU cores to eliminate scene-cut hitches.
    if layers == 1 && t.dimension <= 1 && w * h >= 65_536 {
        let bpb = 1usize << bpb_log2;
        let pitch = t.pitch.max(t.width).div_ceil(bw);
        let pitch_aligned = pitch.next_multiple_of(32);
        let row_bytes = ((pitch as usize) << bpb_log2).next_multiple_of(256);
        let (ox, oy) = t.base_offset(bw);
        let blocks_x = t.width.div_ceil(bw);
        let blocks_y = t.height.div_ceil(bw) as usize;
        let bw_usize = bw as usize;
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(8)
            .min(blocks_y.max(1));
        if threads > 1 {
            let strip_blocks = blocks_y.div_ceil(threads);
            let strip_rows = strip_blocks * bw_usize;
            std::thread::scope(|scope| {
                for (strip_idx, out_strip) in out.chunks_mut(strip_rows * w * 4).enumerate() {
                    let by_start = strip_idx * strip_blocks;
                    let by_end = (by_start + strip_blocks).min(blocks_y);
                    scope.spawn(move || {
                        let y_base = by_start * bw_usize;
                        let strip_h = (out_strip.len() / (w * 4)).min(h - y_base);
                        let mut block = [0u8; 16];
                        for by in by_start..by_end {
                            let gy = by as u32 + oy;
                            let y0 = by * bw_usize - y_base;
                            for bx in 0..blocks_x {
                                let gx = bx + ox;
                                let off = if t.tiled {
                                    tiled_2d(gx, gy, pitch_aligned, bpb_log2) as usize
                                } else {
                                    gy as usize * row_bytes + ((gx as usize) << bpb_log2)
                                };
                                let Some(src) = data.get(off..off + bpb) else {
                                    continue;
                                };
                                let bytes = if t.endian == 0 {
                                    src
                                } else {
                                    block[..bpb].copy_from_slice(src);
                                    swap_endian(&mut block[..bpb], t.endian);
                                    &block[..bpb]
                                };
                                let x0 = (bx * bw) as usize;
                                if bw_usize == 1 {
                                    if x0 < w && y0 < strip_h {
                                        let o = (y0 * w + x0) * 4;
                                        out_strip[o..o + 4].copy_from_slice(&swizzle(
                                            texel(t.format, bytes),
                                            t.swizzle,
                                            0,
                                            255,
                                        ));
                                    }
                                } else {
                                    let texels = decode_block(t.format, bytes);
                                    for (i, c) in
                                        texels.iter().enumerate().take(bw_usize * bw_usize)
                                    {
                                        let (x, y) = (x0 + i % bw_usize, y0 + i / bw_usize);
                                        if x < w && y < strip_h {
                                            let o = (y * w + x) * 4;
                                            out_strip[o..o + 4]
                                                .copy_from_slice(&swizzle(*c, t.swizzle, 0, 255));
                                        }
                                    }
                                }
                            }
                        }
                    });
                }
            });
            return Some(out);
        }
    }
    let bw = for_each_block(data, t, |bx, by, z, block| {
        let slice = z * h * w;
        // Uncompressed formats skip the 16-texel block: most of the time on video frames.
        if bx.1 == 1 {
            if bx.0 < w && by < h {
                let o = (slice + by * w + bx.0) * 4;
                out[o..o + 4].copy_from_slice(&swizzle(texel(t.format, block), t.swizzle, 0, 255));
            }
            return;
        }
        let texels = decode_block(t.format, block);
        for (i, c) in texels.iter().enumerate().take(bx.1 * bx.1) {
            let (x, y) = (bx.0 + i % bx.1, by + i / bx.1);
            if x < w && y < h {
                let o = (slice + y * w + x) * 4;
                out[o..o + 4].copy_from_slice(&swizzle(*c, t.swizzle, 0, 255));
            }
        }
    });
    bw.map(|_| out)
}

/// k_16 at full precision as RGBA32 floats (little-endian): the value itself for an integer
/// fetch, else value / 65535, where `to_rgba8` keeps only the high byte. JD2015's Kinect
/// silhouette samples k_16 as integers and reads the player index from the low 3 bits.
pub fn k16_to_rgba32f(data: &[u8], t: &TextureFetch) -> Option<Vec<u8>> {
    if t.format != 24 {
        return None;
    }
    let scale = if t.integer { 1.0 } else { 1.0 / 65535.0 };
    let (w, h, layers) = (t.width as usize, t.height as usize, t.layers() as usize);
    let mut out = vec![0u8; w * h * layers * 16];
    // Fast path for 2D linear k_16 (e.g. JD2015's 320x240 Kinect silhouette, uploaded 30x/s).
    if layers == 1 && t.dimension <= 1 && !t.tiled && !t.packed_mips {
        let pitch = t.pitch.max(t.width) as usize;
        let row_bytes = (pitch * 2).next_multiple_of(256);
        let swap16 = t.endian == 1;
        let identity_swz = t.swizzle == 0x688;
        for y in 0..h {
            let src_off = y * row_bytes;
            let Some(src_row) = data.get(src_off..src_off + w * 2) else {
                continue;
            };
            let dst_row = &mut out[y * w * 16..(y + 1) * w * 16];
            if identity_swz {
                for (dst, src) in dst_row
                    .as_chunks_mut::<16>()
                    .0
                    .iter_mut()
                    .zip(src_row.as_chunks::<2>().0)
                {
                    let raw = if swap16 {
                        u16::from_be_bytes(*src)
                    } else {
                        u16::from_le_bytes(*src)
                    };
                    let b = (f32::from(raw) * scale).to_le_bytes();
                    dst[0..4].copy_from_slice(&b);
                    dst[4..8].copy_from_slice(&b);
                    dst[8..12].copy_from_slice(&b);
                    dst[12..16].copy_from_slice(&b);
                }
            } else {
                for (dst, src) in dst_row
                    .as_chunks_mut::<16>()
                    .0
                    .iter_mut()
                    .zip(src_row.as_chunks::<2>().0)
                {
                    let raw = if swap16 {
                        u16::from_be_bytes(*src)
                    } else {
                        u16::from_le_bytes(*src)
                    };
                    let v = f32::from(raw) * scale;
                    let px = swizzle([v; 4], t.swizzle, 0.0, 1.0).map(f32::to_le_bytes);
                    dst.copy_from_slice(px.as_flattened());
                }
            }
        }
        return Some(out);
    }
    for_each_block(data, t, |(x, _), y, z, b| {
        let v = f32::from(u16::from_le_bytes([b[0], b[1]])) * scale;
        let px = swizzle([v; 4], t.swizzle, 0.0, 1.0).map(f32::to_le_bytes);
        out[((z * h + y) * w + x) * 16..][..16].copy_from_slice(px.as_flattened());
    })?;
    Some(out)
}

/// `k_24_8` (format 22) and `k_24_8_FLOAT` (format 23) at full 24-bit depth precision as
/// RGBA32 floats (little-endian), keeping depth in X and normalized stencil in Y before swizzle.
pub fn d24_to_rgba32f(data: &[u8], t: &TextureFetch) -> Option<Vec<u8>> {
    if !matches!(t.format, 22 | 23) {
        return None;
    }
    let (w, h, layers) = (t.width as usize, t.height as usize, t.layers() as usize);
    let mut out = vec![0u8; w * h * layers * 16];
    for_each_block(data, t, |(x, _), y, z, b| {
        let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let d = if t.format == 22 {
            (v >> 8) as f32 / 16_777_215.0
        } else {
            f24_to_f32(v >> 8)
        };
        let s = f32::from(b[0]) / 255.0;
        let px = swizzle([d, s, d, d], t.swizzle, 0.0, 1.0).map(f32::to_le_bytes);
        out[((z * h + y) * w + x) * 16..][..16].copy_from_slice(px.as_flattened());
    })?;
    Some(out)
}

/// Calls `f((x, block width), y, z, little-endian bytes)` for each block of the base level of `t`
/// inside `data`; `None` for formats without a known block size.
fn for_each_block(
    data: &[u8],
    t: &TextureFetch,
    mut f: impl FnMut((usize, usize), usize, usize, &[u8]),
) -> Option<()> {
    let (bw, bpb_log2) = t.block()?;
    let bpb = 1usize << bpb_log2;
    let pitch = t.pitch.max(t.width).div_ceil(bw);
    let pitch_aligned = pitch.next_multiple_of(32);
    let row_bytes = ((pitch as usize) << bpb_log2).next_multiple_of(256);
    let mut block = [0u8; 16];
    let (ox, oy) = t.base_offset(bw);
    let height_aligned = (t.height.div_ceil(bw) + oy).next_multiple_of(32);
    let slice_stride = t.slice_stride().unwrap_or(0);
    for z in 0..t.layers() {
        let face_base = if t.dimension >= 2 {
            z as usize * slice_stride
        } else {
            0
        };
        for by in 0..t.height.div_ceil(bw) {
            for bx in 0..t.width.div_ceil(bw) {
                let (gx, gy) = (bx + ox, by + oy);
                let off = match (t.dimension, t.tiled) {
                    (2, true) => {
                        tiled_3d(gx, gy, z, pitch_aligned, height_aligned, bpb_log2) as usize
                    }
                    (_, true) => face_base + tiled_2d(gx, gy, pitch_aligned, bpb_log2) as usize,
                    (_, false) => face_base + gy as usize * row_bytes + ((gx as usize) << bpb_log2),
                };
                let Some(src) = data.get(off..off + bpb) else {
                    continue;
                };
                let bytes = if t.endian == 0 {
                    src
                } else {
                    block[..bpb].copy_from_slice(src);
                    swap_endian(&mut block[..bpb], t.endian);
                    &block[..bpb]
                };
                f(
                    ((bx * bw) as usize, bw as usize),
                    (by * bw) as usize,
                    z as usize,
                    bytes,
                );
            }
        }
    }
    Some(())
}

/// Xenos `GpuSwap` on guest bytes, leaving them little-endian.
pub(crate) fn swap_endian(b: &mut [u8], endian: u32) {
    match endian {
        1 => b
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .for_each(|c| c.swap(0, 1)),
        2 => b
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .for_each(|c| c.reverse()),
        3 => b.as_chunks_mut::<4>().0.iter_mut().for_each(|c| {
            c.swap(0, 2);
            c.swap(1, 3);
        }),
        _ => {}
    }
}

fn swizzle<T: Copy>(c: [T; 4], sw: u32, zero: T, one: T) -> [T; 4] {
    std::array::from_fn(|i| match (sw >> (3 * i)) & 7 {
        s @ 0..=3 => c[s as usize],
        4 => zero,
        5 => one,
        _ => c[i],
    })
}

fn expand(v: u32, bits: u32) -> u8 {
    ((v * 255 + ((1 << bits) - 1) / 2) / ((1 << bits) - 1)) as u8
}

fn unit(f: f32) -> u8 {
    (f.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// One texel of an uncompressed format as `[x, y, z, w]`.
/// Missing components repeat the last one, like Xenos does before the swizzle.
fn texel(format: u32, b: &[u8]) -> [u8; 4] {
    let u16_at = |i: usize| u32::from(u16::from_le_bytes([b[i], b[i + 1]]));
    let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let half = |i: usize| unit(half_to_f32(u16_at(i) as u16));
    let float = |i: usize| unit(f32::from_bits(u32_at(i)));
    match format {
        2 | 8 | 9 => [b[0]; 4],
        3 => {
            let v = u16_at(0);
            let a = if v >> 15 != 0 { 255 } else { 0 };
            [
                expand(v & 31, 5),
                expand((v >> 5) & 31, 5),
                expand((v >> 10) & 31, 5),
                a,
            ]
        }
        4 | 5 => {
            let v = u16_at(0);
            let (xb, yb) = if format == 4 { (5, 6) } else { (6, 5) };
            let z = expand(v >> (xb + yb), 16 - xb - yb);
            [
                expand(v & ((1 << xb) - 1), xb),
                expand((v >> xb) & ((1 << yb) - 1), yb),
                z,
                z,
            ]
        }
        6 | 14 => [b[0], b[1], b[2], b[3]],
        7 => {
            let v = u32_at(0);
            [
                expand(v & 1023, 10),
                expand((v >> 10) & 1023, 10),
                expand((v >> 20) & 1023, 10),
                expand(v >> 30, 2),
            ]
        }
        10 => [b[0], b[1], b[1], b[1]],
        15 => {
            let v = u16_at(0);
            std::array::from_fn(|i| expand((v >> (4 * i)) & 15, 4))
        }
        16 | 17 => {
            let v = u32_at(0);
            let bits = if format == 16 {
                [11, 11, 10]
            } else {
                [10, 11, 11]
            };
            let x = expand(v & ((1 << bits[0]) - 1), bits[0]);
            let y = expand((v >> bits[0]) & ((1 << bits[1]) - 1), bits[1]);
            let z = expand(v >> (bits[0] + bits[1]), bits[2]);
            [x, y, z, z]
        }
        22 => {
            let v = u32_at(0);
            let d = unit((v >> 8) as f32 / 16_777_215.0);
            [d, b[0], d, d]
        }
        23 => {
            let v = u32_at(0);
            let d = unit(f24_to_f32(v >> 8));
            [d, b[0], d, d]
        }
        24 => [b[1]; 4],
        25 => [b[1], b[3], b[3], b[3]],
        26 => [b[1], b[3], b[5], b[7]],
        30 => [half(0); 4],
        31 => [half(0), half(2), half(2), half(2)],
        32 => [half(0), half(2), half(4), half(6)],
        36 => [float(0); 4],
        37 => [float(0), float(4), float(4), float(4)],
        38 => [float(0), float(4), float(8), float(12)],
        _ => [0; 4],
    }
}

/// Texels of one block, row by row; formats with 1x1 blocks fill only the first.
fn decode_block(format: u32, b: &[u8]) -> [[u8; 4]; 16] {
    match format {
        18 => bc1(&b[0..8], true),
        19 => {
            let mut px = bc1(&b[8..16], false);
            for (i, p) in px.iter_mut().enumerate() {
                p[3] = expand(nibble(b, i), 4);
            }
            px
        }
        20 => {
            let mut px = bc1(&b[8..16], false);
            let a = bc3_alpha(&b[0..8]);
            for (p, a) in px.iter_mut().zip(a) {
                p[3] = a;
            }
            px
        }
        // DXT3A and DXT5A: only the alpha half of a DXT3 or DXT5 block, in every component.
        58 => std::array::from_fn(|i| [expand(nibble(b, i), 4); 4]),
        59 => bc3_alpha(&b[0..8]).map(|a| [a; 4]),
        // DXN: a BC4 block each for red and green.
        49 => {
            let (r, g) = (bc3_alpha(&b[0..8]), bc3_alpha(&b[8..16]));
            std::array::from_fn(|i| [r[i], g[i], g[i], g[i]])
        }
        _ => {
            let mut out = [[0; 4]; 16];
            out[0] = texel(format, b);
            out
        }
    }
}

/// The 4 bits of texel `i` in a DXT3 alpha block.
fn nibble(b: &[u8], i: usize) -> u32 {
    u32::from(b[i / 2] >> (4 * (i % 2))) & 15
}

fn rgb565(v: u16) -> [u32; 3] {
    let v = u32::from(v);
    [
        u32::from(expand(v >> 11, 5)),
        u32::from(expand((v >> 5) & 63, 6)),
        u32::from(expand(v & 31, 5)),
    ]
}

/// A BC1 color block; `punch_through` enables the 3-color + transparent mode of DXT1.
fn bc1(b: &[u8], punch_through: bool) -> [[u8; 4]; 16] {
    let (c0, c1) = (
        u16::from_le_bytes([b[0], b[1]]),
        u16::from_le_bytes([b[2], b[3]]),
    );
    let (p0, p1) = (rgb565(c0), rgb565(c1));
    let mix = |a: u32, b: u32, wa: u32, wb: u32| ((a * wa + b * wb) / (wa + wb)) as u8;
    let mut pal = [[0u8; 4]; 4];
    for i in 0..3 {
        pal[0][i] = p0[i] as u8;
        pal[1][i] = p1[i] as u8;
        if c0 > c1 || !punch_through {
            pal[2][i] = mix(p0[i], p1[i], 2, 1);
            pal[3][i] = mix(p0[i], p1[i], 1, 2);
        } else {
            pal[2][i] = mix(p0[i], p1[i], 1, 1);
        }
    }
    pal[0][3] = 255;
    pal[1][3] = 255;
    pal[2][3] = 255;
    pal[3][3] = if c0 > c1 || !punch_through { 255 } else { 0 };
    let idx = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    std::array::from_fn(|i| pal[((idx >> (2 * i)) & 3) as usize])
}

fn bc3_alpha(b: &[u8]) -> [u8; 16] {
    let (a0, a1) = (u32::from(b[0]), u32::from(b[1]));
    let mut pal = [0u8; 8];
    pal[0] = a0 as u8;
    pal[1] = a1 as u8;
    if a0 > a1 {
        for i in 1..7 {
            pal[i + 1] = ((a0 * (7 - i as u32) + a1 * i as u32) / 7) as u8;
        }
    } else {
        for i in 1..5 {
            pal[i + 1] = ((a0 * (5 - i as u32) + a1 * i as u32) / 5) as u8;
        }
        pal[7] = 255;
    }
    let bits = b[2..8]
        .iter()
        .rev()
        .fold(0u64, |acc, &v| (acc << 8) | u64::from(v));
    std::array::from_fn(|i| pal[((bits >> (3 * i)) & 7) as usize])
}

pub(crate) fn half_to_f32(h: u16) -> f32 {
    let (s, e, m) = (
        u32::from(h >> 15),
        u32::from((h >> 10) & 31),
        u32::from(h & 1023),
    );
    let bits = match (e, m) {
        (0, 0) => s << 31,
        (0, _) => return if s != 0 { -1.0 } else { 1.0 } * m as f32 * 2f32.powi(-24),
        (31, _) => (s << 31) | 0x7F80_0000 | (m << 13),
        _ => (s << 31) | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// The next mip level of a `w` x `h` RGBA8 image: each texel averages up to 2x2 with
/// alpha-weighted RGB so thin alpha-cutout details (nets, foliage, UI strokes) stay bright
/// instead of bleeding into transparent black texels.
pub fn half_rgba8(src: &[u8], w: u32, h: u32) -> (Vec<u8>, u32, u32) {
    let (hw, hh) = ((w / 2).max(1), (h / 2).max(1));
    let px = |x: u32, y: u32| -> [u32; 4] {
        let base = ((y * w + x) * 4) as usize;
        [
            u32::from(src[base]),
            u32::from(src[base + 1]),
            u32::from(src[base + 2]),
            u32::from(src[base + 3]),
        ]
    };
    let mut out = Vec::with_capacity((hw * hh * 4) as usize);
    for y in 0..hh {
        let (y0, y1) = (2 * y, (2 * y + 1).min(h - 1));
        for x in 0..hw {
            let (x0, x1) = (2 * x, (2 * x + 1).min(w - 1));
            let s = [px(x0, y0), px(x1, y0), px(x0, y1), px(x1, y1)];
            let a_sum = s[0][3] + s[1][3] + s[2][3] + s[3][3];
            for c in 0..3 {
                let sum: u32 = s.iter().map(|p| p[c]).sum();
                let wsum: u32 = s.iter().map(|p| p[c] * p[3]).sum();
                // All transparent: the plain average.
                let v = (wsum + a_sum / 2)
                    .checked_div(a_sum)
                    .unwrap_or((sum + 2) / 4);
                out.push(v as u8);
            }
            out.push(((a_sum + 2) / 4) as u8);
        }
    }
    (out, hw, hh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mip_level_averages_each_2x2_and_keeps_odd_sides() {
        // 2x2: white, black, black, white -> one mid grey texel.
        let px = [255, 0, 0, 255].map(|v| [v, v, v, 255]).concat();
        assert_eq!(half_rgba8(&px, 2, 2), (vec![128, 128, 128, 255], 1, 1));
        // 3x1: the odd column is dropped, a 1-texel side stays 1.
        let row = [[0, 0, 0, 0], [200, 0, 0, 0], [9, 9, 9, 9]].concat();
        assert_eq!(half_rgba8(&row, 3, 1), (vec![100, 0, 0, 0], 1, 1));
        // Thin opaque white wire next to transparent black stays white (not gray).
        let net = [
            [255, 255, 255, 255],
            [0, 0, 0, 0],
            [255, 255, 255, 255],
            [0, 0, 0, 0],
        ]
        .concat();
        assert_eq!(half_rgba8(&net, 2, 2), (vec![255, 255, 255, 128], 1, 1));
    }

    #[test]
    fn tiled_2d_matches_xenia_reference_offsets() {
        let cases = [
            ((0, 0, 32, 2), 0),
            ((1, 0, 32, 2), 4),
            ((0, 1, 32, 2), 16),
            ((8, 0, 32, 2), 64),
            ((0, 2, 32, 2), 256),
            ((0, 8, 32, 2), 1152),
            ((0, 16, 32, 2), 2048),
            ((32, 0, 64, 2), 4096),
        ];
        for ((x, y, p, b), want) in cases {
            assert_eq!(tiled_2d(x, y, p, b), want, "({x}, {y}) pitch {p}");
        }
    }

    #[test]
    fn tiled_2d_is_a_permutation_of_one_macro_tile() {
        let mut seen = vec![false; 1024];
        for y in 0..32 {
            for x in 0..32 {
                let off = tiled_2d(x, y, 32, 2) as usize;
                assert_eq!(off % 4, 0);
                assert!(!seen[off / 4], "({x}, {y}) reuses {off}");
                seen[off / 4] = true;
            }
        }
    }

    #[test]
    fn fetch_constant_fields_decode() {
        let d = [
            2 | (40 << 22) | (1 << 31),
            6 | (2 << 6) | 0x1234_5000,
            1279 | (719 << 13),
            (2 | (1 << 3) | (5 << 9)) << 1,
            0,
            1 << 9,
        ];
        let t = TextureFetch::decode(d);
        assert_eq!(
            t,
            TextureFetch {
                format: 6,
                endian: 2,
                tiled: true,
                base: 0x1234_5000,
                pitch: 1280,
                width: 1280,
                height: 720,
                depth: 1,
                dimension: 1,
                swizzle: 2 | (1 << 3) | (5 << 9),
                packed_mips: false,
                level: 0,
                integer: false,
            }
        );
    }

    #[test]
    fn formats_filtered_at_16_bits_are_stored_like_the_plain_ones() {
        for (format, plain) in [
            (50, 6),
            (51, 18),
            (52, 19),
            (53, 20),
            (54, 7),
            (55, 16),
            (56, 17),
            (49, 49),
            (57, 57),
        ] {
            let t = TextureFetch::decode([0, format, 0, 0, 0, 1 << 9]);
            assert_eq!(t.format, plain, "format {format}");
        }
    }

    #[test]
    fn k16_keeps_its_low_bits_and_reads_whole_numbers_when_integer() {
        // JD2015's Kinect silhouette samples k_16 as integers (fetch dword 3 bit 0) and takes the
        // player index from the low 3 bits: depth 2500 mm << 3 | player 1, then an empty pixel.
        let mut d = [2 | 1 << 22, 24 | 1 << 6, 1, 0x688 << 1 | 1, 0, 1 << 9];
        let mut row = vec![0u8; 256];
        row[..2].copy_from_slice(&(2500u16 << 3 | 1).to_be_bytes());
        let px = |v: f32| v.to_le_bytes().repeat(4);
        let t = TextureFetch::decode(d);
        assert!(t.integer);
        let want = [px(20001.0), px(0.0)].concat();
        assert_eq!(k16_to_rgba32f(&row, &t), Some(want));
        d[3] &= !1;
        let want = [px(20001.0 / 65535.0), px(0.0)].concat();
        assert_eq!(k16_to_rgba32f(&row, &TextureFetch::decode(d)), Some(want));
    }

    #[test]
    fn tiled_k8_video_planes_decode_through_the_byte_table() {
        // Video planes are tiled k_8; swizzle xyz from x, w = 1.
        let t = TextureFetch {
            format: 2,
            endian: 0,
            swizzle: 5 << 9,
            ..argb_fetch(true, 32, 32)
        };
        let data: Vec<u8> = (0..4096u32).map(|i| (i * 7) as u8).collect();
        let rgba = to_rgba8(&data, &t).expect("k_8 decodes");
        for (x, y) in [(0, 0), (5, 3), (31, 31), (17, 9)] {
            let v = data[tiled_2d(x, y, 32, 0) as usize];
            let o = ((y * 32 + x) * 4) as usize;
            assert_eq!(rgba[o..o + 4], [v, v, v, 255], "({x}, {y})");
        }
    }

    fn argb_fetch(tiled: bool, w: u32, h: u32) -> TextureFetch {
        TextureFetch {
            format: 6,
            endian: 2,
            tiled,
            base: 0,
            pitch: w,
            width: w,
            height: h,
            depth: 1,
            dimension: 1,
            // D3D A8R8G8B8: X = B, Y = G, Z = R, W = A after the 8in32 swap.
            swizzle: 2 | (1 << 3) | (3 << 9),
            packed_mips: false,
            level: 0,
            integer: false,
        }
    }

    fn texel(x: u32, y: u32) -> u32 {
        0x8000_0000 | (x << 16) | (y << 8) | (x ^ y)
    }

    #[test]
    fn a_tiled_8888_texture_untiles_and_swizzles() {
        let (w, h) = (64, 40);
        let mut data = vec![0u8; 64 * 64 * 4];
        for y in 0..h {
            for x in 0..w {
                let off = tiled_2d(x, y, 64, 2) as usize;
                data[off..off + 4].copy_from_slice(&texel(x, y).to_be_bytes());
            }
        }
        let rgba = to_rgba8(&data, &argb_fetch(true, w, h)).expect("8888 decodes");
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        for (x, y) in [(0, 0), (5, 3), (33, 17), (63, 39)] {
            let i = ((y * w + x) * 4) as usize;
            let v = texel(x, y);
            assert_eq!(
                rgba[i..i + 4],
                [(v >> 16) as u8, (v >> 8) as u8, v as u8, (v >> 24) as u8],
                "({x}, {y})"
            );
        }
    }

    #[test]
    fn a_linear_8888_texture_uses_256_byte_rows() {
        let (w, h) = (40, 3);
        let row = 256usize; // 40 * 4 = 160 bytes, padded to 256
        let mut data = vec![0u8; row * h as usize];
        for y in 0..h {
            for x in 0..w {
                let off = y as usize * row + x as usize * 4;
                data[off..off + 4].copy_from_slice(&texel(x, y).to_be_bytes());
            }
        }
        let rgba = to_rgba8(&data, &argb_fetch(false, w, h)).expect("8888 decodes");
        let i = ((2 * w + 39) * 4) as usize;
        let v = texel(39, 2);
        assert_eq!(
            rgba[i..i + 4],
            [(v >> 16) as u8, (v >> 8) as u8, v as u8, 0x80]
        );
    }

    #[test]
    fn a_dxn_block_holds_red_then_green() {
        // Two BC4 blocks: red 200 (index 0) everywhere, green 50 (index 1) everywhere.
        let mut b = [0u8; 16];
        (b[0], b[1]) = (200, 10);
        (b[8], b[9]) = (90, 50);
        let ones = (0..16).fold(0u64, |v, i| v | 1 << (3 * i)).to_le_bytes();
        b[10..16].copy_from_slice(&ones[..6]);
        assert_eq!(decode_block(49, &b)[5], [200, 50, 50, 50]);
        let t = TextureFetch {
            format: 49,
            ..TextureFetch::default()
        };
        assert_eq!(t.block(), Some((4, 4)));
    }

    #[test]
    fn dxt3a_and_dxt5a_are_the_alpha_half_of_their_blocks_in_every_component() {
        let dxt3a = [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE];
        let dxt5a = [200, 40, 0x88, 0xC6, 0xFA, 0x12, 0x34, 0x56];
        for (format, whole, alpha) in [(58, 19, dxt3a), (59, 20, dxt5a)] {
            let mut block = alpha.to_vec();
            block.extend([0; 8]);
            let want = decode_block(whole, &block).map(|c| [c[3]; 4]);
            assert_eq!(decode_block(format, &alpha), want, "format {format}");
            assert!(want.iter().any(|c| *c != want[0]));
            let t = TextureFetch {
                format,
                ..TextureFetch::default()
            };
            assert_eq!(t.block(), Some((4, 3)));
        }
        assert_eq!(decode_block(58, &dxt3a)[5], [0x55; 4]);
    }

    #[test]
    fn a_dxt1_block_decodes_its_two_endpoint_colors() {
        // c0 = pure red, c1 = pure blue (c0 > c1: four-color mode); texel (1, 0) uses index 1.
        let block: [u8; 8] = [0x00, 0xF8, 0x1F, 0x00, 0b0000_0100, 0, 0, 0];
        let t = TextureFetch {
            format: 18,
            endian: 0,
            tiled: false,
            pitch: 4,
            width: 4,
            height: 4,
            dimension: 1,
            swizzle: 1 << 3 | 2 << 6 | 3 << 9,
            ..TextureFetch::default()
        };
        let mut data = vec![0u8; 256];
        data[..8].copy_from_slice(&block);
        let rgba = to_rgba8(&data, &t).expect("DXT1 decodes");
        assert_eq!(rgba[0..4], [255, 0, 0, 255]);
        assert_eq!(rgba[4..8], [0, 0, 255, 255]);
    }

    #[test]
    fn a_packed_base_level_is_read_from_the_mip_tail() {
        // The loading spinner's 128x16 DXT1 gradient: tiled, packed mips, 8in16. Wider than tall,
        // so its base level starts 16 texels (4 blocks) down the tail tile, as in Xenia.
        let t = TextureFetch::decode([0x8100_0002, 0x52, 0x0001_E07F, 0xD10, 0, 0xA00]);
        let red_8in16: [u8; 8] = [0xF8, 0x00, 0x00, 0xF8, 0, 0, 0, 0];
        let mut data = vec![0u8; t.guest_extent().expect("DXT1 extent")];
        let off = tiled_2d(0, 4, 32, 3) as usize;
        data[off..off + 8].copy_from_slice(&red_8in16);
        let rgba = to_rgba8(&data, &t).expect("DXT1 decodes");
        assert_eq!(rgba[0..4], [255, 0, 0, 255]);
    }

    #[test]
    fn a_square_packed_base_level_sits_16_texels_right() {
        let mut t = argb_fetch(true, 16, 16);
        t.packed_mips = true;
        let mut data = vec![0u8; t.guest_extent().expect("8888 extent")];
        let off = tiled_2d(16, 0, 32, 2) as usize;
        data[off..off + 4].copy_from_slice(&texel(0, 0).to_be_bytes());
        let rgba = to_rgba8(&data, &t).expect("8888 decodes");
        assert_eq!(
            rgba[0..4],
            to_rgba8(&texel(0, 0).to_be_bytes(), &argb_fetch(false, 1, 1)).unwrap()[..]
        );
    }

    /// A tiled 8888 fetch of `w` x `h` with mips `min`..`max` at `mips`, its base at `base`.
    fn mipped(w: u32, h: u32, (min, max): (u32, u32), base: u32, mips: u32) -> TextureFetch {
        TextureFetch::decode([
            1 << 31 | (w.next_multiple_of(32) >> 5) << 22,
            base | 6,
            (w - 1) | (h - 1) << 13,
            0o3210 << 1,
            min << 2 | max << 6,
            mips | 1 << 11 | 1 << 9,
        ])
    }

    #[test]
    fn a_texture_still_streaming_in_is_read_from_its_first_loaded_mip() {
        // Until the big level is loaded Kinect Sports gives both levels the mips' address and
        // sets the least level to 1.
        let t = mipped(500, 500, (1, 8), 0x10_0000, 0x10_0000);
        assert_eq!(
            (t.base, t.width, t.height, t.pitch),
            (0x10_0000, 250, 250, 256)
        );
        let t = mipped(512, 256, (0, 9), 0x10_0000, 0x20_0000);
        assert_eq!((t.base, t.width, t.height), (0x10_0000, 512, 256), "loaded");
        let t = mipped(512, 256, (1, 8), 0x10_0000, 0);
        assert_eq!(
            (t.base, t.width, t.height),
            (0x10_0000, 512, 256),
            "no mips"
        );
        // A 32 texel side has its first mip in the packed tail, 16 texels right.
        let t = mipped(32, 32, (1, 5), 0x10_0000, 0x10_0000);
        assert_eq!((t.width, t.height, t.base_offset(1)), (16, 16, (16, 0)));
        // A 16 texel side has it 8 texels into the tail it shares with the base level.
        let t = mipped(256, 16, (1, 4), 0x10_0000, 0x10_0000);
        assert_eq!((t.width, t.height, t.base_offset(4)), (128, 8, (0, 2)));
    }

    #[test]
    fn a_565_texture_takes_constant_one_alpha_from_the_swizzle() {
        let t = TextureFetch {
            format: 4,
            endian: 1,
            tiled: false,
            pitch: 32,
            width: 1,
            height: 1,
            dimension: 1,
            swizzle: 2 | 1 << 3 | 5 << 9,
            ..TextureFetch::default()
        };
        // 0xF800 = red in the top five bits (Z), stored big-endian, 8in16 swap.
        let mut data = vec![0u8; 256];
        data[..2].copy_from_slice(&0xF800u16.to_be_bytes());
        let rgba = to_rgba8(&data, &t).expect("565 decodes");
        assert_eq!(rgba, [255, 0, 0, 255]);
    }

    #[test]
    fn k8_chunked_fast_path_matches_per_texel_decode_for_tiled_linear_and_packed() {
        for &(tiled, packed, w, h) in &[
            (true, false, 64u32, 36u32),
            (true, false, 13, 9),
            (true, true, 16, 16),
            (true, true, 32, 16),
            (false, false, 37, 5),
        ] {
            let t = TextureFetch {
                format: 2,
                endian: 0,
                tiled,
                pitch: w.next_multiple_of(32),
                width: w,
                height: h,
                dimension: 1,
                swizzle: (4 << 3) | (5 << 6),
                packed_mips: packed,
                ..TextureFetch::default()
            };
            let ext = t.guest_extent().expect("k8 extent");
            let data: Vec<u8> = (0..ext).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
            let fast = to_rgba8(&data, &t).expect("fast k8");
            let mut slow = vec![0u8; (w * h * 4) as usize];
            for_each_block(&data, &t, |(x, _), y, _z, b| {
                if x < w as usize && y < h as usize {
                    slow[(y * w as usize + x) * 4..][..4].copy_from_slice(&swizzle(
                        super::texel(t.format, b),
                        t.swizzle,
                        0,
                        255,
                    ));
                }
            })
            .unwrap();
            assert_eq!(
                fast, slow,
                "mismatch for tiled={tiled} packed={packed} {w}x{h}"
            );
        }
    }

    #[test]
    fn tiled_3d_is_a_permutation_of_volume_blocks_for_all_block_sizes() {
        for bpb_log2 in 0..=4u32 {
            let bpb = 1usize << bpb_log2;
            let (w, h, d) = (32u32, 32u32, 8u32);
            let total = (w * h * d) as usize;
            let mut seen = vec![false; total];
            for z in 0..d {
                for y in 0..h {
                    for x in 0..w {
                        let off = tiled_3d(x, y, z, w, h, bpb_log2) as usize;
                        assert_eq!(off % bpb, 0, "bpb_log2={bpb_log2} ({x},{y},{z})");
                        let idx = off / bpb;
                        assert!(idx < total, "bpb_log2={bpb_log2} ({x},{y},{z}) oob {idx}");
                        assert!(!seen[idx], "bpb_log2={bpb_log2} ({x},{y},{z}) reuses {off}");
                        seen[idx] = true;
                    }
                }
            }
        }
    }

    #[test]
    fn fetch_constant_decodes_3d_depth_and_cube_faces() {
        let d3 = [
            1 << 31 | (1 << 22),
            6 | (2 << 6) | 0x0010_0000,
            15 | (7 << 11) | (5 << 22),
            0,
            0,
            2 << 9,
        ];
        let t3 = TextureFetch::decode(d3);
        assert_eq!((t3.dimension, t3.width, t3.height, t3.depth), (2, 16, 8, 6));
        assert_eq!(t3.layers(), 6);

        let dc = [
            1 << 31 | (2 << 22),
            6 | (2 << 6) | 0x0020_0000,
            63 | (63 << 13) | (5 << 26),
            0,
            0,
            3 << 9,
        ];
        let tc = TextureFetch::decode(dc);
        assert_eq!(
            (tc.dimension, tc.width, tc.height, tc.depth),
            (3, 64, 64, 6)
        );
        assert_eq!(tc.layers(), 6);
    }

    #[test]
    fn tiled_and_linear_3d_textures_decode_all_slices() {
        // 8x6x5 crosses two 4-slice Z macro-tile groups.
        let (w, h, d) = (8u32, 6u32, 5u32);
        for tiled in [true, false] {
            let t = TextureFetch {
                format: 6,
                endian: 2,
                tiled,
                pitch: 32,
                width: w,
                height: h,
                depth: d,
                dimension: 2,
                swizzle: 2 | (1 << 3) | (3 << 9),
                ..TextureFetch::default()
            };
            let ext = t.guest_extent().expect("3d extent");
            let mut data = vec![0u8; ext];
            let slice_stride = t.slice_stride().unwrap();
            for z in 0..d {
                for y in 0..h {
                    for x in 0..w {
                        let off = if tiled {
                            tiled_3d(x, y, z, 32, 32, 2) as usize
                        } else {
                            z as usize * slice_stride + y as usize * 256 + x as usize * 4
                        };
                        let v = 0xFF00_0000 | ((z * 40) << 16) | ((y * 30) << 8) | (x * 25);
                        data[off..off + 4].copy_from_slice(&v.to_be_bytes());
                    }
                }
            }
            let rgba = to_rgba8(&data, &t).expect("3d decodes");
            assert_eq!(rgba.len(), (w * h * d * 4) as usize);
            for z in 0..d {
                for (x, y) in [(0, 0), (7, 5), (3, 2)] {
                    let i = (((z * h + y) * w + x) * 4) as usize;
                    assert_eq!(
                        rgba[i..i + 4],
                        [(z * 40) as u8, (y * 30) as u8, (x * 25) as u8, 255],
                        "tiled={tiled} ({x},{y},{z})"
                    );
                }
            }
        }

        // Also exercise the 1-byte k_8 8-pixel chunked fast path in 3D tiled mode.
        let t8 = TextureFetch {
            format: 2,
            endian: 0,
            tiled: true,
            pitch: 32,
            width: 12,
            height: 6,
            depth: 5,
            dimension: 2,
            swizzle: 5 << 9,
            ..TextureFetch::default()
        };
        let mut data8 = vec![0u8; t8.guest_extent().unwrap()];
        for z in 0..5u32 {
            for y in 0..6u32 {
                for x in 0..12u32 {
                    data8[tiled_3d(x, y, z, 32, 32, 0) as usize] = (z * 37 + y * 13 + x) as u8;
                }
            }
        }
        let rgba8 = to_rgba8(&data8, &t8).expect("3d k_8 decodes");
        for (x, y, z) in [(0, 0, 0), (11, 5, 4), (7, 3, 2)] {
            let v = (z * 37 + y * 13 + x) as u8;
            let i = (((z * 6 + y) * 12 + x) * 4) as usize;
            assert_eq!(rgba8[i..i + 4], [v, v, v, 255]);
        }
    }

    #[test]
    fn tiled_and_linear_cube_textures_decode_all_six_faces() {
        let face_colors: [[u8; 4]; 6] = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
            [0, 255, 255, 255],
            [255, 0, 255, 255],
        ];
        for tiled in [true, false] {
            let (w, h) = (16u32, 16u32);
            let t = TextureFetch {
                format: 6,
                endian: 2,
                tiled,
                pitch: 32,
                width: w,
                height: h,
                depth: 6,
                dimension: 3,
                swizzle: 2 | (1 << 3) | (3 << 9),
                ..TextureFetch::default()
            };
            let stride = t.slice_stride().expect("cube stride");
            assert_eq!(stride % 4096, 0, "cube face stride is 4 KiB aligned");
            let mut data = vec![0u8; t.guest_extent().expect("cube extent")];
            for (face, c) in face_colors.iter().enumerate() {
                let argb = u32::from_be_bytes([c[3], c[0], c[1], c[2]]);
                for y in 0..h {
                    for x in 0..w {
                        let off = face * stride
                            + if tiled {
                                tiled_2d(x, y, 32, 2) as usize
                            } else {
                                y as usize * 256 + x as usize * 4
                            };
                        data[off..off + 4].copy_from_slice(&argb.to_be_bytes());
                    }
                }
            }
            let rgba = to_rgba8(&data, &t).expect("cube decodes");
            assert_eq!(rgba.len(), (6 * w * h * 4) as usize);
            for (face, want) in face_colors.iter().enumerate() {
                let i = ((face * h as usize + 9) * w as usize + 5) * 4;
                assert_eq!(&rgba[i..i + 4], want, "tiled={tiled} face={face}");
            }
        }
    }

    #[test]
    fn f24_roundtrips_and_d24_depth_formats_decode() {
        assert_eq!(f32_to_f24(0.0), 0x00_0000);
        assert_eq!(f32_to_f24(-1.0), 0x00_0000);
        assert_eq!(f32_to_f24(1.0), 0xF0_0000);
        assert_eq!(f32_to_f24(0.5), 0xE0_0000);
        assert_eq!(f32_to_f24(0.75), 0xE8_0000);
        assert_eq!(f32_to_f24(2.5), 0xFF_FFFF);
        // Check exact bit-level round-trip across denormals, exponent edges, and normals.
        for v in [
            0x00_0000, 0x00_0001, 0x00_00FF, 0x0F_FFFF, 0x10_0000, 0x10_0001, 0x78_9ABC, 0xDF_FFFF,
            0xE0_0000, 0xE8_0000, 0xEF_FFFF, 0xF0_0000, 0xF8_1234, 0xFF_FFFF,
        ] {
            let f = f24_to_f32(v);
            assert_eq!(f32_to_f24(f), v, "f24 {v:#08x} -> {f}");
        }

        // Decode k_24_8 (format 22) and k_24_8_FLOAT (format 23) as RGBA8 and RGBA32F.
        for (format, depth_bits) in [(22u32, 0x40_0000u32), (23, f32_to_f24(0.25))] {
            let t = TextureFetch {
                format,
                endian: 2,
                tiled: false,
                pitch: 32,
                width: 1,
                height: 1,
                depth: 1,
                dimension: 1,
                swizzle: (1 << 3) | (2 << 6) | (5 << 9),
                ..TextureFetch::default()
            };
            let word = (depth_bits << 8) | 0x5A;
            let mut data = vec![0u8; 256];
            data[..4].copy_from_slice(&word.to_be_bytes());
            let rgba8 = to_rgba8(&data, &t).expect("d24 rgba8");
            assert_eq!(rgba8, [64, 0x5A, 64, 255], "format={format}");
            let rgba32 = d24_to_rgba32f(&data, &t).expect("d24 rgba32f");
            let r = f32::from_le_bytes(rgba32[0..4].try_into().unwrap());
            let g = f32::from_le_bytes(rgba32[4..8].try_into().unwrap());
            assert!((r - 0.25).abs() < 1e-5, "format={format} depth={r}");
            assert!((g - (0x5A as f32 / 255.0)).abs() < 1e-5);
        }
    }

    #[test]
    fn parallel_dxt5_and_rgba8_decode_matches_scalar_for_each_block() {
        for &(format, endian, tiled, w, h) in &[
            (20u32, 1u32, true, 256u32, 256u32),
            (6, 2, true, 256, 256),
            (18, 1, false, 320, 240),
        ] {
            let t = TextureFetch {
                format,
                endian,
                tiled,
                pitch: w.next_multiple_of(32),
                width: w,
                height: h,
                depth: 1,
                dimension: 1,
                swizzle: 2 | (1 << 3) | (3 << 9),
                ..TextureFetch::default()
            };
            let ext = t.guest_extent().expect("extent");
            let data: Vec<u8> = (0..ext).map(|i| ((i * 53 + 17) & 0xFF) as u8).collect();
            let par = to_rgba8(&data, &t).expect("parallel decode");
            let mut scalar = vec![0u8; (w * h * 4) as usize];
            for_each_block(&data, &t, |(bx, bw), by, _z, block| {
                if bw == 1 {
                    if bx < w as usize && by < h as usize {
                        let o = (by * w as usize + bx) * 4;
                        scalar[o..o + 4].copy_from_slice(&swizzle(
                            super::texel(t.format, block),
                            t.swizzle,
                            0,
                            255,
                        ));
                    }
                } else {
                    let texels = decode_block(t.format, block);
                    for (i, c) in texels.iter().enumerate().take(bw * bw) {
                        let (x, y) = (bx + i % bw, by + i / bw);
                        if x < w as usize && y < h as usize {
                            let o = (y * w as usize + x) * 4;
                            scalar[o..o + 4].copy_from_slice(&swizzle(*c, t.swizzle, 0, 255));
                        }
                    }
                }
            })
            .unwrap();
            assert_eq!(
                par, scalar,
                "parallel decode mismatch for fmt={format} tiled={tiled} {w}x{h}"
            );
        }
    }

    #[test]
    fn linear_k16_fast_path_matches_for_each_block() {
        for &(endian, integer, swz) in &[(1u32, true, 0x688u32), (0, false, (4 << 3) | (5 << 9))] {
            let t = TextureFetch {
                format: 24,
                endian,
                tiled: false,
                pitch: 384,
                width: 320,
                height: 240,
                depth: 1,
                dimension: 1,
                swizzle: swz,
                integer,
                ..TextureFetch::default()
            };
            let ext = t.guest_extent().expect("k16 extent");
            let data: Vec<u8> = (0..ext).map(|i| ((i * 41 + 9) & 0xFF) as u8).collect();
            let fast = k16_to_rgba32f(&data, &t).expect("fast k16");
            let scale = if integer { 1.0 } else { 1.0 / 65535.0 };
            let mut slow = vec![0u8; 320 * 240 * 16];
            for_each_block(&data, &t, |(x, _), y, _z, b| {
                let v = f32::from(u16::from_le_bytes([b[0], b[1]])) * scale;
                let px = swizzle([v; 4], t.swizzle, 0.0, 1.0).map(f32::to_le_bytes);
                slow[(y * 320 + x) * 16..][..16].copy_from_slice(px.as_flattened());
            })
            .unwrap();
            assert_eq!(fast, slow, "k16 mismatch endian={endian} int={integer}");
        }
    }
}

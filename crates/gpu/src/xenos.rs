//! Xenos draws on `wgpu` (ADR-014): the command processor calls [`XenosRenderer::draw`] at every
//! `DRAW_INDX`. Render targets are host textures keyed by EDRAM base; resolves copy them back to
//! guest memory in the destination texture layout, so textures and the frontbuffer read them.

use crate::sender::{Batch, Sender};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use xenrust_cpu::GuestMemory;

use crate::pipelines;
use crate::pm4::ShaderStage;
use crate::texture::{self, TextureFetch};
use crate::translate::{self, SamplerUse, Translated, VertexFetchSlice};

const RB_SURFACE_INFO: usize = 0x2000;
const RB_COLOR_INFO: [usize; 4] = [0x2001, 0x2003, 0x2004, 0x2005];
const RB_DEPTH_INFO: usize = 0x2002;
const PA_SC_SCREEN_SCISSOR_TL: usize = 0x200E;
const PA_SC_SCREEN_SCISSOR_BR: usize = 0x200F;
const PA_SC_WINDOW_OFFSET: usize = 0x2080;
const PA_SC_WINDOW_SCISSOR_TL: usize = 0x2081;
const PA_SC_WINDOW_SCISSOR_BR: usize = 0x2082;
const VGT_INDX_OFFSET: usize = 0x2102;
const VGT_MULTI_PRIM_IB_RESET_INDX: usize = 0x2103;
const RB_COLOR_MASK: usize = 0x2104;
const RB_BLEND_RED: usize = 0x2105;
const RB_STENCILREFMASK: usize = 0x210D;
const RB_ALPHA_REF: usize = 0x210E;
const PA_CL_VPORT_XSCALE: usize = 0x210F;
const RB_DEPTHCONTROL: usize = 0x2200;
const RB_BLENDCONTROL0: usize = 0x2201;
const RB_BLENDCONTROL1: usize = 0x2209;
const RB_COLORCONTROL: usize = 0x2202;
const PA_SU_SC_MODE_CNTL: usize = 0x2205;
const PA_CL_VTE_CNTL: usize = 0x2206;
const RB_MODECONTROL: usize = 0x2208;
const PA_SU_VTX_CNTL: usize = 0x2302;
const SQ_PROGRAM_CNTL: usize = 0x2180;
const SQ_CONTEXT_MISC: usize = 0x2181;
const PA_SU_POINT_SIZE: usize = 0x2280;
const PA_SU_POINT_MINMAX: usize = 0x2281;
const PA_SU_LINE_CNTL: usize = 0x2282;
const RB_COPY_CONTROL: usize = 0x2318;
const RB_COPY_DEST_BASE: usize = 0x2319;
const RB_COPY_DEST_PITCH: usize = 0x231A;
const RB_COPY_DEST_INFO: usize = 0x231B;
const RB_DEPTH_CLEAR: usize = 0x231D;
const RB_COLOR_CLEAR: usize = 0x231E;
const ALU_CONSTS: usize = 0x4000;
const FETCH_CONSTS: usize = 0x4800;
const BOOL_CONSTS: usize = 0x4900;
const LOOP_CONSTS: usize = 0x4908;

/// Host render target height: EDRAM rows are in no register; 2048 covers 720p and tiles.
const RT_HEIGHT: u32 = 2048;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24PlusStencil8;
/// Byte size of one draw's ALU constant uniform block (512 vec4s, 256-byte aligned).
const CONSTS_STRIDE: usize = 2048 * 4;
/// Byte size of one draw's `Draw` uniform struct (200 u32s = 800 B) and its 256-byte aligned stride.
const DRAW_SIZE: usize = 200 * 4;
const DRAW_STRIDE: usize = 1024;
/// Maximum draws buffered in the uniform arenas before an automatic flush.
const MAX_BATCH_DRAWS: usize = 512;
/// Big enough for the static meshes and indices of a busy 3D frame, so one batch holds it and
/// each mesh goes up once (Kinect Sports: 7 MiB of vertices and 3 M indices over 500 draws).
const INITIAL_VDATA_BYTES: usize = 32 * 1024 * 1024;
const INITIAL_VLIST_WORDS: usize = 4 * 1024 * 1024;
/// Vertex uploads this big (64 KiB) are shared by later draws of the same batch.
const VDATA_REUSE_MIN_WORDS: usize = 16 * 1024;
/// The same for whole buffers (4 KiB): the shader computes its vertex index, as static meshes
/// do, while dynamic geometry is fetched by plain index and sliced.
const WHOLE_VDATA_REUSE_MIN_WORDS: usize = 1024;
/// Vertices that did not change since an earlier batch stay in this part of the vertex buffer,
/// past the batch's own: copying and sending the static meshes again took a third of the GPU
/// thread in Kinect Sports. Both parts fit the 128 MiB a binding may have.
const STATIC_VDATA_BYTES: usize = 64 * 1024 * 1024;
/// Smaller slices cost more to look up than to copy.
const STATIC_VDATA_MIN_WORDS: usize = 256;
/// The same for triangle lists, past the batch's own in their buffer: making those of the
/// stadium again, 3 M indices a frame, took half of the GPU thread.
const STATIC_VLIST_WORDS: usize = 12 * 1024 * 1024;
const STATIC_MIN_INDICES: u32 = 96;
/// Soft VRAM budget for cached decoded guest textures; stale entries (>3 s unused) are evicted
/// once cached textures exceed this cap so song/scene transitions never exhaust 4 GiB GPUs.
const MAX_CACHED_TEX_BYTES: usize = 256 * 1024 * 1024;
const TEX_EVICT_AGE_SWAPS: u64 = 180;

static NEXT_TEX_ID: AtomicU64 = AtomicU64::new(10);
fn alloc_tex_id() -> u64 {
    NEXT_TEX_ID.fetch_add(1, Ordering::Relaxed)
}

/// Where a draw's indices come from.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IndexSource {
    /// 0, 1, 2, ...
    Auto,
    /// `count` 16- or 32-bit indices at physical `phys`, byte order `endian` (Xenos `Endian`).
    Dma { phys: u32, wide: bool, endian: u32 },
    /// Inline indices embedded directly in `DRAW_INDX` / `DRAW_INDX_2` (`source_select == 1`).
    Immediate(Vec<u32>),
}

/// One `DRAW_INDX` as the command processor decoded it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrawCall {
    pub prim: u32,
    pub count: u32,
    pub index: IndexSource,
}

/// Turns guest primitives into the vertex list the translated vertex shader walks: a triangle
/// list of guest indices, where an entry with bit 31 set is corner `(e >> 28) & 3` of the second
/// triangle of the rectangle whose three indices start at entry `e & 0x0FFFFFFF`, or, with bit 30
/// set too, of the quad around the point or line whose indices start there (each also adds an
/// empty triangle that holds them). `None` for primitive types that are not drawn yet.
pub fn assemble(prim: u32, indices: &[u32], reset: Option<u32>) -> Option<Vec<u32>> {
    let segments: Vec<&[u32]> = match reset {
        Some(r) if matches!(prim, 3 | 5 | 6) => indices.split(|&i| i == r).collect(),
        _ => vec![indices],
    };
    let mut out = Vec::with_capacity(indices.len() * 2);
    let quad = |out: &mut Vec<u32>, a: u32, b: u32| {
        let k = out.len() as u32;
        out.extend([a, b, b]);
        out.extend([0, 1, 2, 2, 1, 3].map(|corner| 0xC000_0000 | corner << 28 | k));
    };
    for s in segments {
        match prim {
            1 => s.iter().for_each(|&p| quad(&mut out, p, p)),
            2 => (s.as_chunks::<2>().0.iter()).for_each(|l| quad(&mut out, l[0], l[1])),
            3 => s.windows(2).for_each(|l| quad(&mut out, l[0], l[1])),
            4 => out.extend_from_slice(&s[..s.len() / 3 * 3]),
            5 => (1..s.len().saturating_sub(1)).for_each(|k| out.extend([s[0], s[k], s[k + 1]])),
            6 => (0..s.len().saturating_sub(2)).for_each(|k| {
                if k % 2 == 0 {
                    out.extend([s[k], s[k + 1], s[k + 2]]);
                } else {
                    out.extend([s[k + 1], s[k], s[k + 2]]);
                }
            }),
            8 => s.as_chunks::<3>().0.iter().for_each(|t| {
                let k = out.len() as u32;
                out.extend_from_slice(t);
                out.extend((0..3).map(|sel| 0x8000_0000 | sel << 28 | k));
            }),
            13 => s
                .as_chunks::<4>()
                .0
                .iter()
                .for_each(|q| out.extend([q[0], q[1], q[2], q[0], q[2], q[3]])),
            _ => return None,
        }
    }
    Some(out)
}

fn s15(v: u32) -> i32 {
    ((v << 17) as i32) >> 17
}

fn window_offset(regs: &[u32]) -> (i32, i32) {
    let v = regs[PA_SC_WINDOW_OFFSET];
    (s15(v & 0x7FFF), s15((v >> 16) & 0x7FFF))
}

/// Xenia's `GetScissor` without the surface pitch clamp: the screen scissor intersected with the
/// window scissor (moved by the window offset unless disabled), as `[x0, y0, x1, y1)`.
fn scissor(regs: &[u32]) -> [i32; 4] {
    let (stl, sbr) = (regs[PA_SC_SCREEN_SCISSOR_TL], regs[PA_SC_SCREEN_SCISSOR_BR]);
    let (tl, br) = (regs[PA_SC_WINDOW_SCISSOR_TL], regs[PA_SC_WINDOW_SCISSOR_BR]);
    let mut w = [
        tl & 0x3FFF,
        (tl >> 16) & 0x3FFF,
        br & 0x3FFF,
        (br >> 16) & 0x3FFF,
    ]
    .map(|v| v as i32);
    if tl >> 31 == 0 {
        let (ox, oy) = window_offset(regs);
        w = [w[0] + ox, w[1] + oy, w[2] + ox, w[3] + oy];
    }
    let x0 = s15(stl & 0x7FFF).max(w[0]).max(0);
    let y0 = s15((stl >> 16) & 0x7FFF).max(w[1]).max(0);
    let x1 = s15(sbr & 0x7FFF).min(w[2]).max(x0);
    let y1 = s15((sbr >> 16) & 0x7FFF).min(w[3]).max(y0);
    [x0, y0, x1, y1]
}

/// Xenia's `GetResolveInfo` rectangle `[x0, y0, x1, y1)` in EDRAM pixels: from the three
/// Direct3D 9 vertices in `verts` (or the destination size), window offset, scissor, aligned to 8.
pub fn resolve_rect(regs: &[u32], verts: Option<[f32; 6]>) -> [u32; 4] {
    let [mut x0, mut y0, mut x1, mut y1] = match verts {
        Some(v) => {
            let half = if regs[PA_SU_VTX_CNTL] & 1 == 0 {
                0.5
            } else {
                0.0
            };
            let fixed = |f: f32| ((f + half) * 256.0).round() as i32;
            let (xs, ys) = ([v[0], v[2], v[4]].map(fixed), [v[1], v[3], v[5]].map(fixed));
            let lo = |a: [i32; 3]| (a.into_iter().min().unwrap_or(0) + 127) >> 8;
            let hi = |a: [i32; 3]| (a.into_iter().max().unwrap_or(0) + 127) >> 8;
            [lo(xs), lo(ys), hi(xs), hi(ys)]
        }
        None => {
            let p = regs[RB_COPY_DEST_PITCH];
            let w = (p & 0x3FFF).min(regs[RB_SURFACE_INFO] & 0x3FFF);
            [0, 0, w as i32, ((p >> 16) & 0x3FFF) as i32]
        }
    };
    if (regs[PA_SU_SC_MODE_CNTL] >> 16) & 1 != 0 {
        let (ox, oy) = window_offset(regs);
        [x0, y0, x1, y1] = [x0 + ox, y0 + oy, x1 + ox, y1 + oy];
    }
    let s = scissor(regs);
    [x0, y0, x1, y1] = [
        x0.clamp(s[0], s[2]),
        y0.clamp(s[1], s[3]),
        x1.clamp(s[0], s[2]),
        y1.clamp(s[1], s[3]),
    ];
    [x0, y0, x1, y1] = [x0 & !7, y0 & !7, (x1 + 7) & !7, (y1 + 7) & !7];
    let pitch = (regs[RB_SURFACE_INFO] & 0x3FFF & !7) as i32;
    [x0, x1] = [x0.min(pitch), x1.min(pitch)];
    if x0 >= x1 || y0 >= y1 {
        return [x0 as u32, y0 as u32, x0 as u32, y0 as u32];
    }
    [x0 as u32, y0 as u32, x1 as u32, y1 as u32]
}

/// The `TextureSign` of a channel that a texture gives as -1 to 1 (0 is as it is, 1 signed).
const SIGN_BIASED: u32 = 2;
const SIGN_GAMMA: u32 = 3;

/// Which of x, y, z and w each texture fetch constant gives with `sign`: four bits each, eight
/// constants to a word.
fn channels_with(sign: u32, regs: &[u32]) -> [u32; 4] {
    let mut out = [0; 4];
    for k in 0..32 {
        let f = &regs[FETCH_CONSTS + 6 * k..][..6];
        for i in 0..4 {
            let from = (f[3] >> (1 + 3 * i)) & 7;
            if from < 4 && (f[0] >> (2 + 2 * from)) & 3 == sign {
                out[k / 8] |= 1 << (k % 8 * 4 + i);
            }
        }
    }
    out
}

/// Two to the power of each texture fetch constant's `exp_adjust`, as f32 bits: a render target
/// that holds up to 32 is copied to a texture as a 32nd of it, and read back times 32.
fn texture_scales(regs: &[u32]) -> [u32; 32] {
    std::array::from_fn(|k| {
        let exp = (regs[FETCH_CONSTS + 6 * k + 3] << 13) as i32 >> 26;
        ((127 + exp) << 23) as u32
    })
}

/// Guest-to-host clip space for a `width` x `height` host viewport: `(ndc_scale, ndc_offset)`.
/// The guest viewport (`PA_CL_VPORT_*` where enabled), window offset and Direct3D 9 half-pixel
/// offset fold into one scale and offset; the host viewport covers the whole target.
pub fn ndc_transform(regs: &[u32], width: u32, height: u32) -> ([f32; 4], [f32; 4]) {
    let vte = regs[PA_CL_VTE_CNTL];
    let reg = |i: usize, off: f32| {
        if (vte >> i) & 1 != 0 {
            f32::from_bits(regs[PA_CL_VPORT_XSCALE + i])
        } else {
            off
        }
    };
    let (sx, ox, sy, oy, sz, oz) = (
        reg(0, 1.0),
        reg(1, 0.0),
        reg(2, 1.0),
        reg(3, 0.0),
        reg(4, 1.0),
        reg(5, 0.0),
    );
    let mut add = [0.0f32; 2];
    if (regs[PA_SU_SC_MODE_CNTL] >> 16) & 1 != 0 {
        let (wx, wy) = window_offset(regs);
        add = [wx as f32, wy as f32];
    }
    if regs[PA_SU_VTX_CNTL] & 1 == 0 {
        add = [add[0] + 0.5, add[1] + 0.5];
    }
    let (w, h) = (width as f32, height as f32);
    (
        [2.0 * sx / w, -2.0 * sy / h, sz, 0.0],
        [
            2.0 * (ox + add[0]) / w - 1.0,
            1.0 - 2.0 * (oy + add[1]) / h,
            oz,
            0.0,
        ],
    )
}

/// How many draws and resolves ran, and why the others did not.
#[derive(Debug, Default)]
pub struct RenderStats {
    pub draws: u64,
    pub resolves: u64,
    pub skipped: BTreeMap<&'static str, u64>,
    /// Texture fetches that sampled the white placeholder, per `(format, dimension)`.
    pub fallback_textures: BTreeMap<(u32, u32), u64>,
    /// Texture uploads per format.
    pub uploads: BTreeMap<u32, u64>,
    pub vertex_bytes: u64,
    /// Triangle list entries sent to the host GPU.
    pub list_words: u64,
    pub time: BTreeMap<&'static str, Duration>,
    /// Draws of primitive types not drawn yet: `(prim, vs hash, ps hash, RB_SURFACE_INFO,
    /// RB_COLOR_MASK)` to `(draws, most indices)`.
    pub unsupported: BTreeMap<UnsupportedKey, (u64, u32)>,
    /// Render targets kept for `XENOS_DUMP_DRAWS`: name, width, height, RGBA8.
    pub snapshots: Vec<(String, u32, u32, Vec<u8>)>,
    /// Frontbuffer swaps seen.
    pub swaps: u64,
    /// Draws whose vertex shader ran as a `MEMEXPORT` compute pass.
    pub memexport_draws: u64,
    /// How many times they were run, several at once.
    pub memexport_runs: u64,
}

/// Debugging aid: `XENOS_TRACE_VS=hash` limits the per-frame trace to one vertex shader.
fn trace_vs() -> Option<u64> {
    static VS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *VS.get_or_init(|| u64::from_str_radix(&std::env::var("XENOS_TRACE_VS").ok()?, 16).ok())
}

/// Debugging aid: `XENOS_TRACE_EVERY=n` prints every draw of every n-th frame.
fn trace_every() -> Option<u64> {
    static EVERY: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("XENOS_TRACE_EVERY")
            .ok()?
            .parse()
            .ok()
            .filter(|&n| n > 0)
    })
}

fn parse_env_range(var: &str) -> Option<(u64, u64)> {
    let v = std::env::var(var).ok()?;
    let (a, b) = v.split_once('-')?;
    Some((a.parse().ok()?, b.parse().ok()?))
}

fn trace_draws_range() -> Option<(u64, u64)> {
    static RANGE: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *RANGE.get_or_init(|| parse_env_range("XENOS_TRACE_DRAWS"))
}

fn dump_draws_range() -> Option<(u64, u64)> {
    static RANGE: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *RANGE.get_or_init(|| parse_env_range("XENOS_DUMP_DRAWS"))
}

/// Debugging aid: `XENOS_DUMP_FRAME=n` keeps the render target after each draw of frame `n` that
/// changed it, and what each of its colour resolves copies.
fn dump_frame() -> Option<u64> {
    static FRAME: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *FRAME.get_or_init(|| std::env::var("XENOS_DUMP_FRAME").ok()?.parse().ok())
}

/// Samples per pixel across and down for the `RB_SURFACE_INFO` MSAA mode. EDRAM stores a
/// multisampled surface like a single-sampled one of 2x height (and 2x width at 4x), so host
/// targets are kept in samples and aliased surfaces share them.
// shortcut: MSAA is supersampling here; sample order within a pixel is not Xenos's.
fn msaa_scale(regs: &[u32]) -> (u32, u32) {
    match (regs[RB_SURFACE_INFO] >> 16) & 3 {
        0 => (1, 1),
        1 => (1, 2),
        _ => (2, 2),
    }
}

/// The bind group layout of one vertex/pixel shader pair.
#[derive(Clone)]
struct Program {
    layout: wgpu::PipelineLayout,
    bgl: wgpu::BindGroupLayout,
    /// `(fetch constant, dimension)` of each texture, bound at `16 + 2k`.
    textures: Vec<(u32, u32)>,
    samplers: Vec<SamplerUse>,
    vfetch: Vec<u32>,
    vfetch_slices: HashMap<u32, VertexFetchSlice>,
}

/// A whole vertex buffer staged in a batch.
struct WholeBuffer {
    phys: u32,
    endian: u32,
    words: usize,
    /// Byte offset in `vdata_stage`.
    at: usize,
    /// From this byte of it on, guest memory was the same when last looked at, and when that was:
    /// `looks` and `cpu_epoch`.
    same_from: usize,
    looked: (u64, u64),
}

/// Guest bytes the host GPU has a copy of, and whether they are still the same.
#[derive(Clone, Copy, Default)]
struct Watched {
    hash: u64,
    /// `GuestMemory::hash_sample_at` of them, once they are trusted.
    sample: u64,
    /// How many times in a row they were the same.
    same: u32,
}

impl Watched {
    /// Big data that has not changed for this long is mostly sampled from then on: reading all
    /// of what never changes took a fifth of the thread that walks the guest's commands.
    const TRUSTED: u32 = 60;
    const BIG: usize = 16 * 1024;

    /// Whether the `len` bytes at `va` are the ones seen last; if not, takes them as seen. Only
    /// with `sample` may big data that was still for a second be sampled.
    // shortcut: a small change inside a big texture that was still for a second may show up to
    // seven frames late; track written pages if a game does that.
    fn unchanged(
        &mut self,
        mem: &GuestMemory,
        va: u32,
        len: usize,
        frame: u64,
        sample: bool,
    ) -> bool {
        if sample
            && len >= Self::BIG
            && self.same >= Self::TRUSTED
            && !(frame + u64::from(va >> 12)).is_multiple_of(8)
            && mem.hash_sample_at(va, len) == self.sample
        {
            return true;
        }
        let hash = mem.hash_bytes_at(va, len);
        if hash != self.hash {
            *self = Self {
                hash,
                ..Self::default()
            };
            return false;
        }
        self.same += 1;
        if len >= Self::BIG && self.same >= Self::TRUSTED {
            self.sample = mem.hash_sample_at(va, len);
        }
        true
    }
}

#[derive(Clone)]
struct Target {
    id: u64,
    tex: wgpu::Texture,
    view: wgpu::TextureView,
}

/// How many partly covered resolves stay on the GPU before the oldest is written to guest memory.
const MAX_UNDER: usize = 8;

/// Sentinel pixel-shader hash for the built-in EDRAM `mode 5` D24S8-to-RGBA8 clear alias pass.
const D24S8_CLEAR_PS_HASH: u64 = 0xD245_8000_0000_0001;

const F24_WGSL: &str = "// texture::f32_to_f24: 20e4 float depth.
fn f24(v: f32) -> u32 {
    if !(v > 0.0) { return 0u; }
    let b = bitcast<u32>(v);
    let e = i32(b >> 23u) - 112;
    let m = b & 0x7FFFFFu;
    if e <= 0 {
        let s = u32(4 - e);
        if s >= 25u { return 0u; }
        return min(((m | 0x800000u) + (1u << (s - 1u))) >> s, 0xFFFFFFu);
    }
    return min((u32(e) << 20u) + ((m + 4u) >> 3u), 0xFFFFFFu);
}";

const D24S8_CLEAR_PS_WGSL: &str = "
struct Draw {
  bools: array<vec4<u32>, 2>,
  loops: array<vec4<u32>, 8>,
  vbase: array<vec4<u32>, 24>,
  ndc_scale: vec4<f32>,
  ndc_offset: vec4<f32>,
  alpha: vec4<u32>,
}
@group(0) @binding(1) var<uniform> draw: Draw;
@fragment
fn main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let d24 = u32(round(clamp(pos.z, 0.0, 1.0) * 16777215.0));
  let r = f32(draw.alpha.w & 255u) / 255.0;
  let g = f32(d24 & 255u) / 255.0;
  let b = f32((d24 >> 8u) & 255u) / 255.0;
  let a = f32((d24 >> 16u) & 255u) / 255.0;
  return vec4<f32>(r, g, b, a);
}
";

#[derive(Clone)]
struct PassTargets {
    color_key: (u32, u32, wgpu::TextureFormat),
    depth_key: (u32, u32),
    second_key: Option<(u32, u32, wgpu::TextureFormat)>,
    color: Target,
    depth: Target,
    second: Option<Target>,
    width: u32,
}

struct PendingDraw {
    pipeline: pipelines::Slot,
    bind_group: wgpu::BindGroup,
    consts_off: u32,
    draw_off: u32,
    scissor: [u32; 4],
    blend_const: [f64; 4],
    stencil_ref: u32,
    vlist_first: u32,
    vlist_len: u32,
}

struct SwapSlot {
    buf: wgpu::Buffer,
    w: u32,
    h: u32,
    row: u32,
    rx: Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    /// The submission that fills `buf`, once it is with the host GPU.
    sent: Option<std::sync::mpsc::Receiver<Option<wgpu::SubmissionIndex>>>,
}

/// The shaders, `(fetch constant, texture, 0)` of each texture and `(binding, 0, sampler)` of each
/// sampler.
type BindGroupKey = (u64, u64, Vec<(u32, u64, u32)>);

struct CachedTexture {
    seen: Watched,
    epoch: u64,
    last_used: u64,
    bytes: usize,
    target: Target,
    /// The [`Resolved::generation`] it was copied from; 0 when decoded from guest memory.
    source: u64,
}

/// A texture partly in guest memory and partly in resolves kept on the GPU.
struct Overlaid {
    target: Target,
    /// The resolves drawn over it, oldest first.
    parts: Vec<Part>,
    /// Of the guest memory below them.
    hash: u64,
    epoch: u64,
    last_used: u64,
}

/// What a resolve writes in guest memory: `log2` of the bytes per texel, and base address, pitch,
/// width and height.
type Shape = (Option<u32>, [u32; 4]);

/// Whether a resolve writes every texel of an older one, tile by tile: it leaves gaps where its
/// width or height ends inside a tile or before its pitch. A tile of 4-byte texels is the same
/// 4 KiB in a surface of any pitch.
fn covers(new: Shape, old: Shape) -> bool {
    let ((bytes, [base, pitch, w, h]), (old_bytes, [old_base, old_pitch, old_w, old_h])) =
        (new, old);
    if bytes != old_bytes || pitch == 0 {
        return false;
    }
    if bytes != Some(2) {
        return (base, pitch) == (old_base, old_pitch) && w >= old_w && h >= old_h;
    }
    if old_base < base || !(old_base - base).is_multiple_of(4096) {
        return false;
    }
    let used = |size: u32, tile: u32| size.saturating_sub(32 * tile).min(32);
    (0..old_h.div_ceil(32)).all(|y| {
        (0..old_w.div_ceil(32)).all(|x| {
            let tile = (old_base - base) / 4096 + y * (old_pitch / 32) + x;
            let (over_x, over_y) = (tile % (pitch / 32), tile / (pitch / 32));
            used(w, over_x) >= used(old_w, x) && used(h, over_y) >= used(old_h, y)
        })
    })
}

/// Whether two resolves write any tile both: those side by side in a surface span the same bytes
/// but don't.
fn share(a: Shape, b: Shape) -> bool {
    let ((_, [_, _, aw, ah]), (_, [_, _, bw, bh])) = (a, b);
    if (a.0, b.0) != (Some(2), Some(2)) {
        return true;
    }
    let (a, b) = if aw * ah < bw * bh { (a, b) } else { (b, a) };
    let ((_, [base, pitch, w, h]), (_, [in_base, in_pitch, in_w, in_h])) = (a, b);
    (0..h.div_ceil(32)).any(|y| {
        (0..w.div_ceil(32)).any(|x| {
            let at = base / 4096 + y * (pitch / 32) + x;
            let Some(tile) = at.checked_sub(in_base / 4096) else {
                return false;
            };
            let (x, y) = (tile % (in_pitch / 32), tile / (in_pitch / 32));
            x < in_w.div_ceil(32) && y < in_h.div_ceil(32)
        })
    })
}

/// Whether two ranges of guest bytes have any in common.
fn meet(a: (u32, u32), b: (u32, u32)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// A resolve drawn over a texture: [`Resolved::generation`], and base address, pitch, width and
/// height.
type Part = (u64, [u32; 4]);

/// Fetch format and swizzle, format of the resolve, whether red and blue are swapped in it, and
/// the format of the texture it is drawn on.
type OverlayKey = (u32, u32, u32, bool, wgpu::TextureFormat);

/// Where a resolve stays on the GPU: in a texture of its own, or in the one kept for a base
/// address, from a texel of it on.
#[derive(Clone, Copy)]
enum Place {
    Own,
    Part(u32, (u32, u32)),
}

/// An 8888 resolve to where none went in this many swaps is written to guest memory at once. The
/// game may read it with the CPU, which nothing here notices: Kinect Party saves its photos so.
const ONE_OFF_SWAPS: u64 = 60;

/// A resolve kept on the GPU (ADR-018): the render target rectangle, not yet in guest memory
/// while `pending`.
#[derive(Clone)]
struct Resolved {
    /// RGBA8, for a wide format `Rgb10a2Unorm` or `Rgba32Float`, or for a depth resolve
    /// `Rg32Uint`: the depth's f32 bits and the stencil.
    target: Target,
    /// `RB_DEPTH_INFO` of a depth resolve.
    depth: Option<u32>,
    w: u32,
    h: u32,
    /// Destination row pitch in texels, a multiple of 32.
    pitch: u32,
    /// `RB_COPY_DEST_BASE`, `RB_COPY_DEST_PITCH`, `RB_COPY_DEST_INFO`.
    dest: [u32; 3],
    generation: u64,
    pending: bool,
    /// [`Resolved::mark`] at the resolve.
    mark: u64,
}

impl Resolved {
    /// The texel format it has in guest memory.
    fn format(&self) -> u32 {
        match ((self.dest[2] >> 7) & 0x3F, self.depth) {
            // A depth surface resolved as 8888 keeps its own 24_8 layout.
            (6, Some(info)) => 22 + u32::from((info >> 16) & 3 == 1),
            (f, _) => f,
        }
    }

    /// The guest bytes the tiled destination spans.
    fn range(&self) -> (u32, u32) {
        let base = self.dest[0];
        let texels = self.pitch * self.h.next_multiple_of(32);
        (
            base,
            base + (texels << dest_bpp_log2(self.format()).unwrap_or(2)).next_multiple_of(4096),
        )
    }

    fn shape(&self) -> Shape {
        let place = [self.dest[0], self.pitch, self.w, self.h];
        (dest_bpp_log2(self.format()), place)
    }

    /// Whether fetch `t`, at any address, reads texels laid out like this resolve's: all of them
    /// or fewer, as resolves are rounded up to 8 texels.
    fn fits(&self, t: &TextureFetch) -> bool {
        let pitch = t.pitch.max(t.width).next_multiple_of(32);
        // Titles also read a depth surface's bytes as a colour.
        (t.format == self.format() || t.format == 6 && self.depth.is_some())
            && t.tiled
            && (t.width <= self.w && t.height <= self.h && pitch == self.pitch)
            // Only the bytes of an 8888 can be swapped apart and still be a channel order; one
            // byte has no order.
            && (matches!(t.format, 2 | 6) || t.endian == self.dest[2] & 7)
            && (wide_format(t.format).is_none() || t.base_offset(1) == (0, 0))
    }

    /// A hash of some of the guest bytes there now. Another one later means the game has written
    /// them: it freed the surface and keeps something else in its memory.
    fn mark(&self, mem: &GuestMemory) -> u64 {
        let (lo, hi) = self.range();
        mem.hash_sample_at(mem.physical_to_virtual(lo), (hi - lo) as usize)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PipelineKey {
    pub vs: u64,
    pub ps: u64,
    pub color: wgpu::TextureFormat,
    pub depth_control: u32,
    /// `(RB_STENCILREFMASK >> 8) & 0xFFFF`: low byte read mask, high byte write mask.
    pub stencil_mask: u16,
    pub blend: u32,
    pub mask: u32,
    /// `PA_SU_SC_MODE_CNTL` bits 0-2: cull front, cull back, clockwise front face.
    pub faces: u32,
    /// The second render target's format, blend and write mask, for a draw that writes it.
    pub second: Option<(wgpu::TextureFormat, u32, u32)>,
}

/// Cached compute pipeline for a Xenos `MEMEXPORT` vertex shader (`eA`/`eM0..eM4`).
struct MemExportPipeline {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    textures: Vec<(u32, u32)>,
    samplers: Vec<SamplerUse>,
    vfetch: Vec<u32>,
    vfetch_slices: HashMap<u32, VertexFetchSlice>,
}

/// A vertex shader's memory exports that wait to be run: what it reads is staged already.
struct MemExport {
    vs_hash: u64,
    pipe: Arc<MemExportPipeline>,
    textures: Vec<(u32, wgpu::TextureView)>,
    samplers: Vec<(u32, wgpu::Sampler)>,
    /// Its ALU constants, draw constants, vertex data and vertex list, in `memexport_stage`.
    input: [std::ops::Range<u64>; 4],
    /// Where in the output buffer its records go.
    out: std::ops::Range<u64>,
    vertices: u32,
    /// The guest memory it may write, from the export streams in its constants.
    writes: Vec<(u32, u32)>,
}

/// Bytes of a record in the output buffer.
const MEMEXPORT_RECORD: u64 = 48;
const MEMEXPORT_ALIGN: usize = 256;
/// No more input than this in one go, and no more output, unless one draw alone has more. Each has
/// to fit in a buffer, and a shader can read all of a big vertex buffer in every draw.
const MAX_MEMEXPORT_BYTES: u64 = 32 << 20;

/// Channel order, whether the source is depth, destination format, one-bit alpha, and the
/// `k_24_8` bytes to give of a depth source (`Some(true)` for `k_24_8_FLOAT`).
type BlitKey = ([u8; 4], bool, wgpu::TextureFormat, bool, Option<bool>, bool);

/// Samples across and down, and for a wide format itself, its exponent bias, whether red and blue
/// are swapped and whether the colours are whole numbers ([`whole_numbers`]).
type ConvertKey = (u32, u32, Option<(u32, i32, bool, bool)>);

type CompiledShader = (wgpu::ShaderModule, Arc<Translated>);

/// Guest vertices as a draw reads them: `(phys, endian, start word, words)`.
type VertexSlice = (u32, u32, usize, usize);

/// What a triangle list is made of: primitive, index count, where they are, strip reset index
/// and `VGT_INDX_OFFSET`.
type ListSource = (u32, u32, IndexSource, Option<u32>, u32);

/// A triangle list in `vlist_buf`, and the vertices it reads.
#[derive(Clone, Copy)]
struct VertexList {
    first: u32,
    len: u32,
    min: u32,
    max: u32,
}

/// Draws and resolves Xenos command streams on a `wgpu` device.
pub struct XenosRenderer {
    pub adapter_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    sender: Sender,
    /// A buffer filled with the last color a surface was cleared to.
    clear_fill: Option<(u32, wgpu::Buffer)>,
    encoder: Option<wgpu::CommandEncoder>,
    passes: u32,
    consts_buf: wgpu::Buffer,
    draw_buf: wgpu::Buffer,
    vdata_buf: wgpu::Buffer,
    vlist_buf: wgpu::Buffer,
    vdata_cap: usize,
    vlist_cap_words: usize,
    consts_stage: Vec<u8>,
    draw_stage: Vec<u8>,
    vdata_stage: Vec<u8>,
    /// Slices this batch already has in `vdata_buf` -> their byte offset.
    vdata_reuse: HashMap<VertexSlice, usize>,
    /// Whole vertex buffers staged in this batch, whose ends other draws read.
    vdata_whole: Vec<WholeBuffer>,
    /// Counts the calls of [`Self::look_again`].
    looks: u64,
    /// What each slice held when last drawn and, once seen twice alike, its offset in the
    /// static part of `vdata_buf`. Then the batch that checked it.
    vdata_static: HashMap<VertexSlice, (Watched, Option<usize>, u64)>,
    /// Bytes used of the static part; past its size it is full and starts over after the batch.
    static_len: usize,
    vlist_stage: Vec<u8>,
    /// The hash of each list's indices when last drawn and, once seen twice alike, the list in
    /// the static part of `vlist_buf`. Then the batch that checked it.
    vlist_static: HashMap<ListSource, (u64, Option<VertexList>, u64)>,
    /// Words used of that part; past its size it is full and starts over before the next draw.
    vlist_static_len: usize,
    tex_scratch: Vec<u8>,
    pending_target: Option<PassTargets>,
    pending_draws: Vec<PendingDraw>,
    bind_groups: HashMap<BindGroupKey, wgpu::BindGroup>,
    shaders: HashMap<(u64, bool), Option<CompiledShader>>,
    d24s8_clear_ps: CompiledShader,
    programs: HashMap<(u64, u64), Option<Arc<Program>>>,
    pipelines: HashMap<PipelineKey, pipelines::Slot>,
    compiler: pipelines::Compiler,
    /// Where new shaders and pipelines are written down for the next start.
    store: Option<pipelines::Store>,
    targets: HashMap<(u32, u32, wgpu::TextureFormat), Target>,
    depths: HashMap<(u32, u32), Target>,
    textures: HashMap<[u32; 6], CachedTexture>,
    cached_tex_bytes: usize,
    /// Ids of the cached textures replaced by new ones since the last swap. A bind group made with
    /// one keeps it in video memory, so the next swap drops those bind groups.
    stale_textures: Vec<u64>,
    /// `(alu_consts_gen, consts_off)` of the last ALU block staged in `consts_stage`.
    last_consts_gen: Option<(u64, u32)>,
    samplers: HashMap<u32, wgpu::Sampler>,
    /// White 2D, 3D and cube textures for fetches not decoded yet.
    placeholders: [(wgpu::TextureView, u64); 3],
    /// Bumped once per swap and whenever a resolve writes back to guest memory.
    cpu_epoch: u64,
    /// What [`Self::texture_view`] gave for a fetch and dimension, as long as `views_at` holds:
    /// `cpu_epoch`, `looks` and `resolve_gen`. Most draws use the textures of the one before.
    views: HashMap<([u32; 6], u32), (wgpu::TextureView, u64)>,
    views_at: (u64, u64, u64),
    /// The last whole-surface 1x resolve as opaque RGBA8: `(RB_COPY_DEST_BASE, width, height, rgba)`.
    last_frame: Option<(u32, u32, u32, Vec<u8>)>,
    /// Resolves kept on the GPU, by physical destination (ADR-018).
    resolved: HashMap<u32, Resolved>,
    /// Older ones still pending below one in `resolved` that does not cover them.
    under: Vec<Resolved>,
    /// Where the 8888 resolves of the last [`ONE_OFF_SWAPS`] went, and at which swap the last did.
    resolved_at: HashMap<u32, u64>,
    /// Off in the tests of kept resolves: most make one resolve to each place.
    write_one_offs: bool,
    resolve_gen: u64,
    /// Double-buffered staging slots for non-stalling swap readback.
    swap_slots: [Option<SwapSlot>; 2],
    swap_hits: u64,
    /// Whether the file `XENOS_TRACE_FILE` names exists: traces frames while it does.
    trace_now: bool,
    /// Debugging aid: shader hashes listed in the file `XENOS_SKIP_FILE` names, read each frame;
    /// draws with one of them are left out, to see what they draw.
    skip_shaders: Vec<u64>,
    /// Batches sent so far.
    batches: u64,
    sync_swap: bool,
    /// Channel blits from a resolve to a fetch, by [`resolve_swizzle`].
    blits: HashMap<BlitKey, wgpu::RenderPipeline>,
    /// Extracts `(depth_f32_bits, stencil_u8)` from `Depth24PlusStencil8` into `Rg32Uint`.
    depth_extract_pipeline: Option<wgpu::RenderPipeline>,
    overlaid: HashMap<[u32; 6], Overlaid>,
    overlays: HashMap<OverlayKey, wgpu::RenderPipeline>,
    /// Averages the samples of a 2x or 4x resolve and packs the wide formats.
    convert_pipelines: HashMap<ConvertKey, wgpu::RenderPipeline>,
    /// Compute pipelines compiled for Xenos `MEMEXPORT` vertex shaders, keyed by VS hash.
    memexport_pipelines: HashMap<u64, Option<Arc<MemExportPipeline>>>,
    /// Lazily allocated compute buffers for `MEMEXPORT` dispatches.
    /// Their input, their output, and the output for the processor to read.
    memexport_buffers: [Option<wgpu::Buffer>; 3],
    /// Memory exports that wait to be run together, in order, and their input.
    memexports: Vec<MemExport>,
    memexport_stage: Vec<u8>,
    /// Vertex shaders that write somewhere else than their constants say.
    memexports_alone: HashSet<u64>,
    /// `XENRUST_READBACK_RESOLVE=1`: every resolve goes to guest memory at once.
    readback_resolves: bool,
    /// Shaders whose WGSL a trace printed already.
    traced_shaders: std::collections::HashSet<u64>,
    pub stats: RenderStats,
}

impl XenosRenderer {
    /// Prepares the pipelines earlier runs of the game needed, written down in the file `path`,
    /// and from now on adds the new ones to it. Returns how many it holds.
    pub fn remember_pipelines(&mut self, path: &std::path::Path) -> std::io::Result<usize> {
        let (store, records) = pipelines::Store::open(path)?;
        let (shaders, keys): (Vec<_>, Vec<_>) = records
            .into_iter()
            .partition(|r| matches!(r, pipelines::Record::Shader { .. }));
        let threads = std::thread::available_parallelism().map_or(2, |n| n.get());
        let device = &self.device;
        let made: Vec<_> = std::thread::scope(|s| {
            let parts = shaders.chunks(shaders.len().div_ceil(threads).max(1));
            let work: Vec<_> = parts
                .map(|part| {
                    s.spawn(move || {
                        let mut out = Vec::new();
                        for r in part {
                            let pipelines::Record::Shader {
                                pixel,
                                hash,
                                flat,
                                dwords,
                            } = r
                            else {
                                continue;
                            };
                            let stage = if *pixel {
                                ShaderStage::Pixel
                            } else {
                                ShaderStage::Vertex
                            };
                            let shader = make_shader(device, stage, *hash, dwords, *flat);
                            out.push(((*hash, *pixel), shader));
                        }
                        out
                    })
                })
                .collect();
            (work.into_iter())
                .flat_map(|w| w.join().unwrap_or_default())
                .collect()
        });
        self.shaders.extend(made);
        let total = keys.len();
        for r in keys {
            let pipelines::Record::Pipeline(key) = r else {
                continue;
            };
            let shader = |hash, pixel| self.shaders.get(&(hash, pixel)).cloned().flatten();
            let ps = if key.ps == D24S8_CLEAR_PS_HASH {
                Some(self.d24s8_clear_ps.clone())
            } else {
                shader(key.ps, true)
            };
            if let (Some((vm, vt)), Some((pm, pt))) = (shader(key.vs, false), ps)
                && let Some(program) = self.program((key.vs, &vt), (key.ps, &pt))
            {
                self.pipeline(key, &vm, &pm, &program, false);
            }
        }
        self.store = Some(store);
        Ok(total)
    }

    /// Compiled shaders and pipelines so far (each one cost a driver compile).
    pub fn cache_sizes(&self) -> (usize, usize) {
        (self.shaders.len(), self.pipelines.len())
    }

    pub fn new() -> Result<Self, crate::GpuError> {
        let crate::WgpuBackend {
            adapter_name,
            device,
            queue,
            ..
        } = crate::WgpuBackend::new_headless()?;
        static ERRORS: AtomicU32 = AtomicU32::new(0);
        device.on_uncaptured_error(Arc::new(|e: wgpu::Error| {
            if ERRORS.fetch_add(1, Ordering::Relaxed) < 20 {
                eprintln!("[xenos] wgpu error: {e}");
            }
        }));
        let placeholders = [
            (wgpu::TextureViewDimension::D2, 1u64),
            (wgpu::TextureViewDimension::D3, 2u64),
            (wgpu::TextureViewDimension::Cube, 3u64),
        ]
        .map(|(d, id)| (placeholder(&device, &queue, d), id));
        let make_buf = |label, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let consts_buf = make_buf(
            "xenos consts arena",
            MAX_BATCH_DRAWS * CONSTS_STRIDE,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let draw_buf = make_buf(
            "xenos draw arena",
            MAX_BATCH_DRAWS * DRAW_STRIDE,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let vdata_buf = make_buf(
            "xenos vdata arena",
            INITIAL_VDATA_BYTES + STATIC_VDATA_BYTES,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let vlist_buf = make_buf(
            "xenos vlist arena",
            (INITIAL_VLIST_WORDS + STATIC_VLIST_WORDS) * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let d24s8_clear_ps = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("xenos d24s8 clear alias"),
            source: wgpu::ShaderSource::Wgsl(D24S8_CLEAR_PS_WGSL.into()),
        });
        Ok(Self {
            adapter_name,
            device,
            sender: Sender::new(queue.clone()),
            clear_fill: None,
            queue,
            encoder: None,
            passes: 0,
            consts_buf,
            draw_buf,
            vdata_buf,
            vlist_buf,
            vdata_cap: INITIAL_VDATA_BYTES,
            vlist_cap_words: INITIAL_VLIST_WORDS,
            consts_stage: Vec::with_capacity(64 * CONSTS_STRIDE),
            draw_stage: Vec::with_capacity(64 * DRAW_STRIDE),
            vdata_stage: Vec::with_capacity(256 * 1024),
            vlist_stage: Vec::with_capacity(16_384),
            vlist_static: HashMap::new(),
            vlist_static_len: 0,
            tex_scratch: Vec::new(),
            pending_target: None,
            pending_draws: Vec::with_capacity(256),
            bind_groups: HashMap::new(),
            shaders: HashMap::new(),
            vdata_reuse: HashMap::new(),
            vdata_whole: Vec::new(),
            looks: 0,
            vdata_static: HashMap::new(),
            static_len: 0,
            d24s8_clear_ps: (
                d24s8_clear_ps,
                Arc::new(Translated {
                    stage: ShaderStage::Pixel,
                    wgsl: D24S8_CLEAR_PS_WGSL.to_string(),
                    textures: Vec::new(),
                    samplers: Vec::new(),
                    vertex_fetch_consts: Vec::new(),
                    vertex_fetch_slices: Vec::new(),
                    writes_depth: false,
                    writes_second: false,
                    has_memexport: false,
                    memexport_wgsl: None,
                }),
            ),
            programs: HashMap::new(),
            pipelines: HashMap::new(),
            compiler: pipelines::Compiler::new(),
            store: None,
            targets: HashMap::new(),
            depths: HashMap::new(),
            textures: HashMap::new(),
            cached_tex_bytes: 0,
            stale_textures: Vec::new(),
            last_consts_gen: None,
            samplers: HashMap::new(),
            placeholders,
            cpu_epoch: 1,
            views: HashMap::new(),
            views_at: (0, 0, 0),
            last_frame: None,
            resolved: HashMap::new(),
            under: Vec::new(),
            resolved_at: HashMap::new(),
            write_one_offs: true,
            resolve_gen: 0,
            swap_slots: [None, None],
            swap_hits: 0,
            trace_now: false,
            skip_shaders: Vec::new(),
            batches: 0,
            sync_swap: std::env::var_os("XENRUST_SYNC_SWAP").is_some(),
            blits: HashMap::new(),
            depth_extract_pipeline: None,
            overlaid: HashMap::new(),
            overlays: HashMap::new(),
            convert_pipelines: HashMap::new(),
            memexport_pipelines: HashMap::new(),
            memexport_buffers: [None, None, None],
            memexports: Vec::new(),
            memexport_stage: Vec::new(),
            memexports_alone: HashSet::new(),
            readback_resolves: std::env::var_os("XENRUST_READBACK_RESOLVE").is_some(),
            traced_shaders: Default::default(),
            stats: RenderStats::default(),
        })
    }

    /// One `DRAW_INDX`: a draw into the bound render targets, or in copy mode a resolve.
    pub fn draw(
        &mut self,
        regs: &[u32],
        mem: &GuestMemory,
        call: &DrawCall,
        vs: &[u32],
        ps: &[u32],
    ) {
        let vh = if vs.is_empty() { 0 } else { hash_words(vs) };
        let ph = if ps.is_empty() { 0 } else { hash_words(ps) };
        self.look_again();
        self.draw_with_hints(regs, mem, call, vs, ps, vh, ph, 0);
        self.finish_memexports(mem);
    }

    /// The game may have written new vertices over those looked at before: it handed over commands,
    /// or the commands waited for it. What the next ones draw is in guest memory by now.
    pub fn look_again(&mut self) {
        self.looks += 1;
    }

    /// One `DRAW_INDX` with precomputed shader hashes and an ALU-constants generation tag from
    /// `CommandProcessor`, avoiding redundant hashing and duplicate 8 KiB constant uploads.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_with_hints(
        &mut self,
        regs: &[u32],
        mem: &GuestMemory,
        call: &DrawCall,
        vs: &[u32],
        ps: &[u32],
        vs_hash: u64,
        ps_hash: u64,
        alu_consts_gen: u64,
    ) {
        if self.tracing() && trace_vs().is_none() {
            eprintln!(
                "[trace f{}] mode {} surf {:08X} color {:08X} dinfo {:08X} stn {:08X} prim {} n {} mask {:X} blend {:08X} depth {:08X} copy {:08X} dest {:08X} dinfo2 {:08X}",
                self.stats.swaps,
                regs[RB_MODECONTROL] & 7,
                regs[RB_SURFACE_INFO],
                regs[RB_COLOR_INFO[0]],
                regs[RB_DEPTH_INFO],
                regs[RB_STENCILREFMASK],
                call.prim,
                call.count,
                regs[RB_COLOR_MASK],
                regs[RB_BLENDCONTROL0],
                regs[RB_DEPTHCONTROL],
                regs[RB_COPY_CONTROL],
                regs[RB_COPY_DEST_BASE],
                regs[RB_COPY_DEST_INFO]
            );
        }
        let edram_mode = regs[RB_MODECONTROL] & 7;
        // Xenos `MEMEXPORT` vertex shaders (e.g. GPU particle / ball-trail emitters) can run
        // under kEDRAMModeNone (0), kColorDepth (4), or kDepthOnly (5) with or without a pixel
        // shader. Execute their memory exports into guest RAM before rasterization.
        if !vs.is_empty()
            && matches!(edram_mode, 0 | 4 | 5)
            && !self.skip_shaders.contains(&vs_hash)
            && let Some((vhash, (_, vt))) = self.shader(regs, ShaderStage::Vertex, vs_hash, vs)
            && vt.has_memexport
        {
            self.run_memexport(regs, mem, call, vhash, &vt);
            if edram_mode == 0 {
                return;
            }
        }
        if !self.memexports.is_empty()
            && self.draws_from_memexports(regs, mem, call, (vs_hash, vs), (ps_hash, ps))
        {
            self.finish_memexports(mem);
        }
        match edram_mode {
            4 | 5 if (self.skip_shaders.iter()).any(|&h| h == vs_hash || h == ps_hash) => {}
            4 | 5 => {
                self.draw_primitives(regs, mem, call, vs, ps, vs_hash, ps_hash, alu_consts_gen)
            }
            6 => self.resolve(regs, mem),
            _ => self.skip("edram mode"),
        }
    }

    /// Drops the bind groups that hold a texture replaced since the last swap. Left to the limit of
    /// 4096 bind groups, they kept gigabytes of replaced textures alive.
    fn drop_stale_bind_groups(&mut self) {
        if self.stale_textures.is_empty() {
            return;
        }
        let stale = std::mem::take(&mut self.stale_textures);
        self.bind_groups
            .retain(|(_, _, textures), _| !textures.iter().any(|t| stale.contains(&t.1)));
    }

    /// Evicts stale textures when total cached GPU texture bytes exceed [`MAX_CACHED_TEX_BYTES`].
    fn maybe_evict_textures(&mut self) {
        let (now, stale) = (self.stats.swaps, &mut self.stale_textures);
        self.overlaid.retain(|_, o| {
            let used = now.saturating_sub(o.last_used) <= TEX_EVICT_AGE_SWAPS;
            if !used {
                stale.push(o.target.id);
            }
            used
        });
        if self.cached_tex_bytes <= MAX_CACHED_TEX_BYTES {
            return;
        }
        let now = self.stats.swaps;
        let before = self.textures.len();
        self.textures.retain(|_, c| {
            // Not a copy the game made of a resolve with the CPU: guest memory has stale bytes at
            // that address, so this is the only right picture of it.
            let cpu_copy = (c.target.tex.usage()).contains(wgpu::TextureUsages::RENDER_ATTACHMENT);
            if c.source == 0 && !cpu_copy && now.saturating_sub(c.last_used) > TEX_EVICT_AGE_SWAPS {
                self.cached_tex_bytes = self.cached_tex_bytes.saturating_sub(c.bytes);
                false
            } else {
                true
            }
        });
        if self.textures.len() != before {
            self.bind_groups.clear();
        }
    }

    /// The last resolved frame when it went to `phys`, the frontbuffer a swap shows: what the guest
    /// texture holds, without untiling it again.
    pub fn take_frame(&mut self, phys: u32) -> Option<(u32, u32, Vec<u8>)> {
        self.stats.swaps += 1;
        self.trace_now =
            std::env::var_os("XENOS_TRACE_FILE").is_some_and(|f| std::path::Path::new(&f).exists());
        if let Some(f) = std::env::var_os("XENOS_SKIP_FILE") {
            let text = std::fs::read_to_string(f).unwrap_or_default();
            self.skip_shaders = (text.split_whitespace())
                .filter_map(|h| u64::from_str_radix(h, 16).ok())
                .collect();
        }
        self.cpu_epoch += 1;
        self.drop_stale_bind_groups();
        self.maybe_evict_textures();
        if let Some(r) = self.resolved.get(&phys).filter(|r| r.format() == 6) {
            self.swap_hits += 1;
            let (target, w, h) = (r.target.clone(), r.w, r.h);
            if self.swap_hits == 1 || self.sync_swap {
                let (mut rgba, _) = self.read_back_raw(&target, [0, 0, w, h]);
                rgba.as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .for_each(|p| p[3] = 255);
                return Some((w, h, rgba));
            }
            let cur = (self.swap_hits as usize) & 1;
            let prev = cur ^ 1;
            // Collect any leftover mapping on `cur` (defensive) before reusing it.
            if self.swap_slots[cur]
                .as_ref()
                .is_some_and(|s| s.rx.is_some())
            {
                let _ = self.finish_swap_slot(cur);
            }
            self.kick_swap_slot(cur, &target, w, h);
            return self.finish_swap_slot(prev);
        }
        match self.last_frame.take() {
            Some((base, w, h, rgba)) if base == phys => Some((w, h, rgba)),
            other => {
                self.last_frame = other;
                None
            }
        }
    }

    fn kick_swap_slot(&mut self, idx: usize, target: &Target, w: u32, h: u32) {
        let row = (w * 4).next_multiple_of(256);
        let reuse = self.swap_slots[idx]
            .as_ref()
            .is_some_and(|s| s.w == w && s.h == h && s.row == row);
        if !reuse {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("xenos swap staging"),
                size: u64::from(row * h),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            self.swap_slots[idx] = Some(SwapSlot {
                buf,
                w,
                h,
                row,
                rx: None,
                sent: None,
            });
        }
        self.encode_pending_draws();
        let buf = &self.swap_slots[idx].as_ref().unwrap().buf;
        let device = &self.device;
        let encoder = self
            .encoder
            .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let (tx, rx) = std::sync::mpsc::channel();
        let slot = self.swap_slots[idx].as_mut().unwrap();
        slot.rx = Some(rx);
        let (at, sent) = std::sync::mpsc::channel();
        slot.sent = Some(sent);
        let buf = slot.buf.clone();
        self.submit_then(Some(Box::new(move |submission| {
            buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = at.send(submission);
        })));
    }

    fn finish_swap_slot(&mut self, idx: usize) -> Option<(u32, u32, Vec<u8>)> {
        let slot = self.swap_slots[idx].as_mut()?;
        let rx = slot.rx.take()?;
        let _ = self.device.poll(wgpu::PollType::Poll);
        let ready = match rx.try_recv() {
            Ok(res) => res,
            Err(_) => {
                let wait = Instant::now();
                // Its own submission, not the newest: that one has the picture after this.
                let submission_index = slot.sent.take().and_then(|s| s.recv().ok()).flatten();
                let _ = self.device.poll(wgpu::PollType::Wait {
                    submission_index,
                    timeout: None,
                });
                *self.stats.time.entry("gpu wait").or_default() += wait.elapsed();
                rx.recv().unwrap_or(Ok(()))
            }
        };
        let (w, h, row) = (slot.w, slot.h, slot.row);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        if ready.is_ok()
            && let Ok(mapped) = slot.buf.slice(..).get_mapped_range()
        {
            for y in 0..h {
                rgba.extend_from_slice(&mapped[(y * row) as usize..][..(w * 4) as usize]);
            }
        }
        slot.buf.unmap();
        rgba.resize((w * h * 4) as usize, 0);
        rgba.as_chunks_mut::<4>()
            .0
            .iter_mut()
            .for_each(|p| p[3] = 255);
        Some((w, h, rgba))
    }

    /// Encodes queued draws targeting the current render targets into a single render pass.
    fn encode_pending_draws(&mut self) {
        let Some(targets) = self.pending_target.take() else {
            return;
        };
        if self.pending_draws.is_empty() {
            return;
        }
        // Those this pass brought new were compiling together while it was put together.
        let t0 = Instant::now();
        for d in self
            .pending_draws
            .iter()
            .filter(|d| d.pipeline.get().is_none())
        {
            d.pipeline.wait();
        }
        *self.stats.time.entry("shader compile").or_default() += t0.elapsed();
        let device = &self.device;
        let encoder = self
            .encoder
            .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
        {
            let colors: Vec<_> = std::iter::once(&targets.color)
                .chain(&targets.second)
                .map(|t| {
                    Some(wgpu::RenderPassColorAttachment {
                        view: &t.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })
                })
                .collect();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("xenos draw batch"),
                color_attachments: &colors,
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth.view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pass.set_viewport(0.0, 0.0, targets.width as f32, RT_HEIGHT as f32, 0.0, 1.0);
            for d in self.pending_draws.drain(..) {
                let Some(pipeline) = d.pipeline.wait() else {
                    continue; // rejected, and said so
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &d.bind_group, &[d.consts_off, d.draw_off]);
                pass.set_scissor_rect(d.scissor[0], d.scissor[1], d.scissor[2], d.scissor[3]);
                pass.set_blend_constant(wgpu::Color {
                    r: d.blend_const[0],
                    g: d.blend_const[1],
                    b: d.blend_const[2],
                    a: d.blend_const[3],
                });
                pass.set_stencil_reference(d.stencil_ref);
                pass.draw(d.vlist_first..d.vlist_first + d.vlist_len, 0..1);
            }
        }
        self.passes += 1;
    }

    /// Hands the staged arenas and the commands so far to the sending thread.
    fn submit_encoder(&mut self) {
        self.submit_then(None);
    }

    /// The same, and runs `then` once they are with the host GPU.
    fn submit_then(&mut self, then: Option<crate::sender::Then>) {
        self.encode_pending_draws();
        self.last_consts_gen = None;
        self.vdata_reuse.clear();
        self.vdata_whole.clear();
        let mut writes = Vec::new();
        for (arena, (stage, buffer)) in [
            (&mut self.consts_stage, &self.consts_buf),
            (&mut self.draw_stage, &self.draw_buf),
            (&mut self.vdata_stage, &self.vdata_buf),
            (&mut self.vlist_stage, &self.vlist_buf),
        ]
        .into_iter()
        .enumerate()
        {
            if !stage.is_empty() {
                let bytes = std::mem::replace(stage, self.sender.vec(arena));
                writes.push((arena, buffer.clone(), bytes));
            }
        }
        let commands = self.encoder.take();
        self.batches += 1;
        if !writes.is_empty() || commands.is_some() || then.is_some() {
            self.sender.send(Batch {
                writes,
                commands,
                then,
            });
        }
        self.passes = 0;
        if self.static_len > STATIC_VDATA_BYTES {
            // Batches in line still read what would be written over.
            self.sender.wait();
            self.vdata_static.clear();
            self.static_len = 0;
        } else if self.vdata_static.len() > 16 * 1024 {
            self.vdata_static.retain(|_, (_, at, _)| at.is_some());
        }
        if self.vlist_static.len() > 16 * 1024 {
            self.vlist_static.retain(|_, (_, list, _)| list.is_some());
        }
    }

    /// Where the end of a buffer from `phys` on already lies in this batch: a game that keeps the
    /// vertices of many small draws in one buffer gives each draw all the rest of it. Not where the
    /// game has written there since. Each part is compared once until [`Self::look_again`]:
    /// hundreds of draws that each compare the rest of 2 MiB take most of a second.
    fn staged_end(
        &mut self,
        mem: &GuestMemory,
        phys: u32,
        endian: u32,
        words: usize,
    ) -> Option<usize> {
        let end = phys as usize + words * 4;
        let whole = self.vdata_whole.iter_mut().rev().find(|b| {
            b.endian == endian
                && b.phys <= phys
                && (phys - b.phys).is_multiple_of(4)
                && b.phys as usize + b.words * 4 >= end
        })?;
        let skip = (phys - whole.phys) as usize;
        let at = whole.at + skip;
        let looked = (self.looks, self.cpu_epoch);
        let same_from = if whole.looked == looked {
            whole.same_from
        } else {
            usize::MAX
        };
        let to = same_from.min(skip + words * 4);
        if to <= skip {
            return Some(at);
        }
        let staged = self.vdata_stage.get(at..whole.at + to)?;
        let mut now = [0u8; 16 * 1024];
        let same = staged.chunks(now.len()).enumerate().all(|(i, was)| {
            let now = &mut now[..was.len()];
            mem.read_bytes_into(mem.physical_to_virtual(phys) + (i * 16 * 1024) as u32, now);
            texture::swap_endian(now, endian);
            *now == *was
        });
        // Only what reaches the end, or what was the same already, is the same from here on.
        if same && (to == same_from || to == whole.words * 4) {
            (whole.same_from, whole.looked) = (skip, looked);
        }
        same.then_some(at)
    }

    /// The byte offset in `vdata_buf` of vertices that did not change since they were last drawn,
    /// sending them up the first time that happens; `None` leaves them to the batch.
    fn static_vertices(&mut self, mem: &GuestMemory, key: VertexSlice) -> Option<usize> {
        let (phys, endian, start, words) = key;
        let (va, len) = (
            mem.physical_to_virtual(phys.wrapping_add(start as u32 * 4)),
            words * 4,
        );
        // Once a batch is enough for what has already stayed the same from one to the next. Not
        // once a frame: the game writes some vertices halfway through one, like the arc of the
        // ring that fills around the hand cursor.
        let (batch, frame) = (self.batches, self.stats.swaps);
        if let Some(&(_, at, seen)) = self.vdata_static.get(&key)
            && at.is_some()
            && seen == batch
        {
            return at;
        }
        let (seen, at, checked) = self.vdata_static.entry(key).or_default();
        *checked = batch;
        // Never sampled: the game rewrites a few vertices of big shared buffers, such as the arc
        // of the ring that fills around the hand cursor.
        if !seen.unchanged(mem, va, len, frame, false) {
            *at = None;
            return None;
        }
        if at.is_some() {
            return *at;
        }
        let place = self.vdata_cap + self.static_len;
        self.static_len += len;
        if self.static_len > STATIC_VDATA_BYTES {
            return None;
        }
        let mut bytes = mem.read_bytes(va, len);
        texture::swap_endian(&mut bytes, endian);
        self.queue
            .write_buffer(&self.vdata_buf, place as u64, &bytes);
        self.stats.vertex_bytes += len as u64;
        *at = Some(place);
        *at
    }

    /// Submits the draws recorded so far.
    pub fn flush(&mut self) {
        self.submit_encoder();
    }

    /// A buffer of at least `size` bytes full of `value`.
    fn filled(&mut self, value: u32, size: u64) -> wgpu::Buffer {
        if let Some((v, b)) = &self.clear_fill
            && *v == value
            && b.size() >= size
        {
            return b.clone();
        }
        let buffer = wgpu::util::DeviceExt::create_buffer_init(
            &self.device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("xenos clear color"),
                contents: value.to_le_bytes().repeat(size as usize / 4).as_slice(),
                usage: wgpu::BufferUsages::COPY_SRC,
            },
        );
        self.clear_fill = Some((value, buffer.clone()));
        buffer
    }

    fn tracing(&self) -> bool {
        self.trace_now || trace_every().is_some_and(|n| self.stats.swaps.is_multiple_of(n))
    }

    fn skip(&mut self, why: &'static str) {
        if self.tracing() {
            eprintln!("[trace f{}]   skipped: {why}", self.stats.swaps);
        }
        *self.stats.skipped.entry(why).or_default() += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_primitives(
        &mut self,
        regs: &[u32],
        mem: &GuestMemory,
        call: &DrawCall,
        vs: &[u32],
        ps: &[u32],
        vs_hash: u64,
        ps_hash: u64,
        alu_consts_gen: u64,
    ) {
        let start = Instant::now();
        self.draw_inner(regs, mem, call, vs, ps, vs_hash, ps_hash, alu_consts_gen);
        *self.stats.time.entry("draw").or_default() += start.elapsed();
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_inner(
        &mut self,
        regs: &[u32],
        mem: &GuestMemory,
        call: &DrawCall,
        vs: &[u32],
        ps: &[u32],
        vs_hash: u64,
        ps_hash_in: u64,
        alu_consts_gen: u64,
    ) {
        let pitch = regs[RB_SURFACE_INFO] & 0x3FFF;
        let (sx, sy) = msaa_scale(regs);
        let width = pitch * sx;
        if pitch == 0 || width > 8192 {
            return self.skip("surface pitch");
        }
        // Points and lines have no back. Rectangle lists are drawn whichever way their corners
        // run, as Xenia draws them.
        let no_cull = if matches!(call.prim, 1..=3 | 8) { 3 } else { 0 };
        let faces = regs[PA_SU_SC_MODE_CNTL] & !no_cull;
        if faces & 3 == 3 {
            return self.skip("both faces culled");
        }
        let edram_mode = regs[RB_MODECONTROL] & 7;
        let depth_info = regs[RB_DEPTH_INFO];
        let depth_base = depth_info & 0xFFF;
        let depth_format = (depth_info >> 16) & 1; // 0 = kD24S8, 1 = kD24FS8
        let dc = regs[RB_DEPTHCONTROL];
        let z_write = (dc & 2 != 0) && (dc & 4 != 0);
        let z_always = ((dc >> 4) & 7) == 7;
        let stencil_replace = (dc & 1 != 0)
            && ((dc >> 8) & 7) == 7
            && ((dc >> 14) & 7) == 2
            && ((regs[RB_STENCILREFMASK] >> 16) & 0xFF) != 0;
        // Xbox 360 D3DDevice::Clear writes 32-bit EDRAM color buffers via a 4x MSAA kDepthOnly
        // (mode 5) D24S8 pass: stencil occupies R (bits 0..7) and 24-bit depth occupies GBA
        // (bits 8..31) in the shared EDRAM tiles at `depth_base`.
        let depth_alias_clear =
            edram_mode == 5 && depth_format == 0 && ((z_write && z_always) || stencil_replace);
        // Mode 5 runs no pixel shader, so it has no alpha test or kill either.
        let depth_only = edram_mode == 5;
        if vs.is_empty() || (!depth_only && ps.is_empty()) {
            return self.skip("no shader");
        }
        if !matches!(call.prim, 1..=6 | 8 | 13) {
            let key = (
                call.prim,
                vs_hash,
                ps_hash_in,
                regs[RB_SURFACE_INFO],
                regs[RB_COLOR_MASK],
            );
            let e = self.stats.unsupported.entry(key).or_default();
            *e = (e.0 + 1, e.1.max(call.count));
            return self.skip("primitive type");
        }
        let wide = matches!(call.index, IndexSource::Dma { wide: true, .. });
        let reset = ((faces >> 21) & 1 != 0)
            .then(|| regs[VGT_MULTI_PRIM_IB_RESET_INDX] & if wide { 0xFF_FFFF } else { 0xFFFF });
        let offset = regs[VGT_INDX_OFFSET];
        if self.vlist_static_len > STATIC_VLIST_WORDS {
            // Here, where no draw of the batch being made points into it any more.
            self.submit_encoder();
            self.sender.wait();
            self.vlist_static.clear();
            self.vlist_static_len = 0;
        }
        let list_source = if matches!(call.index, IndexSource::Immediate(_)) {
            None
        } else {
            Some((call.prim, call.count, call.index.clone(), reset, offset))
        };
        let batch = self.batches;
        let known = list_source
            .as_ref()
            .and_then(|src| self.vlist_static.get(src));
        let checked = known.filter(|(_, list, at)| list.is_some() && *at == batch);
        let list_hash = (call.count >= STATIC_MIN_INDICES && list_source.is_some()).then(|| {
            match &call.index {
                _ if checked.is_some() => checked.map_or(0, |c| c.0),
                IndexSource::Auto | IndexSource::Immediate(_) => 0,
                IndexSource::Dma { phys, wide, .. } => mem.hash_bytes_at(
                    mem.physical_to_virtual(*phys),
                    call.count as usize * if *wide { 4 } else { 2 },
                ),
            }
        });
        let seen = list_hash.and_then(|h| {
            list_source.as_ref().and_then(|src| {
                self.vlist_static
                    .get_mut(src)
                    .filter(|s| s.0 == h)
                    .map(|(_, list, at)| {
                        *at = batch;
                        *list
                    })
            })
        });
        let kept = seen.flatten();
        let mut vlist = Vec::new();
        if kept.is_none() {
            let list = read_indices(mem, call).and_then(|i| assemble(call.prim, &i, reset));
            let Some(list) = list else {
                return self.skip("index buffer");
            };
            vlist = list;
            vlist
                .iter_mut()
                .filter(|e| **e & 0x8000_0000 == 0)
                .for_each(|e| *e = e.wrapping_add(offset) & 0x00FF_FFFF);
            if vlist.is_empty() {
                return self.skip("empty draw");
            }
        }

        let vertex = self.shader(regs, ShaderStage::Vertex, vs_hash, vs);
        let Some((vs_hash, (vs_mod, vs_t))) = vertex else {
            return self.skip("vertex shader");
        };
        let (ps_hash, ps_mod, ps_t) = if depth_only {
            let (module, t) = self.d24s8_clear_ps.clone();
            (D24S8_CLEAR_PS_HASH, module, t)
        } else {
            let pixel = self.shader(regs, ShaderStage::Pixel, ps_hash_in, ps);
            let Some((hash, (pm, pt))) = pixel else {
                return self.skip("pixel shader");
            };
            (hash, pm, pt)
        };
        let Some(program) = self.program((vs_hash, &vs_t), (ps_hash, &ps_t)) else {
            return self.skip("texture bindings");
        };
        let (color_key, color_format, mask, blend_raw) = if depth_alias_clear {
            let fmt = wgpu::TextureFormat::Rgba8Unorm;
            let m = u32::from(stencil_replace) | if z_write && z_always { 0b1110 } else { 0 };
            ((depth_base, width, fmt), fmt, m, 1 | (1 << 16))
        } else {
            let color_info = regs[RB_COLOR_INFO[0]];
            let fmt = target_format(&self.device, color_info);
            let m = if depth_only {
                0
            } else {
                regs[RB_COLOR_MASK] & 0xF
            };
            (
                (color_info & 0xFFF, width, fmt),
                fmt,
                m,
                regs[RB_BLENDCONTROL0] & 0x1FFF_1FFF,
            )
        };
        let depth_key = (depth_base, width);
        let target = self.target_fmt(color_key.0, color_key.1, color_key.2);
        let depth = self.depth(depth_key.0, depth_key.1);
        let z_bits = if dc & 2 != 0 { dc & 0x76 } else { 0 };
        let s_enable = (dc & 1 != 0) && (!depth_alias_clear || stencil_replace);
        let s_bits = if s_enable {
            if dc & 0x80 != 0 {
                dc & 0xFFFF_FF81
            } else {
                dc & 0x000F_FF01
            }
        } else {
            0
        };
        let depth_control = z_bits | s_bits;
        let stencil_mask = if s_enable {
            ((regs[RB_STENCILREFMASK] >> 8) & 0xFFFF) as u16
        } else {
            0
        };
        let faces_norm = if faces & 3 == 0 { 0 } else { faces & 7 };
        let normal = |mask: u32, blend: u32| {
            if mask == 0 || blend_state(blend).is_none() {
                1 | (1 << 16)
            } else {
                blend
            }
        };
        let blend_norm = normal(mask, blend_raw);
        // shortcut: the third and fourth target are not drawn, no game seen uses them.
        let second_mask = (regs[RB_COLOR_MASK] >> 4) & 0xF;
        let second_info = regs[RB_COLOR_INFO[1]];
        let second_key = (
            second_info & 0xFFF,
            width,
            target_format(&self.device, second_info),
        );
        let second =
            (ps_t.writes_second && !depth_only && second_mask != 0 && second_key.0 != color_key.0)
                .then(|| {
                    let blend = normal(second_mask, regs[RB_BLENDCONTROL1] & 0x1FFF_1FFF);
                    (second_key.2, blend, second_mask)
                });
        let second_key = second.map(|_| second_key);
        let second_target = second_key.map(|(base, pitch, fmt)| self.target_fmt(base, pitch, fmt));
        let key = PipelineKey {
            vs: vs_hash,
            ps: ps_hash,
            color: color_format,
            depth_control,
            stencil_mask,
            blend: blend_norm,
            mask,
            faces: faces_norm,
            second,
        };
        let pipeline = self.pipeline(key, &vs_mod, &ps_mod, &program, true);
        if let Some(None) = pipeline.get() {
            return self.skip("pipeline");
        }
        let s = scissor(regs);
        let clamp = |v: i32, scale: u32, max: u32| (v.max(0) as u32 * scale).min(max);
        let (x0, y0) = (clamp(s[0], sx, width), clamp(s[1], sy, RT_HEIGHT));
        let (x1, y1) = (clamp(s[2], sx, width), clamp(s[3], sy, RT_HEIGHT));
        if x1 <= x0 || y1 <= y0 {
            return self.skip("empty scissor");
        }

        // Compute accessed vertex index bounds for tight guest vertex buffer slicing.
        let (mut min_vi, mut max_vi) = kept.map_or((u32::MAX, 0), |l| (l.min, l.max));
        for &e in &vlist {
            if e & 0x8000_0000 == 0 {
                min_vi = min_vi.min(e);
                max_vi = max_vi.max(e);
            }
        }
        struct VSlicePlan {
            k: usize,
            phys: u32,
            endian: u32,
            start_word: usize,
            word_count: usize,
            /// Byte offset of the same words already staged in this batch.
            reuse: Option<usize>,
        }
        // Once the batch is gone, so are the words a draw meant to reuse: the bytes to send again.
        let forget = |plans: &mut [VSlicePlan]| -> usize {
            let gone = plans
                .iter_mut()
                .filter_map(|p| p.reuse.take().map(|_| p.word_count));
            gone.sum::<usize>() * 4
        };
        let batch = self.batches;
        let mut plans = Vec::with_capacity(program.vfetch.len());
        let mut needed_vdata_bytes = 0usize;
        for &k in &program.vfetch {
            let k_usize = k as usize;
            let (d0, d1) = (
                regs[FETCH_CONSTS + 2 * k_usize],
                regs[FETCH_CONSTS + 2 * k_usize + 1],
            );
            let words = ((d1 >> 2) & 0xFF_FFFF) as usize;
            if words > 1 << 22 {
                return self.skip("vertex buffer size");
            }
            let phys = d0 & 0x1FFF_FFFC;
            let endian = d1 & 3;
            let (start_word, word_count) = if min_vi <= max_vi
                && let Some(sl) = program.vfetch_slices.get(&k)
            {
                let start = (i64::from(min_vi) * i64::from(sl.stride) + i64::from(sl.min_offset))
                    .max(0) as usize;
                let end =
                    ((i64::from(max_vi) * i64::from(sl.stride) + i64::from(sl.max_end)).max(0)
                        as usize)
                        .min(words);
                if start < end && start <= i32::MAX as usize {
                    (start, end - start)
                } else {
                    (0, 0)
                }
            } else {
                (0, words)
            };
            let key = (phys, endian, start_word, word_count);
            let reuse = self.vdata_reuse.get(&key).copied().or_else(|| {
                (start_word == 0 && word_count >= WHOLE_VDATA_REUSE_MIN_WORDS)
                    .then(|| self.staged_end(mem, phys, endian, word_count))?
            });
            if reuse.is_none() {
                needed_vdata_bytes += word_count * 4;
            }
            plans.push(VSlicePlan {
                k: k_usize,
                phys,
                endian,
                start_word,
                word_count,
                reuse,
            });
        }

        // Resolve textures before checking arena flush so mid-frame blits encode cleanly in order.
        let mut bound = Vec::with_capacity(program.textures.len());
        let mut bound_fetch = Vec::new();
        let mut bg_tex_key = Vec::with_capacity(program.textures.len());
        let want_trace = (self.tracing() && trace_vs().is_none_or(|h| h == vs_hash))
            || trace_draws_range().is_some_and(|(a, b)| (a..b).contains(&self.stats.draws));
        for &(k, dim) in &program.textures {
            let f: [u32; 6] = std::array::from_fn(|i| regs[FETCH_CONSTS + 6 * k as usize + i]);
            let (view, view_id) = self.texture_view(mem, f, dim);
            bound.push((k, view));
            bg_tex_key.push((k, view_id, 0));
            if want_trace {
                bound_fetch.push(f);
            }
        }
        let mut samplers = Vec::with_capacity(program.samplers.len());
        for s in &program.samplers {
            let (sampler, smp_key) = self.sampler(regs, s);
            samplers.push((s.binding, sampler));
            bg_tex_key.push((s.binding, 0, smp_key));
        }
        // A texture rewritten in place sends the batch first.
        if self.batches != batch {
            needed_vdata_bytes += forget(&mut plans);
        }

        // Flush batch if any staging arena would overflow, and grow storage arenas if a single draw needs more.
        let reuse_consts_off = (alu_consts_gen != 0)
            .then_some(self.last_consts_gen)
            .flatten()
            .filter(|&(g, _)| g == alu_consts_gen)
            .map(|(_, off)| off);
        let needed_consts = if reuse_consts_off.is_some() {
            0
        } else {
            CONSTS_STRIDE
        };
        if self.consts_stage.len() + needed_consts > MAX_BATCH_DRAWS * CONSTS_STRIDE
            || self.draw_stage.len() + DRAW_STRIDE > MAX_BATCH_DRAWS * DRAW_STRIDE
            || self.vdata_stage.len() + needed_vdata_bytes > self.vdata_cap
            || self.vlist_stage.len() / 4 + vlist.len() > self.vlist_cap_words
        {
            self.submit_encoder();
            needed_vdata_bytes += forget(&mut plans);
        }
        if needed_vdata_bytes > self.vdata_cap {
            let new_cap = needed_vdata_bytes
                .next_power_of_two()
                .max(INITIAL_VDATA_BYTES);
            self.vdata_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("xenos vdata arena"),
                size: (new_cap + STATIC_VDATA_BYTES) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.vdata_cap = new_cap;
            self.vdata_static.clear();
            self.static_len = 0;
            self.bind_groups.clear();
        }
        if vlist.len() > self.vlist_cap_words {
            let new_words = vlist.len().next_power_of_two().max(INITIAL_VLIST_WORDS);
            self.vlist_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("xenos vlist arena"),
                size: ((new_words + STATIC_VLIST_WORDS) * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.vlist_cap_words = new_words;
            self.vlist_static.clear();
            self.vlist_static_len = 0;
            self.bind_groups.clear();
        }

        let mut d = [0u32; DRAW_SIZE / 4];
        d[0..8].copy_from_slice(&regs[BOOL_CONSTS..BOOL_CONSTS + 8]);
        d[8..40].copy_from_slice(&regs[LOOP_CONSTS..LOOP_CONSTS + 32]);
        d[160..164].copy_from_slice(&channels_with(SIGN_GAMMA, regs));
        d[164..168].copy_from_slice(&channels_with(SIGN_BIASED, regs));
        d[168..200].copy_from_slice(&texture_scales(regs));
        let vdata_draw_start = self.vdata_stage.len();
        for p in &mut plans {
            let key = (p.phys, p.endian, p.start_word, p.word_count);
            // shortcut: assumes a big buffer does not change within one batch (static
            // meshes); small ones (dynamic, rewritten per draw) are always looked at again.
            let sliced = program.vfetch_slices.contains_key(&(p.k as u32));
            let least = if sliced {
                VDATA_REUSE_MIN_WORDS
            } else {
                WHOLE_VDATA_REUSE_MIN_WORDS
            };
            if p.reuse.is_none() && p.word_count >= STATIC_VDATA_MIN_WORDS && !want_trace {
                p.reuse = self.static_vertices(mem, key);
                if let Some(at) = p.reuse
                    && p.word_count >= least
                {
                    self.vdata_reuse.insert(key, at);
                }
            }
            if want_trace {
                eprintln!(
                    "    fetch {}: {:08X} words {}+{} {} {}",
                    p.k,
                    p.phys,
                    p.start_word,
                    p.word_count,
                    if sliced { "sliced" } else { "whole" },
                    if p.reuse.is_some() { "reused" } else { "read" }
                );
            }
            let at = p.reuse.unwrap_or(self.vdata_stage.len());
            d[40 + p.k] = ((at / 4) as i32 - p.start_word as i32) as u32;
            if p.word_count > 0 && p.reuse.is_none() {
                let start = self.vdata_stage.len();
                self.vdata_stage.resize(start + p.word_count * 4, 0);
                let dst = &mut self.vdata_stage[start..];
                mem.read_bytes_into(
                    mem.physical_to_virtual(p.phys.wrapping_add((p.start_word as u32) * 4)),
                    dst,
                );
                texture::swap_endian(dst, p.endian);
                if p.word_count >= least {
                    if p.start_word == 0 {
                        self.vdata_whole.push(WholeBuffer {
                            phys: p.phys,
                            endian: p.endian,
                            words: p.word_count,
                            at: start,
                            same_from: 0,
                            looked: (self.looks, self.cpu_epoch),
                        });
                    }
                    self.vdata_reuse.insert(key, start);
                }
            }
        }
        self.stats.vertex_bytes += (self.vdata_stage.len() - vdata_draw_start) as u64;
        // Guest pixels cover the whole target; each one is sx x sy samples.
        let (scale, offset) = ndc_transform(regs, pitch, RT_HEIGHT / sy);
        for i in 0..4 {
            d[136 + i] = scale[i].to_bits();
            d[140 + i] = offset[i].to_bits();
        }
        let cc = regs[RB_COLORCONTROL];
        d[144] = if cc & 8 != 0 { cc & 7 } else { 7 };
        if cc & 0x10 != 0 {
            d[144] |= 0x100 | (cc >> 24) << 16;
        }
        d[145] = regs[RB_ALPHA_REF];
        d[146] = (regs[PA_CL_VTE_CNTL] >> 8) & 7;
        d[147] = regs[RB_STENCILREFMASK] & 0xFF;
        // Registers hold half sizes with four fraction bits.
        let size = |v: u32| ((v & 0xFFFF) as f32 / 8.0).to_bits();
        let (point, limits) = (regs[PA_SU_POINT_SIZE], regs[PA_SU_POINT_MINMAX]);
        let line = f32::from_bits(size(regs[PA_SU_LINE_CNTL])).max(1.0);
        let kind = match call.prim {
            1 => 1,
            2 | 3 => 2,
            _ => 0,
        };
        d[148] = (2.0 / pitch as f32).to_bits();
        d[149] = (2.0 / (RT_HEIGHT / sy) as f32).to_bits();
        d[150] = if kind == 2 {
            line.to_bits()
        } else {
            size(point >> 16)
        };
        d[151] = size(point);
        d[152] = if regs[SQ_PROGRAM_CNTL] >> 18 & 1 != 0 {
            regs[SQ_CONTEXT_MISC] >> 8 & 0xFF
        } else {
            u32::MAX
        };
        d[153] = kind;
        d[154] = size(limits);
        d[155] = size(limits >> 16);
        d[156] = (1.0 / sx as f32).to_bits();
        d[157] = (1.0 / sy as f32).to_bits();
        if (regs[PA_SU_SC_MODE_CNTL] >> 16) & 1 != 0 {
            let (wx, wy) = window_offset(regs);
            (d[158], d[159]) = ((wx as f32).to_bits(), (wy as f32).to_bits());
        }

        let consts_off = if alu_consts_gen != 0
            && let Some((g, off)) = self.last_consts_gen
            && g == alu_consts_gen
        {
            off
        } else {
            let off = self.consts_stage.len() as u32;
            push_u32_le_slice(&mut self.consts_stage, &regs[ALU_CONSTS..FETCH_CONSTS]);
            self.last_consts_gen = (alu_consts_gen != 0).then_some((alu_consts_gen, off));
            off
        };
        let draw_off = self.draw_stage.len() as u32;
        push_u32_le_slice(&mut self.draw_stage, &d);
        self.draw_stage.resize(draw_off as usize + DRAW_STRIDE, 0);

        let list = kept.unwrap_or_else(|| {
            // Seen before with the same indices: it stays.
            let at = self.vlist_cap_words + self.vlist_static_len;
            let stays = seen.is_some() && {
                self.vlist_static_len += vlist.len();
                self.vlist_static_len <= STATIC_VLIST_WORDS
            };
            let list = VertexList {
                first: if stays {
                    at
                } else {
                    self.vlist_stage.len() / 4
                } as u32,
                len: vlist.len() as u32,
                min: min_vi,
                max: max_vi,
            };
            let words = vlist.iter().map(|&e| {
                let mapped = if e & 0x8000_0000 != 0 {
                    let k = (e & 0x0FFF_FFFF) + list.first;
                    (e & 0xF000_0000) | (k & 0x0FFF_FFFF)
                } else {
                    e
                };
                mapped.to_le_bytes()
            });
            if stays {
                let words: Vec<[u8; 4]> = words.collect();
                self.queue
                    .write_buffer(&self.vlist_buf, at as u64 * 4, words.as_flattened());
            } else {
                self.vlist_stage.extend(words.flatten());
            }
            self.stats.list_words += vlist.len() as u64;
            if let (Some(h), Some(src)) = (list_hash, list_source) {
                self.vlist_static
                    .insert(src, (h, stays.then_some(list), batch));
            }
            list
        });

        if self.bind_groups.len() > 4096 {
            self.bind_groups.clear();
        }
        let bg_key: BindGroupKey = (vs_hash, ps_hash, bg_tex_key);
        let group = self
            .bind_groups
            .entry(bg_key)
            .or_insert_with(|| {
                let mut entries = Vec::with_capacity(4 + bound.len() + samplers.len());
                entries.push(wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.consts_buf,
                        offset: 0,
                        size: NonZeroU64::new(CONSTS_STRIDE as u64),
                    }),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.draw_buf,
                        offset: 0,
                        size: NonZeroU64::new(DRAW_SIZE as u64),
                    }),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.vdata_buf.as_entire_binding(),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.vlist_buf.as_entire_binding(),
                });
                for (k, view) in &bound {
                    entries.push(wgpu::BindGroupEntry {
                        binding: 16 + 2 * k,
                        resource: wgpu::BindingResource::TextureView(view),
                    });
                }
                for (binding, sampler) in &samplers {
                    entries.push(wgpu::BindGroupEntry {
                        binding: *binding,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    });
                }
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("xenos draw"),
                    layout: &program.bgl,
                    entries: &entries,
                })
            })
            .clone();

        let traced = trace_draws_range().is_some_and(|(a, b)| (a..b).contains(&self.stats.draws));
        if traced || want_trace {
            let vdata_slice = &self.vdata_stage[vdata_draw_start..];
            let pos = |i: usize| {
                vdata_slice.get(4 * i..4 * i + 4).map_or(0.0, |b| {
                    f32::from_bits(u32::from_le_bytes(b.try_into().unwrap_or([0; 4])))
                })
            };
            let tex: Vec<String> = bound_fetch
                .iter()
                .map(|f| {
                    let t = TextureFetch::decode(*f);
                    format!(
                        "t(fmt {} {}x{} swz {:03X} base {:08X} clamp {:03o} tiled {})",
                        t.format,
                        t.width,
                        t.height,
                        t.swizzle,
                        t.base,
                        (f[0] >> 10) & 0x1FF,
                        t.tiled
                    )
                })
                .collect();
            eprintln!(
                "[xenos] draw {} prim {} n {} surf {:08X} mode {} mask {:X} blend {:08X} depth {:08X} colorctl {:08X} vte {:08X} clip {:08X} scissor [{x0} {y0} {x1} {y1}] vs {vs_hash:016x} ps {ps_hash:016x} v0 [{} {} {} {}] {tex:?}",
                self.stats.draws,
                call.prim,
                call.count,
                regs[RB_SURFACE_INFO],
                regs[RB_MODECONTROL],
                mask,
                regs[RB_BLENDCONTROL0],
                regs[RB_DEPTHCONTROL],
                regs[RB_COLORCONTROL],
                regs[PA_CL_VTE_CNTL],
                regs[0x2204],
                pos(0),
                pos(1),
                pos(2),
                pos(3)
            );
            let mut used: Vec<usize> = [&vs_t.wgsl, &ps_t.wgsl]
                .iter()
                .flat_map(|w| {
                    w.split("consts.c[")
                        .skip(1)
                        .filter_map(|r| r.split('u').next()?.parse().ok())
                })
                .collect();
            used.sort_unstable();
            used.dedup();
            let c: Vec<String> = used
                .iter()
                .filter(|&&i| ALU_CONSTS + 4 * i + 4 <= FETCH_CONSTS)
                .map(|&i| {
                    let v = regs[ALU_CONSTS + 4 * i..][..4]
                        .iter()
                        .map(|b| f32::from_bits(*b));
                    format!("c{i}={:?}", v.collect::<Vec<_>>())
                })
                .collect();
            let vport: Vec<f32> = regs[PA_CL_VPORT_XSCALE..][..6]
                .iter()
                .map(|b| f32::from_bits(*b))
                .collect();
            eprintln!(
                "    consts {} bools {:08X?} vport {vport:?}",
                c.join(" "),
                &regs[BOOL_CONSTS..BOOL_CONSTS + 8]
            );
            // Shaders that index constants by a0 read rows the list above misses: print the non-zero ones.
            if vs_t.wgsl.contains("+ a0) & 255u") {
                let rows: Vec<String> = (0..256)
                    .filter(|i| regs[ALU_CONSTS + 4 * *i..][..4].iter().any(|&w| w != 0))
                    .map(|i| {
                        format!(
                            "{i}:{:?}",
                            regs[ALU_CONSTS + 4 * i..][..4]
                                .iter()
                                .map(|b| f32::from_bits(*b))
                                .collect::<Vec<_>>()
                        )
                    })
                    .collect();
                eprintln!("    vs rows {}", rows.join(" "));
            }
            // First fetched vertices: x y z and the 4th word as hex, using the shader's fetch stride.
            let stride: Option<usize> = vs_t
                .wgsl
                .split(" + vi * ")
                .nth(1)
                .and_then(|r| r.split(')').next()?.parse().ok());
            if let (Some(stride), Some(&k)) = (stride, program.vfetch.first()) {
                let word = |i: i32| {
                    usize::try_from(i)
                        .ok()
                        .and_then(|u| self.vdata_stage.get(4 * u..4 * u + 4))
                        .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or([0; 4])))
                };
                // Each vertex once, in the order first used: its first four words.
                let mut seen = std::collections::BTreeSet::new();
                let verts: Vec<String> = vlist
                    .iter()
                    .filter(|e| **e & 0x8000_0000 == 0 && seen.insert(**e))
                    .take(16)
                    .map(|&e| {
                        let b = d[40 + k as usize] as i32 + e as i32 * stride as i32;
                        let w: Vec<String> =
                            (0..4).map(|i| format!("{:08X}", word(b + i))).collect();
                        format!("{e}:({})", w.join(" "))
                    })
                    .collect();
                eprintln!("    verts {}", verts.join(" "));
            }
            for (hash, t) in [(vs_hash, &vs_t), (ps_hash, &ps_t)] {
                if self.traced_shaders.insert(hash) {
                    eprintln!("[wgsl {hash:016x}]\n{}", t.wgsl);
                }
            }
        }
        let blend = |i: usize| f64::from(f32::from_bits(regs[RB_BLEND_RED + i]));
        let same_target = self.pending_target.as_ref().is_some_and(|t| {
            t.color_key == color_key && t.depth_key == depth_key && t.second_key == second_key
        });
        if !same_target {
            self.encode_pending_draws();
            self.pending_target = Some(PassTargets {
                color_key,
                depth_key,
                second_key,
                color: target.clone(),
                depth: depth.clone(),
                second: second_target,
                width,
            });
        }
        self.pending_draws.push(PendingDraw {
            pipeline,
            bind_group: group,
            consts_off,
            draw_off,
            scissor: [x0, y0, x1 - x0, y1 - y0],
            blend_const: [blend(0), blend(1), blend(2), blend(3)],
            stencil_ref: regs[RB_STENCILREFMASK] & 0xFF,
            vlist_first: list.first,
            vlist_len: list.len,
        });
        self.stats.draws += 1;
        // Debugging aid: XENOS_DUMP_DRAWS=a-b keeps the render target after draws a..b.
        if dump_draws_range().is_some_and(|(a, b)| (a..b).contains(&(self.stats.draws - 1)))
            || dump_frame() == Some(self.stats.swaps)
        {
            let name = format!(
                "draw_{:05}_p{}_vs{vs_hash:016x}_ps{ps_hash:016x}",
                self.stats.draws - 1,
                call.prim
            );
            self.snapshot(name, &target, width, (720 * sy).min(RT_HEIGHT));
        }
    }

    /// Debugging aid: keeps what `target` holds now.
    fn snapshot(&mut self, name: String, target: &Target, w: u32, h: u32) {
        let px = self.read_back(target, [0, 0, w, h]);
        let rgba: Vec<u8> = px
            .iter()
            .flat_map(|c| [c[0], c[1], c[2], 1.0].map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8))
            .collect();
        if self.stats.snapshots.last().is_none_or(|s| s.3 != rgba) {
            self.stats.snapshots.push((name, w, h, rgba));
        }
    }

    /// Translates and compiles a shader once; `None` (also cached) when it does not validate.
    /// The compiled shader and the hash to know it by: its own, or another for the variant whose
    /// 3D fetches read the 2D textures `regs` has bound there (a light map, a shadow map).
    fn shader(
        &mut self,
        regs: &[u32],
        stage: ShaderStage,
        hash: u64,
        dwords: &[u32],
    ) -> Option<(u64, CompiledShader)> {
        let s = self.shader_variant(stage, hash, dwords, 0)?;
        let flat = s.1.textures.iter().filter(|t| {
            let dimension = regs[FETCH_CONSTS + 6 * t.fetch_const as usize + 5] >> 9 & 3;
            t.dimension == 2 && dimension <= 1
        });
        let flat = flat.fold(0, |mask, t| mask | 1u32 << t.fetch_const);
        if flat == 0 {
            return Some((hash, s));
        }
        let hash = hash_words(&[hash as u32, (hash >> 32) as u32, flat]);
        Some((hash, self.shader_variant(stage, hash, dwords, flat)?))
    }

    fn shader_variant(
        &mut self,
        stage: ShaderStage,
        hash: u64,
        dwords: &[u32],
        flat: u32,
    ) -> Option<CompiledShader> {
        let pixel = stage == ShaderStage::Pixel;
        if let Some(s) = self.shaders.get(&(hash, pixel)) {
            return s.clone();
        }
        let t0 = Instant::now();
        let compiled = make_shader(&self.device, stage, hash, dwords, flat);
        *self.stats.time.entry("shader compile").or_default() += t0.elapsed();
        if let Some(store) = &mut self.store {
            store.add(&pipelines::Record::Shader {
                pixel,
                hash,
                flat,
                dwords: dwords.to_vec(),
            });
        }
        self.shaders.insert((hash, pixel), compiled.clone());
        compiled
    }

    /// The bind group layout for a shader pair; `None` when both stages sample one fetch
    /// constant as different dimensions.
    fn program(&mut self, vs: (u64, &Translated), ps: (u64, &Translated)) -> Option<Arc<Program>> {
        if let Some(p) = self.programs.get(&(vs.0, ps.0)) {
            return p.clone();
        }
        let mut textures: Vec<(u32, u32)> =
            vs.1.textures
                .iter()
                .chain(&ps.1.textures)
                .map(|t| (t.fetch_const, t.dimension))
                .collect();
        textures.sort_unstable();
        textures.dedup();
        let mut samplers = [&vs.1.samplers[..], &ps.1.samplers[..]].concat();
        samplers.sort_unstable();
        samplers.dedup();
        let program = (!textures.windows(2).any(|w| w[0].0 == w[1].0)).then(|| {
            let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
            let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
                binding,
                visibility,
                ty,
                count: None,
            };
            let uniform = |size: usize| wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: NonZeroU64::new(size as u64),
            };
            let storage = wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            };
            let mut entries = vec![
                entry(0, both, uniform(CONSTS_STRIDE)),
                entry(1, both, uniform(DRAW_SIZE)),
                entry(2, wgpu::ShaderStages::VERTEX, storage),
                entry(3, wgpu::ShaderStages::VERTEX, storage),
            ];
            for &(k, dim) in &textures {
                let ty = wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: view_dimension(dim),
                    multisampled: false,
                };
                entries.push(entry(16 + 2 * k, both, ty));
            }
            for s in &samplers {
                entries.push(entry(
                    s.binding,
                    both,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ));
            }
            let bgl = self
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("xenos program"),
                    entries: &entries,
                });
            let layout = self
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("xenos program"),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });
            let vfetch_slices =
                vs.1.vertex_fetch_slices
                    .iter()
                    .map(|&s| (s.fetch_const, s))
                    .collect();
            Arc::new(Program {
                layout,
                bgl,
                textures,
                samplers,
                vfetch: vs.1.vertex_fetch_consts.clone(),
                vfetch_slices,
            })
        });
        self.programs.insert((vs.0, ps.0), program.clone());
        program
    }

    /// The pipeline for `key`, compiling it if it is new; `wanted` by a draw, or only prepared.
    fn pipeline(
        &mut self,
        key: PipelineKey,
        vs: &wgpu::ShaderModule,
        ps: &wgpu::ShaderModule,
        program: &Program,
        wanted: bool,
    ) -> pipelines::Slot {
        if let Some(p) = self.pipelines.get(&key) {
            if p.get().is_none() && wanted {
                self.compiler.hurry(&key);
            }
            return Arc::clone(p);
        }
        if let Some(store) = &mut self.store {
            store.add(&pipelines::Record::Pipeline(key));
        }
        let device = self.device.clone();
        let (vs, ps, layout) = (vs.clone(), ps.clone(), program.layout.clone());
        let job = Box::new(move || make_pipeline(&device, key, &vs, &ps, &layout));
        let slot = self.compiler.compile(key, wanted, job);
        self.pipelines.insert(key, Arc::clone(&slot));
        slot
    }

    /// Compiles and caches the compute pipeline capturing Xenos `MEMEXPORT` writes for `vs_hash`.
    fn memexport_pipeline(
        &mut self,
        vs_hash: u64,
        vs_t: &Translated,
    ) -> Option<Arc<MemExportPipeline>> {
        if let Some(cached) = self.memexport_pipelines.get(&vs_hash) {
            return cached.clone();
        }
        let wgsl = vs_t.memexport_wgsl.as_deref()?;
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("xenos memexport"),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        let cs = wgpu::ShaderStages::COMPUTE;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cs,
            ty,
            count: None,
        };
        let uniform = |size: usize| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(size as u64),
        };
        let storage_ro = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let storage_rw = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let mut entries = vec![
            entry(0, uniform(CONSTS_STRIDE)),
            entry(1, uniform(DRAW_SIZE)),
            entry(2, storage_ro),
            entry(3, storage_ro),
            entry(4, storage_rw),
        ];
        let mut textures: Vec<(u32, u32)> = vs_t
            .textures
            .iter()
            .map(|t| (t.fetch_const, t.dimension))
            .collect();
        textures.sort_unstable();
        textures.dedup();
        for &(k, dim) in &textures {
            entries.push(entry(
                16 + 2 * k,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: view_dimension(dim),
                    multisampled: false,
                },
            ));
        }
        for s in &vs_t.samplers {
            entries.push(entry(
                s.binding,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ));
        }
        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("xenos memexport"),
                entries: &entries,
            });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("xenos memexport"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("xenos memexport"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let made = match pollster::block_on(scope.pop()) {
            None => Some(Arc::new(MemExportPipeline {
                pipeline,
                bgl,
                textures,
                samplers: vs_t.samplers.clone(),
                vfetch: vs_t.vertex_fetch_consts.clone(),
                vfetch_slices: vs_t
                    .vertex_fetch_slices
                    .iter()
                    .map(|&s| (s.fetch_const, s))
                    .collect(),
            })),
            Some(e) => {
                eprintln!("[xenos] memexport pipeline {vs_hash:016x} rejected: {e}");
                None
            }
        };
        if made.is_some() {
            // Once per shader: its hash is what XENOS_SKIP_FILE takes to leave it out.
            eprintln!("[xenos] memexport vs {vs_hash:016x}");
        }
        self.memexport_pipelines.insert(vs_hash, made.clone());
        made
    }

    /// Runs a vertex shader's memory exports. They wait to be run together with the ones that come
    /// after them ([`Self::finish_memexports`]): the results come back over the graphics card, and
    /// Kinect Party moves its trails with hundreds of such draws of 64 vertices in a picture.
    fn run_memexport(
        &mut self,
        regs: &[u32],
        mem: &GuestMemory,
        call: &DrawCall,
        vs_hash: u64,
        vs_t: &Translated,
    ) {
        let Some(pipe) = self.memexport_pipeline(vs_hash, vs_t) else {
            return;
        };
        if !pipe.textures.is_empty() {
            self.finish_memexports(mem);
        }
        if let Some((phys, len)) = index_bytes(call) {
            self.before_reading(mem, phys, len);
        }
        let Some(mut indices) = read_indices(mem, call) else {
            return;
        };
        if indices.is_empty() {
            return;
        }
        let offset = regs[VGT_INDX_OFFSET];
        for idx in &mut indices {
            *idx = idx.wrapping_add(offset) & 0x00FF_FFFF;
        }

        let mut d = [0u32; DRAW_SIZE / 4];
        d[0..8].copy_from_slice(&regs[BOOL_CONSTS..BOOL_CONSTS + 8]);
        d[8..40].copy_from_slice(&regs[LOOP_CONSTS..LOOP_CONSTS + 32]);
        d[160..164].copy_from_slice(&channels_with(SIGN_GAMMA, regs));
        d[164..168].copy_from_slice(&channels_with(SIGN_BIASED, regs));
        d[168..200].copy_from_slice(&texture_scales(regs));
        d[147] = indices.len() as u32; // draw.alpha.w = vertex count for compute bounds check

        let mut vdata: Vec<u8> = Vec::new();
        for &k in &pipe.vfetch {
            let Some((phys, start_word, words)) =
                fetched_words(regs, k, pipe.vfetch_slices.get(&k), &indices)
            else {
                return;
            };
            let at = vdata.len();
            d[40 + k as usize] = ((at / 4) as i32 - start_word as i32) as u32;
            if words > 0 {
                self.before_reading(mem, phys, words * 4);
                vdata.resize(at + words * 4, 0);
                mem.read_bytes_into(mem.physical_to_virtual(phys), &mut vdata[at..]);
                texture::swap_endian(
                    &mut vdata[at..],
                    regs[FETCH_CONSTS + 2 * k as usize + 1] & 3,
                );
            }
        }
        let textures = pipe.textures.iter().map(|&(k, dim)| {
            let f: [u32; 6] = std::array::from_fn(|i| regs[FETCH_CONSTS + 6 * k as usize + i]);
            let (view, _) = self.texture_view(mem, f, dim);
            (k, view)
        });
        let textures: Vec<_> = textures.collect();
        let samplers = pipe.samplers.iter();
        let samplers = samplers.map(|s| (s.binding, self.sampler(regs, s).0));
        let samplers: Vec<_> = samplers.collect();

        // Up to five writes for each of two exports a vertex.
        let out = 16 + (indices.len() * 10) as u64 * MEMEXPORT_RECORD;
        let input = self.memexport_stage.len() + vdata.len() + indices.len() * 4;
        if (input + CONSTS_STRIDE + DRAW_SIZE) as u64 > MAX_MEMEXPORT_BYTES
            || self.memexports.last().map_or(0, |m| m.out.end) + out > MAX_MEMEXPORT_BYTES
        {
            self.finish_memexports(mem);
        }
        let stage = &mut self.memexport_stage;
        let mut put = |bytes: &[u8]| {
            stage.resize(stage.len().next_multiple_of(MEMEXPORT_ALIGN), 0);
            let start = stage.len();
            stage.extend_from_slice(bytes);
            // A binding is never empty.
            stage.resize(stage.len().max(start + 16), 0);
            start as u64..stage.len() as u64
        };
        let le = |words: &[u32]| {
            let mut bytes = Vec::with_capacity(words.len() * 4);
            push_u32_le_slice(&mut bytes, words);
            bytes
        };
        let input = [
            put(&le(&regs[ALU_CONSTS..FETCH_CONSTS])),
            put(&le(&d)),
            put(&vdata),
            put(&le(&indices)),
        ];
        let start = self.memexports.last().map_or(0, |m| m.out.end);
        let start = start.next_multiple_of(MEMEXPORT_ALIGN as u64);
        let writes = memexport_streams(regs);
        // Shaders that sample are rare, and what they sample may not change under them. Without
        // the address of what a shader writes nobody knows who has to wait for it.
        let alone =
            !textures.is_empty() || writes.is_empty() || self.memexports_alone.contains(&vs_hash);
        self.memexports.push(MemExport {
            vs_hash,
            pipe,
            textures,
            samplers,
            input,
            out: start..start + out,
            vertices: indices.len() as u32,
            writes,
        });
        self.stats.memexport_draws += 1;
        if alone {
            self.finish_memexports(mem);
        }
    }

    /// Whether memory exports still wait that may write to these `len` bytes at `phys`.
    fn memexport_writes(&self, phys: u32, len: usize) -> bool {
        let phys = phys & 0x1FFF_FFFF;
        let end = phys.saturating_add(len as u32);
        let mut writes = self.memexports.iter().flat_map(|m| &m.writes);
        len > 0 && writes.any(|&(lo, hi)| lo < end && phys < hi)
    }

    /// Call before reading `len` bytes of guest memory at `phys`: a memory export may still have to
    /// write them.
    pub fn before_reading(&mut self, mem: &GuestMemory, phys: u32, len: usize) {
        if self.memexport_writes(phys, len) {
            self.finish_memexports(mem);
        }
    }

    /// Whether a draw may read what memory exports have still to write.
    fn draws_from_memexports(
        &mut self,
        regs: &[u32],
        mem: &GuestMemory,
        call: &DrawCall,
        (vs_hash, vs): (u64, &[u32]),
        (ps_hash, ps): (u64, &[u32]),
    ) -> bool {
        // A resolve writes memory too.
        if regs[RB_MODECONTROL] & 7 == 6 {
            return true;
        }
        for (stage, hash, code) in [
            (ShaderStage::Vertex, vs_hash, vs),
            (ShaderStage::Pixel, ps_hash, ps),
        ] {
            let shader = self.shader(regs, stage, hash, code);
            if shader.is_some_and(|(_, (_, t))| !t.textures.is_empty()) {
                return true;
            }
        }
        if index_bytes(call).is_some_and(|(phys, len)| self.memexport_writes(phys, len)) {
            return true;
        }
        let Some((_, (_, vt))) = self.shader(regs, ShaderStage::Vertex, vs_hash, vs) else {
            return false;
        };
        if vt.vertex_fetch_consts.is_empty() {
            return false;
        }
        let Some(mut indices) = read_indices(mem, call) else {
            return true;
        };
        let offset = regs[VGT_INDX_OFFSET];
        for idx in &mut indices {
            *idx = idx.wrapping_add(offset) & 0x00FF_FFFF;
        }
        vt.vertex_fetch_consts.iter().any(|&k| {
            let slice = vt.vertex_fetch_slices.iter().find(|s| s.fetch_const == k);
            fetched_words(regs, k, slice, &indices)
                .is_none_or(|(phys, _, words)| self.memexport_writes(phys, words * 4))
        })
    }

    /// Runs the memory exports that wait, all at once, and writes what they give to guest memory in
    /// the order they came. Needed before anything can see the difference: a command that reads
    /// what they write, or one that tells the game how far the commands are.
    pub fn finish_memexports(&mut self, mem: &GuestMemory) {
        let Some(last) = self.memexports.last() else {
            return;
        };
        let out_bytes = last.out.end;
        let waiting = std::mem::take(&mut self.memexports);
        let mut stage = std::mem::take(&mut self.memexport_stage);
        stage.resize(stage.len().next_multiple_of(4), 0);

        // Submit and drain in-flight render batches so GPU textures are up to date and prior draws
        // reading the destination buffer have already consumed their vertex data.
        let t0 = Instant::now();
        self.submit_encoder();
        self.sender.wait();
        let sync = t0.elapsed();

        let device = &self.device;
        let grown = |buf: &mut Option<wgpu::Buffer>, size: u64, usage| {
            if buf.as_ref().is_none_or(|b| b.size() < size) {
                *buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("xenos memexport"),
                    size: size.next_power_of_two().max(256 * 1024),
                    usage: usage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            buf.clone().unwrap()
        };
        let [input, out, read] = &mut self.memexport_buffers;
        use wgpu::BufferUsages as Use;
        let input = grown(input, stage.len() as u64, Use::UNIFORM | Use::STORAGE);
        let out = grown(out, out_bytes, Use::STORAGE | Use::COPY_SRC);
        let read = grown(read, out_bytes, Use::MAP_READ);
        self.queue.write_buffer(&input, 0, &stage);
        stage.clear();
        self.memexport_stage = stage;

        let mut enc = device.create_command_encoder(&Default::default());
        enc.clear_buffer(&out, 0, Some(out_bytes));
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("xenos memexport"),
                timestamp_writes: None,
            });
            for m in &waiting {
                let part = |buffer, r: &std::ops::Range<u64>| {
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer,
                        offset: r.start,
                        size: NonZeroU64::new(r.end - r.start),
                    })
                };
                let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
                let mut entries: Vec<_> = (0..4)
                    .map(|i| entry(i, part(&input, &m.input[i as usize])))
                    .collect();
                entries.push(entry(4, part(&out, &m.out)));
                for (k, view) in &m.textures {
                    entries.push(entry(16 + 2 * k, wgpu::BindingResource::TextureView(view)));
                }
                for (binding, sampler) in &m.samplers {
                    entries.push(entry(*binding, wgpu::BindingResource::Sampler(sampler)));
                }
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("xenos memexport"),
                    layout: &m.pipe.bgl,
                    entries: &entries,
                });
                pass.set_pipeline(&m.pipe.pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(m.vertices.div_ceil(64), 1, 1);
            }
        }
        enc.copy_buffer_to_buffer(&out, 0, &read, 0, out_bytes);
        let t1 = Instant::now();
        self.queue.submit(Some(enc.finish()));
        let slice = read.slice(..out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let gpu = t1.elapsed();

        let t2 = Instant::now();
        let mut written = Vec::new();
        if let Ok(Ok(())) = rx.recv()
            && let Ok(mapped) = slice.get_mapped_range()
        {
            for m in &waiting {
                let part = &mapped[m.out.start as usize..m.out.end as usize];
                let count = u32::from_le_bytes(part[..4].try_into().unwrap()) as usize;
                let (span, stray) = apply_memexport_records(mem, &part[16..], count, &m.writes);
                if let Some(at) = stray
                    && self.memexports_alone.insert(m.vs_hash)
                {
                    eprintln!(
                        "[xenos] memexport vs {:016x} wrote at {at:08X}, not where its constants say",
                        m.vs_hash
                    );
                }
                written.extend(span);
            }
        }
        read.unmap();
        let apply = t2.elapsed();
        for (k, t) in [
            ("memexport sync", sync),
            ("memexport gpu", gpu),
            ("memexport apply", apply),
        ] {
            *self.stats.time.entry(k).or_default() += t;
        }
        self.stats.memexport_runs += 1;

        if !written.is_empty() {
            let overlaps = |k: &VertexSlice| {
                let s_lo = k.0.wrapping_add((k.2 as u32) * 4);
                let s_hi = s_lo.saturating_add((k.3 as u32) * 4);
                written.iter().any(|&(lo, hi)| s_lo < hi && lo < s_hi)
            };
            self.vdata_reuse.retain(|k, _| !overlaps(k));
            self.vdata_static.retain(|k, _| !overlaps(k));
            self.cpu_epoch += 1;
        }
    }

    /// The host render target for an EDRAM color surface; `pitch` x [`RT_HEIGHT`] pixels.
    fn target(&mut self, base: u32, pitch: u32, format: u32) -> Target {
        self.target_fmt(base, pitch, host_format(&self.device, format))
    }

    fn target_fmt(&mut self, base: u32, pitch: u32, format: wgpu::TextureFormat) -> Target {
        let unorm = format.remove_srgb_suffix();
        if unorm != format {
            let plain = self.target_fmt(base, pitch, unorm);
            let srgb = |plain: Target| Target {
                view: plain.tex.create_view(&wgpu::TextureViewDescriptor {
                    format: Some(format),
                    usage: Some(wgpu::TextureUsages::RENDER_ATTACHMENT),
                    ..Default::default()
                }),
                ..plain
            };
            return self
                .targets
                .entry((base, pitch, format))
                .or_insert_with(|| srgb(plain))
                .clone();
        }
        let device = &self.device;
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        self.targets
            .entry((base, pitch, format))
            .or_insert_with(|| make_texture(device, pitch, RT_HEIGHT, format, usage))
            .clone()
    }

    fn depth(&mut self, base: u32, pitch: u32) -> Target {
        let device = &self.device;
        self.depths
            .entry((base, pitch))
            .or_insert_with(|| {
                make_texture(
                    device,
                    pitch,
                    RT_HEIGHT,
                    DEPTH_FORMAT,
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                )
            })
            .clone()
    }

    /// A guest texture as a host view and unique texture id: uploaded again only when its bytes changed.
    fn texture_view(
        &mut self,
        mem: &GuestMemory,
        f: [u32; 6],
        dim: u32,
    ) -> (wgpu::TextureView, u64) {
        if self.views_at == (self.cpu_epoch, self.looks, self.resolve_gen)
            && let Some(view) = self.views.get(&(f, dim))
        {
            return view.clone();
        }
        let view = self.find_texture(mem, f, dim);
        // Finding it may have written a resolve to guest memory.
        let now = (self.cpu_epoch, self.looks, self.resolve_gen);
        if self.views_at != now {
            self.views.clear();
            self.views_at = now;
        }
        self.views.insert((f, dim), view.clone());
        view
    }

    fn find_texture(
        &mut self,
        mem: &GuestMemory,
        f: [u32; 6],
        dim: u32,
    ) -> (wgpu::TextureView, u64) {
        let base = f[1] & 0xFFFF_F000;
        let t = TextureFetch::decode(f);
        let end = base + t.guest_extent().unwrap_or(0) as u32;
        let hits_resolve = self.resolved.values().chain(&self.under).any(|r| {
            let (lo, hi) = r.range();
            base >= lo && base < hi || r.pending && meet((lo, hi), (base, end))
        });
        let fallback = |s: &mut Self| {
            *s.stats
                .fallback_textures
                .entry((t.format, dim))
                .or_default() += 1;
            s.placeholders[dim.saturating_sub(1).min(2) as usize].clone()
        };
        let dim_matches = match dim {
            1 => t.dimension <= 1,
            2 => t.dimension == 2,
            3 => t.dimension == 3,
            _ => false,
        };
        if !dim_matches {
            return fallback(self);
        }
        if !hits_resolve
            && let Some(c) = self.textures.get_mut(&f)
            && c.epoch == self.cpu_epoch
            && c.source == 0
        {
            c.last_used = self.stats.swaps;
            return (c.target.view.clone(), c.target.id);
        }
        if dim == 1
            && let Some(view) = self.resolved_view(f, &t)
        {
            return view;
        }
        if dim == 1
            && let Some(parts) = self.overlays(mem, f, &t)
        {
            return self.overlaid(mem, f, &t, parts);
        }
        self.write_pending_resolves(mem, Some(&t));
        self.memory_texture(mem, f, &t, dim, dim == 1)
    }

    /// The fetch `f` as guest memory has it. With `copies` it may be one the game made of a kept
    /// resolve with the processor.
    fn memory_texture(
        &mut self,
        mem: &GuestMemory,
        f: [u32; 6],
        t: &TextureFetch,
        dim: u32,
        copies: bool,
    ) -> (wgpu::TextureView, u64) {
        let fallback = |s: &mut Self| {
            *s.stats
                .fallback_textures
                .entry((t.format, dim))
                .or_default() += 1;
            s.placeholders[dim.saturating_sub(1).min(2) as usize].clone()
        };
        let Some(len) = t.guest_extent() else {
            return fallback(self);
        };
        let layers = t.layers();
        let bad_dims = t.width == 0
            || t.height == 0
            || t.width > 8192
            || t.height > 8192
            || (dim == 2 && (t.width > 2048 || t.height > 2048 || layers > 2048))
            || (dim == 3 && (t.width != t.height || layers != 6));
        if bad_dims {
            return fallback(self);
        }
        // Zero-copy hash directly over guest RAM before touching `tex_scratch`: unchanged static
        // textures skip the multi-megabyte guest-to-scratch copy on every frame.
        let va = mem.physical_to_virtual(t.base);
        let mut seen = Watched::default();
        let cached = self.textures.get_mut(&f).filter(|c| c.source == 0);
        if let Some(c) = &cached {
            seen = c.seen;
        }
        let same = seen.unchanged(mem, va, len, self.stats.swaps, true);
        if let Some(c) = cached.filter(|_| same) {
            c.seen = seen;
            c.epoch = self.cpu_epoch;
            c.last_used = self.stats.swaps;
            return (c.target.view.clone(), c.target.id);
        }
        // The game copied a surface with the CPU while its resolve was only on the GPU, so it got
        // the stale bytes: show the resolve, the oldest if several fit (Kinect Sports flips its
        // menu wall from such a copy to the next one).
        let sample = std::cell::LazyCell::new(|| mem.hash_sample_at(va, len));
        let copied = |(_, r): &(&u32, &Resolved)| r.pending && r.fits(t) && r.mark == *sample;
        if copies
            && let Some((&base, _)) = (self.resolved.iter())
                .filter(copied)
                .min_by_key(|(_, r)| r.generation)
        {
            return self.blit_resolve(f, t, base, seen.hash, 0);
        }
        self.tex_scratch.resize(len, 0);
        mem.read_bytes_into(va, &mut self.tex_scratch);
        let start = Instant::now();
        // k_16 and k_24_8/k_24_8_FLOAT keep full precision where the device can filter floats.
        let (format, bpp, pixels) = match self
            .device
            .features()
            .contains(wgpu::Features::FLOAT32_FILTERABLE)
            .then(|| {
                texture::k16_to_rgba32f(&self.tex_scratch, t)
                    .or_else(|| texture::d24_to_rgba32f(&self.tex_scratch, t))
            })
            .flatten()
        {
            Some(p) => (wgpu::TextureFormat::Rgba32Float, 16, Some(p)),
            None => (
                wgpu::TextureFormat::Rgba8Unorm,
                4,
                texture::to_rgba8(&self.tex_scratch, t),
            ),
        };
        let Some(rgba) = pixels.filter(|p| p.len() == (t.width * t.height * layers * bpp) as usize)
        else {
            return fallback(self);
        };
        *self.stats.uploads.entry(t.format).or_default() += 1;
        *self.stats.time.entry("texture decode").or_default() += start.elapsed();
        let usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC;
        // Same size and format: rewrite the texture in place, so bind groups keep pointing at it and
        // a new one per video frame does not pile up in GPU memory.
        // Mips where the fetch filters between them (mip filter point or linear, a largest level
        // above 0): a far fine texture, like Kinect Sports' table tennis net, aliases without.
        // shortcut: box-filtered from the base level, not the game's own mips in guest memory.
        let wants_mips = dim == 1
            && layers == 1
            && format == wgpu::TextureFormat::Rgba8Unorm
            && (f[3] >> 23) & 3 < 2
            && (f[4] >> 6) & 0xF > 0;
        let levels = if wants_mips {
            (32 - t.width.max(t.height).leading_zeros()).min(((f[4] >> 6) & 0xF) + 1)
        } else {
            1
        };
        let reuse = self.textures.get(&f).map(|c| c.target.clone()).filter(|d| {
            (
                d.tex.width(),
                d.tex.height(),
                d.tex.depth_or_array_layers(),
                d.tex.format(),
                d.tex.mip_level_count(),
            ) == (t.width, t.height, layers, format, levels)
                && d.tex.usage().contains(wgpu::TextureUsages::COPY_DST)
        });
        let tex = match reuse {
            Some(d) => {
                // The queue write lands before unsubmitted draws, which sample the old texels.
                self.submit_encoder();
                self.sender.wait();
                d
            }
            None => make_texture_dim(
                &self.device,
                [t.width, t.height, layers, levels],
                view_dimension(dim),
                format,
                usage,
            ),
        };
        self.queue.write_texture(
            tex.tex.as_image_copy(),
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(t.width * bpp),
                rows_per_image: Some(t.height),
            },
            wgpu::Extent3d {
                width: t.width,
                height: t.height,
                depth_or_array_layers: layers,
            },
        );
        let (mut mip, mut w, mut h) = (rgba, t.width, t.height);
        for level in 1..levels {
            (mip, w, h) = texture::half_rgba8(&mip, w, h);
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex.tex,
                    mip_level: level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &mip,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
        let base_bytes =
            (t.width as usize) * (t.height as usize) * (layers as usize) * (bpp as usize);
        // Mips add a third.
        let tex_bytes = base_bytes + if levels > 1 { base_bytes / 3 } else { 0 };
        if let Some(old) = self.textures.insert(
            f,
            CachedTexture {
                seen,
                epoch: self.cpu_epoch,
                last_used: self.stats.swaps,
                bytes: tex_bytes,
                target: tex.clone(),
                source: 0,
            },
        ) {
            self.cached_tex_bytes = self.cached_tex_bytes.saturating_sub(old.bytes);
            if old.target.id != tex.id {
                self.stale_textures.push(old.target.id);
            }
        }
        self.cached_tex_bytes = self.cached_tex_bytes.saturating_add(tex_bytes);
        (tex.view, tex.id)
    }

    /// The fetch `f` of a resolve kept on the GPU with the same base, size and pitch, its channels
    /// arranged as the guest memory path would (ADR-018).
    fn resolved_view(&mut self, f: [u32; 6], t: &TextureFetch) -> Option<(wgpu::TextureView, u64)> {
        let r = self.resolved.get(&t.base).filter(|r| r.fits(t))?;
        // A newer one may hold a part of it.
        let newer = |o: &Resolved| {
            o.generation > r.generation && meet(o.range(), r.range()) && share(o.shape(), r.shape())
        };
        if self.resolved.values().chain(&self.under).any(newer) {
            return None;
        }
        let generation = r.generation;
        let epoch = self.cpu_epoch;
        if let Some(c) = self.textures.get_mut(&f)
            && c.source == generation
        {
            c.epoch = epoch;
            c.last_used = self.stats.swaps;
            return Some((c.target.view.clone(), c.target.id));
        }
        Some(self.blit_resolve(f, t, t.base, 0, generation))
    }

    /// The resolves that hold parts of fetch `t` and are not in guest memory yet, oldest first.
    /// None if there are none, or if one is not made of 4-byte texels like `t`: those go through
    /// guest memory.
    fn overlays(&mut self, mem: &GuestMemory, f: [u32; 6], t: &TextureFetch) -> Option<Vec<Part>> {
        let mips = (f[3] >> 23) & 3 < 2 && (f[4] >> 6) & 0xF > 0;
        let filterable = (self.device.features()).contains(wgpu::Features::FLOAT32_FILTERABLE);
        let (lo, hi) = (t.base, t.base + t.guest_extent()? as u32);
        if !t.tiled
            || self.readback_resolves
            || t.base_offset(1) != (0, 0)
            || !(t.format == 6 && !mips || matches!(t.format, 22 | 23) && filterable)
        {
            return None;
        }
        let hit = |r: &Resolved| meet(r.range(), (lo, hi));
        // The game has written over these since.
        let live = |r: &Resolved| !(r.pending && hit(r)) || r.mark(mem) == r.mark;
        let kept = self.resolved.len() + self.under.len();
        self.resolved.retain(|_, r| live(r));
        self.under.retain(live);
        if self.resolved.len() + self.under.len() < kept {
            self.views.clear();
        }
        let mut parts = Vec::new();
        for r in (self.resolved.values().chain(&self.under)).filter(|r| r.pending && hit(r)) {
            let words = matches!(r.format(), 6 | 22 | 23);
            if !words || r.dest[2] & 7 != t.endian {
                return None;
            }
            parts.push((r.generation, [r.dest[0], r.pitch, r.w, r.h]));
        }
        parts.sort_unstable();
        (!parts.is_empty()).then_some(parts)
    }

    /// The fetch `f` as guest memory would have it with the resolves `parts` ([`Self::overlays`])
    /// written there: they are drawn over the texture on the GPU, as games keep small surfaces in
    /// the unused parts of big ones (Kinect Party in its shadow maps).
    fn overlaid(
        &mut self,
        mem: &GuestMemory,
        f: [u32; 6],
        t: &TextureFetch,
        parts: Vec<Part>,
    ) -> (wgpu::TextureView, u64) {
        let (epoch, now) = (self.cpu_epoch, self.stats.swaps);
        if let Some(o) = self.overlaid.get_mut(&f)
            && o.parts == parts
            && o.epoch == epoch
        {
            o.last_used = now;
            return (o.target.view.clone(), o.target.id);
        }
        let (view, id) = self.memory_texture(mem, f, t, 1, false);
        let Some(c) = self.textures.get(&f).filter(|c| c.target.id == id) else {
            return (view, id);
        };
        let (below, hash) = (c.target.clone(), c.seen.hash);
        let old = self.overlaid.remove(&f);
        if let Some(o) = &old
            && o.parts == parts
            && o.hash == hash
        {
            let same = (o.target.view.clone(), o.target.id);
            let (epoch, last_used) = (epoch, now);
            self.overlaid.extend(old.map(|o| {
                let o = Overlaid {
                    epoch,
                    last_used,
                    ..o
                };
                (f, o)
            }));
            return same;
        }
        // The same places as last time: what is new covers what was there.
        let places = |p: &[Part]| p.iter().map(|p| p.1).collect::<Vec<_>>();
        let covers = old
            .as_ref()
            .is_some_and(|o| o.hash == hash && places(&o.parts) == places(&parts));
        let size = below.tex.size();
        let format = below.tex.format();
        let dst = match old.map(|o| o.target) {
            Some(o) if (o.tex.size(), o.tex.format()) == (size, format) => o,
            old => {
                self.stale_textures.extend(old.map(|o| o.id));
                make_texture(
                    &self.device,
                    size.width,
                    size.height,
                    format,
                    wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::COPY_SRC,
                )
            }
        };
        self.encode_pending_draws();
        if !covers {
            let device = &self.device;
            self.encoder
                .get_or_insert_with(|| device.create_command_encoder(&Default::default()))
                .copy_texture_to_texture(below.tex.as_image_copy(), dst.tex.as_image_copy(), size);
        }
        for &(generation, _) in &parts {
            self.overlay(t, generation, &dst);
        }
        let o = Overlaid {
            target: dst.clone(),
            parts,
            hash,
            epoch,
            last_used: now,
        };
        self.overlaid.insert(f, o);
        (dst.view, dst.id)
    }

    /// Draws the resolve of that `generation` where its bytes lie in the texture `dst` of fetch `t`.
    /// Both are rows of 4 KiB tiles of 32x32 texels, laid out alike inside.
    fn overlay(&mut self, t: &TextureFetch, generation: u64, dst: &Target) {
        let mut kept = self.resolved.values().chain(&self.under);
        let Some(r) = kept.find(|r| r.generation == generation) else {
            return;
        };
        let src = r.target.clone();
        let depth = r.depth.is_some();
        let key = (
            t.format,
            t.swizzle,
            r.format(),
            r.dest[2] & 1 << 24 != 0 && !depth,
            dst.tex.format(),
        );
        let (from, to) = (r.pitch / 32, t.pitch.max(t.width).div_ceil(32));
        let first = (i64::from(r.dest[0]) - i64::from(t.base)).div_euclid(4096) as i32;
        let tiles = (r.h.div_ceil(32) * from) as i32;
        let (y0, y1) = (
            first.max(0) as u32 / to * 32,
            ((first + tiles - 1).max(0) as u32 / to * 32 + 32).min(t.height),
        );
        if y0 >= y1 {
            return;
        }
        let device = &self.device;
        let pipeline = self
            .overlays
            .entry(key)
            .or_insert_with(|| make_overlay_pipeline(device, key))
            .clone();
        // Filled as it is made: a buffer write would wait for the queue.
        let place = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xenos overlay place"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: true,
        });
        if let Ok(mut bytes) = place.slice(..).get_mapped_range_mut() {
            let words = [first as u32, from, to, 0].map(u32::to_le_bytes);
            bytes.copy_from_slice(words.as_flattened());
        }
        place.unmap();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("xenos overlay"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: place.as_entire_binding(),
                },
            ],
        });
        let encoder = self
            .encoder
            .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("xenos overlay"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &dst.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.set_scissor_rect(0, y0, t.width, y1 - y0);
        pass.draw(0..3, 0..1);
    }

    /// Caches for fetch `f` what the resolve kept for `base` holds now, its channels arranged as
    /// the guest memory path would, as a texture of that `hash` and `source`.
    fn blit_resolve(
        &mut self,
        f: [u32; 6],
        t: &TextureFetch,
        base: u32,
        hash: u64,
        source: u64,
    ) -> (wgpu::TextureView, u64) {
        let r = &self.resolved[&base];
        let src = r.target.clone();
        let depth_bytes = (r.depth.is_some() && t.format == 6).then(|| r.format() == 23);
        // A depth resolve has no red and blue to swap.
        let info = r.dest[2] & if r.depth.is_some() { !(1 << 24) } else { !0 };
        // Depth keeps its precision where the device can filter floats, like `texture_view`.
        let format = if src.tex.format() != wgpu::TextureFormat::Rgba8Unorm
            && depth_bytes.is_none()
            && self
                .device
                .features()
                .contains(wgpu::Features::FLOAT32_FILTERABLE)
        {
            wgpu::TextureFormat::Rgba32Float
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let reuse = self.textures.get(&f).map(|c| c.target.clone()).filter(|d| {
            (d.tex.width(), d.tex.height(), d.tex.format()) == (t.width, t.height, format)
                && d.tex
                    .usage()
                    .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
        });
        let usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC;
        let dst =
            reuse.unwrap_or_else(|| make_texture(&self.device, t.width, t.height, format, usage));
        let perm = resolve_swizzle(info, t);
        let integer = t.format == 24 && t.integer;
        self.blit(&src, &dst, perm, t.format == 3, depth_bytes, integer);
        if let Some(old) = self.textures.insert(
            f,
            CachedTexture {
                seen: Watched {
                    hash,
                    ..Watched::default()
                },
                epoch: self.cpu_epoch,
                last_used: self.stats.swaps,
                bytes: 0,
                target: dst.clone(),
                source,
            },
        ) {
            self.cached_tex_bytes = self.cached_tex_bytes.saturating_sub(old.bytes);
            if old.target.id != dst.id {
                self.stale_textures.push(old.target.id);
            }
        }
        (dst.view, dst.id)
    }

    /// Draws `src` into `dst` texel for texel, output channel `i` taken from `perm[i]` (0-3 a
    /// source channel, 4 zero, 5 one). A depth resolve gives depth, stencil, depth, depth, as
    /// `texture::d24_to_rgba32f` does, or with `depth_bytes` the bytes [`write_depth_resolve`]
    /// writes; `alpha1` rounds alpha to the one bit of a 1555 texel, and `integer` gives a k_16's
    /// 0 to 65535.
    fn blit(
        &mut self,
        src: &Target,
        dst: &Target,
        perm: [u8; 4],
        alpha1: bool,
        depth_bytes: Option<bool>,
        integer: bool,
    ) {
        self.encode_pending_draws();
        let device = &self.device;
        let depth = src.tex.format() == wgpu::TextureFormat::Rg32Uint;
        let format = dst.tex.format();
        let pipeline = self
            .blits
            .entry((perm, depth, format, alpha1, depth_bytes, integer))
            .or_insert_with(|| {
                let alpha = if alpha1 { "floor(c.a + 0.5)" } else { "c.a" };
                let pick =
                    |p: u8| ["c.r", "c.g", "c.b", alpha, "0.0", "1.0"][usize::from(p.min(5))];
                let (kind, load) = match depth_bytes {
                    Some(float) => (
                        "u32",
                        if float {
                            "let v = textureLoad(t, vec2<i32>(pos.xy), 0);
    let c = unpack4x8unorm(f24(bitcast<f32>(v.x)) << 8u | v.y);"
                        } else {
                            "let v = textureLoad(t, vec2<i32>(pos.xy), 0);
    let d = clamp(bitcast<f32>(v.x), 0.0, 1.0);
    let c = unpack4x8unorm(u32(round(d * 16777215.0)) << 8u | v.y);"
                        },
                    ),
                    None if depth => (
                        "u32",
                        "let v = textureLoad(t, vec2<i32>(pos.xy), 0);
    let c = vec2<f32>(bitcast<f32>(v.x), f32(v.y) / 255.0).xyxx;",
                    ),
                    None if integer => (
                        "f32",
                        "let c = textureLoad(t, vec2<i32>(pos.xy), 0) * 65535.0;",
                    ),
                    None => ("f32", "let c = textureLoad(t, vec2<i32>(pos.xy), 0);"),
                };
                let wgsl = format!(
                    "@group(0) @binding(0) var t: texture_2d<{kind}>;
{F24_WGSL}
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{
    {load}
    return vec4<f32>({}, {}, {}, {});
}}",
                    pick(perm[0]),
                    pick(perm[1]),
                    pick(perm[2]),
                    pick(perm[3])
                );
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("xenos resolve blit"),
                    source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                });
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("xenos resolve blit"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                })
            })
            .clone();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("xenos resolve blit"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&src.view),
            }],
        });
        let encoder = self
            .encoder
            .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("xenos resolve blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &dst.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Writes the resolves still on the GPU to guest memory: those the bytes of `only` touch, or
    /// all of them.
    fn write_pending_resolves(&mut self, mem: &GuestMemory, only: Option<&TextureFetch>) {
        self.write_pending(
            mem,
            only.map(|t| (t.base, t.base + t.guest_extent().unwrap_or(0) as u32)),
        );
    }

    /// Writes the pending resolves in the byte `range`, and older ones below them, oldest first.
    fn write_pending(&mut self, mem: &GuestMemory, range: Option<(u32, u32)>) {
        let mut pending: Vec<&Resolved> = (self.resolved.values().chain(&self.under))
            .filter(|r| r.pending)
            .collect();
        pending.sort_unstable_by_key(|r| std::cmp::Reverse(r.generation));
        // An older one written after a newer one would cover it.
        let mut due: Vec<&Resolved> = Vec::new();
        for r in pending {
            if range.is_none_or(|range| meet(range, r.range()))
                || due.iter().any(|newer| meet(newer.range(), r.range()))
            {
                due.push(r);
            }
        }
        // A surface the game has reused is dropped: Kinect Sports loads its loading screen's
        // pictures where a menu wall was.
        let due: Vec<(Resolved, bool)> = (due.into_iter().rev())
            .map(|r| (r.clone(), r.mark(mem) == r.mark))
            .collect();
        for (r, live) in &due {
            let generation = r.generation;
            self.under.retain(|r| r.generation != generation);
            self.resolved
                .retain(|_, r| r.generation != generation || *live);
            if let Some(r) = (self.resolved.values_mut()).find(|r| r.generation == generation) {
                r.pending = false;
            }
            if !live {
                continue;
            }
            let written = r.range();
            let (target, w, h, dest, depth) = (r.target.clone(), r.w, r.h, r.dest, r.depth);
            let (bytes, format) = self.read_back_raw(&target, [0, 0, w, h]);
            let mut regs = vec![0u32; crate::REGISTER_FILE_SIZE];
            [
                regs[RB_COPY_DEST_BASE],
                regs[RB_COPY_DEST_PITCH],
                regs[RB_COPY_DEST_INFO],
            ] = dest;
            if let Some(info) = depth {
                regs[RB_DEPTH_INFO] = info;
                write_depth_resolve(mem, &regs, [0, 0, w, h], &depth_samples(&bytes));
            } else if format == wgpu::TextureFormat::Rgba8Unorm {
                write_resolve(mem, &regs, [0, 0, w, h], Texels::Rgba8(&bytes));
            } else {
                let texels = decode_texels(&bytes, format);
                write_resolve(mem, &regs, [0, 0, w, h], Texels::Float(&texels));
            }
            // This write is not the game's: later resolves still on the GPU may cover it.
            for r in self.resolved.values_mut().chain(&mut self.under) {
                let (lo, hi) = r.range();
                if r.pending && r.generation > generation && lo < written.1 && written.0 < hi {
                    r.mark = r.mark(mem);
                }
            }
            *self
                .stats
                .skipped
                .entry("resolve written to memory late")
                .or_default() += 1;
        }
        if !due.is_empty() {
            self.cpu_epoch += 1;
        }
    }

    /// Writes every resolve still on the GPU to guest memory.
    pub fn sync_resolves(&mut self, mem: &GuestMemory) {
        self.write_pending_resolves(mem, None);
    }

    /// Writes the picture a swap is about to show to guest memory if it is still on the GPU and
    /// [`Self::take_frame`] does not give it: that one knows only 8-bit pictures.
    pub fn sync_frontbuffer(&mut self, mem: &GuestMemory, t: &TextureFetch) {
        if (self.resolved.get(&t.base)).is_none_or(|r| r.format() != 6) {
            self.write_pending_resolves(mem, Some(t));
        }
    }

    /// The texels a draw samples through fetch constant `f`, read back.
    #[cfg(test)]
    fn texels(&mut self, mem: &GuestMemory, f: [u32; 6]) -> Option<Vec<u8>> {
        let (_, id) = self.texture_view(mem, f, 1);
        let targets = (self.textures.get(&f).map(|c| &c.target))
            .into_iter()
            .chain(self.overlaid.get(&f).map(|o| &o.target));
        let target = targets.into_iter().find(|t| t.id == id)?.clone();
        let (w, h) = (target.tex.width(), target.tex.height());
        Some(self.read_back_raw(&target, [0, 0, w, h]).0)
    }

    /// The sampler of a fetch constant, with the filters the shader asks for in place of its own.
    fn sampler(&mut self, regs: &[u32], s: &SamplerUse) -> (wgpu::Sampler, u32) {
        let mut f: [u32; 6] =
            std::array::from_fn(|i| regs[FETCH_CONSTS + 6 * s.fetch_const as usize + i]);
        for part in [3, 3 << 2, 3 << 4, 7 << 6] {
            if s.filter & part != part {
                f[3] = f[3] & !(part << 19) | (s.filter & part) << 19;
            }
        }
        // Clamp x/y/z, mag/min filter, border color (fetch dword 5 bits 0-1), mip filter,
        // and anisotropic filter (fetch dword 3 bits 25-27).
        let key = ((f[0] >> 10) & 0x1FF)
            | ((f[3] >> 19) & 0xF) << 9
            | (f[5] & 3) << 13
            | ((f[3] >> 23) & 3) << 15
            | ((f[3] >> 25) & 7) << 17;
        let device = &self.device;
        let border = device
            .features()
            .contains(wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER);
        let smp = self
            .samplers
            .entry(key)
            .or_insert_with(|| {
                // shortcut: the mirror-once and halfway modes clamp to the edge; add them if a
                // texture shows wrong.
                let address = |m: u32| match m & 7 {
                    0 => wgpu::AddressMode::Repeat,
                    1 => wgpu::AddressMode::MirrorRepeat,
                    6 if border => wgpu::AddressMode::ClampToBorder,
                    _ => wgpu::AddressMode::ClampToEdge,
                };
                // shortcut: the two YCbCr blacks read as transparent black.
                let border_color = if (key >> 13) & 3 == 1 {
                    wgpu::SamplerBorderColor::OpaqueWhite
                } else {
                    wgpu::SamplerBorderColor::TransparentBlack
                };
                let filter = |m: u32| {
                    if m & 3 == 0 {
                        wgpu::FilterMode::Nearest
                    } else {
                        wgpu::FilterMode::Linear
                    }
                };
                let mag_filter = filter(key >> 9);
                let min_filter = filter(key >> 11);
                // Point (0) or linear (1) between the levels a texture has.
                let mipmap_filter = if (key >> 15) & 3 == 1 {
                    wgpu::MipmapFilterMode::Linear
                } else {
                    wgpu::MipmapFilterMode::Nearest
                };
                // The fetch constant's anisotropy (disabled, max 1:1 ... 16:1); WebGPU takes one
                // above 1 only when all three filters are linear.
                let aniso = match (key >> 17) & 7 {
                    2 => 2,
                    3 => 4,
                    4 => 8,
                    5 => 16,
                    _ => 1,
                };
                let anisotropy_clamp = if mag_filter == wgpu::FilterMode::Linear
                    && min_filter == wgpu::FilterMode::Linear
                    && mipmap_filter == wgpu::MipmapFilterMode::Linear
                {
                    aniso
                } else {
                    1
                };
                device.create_sampler(&wgpu::SamplerDescriptor {
                    label: Some("xenos sampler"),
                    address_mode_u: address(key),
                    address_mode_v: address(key >> 3),
                    address_mode_w: address(key >> 6),
                    mag_filter,
                    min_filter,
                    mipmap_filter,
                    // Base map (2): the largest level only, still with the filter for smaller.
                    lod_max_clamp: if (key >> 15) & 3 == 2 { 0.25 } else { 32.0 },
                    anisotropy_clamp,
                    border_color: Some(border_color),
                    ..Default::default()
                })
            })
            .clone();
        (smp, key)
    }

    /// `RB_MODECONTROL` copy: the render target rectangle to guest memory, then the clears.
    fn resolve(&mut self, regs: &[u32], mem: &GuestMemory) {
        let start = Instant::now();
        self.resolve_inner(regs, mem);
        *self.stats.time.entry("resolve").or_default() += start.elapsed();
    }

    fn resolve_inner(&mut self, regs: &[u32], mem: &GuestMemory) {
        let (f0, f1) = (regs[FETCH_CONSTS], regs[FETCH_CONSTS + 1]);
        let verts = (f0 & 3 == 3 && (f1 >> 2) & 0xFF_FFFF == 6).then(|| {
            let mut b = mem.read_bytes(mem.physical_to_virtual(f0 & 0x1FFF_FFFC), 24);
            texture::swap_endian(&mut b, f1 & 3);
            std::array::from_fn(|i| {
                f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
            })
        });
        let rect = resolve_rect(regs, verts);
        if rect[2] <= rect[0] || rect[3] <= rect[1] {
            return self.skip("empty resolve");
        }
        let (sx, sy) = msaa_scale(regs);
        // The rectangle in host samples.
        let hr = [rect[0] * sx, rect[1] * sy, rect[2] * sx, rect[3] * sy];
        if hr[3] > RT_HEIGHT {
            return self.skip("resolve below the render target");
        }
        let width = (regs[RB_SURFACE_INFO] & 0x3FFF) * sx;
        let cc = regs[RB_COPY_CONTROL];
        let src = (cc & 7) as usize;
        let color = (src < 4).then(|| {
            let info = regs[RB_COLOR_INFO[src]];
            self.target(info & 0xFFF, width, (info >> 16) & 0xF)
        });
        if dump_frame() == Some(self.stats.swaps)
            && let Some(target) = &color
        {
            let name = format!(
                "draw_{:05}_resolve{}_to_{:08X}",
                self.stats.draws, self.stats.resolves, regs[RB_COPY_DEST_BASE]
            );
            self.snapshot(name, target, hr[2], hr[3]);
        }
        let formats: &[u32] = match &color {
            _ if (cc >> 20) & 3 > 1 || self.readback_resolves => &[],
            Some(_) if self.is_one_off(regs, rect) => &[],
            None if src == 4 && sx * sy == 1 => &[6, 22, 23],
            None => &[],
            Some(target) => match (
                target.tex.format() == wgpu::TextureFormat::Rgba8Unorm,
                (self.device.features()).contains(wgpu::Features::FLOAT32_FILTERABLE),
            ) {
                (true, true) => &[2, 3, 6, 7, 24, 26, 36],
                (true, false) => &[2, 3, 6],
                (false, true) => &[7, 24, 26, 36],
                (false, false) => &[],
            },
        };
        let depth_info = color.is_none().then_some(regs[RB_DEPTH_INFO]);
        let place = self.keeps_on_gpu(mem, regs, formats, rect, depth_info);
        match (&color, place) {
            (Some(target), Some(place)) => {
                self.resolve_on_gpu(mem, regs, target, rect, (sx, sy), place);
            }
            (Some(target), None) if (cc >> 20) & 3 <= 1 => {
                self.make_way(mem, regs, rect);
                let (bytes, format) = self.read_back_raw(target, hr);
                let write = Instant::now();
                let ok = if format == wgpu::TextureFormat::Rgba8Unorm && sx * sy == 1 {
                    let ok = write_resolve(mem, regs, rect, Texels::Rgba8(&bytes));
                    if rect[0] == 0 && rect[1] == 0 {
                        let mut rgba = bytes;
                        rgba.as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .for_each(|p| p[3] = 255);
                        self.last_frame = Some((regs[RB_COPY_DEST_BASE], rect[2], rect[3], rgba));
                    }
                    ok
                } else {
                    let texels = downsample(&decode_texels(&bytes, format), hr[2] - hr[0], sx, sy);
                    write_resolve(mem, regs, rect, Texels::Float(&texels))
                };
                *self.stats.time.entry("resolve write").or_default() += write.elapsed();
                if !ok {
                    self.skip("resolve format");
                }
                self.cpu_epoch += 1;
            }
            (Some(_), None) => {}
            (None, Some(place)) => {
                let depth = self.depth(regs[RB_DEPTH_INFO] & 0xFFF, width);
                let reuse = self.resolved_target(regs, rect, wgpu::TextureFormat::Rg32Uint, place);
                let copy = self.extract_depth(&depth, rect, reuse);
                self.keep_resolve(mem, regs, copy, rect, depth_info, place);
            }
            (None, None) if src == 4 && (cc >> 20) & 3 <= 1 => {
                self.make_way(mem, regs, rect);
                let depth = self.depth(regs[RB_DEPTH_INFO] & 0xFFF, width);
                let raw = self.read_back_depth(&depth, hr);
                let write = Instant::now();
                let samples = downsample_depth(&raw, hr[2] - hr[0], sx, sy, (cc >> 4) & 7);
                let ok = write_depth_resolve(mem, regs, rect, &samples);
                *self.stats.time.entry("resolve write").or_default() += write.elapsed();
                if !ok {
                    self.skip("depth resolve format");
                }
                self.cpu_epoch += 1;
            }
            (None, None) if src == 4 => {}
            (None, None) => self.skip("resolve source"),
        }
        if cc & 1 << 8 != 0
            && let Some(target) = &color
        {
            let (w, h) = (hr[2] - hr[0], hr[3] - hr[1]);
            let bpp = target.tex.format().block_copy_size(None).unwrap_or(4);
            let value = if bpp == 4 { regs[RB_COLOR_CLEAR] } else { 0 };
            let row = (w * bpp).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let fill = self.filled(value, u64::from(row * h));
            self.encode_pending_draws();
            let device = &self.device;
            let encoder = self
                .encoder
                .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &fill,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &target.tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: hr[0],
                        y: hr[1],
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            self.passes += 1;
        }
        if cc & 1 << 9 != 0 {
            self.encode_pending_draws();
            // shortcut: clears the whole depth surface, not only the resolve rectangle.
            let depth = self.depth(regs[RB_DEPTH_INFO] & 0xFFF, width);
            let clear = regs[RB_DEPTH_CLEAR];
            let device = &self.device;
            let encoder = self
                .encoder
                .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("xenos depth clear"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth.view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear((clear >> 8) as f32 / 16_777_215.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear & 0xFF),
                        store: wgpu::StoreOp::Store,
                    }),
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
        }
        self.stats.resolves += 1;
    }

    /// Where on the GPU a resolve to one of `formats` can stay (ADR-018): it is a whole texture, or
    /// a part of one kept there.
    fn keeps_on_gpu(
        &self,
        mem: &GuestMemory,
        regs: &[u32],
        formats: &[u32],
        rect: [u32; 4],
        depth: Option<u32>,
    ) -> Option<Place> {
        let info = regs[RB_COPY_DEST_INFO];
        let exp_bias = ((info >> 16) as i32) << 26 >> 26;
        if !formats.contains(&((info >> 7) & 0x3F))
            || exp_bias != 0 && wide_format((info >> 7) & 0x3F).is_none()
            || info & 7 > 3
        {
            None
        } else if self.is_whole(regs, rect) {
            Some(Place::Own)
        } else {
            self.kept_around(mem, regs, rect, depth)
        }
    }

    /// Whether an 8888 resolve is the first in [`ONE_OFF_SWAPS`] to its destination.
    fn is_one_off(&mut self, regs: &[u32], rect: [u32; 4]) -> bool {
        if (regs[RB_COPY_DEST_INFO] >> 7) & 0x3F != 6 {
            return false;
        }
        let now = self.stats.swaps;
        self.resolved_at
            .retain(|_, at| now.saturating_sub(*at) <= ONE_OFF_SWAPS);
        let last = self.resolved_at.insert(resolve_dest(regs, rect), now);
        last.is_none() && self.write_one_offs
    }

    /// Whether a resolve is a texture of its own, as far as one can tell.
    fn is_whole(&self, regs: &[u32], rect: [u32; 4]) -> bool {
        let base = resolve_dest(regs, rect);
        // Away from the render target's origin it may be a part of a texture already kept.
        let part_of_another = |r: &Resolved| r.range().0 < base && base < r.range().1;
        rect[0].is_multiple_of(32)
            && rect[1].is_multiple_of(32)
            && base & 0xFFF == 0
            && rect[2] - rect[0] <= (regs[RB_COPY_DEST_PITCH] & 0x3FFF).next_multiple_of(32)
            && ((rect[0], rect[1]) == (0, 0) || !self.resolved.values().any(part_of_another))
    }

    /// The kept resolve that a resolve writes a part of, if the two have the same layout and
    /// nothing has been written there in between.
    fn kept_around(
        &self,
        mem: &GuestMemory,
        regs: &[u32],
        rect: [u32; 4],
        depth: Option<u32>,
    ) -> Option<Place> {
        let (base, info) = (resolve_dest(regs, rect), kept_info(regs));
        let pitch = (regs[RB_COPY_DEST_PITCH] & 0x3FFF).next_multiple_of(32);
        let (w, h) = (rect[2] - rect[0], rect[3] - rect[1]);
        if dest_bpp_log2((info >> 7) & 0x3F) != Some(2) {
            return None;
        }
        // The depth's own format, or nothing for a colour.
        let kind = |depth: Option<u32>| depth.map(|info| (info >> 16) & 3);
        let place = |r: &Resolved| {
            let offset = base.checked_sub(r.dest[0])?;
            if !r.pending
                || !offset.is_multiple_of(4096)
                || (r.pitch, r.dest[2], kind(r.depth)) != (pitch, info, kind(depth))
            {
                return None;
            }
            let (tile, across) = (offset / 4096, pitch / 32);
            let x = tile % across * 32 + rect[0] % 32;
            let y = tile / across * 32 + rect[1] % 32;
            (x + w <= r.w && y + h <= r.h).then_some((x, y))
        };
        let (r, at) = (self.resolved.values())
            .filter_map(|r| Some((r, place(r)?)))
            .max_by_key(|(r, _)| r.generation)?;
        let newer = |o: &Resolved| {
            o.generation > r.generation && meet(o.range(), r.range()) && share(o.shape(), r.shape())
        };
        let in_between = self.resolved.values().chain(&self.under).any(newer);
        (!in_between && r.mark(mem) == r.mark).then_some(Place::Part(r.dest[0], at))
    }

    /// The texture already kept for this resolve's destination, if it fits again.
    fn resolved_target(
        &self,
        regs: &[u32],
        rect: [u32; 4],
        format: wgpu::TextureFormat,
        place: Place,
    ) -> Option<Target> {
        self.resolved
            .get(&resolve_dest(regs, rect))
            .filter(|_| matches!(place, Place::Own))
            .filter(|r| {
                let size = (rect[2] - rect[0], rect[3] - rect[1]);
                let pitch = (regs[RB_COPY_DEST_PITCH] & 0x3FFF).next_multiple_of(32);
                let bytes = dest_bpp_log2((regs[RB_COPY_DEST_INFO] >> 7) & 0x3F);
                // Otherwise it may stay below the new one.
                let covered = r.pitch == pitch && dest_bpp_log2(r.format()) == bytes;
                covered && ((r.w, r.h), r.target.tex.format()) == (size, format)
            })
            .map(|r| r.target.clone())
    }

    /// Before a resolve is written to guest memory at once: what it leaves of older ones there
    /// goes first, and their textures no longer hold what memory does.
    fn make_way(&mut self, mem: &GuestMemory, regs: &[u32], rect: [u32; 4]) {
        let base = resolve_dest(regs, rect);
        let bytes = dest_bpp_log2((regs[RB_COPY_DEST_INFO] >> 7) & 0x3F);
        let pitch = (regs[RB_COPY_DEST_PITCH] & 0x3FFF).next_multiple_of(32);
        let (w, h) = (rect[2] - rect[0], rect[3] - rect[1]);
        let new: Shape = (bytes, [base, pitch, w, h]);
        // `base` is where the tile begins, which the rectangle's corner may be inside of.
        let (left, above) = (rect[0] % 32, rect[1] % 32);
        let covers = |r: &Resolved| (left, above) == (0, 0) && covers(new, r.shape());
        let size = (pitch * (above + h).next_multiple_of(32)) << bytes.unwrap_or(2);
        let written = (base, base + size.next_multiple_of(4096));
        let mut older = self.resolved.values().chain(&self.under);
        if older.any(|r| r.pending && meet(r.range(), written) && !covers(r)) {
            self.write_pending(mem, Some(written));
        }
        self.under.retain(|r| !meet(r.range(), written));
        self.resolved.retain(|_, r| !meet(r.range(), written));
    }

    /// Records `target` as what the resolve's destination holds, or as a part of what it holds.
    fn keep_resolve(
        &mut self,
        mem: &GuestMemory,
        regs: &[u32],
        target: Target,
        rect: [u32; 4],
        depth: Option<u32>,
        place: Place,
    ) {
        self.resolve_gen += 1;
        if let Place::Part(base, (x, y)) = place
            && let Some(kept) = self.resolved.get_mut(&base)
        {
            let device = &self.device;
            let encoder = self
                .encoder
                .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
            let mut to = kept.target.tex.as_image_copy();
            (to.origin.x, to.origin.y) = (x, y);
            encoder.copy_texture_to_texture(target.tex.as_image_copy(), to, target.tex.size());
            kept.generation = self.resolve_gen;
            return;
        }
        let base = resolve_dest(regs, rect);
        let info = kept_info(regs);
        let mut r = Resolved {
            target,
            depth,
            w: rect[2] - rect[0],
            h: rect[3] - rect[1],
            pitch: (regs[RB_COPY_DEST_PITCH] & 0x3FFF).next_multiple_of(32),
            dest: [base, regs[RB_COPY_DEST_PITCH], info],
            generation: self.resolve_gen,
            pending: true,
            mark: 0,
        };
        self.under.retain(|o| !covers(r.shape(), o.shape()));
        if let Some(older) = self.resolved.remove(&base)
            && older.pending
            && !covers(r.shape(), older.shape())
        {
            self.under.push(older);
            if self.under.len() > MAX_UNDER {
                self.write_pending(mem, Some(self.under[0].range()));
            }
        }
        r.mark = r.mark(mem);
        self.resolved.insert(base, r);
    }

    /// Copies the resolve rectangle into the texture kept for its destination (ADR-018), the
    /// `samples` across and down of each pixel averaged as [`downsample`] does.
    fn resolve_on_gpu(
        &mut self,
        mem: &GuestMemory,
        regs: &[u32],
        target: &Target,
        rect: [u32; 4],
        samples: (u32, u32),
        place: Place,
    ) {
        self.encode_pending_draws();
        let (w, h) = (rect[2] - rect[0], rect[3] - rect[1]);
        let info = regs[RB_COPY_DEST_INFO];
        let guest = (info >> 7) & 0x3F;
        let wide = wide_format(guest);
        let format = wide.unwrap_or(wgpu::TextureFormat::Rgba8Unorm);
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        let copy = self
            .resolved_target(regs, rect, format, place)
            .unwrap_or_else(|| make_texture(&self.device, w, h, format, usage));
        if samples != (1, 1) || wide.is_some() {
            let exp_bias = ((info >> 16) as i32) << 26 >> 26;
            let to = wide.map(|_| {
                let swap = info & 1 << 24 != 0;
                (guest, exp_bias, swap, whole_numbers(info))
            });
            self.convert(
                target,
                &copy,
                (rect[0], rect[1]),
                (samples.0, samples.1, to),
            );
            return self.keep_resolve(mem, regs, copy, rect, None, place);
        }
        let device = &self.device;
        let encoder = self
            .encoder
            .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
        let mut from = target.tex.as_image_copy();
        (from.origin.x, from.origin.y) = (rect[0], rect[1]);
        encoder.copy_texture_to_texture(
            from,
            copy.tex.as_image_copy(),
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.keep_resolve(mem, regs, copy, rect, None, place);
    }

    /// Fills `dst` with the pixels of `src` from `origin` on, each the average of its samples,
    /// and those of a wide format rounded to its bits as [`encode_pixel`] does.
    fn convert(&mut self, src: &Target, dst: &Target, origin: (u32, u32), key: ConvertKey) {
        let device = &self.device;
        let (sx, sy, to) = key;
        let pipeline = self
            .convert_pipelines
            .entry(key)
            .or_insert_with(|| {
                let pack = to.map_or(String::new(), |(format, exp_bias, swap, whole)| {
                    let c = if swap { "c.bgra" } else { "c" };
                    let one = if whole { 65535.0 } else { 1.0 };
                    let c = format!("({c} * {:?} / {one:?})", 2f32.powi(exp_bias));
                    // A k_32_FLOAT is neither rounded nor kept from 0 to 1. Like k_16 it is one
                    // channel, which a fetch gives in all four.
                    if format == 36 {
                        return format!("c = {c}.rrrr;");
                    }
                    let c = format!("clamp({c}, vec4<f32>(), vec4<f32>(1.0))");
                    let max = if format == 7 {
                        "vec4<f32>(1023.0, 1023.0, 1023.0, 3.0)"
                    } else {
                        "vec4<f32>(65535.0)"
                    };
                    let pick = if format == 24 { ".rrrr" } else { "" };
                    format!("c = (floor({c} * {max} + 0.5) / {max}){pick};")
                });
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("xenos resolve convert"),
                    source: wgpu::ShaderSource::Wgsl(
                        format!(
                            "@group(0) @binding(0) var t: texture_2d<f32>;
struct Out {{ @builtin(position) pos: vec4<f32>, @location(0) @interpolate(flat) origin: u32 }}
// The rectangle's corner comes as the instance: a buffer write would wait for the queue.
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) origin: u32) -> Out {{
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return Out(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0), origin);
}}
@fragment fn fs(v: Out) -> @location(0) vec4<f32> {{
    let origin = vec2<u32>(v.origin & 0xFFFFu, v.origin >> 16u);
    let first = (origin + vec2<u32>(v.pos.xy)) * vec2<u32>({sx}u, {sy}u);
    var c = vec4<f32>();
    for (var y = 0u; y < {sy}u; y++) {{
        for (var x = 0u; x < {sx}u; x++) {{
            c += textureLoad(t, first + vec2<u32>(x, y), 0);
        }}
    }}
    c /= {}.0;
    {pack}
    return c;
}}",
                            sx * sy
                        )
                        .into(),
                    ),
                });
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("xenos resolve convert"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs"),
                        targets: &[Some(dst.tex.format().into())],
                        compilation_options: Default::default(),
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                })
            })
            .clone();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("xenos resolve convert"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&src.view),
            }],
        });
        let encoder = self
            .encoder
            .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("xenos resolve convert"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &dst.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        let origin = origin.0 | origin.1 << 16;
        pass.draw(0..3, origin..origin + 1);
    }

    /// Reads `(depth_f32, stencil_u8)` of a depth surface back.
    fn read_back_depth(&mut self, depth: &Target, r: [u32; 4]) -> Vec<(f32, u8)> {
        let extract = self.extract_depth(depth, r, None);
        let (bytes, _) = self.read_back_raw(&extract, [0, 0, r[2] - r[0], r[3] - r[1]]);
        depth_samples(&bytes)
    }

    /// Extracts `(depth_f32, stencil_u8)` from `Depth24PlusStencil8` into an `Rg32Uint` texture
    /// (WebGPU forbids direct `DepthOnly` buffer copies from `Depth24PlusStencil8`), `into` when
    /// given.
    fn extract_depth(&mut self, depth: &Target, r: [u32; 4], into: Option<Target>) -> Target {
        self.encode_pending_draws();
        let (w, h) = (r[2] - r[0], r[3] - r[1]);
        let device = &self.device;
        let pipeline = self
            .depth_extract_pipeline
            .get_or_insert_with(|| {
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("xenos depth extract"),
                    source: wgpu::ShaderSource::Wgsl(DEPTH_EXTRACT_WGSL.into()),
                });
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("xenos depth extract"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rg32Uint,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                })
            })
            .clone();
        let depth_view = depth.tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("xenos depth aspect"),
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        });
        let stencil_view = depth.tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("xenos stencil aspect"),
            aspect: wgpu::TextureAspect::StencilOnly,
            ..Default::default()
        });
        let rect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xenos depth rect"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let origin_bytes: [u8; 16] = [
            (r[0] as i32).to_le_bytes(),
            (r[1] as i32).to_le_bytes(),
            [0; 4],
            [0; 4],
        ]
        .concat()
        .try_into()
        .unwrap();
        self.queue.write_buffer(&rect_buf, 0, &origin_bytes);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("xenos depth extract"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&stencil_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: rect_buf.as_entire_binding(),
                },
            ],
        });
        let extract = into.unwrap_or_else(|| {
            make_texture(
                device,
                w,
                h,
                wgpu::TextureFormat::Rg32Uint,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
            )
        });
        let encoder = self
            .encoder
            .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("xenos depth extract"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &extract.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        extract
    }

    /// Waits for the GPU and reads a render target rectangle as linear RGBA floats.
    fn read_back(&mut self, target: &Target, r: [u32; 4]) -> Vec<[f32; 4]> {
        let (bytes, format) = self.read_back_raw(target, r);
        decode_texels(&bytes, format)
    }

    /// Waits for the GPU and reads a render target rectangle: tightly packed texels and their format.
    fn read_back_raw(&mut self, target: &Target, r: [u32; 4]) -> (Vec<u8>, wgpu::TextureFormat) {
        self.encode_pending_draws();
        let (w, h) = (r[2] - r[0], r[3] - r[1]);
        let format = target.tex.format();
        let bpp = format.block_copy_size(None).unwrap_or(4);
        let row = (w * bpp).next_multiple_of(256);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xenos resolve"),
            size: u64::from(row * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let device = &self.device;
        let encoder = self
            .encoder
            .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: r[0],
                    y: r[1],
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.submit_encoder();
        self.sender.wait();
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let wait = Instant::now();
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        *self.stats.time.entry("gpu wait").or_default() += wait.elapsed();
        let mut out = Vec::with_capacity((w * h * bpp) as usize);
        if let Ok(Ok(())) = rx.recv()
            && let Ok(mapped) = slice.get_mapped_range()
        {
            for y in 0..h {
                out.extend_from_slice(&mapped[(y * row) as usize..][..(w * bpp) as usize]);
            }
        }
        buf.unmap();
        out.resize((w * h * bpp) as usize, 0);
        (out, format)
    }
}

/// Draws a resolve over a texture of the same guest memory: takes the four bytes the resolve would
/// have written there, as the texture reads them.
fn make_overlay_pipeline(
    device: &wgpu::Device,
    (to, swizzle, from, swap, format): OverlayKey,
) -> wgpu::RenderPipeline {
    let (kind, word) = match from {
        22 => (
            "u32",
            "u32(round(clamp(bitcast<f32>(c.x), 0.0, 1.0) * 16777215.0)) << 8u | c.y",
        ),
        23 => ("u32", "f24(bitcast<f32>(c.x)) << 8u | c.y"),
        _ if swap => ("f32", "pack4x8unorm(c.bgra)"),
        _ => ("f32", "pack4x8unorm(c)"),
    };
    let texel = match to {
        22 => "vec2<f32>(f32(w >> 8u) / 16777215.0, f32(w & 255u) / 255.0).xyxx",
        23 => "vec2<f32>(f32_of(w >> 8u), f32(w & 255u) / 255.0).xyxx",
        _ => "unpack4x8unorm(w)",
    };
    let pick = std::array::from_fn::<_, 4, _>(|i| match (swizzle >> (3 * i)) & 7 {
        s @ 0..=3 => ["o.x", "o.y", "o.z", "o.w"][s as usize],
        4 => "0.0",
        5 => "1.0",
        _ => ["o.x", "o.y", "o.z", "o.w"][i],
    })
    .join(", ");
    let wgsl = format!(
        "{F24_WGSL}
// texture::f24_to_f32
fn f32_of(v: u32) -> f32 {{
    let m = v & 0xFFFFFu;
    if v >> 20u == 0u {{ return f32(m) / 17179869184.0; }}
    return bitcast<f32>(((v >> 20u) + 112u) << 23u | m << 3u);
}}
@group(0) @binding(0) var t: texture_2d<{kind}>;
// x: the texture's tile where the resolve begins, y: tiles in a row of the resolve, z: of the texture.
@group(0) @binding(1) var<uniform> place: vec4<u32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{
    let p = vec2<u32>(pos.xy);
    let n = i32(p.y / 32u * place.z + p.x / 32u) - bitcast<i32>(place.x);
    if n < 0 {{ discard; }}
    let at = vec2<u32>(u32(n) % place.y, u32(n) / place.y) * 32u + p % 32u;
    if any(at >= textureDimensions(t)) {{ discard; }}
    let c = textureLoad(t, at, 0);
    let w = {word};
    let o = {texel};
    return vec4<f32>({pick});
}}"
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("xenos overlay"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("xenos overlay"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            targets: &[Some(format.into())],
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// The guest address of the resolve rectangle's own corner: D3D moves `RB_COPY_DEST_BASE` back by
/// the rectangle's place on the render target.
fn resolve_dest(regs: &[u32], rect: [u32; 4]) -> u32 {
    let pitch = (regs[RB_COPY_DEST_PITCH] & 0x3FFF).next_multiple_of(32);
    let bpp_log2 = dest_bpp_log2((regs[RB_COPY_DEST_INFO] >> 7) & 0x3F).unwrap_or(2);
    regs[RB_COPY_DEST_BASE].wrapping_add(texture::tiled_2d(
        rect[0] & !31,
        rect[1] & !31,
        pitch,
        bpp_log2,
    ))
}

/// Whether a resolve with this `RB_COPY_DEST_INFO` takes the render target's numbers as they are
/// (unsigned integers) and not as fractions of the highest one.
// shortcut: 16-bit formats only; add the others once a game resolves whole numbers to one.
fn whole_numbers(info: u32) -> bool {
    (info >> 13) & 7 == 2 && matches!((info >> 7) & 0x3F, 24..=26)
}

/// `RB_COPY_DEST_INFO` as [`Resolved::dest`] has it.
fn kept_info(regs: &[u32]) -> u32 {
    let info = regs[RB_COPY_DEST_INFO];
    if wide_format((info >> 7) & 0x3F).is_some() {
        // `convert` has swapped red and blue, applied the exponent bias and made whole numbers
        // fractions.
        info & !(1 << 24 | 0x3F << 16 | 7 << 13)
    } else {
        info
    }
}

/// The `(depth, stencil)` texels of an `Rg32Uint` depth extraction.
fn depth_samples(bytes: &[u8]) -> Vec<(f32, u8)> {
    let texels = bytes.as_chunks::<8>().0;
    texels
        .iter()
        .map(|c| (f32::from_le_bytes([c[0], c[1], c[2], c[3]]), c[4]))
        .collect()
}

/// Where each channel of a fetch `t` of an 8888 resolve with `RB_COPY_DEST_INFO` `info` comes from:
/// render target channel 0-3, 4 for zero or 5 for one. Runs the guest memory path (`order_8888`,
/// then `to_rgba8`) on one probe texel.
///
/// Other formats keep their channels where they are, so there the fetch's swizzle is enough.
fn resolve_swizzle(info: u32, t: &TextureFetch) -> [u8; 4] {
    if t.format != 6 {
        let swap = (info >> 24) & 1 != 0;
        let from = if t.format == 2 {
            // One byte, the first channel, which a fetch gives in all four.
            [if swap { 2 } else { 0 }; 4]
        } else if swap && t.format == 3 {
            [2, 1, 0, 3]
        } else {
            [0, 1, 2, 3]
        };
        return std::array::from_fn(|i| match (t.swizzle >> (3 * i)) & 7 {
            s @ 0..=3 => from[s as usize],
            s @ 4..=5 => s as u8,
            _ => from[i],
        });
    }
    let probe = [1u8, 2, 3, 4];
    let guest = order_8888((info >> 24) & 1 != 0, info & 7).map(|k| probe[k]);
    let one = TextureFetch {
        width: 1,
        height: 1,
        packed_mips: false,
        ..*t
    };
    texture::to_rgba8(&guest, &one)
        .and_then(|v| <[u8; 4]>::try_from(v).ok())
        .map_or([0, 1, 2, 3], |v| {
            v.map(|c| match c {
                0 => 4,
                255 => 5,
                c => c - 1,
            })
        })
}

/// Averages each `sx` x `sy` block of samples (rows of `w` samples) into one pixel.
fn downsample(samples: &[[f32; 4]], w: u32, sx: u32, sy: u32) -> Vec<[f32; 4]> {
    if sx * sy == 1 {
        return samples.to_vec();
    }
    let (w, sx, sy) = (w as usize, sx as usize, sy as usize);
    let h = samples.len() / w;
    let n = (sx * sy) as f32;
    let mut out = Vec::with_capacity(samples.len() / (sx * sy));
    for y in (0..h).step_by(sy) {
        for x in (0..w).step_by(sx) {
            let mut c = [0.0; 4];
            for s in (0..sy).flat_map(|j| (0..sx).map(move |i| samples[(y + j) * w + x + i])) {
                (0..4).for_each(|k| c[k] += s[k] / n);
            }
            out.push(c);
        }
    }
    out
}

/// The host format of the render target `RB_COLOR_INFO` describes, for drawing to it.
fn target_format(device: &wgpu::Device, color_info: u32) -> wgpu::TextureFormat {
    match (color_info >> 16) & 0xF {
        // k_8_8_8_8_GAMMA: the same bytes, blended as light.
        1 => wgpu::TextureFormat::Rgba8UnormSrgb,
        format => host_format(device, format),
    }
}

/// Compiles a pipeline; `None`, and a line about it, when the device rejects it.
fn make_pipeline(
    device: &wgpu::Device,
    key: PipelineKey,
    vs: &wgpu::ShaderModule,
    ps: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
) -> Option<wgpu::RenderPipeline> {
    let dc = key.depth_control;
    let z = dc & 2 != 0;
    let targets: Vec<_> = std::iter::once((key.color, key.blend, key.mask))
        .chain(key.second)
        .map(|(format, blend, mask)| {
            Some(wgpu::ColorTargetState {
                format,
                blend: blend_state(blend),
                write_mask: wgpu::ColorWrites::from_bits_truncate(mask),
            })
        })
        .collect();
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("xenos pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: vs,
            entry_point: Some("main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: ps,
            entry_point: Some("main"),
            targets: &targets,
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: if key.faces & 4 != 0 {
                wgpu::FrontFace::Cw
            } else {
                wgpu::FrontFace::Ccw
            },
            cull_mode: match key.faces & 3 {
                1 => Some(wgpu::Face::Front),
                2 => Some(wgpu::Face::Back),
                _ => None,
            },
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(z && dc & 4 != 0),
            depth_compare: Some(if z {
                compare_function(dc >> 4)
            } else {
                wgpu::CompareFunction::Always
            }),
            stencil: stencil_state(dc, key.stencil_mask),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    match pollster::block_on(scope.pop()) {
        None => Some(pipeline),
        Some(e) => {
            eprintln!(
                "[xenos] pipeline {:016x}/{:016x} rejected: {e}",
                key.vs, key.ps
            );
            None
        }
    }
}

/// Translates Xenos microcode and has the device check it; `None` when either fails.
fn make_shader(
    device: &wgpu::Device,
    stage: ShaderStage,
    hash: u64,
    dwords: &[u32],
    flat: u32,
) -> Option<CompiledShader> {
    let t = std::panic::catch_unwind(|| translate::translate_flat(stage, dwords, flat)).ok()?;
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("xenos shader"),
        source: wgpu::ShaderSource::Wgsl(t.wgsl.as_str().into()),
    });
    match pollster::block_on(scope.pop()) {
        None => Some((module, Arc::new(t))),
        Some(e) => {
            eprintln!("[xenos] {stage:?} shader {hash:016x} rejected: {e}");
            None
        }
    }
}

/// EDRAM color formats (`RB_COLOR_INFO` bits 16-19) on the host.
fn host_format(device: &wgpu::Device, format: u32) -> wgpu::TextureFormat {
    match format {
        0 | 1 => wgpu::TextureFormat::Rgba8Unorm,
        2 | 10 => wgpu::TextureFormat::Rgb10a2Unorm,
        // k_32_FLOAT: Kinect Party keeps 16-bit whole numbers in it, more than a half float holds.
        14 if (device.features()).contains(wgpu::Features::FLOAT32_BLENDABLE) => {
            wgpu::TextureFormat::Rgba32Float
        }
        _ => wgpu::TextureFormat::Rgba16Float,
    }
}

fn make_texture(
    device: &wgpu::Device,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> Target {
    make_texture_dim(
        device,
        [w, h, 1, 1],
        wgpu::TextureViewDimension::D2,
        format,
        usage,
    )
}

/// A texture of `[width, height, layers, mip levels]`.
fn make_texture_dim(
    device: &wgpu::Device,
    [w, h, layers, levels]: [u32; 4],
    view_dim: wgpu::TextureViewDimension,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> Target {
    let dimension = match view_dim {
        wgpu::TextureViewDimension::D3 => wgpu::TextureDimension::D3,
        _ => wgpu::TextureDimension::D2,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("xenos texture"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: layers,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension,
        format,
        usage,
        view_formats: match format {
            wgpu::TextureFormat::Rgba8Unorm => &[wgpu::TextureFormat::Rgba8UnormSrgb],
            _ => &[],
        },
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: if view_dim == wgpu::TextureViewDimension::D2 {
            None
        } else {
            Some(view_dim)
        },
        ..Default::default()
    });
    Target {
        id: alloc_tex_id(),
        tex,
        view,
    }
}

fn placeholder(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    dim: wgpu::TextureViewDimension,
) -> wgpu::TextureView {
    let (layers, dimension) = match dim {
        wgpu::TextureViewDimension::D3 => (1, wgpu::TextureDimension::D3),
        wgpu::TextureViewDimension::Cube => (6, wgpu::TextureDimension::D2),
        _ => (1, wgpu::TextureDimension::D2),
    };
    let size = wgpu::Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: layers,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("xenos placeholder"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let white = vec![255u8; 4 * layers as usize];
    queue.write_texture(
        tex.as_image_copy(),
        &white,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        size,
    );
    tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(dim),
        ..Default::default()
    })
}

fn view_dimension(dim: u32) -> wgpu::TextureViewDimension {
    match dim {
        2 => wgpu::TextureViewDimension::D3,
        3 => wgpu::TextureViewDimension::Cube,
        _ => wgpu::TextureViewDimension::D2,
    }
}

fn compare_function(f: u32) -> wgpu::CompareFunction {
    match f & 7 {
        0 => wgpu::CompareFunction::Never,
        1 => wgpu::CompareFunction::Less,
        2 => wgpu::CompareFunction::Equal,
        3 => wgpu::CompareFunction::LessEqual,
        4 => wgpu::CompareFunction::Greater,
        5 => wgpu::CompareFunction::NotEqual,
        6 => wgpu::CompareFunction::GreaterEqual,
        _ => wgpu::CompareFunction::Always,
    }
}

fn stencil_op(op: u32) -> wgpu::StencilOperation {
    match op & 7 {
        1 => wgpu::StencilOperation::Zero,
        2 => wgpu::StencilOperation::Replace,
        3 => wgpu::StencilOperation::IncrementClamp,
        4 => wgpu::StencilOperation::DecrementClamp,
        5 => wgpu::StencilOperation::Invert,
        6 => wgpu::StencilOperation::IncrementWrap,
        7 => wgpu::StencilOperation::DecrementWrap,
        _ => wgpu::StencilOperation::Keep,
    }
}

fn stencil_state(dc: u32, mask: u16) -> wgpu::StencilState {
    if dc & 1 == 0 {
        return wgpu::StencilState::default();
    }
    let face = |shift: u32| wgpu::StencilFaceState {
        compare: compare_function(dc >> shift),
        fail_op: stencil_op(dc >> (shift + 3)),
        pass_op: stencil_op(dc >> (shift + 6)),
        depth_fail_op: stencil_op(dc >> (shift + 9)),
    };
    let front = face(8);
    let back = if dc & 0x80 != 0 { face(20) } else { front };
    wgpu::StencilState {
        front,
        back,
        read_mask: u32::from(mask & 0xFF),
        write_mask: u32::from(mask >> 8),
    }
}

fn blend_factor(f: u32) -> wgpu::BlendFactor {
    use wgpu::BlendFactor as B;
    match f {
        0 => B::Zero,
        4 => B::Src,
        5 => B::OneMinusSrc,
        6 => B::SrcAlpha,
        7 => B::OneMinusSrcAlpha,
        8 => B::Dst,
        9 => B::OneMinusDst,
        10 => B::DstAlpha,
        11 => B::OneMinusDstAlpha,
        12 | 14 => B::Constant,
        13 | 15 => B::OneMinusConstant,
        16 => B::SrcAlphaSaturated,
        _ => B::One,
    }
}

/// `RB_BLENDCONTROL`: `None` for one/zero/add, which writes the source unchanged.
fn blend_state(b: u32) -> Option<wgpu::BlendState> {
    if b == 1 | 1 << 16 {
        return None;
    }
    let component = |b: u32| {
        let operation = match (b >> 5) & 7 {
            1 => wgpu::BlendOperation::Subtract,
            2 => wgpu::BlendOperation::Min,
            3 => wgpu::BlendOperation::Max,
            4 => wgpu::BlendOperation::ReverseSubtract,
            _ => wgpu::BlendOperation::Add,
        };
        let minmax = matches!(
            operation,
            wgpu::BlendOperation::Min | wgpu::BlendOperation::Max
        );
        wgpu::BlendComponent {
            src_factor: if minmax {
                wgpu::BlendFactor::One
            } else {
                blend_factor(b & 0x1F)
            },
            dst_factor: if minmax {
                wgpu::BlendFactor::One
            } else {
                blend_factor((b >> 8) & 0x1F)
            },
            operation,
        }
    };
    Some(wgpu::BlendState {
        color: component(b & 0xFFFF),
        alpha: component(b >> 16),
    })
}

fn read_indices(mem: &GuestMemory, call: &DrawCall) -> Option<Vec<u32>> {
    match &call.index {
        IndexSource::Auto => Some((0..call.count).collect()),
        IndexSource::Immediate(list) => Some(list.clone()),
        IndexSource::Dma { phys, wide, endian } => {
            let size = if *wide { 4 } else { 2 };
            let mut b = mem.read_bytes(mem.physical_to_virtual(*phys), call.count as usize * size);
            texture::swap_endian(&mut b, *endian);
            Some(if *wide {
                b.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            } else {
                b.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]])))
                    .collect()
            })
        }
    }
}

/// Where a draw's indices are in guest memory, and how many bytes.
fn index_bytes(call: &DrawCall) -> Option<(u32, usize)> {
    match &call.index {
        IndexSource::Dma { phys, wide, .. } => {
            Some((*phys, call.count as usize * if *wide { 4 } else { 2 }))
        }
        _ => None,
    }
}

/// What a draw of these vertices reads through vertex fetch constant `k`: the physical address,
/// how many words into the buffer that is, and the number of words. None: too big a buffer.
fn fetched_words(
    regs: &[u32],
    k: u32,
    slice: Option<&VertexFetchSlice>,
    vertices: &[u32],
) -> Option<(u32, usize, usize)> {
    let at = FETCH_CONSTS + 2 * k as usize;
    let phys = regs[at] & 0x1FFF_FFFC;
    let words = ((regs[at + 1] >> 2) & 0xFF_FFFF) as usize;
    if words > 1 << 22 {
        return None;
    }
    let (Some(sl), Some(&min), Some(&max)) = (slice, vertices.iter().min(), vertices.iter().max())
    else {
        return Some((phys, 0, words));
    };
    let word = |v: u32, plus: i32| (i64::from(v) * i64::from(sl.stride) + i64::from(plus)).max(0);
    let start = word(min, sl.min_offset) as usize;
    let end = (word(max, sl.max_end) as usize).min(words);
    if start < end && start <= i32::MAX as usize {
        Some((phys.wrapping_add(start as u32 * 4), start, end - start))
    } else {
        Some((phys, 0, 0))
    }
}

/// The guest memory that the export streams among the vertex shader's constants point at. A
/// memory export adds an index to a stream's second word, and can't get outside the stream.
fn memexport_streams(regs: &[u32]) -> Vec<(u32, u32)> {
    let mut streams = Vec::new();
    for c in regs[ALU_CONSTS..ALU_CONSTS + 1024].as_chunks::<4>().0 {
        if c[0] >> 30 == 1
            && c[1] >> 23 == 0x96
            && c[3] >> 23 == 0x96
            && let Some(size) = memexport_elem_bytes((c[2] >> 8) & 0x3F)
        {
            let base = (c[0] << 2) & 0x1FFF_FFFF;
            let stream = (base, base + (c[3] & 0x007F_FFFF) * size as u32);
            if !streams.contains(&stream) {
                streams.push(stream);
            }
        }
    }
    streams
}

/// Applies Xenos `Endian128` byte-swapping in place (self-inverse).
fn swap_endian_128(b: &mut [u8], endian: u32) {
    match endian & 7 {
        1..=3 => texture::swap_endian(b, endian & 3),
        4 => b
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .for_each(|c| c.reverse()),
        5 => b
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .for_each(|c| c.reverse()),
        _ => {}
    }
}

/// Packs one float component into an `n`-bit integer under Xenos `SurfaceNumberFormat`.
fn pack_int_component(v: f32, bits: u32, num_format: u32) -> u32 {
    let v = if v.is_nan() { 0.0 } else { v };
    let mask = if bits >= 32 {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    };
    let max_u = if bits >= 32 {
        u32::MAX as f64
    } else {
        ((1u64 << bits) - 1) as f64
    };
    let max_s = ((1i64 << (bits - 1)) - 1) as f64;
    let min_s = -(1i64 << (bits - 1)) as f64;
    match num_format {
        // UnsignedRepeatingFraction (UNORM)
        0 | 4 => ((f64::from(v.clamp(0.0, 1.0)) * max_u + 0.5).floor() as u64 as u32) & mask,
        // SignedRepeatingFraction (SNORM)
        1 | 5 => ((f64::from(v.clamp(-1.0, 1.0)) * max_s).round() as i64 as u32) & mask,
        // UnsignedInteger (UINT)
        2 => (f64::from(v).round().clamp(0.0, max_u) as u64 as u32) & mask,
        // SignedInteger (SINT)
        3 => (f64::from(v).round().clamp(min_s, max_s) as i64 as u32) & mask,
        _ => ((f64::from(v.clamp(0.0, 1.0)) * max_u + 0.5).floor() as u64 as u32) & mask,
    }
}

/// Byte width of one element in a Xenos `MEMEXPORT` `ColorFormat`.
fn memexport_elem_bytes(format: u32) -> Option<usize> {
    Some(match format {
        2 => 1,
        10 | 24 | 30 => 2,
        6 | 7 | 14 | 16 | 17 | 25 | 28 | 31 | 33 | 36 => 4,
        26 | 29 | 32 | 34 | 37 => 8,
        57 => 12,
        35 | 38 => 16,
        _ => return None,
    })
}

/// Applies `MEMEXPORT` records (`48` bytes each: `ea: [u32; 4]`, `data: [f32; 4]`, `meta: [u32; 4]`)
/// directly to `GuestMemory`, returning the physical address span `(min_lo, max_hi)` written, and
/// where the first one went that is in none of `streams`.
fn apply_memexport_records(
    mem: &GuestMemory,
    bytes: &[u8],
    count: usize,
    streams: &[(u32, u32)],
) -> (Option<(u32, u32)>, Option<u32>) {
    let mut stray = None;
    let mut min_lo = u32::MAX;
    let mut max_hi = 0u32;
    let mut wrote_any = false;
    let mut buf = [0u8; 16];
    for rec in bytes.as_chunks::<48>().0.iter().take(count) {
        let u = |i: usize| u32::from_le_bytes(rec[4 * i..4 * i + 4].try_into().unwrap());
        let f = |i: usize| f32::from_bits(u(i));
        let ea = [u(0), u(1), u(2), u(3)];
        let mut data = [f(4), f(5), f(6), f(7)];
        let slot = u(8);
        let mut write_mask = u(9) & 0xF;
        if write_mask == 0 {
            continue;
        }
        // Validate Xenos `xe_gpu_memexport_stream_t` magic tags (`const_0x1 == 1`, `const_0x96 == 0x96`).
        if (ea[0] >> 30) != 1 || (ea[1] >> 23) != 0x96 || (ea[3] >> 23) != 0x96 {
            continue;
        }
        let elem_idx = (ea[1] & 0x007F_FFFF).saturating_add(slot);
        let index_count = ea[3] & 0x007F_FFFF;
        if elem_idx >= index_count {
            continue;
        }
        let endian = ea[2] & 7;
        let format = (ea[2] >> 8) & 0x3F;
        let num_format = (ea[2] >> 16) & 7;
        let red_blue_swap = ((ea[2] >> 19) & 1) != 0;
        let Some(elem_bytes) = memexport_elem_bytes(format) else {
            continue;
        };
        let base_phys = ((ea[0] & 0x3FFF_FFFF) << 2) & 0x1FFF_FFFF;
        let Some(byte_off) = elem_idx.checked_mul(elem_bytes as u32) else {
            continue;
        };
        let phys = base_phys.wrapping_add(byte_off);
        let va = mem.physical_to_virtual(phys);
        if !mem.is_committed(va) || !mem.is_committed(va.wrapping_add(elem_bytes as u32 - 1)) {
            continue;
        }

        if red_blue_swap {
            data.swap(0, 2);
            let b0 = write_mask & 1;
            let b2 = (write_mask >> 2) & 1;
            write_mask = (write_mask & !0b0101) | (b0 << 2) | b2;
        }

        let elem = &mut buf[..elem_bytes];
        mem.read_bytes_into(va, elem);
        swap_endian_128(elem, endian);

        match format {
            2 => {
                if write_mask & 1 != 0 {
                    elem[0] = pack_int_component(data[0], 8, num_format) as u8;
                }
            }
            10 => {
                for c in 0..2 {
                    if write_mask & (1 << c) != 0 {
                        elem[c] = pack_int_component(data[c], 8, num_format) as u8;
                    }
                }
            }
            6 | 14 => {
                for c in 0..4 {
                    if write_mask & (1 << c) != 0 {
                        elem[c] = pack_int_component(data[c], 8, num_format) as u8;
                    }
                }
            }
            7 => {
                let mut w = u32::from_le_bytes(elem[0..4].try_into().unwrap());
                let specs = [(0u32, 10u32), (10, 10), (20, 10), (30, 2)];
                for (c, &(off, bits)) in specs.iter().enumerate() {
                    if write_mask & (1 << c) != 0 {
                        let m = ((1u32 << bits) - 1) << off;
                        let v = pack_int_component(data[c], bits, num_format);
                        w = (w & !m) | ((v << off) & m);
                    }
                }
                elem[0..4].copy_from_slice(&w.to_le_bytes());
            }
            16 | 17 => {
                let mut w = u32::from_le_bytes(elem[0..4].try_into().unwrap());
                let specs = if format == 16 {
                    [(0u32, 11u32), (11, 11), (22, 10)]
                } else {
                    [(0u32, 10u32), (10, 11), (21, 11)]
                };
                for (c, &(off, bits)) in specs.iter().enumerate() {
                    if write_mask & (1 << c) != 0 {
                        let m = ((1u32 << bits) - 1) << off;
                        let v = pack_int_component(data[c], bits, num_format);
                        w = (w & !m) | ((v << off) & m);
                    }
                }
                elem[0..4].copy_from_slice(&w.to_le_bytes());
            }
            24 | 25 | 29 | 26 | 28 => {
                let n = elem_bytes / 2;
                for c in 0..n {
                    if write_mask & (1 << c) != 0 {
                        let v = pack_int_component(data[c], 16, num_format) as u16;
                        elem[2 * c..2 * c + 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            30..=32 => {
                let n = elem_bytes / 2;
                for c in 0..n {
                    if write_mask & (1 << c) != 0 {
                        let h = f32_to_half(data[c]);
                        elem[2 * c..2 * c + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
            }
            33..=35 => {
                let n = elem_bytes / 4;
                for c in 0..n {
                    if write_mask & (1 << c) != 0 {
                        let v = pack_int_component(data[c], 32, num_format);
                        elem[4 * c..4 * c + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            36 | 37 | 57 | 38 => {
                let n = elem_bytes / 4;
                for c in 0..n {
                    if write_mask & (1 << c) != 0 {
                        let v = data[c].to_bits();
                        elem[4 * c..4 * c + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            _ => continue,
        }

        swap_endian_128(elem, endian);
        let _ = mem.write_bytes(va, elem);
        let end = phys.saturating_add(elem_bytes as u32);
        min_lo = min_lo.min(phys);
        max_hi = max_hi.max(end);
        if stray.is_none() && !streams.iter().any(|&(lo, hi)| lo <= phys && end <= hi) {
            stray = Some(phys);
        }
        wrote_any = true;
    }
    (wrote_any.then_some((min_lo, max_hi)), stray)
}

fn decode_texels(bytes: &[u8], format: wgpu::TextureFormat) -> Vec<[f32; 4]> {
    let bpp = format.block_copy_size(None).unwrap_or(4) as usize;
    bytes
        .chunks_exact(bpp)
        .map(|t| decode_texel(format, t))
        .collect()
}

fn decode_texel(format: wgpu::TextureFormat, t: &[u8]) -> [f32; 4] {
    match format {
        wgpu::TextureFormat::Rgba16Float => std::array::from_fn(|i| {
            texture::half_to_f32(u16::from_le_bytes([t[2 * i], t[2 * i + 1]]))
        }),
        wgpu::TextureFormat::Rgb10a2Unorm => {
            let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
            let c = |s: u32| ((v >> s) & 0x3FF) as f32 / 1023.0;
            [c(0), c(10), c(20), (v >> 30) as f32 / 3.0]
        }
        wgpu::TextureFormat::Rgba32Float => std::array::from_fn(|i| {
            f32::from_le_bytes([t[4 * i], t[4 * i + 1], t[4 * i + 2], t[4 * i + 3]])
        }),
        _ => std::array::from_fn(|i| f32::from(t[i]) / 255.0),
    }
}

/// The host format in which a resolve to a guest format of more than 8 bits per channel is kept
/// on the GPU; `None` for the others.
fn wide_format(format: u32) -> Option<wgpu::TextureFormat> {
    match format {
        7 => Some(wgpu::TextureFormat::Rgb10a2Unorm),
        24 | 26 | 36 => Some(wgpu::TextureFormat::Rgba32Float),
        _ => None,
    }
}

/// log2 of the bytes per pixel of a resolve destination format; `None` if not resolvable yet.
fn dest_bpp_log2(format: u32) -> Option<u32> {
    match format {
        2 | 8 | 9 => Some(0),
        3 | 4 | 10 | 15 | 24 | 30 => Some(1),
        6 | 7 | 14 | 22 | 23 | 25 | 31 | 36 => Some(2),
        26 | 32 | 37 => Some(3),
        _ => None,
    }
}

/// Downsamples MSAA depth/stencil samples according to `RB_COPY_CONTROL` `copy_sample_select`.
fn downsample_depth(
    samples: &[(f32, u8)],
    w: u32,
    sx: u32,
    sy: u32,
    sample_sel: u32,
) -> Vec<(f32, u8)> {
    if sx * sy == 1 {
        return samples.to_vec();
    }
    let (w, sx, sy) = (w as usize, sx as usize, sy as usize);
    let h = samples.len() / w.max(1);
    let mut out = Vec::with_capacity(samples.len() / (sx * sy));
    for y in (0..h).step_by(sy) {
        for x in (0..w).step_by(sx) {
            let pick = |idx: usize| {
                let dx = idx % sx;
                let dy = (idx / sx).min(sy - 1);
                samples[(y + dy) * w + x + dx]
            };
            let s = match sample_sel {
                0..=3 => pick(sample_sel as usize),
                _ => {
                    let mut d = 0.0f32;
                    for j in 0..sy {
                        for i in 0..sx {
                            d += samples[(y + j) * w + x + i].0;
                        }
                    }
                    (d / (sx * sy) as f32, samples[y * w + x].1)
                }
            };
            out.push(s);
        }
    }
    out
}

/// Writes resolved depth/stencil samples into the tiled destination texture (`RB_COPY_DEST_*`).
fn write_depth_resolve(
    mem: &GuestMemory,
    regs: &[u32],
    r: [u32; 4],
    samples: &[(f32, u8)],
) -> bool {
    let info = regs[RB_COPY_DEST_INFO];
    let (endian, format, swap) = (info & 7, (info >> 7) & 0x3F, (info >> 24) & 1 != 0);
    let exp_bias = ((info >> 16) as i32) << 26 >> 26;
    let Some(bpp_log2) = dest_bpp_log2(format) else {
        return false;
    };
    let bpp = 1usize << bpp_log2;
    let pitch = (regs[RB_COPY_DEST_PITCH] & 0x3FFF).next_multiple_of(32);
    let base = regs[RB_COPY_DEST_BASE];
    let tile_log2 = 10 + bpp_log2;
    let phase = (base & 0xFFF) >> tile_log2;
    let dest_base = base - (phase << tile_log2);
    let (w, dx0) = (r[2] - r[0], r[0] + (phase << 5));
    let rows = (samples.len() as u32) / w.max(1);
    let mut offsets = Vec::with_capacity(samples.len());
    let (mut lo, mut hi) = (u32::MAX, 0);
    for y in r[1]..r[1] + rows {
        for x in dx0..dx0 + w {
            let o = texture::tiled_2d(x, y, pitch, bpp_log2);
            (lo, hi) = (lo.min(o), hi.max(o));
            offsets.push(o);
        }
    }
    if offsets.is_empty() {
        return true;
    }
    let (lo, hi) = (lo as usize, hi as usize);
    let va = mem.physical_to_virtual(dest_base + lo as u32);
    let mut buf = mem.read_bytes(va, hi + bpp - lo);
    let scale = 2f32.powi(exp_bias);
    let src_is_float = (regs[RB_DEPTH_INFO] >> 16) & 3 == 1;
    for (i, &(d, s)) in samples.iter().enumerate().take(offsets.len()) {
        let mut px = [0u8; 16];
        match format {
            22 => {
                let d24 = (d.clamp(0.0, 1.0) * 16_777_215.0).round() as u32;
                px[..4].copy_from_slice(&((d24 << 8) | u32::from(s)).to_le_bytes());
                swap_pixel(&mut px, endian, bpp);
            }
            23 => {
                let f24 = texture::f32_to_f24(d);
                px[..4].copy_from_slice(&((f24 << 8) | u32::from(s)).to_le_bytes());
                swap_pixel(&mut px, endian, bpp);
            }
            6 => {
                let d24 = if src_is_float {
                    texture::f32_to_f24(d)
                } else {
                    (d.clamp(0.0, 1.0) * 16_777_215.0).round() as u32
                };
                px[..4].copy_from_slice(&((d24 << 8) | u32::from(s)).to_le_bytes());
                swap_pixel(&mut px, endian, bpp);
            }
            36 => {
                px[..4].copy_from_slice(&(d * scale).to_le_bytes());
                swap_pixel(&mut px, endian, bpp);
            }
            _ => {
                px = dest_pixel(format, [d; 4], scale, swap, endian, bpp);
            }
        }
        let o = offsets[i] as usize - lo;
        buf[o..o + bpp].copy_from_slice(&px[..bpp]);
    }
    let _ = mem.write_bytes(va, &buf);
    true
}

fn f32_to_half(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let man = b & 0x7F_FFFF;
    if (b >> 23) & 0xFF == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 };
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        return sign | ((man | 0x80_0000) >> (14 - exp)) as u16;
    }
    sign | (exp as u16) << 10 | (man >> 13) as u16
}

/// One pixel in a guest color format, components from the low bits up.
fn encode_pixel(format: u32, c: [f32; 4]) -> [u8; 16] {
    let unorm =
        |v: f32, bits: u32| (v.clamp(0.0, 1.0) * ((1u32 << bits) - 1) as f32).round() as u32;
    let pack = |bits: [u32; 4]| {
        let mut v = 0u64;
        let mut shift = 0;
        for (i, n) in bits.into_iter().enumerate() {
            v |= u64::from(unorm(c[i], n)) << shift;
            shift += n;
        }
        v
    };
    let mut out = [0u8; 16];
    match format {
        2 | 8 | 9 => out[0] = unorm(c[0], 8) as u8,
        3 => out[..2].copy_from_slice(&(pack([5, 5, 5, 1]) as u16).to_le_bytes()),
        4 => out[..2].copy_from_slice(&(pack([5, 6, 5, 0]) as u16).to_le_bytes()),
        10 => out[..2].copy_from_slice(&(pack([8, 8, 0, 0]) as u16).to_le_bytes()),
        15 => out[..2].copy_from_slice(&(pack([4, 4, 4, 4]) as u16).to_le_bytes()),
        30 => out[..2].copy_from_slice(&f32_to_half(c[0]).to_le_bytes()),
        6 | 14 => out[..4].copy_from_slice(&(pack([8, 8, 8, 8]) as u32).to_le_bytes()),
        7 => out[..4].copy_from_slice(&(pack([10, 10, 10, 2]) as u32).to_le_bytes()),
        24 => out[..2].copy_from_slice(&(unorm(c[0], 16) as u16).to_le_bytes()),
        25 => out[..4].copy_from_slice(&(pack([16, 16, 0, 0]) as u32).to_le_bytes()),
        26 => out[..8].copy_from_slice(&pack([16, 16, 16, 16]).to_le_bytes()),
        31 | 32 => (0..4)
            .for_each(|i| out[2 * i..2 * i + 2].copy_from_slice(&f32_to_half(c[i]).to_le_bytes())),
        _ => (0..4).for_each(|i| out[4 * i..4 * i + 4].copy_from_slice(&c[i].to_le_bytes())),
    }
    out
}

/// Resolved pixels: linear floats, or RGBA8 bytes straight from a 1x render target.
enum Texels<'a> {
    Float(&'a [[f32; 4]]),
    Rgba8(&'a [u8]),
}

/// Byte-swaps one destination pixel of `bpp` bytes for `endian` (`xenos::Endian128`).
fn swap_pixel(px: &mut [u8; 16], endian: u32, bpp: usize) {
    match endian {
        1..=3 => texture::swap_endian(&mut px[..bpp], endian),
        4 => px[..bpp.max(8)]
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .for_each(|q| q.reverse()),
        5 => px.reverse(),
        _ => {}
    }
}

/// One resolved pixel in the destination format.
fn dest_pixel(
    format: u32,
    t: [f32; 4],
    scale: f32,
    swap: bool,
    endian: u32,
    bpp: usize,
) -> [u8; 16] {
    let mut c = t.map(|v| v * scale);
    if swap {
        c.swap(0, 2);
    }
    let mut px = encode_pixel(format, c);
    swap_pixel(&mut px, endian, bpp);
    px
}

/// Byte order of an RGBA8 sample written as k_8_8_8_8 with no exponent bias, for endian 0..=3.
fn order_8888(swap: bool, endian: u32) -> [usize; 4] {
    let c = if swap { [2, 1, 0, 3] } else { [0, 1, 2, 3] };
    let e = match endian {
        1 => [1, 0, 3, 2],
        2 => [3, 2, 1, 0],
        3 => [2, 3, 0, 1],
        _ => [0, 1, 2, 3],
    };
    e.map(|k| c[k])
}

/// Writes resolved texels into the tiled destination texture (`RB_COPY_DEST_*`).
/// Returns false for destination formats not handled yet.
fn write_resolve(mem: &GuestMemory, regs: &[u32], r: [u32; 4], texels: Texels) -> bool {
    let info = regs[RB_COPY_DEST_INFO];
    let (endian, format, swap) = (info & 7, (info >> 7) & 0x3F, (info >> 24) & 1 != 0);
    let exp_bias = ((info >> 16) as i32) << 26 >> 26;
    let Some(bpp_log2) = dest_bpp_log2(format) else {
        return false;
    };
    let bpp = 1usize << bpp_log2;
    let pitch = (regs[RB_COPY_DEST_PITCH] & 0x3FFF).next_multiple_of(32);
    let base = regs[RB_COPY_DEST_BASE];
    // D3D moves RB_COPY_DEST_BASE in 32x32 macro tiles; part of x can stay in the low bits.
    let tile_log2 = 10 + bpp_log2;
    let phase = (base & 0xFFF) >> tile_log2;
    let dest_base = base - (phase << tile_log2);
    let (w, dx0) = (r[2] - r[0], r[0] + (phase << 5));
    let n = match texels {
        Texels::Float(t) => t.len(),
        Texels::Rgba8(b) => b.len() / 4,
    } as u32;
    let rows = n / w.max(1);
    if let Texels::Rgba8(b) = texels
        && format == 6
        && exp_bias == 0
        && endian <= 3
        && dx0 + w <= pitch
        && rows > 0
    {
        // 32 rows of 32x32 macro tiles are one contiguous run of memory: write the bands in parallel.
        let band = (pitch as usize >> 5) << 12;
        let (b0, b1) = ((r[1] >> 5) as usize, ((r[1] + rows - 1) >> 5) as usize + 1);
        let va = mem.physical_to_virtual(dest_base + (b0 * band) as u32);
        let mut buf = mem.read_bytes(va, (b1 - b0) * band);
        let order = order_8888(swap, endian);
        let per = (b1 - b0).div_ceil(std::thread::available_parallelism().map_or(1, |n| n.get()));
        std::thread::scope(|scope| {
            for (k, chunk) in buf.chunks_mut(per * band).enumerate() {
                scope.spawn(move || {
                    let first = ((b0 + k * per) * 32) as u32;
                    let start = (b0 + k * per) * band;
                    for y in first.max(r[1])..(first + per as u32 * 32).min(r[1] + rows) {
                        let src = &b[((y - r[1]) * w * 4) as usize..][..(w * 4) as usize];
                        for (x, s) in (dx0..dx0 + w).zip(src.as_chunks::<4>().0) {
                            let o = texture::tiled_2d(x, y, pitch, 2) as usize - start;
                            chunk[o..o + 4].copy_from_slice(&order.map(|k| s[k]));
                        }
                    }
                });
            }
        });
        let _ = mem.write_bytes(va, &buf);
        return true;
    }
    let mut offsets = Vec::with_capacity(n as usize);
    let (mut lo, mut hi) = (u32::MAX, 0);
    for y in r[1]..r[1] + rows {
        for x in dx0..dx0 + w {
            let o = texture::tiled_2d(x, y, pitch, bpp_log2);
            (lo, hi) = (lo.min(o), hi.max(o));
            offsets.push(o);
        }
    }
    if offsets.is_empty() {
        return true;
    }
    let (lo, hi) = (lo as usize, hi as usize);
    let va = mem.physical_to_virtual(dest_base + lo as u32);
    let mut buf = mem.read_bytes(va, hi + bpp - lo);
    let one = if whole_numbers(info) { 65535.0 } else { 1.0 };
    let scale = 2f32.powi(exp_bias) / one;
    for i in 0..offsets.len() as u32 {
        let px = match texels {
            Texels::Rgba8(b) => {
                let t = std::array::from_fn(|k| f32::from(b[4 * i as usize + k]) / 255.0);
                dest_pixel(format, t, scale, swap, endian, bpp)
            }
            Texels::Float(t) => dest_pixel(format, t[i as usize], scale, swap, endian, bpp),
        };
        let o = offsets[i as usize] as usize - lo;
        buf[o..o + bpp].copy_from_slice(&px[..bpp]);
    }
    let _ = mem.write_bytes(va, &buf);
    true
}

/// `(prim, vs hash, ps hash, RB_SURFACE_INFO, RB_COLOR_MASK)`.
pub type UnsupportedKey = (u32, u64, u64, u32, u32);

#[inline]
fn push_u32_le_slice(dst: &mut Vec<u8>, words: &[u32]) {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `words` is a valid initialized `[u32]` slice, and on little-endian hosts
        // its byte representation is already little-endian `u8` bytes.
        let bytes =
            unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), size_of_val(words)) };
        dst.extend_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        dst.reserve(words.len() * 4);
        for &w in words {
            dst.extend_from_slice(&w.to_le_bytes());
        }
    }
}

#[cfg(test)]
fn words_to_bytes(w: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(w.len() * 4);
    push_u32_le_slice(&mut out, w);
    out
}

#[cfg(test)]
fn hash_bytes(b: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64 ^ b.len() as u64;
    let (chunks, rest) = b.as_chunks::<8>();
    for c in chunks {
        h = (h ^ u64::from_le_bytes(*c))
            .wrapping_mul(0x100_0000_01B3)
            .rotate_left(23);
    }
    for &x in rest {
        h = (h ^ u64::from(x)).wrapping_mul(0x100_0000_01B3);
    }
    h
}

pub(crate) fn hash_words(w: &[u32]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64 ^ (w.len() * 4) as u64;
    let (pairs, rest) = w.as_chunks::<2>();
    for &[lo, hi] in pairs {
        let q = u64::from(lo) | u64::from(hi) << 32;
        h = (h ^ q).wrapping_mul(0x100_0000_01B3).rotate_left(23);
    }
    if let Some(&last) = rest.first() {
        for x in last.to_le_bytes() {
            h = (h ^ u64::from(x)).wrapping_mul(0x100_0000_01B3);
        }
    }
    h
}

const DEPTH_EXTRACT_WGSL: &str = r"struct DepthRect { origin: vec2<i32>, _pad: vec2<i32> }
@group(0) @binding(0) var d_tex: texture_depth_2d;
@group(0) @binding(1) var s_tex: texture_2d<u32>;
@group(0) @binding(2) var<uniform> rect: DepthRect;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec2<u32> {
  let coord = vec2<i32>(pos.xy) + rect.origin;
  let d = textureLoad(d_tex, coord, 0);
  let s = textureLoad(s_tex, coord, 0).x;
  return vec2<u32>(bitcast<u32>(d), s & 0xFFu);
}
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_fans_and_quads_become_triangle_lists() {
        assert_eq!(
            assemble(4, &[0, 1, 2, 3, 4, 5, 6], None),
            Some(vec![0, 1, 2, 3, 4, 5])
        );
        assert_eq!(
            assemble(6, &[0, 1, 2, 3, 4], None),
            Some(vec![0, 1, 2, 2, 1, 3, 2, 3, 4])
        );
        assert_eq!(
            assemble(5, &[0, 1, 2, 3], None),
            Some(vec![0, 1, 2, 0, 2, 3])
        );
        assert_eq!(
            assemble(13, &[0, 1, 2, 3], None),
            Some(vec![0, 1, 2, 0, 2, 3])
        );
        assert_eq!(
            assemble(12, &[0, 1], None),
            None,
            "line loops are not drawn yet"
        );
    }

    #[test]
    fn a_strip_restarts_at_the_reset_index() {
        let r = 0xFFFF;
        assert_eq!(
            assemble(6, &[0, 1, 2, r, 5, 6, 7], Some(r)),
            Some(vec![0, 1, 2, 5, 6, 7])
        );
    }

    #[test]
    fn a_rectangle_adds_three_corners_that_point_at_its_first_triangle() {
        let v = assemble(8, &[7, 8, 9, 10, 11, 12], None).expect("rects draw");
        let corner = |k: u32, sel: u32| 0x8000_0000 | sel << 28 | k;
        assert_eq!(
            v,
            vec![
                7,
                8,
                9,
                corner(0, 0),
                corner(0, 1),
                corner(0, 2),
                10,
                11,
                12,
                corner(6, 0),
                corner(6, 1),
                corner(6, 2)
            ]
        );
    }

    fn regs() -> Vec<u32> {
        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[0x2000] = 1280; // RB_SURFACE_INFO: pitch
        r[0x2082] = 1280 | 720 << 16; // PA_SC_WINDOW_SCISSOR_BR
        r[0x200F] = 8192 | 8192 << 16; // PA_SC_SCREEN_SCISSOR_BR
        r[0x2302] = 1; // PA_SU_VTX_CNTL: OpenGL pixel centers, no half-pixel offset
        r
    }

    #[test]
    fn a_fullscreen_resolve_covers_the_whole_surface() {
        let r = regs();
        let verts = [0.0, 0.0, 1280.0, 0.0, 1280.0, 720.0];
        assert_eq!(resolve_rect(&r, Some(verts)), [0, 0, 1280, 720]);
    }

    #[test]
    fn a_resolve_rect_aligns_to_8_and_clamps_to_the_scissor() {
        let mut r = regs();
        r[0x2082] = 1280 | 700 << 16;
        let verts = [3.0, 9.0, 100.0, 9.0, 100.0, 710.0];
        assert_eq!(resolve_rect(&r, Some(verts)), [0, 8, 104, 704]);
    }

    #[test]
    fn screen_space_positions_map_to_host_pixels() {
        let mut r = regs();
        r[0x2206] = 0; // PA_CL_VTE_CNTL: no viewport scale/offset, positions are pixels
        let (s, o) = ndc_transform(&r, 1280, 2048);
        let x = 640.0 * s[0] + o[0];
        let y = 1024.0 * s[1] + o[1];
        assert!(
            (x - 0.0).abs() < 1e-6 && (y - 0.0).abs() < 1e-6,
            "center maps to NDC 0: {x} {y}"
        );
        assert!(((0.0 * s[1] + o[1]) - 1.0).abs() < 1e-6, "row 0 is NDC +1");
    }

    #[test]
    fn the_d3d_viewport_maps_clip_space_onto_its_rectangle() {
        let mut r = regs();
        r[0x2206] = 0x3F; // all six viewport scale/offset enables
        let f = |v: f32| v.to_bits();
        r[0x210F] = f(640.0); // XSCALE
        r[0x2110] = f(640.0); // XOFFSET
        r[0x2111] = f(-360.0); // YSCALE
        r[0x2112] = f(360.0); // YOFFSET
        r[0x2113] = f(1.0);
        r[0x2114] = f(0.0);
        let (s, o) = ndc_transform(&r, 1280, 2048);
        // Guest NDC (-1, 1) is pixel (0, 0); host NDC for pixel (0, 0) is (-1, 1).
        assert!(((-s[0] + o[0]) + 1.0).abs() < 1e-6);
        assert!(((1.0 * s[1] + o[1]) - 1.0).abs() < 1e-6);
        // Guest NDC (1, -1) is pixel (1280, 720): host y = 1 - 2 * 720 / 2048.
        assert!(((1.0 * s[0] + o[0]) - 1.0).abs() < 1e-6);
        assert!(((-s[1] + o[1]) - (1.0 - 1440.0 / 2048.0)).abs() < 1e-6);
    }

    /// The translator test encodings: `exece` of `count` instructions at slot 1.
    fn shader(count: u32, sequence: u32, instrs: &[[u32; 3]]) -> Vec<u32> {
        let mut dw = vec![1 | count << 12 | sequence << 16, 2 << 12, 0];
        instrs.iter().for_each(|i| dw.extend_from_slice(i));
        dw
    }

    fn mov(dest: u32, src: u32) -> [u32; 3] {
        [
            dest | 1 << 15 | 0b1111 << 16 | 50 << 26,
            0,
            src << 16 | src << 8 | 2 << 24 | 1 << 31 | 1 << 30,
        ]
    }

    /// `vfetch r<dest>, r0.x, vf0`, 32_32_32_32_FLOAT, `stride`/`offset` in dwords.
    fn vfetch(dest: u32, stride: u32, offset: u32) -> [u32; 3] {
        [
            dest << 12,
            0b011_010_001_000 | 38 << 16,
            stride | offset << 8,
        ]
    }

    #[test]
    fn a_triangle_draws_and_resolves_into_guest_memory() {
        let Some((mut gpu, mem, dest)) = draw_and_resolve(64, 16.0) else {
            return;
        };
        gpu.sync_resolves(&mem);
        assert_eq!(
            texel_at(&mem, dest, 4, 4),
            [255, 0, 0, 255],
            "inside the triangle"
        );
        assert_eq!(
            texel_at(&mem, dest, 20, 20),
            [0, 0, 0, 0],
            "outside the triangle, inside the resolve"
        );
    }

    #[test]
    fn a_4x_msaa_surface_shares_edram_with_a_1x_surface_of_twice_its_size() {
        // Pitch 32 at 4x MSAA is 64x(2 * rows) samples: the same EDRAM as the 1x pitch-64 surface.
        let Some((mut gpu, mem, dest)) = draw_and_resolve(32 | 2 << 16, 8.0) else {
            return;
        };
        gpu.sync_resolves(&mem);
        assert_eq!(
            texel_at(&mem, dest, 4, 4),
            [255, 0, 0, 255],
            "sample of pixel (2, 2)"
        );
        assert_eq!(
            texel_at(&mem, dest, 14, 0),
            [255, 0, 0, 255],
            "sample of pixel (7, 0)"
        );
        assert_eq!(texel_at(&mem, dest, 20, 20), [0, 0, 0, 0], "outside");
    }

    /// A tiled 2D k_8_8_8_8 fetch constant: `w` x `h` texels at `phys`, rows `pitch` texels apart.
    fn fetch_8888(phys: u32, w: u32, h: u32, pitch: u32, endian: u32, swizzle: u32) -> [u32; 6] {
        [
            1 << 31 | (pitch >> 5) << 22,
            phys | endian << 6 | 6,
            (w - 1) | (h - 1) << 13,
            swizzle << 1,
            0,
            1 << 9,
        ]
    }

    /// A fetch swizzle: the source of x, y, z, w (0-3 a channel, 4 zero, 5 one).
    const fn swz(x: u32, y: u32, z: u32, w: u32) -> u32 {
        x | y << 3 | z << 6 | w << 9
    }

    const IDENTITY: u32 = swz(0, 1, 2, 3);

    #[test]
    fn a_texture_whose_bytes_change_is_rewritten_in_place() {
        // Video planes change every frame. A new GPU texture per change stayed alive in cached
        // bind groups until the GPU ran out of memory in long songs.
        let Ok(mut gpu) = XenosRenderer::new() else {
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let tex = mem.alloc_physical(0x1000, 0x1000).expect("texture");
        let f = fetch_8888(
            GuestMemory::virtual_to_physical(tex),
            32,
            32,
            32,
            0,
            IDENTITY,
        );
        mem.write_be_u32(tex, 0x1122_3344);
        let before = gpu.texels(&mem, f).expect("decoded")[..4].to_vec();
        let id = gpu.textures[&f].target.id;
        mem.write_be_u32(tex, 0x5566_7788);
        let _ = gpu.take_frame(0); // a new frame: textures are hashed again
        let after = gpu.texels(&mem, f).expect("decoded")[..4].to_vec();
        assert_ne!(before, after, "the new bytes are sampled");
        assert_eq!(gpu.textures[&f].target.id, id, "in the same GPU texture");
    }

    #[test]
    fn the_gpu_swizzle_of_an_8888_resolve_matches_the_memory_path() {
        let s = [11u8, 22, 33, 44];
        for swap in [false, true] {
            for endian in 0..=3 {
                for fetch_endian in 0..=3 {
                    for sw in [IDENTITY, swz(2, 1, 0, 5), swz(4, 4, 4, 5), swz(3, 0, 1, 2)] {
                        let info = 6 << 7 | u32::from(swap) << 24 | endian;
                        let t =
                            TextureFetch::decode(fetch_8888(0x1000, 1, 1, 32, fetch_endian, sw));
                        let guest = order_8888(swap, endian).map(|k| s[k]);
                        let want = texture::to_rgba8(&guest, &t).expect("8888 decodes");
                        let got = resolve_swizzle(info, &t).map(|p| match p {
                            0..=3 => s[usize::from(p)],
                            4 => 0,
                            _ => 255,
                        });
                        assert_eq!(
                            got[..],
                            want[..],
                            "swap {swap} endian {endian} fetch endian {fetch_endian} swizzle {sw:o}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_resolve_is_sampled_on_the_gpu_and_reaches_guest_memory_only_when_synced() {
        let Some((mut gpu, mem, dest)) = draw_and_resolve(64, 16.0) else {
            return;
        };
        assert_eq!(
            texel_at(&mem, dest, 4, 4),
            [0, 0, 0, 0],
            "no readback at the resolve"
        );
        let f = fetch_8888(dest, 32, 32, 64, 0, IDENTITY);
        let texels = gpu.texels(&mem, f).expect("the resolved texture");
        assert_eq!(texels[(4 * 32 + 4) * 4..][..4], [255, 0, 0, 255]);
        gpu.sync_resolves(&mem);
        let want = texture::read_rgba8(&mem, &TextureFetch::decode(f)).expect("memory path");
        assert_eq!(texels, want, "same texels as the guest memory copy");
    }

    #[test]
    fn a_one_off_resolve_reaches_guest_memory_at_once() {
        // Kinect Party takes a photo with one resolve and saves it with the CPU.
        let Some((mut gpu, mem, _, r, vs, ps)) = triangle_rig(0.0, 16.0, 24) else {
            return;
        };
        gpu.write_one_offs = true;
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let va = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(va);
        let mut resolve = |swaps: u64| {
            gpu.stats.swaps += swaps;
            mem.write_bytes(va, &[0; 0x1_0000]).expect("write");
            let whole = [0.0, 0.0, 32.0, 32.0];
            resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), whole, (dest, 6 << 7));
            texel_at(&mem, dest, 4, 4) == [255, 0, 0, 255]
        };
        assert!(resolve(0), "the first one");
        assert!(!resolve(0), "one more in the same picture");
        assert!(!resolve(1), "one a picture");
        assert!(!resolve(ONE_OFF_SWAPS), "now and then");
        assert!(resolve(ONE_OFF_SWAPS + 1), "none for a while");
    }

    #[test]
    fn a_fetch_smaller_than_the_resolve_stays_on_the_gpu() {
        // Resolves are rounded up to 8 texels: a 80x45 bloom level is resolved as 80x48.
        let Some((mut gpu, mem, dest)) = draw_and_resolve(64, 16.0) else {
            return;
        };
        let texels = gpu
            .texels(&mem, fetch_8888(dest, 32, 29, 64, 0, IDENTITY))
            .expect("the resolved texture");
        assert_eq!(texels.len(), 32 * 29 * 4);
        assert_eq!(texels[(4 * 32 + 4) * 4..][..4], [255, 0, 0, 255]);
        assert_eq!(texel_at(&mem, dest, 4, 4), [0; 4], "no readback");
    }

    #[test]
    fn a_fetch_that_differs_from_a_pending_resolve_writes_it_to_guest_memory_first() {
        let Some((mut gpu, mem, dest)) = draw_and_resolve(64, 16.0) else {
            return;
        };
        let texels = gpu
            .texels(&mem, fetch_8888(dest, 16, 16, 32, 2, IDENTITY))
            .expect("decoded with another byte order");
        assert_eq!(texels[(4 * 16 + 4) * 4..][..4], [255, 0, 0, 255]);
        assert_eq!(texel_at(&mem, dest, 4, 4), [255, 0, 0, 255]);
    }

    #[test]
    fn a_cpu_copy_of_a_pending_resolve_shows_the_resolve() {
        // Kinect Sports copies its menu wall to flip from it to the next one: the copy was what
        // the guest memory still held.
        let Some((mut gpu, mem, dest)) = draw_and_resolve(64, 16.0) else {
            return;
        };
        let copy = mem.alloc_physical(0x2000, 0x1000).expect("copy");
        let stale = mem.read_bytes(mem.physical_to_virtual(dest), 0x2000);
        mem.write_bytes(copy, &stale).expect("the game's memcpy");
        let f = fetch_8888(
            GuestMemory::virtual_to_physical(copy),
            32,
            32,
            64,
            0,
            IDENTITY,
        );
        let texels = gpu.texels(&mem, f).expect("decoded");
        assert_eq!(texels[(4 * 32 + 4) * 4..][..4], [255, 0, 0, 255]);
    }

    #[test]
    fn a_pending_resolve_never_overwrites_memory_the_game_reused_since() {
        // Kinect Sports frees a menu wall it resolved and loads a loading screen picture there.
        let Some((mut gpu, mem, dest)) = draw_and_resolve(64, 16.0) else {
            return;
        };
        let va = mem.physical_to_virtual(dest);
        let picture: Vec<u8> = (0..0x1000u32).map(|i| (i % 251) as u8).collect();
        mem.write_bytes(va, &picture).expect("the new picture");
        let _ = gpu.texels(&mem, fetch_8888(dest, 16, 16, 64, 0, IDENTITY));
        gpu.sync_resolves(&mem);
        assert_eq!(mem.read_bytes(va, 0x1000), picture);
    }

    #[test]
    fn swaps_show_every_picture_in_order() {
        let Some((mut gpu, mem, vb, r, vs, ps)) = triangle_rig(0.0, 16.0, 24) else {
            return;
        };
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(dest);
        let whole = [0.0, 0.0, 32.0, 32.0];
        let mut shown = Vec::new();
        for red in 1..=6u8 {
            for i in 0..3 {
                let value = f32::from(red * 40) / 255.0;
                mem.write_be_u32(vb + (i * 8 + 4) * 4, value.to_bits());
            }
            gpu.draw(&r, &mem, &call, &vs, &ps);
            resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), whole, (dest, 6 << 7));
            // The first comes at once, the others a swap later.
            if let Some((w, _, rgba)) = gpu.take_frame(dest) {
                shown.push(rgba[(4 * w as usize + 4) * 4] / 40);
            }
        }
        assert_eq!(shown, [1, 2, 3, 4, 5]);
    }

    #[test]
    fn a_full_frame_resolve_is_kept_for_the_swap_of_its_destination() {
        let Some((mut gpu, _mem, dest)) = draw_and_resolve(64, 16.0) else {
            return;
        };
        assert!(
            gpu.take_frame(dest + 0x1000).is_none(),
            "another frontbuffer"
        );
        let (w, h, rgba) = gpu.take_frame(dest).expect("the resolved frame");
        assert_eq!((w, h), (32, 32));
        assert_eq!(rgba[(4 * 32 + 4) * 4..][..4], [255, 0, 0, 255]);
        assert_eq!(
            rgba[(20 * 32 + 20) * 4..][..4],
            [0, 0, 0, 255],
            "opaque for display"
        );
    }

    #[test]
    fn an_rgba8_resolve_over_several_tile_bands_lands_where_the_reference_encoder_puts_it() {
        let mem = GuestMemory::new().expect("guest memory");
        let dest = mem.alloc_physical(0x10_0000, 0x1000).expect("dest");
        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[RB_COPY_DEST_BASE] = GuestMemory::virtual_to_physical(dest);
        r[RB_COPY_DEST_PITCH] = 128 | 128 << 16;
        r[RB_COPY_DEST_INFO] = 6 << 7 | 1 << 24 | 2; // k_8_8_8_8, swap, 8in32
        let rect = [0, 8, 96, 80];
        let (w, h) = (96u32, 72u32);
        let bytes: Vec<u8> = (0..w * h * 4).map(|i| (i * 7 % 251) as u8).collect();
        assert!(write_resolve(&mem, &r, rect, Texels::Rgba8(&bytes)));
        for (i, s) in bytes.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (i as u32 % w, rect[1] + i as u32 / w);
            let want = dest_pixel(6, s.map(|v| f32::from(v) / 255.0), 1.0, true, 2, 4);
            let got = mem.read_bytes(dest + crate::texture::tiled_2d(x, y, 128, 2), 4);
            assert_eq!(got, want[..4], "pixel ({x}, {y})");
        }
    }

    #[test]
    fn sixteen_bit_channels_are_written_as_a_texture_reads_them() {
        // k_16, k_16_16 and k_16_16_16_16: as many bytes per pixel as `TextureFetch` reads, and
        // the same values back.
        let c = [0.25f32, 0.5, 0.75, 1.0];
        let mem = GuestMemory::new().expect("guest memory");
        let dest = mem.alloc_physical(0x10_0000, 0x1000).expect("dest");
        for (format, want) in [
            (24, [64, 64, 64, 64]),
            (25, [64, 128, 128, 128]),
            (26, [64, 128, 191, 255]),
        ] {
            let phys = GuestMemory::virtual_to_physical(dest);
            let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
            r[RB_COPY_DEST_BASE] = phys;
            r[RB_COPY_DEST_PITCH] = 64 | 64 << 16;
            r[RB_COPY_DEST_INFO] = format << 7 | 1; // 8in16
            assert!(
                write_resolve(&mem, &r, [0, 0, 64, 64], Texels::Float(&[c; 64 * 64])),
                "format {format}"
            );
            let t = TextureFetch::decode([
                2 | 2 << 22 | 1 << 31,
                format | 1 << 6 | phys,
                63 | 63 << 13,
                0x688 << 1,
                0,
                1 << 9,
            ]);
            let data = mem.read_bytes(dest, t.guest_extent().expect("size"));
            let rgba = texture::to_rgba8(&data, &t).expect("readable format");
            for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
                assert!(
                    px.iter().zip(want).all(|(&g, w)| g.abs_diff(w) <= 1),
                    "format {format} pixel {i}: {px:?}"
                );
            }
        }
    }

    #[test]
    fn the_8888_resolve_fast_path_gives_the_float_path_bytes() {
        for s in [[0u8, 0, 0, 0], [255, 128, 7, 200], [1, 2, 3, 4]] {
            for swap in [false, true] {
                for endian in 0..=3 {
                    let t = s.map(|v| f32::from(v) / 255.0);
                    assert_eq!(
                        order_8888(swap, endian).map(|k| s[k]),
                        dest_pixel(6, t, 1.0, swap, endian, 4)[..4],
                        "{s:?} swap {swap} endian {endian}"
                    );
                }
            }
        }
    }

    /// Draws a red triangle (0, 0) (s, 0) (0, s) in pixels on `surface` (`RB_SURFACE_INFO`), EDRAM
    /// base 0, then resolves 32x32 pixels of the 1x pitch-64 surface at base 0 to a tiled 8888
    /// texture. Returns the renderer, the guest memory and the texture's physical address; `None`
    /// without a GPU.
    fn draw_and_resolve(surface: u32, s: f32) -> Option<(XenosRenderer, GuestMemory, u32)> {
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return None;
        };
        gpu.write_one_offs = false;
        let mem = GuestMemory::new().expect("guest memory");
        let phys = |va: u32| GuestMemory::virtual_to_physical(va);
        // Vertex: position (pixels) then color.
        let vb = mem.alloc_physical(0x1000, 0x1000).expect("vb");
        let tri = [[0.0, 0.0], [s, 0.0], [0.0, s]];
        for (i, p) in tri.iter().enumerate() {
            let v = [p[0], p[1], 0.0, 1.0, 1.0, 0.0, 0.0, 1.0f32];
            for (j, f) in v.iter().enumerate() {
                mem.write_be_u32(vb + ((i * 8 + j) * 4) as u32, f.to_bits());
            }
        }
        let rect = mem.alloc_physical(0x1000, 0x1000).expect("rect");
        for (i, f) in [0.0f32, 0.0, 32.0, 0.0, 32.0, 32.0].iter().enumerate() {
            mem.write_be_u32(rect + (i * 4) as u32, f.to_bits());
        }
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");

        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[0x2000] = surface; // RB_SURFACE_INFO
        r[0x2001] = 0; // RB_COLOR_INFO: base 0, k_8_8_8_8
        r[0x2104] = 0xF; // RB_COLOR_MASK
        r[0x2201] = 1 | 1 << 16; // RB_BLENDCONTROL0: one/zero, add
        r[0x2082] = 64 | 64 << 16; // window scissor BR
        r[0x200F] = 8192 | 8192 << 16; // screen scissor BR
        r[0x2302] = 1; // OpenGL pixel centers
        r[0x2202] = 7; // RB_COLORCONTROL: alpha func always
        r[0x4800] = phys(vb) | 3; // vf0: vertex, address
        r[0x4801] = 2 | 24 << 2; // 8in32, 24 dwords
        let vs = shader(
            4,
            0b0101,
            &[vfetch(1, 8, 0), vfetch(2, 8, 4), mov(62, 1), mov(0, 2)],
        );
        let ps = shader(1, 0, &[mov(0, 0)]);

        r[0x2208] = 4; // RB_MODECONTROL: color + depth
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 4,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );

        r[0x2208] = 6; // copy
        r[0x2000] = 64; // RB_SURFACE_INFO: pitch 64, 1x
        r[0x4800] = phys(rect) | 3;
        r[0x4801] = 2 | 6 << 2;
        r[0x2318] = 1 << 20; // RB_COPY_CONTROL: convert from RT0
        r[0x2319] = phys(dest); // RB_COPY_DEST_BASE
        r[0x231A] = 64 | 64 << 16; // RB_COPY_DEST_PITCH
        r[0x231B] = 6 << 7; // RB_COPY_DEST_INFO: k_8_8_8_8, no swap, no endian
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );

        let dest_phys = phys(dest);
        Some((gpu, mem, dest_phys))
    }

    /// The 4 guest bytes of texel (x, y) of the pitch-64 tiled 8888 texture at `phys`.
    fn texel_at(mem: &GuestMemory, phys: u32, x: u32, y: u32) -> Vec<u8> {
        mem.read_bytes(
            mem.physical_to_virtual(phys) + crate::texture::tiled_2d(x, y, 64, 2),
            4,
        )
    }

    /// A renderer with a triangle of `s` pixels at (`x`, 0) in a vertex buffer of `words` dwords, and
    /// the registers that draw it on a pitch-64 surface: `(gpu, mem, vb, registers, vs, ps)`.
    #[allow(clippy::type_complexity)]
    fn triangle_rig(
        x: f32,
        s: f32,
        words: u32,
    ) -> Option<(
        XenosRenderer,
        GuestMemory,
        u32,
        Vec<u32>,
        Vec<u32>,
        Vec<u32>,
    )> {
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return None;
        };
        gpu.write_one_offs = false;
        let mem = GuestMemory::new().expect("guest memory");
        let vb = mem.alloc_physical(words * 4, 0x1000).expect("vb");
        for (i, p) in [[x, 0.0], [x + s, 0.0], [x, s]].iter().enumerate() {
            let v = [p[0], p[1], 0.0, 1.0, 1.0, 0.0, 0.0, 1.0f32];
            for (j, f) in v.iter().enumerate() {
                mem.write_be_u32(vb + ((i * 8 + j) * 4) as u32, f.to_bits());
            }
        }
        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[0x2000] = 64;
        r[0x2104] = 0xF;
        r[0x2201] = 1 | 1 << 16;
        r[0x2082] = 64 | 64 << 16;
        r[0x200F] = 8192 | 8192 << 16;
        r[0x2302] = 1;
        r[0x2202] = 7;
        r[0x2208] = 4;
        r[0x4800] = GuestMemory::virtual_to_physical(vb) | 3;
        r[0x4801] = 2 | words << 2;
        // Writing r0 (not an export: bit 15 off) before the fetches leaves them without a slice,
        // so the whole buffer goes up.
        let mut r0_write = mov(0, 0);
        r0_write[0] &= !(1 << 15);
        let vs = shader(
            5,
            0b01_0100,
            &[
                r0_write,
                vfetch(1, 8, 0),
                vfetch(2, 8, 4),
                mov(62, 1),
                mov(0, 2),
            ],
        );
        let ps = shader(1, 0, &[mov(0, 0)]);
        Some((gpu, mem, vb, r, vs, ps))
    }

    /// Resolves `rect` of the pitch-64 surface to the pitch-64 8888 texture at `base`.
    fn resolve_rect_to(
        gpu: &mut XenosRenderer,
        mem: &GuestMemory,
        r: &[u32],
        shaders: (&[u32], &[u32]),
        rect: [f32; 4],
        dest: (u32, u32),
    ) {
        resolve_rect_from(gpu, mem, r, shaders, 0, rect, dest);
    }

    /// `source`: 0 for the first colour target, 4 for depth.
    fn resolve_rect_from(
        gpu: &mut XenosRenderer,
        mem: &GuestMemory,
        r: &[u32],
        (vs, ps): (&[u32], &[u32]),
        source: u32,
        rect: [f32; 4],
        (base, info): (u32, u32),
    ) {
        let va = mem.alloc_physical(0x1000, 0x1000).expect("rect");
        let corners = [rect[0], rect[1], rect[2], rect[1], rect[2], rect[3]];
        for (i, f) in corners.iter().enumerate() {
            mem.write_be_u32(va + (i * 4) as u32, f.to_bits());
        }
        let mut r = r.to_vec();
        r[0x2208] = 6;
        r[0x4800] = GuestMemory::virtual_to_physical(va) | 3;
        r[0x4801] = 2 | 6 << 2;
        r[0x2318] = source | 1 << 20;
        r[0x2319] = base;
        r[0x231A] = 64 | 64 << 16;
        r[0x231B] = info;
        let call = DrawCall {
            prim: 8,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, mem, &call, vs, ps);
    }

    #[test]
    fn unchanged_vertices_stay_on_the_gpu_between_batches() {
        let words = 4000 * 8;
        let Some((mut gpu, mem, vb, r, vs, ps)) = triangle_rig(0.0, 16.0, words) else {
            return;
        };
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        let mut uploaded = Vec::new();
        for _ in 0..4 {
            gpu.draw(&r, &mem, &call, &vs, &ps);
            gpu.flush();
            uploaded.push(gpu.stats.vertex_bytes / u64::from(words * 4));
        }
        assert_eq!(uploaded, [1, 2, 2, 2], "seen twice alike: kept");
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(dest);
        let whole = [0.0, 0.0, 32.0, 32.0];
        resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), whole, (dest, 6 << 7));
        gpu.sync_resolves(&mem);
        assert_eq!(texel_at(&mem, dest, 4, 4), [255, 0, 0, 255]);

        // In the next frame the game rewrites the buffer: green from now on.
        gpu.stats.swaps += 1;
        for i in 0..3 {
            mem.write_be_u32(vb + (i * 8 + 4) * 4, 0);
            mem.write_be_u32(vb + (i * 8 + 5) * 4, 1.0f32.to_bits());
        }
        gpu.draw(&r, &mem, &call, &vs, &ps);
        resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), whole, (dest, 6 << 7));
        gpu.sync_resolves(&mem);
        assert_eq!(texel_at(&mem, dest, 4, 4), [0, 255, 0, 255]);
    }

    #[test]
    fn the_pipelines_of_the_last_run_are_ready_before_the_first_draw() {
        let path = std::env::temp_dir().join(format!("xenrust-pipes-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let Some((mut gpu, mem, _, r, vs, ps)) = triangle_rig(0.0, 16.0, 24) else {
            return;
        };
        assert_eq!(gpu.remember_pipelines(&path).expect("new file"), 0);
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        gpu.flush();
        let compiled = gpu.cache_sizes();
        drop(gpu);
        let mut gpu = XenosRenderer::new().expect("renderer");
        assert_eq!(gpu.remember_pipelines(&path).expect("read"), compiled.1);
        assert_eq!(gpu.cache_sizes(), compiled, "prepared without a draw");
        assert!(gpu.pipelines.values().all(|p| p.wait().is_some()));
        gpu.draw(&r, &mem, &call, &vs, &ps);
        gpu.flush();
        assert_eq!(
            gpu.cache_sizes(),
            compiled,
            "and they are the ones the draw needs"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn what_stays_the_same_for_long_is_sampled_and_still_watched() {
        let mem = GuestMemory::new().expect("guest memory");
        let (va, len) = (
            mem.alloc_physical(0x1_0000, 0x1000).expect("data"),
            0x1_0000,
        );
        let mut seen = Watched::default();
        assert!(!seen.unchanged(&mem, va, len, 0, true), "never seen");
        let mut frame = 1;
        for _ in 0..Watched::TRUSTED + 8 {
            assert!(seen.unchanged(&mem, va, len, frame, true));
            frame += 1;
        }
        // Between two sampled lines: seen within eight frames.
        mem.write_u8(va + 1000, 1);
        let late = (0..8).take_while(|n| seen.unchanged(&mem, va, len, frame + n, true));
        assert!(late.count() < 8);
        assert_eq!(seen.same, 0, "no longer trusted");
        mem.write_u8(va + 1000, 2);
        assert!(
            !seen.unchanged(&mem, va, len, frame, true),
            "read whole again"
        );
    }

    #[test]
    fn unchanged_indices_stay_on_the_gpu_between_batches() {
        let Some((mut gpu, mem, _, r, vs, ps)) = triangle_rig(0.0, 16.0, 24) else {
            return;
        };
        // 99 indices: the triangle, then nothing (the same vertex three times).
        let ib = mem.alloc_physical(0x1000, 0x1000).expect("ib");
        let put = |three: [u32; 3]| {
            let all: Vec<u8> = (three.iter().copied().chain([0; 96]))
                .flat_map(|i| (i as u16).to_be_bytes())
                .collect();
            mem.write_bytes(ib, &all).expect("indices");
        };
        put([0, 1, 2]);
        let call = DrawCall {
            prim: 4,
            count: 99,
            index: IndexSource::Dma {
                phys: GuestMemory::virtual_to_physical(ib),
                wide: false,
                endian: 1,
            },
        };
        let mut sent = Vec::new();
        for _ in 0..4 {
            gpu.draw(&r, &mem, &call, &vs, &ps);
            gpu.flush();
            sent.push(gpu.stats.list_words / 99);
        }
        assert_eq!(sent, [1, 2, 2, 2], "seen twice alike: kept");
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(dest);
        let whole = [0.0, 0.0, 32.0, 32.0];
        resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), whole, (dest, 6 << 7));
        gpu.sync_resolves(&mem);
        assert_eq!(texel_at(&mem, dest, 4, 4), [255, 0, 0, 255]);

        // New indices in the same place, in the next frame: an empty triangle.
        put([0, 0, 0]);
        gpu.stats.swaps += 1;
        gpu.draw(&r, &mem, &call, &vs, &ps);
        assert_eq!(gpu.stats.list_words / 99, 3, "made again");
    }

    /// Draws the rig's three vertices as primitives of type `prim` and returns the picture.
    fn draw_as(prim: u32, set: &[(usize, u32)]) -> Option<impl Fn(u32, u32) -> Vec<u8> + use<>> {
        let (mut gpu, mem, _, mut r, vs, ps) = triangle_rig(16.0, 16.0, 24)?;
        r[PA_SU_SC_MODE_CNTL] = 2; // culls back faces: points and lines have none
        set.iter().for_each(|&(i, v)| r[i] = v);
        let call = DrawCall {
            prim,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(dest);
        let whole = [0.0, 0.0, 64.0, 64.0];
        resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), whole, (dest, 6 << 7));
        gpu.sync_resolves(&mem);
        Some(move |x, y| texel_at(&mem, dest, x, y))
    }

    #[test]
    fn rectangles_are_drawn_both_ways_round_and_triangles_one() {
        // Kinect Party draws its whole picture through rectangles whose corners run "backwards".
        // (28, 12) is in the rectangle's half without a vertex, (20, 4) in the triangle.
        let drawn = |prim, faces, (x, y)| {
            draw_as(prim, &[(PA_SU_SC_MODE_CNTL, faces)]).map(|at| at(x, y)[0] == 255)
        };
        let Some(front) = drawn(4, 2, (20, 4)) else {
            return;
        };
        // The same three vertices with front faces culled, then with the other way round as front.
        assert_eq!(drawn(4, 1, (20, 4)), Some(!front));
        assert_eq!(drawn(4, 2 | 4, (20, 4)), Some(!front));
        assert_eq!(drawn(4, 0, (20, 4)), Some(true));
        for faces in [0, 1, 2, 1 | 4, 2 | 4] {
            assert_eq!(drawn(8, faces, (28, 12)), Some(true), "faces {faces}");
        }
    }

    #[test]
    fn points_are_squares_of_the_register_s_size() {
        // Half sizes of 4 x 2 pixels around (16, 0), (32, 0) and (16, 16).
        let size = (PA_SU_POINT_SIZE, 64 << 16 | 32);
        let Some(at) = draw_as(1, &[size]) else {
            return;
        };
        for (x, y, red) in [
            (16, 16, true),
            (12, 14, true),
            (19, 17, true),
            (20, 16, false),
            (16, 18, false),
            (11, 16, false),
            (34, 1, true),
        ] {
            assert_eq!(at(x, y)[0] == 255, red, "({x}, {y})");
        }
    }

    #[test]
    fn a_point_s_pixels_know_their_place_in_it() {
        let set = [
            (PA_SU_POINT_SIZE, 64 << 16 | 64),
            (SQ_PROGRAM_CNTL, 1 << 18),
            (SQ_CONTEXT_MISC, 0), // the parameter replaces r0, the color shown
        ];
        let Some(at) = draw_as(1, &set) else {
            return;
        };
        // An 8 x 8 square from (12, 12): x fills red, y is negative on points, then the place.
        assert_eq!(at(12, 12), [255, 0, 16, 16]);
        assert_eq!(at(19, 12), [255, 0, 239, 16]);
        assert_eq!(at(12, 19), [255, 0, 16, 239]);
    }

    #[test]
    fn a_pixel_shader_s_loop_runs_as_often_as_its_constant_says() {
        // loop i0 (to 3 when it runs no time); exec: r5 = r5 + c0; endloop (back to 1);
        // exece: oC0 = r5.
        let cfs: [(u32, u32); 4] = [
            (3, 7 << 12),
            (2 | 1 << 12, 1 << 12),
            (1, 8 << 12),
            (3 | 1 << 12, 2 << 12),
        ];
        let mut ps = Vec::new();
        for pair in cfs.chunks(2) {
            let ((lo0, hi0), (lo1, hi1)) = (pair[0], pair[1]);
            ps.extend([lo0, hi0 | lo1 << 16, lo1 >> 16 | hi1 << 16]);
        }
        ps.extend([5 | 0b1111 << 16 | 50 << 26, 0, 5 << 16 | 1 << 31]);
        ps.extend(mov(0, 5));
        for (times, color) in [(0, [0; 4]), (1, [51, 0, 0, 51]), (4, [204, 0, 0, 204])] {
            let Some((mut gpu, mem, _, mut r, vs, _)) = triangle_rig(16.0, 16.0, 24) else {
                return;
            };
            for i in [0, 3] {
                r[ALU_CONSTS + 256 * 4 + i] = 0.2f32.to_bits();
            }
            r[LOOP_CONSTS] = times | 1 << 16;
            let call = DrawCall {
                prim: 4,
                count: 3,
                index: IndexSource::Auto,
            };
            gpu.draw(&r, &mem, &call, &vs, &ps);
            let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
            let dest = GuestMemory::virtual_to_physical(dest);
            let whole = [0.0, 0.0, 64.0, 64.0];
            resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), whole, (dest, 6 << 7));
            gpu.sync_resolves(&mem);
            assert_eq!(texel_at(&mem, dest, 20, 4), color, "{times} times");
        }
    }

    #[test]
    fn a_line_strip_joins_its_vertices() {
        // Two pixels wide: (16, 0) to (32, 0) to (16, 16).
        let Some(at) = draw_as(3, &[(PA_SU_LINE_CNTL, 16)]) else {
            return;
        };
        for (x, y, red) in [
            (20, 0, true),
            (24, 7, true),
            (23, 8, true),
            (20, 4, false),
            (16, 8, false),
            (28, 10, false),
        ] {
            assert_eq!(at(x, y)[0] == 255, red, "({x}, {y})");
        }
    }

    #[test]
    fn a_resolve_to_one_byte_texels_stays_on_the_gpu() {
        let Some((mut gpu, mem, vb, r, vs, ps)) = triangle_rig(0.0, 16.0, 24) else {
            return;
        };
        for i in 0..3 {
            for (c, v) in [0.25f32, 0.5, 0.75].iter().enumerate() {
                mem.write_be_u32(vb + (i * 8 + 4 + c as u32) * 4, v.to_bits());
            }
        }
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        for swap in [0, 1 << 24] {
            let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
            let dest = GuestMemory::virtual_to_physical(dest);
            let whole = [0.0, 0.0, 32.0, 32.0];
            let target = (dest, 2 << 7 | swap);
            resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), whole, target);
            // x to red, zero, one, w to alpha.
            let fetch = [
                (1 << 31) | (2 << 22),
                dest | 2,
                31 | (31 << 13),
                (4 << 3 | 5 << 6 | 3 << 9) << 1,
                0,
                1 << 9,
            ];
            assert!(gpu.resolved.contains_key(&dest), "kept on the GPU");
            let on_gpu = gpu.texels(&mem, fetch).expect("sampled on the GPU");
            gpu.sync_resolves(&mem);
            gpu.resolved.clear();
            let from_memory = gpu.texels(&mem, fetch).expect("from memory");
            let differs = (0..on_gpu.len()).find(|&i| on_gpu[i] != from_memory[i]);
            assert_eq!(
                differs.map(|i| (i / 4 % 32, i / 128, on_gpu[i], from_memory[i])),
                None
            );
            let red = if swap == 0 { 64 } else { 191 };
            assert_eq!(on_gpu[(4 * 32 + 4) * 4..][..4], [red, 0, 255, red]);
        }
    }

    #[test]
    fn a_smaller_resolve_leaves_the_rest_of_the_one_before_it() {
        let Some((mut gpu, mem, _vb, r, vs, ps)) = triangle_rig(0.0, 60.0, 24) else {
            return;
        };
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let dest = mem.alloc_physical(0x8000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(dest);
        let shaders = (&vs[..], &ps[..]);
        let mut seen = Vec::new();
        for readback in [true, false] {
            gpu.readback_resolves = readback;
            mem.write_bytes(mem.physical_to_virtual(dest), &[0x5A; 0x8000])
                .expect("write");
            let to = (dest, 6 << 7);
            resolve_rect_to(&mut gpu, &mem, &r, shaders, [0.0, 0.0, 64.0, 64.0], to);
            // From further down and to the right on the render target.
            let to = (dest - texture::tiled_2d(32, 32, 64, 2), 6 << 7);
            resolve_rect_to(&mut gpu, &mem, &r, shaders, [32.0, 32.0, 64.0, 64.0], to);
            let f = fetch_8888(dest, 64, 64, 64, 0, IDENTITY);
            seen.push(gpu.texels(&mem, f).expect("sampled"));
        }
        assert!(seen[0] == seen[1], "the same as when both go to memory");
    }

    #[test]
    fn resolves_that_leave_parts_of_older_ones_end_up_in_memory_in_order() {
        let Some((mut gpu, mem, _vb, r, vs, ps)) = triangle_rig(0.0, 60.0, 24) else {
            return;
        };
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let va = mem.alloc_physical(0x8000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(va);
        let mut seen = Vec::new();
        let mut most = 0;
        for readback in [true, false] {
            gpu.readback_resolves = readback;
            mem.write_bytes(va, &[0x5A; 0x8000]).expect("write");
            // Each narrower and higher than the one before, so none covers another; more of them
            // than stay on the GPU.
            for base in [dest, dest + 0x4000] {
                for k in 0..8 {
                    let rect = [0.0, 0.0, 64.0 - 8.0 * k as f32, 8.0 + 8.0 * k as f32];
                    // Red and blue change places each time, so the order shows.
                    let swap = (k % 2) << 24;
                    let to = (base, 6 << 7 | swap);
                    resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), rect, to);
                    most = most.max(gpu.under.len());
                }
            }
            // The end of the first surface only: the older ones below its last one go first.
            let f = fetch_8888(dest + 0x2000, 64, 32, 64, 0, IDENTITY);
            let end = gpu.texels(&mem, f).expect("sampled");
            gpu.write_pending_resolves(&mem, None);
            assert!(gpu.under.is_empty());
            let mut bytes = vec![0; 0x8000];
            mem.read_bytes_into(va, &mut bytes);
            seen.push((end, bytes));
        }
        assert_eq!(most, MAX_UNDER);
        assert!(seen[0].0 == seen[1].0, "the end");
        assert!(seen[0].1 == seen[1].1, "all of it");
    }

    #[test]
    fn what_a_resolve_leaves_of_older_ones_reaches_memory() {
        let Some((mut gpu, mem, _vb, r, vs, ps)) = triangle_rig(0.0, 60.0, 24) else {
            return;
        };
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let va = mem.alloc_physical(0x8000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(va);
        // Origin on the render target, size and format; `SWAP` for red and blue the other way.
        const SWAP: u32 = 1 << 24;
        let all = (0, 64, 64, 6 << 7);
        let cases = [
            // The end that is read belongs to the newer one, but the older goes first.
            (vec![(0, 64, 32, 6 << 7), (0, 32, 64, 6 << 7 | SWAP)], false),
            // The oldest is written for the read, under one that waits below the last.
            (
                vec![all, (0, 64, 32, 6 << 7 | SWAP), (0, 64, 16, 6 << 7)],
                false,
            ),
            // The end is only in the older one.
            (vec![all, (0, 32, 32, 6 << 7 | SWAP)], false),
            // The last one is written to memory at once.
            (vec![all, (0, 32, 32, 6 << 7 | SWAP)], true),
            // The same size in texels, but a quarter of the bytes.
            (vec![(32, 32, 32, 6 << 7), (0, 32, 32, 2 << 7)], false),
        ];
        for (i, (steps, last_at_once)) in cases.iter().enumerate() {
            let mut seen = Vec::new();
            for readback in [true, false] {
                gpu.sync_resolves(&mem);
                mem.write_bytes(va, &[0x5A; 0x8000]).expect("write");
                gpu.cpu_epoch += 1;
                let end = fetch_8888(dest + 0x2000, 64, 32, 64, 0, IDENTITY);
                let _ = gpu.texels(&mem, end);
                for (k, &(from, w, h, info)) in steps.iter().enumerate() {
                    gpu.readback_resolves = readback || *last_at_once && k + 1 == steps.len();
                    let to = (dest - texture::tiled_2d(from, from, 64, 2), info);
                    let rect = [from, from, from + w, from + h].map(|v| v as f32);
                    resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), rect, to);
                }
                assert_eq!(gpu.under.is_empty(), readback || *last_at_once, "case {i}");
                let end = gpu.texels(&mem, end).expect("sampled");
                gpu.sync_resolves(&mem);
                let mut bytes = vec![0; 0x8000];
                mem.read_bytes_into(va, &mut bytes);
                seen.push((end, bytes));
            }
            assert!(seen[0].0 == seen[1].0, "case {i}: the end");
            assert!(seen[0].1 == seen[1].1, "case {i}: all of it");
        }
    }

    #[test]
    fn a_newer_part_of_a_kept_resolve_shows_in_it_and_reaches_memory() {
        let Some((mut gpu, mem, _vb, r, vs, ps)) = triangle_rig(0.0, 60.0, 24) else {
            return;
        };
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let va = mem.alloc_physical(0x8000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(va);
        // The top right quarter comes from the same place on the render target, which is
        // written to memory at once, or from its origin, which stays on the GPU.
        for from in [0, 32] {
            let mut seen = Vec::new();
            for readback in [true, false] {
                gpu.sync_resolves(&mem);
                gpu.readback_resolves = readback;
                mem.write_bytes(va, &[0x5A; 0x8000]).expect("write");
                let whole = [0.0, 0.0, 64.0, 64.0];
                resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), whole, (dest, 6 << 7));
                let f = fetch_8888(dest, 64, 64, 64, 0, IDENTITY);
                let before = gpu.texels(&mem, f).expect("sampled");
                let part = [from, 0, from + 32, 32].map(|v| v as f32);
                let to = dest + 0x1000 - texture::tiled_2d(from, 0, 64, 2);
                let info = 6 << 7 | 1 << 24; // red and blue swapped
                resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), part, (to, info));
                let after = gpu.texels(&mem, f).expect("sampled");
                gpu.sync_resolves(&mem);
                let mut bytes = vec![0; 0x8000];
                mem.read_bytes_into(va, &mut bytes);
                assert!(
                    gpu.texels(&mem, f).expect("sampled") == after,
                    "from {from}: later"
                );
                seen.push((before, after, bytes));
            }
            assert!(seen[0].0 == seen[1].0, "from {from}: before");
            assert!(seen[0].1 == seen[1].1, "from {from}: with the part");
            assert!(seen[0].2 == seen[1].2, "from {from}: in memory");
        }
        // Another one beside it changes nothing.
        let left = [0.0, 0.0, 32.0, 64.0];
        for to in [dest, dest + 0x1000] {
            resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), left, (to, 6 << 7));
        }
        let f = fetch_8888(dest, 32, 64, 64, 0, IDENTITY);
        assert!(gpu.texels(&mem, f).is_some());
        assert!(gpu.resolved[&dest].pending, "not read back");
    }

    #[test]
    fn a_part_of_a_kept_resolve_is_copied_into_it_on_the_gpu() {
        let Some((mut gpu, mem, vb, mut r, vs, ps)) = triangle_rig(0.0, 60.0, 24) else {
            return;
        };
        for i in 0..3 {
            mem.write_be_u32(vb + i * 32 + 8, 0.25f32.to_bits());
        }
        r[RB_DEPTH_INFO] = 0x100;
        r[RB_DEPTHCONTROL] = 2 | 4 | 7 << 4;
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let va = mem.alloc_physical(0x8000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(va);
        const SWAP: u32 = 1 << 24;
        let whole = ([0, 0, 64, 64], 0, 6 << 7);
        // Kinect Sports: all of a surface, then its lower rows once more. They begin inside a
        // tile, and come from higher up here so that they differ.
        let lower = ([0, 8, 64, 32], 0x2000, 6 << 7);
        // What is resolved (render target rectangle, where to, format), whether the game writes
        // there before the last one, and whether all of it stays on the GPU.
        let cases = [
            ("the lower rows", vec![whole, lower], false, true),
            ("twice", vec![whole, lower, lower], false, true),
            (
                "the middle of one tile",
                vec![whole, ([8, 8, 24, 24], 0x3000, 6 << 7)],
                false,
                true,
            ),
            (
                "whole tiles from elsewhere",
                vec![whole, ([32, 0, 64, 32], 0x1000, 6 << 7)],
                false,
                true,
            ),
            (
                "red and blue the other way",
                vec![whole, ([0, 8, 64, 32], 0x2000, 6 << 7 | SWAP)],
                false,
                false,
            ),
            (
                "over a newer one",
                vec![whole, ([0, 0, 64, 32], 0x2000, 6 << 7 | SWAP), lower],
                false,
                false,
            ),
            (
                "past its end",
                vec![([0, 0, 64, 48], 0, 6 << 7), lower],
                false,
                false,
            ),
            ("the game wrote there", vec![whole, lower], true, false),
        ];
        for source in [0, 4] {
            for (what, steps, written, kept) in &cases {
                let what = format!("{what}, source {source}");
                let mut seen = Vec::new();
                for readback in [true, false] {
                    gpu.sync_resolves(&mem);
                    gpu.resolved.clear();
                    gpu.readback_resolves = readback;
                    mem.write_bytes(va, &[0x5A; 0x8000]).expect("write");
                    gpu.cpu_epoch += 1;
                    let f = fetch_8888(dest, 64, 64, 64, 0, IDENTITY);
                    for (k, &(rect, to, info)) in steps.iter().enumerate() {
                        if *written && k + 1 == steps.len() {
                            mem.write_bytes(va, &[0x77; 0x8000]).expect("write");
                            gpu.cpu_epoch += 1;
                        }
                        // The texture as it was must not be taken for the new one.
                        let _ = gpu.texels(&mem, f);
                        let to = dest + to - texture::tiled_2d(rect[0] & !31, 0, 64, 2);
                        let rect = rect.map(|v| v as f32);
                        let shaders = (&vs[..], &ps[..]);
                        resolve_rect_from(&mut gpu, &mem, &r, shaders, source, rect, (to, info));
                    }
                    let bytes = || {
                        let mut bytes = vec![0; 0x4000];
                        mem.read_bytes_into(va, &mut bytes);
                        bytes
                    };
                    if !readback && *kept {
                        assert!(bytes().iter().all(|&b| b == 0x5A), "{what}: not read back");
                    }
                    let shown = gpu.texels(&mem, f).expect("sampled");
                    gpu.sync_resolves(&mem);
                    seen.push((shown, bytes()));
                }
                assert!(seen[0].0 == seen[1].0, "{what}: shown");
                assert!(seen[0].1 == seen[1].1, "{what}: in memory");
            }
        }
    }

    #[test]
    fn a_resolve_that_begins_inside_a_tile_leaves_what_is_around_it() {
        let Some((mut gpu, mem, _vb, r, vs, ps)) = triangle_rig(0.0, 60.0, 24) else {
            return;
        };
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let va = mem.alloc_physical(0x8000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(va);
        for (older, newer, what) in [
            (dest, [8, 0, 40, 32], "the columns before it"),
            (dest, [0, 8, 32, 40], "the rows before it"),
            // It reaches 8 rows into the next row of tiles.
            (dest + 0x2000, [0, 8, 32, 40], "the rows after it"),
        ] {
            let mut seen = Vec::new();
            for readback in [true, false] {
                gpu.sync_resolves(&mem);
                gpu.readback_resolves = readback;
                mem.write_bytes(va, &[0x5A; 0x8000]).expect("write");
                let tile = [0.0, 0.0, 32.0, 32.0];
                resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), tile, (older, 6 << 7));
                assert_eq!(gpu.resolved.is_empty(), readback);
                let info = 6 << 7 | 1 << 24; // red and blue swapped
                let newer = newer.map(|v| v as f32);
                resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), newer, (dest, info));
                gpu.sync_resolves(&mem);
                let mut bytes = vec![0; 0x8000];
                mem.read_bytes_into(va, &mut bytes);
                seen.push(bytes);
            }
            assert!(seen[0] == seen[1], "{what}");
        }
    }

    #[test]
    fn a_resolve_covers_the_texels_it_writes_and_not_the_gaps() {
        let four = |base: u32, pitch: u32, w: u32, h: u32| (Some(2), [base, pitch, w, h]);
        let map = four(0x4000, 1024, 1024, 1024);
        let strip = four(0x4000, 256, 256, 16);
        let small = four(0x4000, 128, 128, 8);
        assert!(covers(map, strip) && covers(map, small) && covers(map, map));
        assert!(covers(strip, small), "another pitch, but the same tiles");
        assert!(!covers(strip, map) && !covers(small, strip));
        // Rows 8 to 15 of the tiles are left.
        assert!(!covers(four(0x4000, 256, 256, 8), strip));
        // The right half of each row of tiles is left.
        assert!(!covers(four(0x4000, 64, 32, 64), four(0x4000, 64, 64, 64)));
        // Further on in the surface, and before it.
        assert!(covers(map, four(0x4000 + 0x3000, 64, 64, 64)));
        assert!(!covers(map, four(0x3000, 64, 64, 64)));
        // Past its end.
        assert!(!covers(four(0x4000, 64, 64, 32), four(0x5000, 64, 64, 32)));
        // Side by side, and one inside the other.
        let left = four(0x4000, 64, 32, 64);
        assert!(!share(left, four(0x5000, 64, 32, 64)) && !share(four(0x5000, 64, 32, 64), left));
        assert!(share(map, four(0x7000, 64, 32, 64)) && share(four(0x7000, 64, 32, 64), map));
        // Tiles of other sizes: only the same surface.
        assert!(!covers(map, (Some(1), [0x4000, 1024, 32, 32])));
        assert!(covers(
            (Some(1), [0x4000, 64, 64, 64]),
            (Some(1), [0x4000, 64, 64, 32])
        ));
    }

    #[test]
    fn a_draw_writes_the_second_render_target_too() {
        let Some((mut gpu, mem, _, mut r, vs, one)) = triangle_rig(0.0, 16.0, 24) else {
            return;
        };
        let two = shader(2, 0, &[mov(0, 0), mov(1, 0)]);
        r[RB_COLOR_INFO[1]] = 0x100;
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(dest);
        let copy = |gpu: &mut XenosRenderer, r: &[u32], source| {
            let all = [0.0, 0.0, 64.0, 32.0];
            resolve_rect_from(gpu, &mem, r, (&vs, &one), source, all, (dest, 6 << 7));
            gpu.sync_resolves(&mem);
            texel_at(&mem, dest, 4, 4)
        };
        // Red in both, but only the alpha of the second is written.
        r[RB_COLOR_MASK] = 0x8F;
        r[RB_BLENDCONTROL1] = 1 | 1 << 16;
        gpu.draw(&r, &mem, &call, &vs, &two);
        assert_eq!(copy(&mut gpu, &r, 0), [255, 0, 0, 255]);
        assert_eq!(copy(&mut gpu, &r, 1), [0, 0, 0, 255]);
        // Its own blending: zero of the new, all of the old.
        r[RB_COLOR_MASK] = 0xFF;
        r[RB_BLENDCONTROL1] = 1 << 8 | 1 << 24;
        gpu.draw(&r, &mem, &call, &vs, &two);
        assert_eq!(copy(&mut gpu, &r, 1), [0, 0, 0, 255]);
        // A shader without a second colour leaves it alone, in the same batch as one with.
        r[RB_BLENDCONTROL1] = 1 | 1 << 16;
        gpu.draw(&r, &mem, &call, &vs, &two);
        r[RB_COLOR_INFO[1]] = 0x200;
        gpu.draw(&r, &mem, &call, &vs, &one);
        assert_eq!(copy(&mut gpu, &r, 1), [0; 4]);
        r[RB_COLOR_INFO[1]] = 0x100;
        assert_eq!(copy(&mut gpu, &r, 1), [255, 0, 0, 255]);
        // In a format of its own.
        r[RB_COLOR_INFO[1]] = 0x300 | 5 << 16; // k_16_16_16_16
        gpu.draw(&r, &mem, &call, &vs, &two);
        assert_eq!(copy(&mut gpu, &r, 1), [255, 0, 0, 255]);
        // At the place of the first one: only the first is drawn.
        r[RB_COLOR_INFO[0]] = 0x400;
        r[RB_COLOR_INFO[1]] = 0x400;
        gpu.draw(&r, &mem, &call, &vs, &two);
        assert_eq!(copy(&mut gpu, &r, 0), [255, 0, 0, 255]);
    }

    #[test]
    fn a_resolve_away_from_the_origin_stays_on_the_gpu() {
        let Some((mut gpu, mem, _, r, vs, ps)) = triangle_rig(32.0, 16.0, 24) else {
            return;
        };
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(dest);
        // D3D moves the base back so that the rectangle's own corner lands on the texture's.
        let base = dest - texture::tiled_2d(32, 0, 64, 2);
        let right = [32.0, 0.0, 64.0, 32.0];
        resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), right, (base, 6 << 7));
        assert_eq!(texel_at(&mem, dest, 4, 4), [0; 4], "not written yet");
        assert!(gpu.resolved.contains_key(&dest), "kept for the texture");
        gpu.sync_resolves(&mem);
        assert_eq!(texel_at(&mem, dest, 4, 4), [255, 0, 0, 255]);
        assert_eq!(texel_at(&mem, dest, 20, 20), [0; 4]);
    }

    #[test]
    fn resolves_that_hold_parts_of_a_texture_are_drawn_over_it() {
        const BYTES: u32 = 4 * 8192;
        // The depth buffer as 24 bits, and as 20e4 floats.
        for (depth_info, depth_format) in [(0x100, 22), (0x100 | 1 << 16, 23)] {
            let Some((mut gpu, mem, _vb, mut r, vs, ps)) = triangle_rig(0.0, 27.0, 24) else {
                return;
            };
            if !(gpu.device.features()).contains(wgpu::Features::FLOAT32_FILTERABLE) {
                return;
            }
            let call = DrawCall {
                prim: 4,
                count: 3,
                index: IndexSource::Auto,
            };
            r[RB_DEPTH_INFO] = depth_info;
            // Always drawn, and depth and stencil written.
            r[RB_DEPTHCONTROL] = 1 | 2 | 4 | 7 << 4 | 7 << 8 | 2 << 14;
            r[RB_STENCILREFMASK] = 0x00FF_FFA5;
            gpu.draw(&r, &mem, &call, &vs, &ps);
            let dest = mem.alloc_physical(BYTES, 0x1000).expect("dest");
            let dest = GuestMemory::virtual_to_physical(dest);
            let va = mem.physical_to_virtual(dest);
            let fetch = |format: u32, pitch: u32, w: u32, h: u32, swizzle: u32| {
                [
                    1 << 31 | (pitch / 32) << 22,
                    dest | format,
                    (w - 1) | (h - 1) << 13,
                    swizzle << 1,
                    0,
                    1 << 9,
                ]
            };
            let fetches = [
                fetch(6, 64, 32, 128, 0x688),
                fetch(6, 128, 128, 64, 0x60A), // blue and red swapped
                fetch(6, 96, 70, 60, 0x688),
                fetch(22, 128, 128, 64, 0x688),
                fetch(23, 64, 64, 100, 0x688),
            ];
            let shaders = (&vs[..], &ps[..]);
            let mut seen = Vec::new();
            for readback in [true, false] {
                gpu.readback_resolves = readback;
                mem.write_bytes(va, &[0x5A; BYTES as usize]).expect("write");
                // Four below each other in a surface 64 texels wide: the second is the depth, the
                // third another part of the triangle with red and blue swapped.
                for (k, source, x, info) in [
                    (0, 0, 0, 6 << 7),
                    (1, 4, 0, depth_format << 7),
                    (2, 0, 32, 6 << 7 | 1 << 24),
                    (3, 0, 0, 6 << 7),
                ] {
                    let at = dest + k * 8192 - texture::tiled_2d(x, 0, 64, 2);
                    let rect = [x as f32, 0.0, x as f32 + 32.0, 32.0];
                    resolve_rect_from(&mut gpu, &mem, &r, shaders, source, rect, (at, info));
                }
                assert_eq!(gpu.resolved.len(), if readback { 0 } else { 4 });
                seen.push(fetches.map(|f| {
                    let texels = gpu.texels(&mem, f).expect("sampled");
                    assert!(texels == gpu.texels(&mem, f).expect("sampled"), "again");
                    decode_texels(&texels, gpu.textures[&f].target.tex.format())
                }));
                assert!(gpu.resolved.values().all(|r| r.pending), "not read back");
            }
            for (k, (a, b)) in seen[0].iter().zip(&seen[1]).enumerate() {
                assert_eq!(a.len(), b.len());
                for (i, (a, b)) in a.iter().zip(b).enumerate() {
                    assert!(
                        (0..4).all(|c| (a[c] - b[c]).abs() <= 1e-6),
                        "{depth_format}, fetch {k} texel {i}: {a:?} in memory, {b:?} drawn over it"
                    );
                }
            }
            // A newer resolve in the same place is drawn there too.
            let before = gpu.texels(&mem, fetches[0]).expect("sampled");
            let other = [32.0, 0.0, 64.0, 32.0];
            let at = dest - texture::tiled_2d(32, 0, 64, 2);
            resolve_rect_to(&mut gpu, &mem, &r, shaders, other, (at, 6 << 7));
            let after = gpu.texels(&mem, fetches[0]).expect("sampled");
            assert_ne!(before[..4096], after[..4096]);
            assert_eq!(before[4096..], after[4096..]);
        }
    }

    #[test]
    fn a_kept_resolve_in_a_texture_does_not_hide_a_newer_one_below_it() {
        let Some((mut gpu, mem, _vb, r, vs, ps)) = triangle_rig(0.0, 60.0, 24) else {
            return;
        };
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let va = mem.alloc_physical(0x8000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(va);
        let to = |gpu: &mut XenosRenderer, x: u32, at: u32| {
            let rect = [x, 0, x + 32, 32].map(|v| v as f32);
            let corner = texture::tiled_2d(x, 0, 64, 2);
            resolve_rect_to(gpu, &mem, &r, (&vs, &ps), rect, (at - corner, 6 << 7));
        };
        let mut seen = Vec::new();
        for readback in [true, false] {
            gpu.readback_resolves = readback;
            mem.write_bytes(va, &[0x5A; 0x8000]).expect("write");
            // A texture of two halves: the lower one stays, the upper one is replaced after the
            // texture has been used.
            to(&mut gpu, 0, dest);
            to(&mut gpu, 0, dest + 0x2000);
            let f = fetch_8888(dest, 64, 64, 64, 0, IDENTITY);
            let before = gpu.texels(&mem, f).expect("sampled");
            to(&mut gpu, 32, dest);
            let after = gpu.texels(&mem, f).expect("sampled");
            assert!(before != after, "the newer one shows");
            seen.push((before, after));
        }
        assert!(seen[0] == seen[1], "the same as when both go to memory");
    }

    #[test]
    fn a_texture_is_looked_up_again_after_a_resolve_or_a_hand_over() {
        let Some((mut gpu, mem, _vb, r, vs, ps)) = triangle_rig(0.0, 27.0, 24) else {
            return;
        };
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let va = mem.alloc_physical(0x4000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(va);
        let part = [0.0, 0.0, 32.0, 32.0];
        let to = (dest + 0x2000, 6 << 7);
        resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), part, to);
        // A texture with a kept resolve in it: every look-up has much to compare.
        let f = fetch_8888(dest, 64, 64, 64, 0, IDENTITY);
        let before = gpu.texels(&mem, f).expect("sampled");
        assert_eq!(gpu.views.len(), 1);
        assert!(gpu.texels(&mem, f).expect("sampled") == before);
        // One more resolve into it, in the same hand-over.
        let looks = gpu.looks;
        resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), part, (dest, 6 << 7));
        gpu.looks = looks;
        assert!(gpu.texels(&mem, f).expect("sampled") != before);
        mem.write_bytes(va, &[0x33; 0x4000]).expect("write");
        gpu.look_again();
        let after = gpu.texels(&mem, f).expect("sampled");
        assert!(after.iter().all(|b| *b == 0x33), "what the game wrote");
    }

    #[test]
    fn a_kept_resolve_the_game_has_written_over_is_not_drawn_over_the_texture() {
        let Some((mut gpu, mem, _vb, r, vs, ps)) = triangle_rig(0.0, 27.0, 24) else {
            return;
        };
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let va = mem.alloc_physical(0x4000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(va);
        let part = [0.0, 0.0, 32.0, 32.0];
        resolve_rect_to(
            &mut gpu,
            &mem,
            &r,
            (&vs, &ps),
            part,
            (dest + 0x2000, 6 << 7),
        );
        let f = fetch_8888(dest, 64, 64, 64, 0, IDENTITY);
        let before = gpu.texels(&mem, f).expect("sampled");
        assert!(before[32 * 64 * 4..].iter().any(|b| *b != 0), "drawn over");
        mem.write_bytes(va, &[0x33; 0x4000]).expect("write");
        let _ = gpu.take_frame(0); // a new frame: textures are hashed again
        let after = gpu.texels(&mem, f).expect("sampled");
        assert!(after.iter().all(|b| *b == 0x33), "what the game wrote");
    }

    #[test]
    fn a_kept_resolve_dropped_for_one_texture_is_gone_for_the_others() {
        let Some((mut gpu, mem, _vb, r, vs, ps)) = triangle_rig(0.0, 27.0, 24) else {
            return;
        };
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let va = mem.alloc_physical(0x4000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(va);
        let part = [0.0, 0.0, 32.0, 32.0];
        let to = (dest + 0x2000, 6 << 7);
        resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), part, to);
        let itself = fetch_8888(dest + 0x2000, 32, 32, 64, 0, IDENTITY);
        let before = gpu.texels(&mem, itself).expect("sampled");
        assert!(before[..4] == [255, 0, 0, 255], "the resolve");
        assert!(
            gpu.resolved[&(dest + 0x2000)].pending,
            "still only on the GPU"
        );
        // The game writes over it, which the texture around it is the first to find.
        mem.write_bytes(va, &[0x33; 0x4000]).expect("write");
        let around = fetch_8888(dest, 64, 64, 64, 0, IDENTITY);
        for f in [around, itself] {
            let after = gpu.texels(&mem, f).expect("sampled");
            assert!(after.iter().all(|b| *b == 0x33), "what the game wrote");
        }
    }

    #[test]
    fn memory_below_a_kept_resolve_is_not_taken_for_a_copy_of_another() {
        let Some((mut gpu, mem, _vb, r, vs, ps)) = triangle_rig(0.0, 60.0, 24) else {
            return;
        };
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let va = mem.alloc_physical(0x8000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(va);
        let mut seen = Vec::new();
        for readback in [true, false] {
            gpu.readback_resolves = readback;
            // The same bytes in both surfaces, as before anything is written there.
            mem.write_bytes(va, &[0; 0x8000]).expect("write");
            for (at, size) in [(dest, 64.0), (dest + 0x4000 + 0x2000, 32.0)] {
                let rect = [0.0, 0.0, size, size];
                resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), rect, (at, 6 << 7));
            }
            let f = fetch_8888(dest + 0x4000, 64, 64, 64, 0, IDENTITY);
            seen.push(gpu.texels(&mem, f).expect("sampled"));
            if !readback {
                // A replaced texture is given up, with the bind groups that hold it.
                let old = make_texture(
                    &gpu.device,
                    1,
                    1,
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::TextureUsages::TEXTURE_BINDING,
                );
                let o = gpu.overlaid.get_mut(&f).expect("drawn over");
                (o.target, o.hash, o.epoch) = (old.clone(), 0, 0);
                gpu.look_again();
                assert!(seen[1] == gpu.texels(&mem, f).expect("sampled"));
                assert!(gpu.stale_textures.contains(&old.id));
            }
        }
        assert!(seen[0] == seen[1], "the same as when both go to memory");
    }

    #[test]
    fn a_resolve_to_a_wide_format_stays_on_the_gpu_with_its_precision() {
        let Some((mut gpu, mem, vb, mut r, vs, ps)) = triangle_rig(0.0, 27.0, 24) else {
            return;
        };
        if !(gpu.device.features()).contains(wgpu::Features::FLOAT32_FILTERABLE) {
            return;
        }
        for i in 0..3 {
            for (c, v) in [0.3f32, 0.55, 0.8].iter().enumerate() {
                mem.write_be_u32(vb + (i * 8 + 4 + c as u32) * 4, v.to_bits());
            }
        }
        r[RB_COLOR_INFO[0]] |= 5 << 16; // k_16_16_16_16
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        for (format, digits) in [(7, 1023.0), (24, 65535.0), (26, 65535.0), (36, f32::MAX)] {
            // As it is, red and blue swapped, halved, whole numbers, and with a zero for y and a one
            // for w.
            let constants = swz(0, 4, 2, 5);
            for (extra, integer, swizzle) in [
                (0, 0, IDENTITY),
                (1 << 24, 0, IDENTITY),
                (0x3F << 16, 0, IDENTITY),
                (0, 1, IDENTITY),
                (0, 0, constants),
                (0, 1, constants),
            ] {
                let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
                let dest = GuestMemory::virtual_to_physical(dest);
                let fetch = [
                    1 << 31 | 2 << 22,
                    dest | 1 << 6 | format,
                    31 | 31 << 13,
                    swizzle << 1 | integer,
                    0,
                    1 << 9,
                ];
                let scale = if format == 24 && integer == 1 {
                    65535.0
                } else {
                    1.0
                };
                let whole = [0.0, 0.0, 32.0, 32.0];
                let info = format << 7 | extra | 1; // 8in16
                let mut seen = Vec::new();
                for readback in [true, false] {
                    gpu.readback_resolves = readback;
                    resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), whole, (dest, info));
                    assert_eq!(gpu.resolved.contains_key(&dest), !readback, "{format}");
                    let texels = gpu.texels(&mem, fetch).expect("sampled");
                    let host = gpu.textures[&fetch].target.tex.format();
                    seen.push(decode_texels(&texels, host));
                    let bytes = mem.read_bytes(mem.physical_to_virtual(dest), 32 * 32 * 8);
                    if !readback {
                        gpu.sync_resolves(&mem);
                        let now = mem.read_bytes(mem.physical_to_virtual(dest), 32 * 32 * 8);
                        assert_eq!(bytes, now, "{format} written to memory late");
                    }
                }
                let inside = 4 * 32 + 4;
                let c = if extra == 1 << 24 { 0.8 } else { 0.3 };
                let c = if extra == 0x3F << 16 { c / 2.0 } else { c };
                let red = seen[1][inside][0] / scale;
                // The half floats of the render target are up to 0.0005 off here.
                let least = 0.0005 + 1.0 / digits;
                assert!((red - c).abs() < least, "{format}: {red} for {c}");
                if swizzle == constants {
                    for texels in &seen {
                        let [_, zero, _, one] = texels[inside];
                        assert_eq!([zero, one], [0.0, 1.0], "{format}, integer {integer}");
                    }
                }
                for (i, (a, b)) in seen[0].iter().zip(&seen[1]).enumerate() {
                    // From memory, formats 7, 26 and 36 are sampled with 8 bits.
                    assert!(
                        (0..4).all(|k| (a[k] - b[k]).abs() <= scale / 255.0),
                        "{format} pixel {i}: {a:?} from memory, {b:?} on the GPU"
                    );
                }
            }
        }
    }

    /// Kinect Party keeps the Kinect's depth that way, with the player's number in the lowest bits.
    #[test]
    fn whole_numbers_come_through_a_resolve_as_they_are() {
        let Some((mut gpu, mem, vb, mut r, vs, ps)) = triangle_rig(0.0, 27.0, 24) else {
            return;
        };
        let features = wgpu::Features::FLOAT32_FILTERABLE | wgpu::Features::FLOAT32_BLENDABLE;
        if !gpu.device.features().contains(features) {
            return;
        }
        r[RB_COLOR_INFO[0]] |= 14 << 16; // k_32_FLOAT
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        let whole = [0.0, 0.0, 32.0, 32.0];
        // 33561 has more digits than a half float.
        for (value, want) in [(1.0f32, 1u16), (33561.0, 33561), (70000.0, 65535)] {
            for i in 0..3 {
                mem.write_be_u32(vb + (i * 8 + 4) * 4, value.to_bits());
            }
            gpu.draw(&r, &mem, &call, &vs, &ps);
            for readback in [true, false] {
                gpu.readback_resolves = readback;
                let dest = mem.alloc_physical(0x1000, 0x1000).expect("dest");
                let dest = GuestMemory::virtual_to_physical(dest);
                let info = 24 << 7 | 2 << 13 | 1; // k_16, unsigned integer, 8in16
                resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), whole, (dest, info));
                let mut fetch = fetch_8888(dest, 32, 32, 64, 1, IDENTITY);
                fetch[1] = fetch[1] & !0x3F | 24;
                fetch[3] |= 1; // whole numbers
                let texels = gpu.texels(&mem, fetch).expect("sampled");
                let host = gpu.textures[&fetch].target.tex.format();
                let seen = decode_texels(&texels, host)[4 * 32 + 4][0];
                assert_eq!(seen, f32::from(want), "{value} sampled, {readback}");
                gpu.sync_resolves(&mem);
                let at = mem.physical_to_virtual(dest) + texture::tiled_2d(4, 4, 64, 1);
                let bytes = mem.read_bytes(at, 2);
                assert_eq!(bytes, want.to_be_bytes(), "{value} in memory, {readback}");
            }
        }
    }

    #[test]
    fn a_resolve_to_one_float_a_texel_keeps_what_is_below_zero_and_above_one() {
        let Some((mut gpu, mem, vb, mut r, vs, ps)) = triangle_rig(0.0, 27.0, 24) else {
            return;
        };
        if !(gpu.device.features()).contains(wgpu::Features::FLOAT32_FILTERABLE) {
            return;
        }
        r[RB_COLOR_INFO[0]] |= 14 << 16; // k_32_FLOAT
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        let whole = [0.0, 0.0, 32.0, 32.0];
        // As it is, and doubled.
        for (value, exp_bias) in [(-1.5f32, 0), (3.25, 0), (-1.5, 1), (0.001, 0)] {
            for i in 0..3 {
                mem.write_be_u32(vb + (i * 8 + 4) * 4, value.to_bits());
            }
            gpu.draw(&r, &mem, &call, &vs, &ps);
            let dest = mem.alloc_physical(0x2000, 0x1000).expect("dest");
            let dest = GuestMemory::virtual_to_physical(dest);
            let info = 36 << 7 | exp_bias << 16 | 2; // 8in32
            resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), whole, (dest, info));
            let mut fetch = fetch_8888(dest, 32, 32, 64, 2, IDENTITY);
            fetch[1] = fetch[1] & !0x3F | 36;
            let texels = gpu.texels(&mem, fetch).expect("sampled");
            let host = gpu.textures[&fetch].target.tex.format();
            let inside = 4 * 32 + 4;
            let want = value * 2f32.powi(exp_bias as i32);
            let close = |v: f32| (v - want).abs() <= want.abs() / 1024.0;
            let seen = decode_texels(&texels, host)[inside];
            assert!(seen.into_iter().all(close), "{seen:?} for {want}");
            assert!(gpu.resolved[&dest].pending, "not written to memory for it");
            gpu.sync_resolves(&mem);
            let at = texture::tiled_2d(4, 4, 64, 2);
            let written = f32::from_bits(mem.read_be_u32(mem.physical_to_virtual(dest) + at));
            assert!(close(written), "{written} in memory for {want}");
        }
    }

    #[test]
    fn a_ten_bit_frontbuffer_is_in_memory_when_it_is_shown() {
        let Some((mut gpu, mem, _vb, r, vs, ps)) = triangle_rig(0.0, 27.0, 24) else {
            return;
        };
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
        let dest = GuestMemory::virtual_to_physical(dest);
        let whole = [0.0, 0.0, 32.0, 32.0];
        resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), whole, (dest, 7 << 7 | 2));
        let mut fetch = fetch_8888(dest, 32, 32, 32, 2, IDENTITY);
        fetch[1] = fetch[1] & !0x3F | 7;
        let t = TextureFetch::decode(fetch);
        gpu.sync_frontbuffer(&mem, &t);
        assert!(gpu.take_frame(dest).is_none(), "shown from memory");
        let shown = texture::read_rgba8(&mem, &t).expect("a picture");
        assert_eq!(shown[(4 * 32 + 4) * 4..][..4], [255, 0, 0, 255]);
    }

    #[test]
    fn a_multisampled_resolve_is_averaged_on_the_gpu_as_in_memory() {
        for msaa in [1, 2] {
            // A triangle whose slanted edge cuts pixels, away from the surface's origin.
            let Some((mut gpu, mem, vb, mut r, vs, ps)) = triangle_rig(32.0, 27.0, 24) else {
                return;
            };
            mem.write_be_u32(vb + (2 * 8) * 4, 35.5f32.to_bits());
            r[RB_SURFACE_INFO] |= msaa << 16;
            let call = DrawCall {
                prim: 4,
                count: 3,
                index: IndexSource::Auto,
            };
            gpu.draw(&r, &mem, &call, &vs, &ps);
            let mut seen = Vec::new();
            for readback in [false, true] {
                gpu.readback_resolves = readback;
                let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
                let dest = GuestMemory::virtual_to_physical(dest);
                let base = dest - texture::tiled_2d(32, 0, 64, 2);
                let right = [32.0, 0.0, 64.0, 32.0];
                resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), right, (base, 6 << 7));
                assert_eq!(gpu.resolved.contains_key(&dest), !readback, "MSAA {msaa}");
                gpu.sync_resolves(&mem);
                seen.push(
                    (0..32 * 32)
                        .map(|i| texel_at(&mem, dest, i % 32, i / 32))
                        .collect::<Vec<_>>(),
                );
            }
            let edges = seen[1].iter().filter(|c| c[0] != 0 && c[0] != 255).count();
            assert!(edges > 10, "{edges} averaged pixels");
            for (i, (a, b)) in seen[0].iter().zip(&seen[1]).enumerate() {
                // Halves may round either way.
                assert!(
                    (0..4).all(|k| a[k].abs_diff(b[k]) <= 1),
                    "pixel {i}: {a:?}, in memory {b:?}"
                );
            }
        }
    }

    #[test]
    fn a_big_unsliced_vertex_buffer_is_uploaded_once_per_batch() {
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        // 4000 vertices of 8 dwords (128 KiB), above VDATA_REUSE_MIN_WORDS.
        let vb = mem.alloc_physical(0x2_0000, 0x1000).expect("vb");
        for (i, p) in [[0.0f32, 0.0], [16.0, 0.0], [0.0, 16.0]].iter().enumerate() {
            let v = [p[0], p[1], 0.0, 1.0, 1.0, 0.0, 0.0, 1.0f32];
            for (j, f) in v.iter().enumerate() {
                mem.write_be_u32(vb + ((i * 8 + j) * 4) as u32, f.to_bits());
            }
        }
        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[0x2000] = 64;
        r[0x2104] = 0xF;
        r[0x2201] = 1 | 1 << 16;
        r[0x2082] = 64 | 64 << 16;
        r[0x200F] = 8192 | 8192 << 16;
        r[0x2302] = 1;
        r[0x2202] = 7;
        r[0x2208] = 4;
        r[0x4800] = GuestMemory::virtual_to_physical(vb) | 3;
        r[0x4801] = 2 | (4000 * 8) << 2;
        // Writing r0 (not an export: bit 15 off) before the fetches leaves them without a slice,
        // so the whole buffer goes up.
        let mut r0_write = mov(0, 0);
        r0_write[0] &= !(1 << 15);
        let vs = shader(
            5,
            0b01_0100,
            &[
                r0_write,
                vfetch(1, 8, 0),
                vfetch(2, 8, 4),
                mov(62, 1),
                mov(0, 2),
            ],
        );
        let ps = shader(1, 0, &[mov(0, 0)]);
        let call = DrawCall {
            prim: 4,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        gpu.draw(&r, &mem, &call, &vs, &ps);
        assert_eq!(gpu.stats.draws, 2);
        assert_eq!(
            gpu.stats.vertex_bytes,
            4000 * 8 * 4,
            "second draw reuses the first upload"
        );

        // Later draws name only the rest of the buffer: it is there already, until it changes.
        let rest = |r: &mut Vec<u32>, skip: u32| {
            r[0x4800] = (GuestMemory::virtual_to_physical(vb) + skip * 32) | 3;
            r[0x4801] = 2 | ((4000 - skip) * 8) << 2;
        };
        rest(&mut r, 3);
        gpu.draw(&r, &mem, &call, &vs, &ps);
        assert_eq!(gpu.stats.vertex_bytes, 4000 * 8 * 4, "the end is reused");
        mem.write_be_u32(vb + 3999 * 32, 1.0f32.to_bits());
        rest(&mut r, 6);
        gpu.draw(&r, &mem, &call, &vs, &ps);
        assert_eq!(gpu.stats.draws, 4);
        assert_eq!(
            gpu.stats.vertex_bytes,
            (4000 + 3994) * 8 * 4,
            "a changed end goes up again"
        );

        // Draws the game handed over together compare each part once, wherever they start.
        let hashes = (hash_words(&vs), hash_words(&ps));
        let mut sent = gpu.stats.vertex_bytes;
        gpu.look_again();
        for (skip, changed, name) in [
            (3000, None, "the last quarter is the same"),
            (3500, Some(3999), "looked at already"),
            (2000, None, "only what is before it is looked at"),
            (2500, None, "all of it was looked at"),
            (1000, Some(1500), "a change before it is seen"),
        ] {
            if let Some(v) = changed {
                mem.write_be_u32(vb + v * 32, 2.0f32.to_bits());
            }
            rest(&mut r, skip);
            gpu.draw_with_hints(&r, &mem, &call, &vs, &ps, hashes.0, hashes.1, 0);
            if skip == 1000 {
                sent += (4000 - 1000) * 8 * 4;
            }
            assert_eq!(gpu.stats.vertex_bytes, sent, "{name}");
        }
        // The next commands may draw what was written since.
        mem.write_be_u32(vb + 3999 * 32, 3.0f32.to_bits());
        gpu.look_again();
        rest(&mut r, 3700);
        gpu.draw_with_hints(&r, &mem, &call, &vs, &ps, hashes.0, hashes.1, 0);
        assert_eq!(
            gpu.stats.vertex_bytes,
            sent + 300 * 8 * 4,
            "new commands look again"
        );
        // A draw that ends before a change says nothing about what comes after it.
        sent = gpu.stats.vertex_bytes;
        gpu.look_again();
        mem.write_be_u32(vb + 3900 * 32, 4.0f32.to_bits());
        rest(&mut r, 3720);
        r[0x4801] = 2 | (140 * 8) << 2;
        gpu.draw_with_hints(&r, &mem, &call, &vs, &ps, hashes.0, hashes.1, 0);
        assert_eq!(gpu.stats.vertex_bytes, sent, "the same up to its end");
        rest(&mut r, 3705);
        gpu.draw_with_hints(&r, &mem, &call, &vs, &ps, hashes.0, hashes.1, 0);
        assert_eq!(
            gpu.stats.vertex_bytes,
            sent + 295 * 8 * 4,
            "a change after a shorter draw"
        );
    }

    #[test]
    fn vertices_are_looked_at_again_after_a_hand_over_or_a_wait_for_the_game() {
        use crate::pm4::{CommandProcessor, make_packet_type0, make_packet_type3, pm4_op, reg};
        let Ok(gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let mut cp = CommandProcessor::new();
        cp.renderer = Some(Box::new(gpu));
        let vb = mem.alloc_physical(0x2_0000, 0x1000).expect("vb");
        let phys = GuestMemory::virtual_to_physical(vb);
        let ready = mem.alloc_physical(0x1000, 0x1000).expect("ready");
        mem.write_be_u32(ready, 1);
        // As above, the first write of r0 makes the draws read the whole buffer.
        let mut r0_write = mov(0, 0);
        r0_write[0] &= !(1 << 15);
        let code = [r0_write, vfetch(1, 8, 0), mov(62, 1), mov(0, 1)];
        let vs = shader(4, 0b0100, &code);
        let ps = shader(1, 0, &[mov(0, 0)]);
        let set = |reg: usize, value: u32| [make_packet_type0(reg as u16, 1, false), value];
        let mut start = Vec::new();
        for (stage, code) in [(0, &vs), (1, &ps)] {
            let n = code.len() as u32;
            start.push(make_packet_type3(pm4_op::IM_LOAD_IMMEDIATE, n as u16 + 2));
            start.extend([stage, n]);
            start.extend(code);
        }
        for (reg, value) in [
            (RB_SURFACE_INFO, 64),
            (RB_COLOR_MASK, 0xF),
            (RB_BLENDCONTROL0, 1 | 1 << 16),
            (PA_SC_WINDOW_SCISSOR_BR, 64 | 64 << 16),
            (PA_SC_SCREEN_SCISSOR_BR, 8192 | 8192 << 16),
            (PA_SU_VTX_CNTL, 1),
            (RB_COLORCONTROL, 7),
            (RB_MODECONTROL, 4),
        ] {
            start.extend(set(reg, value));
        }
        cp.execute_slice(&start, &mem);
        let ring = mem.alloc_physical(0x1000, 0x1000).expect("ring");
        cp.initialize_ring_buffer(GuestMemory::virtual_to_physical(ring), 9);
        // Each time the last vertex changes first, then `between` runs and the rest is drawn,
        // from the ring if the game is to hand it over.
        let mut skip = 0;
        let mut sent = |value: u32, between: &[u32], hand_over: bool| {
            mem.write_be_u32(vb + 3999 * 32, value);
            let mut words = between.to_vec();
            words.extend(set(FETCH_CONSTS, (phys + skip * 32) | 3));
            words.extend(set(FETCH_CONSTS + 1, 2 | ((4000 - skip) * 8) << 2));
            words.push(make_packet_type3(pm4_op::DRAW_INDX, 2));
            words.extend([0, 4 | 2 << 6 | 3 << 16]);
            if hand_over {
                for (i, &w) in words.iter().enumerate() {
                    mem.write_be_u32(ring + i as u32 * 4, w);
                }
                let wptr = 0x7FC8_0000 + reg::CP_RB_WPTR as u32 * 4;
                cp.mmio_write32(wptr, words.len() as u32, &mem);
            } else {
                cp.execute_slice(&words, &mem);
            }
            skip += 100;
            let stats = &mut cp.renderer.as_mut().expect("renderer").stats;
            std::mem::take(&mut stats.vertex_bytes) / 32
        };
        // wait_info: function 3 = equal, 0x10 = memory; endian 2 = 8in32.
        let wait = |info: u32, addr: u32, value: u32| {
            let op = make_packet_type3(pm4_op::WAIT_REG_MEM, 5);
            [op, info, addr, value, !0, 0]
        };
        let memory = wait(0x13, GuestMemory::virtual_to_physical(ready) | 2, 1);
        let register = wait(3, RB_MODECONTROL as u32, 4);
        let interrupt = [make_packet_type3(pm4_op::INTERRUPT, 1), 1];
        assert_eq!(sent(1, &[], false), 4000);
        assert_eq!(sent(2, &[], false), 0, "looked at already");
        assert_eq!(
            sent(3, &register, false),
            0,
            "registers do not change while the commands run"
        );
        assert_eq!(
            sent(4, &memory, false),
            3700,
            "a wait for the game, met at once"
        );
        assert_eq!(
            sent(5, &interrupt, false),
            3600,
            "the game's interrupt handler"
        );
        assert_eq!(sent(6, &[], true), 3500, "new commands");
        assert_eq!(cp.renderer.as_ref().expect("renderer").stats.draws, 6);
    }

    #[test]
    fn a_texture_rewritten_between_draws_leaves_no_draw_with_the_last_batchs_vertices() {
        // The rewrite sends the batch in the middle of a draw, and the next draw's vertices land
        // where the reused ones were: the whole buffer (skip 0), or the end of it (skip 3).
        for skip in [0u32, 3] {
            let Ok(mut gpu) = XenosRenderer::new() else {
                eprintln!("no wgpu adapter: skipped");
                return;
            };
            let mem = GuestMemory::new().expect("guest memory");
            let phys = GuestMemory::virtual_to_physical;
            // 4000 vertices of 8 dwords, triangles of 16 pixels first and nothing after them.
            let buffer = |corners: &[[f32; 2]]| {
                let vb = mem.alloc_physical(0x2_0000, 0x1000).expect("vb");
                for (t, [x, y]) in corners.iter().enumerate() {
                    for (i, p) in [[*x, *y], [x + 16.0, *y], [*x, y + 16.0]]
                        .iter()
                        .enumerate()
                    {
                        for (j, f) in [p[0], p[1], 0.0, 1.0, 0.5, 0.5].iter().enumerate() {
                            let word = (t * 3 + i) * 8 + j;
                            mem.write_be_u32(vb + (word * 4) as u32, f.to_bits());
                        }
                    }
                }
                phys(vb)
            };
            let shared = buffer(&[[0.0, 0.0], [32.0, 0.0]]);
            let other = buffer(&[[0.0, 32.0]]);
            // As above, the first write of r0 makes the draws read the whole buffer.
            let mut r0_write = mov(0, 0);
            r0_write[0] &= !(1 << 15);
            let vs = shader(
                5,
                0b01_0100,
                &[
                    r0_write,
                    vfetch(1, 8, 0),
                    vfetch(2, 8, 4),
                    mov(62, 1),
                    mov(0, 2),
                ],
            );
            // tfetch2D r0, r0.xy, tf1; oC0 = r0.
            let tfetch = [1 | 1 << 20 | 0b01_00 << 26, 0b011_010_001_000, 1 << 14];
            let ps = shader(2, 0b0001, &[tfetch, mov(0, 0)]);
            let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
            r[RB_SURFACE_INFO] = 64;
            r[RB_COLOR_MASK] = 0xF;
            r[RB_BLENDCONTROL0] = 1 | 1 << 16;
            r[PA_SC_WINDOW_SCISSOR_BR] = 64 | 64 << 16;
            r[PA_SC_SCREEN_SCISSOR_BR] = 8192 | 8192 << 16;
            r[PA_SU_VTX_CNTL] = 1;
            r[RB_COLORCONTROL] = 7;
            r[RB_MODECONTROL] = 4;
            let tex = mem.alloc_physical(0x1000, 0x1000).expect("texture");
            let tf1 = fetch_8888(phys(tex), 32, 32, 32, 0, IDENTITY);
            r[FETCH_CONSTS + 6..FETCH_CONSTS + 12].copy_from_slice(&tf1);
            let paint = |color: [u8; 4]| mem.write_bytes(tex, &color.repeat(32 * 32)).unwrap();
            let draw = |gpu: &mut XenosRenderer, vb: u32, skip: u32| {
                let mut r = r.clone();
                r[FETCH_CONSTS] = (vb + skip * 32) | 3;
                r[FETCH_CONSTS + 1] = 2 | ((4000 - skip) * 8) << 2;
                let call = DrawCall {
                    prim: 4,
                    count: 3,
                    index: IndexSource::Auto,
                };
                gpu.draw(&r, &mem, &call, &vs, &ps);
            };
            paint([255, 0, 0, 255]);
            draw(&mut gpu, shared, 0);
            paint([0, 255, 0, 255]);
            let _ = gpu.take_frame(0); // a new frame: textures are hashed again
            draw(&mut gpu, shared, skip);
            draw(&mut gpu, other, 0);
            let dest = phys(mem.alloc_physical(0x1_0000, 0x1000).expect("dest"));
            let all = [0.0, 0.0, 64.0, 64.0];
            resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), all, (dest, 6 << 7));
            gpu.sync_resolves(&mem);
            let green = [0, 255, 0, 255];
            let x = if skip == 0 { 4 } else { 36 };
            assert_eq!(
                texel_at(&mem, dest, x, 4),
                green,
                "second draw, skip {skip}"
            );
            assert_eq!(
                texel_at(&mem, dest, 4, 36),
                green,
                "third draw, skip {skip}"
            );
            if skip == 3 {
                let sent = (4000 + 3997 + 4000) * 8 * 4;
                assert_eq!(gpu.stats.vertex_bytes, sent, "the end goes up again");
            }
        }
    }

    #[test]
    fn sliced_vertex_upload_draws_with_high_index_offset_from_large_buffer() {
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let phys = |va: u32| GuestMemory::virtual_to_physical(va);
        // 2000-vertex buffer (64 KiB); only vertices 1000..=1002 are drawn via VGT_INDX_OFFSET.
        let vb = mem.alloc_physical(0x1_0000, 0x1000).expect("vb");
        let base_v = 1000usize;
        let tri = [[0.0f32, 0.0], [16.0, 0.0], [0.0, 16.0]];
        for (i, p) in tri.iter().enumerate() {
            let v = [p[0], p[1], 0.0, 1.0, 1.0, 0.0, 0.0, 1.0f32];
            for (j, f) in v.iter().enumerate() {
                mem.write_be_u32(vb + (((base_v + i) * 8 + j) * 4) as u32, f.to_bits());
            }
        }
        let rect = mem.alloc_physical(0x1000, 0x1000).expect("rect");
        for (i, f) in [0.0f32, 0.0, 32.0, 0.0, 32.0, 32.0].iter().enumerate() {
            mem.write_be_u32(rect + (i * 4) as u32, f.to_bits());
        }
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");

        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[0x2000] = 64;
        r[0x2001] = 0;
        r[0x2102] = base_v as u32; // VGT_INDX_OFFSET
        r[0x2104] = 0xF;
        r[0x2201] = 1 | 1 << 16;
        r[0x2082] = 64 | 64 << 16;
        r[0x200F] = 8192 | 8192 << 16;
        r[0x2302] = 1;
        r[0x2202] = 7;
        r[0x4800] = phys(vb) | 3;
        r[0x4801] = 2 | (2000 * 8) << 2; // 16,000 dwords = 64,000 bytes
        let vs = shader(
            4,
            0b0101,
            &[vfetch(1, 8, 0), vfetch(2, 8, 4), mov(62, 1), mov(0, 2)],
        );
        let ps = shader(1, 0, &[mov(0, 0)]);

        r[0x2208] = 4;
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 4,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );
        assert!(
            gpu.stats.vertex_bytes <= 128,
            "expected tight vertex slice <= 128 B, uploaded {} B",
            gpu.stats.vertex_bytes
        );

        r[0x2208] = 6;
        r[0x2102] = 0;
        r[0x4800] = phys(rect) | 3;
        r[0x4801] = 2 | 6 << 2;
        r[0x2318] = 1 << 20;
        r[0x2319] = phys(dest);
        r[0x231A] = 64 | 64 << 16;
        r[0x231B] = 6 << 7;
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );
        gpu.sync_resolves(&mem);
        assert_eq!(
            texel_at(&mem, phys(dest), 4, 4),
            [255, 0, 0, 255],
            "sliced triangle rendered"
        );
        assert_eq!(
            texel_at(&mem, phys(dest), 20, 20),
            [0, 0, 0, 0],
            "outside triangle"
        );
    }

    #[test]
    fn batched_draws_on_same_target_render_in_order_with_distinct_constants() {
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let phys = |va: u32| GuestMemory::virtual_to_physical(va);
        let vb = mem.alloc_physical(0x1000, 0x1000).expect("vb");
        // Two overlapping triangles: big one covering (0..32, 0..32) and smaller one covering (0..16, 0..16).
        let verts = [
            [0.0f32, 0.0, 0.0, 1.0],
            [32.0, 0.0, 0.0, 1.0],
            [0.0, 32.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [16.0, 0.0, 0.0, 1.0],
            [0.0, 16.0, 0.0, 1.0],
        ];
        for (i, v) in verts.iter().enumerate() {
            for (j, f) in v.iter().enumerate() {
                mem.write_be_u32(vb + ((i * 4 + j) * 4) as u32, f.to_bits());
            }
        }
        let rect = mem.alloc_physical(0x1000, 0x1000).expect("rect");
        for (i, f) in [0.0f32, 0.0, 32.0, 0.0, 32.0, 32.0].iter().enumerate() {
            mem.write_be_u32(rect + (i * 4) as u32, f.to_bits());
        }
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");

        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[0x2000] = 64;
        r[0x2001] = 0;
        r[0x2104] = 0xF;
        r[0x2201] = 1 | 1 << 16;
        r[0x2082] = 64 | 64 << 16;
        r[0x200F] = 8192 | 8192 << 16;
        r[0x2302] = 1;
        r[0x2202] = 7;
        r[0x4800] = phys(vb) | 3;
        r[0x4801] = 2 | 24 << 2;
        let vs = shader(2, 0b01, &[vfetch(1, 4, 0), mov(62, 1)]);
        // PS: `max oC0, c0, c0` (reads pixel shader constant c0 = register 0x4400..0x4403).
        let mov_c0 = [1 << 15 | 0b1111 << 16 | 50 << 26, 0, 2 << 24];
        let ps = shader(1, 0, &[mov_c0]);

        r[0x2208] = 4;
        // Draw 1: big red triangle at vertices 0..3 with PS c0 = (1, 0, 0, 1).
        r[0x4400] = 1.0f32.to_bits();
        r[0x4401] = 0.0f32.to_bits();
        r[0x4402] = 0.0f32.to_bits();
        r[0x4403] = 1.0f32.to_bits();
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 4,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );

        // Draw 2: smaller green triangle at vertices 3..6 with PS c0 = (0, 1, 0, 1), batched in the same pass.
        r[0x2102] = 3;
        r[0x4400] = 0.0f32.to_bits();
        r[0x4401] = 1.0f32.to_bits();
        r[0x4402] = 0.0f32.to_bits();
        r[0x4403] = 1.0f32.to_bits();
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 4,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );

        r[0x2208] = 6;
        r[0x2102] = 0;
        r[0x4800] = phys(rect) | 3;
        r[0x4801] = 2 | 6 << 2;
        r[0x2318] = 1 << 20;
        r[0x2319] = phys(dest);
        r[0x231A] = 64 | 64 << 16;
        r[0x231B] = 6 << 7;
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );
        gpu.sync_resolves(&mem);
        assert_eq!(
            texel_at(&mem, phys(dest), 4, 4),
            [0, 255, 0, 255],
            "second batched draw painted green on top"
        );
        assert_eq!(
            texel_at(&mem, phys(dest), 18, 2),
            [255, 0, 0, 255],
            "first batched draw kept red outside green"
        );
    }

    #[test]
    fn hash_words_matches_hash_bytes_for_even_and_odd_lengths() {
        for words in [
            &[][..],
            &[0x1234_5678],
            &[1, 2],
            &[0xDEAD_BEEF, 0xCAFE_BABE, 0x0102_0304],
        ] {
            assert_eq!(
                hash_words(words),
                hash_bytes(&words_to_bytes(words)),
                "len {}",
                words.len()
            );
        }
    }

    #[test]
    fn alpha_to_mask_keeps_the_pixels_whose_alpha_passes_their_dither_offset() {
        // Kinect Sports cuts the bowling lane's aiming arrows out of their squares this way.
        let Ok(mut gpu) = XenosRenderer::new() else {
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let phys = GuestMemory::virtual_to_physical;
        // A red 32x32 rectangle list of this alpha: x, y, z, w, then r, g, b, a.
        let rect = |alpha: f32| {
            let vb = mem.alloc_physical(0x1000, 0x1000).expect("rect");
            for (i, p) in [[0.0f32, 0.0], [32.0, 0.0], [32.0, 32.0]]
                .iter()
                .enumerate()
            {
                let v = [p[0], p[1], 0.5, 1.0, 1.0, 0.0, 0.0, alpha];
                for (j, f) in v.iter().enumerate() {
                    mem.write_be_u32(vb + ((i * 8 + j) * 4) as u32, f.to_bits());
                }
            }
            vb
        };
        let vs = shader(
            4,
            0b0101,
            &[vfetch(1, 8, 0), vfetch(2, 8, 4), mov(62, 1), mov(0, 2)],
        );
        let ps = shader(1, 0, &[mov(0, 0)]);
        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[RB_SURFACE_INFO] = 64;
        r[RB_COLOR_MASK] = 0xF;
        r[RB_BLENDCONTROL0] = 1 | (1 << 16);
        r[PA_SC_WINDOW_SCISSOR_BR] = 32 | (32 << 16);
        r[PA_SC_SCREEN_SCISSOR_BR] = 8192 | (8192 << 16);
        r[PA_SU_VTX_CNTL] = 1;
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
        // Draws with the alpha test off and alpha to mask on, then the red of a 2x2 quad.
        let mut red_after = |alpha: f32, offsets: u32| {
            for mode in [4, 6] {
                r[FETCH_CONSTS] = phys(rect(alpha)) | 3;
                r[FETCH_CONSTS + 1] = 2 | (24 << 2);
                r[RB_MODECONTROL] = mode;
                r[RB_COLORCONTROL] = 7 | 0x10 | offsets << 24;
                r[RB_COPY_CONTROL] = 1 << 20;
                r[RB_COPY_DEST_BASE] = phys(dest);
                r[RB_COPY_DEST_PITCH] = 64 | (64 << 16);
                r[RB_COPY_DEST_INFO] = 6 << 7;
                let call = DrawCall {
                    prim: 8,
                    count: 3,
                    index: IndexSource::Auto,
                };
                gpu.draw(&r, &mem, &call, &vs, &ps);
            }
            gpu.sync_resolves(&mem);
            [(4, 4), (5, 4), (4, 5), (5, 5)].map(|(x, y)| texel_at(&mem, phys(dest), x, y)[0])
        };
        assert_eq!(red_after(0.0, 0xAA), [0; 4], "transparent: no mark");
        // Offsets 0, 1, 2, 3 for (even x, even y), (even, odd), (odd, even), (odd, odd): half
        // alpha passes the thresholds 0.5 and 0.25 of the odd column only.
        assert_eq!(red_after(0.5, 0b11_10_01_00), [0, 255, 0, 255], "dithered");
        assert_eq!(red_after(1.0, 0xAA), [255; 4], "opaque");
    }

    #[test]
    fn a_depth_only_draw_runs_no_pixel_shader_nor_alpha_test() {
        // Kinect Sports clears the depth between the stadium and the menu wall in mode 5, with
        // the alpha test of the draw before still on and a transparent colour.
        let Ok(mut gpu) = XenosRenderer::new() else {
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let phys = GuestMemory::virtual_to_physical;
        // A 32x32 rectangle list at depth `z`: x, y, z, w, then r, g, b, a.
        let rect = |z: f32, color: [f32; 4]| {
            let vb = mem.alloc_physical(0x1000, 0x1000).expect("rect");
            for (i, p) in [[0.0f32, 0.0], [32.0, 0.0], [32.0, 32.0]]
                .iter()
                .enumerate()
            {
                let v = [p[0], p[1], z, 1.0, color[0], color[1], color[2], color[3]];
                for (j, f) in v.iter().enumerate() {
                    mem.write_be_u32(vb + ((i * 8 + j) * 4) as u32, f.to_bits());
                }
            }
            vb
        };
        let vs = shader(
            4,
            0b0101,
            &[vfetch(1, 8, 0), vfetch(2, 8, 4), mov(62, 1), mov(0, 2)],
        );
        let ps = shader(1, 0, &[mov(0, 0)]);
        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[RB_SURFACE_INFO] = 64;
        r[RB_DEPTH_INFO] = 0x0001_0100; // D24FS8 away from the colour
        r[RB_COLOR_MASK] = 0xF;
        r[RB_BLENDCONTROL0] = 1 | (1 << 16);
        r[PA_SC_WINDOW_SCISSOR_BR] = 32 | (32 << 16);
        r[PA_SC_SCREEN_SCISSOR_BR] = 8192 | (8192 << 16);
        r[PA_SU_VTX_CNTL] = 1;
        let mut draw = |r: &mut Vec<u32>, vb: u32, mode: u32, depth_control: u32, alpha: u32| {
            r[FETCH_CONSTS] = phys(vb) | 3;
            r[FETCH_CONSTS + 1] = 2 | (24 << 2);
            (r[RB_MODECONTROL], r[RB_DEPTHCONTROL]) = (mode, depth_control);
            r[RB_COLORCONTROL] = alpha;
            let call = DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            };
            gpu.draw(r, &mem, &call, &vs, &ps);
        };
        const GEQUAL_WRITE: u32 = 2 | 4 | 6 << 4;
        const ALWAYS_WRITE: u32 = 2 | 4 | 7 << 4;
        const ALPHA_GREATER_0: u32 = 8 | 4;
        // The crowd, near; the clear to far; the wall, farther than the crowd was.
        let (crowd, clear, wall) = (
            rect(0.9, [1.0, 0.0, 0.0, 1.0]),
            rect(0.0, [0.0; 4]),
            rect(0.5, [0.0, 1.0, 0.0, 1.0]),
        );
        draw(&mut r, crowd, 4, GEQUAL_WRITE, 7);
        draw(&mut r, clear, 5, ALWAYS_WRITE, ALPHA_GREATER_0);
        draw(&mut r, wall, 4, GEQUAL_WRITE, 7);

        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
        r[RB_COPY_CONTROL] = 1 << 20;
        r[RB_COPY_DEST_BASE] = phys(dest);
        r[RB_COPY_DEST_PITCH] = 64 | (64 << 16);
        r[RB_COPY_DEST_INFO] = 6 << 7;
        draw(&mut r, crowd, 6, 0, 7);
        gpu.sync_resolves(&mem);
        assert_eq!(
            texel_at(&mem, phys(dest), 4, 4),
            [0, 255, 0, 255],
            "the wall"
        );
    }

    #[test]
    fn mode5_depth_clear_aliases_k8888_color_target_and_preserves_alpha_across_rgb_draws() {
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let phys = |va: u32| GuestMemory::virtual_to_physical(va);

        // 4x MSAA clear rect covering 32x16 pixels = 64x32 samples, matching JD2015's D3D Clear.
        let write_clear_vb = |vb: u32, z: f32| {
            let pts = [
                [-0.5f32, -0.5, z, 1.0],
                [31.5, -0.5, z, 1.0],
                [31.5, 15.5, z, 1.0],
            ];
            for (i, v) in pts.iter().enumerate() {
                for (j, f) in v.iter().enumerate() {
                    mem.write_be_u32(vb + ((i * 4 + j) * 4) as u32, f.to_bits());
                }
            }
        };
        let clear_vb = mem.alloc_physical(0x1000, 0x1000).expect("clear_vb");
        write_clear_vb(clear_vb, 1.0); // d24 = 0xFFFFFF -> G=255, B=255, A=255

        // RGB-only triangle (mask = 7) writing red (1, 0, 0) with ps alpha = 0 over (0..16, 0..16).
        let tri_vb = mem.alloc_physical(0x1000, 0x1000).expect("tri_vb");
        for (i, p) in [[0.0f32, 0.0], [16.0, 0.0], [0.0, 16.0]].iter().enumerate() {
            let v = [p[0], p[1], 0.0, 1.0, 1.0, 0.0, 0.0, 0.0f32];
            for (j, f) in v.iter().enumerate() {
                mem.write_be_u32(tri_vb + ((i * 8 + j) * 4) as u32, f.to_bits());
            }
        }
        let rect = mem.alloc_physical(0x1000, 0x1000).expect("rect");
        for (i, f) in [0.0f32, 0.0, 32.0, 0.0, 32.0, 32.0].iter().enumerate() {
            mem.write_be_u32(rect + (i * 4) as u32, f.to_bits());
        }
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");

        let vs_clear = shader(2, 0b01, &[vfetch(1, 4, 0), mov(62, 1)]);
        let vs_tri = shader(
            4,
            0b0101,
            &[vfetch(1, 8, 0), vfetch(2, 8, 4), mov(62, 1), mov(0, 2)],
        );
        let ps_pass = shader(1, 0, &[mov(0, 0)]);

        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[RB_SURFACE_INFO] = 32 | (2 << 16); // pitch 32 @ 4x MSAA -> 64 host samples wide
        r[RB_COLOR_INFO[0]] = 0; // base 0, k_8_8_8_8
        r[RB_DEPTH_INFO] = 0; // base 0, kD24S8
        r[RB_STENCILREFMASK] = 0x00FF_00FF; // ref=0xFF, writemask=0xFF -> R=255
        r[RB_DEPTHCONTROL] = 0x0000_8777; // z_enable|z_write|zfunc=Always|stencil|stencilfunc=Always|zpass=Replace
        r[RB_COLOR_MASK] = 0xFFFF;
        r[RB_BLENDCONTROL0] = 1 | (1 << 16);
        r[PA_SC_WINDOW_SCISSOR_BR] = 64 | (64 << 16);
        r[PA_SC_SCREEN_SCISSOR_BR] = 8192 | (8192 << 16);
        r[PA_SU_VTX_CNTL] = 0; // D3D9 half-pixel +0.5
        r[RB_COLORCONTROL] = 7;
        r[FETCH_CONSTS] = phys(clear_vb) | 3;
        r[FETCH_CONSTS + 1] = 2 | (12 << 2);
        r[RB_MODECONTROL] = 5; // kDepthOnly
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs_clear,
            &ps_pass,
        );

        // Now draw RGB-only (mask = 7) at 1x MSAA pitch 64 into EDRAM base 0: Alpha must stay 255!
        r[RB_SURFACE_INFO] = 64;
        r[RB_COLOR_MASK] = 7;
        r[RB_DEPTHCONTROL] = 0;
        r[PA_SU_VTX_CNTL] = 1;
        r[FETCH_CONSTS] = phys(tri_vb) | 3;
        r[FETCH_CONSTS + 1] = 2 | (24 << 2);
        r[RB_MODECONTROL] = 4;
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 4,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs_tri,
            &ps_pass,
        );

        // Resolve 32x32 of EDRAM base 0 to tiled 8888 texture.
        r[RB_MODECONTROL] = 6;
        r[FETCH_CONSTS] = phys(rect) | 3;
        r[FETCH_CONSTS + 1] = 2 | (6 << 2);
        r[RB_COPY_CONTROL] = 1 << 20;
        r[RB_COPY_DEST_BASE] = phys(dest);
        r[RB_COPY_DEST_PITCH] = 64 | (64 << 16);
        r[RB_COPY_DEST_INFO] = 6 << 7;
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs_tri,
            &ps_pass,
        );
        gpu.sync_resolves(&mem);

        assert_eq!(
            texel_at(&mem, phys(dest), 4, 4),
            [255, 0, 0, 255],
            "RGB from mask-7 draw + Alpha=255 from mode-5 clear"
        );
        assert_eq!(
            texel_at(&mem, phys(dest), 20, 20),
            [255, 255, 255, 255],
            "uncovered area keeps white mode-5 clear"
        );

        // Second mode-5 clear: opaque black (R=0 via stencilref=0, G=0, B=0, A=255 via z = 0xFF0000 / 0xFFFFFF).
        write_clear_vb(clear_vb, (0x00FF_0000u32 as f32) / (0x00FF_FFFFu32 as f32));
        r[RB_SURFACE_INFO] = 32 | (2 << 16);
        r[RB_STENCILREFMASK] = 0x00FF_0000; // ref=0x00, writemask=0xFF -> R=0
        r[RB_DEPTHCONTROL] = 0x0000_8777;
        r[PA_SU_VTX_CNTL] = 0;
        r[FETCH_CONSTS] = phys(clear_vb) | 3;
        r[FETCH_CONSTS + 1] = 2 | (12 << 2);
        r[RB_MODECONTROL] = 5;
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs_clear,
            &ps_pass,
        );

        r[RB_SURFACE_INFO] = 64;
        r[RB_MODECONTROL] = 6;
        r[PA_SU_VTX_CNTL] = 1;
        r[FETCH_CONSTS] = phys(rect) | 3;
        r[FETCH_CONSTS + 1] = 2 | (6 << 2);
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs_tri,
            &ps_pass,
        );
        gpu.sync_resolves(&mem);

        assert_eq!(
            texel_at(&mem, phys(dest), 4, 4),
            [0, 0, 0, 255],
            "opaque black D24S8 clear writes RGBA=(0,0,0,255)"
        );
    }

    #[test]
    fn textures_are_read_as_their_constants_ask() {
        // Kinect Party lights its scenes this way: without it they were far too dark.
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let phys = |va: u32| GuestMemory::virtual_to_physical(va);
        let tex = mem.alloc_physical(0x1000, 0x1000).expect("texture");
        mem.write_bytes(tex, &[128, 20, 255, 128].repeat(32 * 32))
            .unwrap();
        let vb = mem.alloc_physical(0x1000, 0x1000).expect("vb");
        for (i, v) in [[0.0f32, 0.0], [32.0, 0.0], [32.0, 32.0]]
            .iter()
            .enumerate()
        {
            let words = [v[0], v[1], 0.0, 1.0, 0.5, 0.5, 0.0, 0.0];
            for (j, f) in words.iter().enumerate() {
                mem.write_be_u32(vb + ((i * 8 + j) * 4) as u32, f.to_bits());
            }
        }
        let vs = shader(
            4,
            0b0101,
            &[vfetch(1, 8, 0), vfetch(2, 8, 4), mov(62, 1), mov(0, 2)],
        );
        // tfetch2D r0, r0.xy, tf1; oC0 = r0.
        let tfetch = [1 | 1 << 20 | 0b01_00 << 26, 0b011_010_001_000, 1 << 14];
        let ps = shader(2, 0b0001, &[tfetch, mov(0, 0)]);
        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[RB_SURFACE_INFO] = 64;
        r[RB_COLOR_MASK] = 0xF;
        r[PA_SC_WINDOW_SCISSOR_BR] = 64 | (64 << 16);
        r[PA_SC_SCREEN_SCISSOR_BR] = 8192 | (8192 << 16);
        r[PA_SU_VTX_CNTL] = 1;
        r[RB_COLORCONTROL] = 7;
        r[RB_MODECONTROL] = 4;
        r[FETCH_CONSTS] = phys(vb) | 3;
        r[FETCH_CONSTS + 1] = 2 | (24 << 2);
        let whole = [0.0, 0.0, 64.0, 64.0];
        let rgb_gamma = 0b11_11_11 << 2;
        let biased = 0b10_10_10_10 << 2;
        let (write, add) = (1 | 1 << 16, 0x0101_0101);
        // The texture's channels and exponent, the target's format, and the blending of two draws.
        for (signs, exp, format, blend, want) in [
            (0, 0, 0, write, [128, 20, 255, 128]),
            (rgb_gamma, 0, 1, write, [128, 20, 255, 128]),
            (rgb_gamma, 0, 0, write, [55, 2, 255, 128]),
            (0, 0, 1, write, [188, 79, 255, 128]),
            (0, 0, 0, add, [255, 40, 255, 255]),
            // Twice the light, not twice the number.
            (rgb_gamma, 0, 1, add, [176, 32, 255, 255]),
            // A normal map: its middle is 0. The second time red is biased and green gamma.
            (biased, 0, 0, write, [1, 0, 255, 1]),
            (0b11_10 << 2, 0, 0, write, [1, 2, 255, 128]),
            (0, 1, 0, write, [255, 40, 255, 255]),
            (0, -1i32, 0, write, [64, 10, 128, 64]),
            (biased, 1, 0, write, [2, 0, 255, 2]),
        ] {
            let mut tf1 = fetch_8888(phys(tex), 32, 32, 32, 0, IDENTITY);
            tf1[0] |= signs;
            tf1[3] |= (exp as u32 & 0x3F) << 13;
            r[FETCH_CONSTS + 6..FETCH_CONSTS + 12].copy_from_slice(&tf1);
            r[RB_COLOR_INFO[0]] = format << 16;
            let call = DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            };
            for control in [write, blend] {
                r[RB_BLENDCONTROL0] = control;
                gpu.draw(&r, &mem, &call, &vs, &ps);
            }
            // Copied as k_8_8_8_8, as the games do to keep the numbers.
            r[RB_COLOR_INFO[0]] = 0;
            let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
            resolve_rect_to(&mut gpu, &mem, &r, (&vs, &ps), whole, (phys(dest), 6 << 7));
            gpu.sync_resolves(&mem);
            let got = texel_at(&mem, phys(dest), 8, 8);
            assert!(
                got.iter().zip(want).all(|(&g, w)| g.abs_diff(w) <= 1),
                "signs {signs:X}, exponent {exp}, format {format}, blend {blend:X}: {got:?}, not {want:?}"
            );
        }
    }

    #[test]
    fn a_fetch_that_asks_for_its_own_filter_gets_it() {
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let phys = |va: u32| GuestMemory::virtual_to_physical(va);
        // Columns of red and green by turns.
        let tex = mem.alloc_physical(0x1000, 0x1000).expect("texture");
        let columns = [[255, 0, 0, 255], [0, 255, 0, 255]].concat();
        mem.write_bytes(tex, &columns.repeat(16 * 32)).unwrap();
        let rect = mem.alloc_physical(0x1000, 0x1000).expect("rect");
        for (i, f) in [0.0f32, 0.0, 32.0, 0.0, 32.0, 32.0].iter().enumerate() {
            mem.write_be_u32(rect + (i * 4) as u32, f.to_bits());
        }
        let vb = mem.alloc_physical(0x1000, 0x1000).expect("vb");
        let vs = shader(
            4,
            0b0101,
            &[vfetch(1, 8, 0), vfetch(2, 8, 4), mov(62, 1), mov(0, 2)],
        );
        let (point, linear) = (0u32, 1 << 19 | 1 << 21);
        // The same point for every pixel: 0.3 of the way from the ninth column (red) to the tenth.
        // With `step` that many columns and rows a pixel instead, and all levels: with four
        // columns the pixel read is at a red one.
        let mut color = |constant: u32, instruction: u32, step: [f32; 2]| {
            let far = step != [0.0; 2];
            for (i, v) in [[0.0f32, 0.0], [8.0, 0.0], [8.0, 8.0]].iter().enumerate() {
                let (x, y) = (8.8 + v[0] * step[0], 16.0 + v[1] * step[1]);
                let words = [v[0], v[1], 0.0, 1.0, x / 32.0, y / 32.0, 0.0, 0.0];
                for (j, f) in words.iter().enumerate() {
                    mem.write_be_u32(vb + ((i * 8 + j) * 4) as u32, f.to_bits());
                }
            }
            // tfetch2D r0, r0.xy, tf1; oC0 = r0.
            let tfetch = [
                1 | 1 << 20 | 0b01_00 << 26,
                0b011_010_001_000 | instruction << 12,
                1 << 14,
            ];
            let ps = shader(2, 0b0001, &[tfetch, mov(0, 0)]);
            let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
            r[RB_SURFACE_INFO] = 64;
            r[RB_COLOR_MASK] = 0xFFFF;
            r[RB_BLENDCONTROL0] = 1 | (1 << 16);
            r[PA_SC_WINDOW_SCISSOR_BR] = 64 | (64 << 16);
            r[PA_SC_SCREEN_SCISSOR_BR] = 8192 | (8192 << 16);
            r[PA_SU_VTX_CNTL] = 1;
            r[RB_COLORCONTROL] = 7;
            let mut tf1 = fetch_8888(phys(tex), 32, 32, 32, 0, IDENTITY);
            tf1[3] |= constant;
            tf1[4] |= if far { 5 << 6 } else { 0 };
            r[FETCH_CONSTS + 6..FETCH_CONSTS + 12].copy_from_slice(&tf1);
            r[RB_MODECONTROL] = 4;
            r[FETCH_CONSTS] = phys(vb) | 3;
            r[FETCH_CONSTS + 1] = 2 | (24 << 2);
            let call = DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            };
            gpu.draw(&r, &mem, &call, &vs, &ps);
            let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
            r[RB_MODECONTROL] = 6;
            r[FETCH_CONSTS] = phys(rect) | 3;
            r[FETCH_CONSTS + 1] = 2 | (6 << 2);
            r[RB_COPY_CONTROL] = 1 << 20;
            r[RB_COPY_DEST_BASE] = phys(dest);
            r[RB_COPY_DEST_PITCH] = 64 | (64 << 16);
            r[RB_COPY_DEST_INFO] = 6 << 7;
            gpu.draw(&r, &mem, &call, &vs, &ps);
            gpu.sync_resolves(&mem);
            texel_at(&mem, phys(dest), 4, 4)
        };
        let red = [255, 0, 0, 255];
        let own = crate::ucode::FILTER_CONST;
        let (near, columns, rows) = ([0.0; 2], [4.0, 0.0], [0.0, 4.0]);
        assert_eq!(color(point, own, near), red);
        let mixed = color(linear, own, near);
        assert!((60..90).contains(&mixed[1]), "{mixed:?}");
        assert_eq!(color(linear, own & !0xF, near), red, "point asked for");
        let mixed = color(point, own & !0xF | 1 | 1 << 2, near);
        assert!((60..90).contains(&mixed[1]), "linear asked for: {mixed:?}");
        let mixed = color(point, own, columns);
        assert!((120..136).contains(&mixed[1]), "a smaller level: {mixed:?}");
        let base = own & !(3 << 4) | 2 << 4;
        assert_eq!(
            color(point, base, columns),
            red,
            "the largest level asked for"
        );
        // Four rows a pixel but no columns: only an anisotropic filter still tells those apart.
        let linear = linear | 1 << 23;
        let mixed = color(linear, own, rows);
        assert!((120..136).contains(&mixed[1]), "a smaller level: {mixed:?}");
        let mixed = color(linear, own & !(7 << 6) | 5 << 6, rows);
        assert!((60..90).contains(&mixed[1]), "16:1 asked for: {mixed:?}");
    }

    #[test]
    fn clamp_to_border_samples_the_border_color_outside_the_texture() {
        // JD2015's karaoke mask: sung glyphs sample inside a white 16x16 texture, unsung ones
        // past its edge get the border (ADR-034). Clamping to the edge colored whole lines.
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        if !gpu
            .device
            .features()
            .contains(wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER)
        {
            eprintln!("no clamp-to-border on this adapter: skipped");
            return;
        }
        let mem = GuestMemory::new().expect("guest memory");
        let phys = |va: u32| GuestMemory::virtual_to_physical(va);
        let tex = mem.alloc_physical(0x1000, 0x1000).expect("texture");
        mem.write_bytes(tex, &[255, 0, 0, 255].repeat(32 * 32))
            .unwrap();
        let rect = mem.alloc_physical(0x1000, 0x1000).expect("rect");
        for (i, f) in [0.0f32, 0.0, 32.0, 0.0, 32.0, 32.0].iter().enumerate() {
            mem.write_be_u32(rect + (i * 4) as u32, f.to_bits());
        }
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
        let vb = mem.alloc_physical(0x1000, 0x1000).expect("vb");
        let vs = shader(
            4,
            0b0101,
            &[vfetch(1, 8, 0), vfetch(2, 8, 4), mov(62, 1), mov(0, 2)],
        );
        // tfetch2D r0, r0.xy, tf1; oC0 = r0.
        let tfetch = [1 | 1 << 20 | 0b01_00 << 26, 0b011_010_001_000, 1 << 14];
        let ps = shader(2, 0b0001, &[tfetch, mov(0, 0)]);

        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[RB_SURFACE_INFO] = 64;
        r[RB_COLOR_MASK] = 0xFFFF;
        r[RB_BLENDCONTROL0] = 1 | (1 << 16);
        r[PA_SC_WINDOW_SCISSOR_BR] = 64 | (64 << 16);
        r[PA_SC_SCREEN_SCISSOR_BR] = 8192 | (8192 << 16);
        r[PA_SU_VTX_CNTL] = 1;
        r[RB_COLORCONTROL] = 7;
        let mut tf1 = fetch_8888(phys(tex), 32, 32, 32, 0, IDENTITY);
        tf1[0] |= 6 << 10 | 2 << 13; // clamp x to border, y to edge
        tf1[5] |= 1; // border color: opaque white
        r[FETCH_CONSTS + 6..FETCH_CONSTS + 12].copy_from_slice(&tf1);

        // u = 0.5 inside the texture, u = 1.5 past its right edge.
        for (x0, u) in [(0.0f32, 0.5f32), (8.0, 1.5)] {
            let x1 = x0 + 8.0;
            for (i, v) in [[x0, 0.0], [x1, 0.0], [x1, 8.0]].iter().enumerate() {
                let words = [v[0], v[1], 0.0, 1.0, u, 0.5, 0.0, 0.0];
                for (j, f) in words.iter().enumerate() {
                    mem.write_be_u32(vb + ((i * 8 + j) * 4) as u32, f.to_bits());
                }
            }
            r[RB_MODECONTROL] = 4;
            r[FETCH_CONSTS] = phys(vb) | 3;
            r[FETCH_CONSTS + 1] = 2 | (24 << 2);
            let call = DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            };
            gpu.draw(&r, &mem, &call, &vs, &ps);
        }

        r[RB_MODECONTROL] = 6;
        r[FETCH_CONSTS] = phys(rect) | 3;
        r[FETCH_CONSTS + 1] = 2 | (6 << 2);
        r[RB_COPY_CONTROL] = 1 << 20;
        r[RB_COPY_DEST_BASE] = phys(dest);
        r[RB_COPY_DEST_PITCH] = 64 | (64 << 16);
        r[RB_COPY_DEST_INFO] = 6 << 7;
        let call = DrawCall {
            prim: 8,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        gpu.sync_resolves(&mem);
        assert_eq!(texel_at(&mem, phys(dest), 4, 4), [255, 0, 0, 255], "inside");
        assert_eq!(
            texel_at(&mem, phys(dest), 12, 4),
            [255, 255, 255, 255],
            "past the edge: the border color"
        );
    }

    #[test]
    fn volume_3d_texture_uploads_and_samples_across_depth_slices() {
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let phys = |va: u32| GuestMemory::virtual_to_physical(va);

        let colors: [[u8; 4]; 4] = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ];
        // 4x4x4 tiled 3D k_8_8_8_8 texture: 32*32*4*4 = 16384 bytes.
        let tex_va = mem.alloc_physical(0x4000, 0x1000).expect("3d tex");
        let mut tex_bytes = vec![0u8; 32 * 32 * 4 * 4];
        for (z, c) in colors.iter().enumerate() {
            for y in 0..4u32 {
                for x in 0..4u32 {
                    let off = texture::tiled_3d(x, y, z as u32, 32, 32, 2) as usize;
                    tex_bytes[off..off + 4].copy_from_slice(c);
                }
            }
        }
        mem.write_bytes(tex_va, &tex_bytes).unwrap();

        let rect = mem.alloc_physical(0x1000, 0x1000).expect("rect");
        for (i, f) in [0.0f32, 0.0, 32.0, 0.0, 32.0, 32.0].iter().enumerate() {
            mem.write_be_u32(rect + (i * 4) as u32, f.to_bits());
        }
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
        let vb = mem.alloc_physical(0x1000, 0x1000).expect("vb");

        // VS fetches pos (4 floats) + uvw (4 floats) -> oPos = r1, o0 = r2.
        let vs = shader(
            4,
            0b0101,
            &[vfetch(1, 8, 0), vfetch(2, 8, 4), mov(62, 1), mov(0, 2)],
        );
        // PS: tfetch3D r0, r0.xyz, tf1; oC0 = r0 (tf1 avoids colliding with vf0 at FETCH_CONSTS+0).
        let tfetch3d = [
            1 | (1 << 20) | (0b10_01_00 << 26),
            0b011_010_001_000,
            2 << 14,
        ];
        let ps_3d = shader(2, 0b0001, &[tfetch3d, mov(0, 0)]);

        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[RB_SURFACE_INFO] = 64;
        r[RB_COLOR_MASK] = 0xFFFF;
        r[RB_BLENDCONTROL0] = 1 | (1 << 16);
        r[PA_SC_WINDOW_SCISSOR_BR] = 64 | (64 << 16);
        r[PA_SC_SCREEN_SCISSOR_BR] = 8192 | (8192 << 16);
        r[PA_SU_VTX_CNTL] = 1;
        r[RB_COLORCONTROL] = 7;
        let tf1 = [
            (1 << 31) | (1 << 22), // tiled, pitch = 32
            phys(tex_va) | 6,      // endian=0, k_8_8_8_8
            3 | (3 << 11) | (3 << 22),
            IDENTITY << 1,
            0,
            2 << 9, // dimension = 3D
        ];
        r[FETCH_CONSTS + 6..FETCH_CONSTS + 12].copy_from_slice(&tf1);

        // Draw 4 strips (x = 0..8, 8..16, 16..24, 24..32), each sampling one Z slice.
        for (slice, &want) in colors.iter().enumerate() {
            let x0 = (slice * 8) as f32;
            let x1 = x0 + 8.0;
            let z = (slice as f32 + 0.5) / 4.0;
            let verts = [
                [x0, 0.0, 0.0, 1.0, 0.5, 0.5, z, 0.0],
                [x1, 0.0, 0.0, 1.0, 0.5, 0.5, z, 0.0],
                [x1, 8.0, 0.0, 1.0, 0.5, 0.5, z, 0.0],
            ];
            for (i, v) in verts.iter().enumerate() {
                for (j, f) in v.iter().enumerate() {
                    mem.write_be_u32(vb + ((i * 8 + j) * 4) as u32, f.to_bits());
                }
            }
            r[RB_MODECONTROL] = 4;
            r[FETCH_CONSTS] = phys(vb) | 3;
            r[FETCH_CONSTS + 1] = 2 | (24 << 2);
            gpu.draw(
                &r,
                &mem,
                &DrawCall {
                    prim: 8,
                    count: 3,
                    index: IndexSource::Auto,
                },
                &vs,
                &ps_3d,
            );
            let _ = want;
        }

        // Resolve and check every slice strip!
        r[RB_MODECONTROL] = 6;
        r[FETCH_CONSTS] = phys(rect) | 3;
        r[FETCH_CONSTS + 1] = 2 | (6 << 2);
        r[RB_COPY_CONTROL] = 1 << 20;
        r[RB_COPY_DEST_BASE] = phys(dest);
        r[RB_COPY_DEST_PITCH] = 64 | (64 << 16);
        r[RB_COPY_DEST_INFO] = 6 << 7;
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs,
            &ps_3d,
        );
        gpu.sync_resolves(&mem);
        assert!(
            gpu.stats.fallback_textures.is_empty(),
            "3D texture must not fall back: {:?}",
            gpu.stats.fallback_textures
        );
        for (slice, &want) in colors.iter().enumerate() {
            assert_eq!(
                texel_at(&mem, phys(dest), slice as u32 * 8 + 4, 4),
                want,
                "3D slice {slice}"
            );
        }
    }

    #[test]
    fn a_2d_texture_read_by_a_3d_fetch_is_sampled_as_2d() {
        // Kinect Sports' materials fetch their light and shadow maps with tfetch3D.
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let phys = |va: u32| GuestMemory::virtual_to_physical(va);
        let want = [10u8, 200, 30, 255];
        let tex = mem.alloc_physical(0x1000, 0x1000).expect("texture");
        mem.write_bytes(tex, &want.repeat(0x400)).unwrap();
        let vb = mem.alloc_physical(0x1000, 0x1000).expect("vb");
        for (i, p) in [[0.0f32, 0.0], [32.0, 0.0], [32.0, 32.0]]
            .iter()
            .enumerate()
        {
            let v = [p[0], p[1], 0.0, 1.0, 0.5, 0.5, 0.0, 0.0];
            for (j, f) in v.iter().enumerate() {
                mem.write_be_u32(vb + ((i * 8 + j) * 4) as u32, f.to_bits());
            }
        }
        let vs = shader(
            4,
            0b0101,
            &[vfetch(1, 8, 0), vfetch(2, 8, 4), mov(62, 1), mov(0, 2)],
        );
        let tfetch3d = [1 | 1 << 20 | 0b10_01_00 << 26, 0b011_010_001_000, 2 << 14];
        let ps = shader(2, 0b0001, &[tfetch3d, mov(0, 0)]);
        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[RB_SURFACE_INFO] = 64;
        r[RB_COLOR_MASK] = 0xFFFF;
        r[RB_BLENDCONTROL0] = 1 | (1 << 16);
        r[PA_SC_WINDOW_SCISSOR_BR] = 64 | (64 << 16);
        r[PA_SC_SCREEN_SCISSOR_BR] = 8192 | (8192 << 16);
        r[PA_SU_VTX_CNTL] = 1;
        r[RB_COLORCONTROL] = 7;
        r[RB_MODECONTROL] = 4;
        r[FETCH_CONSTS] = phys(vb) | 3;
        r[FETCH_CONSTS + 1] = 2 | (24 << 2);
        let tf1 = [
            1 << 31 | 1 << 22,
            phys(tex) | 6,
            3 | 3 << 13,
            IDENTITY << 1,
            0,
            1 << 9,
        ];
        r[FETCH_CONSTS + 6..FETCH_CONSTS + 12].copy_from_slice(&tf1);
        let call = DrawCall {
            prim: 8,
            count: 3,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &ps);
        assert!(gpu.stats.fallback_textures.is_empty());
        let target = gpu.target(0, 64, 0);
        let (px, _) = gpu.read_back_raw(&target, [8, 8, 9, 9]);
        assert_eq!(px, want);
    }

    #[test]
    fn get_weights_tells_how_far_a_point_lies_between_texels() {
        // Kinect Party's soft shadows blend four point samples by it. With 0 they show one.
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let phys = |va: u32| GuestMemory::virtual_to_physical(va);
        let tex = mem.alloc_physical(0x1000, 0x1000).expect("texture");
        let vs = shader(
            4,
            0b0101,
            &[vfetch(1, 8, 0), vfetch(2, 8, 4), mov(62, 1), mov(0, 2)],
        );
        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[RB_SURFACE_INFO] = 64;
        r[RB_COLOR_MASK] = 0xFFFF;
        r[RB_BLENDCONTROL0] = 1 | (1 << 16);
        r[PA_SC_WINDOW_SCISSOR_BR] = 64 | (64 << 16);
        r[PA_SC_SCREEN_SCISSOR_BR] = 8192 | (8192 << 16);
        r[PA_SU_VTX_CNTL] = 1;
        r[RB_COLORCONTROL] = 7;
        r[RB_MODECONTROL] = 4;
        let tf1 = fetch_8888(phys(tex), 32, 32, 32, 0, IDENTITY);
        r[FETCH_CONSTS + 6..FETCH_CONSTS + 12].copy_from_slice(&tf1);
        // Texel centers are at .5: 16.75 is a quarter of the way from the 17th to the 18th, and
        // 8.25 three quarters from the 8th to the 9th.
        let (at, near, far) = ([16.75f32, 8.25], 64u8, 191u8);
        let half = 1 << 16 | 1 << 21; // both offsets, in half texels
        // getWeights2D r0, r0.xy, tf1, then the same with an offset, in texels, and as a 3D fetch
        // of this 2D texture, as Kinect Sports does. oC0 = r0.
        for (name, dw0, dw2, size, want) in [
            ("2D", 0, 1 << 14, 32.0, [near, far]),
            ("offset", 0, 1 << 14 | half, 32.0, [far, near]),
            ("in texels", 1 << 25, 1 << 14, 1.0, [near, far]),
            ("3D fetch", 0b10_00_00 << 26, 2 << 14, 32.0, [near, far]),
        ] {
            let vb = mem.alloc_physical(0x1000, 0x1000).expect("vb");
            for (i, p) in [[0.0f32, 0.0], [32.0, 0.0], [32.0, 32.0]]
                .iter()
                .enumerate()
            {
                let v = [p[0], p[1], 0.0, 1.0, at[0] / size, at[1] / size, 0.0, 0.0];
                for (j, f) in v.iter().enumerate() {
                    mem.write_be_u32(vb + ((i * 8 + j) * 4) as u32, f.to_bits());
                }
            }
            r[FETCH_CONSTS] = phys(vb) | 3;
            r[FETCH_CONSTS + 1] = 2 | (24 << 2);
            let weights = [19 | 1 << 20 | 0b01_00 << 26 | dw0, 0b011_010_001_000, dw2];
            let ps = shader(2, 0b0001, &[weights, mov(0, 0)]);
            let call = DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            };
            gpu.draw(&r, &mem, &call, &vs, &ps);
            let target = gpu.target(0, 64, 0);
            let (px, _) = gpu.read_back_raw(&target, [8, 8, 9, 9]);
            let close = |got: u8, want: u8| got.abs_diff(want) <= 1;
            assert!(
                close(px[0], want[0]) && close(px[1], want[1]) && px[2..] == [0, 0],
                "{name}: {px:?}, not {want:?}"
            );
        }
    }

    #[test]
    fn cube_texture_uploads_and_samples_all_six_faces() {
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let phys = |va: u32| GuestMemory::virtual_to_physical(va);

        let face_colors: [[u8; 4]; 6] = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
            [0, 255, 255, 255],
            [255, 0, 255, 255],
        ];
        // 4x4x6 tiled cube k_8_8_8_8: each face is 32*32*4 = 4096 bytes -> 24576 bytes total.
        let tex_va = mem.alloc_physical(0x6000, 0x1000).expect("cube tex");
        let mut tex_bytes = vec![0u8; 6 * 4096];
        for (face, c) in face_colors.iter().enumerate() {
            for y in 0..4u32 {
                for x in 0..4u32 {
                    let off = face * 4096 + texture::tiled_2d(x, y, 32, 2) as usize;
                    tex_bytes[off..off + 4].copy_from_slice(c);
                }
            }
        }
        mem.write_bytes(tex_va, &tex_bytes).unwrap();

        let rect = mem.alloc_physical(0x1000, 0x1000).expect("rect");
        for (i, f) in [0.0f32, 0.0, 32.0, 0.0, 32.0, 32.0].iter().enumerate() {
            mem.write_be_u32(rect + (i * 4) as u32, f.to_bits());
        }
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
        let vb = mem.alloc_physical(0x1000, 0x1000).expect("vb");

        let vs = shader(
            4,
            0b0101,
            &[vfetch(1, 8, 0), vfetch(2, 8, 4), mov(62, 1), mov(0, 2)],
        );
        // PS: tfetchCube r0, r0.xyz, tf1; oC0 = r0.
        let tfetch_cube = [
            1 | (1 << 20) | (0b10_01_00 << 26),
            0b011_010_001_000,
            3 << 14,
        ];
        let ps = shader(2, 0b0001, &[tfetch_cube, mov(0, 0)]);

        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[RB_SURFACE_INFO] = 64;
        r[RB_COLOR_MASK] = 0xFFFF;
        r[RB_BLENDCONTROL0] = 1 | (1 << 16);
        r[PA_SC_WINDOW_SCISSOR_BR] = 64 | (64 << 16);
        r[PA_SC_SCREEN_SCISSOR_BR] = 8192 | (8192 << 16);
        r[PA_SU_VTX_CNTL] = 1;
        r[RB_COLORCONTROL] = 7;
        let tf1 = [
            (1 << 31) | (1 << 22),
            phys(tex_va) | 6,
            3 | (3 << 13) | (5 << 26),
            IDENTITY << 1,
            0,
            3 << 9, // dimension = Cube
        ];
        r[FETCH_CONSTS + 6..FETCH_CONSTS + 12].copy_from_slice(&tf1);

        // Draw 6 strips passing Xenos `(1.5, 1.5, face_id)` (center of each cube face).
        for face in 0..6usize {
            let x0 = (face * 4) as f32;
            let x1 = x0 + 4.0;
            let f_id = face as f32;
            let verts = [
                [x0, 0.0, 0.0, 1.0, 1.5, 1.5, f_id, 0.0],
                [x1, 0.0, 0.0, 1.0, 1.5, 1.5, f_id, 0.0],
                [x1, 8.0, 0.0, 1.0, 1.5, 1.5, f_id, 0.0],
            ];
            for (i, v) in verts.iter().enumerate() {
                for (j, f) in v.iter().enumerate() {
                    mem.write_be_u32(vb + ((i * 8 + j) * 4) as u32, f.to_bits());
                }
            }
            r[RB_MODECONTROL] = 4;
            r[FETCH_CONSTS] = phys(vb) | 3;
            r[FETCH_CONSTS + 1] = 2 | (24 << 2);
            gpu.draw(
                &r,
                &mem,
                &DrawCall {
                    prim: 8,
                    count: 3,
                    index: IndexSource::Auto,
                },
                &vs,
                &ps,
            );
        }

        r[RB_MODECONTROL] = 6;
        r[FETCH_CONSTS] = phys(rect) | 3;
        r[FETCH_CONSTS + 1] = 2 | (6 << 2);
        r[RB_COPY_CONTROL] = 1 << 20;
        r[RB_COPY_DEST_BASE] = phys(dest);
        r[RB_COPY_DEST_PITCH] = 64 | (64 << 16);
        r[RB_COPY_DEST_INFO] = 6 << 7;
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );
        gpu.sync_resolves(&mem);
        assert!(
            gpu.stats.fallback_textures.is_empty(),
            "cube texture must not fall back: {:?}",
            gpu.stats.fallback_textures
        );
        for (face, &want) in face_colors.iter().enumerate() {
            assert_eq!(
                texel_at(&mem, phys(dest), face as u32 * 4 + 2, 4),
                want,
                "cube face {face}"
            );
        }
    }

    #[test]
    fn depth_resolve_writes_d24s8_and_d24fs8_to_guest_memory_and_clears() {
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let phys = |va: u32| GuestMemory::virtual_to_physical(va);

        let vb = mem.alloc_physical(0x1000, 0x1000).expect("vb");
        for (i, p) in [[0.0f32, 0.0], [16.0, 0.0], [0.0, 16.0]].iter().enumerate() {
            let v = [p[0], p[1], 0.25, 1.0, 1.0, 0.0, 0.0, 1.0f32];
            for (j, f) in v.iter().enumerate() {
                mem.write_be_u32(vb + ((i * 8 + j) * 4) as u32, f.to_bits());
            }
        }
        let rect = mem.alloc_physical(0x1000, 0x1000).expect("rect");
        for (i, f) in [0.0f32, 0.0, 32.0, 0.0, 32.0, 32.0].iter().enumerate() {
            mem.write_be_u32(rect + (i * 4) as u32, f.to_bits());
        }
        let dest_unorm = mem.alloc_physical(0x1_0000, 0x1000).expect("dest_unorm");
        let dest_float = mem.alloc_physical(0x1_0000, 0x1000).expect("dest_float");

        let vs = shader(
            4,
            0b0101,
            &[vfetch(1, 8, 0), vfetch(2, 8, 4), mov(62, 1), mov(0, 2)],
        );
        let ps = shader(1, 0, &[mov(0, 0)]);

        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        r[RB_SURFACE_INFO] = 64;
        r[RB_COLOR_INFO[0]] = 0;
        r[RB_DEPTH_INFO] = 0x100; // distinct EDRAM base so color/depth don't collide
        r[RB_COLOR_MASK] = 0xFFFF;
        r[RB_BLENDCONTROL0] = 1 | (1 << 16);
        r[PA_SC_WINDOW_SCISSOR_BR] = 64 | (64 << 16);
        r[PA_SC_SCREEN_SCISSOR_BR] = 8192 | (8192 << 16);
        r[PA_SU_VTX_CNTL] = 1;
        r[RB_COLORCONTROL] = 7;

        // 1. Clear depth to 0.75 and stencil to 0x5A using clear-only copy command (kNull = 3).
        r[RB_MODECONTROL] = 6;
        r[FETCH_CONSTS] = phys(rect) | 3;
        r[FETCH_CONSTS + 1] = 2 | (6 << 2);
        r[RB_COPY_CONTROL] = 4 | (1 << 9) | (3 << 20);
        r[RB_DEPTH_CLEAR] = (0xC0_0000 << 8) | 0x5A;
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );

        // 2. Draw triangle at z = 0.25 with z_enable | z_write | zfunc = Less (1).
        r[RB_MODECONTROL] = 4;
        r[RB_DEPTHCONTROL] = 2 | 4 | (1 << 4);
        r[FETCH_CONSTS] = phys(vb) | 3;
        r[FETCH_CONSTS + 1] = 2 | (24 << 2);
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 4,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );

        // 3. Resolve depth (src = 4) to k_24_8 (format 22, endian = 2 = 8in32).
        r[RB_MODECONTROL] = 6;
        r[FETCH_CONSTS] = phys(rect) | 3;
        r[FETCH_CONSTS + 1] = 2 | (6 << 2);
        r[RB_COPY_CONTROL] = 4 | (1 << 20);
        r[RB_COPY_DEST_BASE] = phys(dest_unorm);
        r[RB_COPY_DEST_PITCH] = 64 | (64 << 16);
        r[RB_COPY_DEST_INFO] = 2 | (22 << 7);
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );

        let read_d24 = |dest_phys: u32, x: u32, y: u32| -> u32 {
            let off = texture::tiled_2d(x, y, 64, 2);
            mem.read_be_u32(mem.physical_to_virtual(dest_phys + off))
        };
        // The resolve stays on the GPU: a fetch of the same surface samples it there, exactly as
        // the guest-memory path would, and nothing reaches guest memory until it is needed.
        let whole = [
            (1 << 31) | (2 << 22),
            phys(dest_unorm) | (2 << 6) | 22,
            31 | (31 << 13),
            0xB48 << 1,
            0,
            1 << 9,
        ];
        // Kinect Sports reads it as a colour too: stencil and depth bytes in an 8888 fetch.
        let as_color = |dest: u32| {
            [
                (1 << 31) | (2 << 22),
                phys(dest) | (2 << 6) | 6,
                31 | (31 << 13),
                0xB48 << 1,
                0,
                1 << 9,
            ]
        };
        assert_eq!(read_d24(phys(dest_unorm), 4, 4), 0, "not written yet");
        let on_gpu = gpu.texels(&mem, whole).expect("sampled on the GPU");
        let color_on_gpu = gpu.texels(&mem, as_color(dest_unorm)).expect("as a colour");
        assert_eq!(
            read_d24(phys(dest_unorm), 4, 4),
            0,
            "sampling did not write it"
        );
        gpu.sync_resolves(&mem);
        gpu.resolved.clear();
        assert_eq!(
            color_on_gpu,
            gpu.texels(&mem, as_color(dest_unorm)).expect("from memory"),
            "the same bytes as the guest memory path"
        );
        let from_memory = gpu.texels(&mem, whole).expect("sampled from guest memory");
        assert_eq!(on_gpu.len(), from_memory.len());
        if on_gpu.len() == 32 * 32 * 16 {
            let floats = |b: &[u8]| -> Vec<f32> {
                let c = b.as_chunks::<4>().0;
                c.iter().map(|c| f32::from_le_bytes(*c)).collect()
            };
            for (a, b) in floats(&on_gpu).iter().zip(floats(&from_memory)) {
                assert!((a - b).abs() < 1e-6, "GPU {a}, guest memory {b}");
            }
        } else {
            assert_eq!(on_gpu, from_memory);
        }
        let cov = read_d24(phys(dest_unorm), 4, 4);
        let unc = read_d24(phys(dest_unorm), 24, 24);
        assert_eq!(cov & 0xFF, 0x5A, "covered stencil");
        assert_eq!(unc & 0xFF, 0x5A, "uncovered stencil");
        assert!(
            ((cov >> 8) as f32 / 16_777_215.0 - 0.25).abs() < 1e-4,
            "covered k_24_8 depth got {:#x}",
            cov >> 8
        );
        assert!(
            ((unc >> 8) as f32 / 16_777_215.0 - 0.75).abs() < 1e-4,
            "uncovered k_24_8 depth got {:#x}",
            unc >> 8
        );
        // 3b. Sample the resolved k_24_8 guest texture back through `texture_view` (RGBA32F or RGBA8).
        let f_d24 = [
            (1 << 31) | (2 << 22),
            phys(dest_unorm) | (2 << 6) | 22,
            31 | (31 << 13),
            IDENTITY << 1,
            0,
            1 << 9,
        ];
        let sampled = gpu.texels(&mem, f_d24).expect("k_24_8 samples cleanly");
        let px_idx = (4 * 32 + 4) as usize;
        if sampled.len() == 32 * 32 * 16 {
            let d = f32::from_le_bytes(sampled[px_idx * 16..][..4].try_into().unwrap());
            assert!((d - 0.25).abs() < 1e-4, "sampled Rgba32Float depth={d}");
        } else {
            let d = sampled[px_idx * 4];
            assert!((i32::from(d) - 64).abs() <= 1, "sampled Rgba8 depth={d}");
        }
        assert!(
            gpu.stats.fallback_textures.is_empty(),
            "k_24_8 texture must not fall back: {:?}",
            gpu.stats.fallback_textures
        );

        // 4. Resolve same depth surface to k_24_8_FLOAT (format 23, endian = 2) AND clear to 1.0/0xAA.
        r[RB_COPY_CONTROL] = 4 | (1 << 9) | (1 << 20);
        r[RB_DEPTH_CLEAR] = (0xFF_FFFF << 8) | 0xAA;
        r[RB_COPY_DEST_BASE] = phys(dest_float);
        r[RB_COPY_DEST_INFO] = 2 | (23 << 7);
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );
        let color_on_gpu = gpu.texels(&mem, as_color(dest_float)).expect("as a colour");
        assert_eq!(read_d24(phys(dest_float), 4, 4), 0, "not written yet");
        gpu.sync_resolves(&mem);
        gpu.resolved.clear();
        assert_eq!(
            color_on_gpu,
            gpu.texels(&mem, as_color(dest_float)).expect("from memory"),
            "the same bytes as the guest memory path"
        );
        let cov_f = read_d24(phys(dest_float), 4, 4);
        let unc_f = read_d24(phys(dest_float), 24, 24);
        assert_eq!(cov_f & 0xFF, 0x5A, "float resolve happens before clear");
        assert!(
            (texture::f24_to_f32(cov_f >> 8) - 0.25).abs() < 1e-4,
            "covered k_24_8_FLOAT depth got {:#x}",
            cov_f >> 8
        );
        assert!(
            (texture::f24_to_f32(unc_f >> 8) - 0.75).abs() < 1e-4,
            "uncovered k_24_8_FLOAT depth got {:#x}",
            unc_f >> 8
        );

        // 5. Resolve again to confirm the post-resolve depth clear took effect (depth=1.0, stencil=0xAA).
        r[RB_COPY_CONTROL] = 4 | (1 << 20);
        r[RB_COPY_DEST_BASE] = phys(dest_unorm);
        r[RB_COPY_DEST_INFO] = 2 | (22 << 7);
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 8,
                count: 3,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );
        gpu.sync_resolves(&mem);
        let cleared = read_d24(phys(dest_unorm), 4, 4);
        assert_eq!(cleared & 0xFF, 0xAA, "cleared stencil");
        assert!(
            ((cleared >> 8) as f32 / 16_777_215.0 - 1.0).abs() < 1e-4,
            "cleared depth got {:#x}",
            cleared >> 8
        );
        assert!(
            !gpu.stats.skipped.contains_key("depth resolve"),
            "depth resolve must not be skipped: {:?}",
            gpu.stats.skipped
        );
    }

    #[test]
    fn bind_groups_let_go_of_a_replaced_texture_at_the_swap() {
        // A copy the game made of a pending resolve is a blitted texture, which the next bytes at
        // that address cannot be written to: they get a new one.
        let Some((mut gpu, mem, dest)) = draw_and_resolve(64, 16.0) else {
            return;
        };
        let copy = mem.alloc_physical(0x4000, 0x1000).expect("copy");
        let stale = mem.read_bytes(mem.physical_to_virtual(dest), 0x4000);
        mem.write_bytes(copy, &stale).expect("the game's memcpy");
        let phys = GuestMemory::virtual_to_physical(copy);
        let f = fetch_8888(phys, 32, 32, 64, 0, IDENTITY);
        let (view, old) = gpu.texture_view(&mem, f, 1);
        let layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        gpu.bind_groups
            .insert((1, 1, vec![(1, old, 0)]), group.clone());
        gpu.bind_groups
            .insert((1, 1, vec![(1, u64::MAX, 0)]), group);

        let picture: Vec<u8> = (0..0x4000u32).map(|i| (i % 251) as u8).collect();
        mem.write_bytes(copy, &picture).expect("the new picture");
        let _ = gpu.take_frame(0); // a new frame: textures are hashed again
        let (_, new) = gpu.texture_view(&mem, f, 1);
        assert_ne!(old, new, "the fetch got a new texture");
        let _ = gpu.take_frame(0);
        let held = |id| gpu.bind_groups.contains_key(&(1, 1, vec![(1, id, 0)]));
        assert!(!held(old), "the replaced texture is let go");
        assert!(held(u64::MAX), "the others stay");
    }

    #[test]
    fn texture_lru_evicts_stale_entries_when_over_budget() {
        let Ok(mut gpu) = XenosRenderer::new() else {
            return;
        };
        let dummy = make_texture(
            &gpu.device,
            4,
            4,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let stale_key = [1u32, 0, 0, 0, 0, 0];
        let fresh_key = [2u32, 0, 0, 0, 0, 0];
        gpu.textures.insert(
            stale_key,
            CachedTexture {
                seen: Watched::default(),
                epoch: 1,
                last_used: 0,
                bytes: MAX_CACHED_TEX_BYTES,
                target: dummy.clone(),
                source: 0,
            },
        );
        gpu.textures.insert(
            fresh_key,
            CachedTexture {
                seen: Watched::default(),
                epoch: 500,
                last_used: 490,
                bytes: 64 * 1024 * 1024,
                target: dummy,
                source: 0,
            },
        );
        gpu.cached_tex_bytes = MAX_CACHED_TEX_BYTES + 64 * 1024 * 1024;
        gpu.stats.swaps = 500;
        gpu.maybe_evict_textures();
        assert!(!gpu.textures.contains_key(&stale_key), "stale evicted");
        assert!(gpu.textures.contains_key(&fresh_key), "fresh kept");
        assert_eq!(gpu.cached_tex_bytes, 64 * 1024 * 1024);
    }

    #[test]
    fn a_cpu_copy_of_a_resolve_keeps_its_picture_when_over_budget() {
        let Some((mut gpu, mem, dest)) = draw_and_resolve(64, 16.0) else {
            return;
        };
        let copy = mem.alloc_physical(0x4000, 0x1000).expect("copy");
        let stale = mem.read_bytes(mem.physical_to_virtual(dest), 0x4000);
        mem.write_bytes(copy, &stale).expect("the game's memcpy");
        let f = fetch_8888(
            GuestMemory::virtual_to_physical(copy),
            32,
            32,
            64,
            0,
            IDENTITY,
        );
        let red = |gpu: &mut XenosRenderer| {
            gpu.texels(&mem, f).expect("a texture")[(4 * 32 + 4) * 4..][..4] == [255, 0, 0, 255]
        };
        assert!(red(&mut gpu), "shown from the resolve");
        gpu.sync_resolves(&mem); // the copy itself still holds the stale bytes
        gpu.cached_tex_bytes += MAX_CACHED_TEX_BYTES + 1;
        gpu.stats.swaps += TEX_EVICT_AGE_SWAPS + 1;
        gpu.cpu_epoch += 1;
        gpu.maybe_evict_textures();
        assert!(red(&mut gpu), "still the resolve's picture");
    }

    #[test]
    fn stencil_clipping_masks_hand_ring_like_kinect_sports_scaleform() {
        let Ok(mut gpu) = XenosRenderer::new() else {
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let vb = mem.alloc_physical(4096, 4096).expect("vb");
        let phys = |va: u32| va & 0x1FFF_FFFF;

        // Three full-screen quads + one left-half mask quad, each 6 vertices of vec4(x, y, z, w).
        let put_quad = |base_va: u32, x0: f32, y0: f32, x1: f32, y1: f32| {
            let verts = [
                [x0, y0, 0.5, 1.0],
                [x1, y0, 0.5, 1.0],
                [x0, y1, 0.5, 1.0],
                [x1, y0, 0.5, 1.0],
                [x1, y1, 0.5, 1.0],
                [x0, y1, 0.5, 1.0],
            ];
            for (i, v) in verts.iter().enumerate() {
                for (j, f) in v.iter().enumerate() {
                    mem.write_be_u32(base_va + (i * 4 + j) as u32 * 4, f.to_bits());
                }
            }
        };
        let full_va = vb;
        let left_va = vb + 256;
        put_quad(full_va, 0.0, 0.0, 64.0, 64.0);
        put_quad(left_va, 0.0, 0.0, 32.0, 64.0);

        let mov_const = |dest: u32, c: u32| {
            let d0 = dest | 1 << 15 | 0b1111 << 16 | 50 << 26;
            let d2 = c << 16 | c << 8 | 2 << 24;
            [d0, 0, d2]
        };
        let vs = shader(2, 0b0001, &[vfetch(1, 4, 0), mov(62, 1)]);
        let ps = shader(1, 0, &[mov_const(0, 0)]);

        let mut r = vec![0u32; 0x5000];
        r[RB_SURFACE_INFO] = 64;
        r[RB_COLOR_INFO[0]] = 0;
        r[RB_DEPTH_INFO] = 0x0001_0000; // kD24FS8 at base 0
        r[PA_SC_SCREEN_SCISSOR_BR] = 64 | (64 << 16);
        r[PA_SC_WINDOW_SCISSOR_BR] = 64 | (64 << 16);
        r[PA_CL_VTE_CNTL] = 7 << 8;
        r[RB_BLENDCONTROL0] = 1 | (1 << 16);
        r[RB_COLOR_MASK] = 0xF;
        r[RB_MODECONTROL] = 4;

        let set_color = |regs: &mut [u32], c: [f32; 4]| {
            for i in 0..4 {
                regs[ALU_CONSTS + 256 * 4 + i] = c[i].to_bits();
            }
        };
        let bind_vb = |regs: &mut [u32], va: u32| {
            regs[FETCH_CONSTS] = phys(va) | 3;
            regs[FETCH_CONSTS + 1] = 2 | (24 << 2);
        };

        // 1. Background fill: dark blue everywhere, stencil disabled.
        set_color(&mut r, [0.0, 0.0, 1.0, 1.0]);
        bind_vb(&mut r, full_va);
        r[RB_DEPTHCONTROL] = 0;
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 4,
                count: 6,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );

        // 2. Mode 5 stencil clear to 0 (Kinect Sports L20449: depth 00008701, stn 00FF0000).
        r[RB_MODECONTROL] = 5;
        r[RB_COLOR_MASK] = 0;
        r[RB_DEPTHCONTROL] = 0x0000_8701;
        r[RB_STENCILREFMASK] = 0x00FF_0000;
        bind_vb(&mut r, full_va);
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 4,
                count: 6,
                index: IndexSource::Auto,
            },
            &vs,
            &[],
        );

        // 3. Mode 5 write left-half stencil mask = 1 (Kinect Sports L20450: depth 00708771, stn 00FFFF01).
        r[RB_DEPTHCONTROL] = 0x0070_8771;
        r[RB_STENCILREFMASK] = 0x00FF_FF01;
        bind_vb(&mut r, left_va);
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 4,
                count: 6,
                index: IndexSource::Auto,
            },
            &vs,
            &[],
        );

        // 4. Mode 4 draw white full quad where stencil == 1 (Kinect Sports L20451: depth 00700271, stn 00FFFF01).
        r[RB_MODECONTROL] = 4;
        r[RB_COLOR_MASK] = 0xF;
        r[RB_DEPTHCONTROL] = 0x0070_0271;
        r[RB_STENCILREFMASK] = 0x00FF_FF01;
        set_color(&mut r, [1.0, 1.0, 1.0, 1.0]);
        bind_vb(&mut r, full_va);
        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 4,
                count: 6,
                index: IndexSource::Auto,
            },
            &vs,
            &ps,
        );

        let target = gpu.target(0, 64, 0);
        let px = gpu.read_back(&target, [0, 0, 64, 64]);
        let left = px[(32 * 64 + 16) as usize];
        let right = px[(32 * 64 + 48) as usize];
        assert!(
            left[0] > 0.9 && left[1] > 0.9 && left[2] > 0.9,
            "inside stencil mask should be white, got {left:?}"
        );
        assert!(
            right[0] < 0.1 && right[1] < 0.1 && right[2] > 0.9,
            "outside stencil mask should stay blue, got {right:?}"
        );
    }

    #[test]
    fn memexport_compute_writes_particles_into_guest_memory_with_partial_masks() {
        let Ok(mut gpu) = XenosRenderer::new() else {
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let dst_va = mem.alloc_physical(4096, 4096).expect("particle buffer");
        let dst_phys = dst_va & 0x1FFF_FFFF;
        // Pre-fill word 3 with a sentinel to prove partial write_mask (0b0111) does not clobber it.
        mem.write_be_u32(dst_va + 12, 0xCAFE_BABE);

        // Build a minimal MEMEXPORT VS:
        // CF[0]: ALLOC kind=3 size=1
        // CF[1]: EXEC_END 2 ALUs at slot 1:
        //   ALU[1]: eA (dest=32) = c0 (vmask=1111)
        //   ALU[2]: eM0 (dest=33) = c1.xyz (vmask=0111, leaving w untouched!)
        let cf0_lo = 1u32;
        let cf0_hi = (12u32 << 12) | (3u32 << 9); // ALLOC kind=3 size=1
        let cf1_lo = 1u32 | (2u32 << 12); // addr=1, count=2, seq=0 (2 ALUs)
        let cf1_hi = 2u32 << 12; // EXEC_END
        let cf_slot = [
            cf0_lo,
            cf0_hi | (cf1_lo << 16),
            (cf1_lo >> 16) | (cf1_hi << 16),
        ];
        let mov_c = |dest: u32, c: u32, vmask: u32| {
            let d0 = dest | (1 << 15) | (vmask << 16) | (50 << 26);
            let d2 = (c << 16) | (c << 8) | (2 << 24);
            [d0, 0, d2]
        };
        let mut vs = Vec::new();
        vs.extend_from_slice(&cf_slot);
        vs.extend_from_slice(&mov_c(32, 0, 0b1111));
        vs.extend_from_slice(&mov_c(33, 1, 0b0111));

        let mut r = vec![0u32; 0x5000];
        r[RB_MODECONTROL] = 0; // kEDRAMModeNone (pure MEMEXPORT!)
        // eA = [const_0x1 | (phys >> 2), 0x4B00_0000 | idx(0), endian(2=8in32) | fmt(38=32_32_32_32_FLOAT)<<8 | num(7=float)<<16, 0x4B00_0000 | count(4)]
        r[ALU_CONSTS] = (1 << 30) | (dst_phys >> 2);
        r[ALU_CONSTS + 1] = 0x4B00_0000;
        r[ALU_CONSTS + 2] = 2 | (38 << 8) | (7 << 16) | (0x4B0 << 20);
        r[ALU_CONSTS + 3] = 0x4B00_0004;
        // c1 = (1.5, -2.25, 3.75, 99.0)
        r[ALU_CONSTS + 4] = 1.5f32.to_bits();
        r[ALU_CONSTS + 5] = (-2.25f32).to_bits();
        r[ALU_CONSTS + 6] = 3.75f32.to_bits();
        r[ALU_CONSTS + 7] = 99.0f32.to_bits();

        gpu.draw(
            &r,
            &mem,
            &DrawCall {
                prim: 1,
                count: 1,
                index: IndexSource::Auto,
            },
            &vs,
            &[],
        );
        assert_eq!(f32::from_bits(mem.read_be_u32(dst_va)), 1.5);
        assert_eq!(f32::from_bits(mem.read_be_u32(dst_va + 4)), -2.25);
        assert_eq!(f32::from_bits(mem.read_be_u32(dst_va + 8)), 3.75);
        assert_eq!(
            mem.read_be_u32(dst_va + 12),
            0xCAFE_BABE,
            "unwritten w must stay untouched"
        );
        assert!(!gpu.stats.skipped.contains_key("edram mode"));
    }

    #[test]
    fn a_memexport_that_asks_for_its_own_filter_gets_it() {
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let phys = |va: u32| GuestMemory::virtual_to_physical(va);
        // Columns of red and green by turns.
        let tex = mem.alloc_physical(0x1000, 0x1000).expect("texture");
        let columns = [[255, 0, 0, 255], [0, 255, 0, 255]].concat();
        mem.write_bytes(tex, &columns.repeat(16 * 32)).unwrap();
        let out = mem.alloc_physical(0x1000, 0x1000).expect("buffer");
        let constant = |dest: u32, c: u32| {
            [
                dest | 0xF << 16 | 50 << 26,
                0,
                (c << 16) | (c << 8) | (2 << 24),
            ]
        };
        let mut green = |instruction: u32| {
            // r1 = c1; tfetch2D r1, r1.xy, tf1; eA = c0; eM0 = r1.
            let tfetch = [
                1 | 1 << 5 | 1 << 12 | 1 << 20 | 0b01_00 << 26,
                0b011_010_001_000 | instruction << 12,
                1 << 14,
            ];
            // ALLOC of a memory export, then EXEC_END of the four.
            let exec = 1 | 4 << 12 | 0b01_00 << 16;
            let mut vs = vec![1, (12 << 12 | 3 << 9) | exec << 16, exec >> 16 | 2 << 28];
            let body = [
                constant(1, 1),
                tfetch,
                constant(32 | 1 << 15, 0),
                mov(33, 1),
            ];
            vs.extend(body.as_flattened());
            let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
            // 8in32, k_32_32_32_32_FLOAT, one element.
            let format = 2 | (38 << 8) | (7 << 16) | (0x4B0 << 20);
            let to = [1 << 30 | phys(out) >> 2, 0x4B00_0000, format, 0x4B00_0001];
            r[ALU_CONSTS..ALU_CONSTS + 4].copy_from_slice(&to);
            // 0.3 of the way from the ninth column (red) to the tenth.
            r[ALU_CONSTS + 4] = (8.8f32 / 32.0).to_bits();
            r[ALU_CONSTS + 5] = 0.5f32.to_bits();
            let mut tf1 = fetch_8888(phys(tex), 32, 32, 32, 0, IDENTITY);
            tf1[3] |= 1 << 19 | 1 << 21;
            r[FETCH_CONSTS + 6..FETCH_CONSTS + 12].copy_from_slice(&tf1);
            let call = DrawCall {
                prim: 1,
                count: 1,
                index: IndexSource::Auto,
            };
            gpu.draw(&r, &mem, &call, &vs, &[]);
            gpu.finish_memexports(&mem);
            f32::from_bits(mem.read_be_u32(out + 4))
        };
        let own = crate::ucode::FILTER_CONST;
        let mixed = green(own);
        assert!((0.25..0.35).contains(&mixed), "{mixed}");
        assert_eq!(green(own & !0xF), 0.0, "point asked for");
    }

    /// Command processor with a shader that copies one vertex of 16 bytes with a memory export: its
    /// address is c0, but the first word of it is c1's.
    /// Also gives the buffer it copies in, and the packet that loads the shader.
    /// With `whole`, each draw reads its whole vertex buffer.
    fn memexport_rig(
        whole: bool,
    ) -> Option<(crate::pm4::CommandProcessor, GuestMemory, u32, Vec<u32>)> {
        use crate::pm4::{CommandProcessor, make_packet_type3, pm4_op};
        let Ok(gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return None;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let mut cp = CommandProcessor::new();
        cp.renderer = Some(Box::new(gpu));
        let buf = mem.alloc_physical(0x1000, 0x1000).expect("buffer");
        let constant = |dest: u32, c: u32, mask: u32| {
            let d0 = dest | (1 << 15) | (mask << 16) | (50 << 26);
            [d0, 0, (c << 16) | (c << 8) | (2 << 24)]
        };
        // ALLOC of a memory export, then EXEC_END: a fetch and three ALUs.
        let mut r0_write = mov(0, 0);
        r0_write[0] &= !(1 << 15);
        let first: &[_] = if whole { &[r0_write] } else { &[] };
        let n = first.len() as u32;
        let exec = 1 | (4 + n) << 12 | 1 << (16 + 2 * n);
        let mut vs = vec![1, (12 << 12 | 3 << 9) | exec << 16, exec >> 16 | 2 << 28];
        vs.extend(first.as_flattened());
        vs.extend(vfetch(1, 4, 0));
        vs.extend(constant(32, 0, 0b1110));
        vs.extend(constant(32, 1, 0b0001));
        vs.extend(mov(33, 1));
        let n = vs.len() as u32;
        let mut load = vec![make_packet_type3(pm4_op::IM_LOAD_IMMEDIATE, n as u16 + 2)];
        load.extend([0, n]);
        load.extend(vs);
        cp.execute_slice(&load, &mem);
        Some((cp, mem, buf, load))
    }

    /// Commands that copy 16 bytes from physical `from` to `to` with [`memexport_rig`]'s shader,
    /// its constants saying `to` is at `says`.
    fn memexport_copy(from: u32, to: u32, says: u32) -> Vec<u32> {
        use crate::pm4::{make_packet_type0, make_packet_type3, pm4_op};
        let mut words = vec![make_packet_type0(RB_MODECONTROL as u16, 1, false), 0];
        words.extend([make_packet_type0(FETCH_CONSTS as u16, 2, false)]);
        words.extend([from | 3, 2 | 4 << 2]);
        words.push(make_packet_type0(ALU_CONSTS as u16, 5, false));
        // 8in32, k_32_32_32_32_FLOAT, one element.
        let format = 2 | (38 << 8) | (7 << 16) | (0x4B0 << 20);
        words.extend([1 << 30 | says >> 2, 0x4B00_0000, format, 0x4B00_0001]);
        words.push(1 << 30 | to >> 2);
        let draw = 1 | 2 << 6 | 1 << 16;
        words.extend([make_packet_type3(pm4_op::DRAW_INDX_2, 1), draw]);
        words
    }

    #[test]
    fn memexports_run_together_unless_one_reads_what_another_writes() {
        let Some((mut cp, mem, buf, _)) = memexport_rig(false) else {
            return;
        };
        let phys = GuestMemory::virtual_to_physical(buf);
        let mut run = |copies: &[(u32, u32)]| {
            for i in 0..4 {
                mem.write_be_u32(buf + i * 16, (i as f32 + 1.0).to_bits());
            }
            let words: Vec<u32> = (copies.iter())
                .flat_map(|&(a, b)| memexport_copy(phys + a * 16, phys + b * 16, phys + b * 16))
                .collect();
            cp.execute_slice(&words, &mem);
            let runs = &mut cp.renderer.as_mut().expect("renderer").stats.memexport_runs;
            let now = [0, 1, 2, 3].map(|i| f32::from_bits(mem.read_be_u32(buf + i * 16)));
            (std::mem::take(runs), now)
        };
        // Everything moves one step, the last first: each reads what the next one writes over.
        let trail = [(2, 3), (1, 2), (0, 1)];
        assert_eq!(run(&trail), (1, [1.0, 1.0, 2.0, 3.0]), "a trail");
        // The other way round each needs the one before it.
        let chain = [(0, 1), (1, 2), (2, 3)];
        assert_eq!(run(&chain), (3, [1.0; 4]), "a chain");
        let twice = [(0, 3), (1, 3)];
        assert_eq!(run(&twice), (1, [1.0, 2.0, 3.0, 2.0]), "the last one wins");
    }

    #[test]
    fn memexports_are_done_before_a_command_can_see_the_difference() {
        use crate::pm4::{SWAP_SIGNATURE, make_packet_type0, make_packet_type3, pm4_op, reg};
        let Some((mut cp, mem, buf, copier)) = memexport_rig(false) else {
            return;
        };
        let phys = GuestMemory::virtual_to_physical(buf);
        // The first copy writes `there`, zeros, and nothing writes `free`.
        let (there, elsewhere, free) = (phys + 0x100, phys + 0x200, phys + 0x300);
        let ring = mem.alloc_physical(0x1000, 0x1000).expect("ring");
        cp.initialize_ring_buffer(GuestMemory::virtual_to_physical(ring), 9);
        let set = |reg: usize, value: u32| vec![make_packet_type0(reg as u16, 1, false), value];
        let packet = |op: u8, payload: &[u32]| {
            let mut words = vec![make_packet_type3(op, payload.len() as u16)];
            words.extend(payload);
            words
        };
        // A draw of three vertices of 16 bytes at `from`, or with its indices there.
        let ps = shader(1, 0, &[mov(0, 0)]);
        let vs = shader(3, 0b01, &[vfetch(1, 4, 0), mov(62, 1), mov(0, 1)]);
        let load = |stage: u32, code: &[u32]| {
            let mut payload = vec![stage, code.len() as u32];
            payload.extend(code);
            packet(pm4_op::IM_LOAD_IMMEDIATE, &payload)
        };
        let tfetch = [1 | 1 << 20 | 0b01_00 << 26, 0b011_010_001_000, 1 << 14];
        let sampling = shader(2, 0b0001, &[tfetch, mov(0, 0)]);
        let draw = |ps: &[u32], from: u32, indices: Option<u32>| {
            let mut words = [load(0, &vs), load(1, ps), set(RB_MODECONTROL, 4)].concat();
            words.extend(set(FETCH_CONSTS, from | 3));
            words.extend(set(FETCH_CONSTS + 1, 2 | 12 << 2));
            words.extend(match indices {
                Some(at) => packet(pm4_op::DRAW_INDX, &[0, 4 | 3 << 16, at, 0]),
                None => packet(pm4_op::DRAW_INDX, &[0, 4 | 2 << 6 | 3 << 16]),
            });
            words
        };
        let resolve = [
            set(RB_MODECONTROL, 6),
            packet(pm4_op::DRAW_INDX, &[0, 8 | 2 << 6 | 3 << 16]),
        ];
        // wait_info: function 3 = equal, 0x10 = memory.
        let wait = |info: u32, addr: u32| packet(pm4_op::WAIT_REG_MEM, &[info, addr, 0, !0, 0]);
        let scratch = |mask: u32| {
            let mut words = set(reg::SCRATCH_ADDR, free);
            words.extend(set(reg::SCRATCH_UMSK, mask));
            words.extend(set(reg::SCRATCH_REG0, 7));
            words
        };
        let state = [
            set(RB_SURFACE_INFO, 64),
            set(RB_COLOR_MASK, 0xF),
            set(RB_BLENDCONTROL0, 1 | 1 << 16),
            set(PA_SC_WINDOW_SCISSOR_BR, 64 | 64 << 16),
            set(PA_SC_SCREEN_SCISSOR_BR, 8192 | 8192 << 16),
            set(PA_SU_VTX_CNTL, 1),
            set(RB_COLORCONTROL, 7),
        ];
        cp.execute_slice(&state.concat(), &mem);
        for (name, between, runs) in [
            ("nothing", vec![], 1),
            (
                "a wait for a register",
                wait(3, reg::SCRATCH_REG0 as u32),
                1,
            ),
            ("a wait for memory", wait(0x13, free), 2),
            (
                "a new picture",
                packet(pm4_op::XE_SWAP, &[SWAP_SIGNATURE, free, 64, 64]),
                2,
            ),
            ("an interrupt", packet(pm4_op::INTERRUPT, &[1]), 2),
            ("a fence", packet(pm4_op::EVENT_WRITE_SHD, &[0, free, 0]), 2),
            (
                "screen extents",
                packet(pm4_op::EVENT_WRITE_EXT, &[0, free]),
                2,
            ),
            ("a write", packet(pm4_op::MEM_WRITE, &[free, 0]), 2),
            (
                "a register to memory",
                packet(pm4_op::REG_TO_MEM, &[0, free]),
                2,
            ),
            (
                "a write on a condition",
                packet(pm4_op::COND_WRITE, &[0x113, free, 0, !0, free, 0]),
                2,
            ),
            ("a scratch register", scratch(0), 1),
            ("a scratch register that goes to memory", scratch(1), 2),
            (
                "constants from elsewhere",
                packet(pm4_op::LOAD_ALU_CONSTANT, &[free, 0x40, 4]),
                1,
            ),
            (
                "constants from there",
                packet(pm4_op::LOAD_ALU_CONSTANT, &[there, 0x40, 4]),
                2,
            ),
            (
                "a shader from elsewhere",
                packet(pm4_op::IM_LOAD, &[free | 1, 3]),
                1,
            ),
            (
                "a shader from there",
                packet(pm4_op::IM_LOAD, &[there | 1, 3]),
                2,
            ),
            (
                "commands from elsewhere",
                packet(pm4_op::INDIRECT_BUFFER, &[free, 4]),
                1,
            ),
            (
                "commands from there",
                packet(pm4_op::INDIRECT_BUFFER, &[there, 4]),
                2,
            ),
            ("a draw from elsewhere", draw(&ps, free, None), 1),
            ("a draw from there", draw(&ps, there, None), 2),
            ("indices from elsewhere", draw(&ps, free, Some(free)), 1),
            ("indices from there", draw(&ps, free, Some(there)), 2),
            // Before the shader with a texture is loaded: that one is reason enough.
            ("a resolve", resolve.concat(), 2),
            ("a draw with a texture", draw(&sampling, free, None), 2),
        ] {
            mem.write_be_u32(buf + 0x100, 5.0f32.to_bits());
            mem.write_be_u32(buf + 0x200, 5.0f32.to_bits());
            let mut words = [copier.clone(), memexport_copy(phys, there, there)].concat();
            words.extend(between);
            words.extend(&copier);
            words.extend(memexport_copy(phys + 16, elsewhere, elsewhere));
            for (i, &w) in words.iter().enumerate() {
                mem.write_be_u32(ring + i as u32 * 4, w);
            }
            cp.initialize_ring_buffer(GuestMemory::virtual_to_physical(ring), 9);
            cp.mmio_write32(
                0x7FC8_0000 + reg::CP_RB_WPTR as u32 * 4,
                words.len() as u32,
                &mem,
            );
            let stats = &mut cp.renderer.as_mut().expect("renderer").stats;
            assert_eq!(std::mem::take(&mut stats.memexport_runs), runs, "{name}");
            assert_eq!(mem.read_be_u32(buf + 0x100), 0, "written after {name}");
            assert_eq!(mem.read_be_u32(buf + 0x200), 0, "written after {name}");
        }
    }

    #[test]
    fn a_memexport_that_writes_where_its_constants_do_not_say_runs_alone_from_then_on() {
        let Some((mut cp, mem, buf, _)) = memexport_rig(false) else {
            return;
        };
        let phys = GuestMemory::virtual_to_physical(buf);
        mem.write_be_u32(buf, 1.0f32.to_bits());
        let mut runs = |says: u32| {
            let words = [
                memexport_copy(phys, phys + 16, says),
                memexport_copy(phys + 32, phys + 48, says),
            ];
            cp.execute_slice(&words.concat(), &mem);
            let runs = &mut cp.renderer.as_mut().expect("renderer").stats.memexport_runs;
            std::mem::take(runs)
        };
        assert_eq!(runs(phys), 1, "as far as anyone knows");
        assert_eq!(runs(phys), 2);
        assert_eq!(mem.read_be_u32(buf + 16), 1.0f32.to_bits());
    }

    #[test]
    fn waiting_memexports_have_a_limit_on_what_they_read() {
        let Some((mut cp, mem, buf, _)) = memexport_rig(true) else {
            return;
        };
        let phys = GuestMemory::virtual_to_physical(buf);
        let size = 10 << 20;
        let big = mem.alloc_physical(size, 0x1000).expect("vertices");
        mem.write_be_u32(big, 1.0f32.to_bits());
        let words = (0..7u32).flat_map(|i| {
            let to = phys + i * 16;
            let mut copy = memexport_copy(GuestMemory::virtual_to_physical(big), to, to);
            assert_eq!(copy[4], 2 | 4 << 2, "the size of the vertex buffer");
            copy[4] = 2 | size;
            copy
        });
        cp.execute_slice(&words.collect::<Vec<_>>(), &mem);
        let stats = &cp.renderer.as_ref().expect("renderer").stats;
        assert_eq!(stats.memexport_runs, 3, "three, three and one of 10 MiB");
        for i in 0..7 {
            assert_eq!(mem.read_be_u32(buf + i * 16), 1.0f32.to_bits());
        }
    }

    #[test]
    fn a_memexport_to_two_places_its_constants_name_is_not_a_stray_one() {
        let Ok(mut gpu) = XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("guest memory");
        let buf = mem.alloc_physical(0x1000, 0x1000).expect("buffer");
        let phys = GuestMemory::virtual_to_physical(buf);
        let constant = |dest: u32, c: u32| {
            let d0 = dest | (1 << 15) | (0b1111 << 16) | (50 << 26);
            [d0, 0, (c << 16) | (c << 8) | (2 << 24)]
        };
        // Twice: ALLOC of a memory export, then two ALUs at `slot`, the last one with EXEC_END.
        let pair = |slot: u32, op: u32| {
            let exec = slot | 2 << 12;
            [1, (12 << 12 | 3 << 9) | exec << 16, exec >> 16 | op << 28]
        };
        let mut vs = [pair(2, 1), pair(4, 2)].concat();
        for (dest, c) in [(32, 0), (33, 1), (32, 2), (33, 1)] {
            vs.extend(constant(dest, c));
        }
        let mut r = vec![0u32; crate::REGISTER_FILE_SIZE];
        let stream = |to: u32| {
            let format = 2 | (38 << 8) | (7 << 16) | (0x4B0 << 20);
            [1 << 30 | to >> 2, 0x4B00_0000, format, 0x4B00_0001]
        };
        r[ALU_CONSTS..ALU_CONSTS + 4].copy_from_slice(&stream(phys));
        r[ALU_CONSTS + 4] = 1.0f32.to_bits();
        r[ALU_CONSTS + 8..ALU_CONSTS + 12].copy_from_slice(&stream(phys + 0x800));
        let call = DrawCall {
            prim: 1,
            count: 1,
            index: IndexSource::Auto,
        };
        gpu.draw(&r, &mem, &call, &vs, &[]);
        assert_eq!(mem.read_be_u32(buf), 1.0f32.to_bits());
        assert_eq!(mem.read_be_u32(buf + 0x800), 1.0f32.to_bits());
        assert!(gpu.memexports_alone.is_empty());
    }
}

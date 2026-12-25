//! Xenos microcode to WGSL (ADR-014).
//!
//! Control flow becomes a `loop` with an `if pc == i` for each CF instruction, so jumps, calls and
//! loops work without restructuring. Not a `switch pc`: FXC (DirectX 12 without dxcompiler.dll)
//! cannot compile one that writes `pc`. Temps live in `array<vec4<f32>, 64>` for relative
//! addressing.
//! Bindings (group 0): 0 float constants (VS c0-c255, PS c256-c511), 1 per-draw state, 2 vertex
//! words (VS), and for texture fetch constant `t` a texture at `16 + 2t` and a sampler at `17 + 2t`.
//! A fetch that asks for other filters than the constant's has a sampler of its own, from 80 (VS)
//! or 512 (PS).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::pm4::ShaderStage;
use crate::ucode::{
    Alu, AluSrc, Cf, Cond, FILTER_CONST, Fetch, TextureFetch, VertexFetch, decode_alu, decode_cf,
    decode_fetch, unpack_cf_pair,
};

/// A sampler of a shader: that of a texture fetch constant, with the filters a fetch asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SamplerUse {
    pub binding: u32,
    pub fetch_const: u32,
    /// `TextureFetch::filter`.
    pub filter: u32,
}

/// A texture fetch constant a shader samples, with its dimension (0 1D, 1 2D, 2 3D, 3 cube).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TextureUse {
    pub fetch_const: u32,
    pub dimension: u32,
}

/// Static word span for a vertex fetch constant whose reads all index unmodified `vid` (`r0.x`)
/// with one positive `stride`: vertex `vi` only reads words `[vi*stride + min_offset .. vi*stride + max_end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexFetchSlice {
    pub fetch_const: u32,
    pub stride: u32,
    pub min_offset: i32,
    pub max_end: i32,
}

#[derive(Debug, Clone)]
pub struct Translated {
    pub stage: ShaderStage,
    pub wgsl: String,
    /// Vertex fetch constants (0..95) the shader reads, sorted.
    pub vertex_fetch_consts: Vec<u32>,
    /// Fetch constants proven to read only a tight `[min_vi..=max_vi]` word slice.
    pub vertex_fetch_slices: Vec<VertexFetchSlice>,
    /// Textures the shader samples, sorted by fetch constant.
    pub textures: Vec<TextureUse>,
    pub samplers: Vec<SamplerUse>,
    pub writes_depth: bool,
    /// True if this vertex shader performs Xenos `MEMEXPORT` (`eA`/`eM0..eM4`).
    pub has_memexport: bool,
    /// Compute-shader WGSL capturing every `MEMEXPORT` write `(eA, eM#, slot, mask)`.
    pub memexport_wgsl: Option<String>,
}

pub fn translate(stage: ShaderStage, dwords: &[u32]) -> Translated {
    translate_flat(stage, dwords, 0)
}

/// Like [`translate`], the 3D fetches of the fetch constants in `flat` reading 2D textures.
pub fn translate_flat(stage: ShaderStage, dwords: &[u32], flat: u32) -> Translated {
    let cfs = parse_cf(dwords);
    let has_memexport = stage == ShaderStage::Vertex
        && cfs.iter().any(|cf| matches!(cf, Cf::Alloc { kind: 3, .. }));
    let mut g = Gen {
        stage,
        dwords,
        flat,
        body: String::new(),
        vfetch: BTreeSet::new(),
        vfetch_slices: BTreeMap::new(),
        r0x_is_vid: stage == ShaderStage::Vertex,
        textures: BTreeSet::new(),
        samplers: Vec::new(),
        writes_depth: false,
        has_memexport,
        prev_vfetch: VertexFetch::default(),
    };
    for (i, cf) in cfs.iter().enumerate() {
        g.cf(i as u32, *cf);
    }
    g.finish(cfs.len())
}

/// `pc` value that ends the shader.
const END: u32 = 0xFFFF;
const XYZW: [char; 4] = ['x', 'y', 'z', 'w'];

/// The CF instructions: pairs per slot, up to the first slot an `exec` points into.
fn parse_cf(dw: &[u32]) -> Vec<Cf> {
    let mut limit = dw.len() / 3;
    let mut out = Vec::new();
    let mut slot = 0;
    while slot < limit {
        for (lo, hi) in unpack_cf_pair([dw[slot * 3], dw[slot * 3 + 1], dw[slot * 3 + 2]]) {
            let cf = decode_cf(lo, hi);
            if let Cf::Exec(e) = cf
                && e.count > 0
            {
                limit = limit.min(e.address as usize);
            }
            out.push(cf);
        }
        slot += 1;
    }
    out
}

struct Gen<'a> {
    stage: ShaderStage,
    dwords: &'a [u32],
    /// Fetch constants whose 3D fetches read a 2D texture.
    flat: u32,
    body: String,
    vfetch: BTreeSet<u32>,
    vfetch_slices: BTreeMap<u32, Option<VertexFetchSlice>>,
    r0x_is_vid: bool,
    textures: BTreeSet<TextureUse>,
    samplers: Vec<SamplerUse>,
    writes_depth: bool,
    has_memexport: bool,
    prev_vfetch: VertexFetch,
}

impl Gen<'_> {
    fn is_pixel(&self) -> bool {
        self.stage == ShaderStage::Pixel
    }

    fn slot(&self, address: u32) -> [u32; 3] {
        let i = address as usize * 3;
        match self.dwords.get(i..i + 3) {
            Some(s) => [s[0], s[1], s[2]],
            None => [0; 3],
        }
    }

    fn line(&mut self, s: &str) {
        self.body.push_str("        ");
        self.body.push_str(s);
        self.body.push('\n');
    }

    fn cond(c: Cond) -> Option<String> {
        match c {
            Cond::Always => None,
            Cond::Bool { index, value } => Some(format!(
                "((draw.bools[{}][{}] >> {}u) & 1u) == {}u",
                index / 128,
                index / 32 % 4,
                index % 32,
                u32::from(value)
            )),
            Cond::Predicate(v) => Some(format!("p0 == {v}")),
        }
    }

    fn cf(&mut self, i: u32, cf: Cf) {
        let next = i + 1;
        let _ = writeln!(self.body, "      if pc == {i}u {{");
        match cf {
            Cf::Exec(e) => {
                let cond = Self::cond(e.cond);
                if let Some(c) = &cond {
                    self.line(&format!("if {c} {{"));
                }
                for k in 0..e.count {
                    if (e.sequence >> (2 * k)) & 1 != 0 {
                        self.fetch(e.address + k);
                    } else {
                        self.alu(e.address + k);
                    }
                }
                // A conditional exec-end ends the shader only when it runs: shaders finish with two
                // complementary ones.
                match (cond.is_some(), e.end) {
                    (true, true) => {
                        self.line(&format!("pc = {END}u;"));
                        self.line("} else {");
                        self.line(&format!("pc = {next}u;"));
                        self.line("}");
                    }
                    (true, false) => {
                        self.line("}");
                        self.line(&format!("pc = {next}u;"));
                    }
                    (false, end) => {
                        self.line(&format!("pc = {}u;", if end { END } else { next }));
                    }
                }
            }
            Cf::LoopStart {
                address,
                loop_id,
                repeat,
            } => {
                self.r0x_is_vid = false;
                let lc = format!("draw.loops[{}][{}]", loop_id / 4, loop_id % 4);
                self.line("ld = ld + 1;");
                self.line(&format!("ls_n[u32(ld) & 3u] = {lc} & 0xFFu;"));
                if !repeat {
                    self.line(&format!("al = i32(({lc} >> 8u) & 0xFFu);"));
                }
                self.line("ls_i[u32(ld) & 3u] = al;");
                self.line("if ls_n[u32(ld) & 3u] == 0u {");
                self.line("  ld = ld - 1; al = select(0, ls_i[u32(ld) & 3u], ld >= 0);");
                self.line(&format!("  pc = {address}u;"));
                self.line(&format!("}} else {{ pc = {next}u; }}"));
            }
            Cf::LoopEnd {
                address,
                loop_id,
                break_on,
            } => {
                self.r0x_is_vid = false;
                let lc = format!("draw.loops[{}][{}]", loop_id / 4, loop_id % 4);
                self.line("ls_n[u32(ld) & 3u] = ls_n[u32(ld) & 3u] - 1u;");
                let brk = break_on
                    .map(|v| format!(" && p0 != {v}"))
                    .unwrap_or_default();
                self.line(&format!("if ls_n[u32(ld) & 3u] != 0u{brk} {{"));
                self.line(&format!("  al = al + extractBits(i32({lc}), 16u, 8u);"));
                self.line("  ls_i[u32(ld) & 3u] = al;");
                self.line(&format!("  pc = {address}u;"));
                self.line("} else {");
                self.line("  ld = ld - 1; al = select(0, ls_i[u32(ld) & 3u], ld >= 0);");
                self.line(&format!("  pc = {next}u;"));
                self.line("}");
            }
            Cf::Call { address, cond } => {
                self.r0x_is_vid = false;
                let c = Self::cond(cond).unwrap_or_else(|| "true".into());
                self.line(&format!("if {c} {{ cs[u32(cd) & 3u] = {next}u; cd = cd + 1; pc = {address}u; }} else {{ pc = {next}u; }}"));
            }
            Cf::Return => {
                self.r0x_is_vid = false;
                self.line(&format!(
                    "if cd > 0 {{ cd = cd - 1; pc = cs[u32(cd) & 3u]; }} else {{ pc = {END}u; }}"
                ));
            }
            Cf::Jump { address, cond } => {
                self.r0x_is_vid = false;
                let c = Self::cond(cond).unwrap_or_else(|| "true".into());
                self.line(&format!("pc = select({next}u, {address}u, {c});"));
            }
            Cf::Alloc { kind: 3, .. } if self.has_memexport => {
                self.line("me_flush(vid);");
                self.line(&format!("pc = {next}u;"));
            }
            Cf::Nop | Cf::Alloc { .. } | Cf::MarkVsFetchDone => {
                self.line(&format!("pc = {next}u;"));
            }
        }
        self.body.push_str("      }\n");
    }

    /// `r[...]` for a temp index, loop-relative when `rel`.
    fn temp(index: u32, rel: bool) -> String {
        if rel {
            format!("r[u32(i32({index}) + al) & 63u]")
        } else {
            format!("r[{index}]")
        }
    }

    /// Writes `val` (a vec4 expression) to `dst` under a 4-bit `mask`.
    fn masked_store(&mut self, dst: &str, val: &str, mask: u32) {
        match mask {
            0 => {}
            0b1111 => self.line(&format!("{dst} = {val};")),
            _ => {
                for (k, c) in XYZW.iter().enumerate() {
                    if mask >> k & 1 != 0 {
                        self.line(&format!("{dst}.{c} = ({val}).{c};"));
                    }
                }
            }
        }
    }

    fn predicate_open(&mut self, p: Option<bool>) {
        if let Some(v) = p {
            self.line(&format!("if p0 == {v} {{"));
        }
    }

    fn predicate_close(&mut self, p: Option<bool>) {
        if p.is_some() {
            self.line("}");
        }
    }

    /// Stores a fetched `vec4` into `dest` under a fetch destination swizzle
    /// (3 bits per component: 0-3 select, 4 zero, 5 one, 6-7 keep).
    fn fetch_store(&mut self, dest: &str, val: &str, swizzle: u32) {
        for (k, c) in XYZW.iter().enumerate() {
            let rhs = match (swizzle >> (3 * k)) & 7 {
                s @ 0..=3 => format!("{val}.{}", XYZW[s as usize]),
                4 => "0.0".into(),
                5 => "1.0".into(),
                _ => continue,
            };
            self.line(&format!("{dest}.{c} = {rhs};"));
        }
    }

    fn fetch(&mut self, address: u32) {
        match decode_fetch(self.slot(address)) {
            Fetch::Vertex(v) => self.vertex_fetch(v),
            Fetch::Texture(t) => self.texture_fetch(t),
        }
    }

    fn vertex_fetch(&mut self, v: VertexFetch) {
        if self.is_pixel() {
            return;
        }
        let full = if v.mini { self.prev_vfetch } else { v };
        if !v.mini {
            self.prev_vfetch = v;
        }
        let k = full.const_index;
        self.vfetch.insert(k);
        let words = vertex_format_words(v.format);
        let sliceable = self.r0x_is_vid
            && !full.src_rel
            && full.src == 0
            && (full.src_swizzle & 3) == 0
            && full.stride > 0;
        let entry = self.vfetch_slices.entry(k);
        if sliceable {
            let max_end = v.offset + words;
            entry
                .and_modify(|slot| {
                    if let Some(s) = slot {
                        if s.stride == full.stride {
                            s.min_offset = s.min_offset.min(v.offset);
                            s.max_end = s.max_end.max(max_end);
                        } else {
                            *slot = None;
                        }
                    }
                })
                .or_insert(Some(VertexFetchSlice {
                    fetch_const: k,
                    stride: full.stride,
                    min_offset: v.offset,
                    max_end,
                }));
        } else {
            entry.and_modify(|slot| *slot = None).or_insert(None);
        }
        if (v.dest == 0 || v.dest_rel) && (v.dest_swizzle & 7) < 6 {
            self.r0x_is_vid = false;
        }
        self.predicate_open(v.predicate);
        self.line("{");
        let src = Self::temp(full.src, full.src_rel);
        let comp = XYZW[(full.src_swizzle & 3) as usize];
        let round = if full_index_rounded(full) {
            " + 0.5"
        } else {
            ""
        };
        self.line(&format!("let vi = i32(floor({src}.{comp}{round}));"));
        self.line(&format!(
            "let va = u32(i32(draw.vbase[{}][{}]) + {} + vi * {});",
            k / 4,
            k % 4,
            v.offset,
            full.stride
        ));
        let fetched = vertex_decode(v.format, v.signed, v.normalized, v.exp_adjust);
        self.line(&format!("let vf = {fetched};"));
        let dest = Self::temp(v.dest, v.dest_rel);
        self.fetch_store(&dest, "vf", v.dest_swizzle);
        self.line("}");
        self.predicate_close(v.predicate);
    }

    fn texture_fetch(&mut self, t: TextureFetch) {
        let dest = Self::temp(t.dest, t.dest_rel);
        if (t.dest == 0 || t.dest_rel) && (t.dest_swizzle & 7) < 6 {
            self.r0x_is_vid = false;
        }
        self.predicate_open(t.predicate);
        let k = t.const_index;
        let dim = match t.dimension {
            0 | 1 => 1,
            2 if self.flat >> k & 1 != 0 => 1,
            d => d,
        };
        match t.opcode {
            1 => {
                self.textures.insert(TextureUse {
                    fetch_const: k,
                    dimension: dim,
                });
                let src = Self::temp(t.src, t.src_rel);
                let c = |i: u32| XYZW[((t.src_swizzle >> (2 * i)) & 3) as usize];
                let (tex, smp) = (format!("t{k}"), self.sampler(k, t.filter));
                self.line("{");
                let coord = match dim {
                    1 => {
                        self.line(&format!(
                            "var uv = vec2<f32>({src}.{}, {src}.{});",
                            c(0),
                            c(1)
                        ));
                        self.line(&format!("let tsz = vec2<f32>(textureDimensions({tex}));"));
                        if t.unnormalized {
                            self.line("uv = uv / tsz;");
                        }
                        if t.offset[0] != 0 || t.offset[1] != 0 {
                            self.line(&format!(
                                "uv = uv + vec2<f32>({:.1}, {:.1}) / tsz;",
                                t.offset[0] as f32 * 0.5,
                                t.offset[1] as f32 * 0.5
                            ));
                        }
                        "uv".to_string()
                    }
                    2 => {
                        self.line(&format!(
                            "var uvw = vec3<f32>({src}.{}, {src}.{}, {src}.{});",
                            c(0),
                            c(1),
                            c(2)
                        ));
                        if t.unnormalized || t.offset != [0, 0, 0] {
                            self.line(&format!("let tsz = vec3<f32>(textureDimensions({tex}));"));
                        }
                        if t.unnormalized {
                            self.line("uvw = uvw / tsz;");
                        }
                        if t.offset != [0, 0, 0] {
                            self.line(&format!(
                                "uvw = uvw + vec3<f32>({:.1}, {:.1}, {:.1}) / tsz;",
                                t.offset[0] as f32 * 0.5,
                                t.offset[1] as f32 * 0.5,
                                t.offset[2] as f32 * 0.5
                            ));
                        }
                        "uvw".to_string()
                    }
                    _ => format!(
                        "cube_dir(vec3<f32>({src}.{}, {src}.{}, {src}.{}))",
                        c(0),
                        c(1),
                        c(2)
                    ),
                };
                let sample = if self.is_pixel() {
                    format!("textureSample({tex}, {smp}, {coord})")
                } else {
                    format!("textureSampleLevel({tex}, {smp}, {coord}, 0.0)")
                };
                self.line(&format!(
                    "let tf = from_gamma({sample}, draw.gamma[{}] >> {}u);",
                    k / 8,
                    k % 8 * 4
                ));
                self.fetch_store(&dest, "tf", t.dest_swizzle);
                self.line("}");
            }
            // getWeights: how far the point lies from the texel before it to the next, along each
            // axis. Games blend point samples by it: the soft shadows of Kinect Party and Kinect
            // Sports. No title asks for a cube's.
            19 if dim < 3 => {
                self.textures.insert(TextureUse {
                    fetch_const: k,
                    dimension: dim,
                });
                let src = Self::temp(t.src, t.src_rel);
                let c = |i: u32| XYZW[((t.src_swizzle >> (2 * i)) & 3) as usize];
                let (n, rest) = if dim == 1 {
                    (2, ", 0.0, 0.0")
                } else {
                    (3, ", 0.0")
                };
                let at: Vec<String> = (0..n).map(|i| format!("{src}.{}", c(i))).collect();
                let off: Vec<String> = (t.offset.iter().take(n as usize))
                    .map(|&o| format!("{:.1}", o as f32 * 0.5 - 0.5))
                    .collect();
                self.line("{");
                self.line(&format!("var at = vec{n}<f32>({});", at.join(", ")));
                if !t.unnormalized {
                    self.line(&format!("at = at * vec{n}<f32>(textureDimensions(t{k}));"));
                }
                self.line(&format!(
                    "let tf = vec4<f32>(fract(at + vec{n}<f32>({})){rest});",
                    off.join(", ")
                ));
                self.fetch_store(&dest, "tf", t.dest_swizzle);
                self.line("}");
            }
            16..=19 => self.fetch_store(&dest, "vec4<f32>(0.0)", t.dest_swizzle),
            _ => {}
        }
        self.predicate_close(t.predicate);
    }

    /// Operand `i` of an ALU instruction as a swizzled, negated, absolute vec4 expression.
    fn alu_src(&self, alu: &Alu, i: usize) -> String {
        let s: AluSrc = alu.src[i];
        // Constant-and-register scalar ops (42..=47) reuse src3_sel as a temp index bit: src3 is a constant.
        let const_reg = i == 2 && (42..=47).contains(&alu.scalar_op);
        let (base, abs) = if s.is_temp && !const_reg {
            (
                Self::temp(s.reg & 0x3F, s.reg & 0x40 != 0),
                s.reg & 0x80 != 0,
            )
        } else {
            // The first constant operand uses const_rel[0], a second one const_rel[1].
            let slot = alu.src[..i].iter().filter(|p| !p.is_temp).count().min(1);
            let offset = if self.is_pixel() { 256 } else { 0 };
            let idx = if alu.const_rel[slot] {
                let reg = if alu.const_rel_a0 { "a0" } else { "al" };
                format!("{offset}u + (u32(i32({}) + {reg}) & 255u)", s.reg)
            } else {
                format!("{}u", offset + s.reg)
            };
            (format!("consts.c[{idx}]"), alu.abs_constants)
        };
        let swz: String = (0..4)
            .map(|k| XYZW[(((s.swizzle >> (2 * k)) + k) & 3) as usize])
            .collect();
        let mut e = format!("{base}.{swz}");
        if abs {
            e = format!("abs({e})");
        }
        if s.negate {
            e = format!("(-{e})");
        }
        e
    }

    fn alu(&mut self, address: u32) {
        let alu = decode_alu(self.slot(address));
        self.predicate_open(alu.predicate);
        self.line("{");
        let vsrc = VECTOR_SOURCES
            .get(alu.vector_op as usize)
            .copied()
            .unwrap_or(2);
        for i in 0..vsrc {
            let e = self.alu_src(&alu, i);
            self.line(&format!("let v{i} = {e};"));
        }
        let v = self.vector_op(alu.vector_op);
        self.line(&format!("var v = {v};"));
        if alu.vector_clamp {
            self.line("v = saturate(v);");
        }
        self.scalar(&alu, vsrc == 3);
        if alu.scalar_clamp {
            self.line("s = saturate(s);");
        }
        if alu.export {
            self.export(&alu);
        } else {
            if (alu.vector_mask & 1 != 0 && (alu.vector_dest == 0 || alu.vector_dest_rel))
                || (alu.scalar_mask & 1 != 0 && (alu.scalar_dest == 0 || alu.scalar_dest_rel))
            {
                self.r0x_is_vid = false;
            }
            let vd = Self::temp(alu.vector_dest, alu.vector_dest_rel);
            self.masked_store(&vd, "v", alu.vector_mask);
            let sd = Self::temp(alu.scalar_dest, alu.scalar_dest_rel);
            self.masked_store(&sd, "vec4<f32>(s)", alu.scalar_mask);
        }
        self.line("}");
        self.predicate_close(alu.predicate);
    }

    fn vector_op(&mut self, op: u32) -> String {
        let z = "vec4<f32>(0.0)";
        let one = "vec4<f32>(1.0)";
        let cmp = |c: &str| format!("select({z}, {one}, {c})");
        match op {
            0 => "v0 + v1".into(),
            1 => "mul_l(v0, v1)".into(),
            2 => "select(v1, v0, v0 >= v1)".into(),
            3 => "select(v1, v0, v0 < v1)".into(),
            4 => cmp("v0 == v1"),
            5 => cmp("v0 > v1"),
            6 => cmp("v0 >= v1"),
            7 => cmp("v0 != v1"),
            8 => "fract(v0)".into(),
            9 => "trunc(v0)".into(),
            10 => "floor(v0)".into(),
            11 => "mul_l(v0, v1) + v2".into(),
            12 => format!("select(v2, v1, v0 == {z})"),
            13 => format!("select(v2, v1, v0 >= {z})"),
            14 => format!("select(v2, v1, v0 > {z})"),
            15 => "vec4<f32>(dot4_l(v0, v1))".into(),
            16 => "vec4<f32>(dot4_l(vec4<f32>(v0.xyz, 0.0), vec4<f32>(v1.xyz, 0.0)))".into(),
            17 => "vec4<f32>(mul1_l(v0.x, v1.x) + mul1_l(v0.y, v1.y) + v2.x)".into(),
            18 => "cube(vec3<f32>(v0.z, v0.w, v0.x))".into(),
            19 => "vec4<f32>(max(max(v0.x, v0.y), max(v0.z, v0.w)))".into(),
            20..=23 => {
                let o = ["== 0.0", "!= 0.0", "> 0.0", ">= 0.0"][(op - 20) as usize];
                self.line(&format!("p0 = v0.w == 0.0 && v1.w {o};"));
                format!("vec4<f32>(select(v0.x + 1.0, 0.0, v0.x == 0.0 && v1.x {o}))")
            }
            24..=27 => {
                let o = ["==", ">", ">=", "!="][(op - 24) as usize];
                self.line(&format!("let vk = any(v0 {o} v1);"));
                if self.is_pixel() {
                    self.line("if vk { discard; }");
                }
                "vec4<f32>(select(0.0, 1.0, vk))".into()
            }
            28 => "vec4<f32>(1.0, mul1_l(v0.y, v1.y), v0.z, v1.w)".into(),
            29 => {
                self.line("a0 = i32(clamp(floor(v0.w + 0.5), -256.0, 255.0));");
                "select(v1, v0, v0 >= v1)".into()
            }
            _ => z.into(),
        }
    }

    /// Emits `let s` for the scalar op (operand `a` from W, `b` from X or Z) and updates `ps`.
    fn scalar(&mut self, alu: &Alu, vector_uses_src3: bool) {
        let op = alu.scalar_op;
        let s3 = alu.src[2];
        // `alu_src` already applies the swizzle, so its slots are read: `a` at W, `b` at X or Z.
        let b_slot = if vector_uses_src3 { "z" } else { "x" };
        if (42..=47).contains(&op) {
            // Constant `a` (src3) with a temp `b` whose index is packed into other fields.
            let c = self.alu_src(alu, 2);
            let tmp = (op & 1) | u32::from(s3.is_temp) << 1 | ((s3.swizzle >> 2) & 0xF) << 2;
            let mut b = format!("r[{tmp}].{}", XYZW[(s3.swizzle & 3) as usize]);
            if alu.abs_constants {
                b = format!("abs({b})");
            }
            if s3.negate {
                b = format!("(-{b})");
            }
            self.line(&format!("let sa = {c}.w;"));
            self.line(&format!("let sb = {b};"));
        } else {
            let e = self.alu_src(alu, 2);
            self.line(&format!("let s3v = {e};"));
            self.line("let sa = s3v.w;");
            self.line(&format!("let sb = s3v.{b_slot};"));
        }
        let fmax = "3.402823466e+38";
        let setp = |c: &str| format!("p0 = {c}; let s0 = select(1.0, 0.0, p0);");
        let (pre, val): (String, String) = match op {
            0 => (String::new(), "sa + sb".into()),
            1 => (String::new(), "sa + ps".into()),
            2 => (String::new(), "mul1_l(sa, sb)".into()),
            3 => (String::new(), "mul1_l(sa, ps)".into()),
            4 => (
                String::new(),
                format!(
                    "select(mul1_l(sa, ps), -{fmax}, ps == -{fmax} || !finite(ps) || !finite(sb) || sb <= 0.0)"
                ),
            ),
            5 | 23 | 24 => {
                let pre = match op {
                    23 => "a0 = i32(clamp(floor(sa + 0.5), -256.0, 255.0));".into(),
                    24 => "a0 = i32(clamp(floor(sa), -256.0, 255.0));".into(),
                    _ => String::new(),
                };
                (pre, "select(sb, sa, sa >= sb)".into())
            }
            6 => (String::new(), "select(sb, sa, sa < sb)".into()),
            7 => (String::new(), "select(0.0, 1.0, sa == 0.0)".into()),
            8 => (String::new(), "select(0.0, 1.0, sa > 0.0)".into()),
            9 => (String::new(), "select(0.0, 1.0, sa >= 0.0)".into()),
            10 => (String::new(), "select(0.0, 1.0, sa != 0.0)".into()),
            11 => (String::new(), "fract(sa)".into()),
            12 => (String::new(), "trunc(sa)".into()),
            13 => (String::new(), "floor(sa)".into()),
            14 => (String::new(), "exp2(sa)".into()),
            15 => (
                String::new(),
                format!("max(select(log2(sa), 0.0, sa == 1.0), -{fmax})"),
            ),
            16 => (String::new(), "select(log2(sa), 0.0, sa == 1.0)".into()),
            17 => (
                String::new(),
                format!("clamp(select(1.0 / sa, 1.0, sa == 1.0), -{fmax}, {fmax})"),
            ),
            18 => (
                String::new(),
                "zero_inf(select(1.0 / sa, 1.0, sa == 1.0))".into(),
            ),
            19 => (String::new(), "select(1.0 / sa, 1.0, sa == 1.0)".into()),
            20 => (
                String::new(),
                format!("clamp(select(inverseSqrt(sa), 1.0, sa == 1.0), -{fmax}, {fmax})"),
            ),
            21 => (
                String::new(),
                "zero_inf(select(inverseSqrt(sa), 1.0, sa == 1.0))".into(),
            ),
            22 => (
                String::new(),
                "select(inverseSqrt(sa), 1.0, sa == 1.0)".into(),
            ),
            25 => (String::new(), "sa - sb".into()),
            26 => (String::new(), "sa - ps".into()),
            27 => (setp("sa == 0.0"), "s0".into()),
            28 => (setp("sa != 0.0"), "s0".into()),
            29 => (setp("sa > 0.0"), "s0".into()),
            30 => (setp("sa >= 0.0"), "s0".into()),
            31 => (
                "p0 = sa == 1.0;".into(),
                "select(select(sa, 1.0, sa == 0.0), 0.0, p0)".into(),
            ),
            32 => (
                "p0 = sa - 1.0 <= 0.0;".into(),
                "select(sa - 1.0, 0.0, p0)".into(),
            ),
            33 => ("p0 = false;".into(), fmax.into()),
            34 => ("p0 = sa == 0.0;".into(), "select(sa, 0.0, p0)".into()),
            35..=39 => {
                let c = [
                    "sa == 0.0",
                    "sa > 0.0",
                    "sa >= 0.0",
                    "sa != 0.0",
                    "sa == 1.0",
                ][(op - 35) as usize];
                let kill = if self.is_pixel() {
                    " if sk { discard; }"
                } else {
                    ""
                };
                (
                    format!("let sk = {c};{kill}"),
                    "select(0.0, 1.0, sk)".into(),
                )
            }
            40 => (String::new(), "sqrt(sa)".into()),
            42 | 43 => (String::new(), "mul1_l(sa, sb)".into()),
            44 | 45 => (String::new(), "sa + sb".into()),
            46 | 47 => (String::new(), "sa - sb".into()),
            48 => (String::new(), "sin(sa)".into()),
            49 => (String::new(), "cos(sa)".into()),
            _ => (String::new(), "ps".into()),
        };
        if !pre.is_empty() {
            self.line(&pre);
        }
        self.line(&format!("var s: f32 = {val};"));
        self.line("ps = s;");
    }

    fn export(&mut self, alu: &Alu) {
        let vmask = alu.vector_mask & !alu.scalar_mask;
        let smask = alu.scalar_mask & !alu.vector_mask;
        let one = alu.vector_mask & alu.scalar_mask;
        let zero = if alu.scalar_dest_rel {
            0b1111 & !(alu.vector_mask | alu.scalar_mask)
        } else {
            0
        };
        let total_mask = vmask | smask | one | zero;
        if self.stage == ShaderStage::Vertex && (32..=37).contains(&alu.vector_dest) {
            self.has_memexport = true;
            if alu.vector_dest == 32 {
                self.line("if me_ea_ok && (me_mask[0] | me_mask[1] | me_mask[2] | me_mask[3] | me_mask[4]) != 0u { me_flush(vid); }");
                self.masked_store("me_ea", "v", vmask);
                self.masked_store("me_ea", "vec4<f32>(s)", smask);
                self.masked_store("me_ea", "vec4<f32>(1.0)", one);
                self.masked_store("me_ea", "vec4<f32>(0.0)", zero);
                if total_mask != 0 {
                    self.line("me_ea_ok = true;");
                }
            } else {
                let slot = alu.vector_dest - 33;
                let dst = format!("me_data[{slot}]");
                self.masked_store(&dst, "v", vmask);
                self.masked_store(&dst, "vec4<f32>(s)", smask);
                self.masked_store(&dst, "vec4<f32>(1.0)", one);
                self.masked_store(&dst, "vec4<f32>(0.0)", zero);
                if total_mask != 0 {
                    self.line(&format!(
                        "me_mask[{slot}] = me_mask[{slot}] | {total_mask}u;"
                    ));
                }
            }
            return;
        }
        let dst = match (self.stage, alu.vector_dest) {
            (ShaderStage::Vertex, n @ 0..=15) => format!("oi[{n}]"),
            (ShaderStage::Vertex, 62) => "opos".into(),
            (ShaderStage::Vertex, 63) => "osize".into(),
            (ShaderStage::Pixel, n @ 0..=3) => format!("oc[{n}]"),
            (ShaderStage::Pixel, 61) => {
                self.writes_depth = true;
                "odepth".into()
            }
            _ => "oscratch".into(),
        };
        self.masked_store(&dst, "v", vmask);
        self.masked_store(&dst, "vec4<f32>(s)", smask);
        self.masked_store(&dst, "vec4<f32>(1.0)", one);
        self.masked_store(&dst, "vec4<f32>(0.0)", zero);
    }

    /// The name of the sampler of fetch constant `k` with `filter`.
    fn sampler(&mut self, k: u32, filter: u32) -> String {
        let known = |s: &&SamplerUse| (s.fetch_const, s.filter) == (k, filter);
        let binding = if let Some(s) = self.samplers.iter().find(known) {
            s.binding
        } else {
            let binding = match (filter, self.is_pixel()) {
                (FILTER_CONST, _) => 17 + 2 * k,
                (_, false) => 80 + self.samplers.len() as u32,
                (_, true) => 512 + self.samplers.len() as u32,
            };
            self.samplers.push(SamplerUse {
                binding,
                fetch_const: k,
                filter,
            });
            binding
        };
        format!("s{binding}")
    }

    /// The shader around the `blocks` CF instructions of the body.
    fn finish(self, blocks: usize) -> Translated {
        let mut w = String::new();
        w.push_str(PRELUDE);
        let pixel = self.is_pixel();
        if !pixel {
            w.push_str("@group(0) @binding(2) var<storage, read> vdata: array<u32>;\n");
            w.push_str(VERTEX_DECODE);
        }
        let mut tex_decls = String::new();
        for t in &self.textures {
            let ty = match t.dimension {
                2 => "texture_3d<f32>",
                3 => "texture_cube<f32>",
                _ => "texture_2d<f32>",
            };
            let k = t.fetch_const;
            let _ = writeln!(
                tex_decls,
                "@group(0) @binding({}) var t{k}: {ty};",
                16 + 2 * k
            );
        }
        for s in &self.samplers {
            let _ = writeln!(
                tex_decls,
                "@group(0) @binding({0}) var s{0}: sampler;",
                s.binding
            );
        }
        w.push_str(&tex_decls);
        if self.has_memexport {
            w.push_str(MEMEXPORT_VS_STUB);
        }
        w.push_str(INTERFACE);
        if pixel {
            let depth = if self.writes_depth {
                "  @builtin(frag_depth) depth: f32,\n"
            } else {
                ""
            };
            let _ = write!(
                w,
                "struct PsOut {{\n  @location(0) c0: vec4<f32>,\n  @location(1) c1: vec4<f32>,\n  @location(2) c2: vec4<f32>,\n  @location(3) c3: vec4<f32>,\n{depth}}}\n\n@fragment\nfn main(input: VsOut, @builtin(front_facing) front: bool) -> PsOut {{\n"
            );
        } else {
            w.push_str(VS_ENTRY);
            w.push_str("fn xvs(vid: u32) -> VsRaw {\n");
        }
        w.push_str(LOCALS);
        if pixel {
            for i in 0..16 {
                let _ = writeln!(w, "  r[{i}] = input.i{i};");
            }
            w.push_str(&param_gen());
            w.push_str("  var oc: array<vec4<f32>, 4>;\n  var odepth = vec4<f32>(input.pos.z);\n");
        } else {
            w.push_str("  r[0] = vec4<f32>(f32(vid), 0.0, 0.0, 0.0);\n");
            w.push_str(
                "  var oi: array<vec4<f32>, 16>;\n  var opos = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n  var osize = vec4<f32>(-1.0);\n",
            );
            if self.has_memexport {
                w.push_str("  me_ea_ok = false;\n  me_mask = array<u32, 5>(0u, 0u, 0u, 0u, 0u);\n");
            }
        }
        w.push_str("  loop {\n    if pc >= ");
        let _ = writeln!(w, "{END}u {{ break; }}");
        w.push_str(&self.body);
        let _ = writeln!(w, "      if pc >= {blocks}u {{ pc = {END}u; }}\n  }}");
        if pixel {
            w.push_str("  if !alpha_pass(oc[0].w, input.pos.xy) { discard; }\n");
            w.push_str("  var out: PsOut;\n  out.c0 = oc[0];\n  out.c1 = oc[1];\n  out.c2 = oc[2];\n  out.c3 = oc[3];\n");
            if self.writes_depth {
                w.push_str("  out.depth = odepth.x;\n");
            }
        } else {
            if self.has_memexport {
                w.push_str("  me_flush(vid);\n");
            }
            w.push_str("  return VsRaw(opos, oi, osize.x);\n}\n");
        }
        if pixel {
            w.push_str("  return out;\n}\n");
        }
        let memexport_wgsl = self.has_memexport.then(|| {
            let mut c = String::new();
            c.push_str(PRELUDE);
            c.push_str("@group(0) @binding(2) var<storage, read> vdata: array<u32>;\n");
            c.push_str(VERTEX_DECODE);
            c.push_str("@group(0) @binding(3) var<storage, read> vlist: array<u32>;\n");
            c.push_str(&tex_decls);
            c.push_str(MEMEXPORT_CS_DECLS);
            c.push_str("fn xvs_memexport(vid: u32) {\n");
            c.push_str(LOCALS);
            c.push_str("  r[0] = vec4<f32>(f32(vid), 0.0, 0.0, 0.0);\n");
            c.push_str(
                "  var oi: array<vec4<f32>, 16>;\n  var opos = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n  var osize = vec4<f32>(-1.0);\n",
            );
            c.push_str("  me_ea_ok = false;\n  me_mask = array<u32, 5>(0u, 0u, 0u, 0u, 0u);\n");
            c.push_str("  loop {\n    if pc >= ");
            let _ = writeln!(c, "{END}u {{ break; }}");
            c.push_str(&self.body);
            let _ = writeln!(c, "      if pc >= {blocks}u {{ pc = {END}u; }}\n  }}");
            c.push_str("  me_flush(vid);\n  _ = opos;\n  _ = osize;\n  _ = oi[0];\n}\n\n");
            c.push_str(MEMEXPORT_CS_ENTRY);
            c
        });
        Translated {
            stage: self.stage,
            wgsl: w,
            vertex_fetch_consts: self.vfetch.into_iter().collect(),
            vertex_fetch_slices: self.vfetch_slices.into_values().flatten().collect(),
            textures: self.textures.into_iter().collect(),
            samplers: self.samplers,
            writes_depth: self.writes_depth,
            has_memexport: self.has_memexport,
            memexport_wgsl,
        }
    }
}

fn full_index_rounded(_v: VertexFetch) -> bool {
    // shortcut: `is_index_rounded` is not decoded yet; indices from r0 are whole numbers.
    false
}

/// Source count per vector opcode.
const VECTOR_SOURCES: [usize; 30] = [
    2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 3, 3, 3, 3, 2, 2, 3, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
];

/// Number of 32-bit words `vertex_decode` reads starting at `va` for `format`.
fn vertex_format_words(format: u32) -> i32 {
    match format {
        6 | 7 | 16 | 17 | 25 | 31 | 33 | 36 => 1,
        26 | 32 | 34 | 37 => 2,
        57 => 3,
        35 | 38 => 4,
        _ => 0,
    }
}

/// WGSL expression decoding the vertex at word address `va` in `vdata` as a vec4.
fn vertex_decode(format: u32, signed: bool, normalized: bool, exp_adjust: i32) -> String {
    let w = |i: u32| format!("vdata[va + {i}u]");
    let f = |i: u32| format!("bitcast<f32>({})", w(i));
    let int = |word: String, off: u32, n: u32| {
        let s = u32::from(signed);
        let nm = u32::from(normalized);
        format!("vfield({word}, {off}u, {n}u, {s}u, {nm}u)")
    };
    let scaled = |v: String| {
        if exp_adjust == 0 {
            v
        } else {
            format!("({v}) * {:?}", 2f32.powi(exp_adjust))
        }
    };

    match format {
        6 => scaled(format!(
            "vec4<f32>({}, {}, {}, {})",
            int(w(0), 0, 8),
            int(w(0), 8, 8),
            int(w(0), 16, 8),
            int(w(0), 24, 8)
        )),
        7 => scaled(format!(
            "vec4<f32>({}, {}, {}, {})",
            int(w(0), 0, 10),
            int(w(0), 10, 10),
            int(w(0), 20, 10),
            int(w(0), 30, 2)
        )),
        16 => scaled(format!(
            "vec4<f32>({}, {}, {}, 1.0)",
            int(w(0), 0, 11),
            int(w(0), 11, 11),
            int(w(0), 22, 10)
        )),
        17 => scaled(format!(
            "vec4<f32>({}, {}, {}, 1.0)",
            int(w(0), 0, 10),
            int(w(0), 10, 11),
            int(w(0), 21, 11)
        )),
        25 => scaled(format!(
            "vec4<f32>({}, {}, 0.0, 1.0)",
            int(w(0), 0, 16),
            int(w(0), 16, 16)
        )),
        26 => scaled(format!(
            "vec4<f32>({}, {}, {}, {})",
            int(w(0), 0, 16),
            int(w(0), 16, 16),
            int(w(1), 0, 16),
            int(w(1), 16, 16)
        )),
        31 => format!("vec4<f32>(unpack2x16float({}), 0.0, 1.0)", w(0)),
        32 => format!(
            "vec4<f32>(unpack2x16float({}), unpack2x16float({}))",
            w(0),
            w(1)
        ),
        33 => scaled(format!("vec4<f32>({}, 0.0, 0.0, 1.0)", int(w(0), 0, 32))),
        34 => scaled(format!(
            "vec4<f32>({}, {}, 0.0, 1.0)",
            int(w(0), 0, 32),
            int(w(1), 0, 32)
        )),
        35 => scaled(format!(
            "vec4<f32>({}, {}, {}, {})",
            int(w(0), 0, 32),
            int(w(1), 0, 32),
            int(w(2), 0, 32),
            int(w(3), 0, 32)
        )),
        36 => format!("vec4<f32>({}, 0.0, 0.0, 1.0)", f(0)),
        37 => format!("vec4<f32>({}, {}, 0.0, 1.0)", f(0), f(1)),
        38 => format!("vec4<f32>({}, {}, {}, {})", f(0), f(1), f(2), f(3)),
        57 => format!("vec4<f32>({}, {}, {}, 1.0)", f(0), f(1), f(2)),
        _ => "vec4<f32>(0.0, 0.0, 0.0, 1.0)".into(),
    }
}

const PRELUDE: &str = r"diagnostic(off, derivative_uniformity);

struct Consts { c: array<vec4<f32>, 512> }
struct Draw {
  bools: array<vec4<u32>, 2>,
  loops: array<vec4<u32>, 8>,
  vbase: array<vec4<u32>, 24>,
  ndc_scale: vec4<f32>,
  ndc_offset: vec4<f32>,
  // x: alpha test function (Xenos CompareFunction), 0x100 alpha to mask with its four dither
  // offsets in bits 16-23, y: reference as f32 bits, z: PA_CL_VTE_CNTL bits 8-10.
  alpha: vec4<u32>,
  // Points and lines. xy: clip space per guest pixel, zw: size in pixels (lines: z) where the
  // vertex shader gives none.
  size: vec4<f32>,
  // x: register of the generated pixel parameter (none from 16 on), y: 1 points, 2 lines,
  // zw: smallest and largest size a vertex shader may give, as f32 bits.
  expand: vec4<u32>,
  // xy: guest pixels per host pixel, zw: window offset.
  pixel: vec4<f32>,
  // The channels each texture fetch constant gives as gamma, four bits each.
  gamma: vec4<u32>,
}
@group(0) @binding(0) var<uniform> consts: Consts;
@group(0) @binding(1) var<uniform> draw: Draw;

// The channels of `c` whose bit is set in `which`, as light. sRGB, as the host's gamma targets are
// written: the console's own curve is made of four straight lines.
fn from_gamma(c: vec4<f32>, which: u32) -> vec4<f32> {
  if (which & 15u) == 0u { return c; }
  let g = saturate(c);
  let light = select(pow((g + 0.055) / 1.055, vec4<f32>(2.4)), g / 12.92, g <= vec4<f32>(0.04045));
  let coded = (vec4<u32>(which) & vec4<u32>(1u, 2u, 4u, 8u)) != vec4<u32>(0u);
  return select(c, light, coded);
}

// Direct3D 9 multiply: zero times anything (even inf or NaN) is +0.
fn mul1_l(a: f32, b: f32) -> f32 { return select(a * b, 0.0, a == 0.0 || b == 0.0); }
fn mul_l(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return select(a * b, vec4<f32>(0.0), (a == vec4<f32>(0.0)) | (b == vec4<f32>(0.0)));
}
fn dot4_l(a: vec4<f32>, b: vec4<f32>) -> f32 { let m = mul_l(a, b); return m.x + m.y + m.z + m.w; }
fn finite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7F800000u) != 0x7F800000u; }
fn zero_inf(x: f32) -> f32 { return select(x, 0.0, !finite(x) && x == x); }
fn cube(d: vec3<f32>) -> vec4<f32> {
  let a = abs(d);
  if a.z >= a.x && a.z >= a.y {
    return vec4<f32>(-d.y, select(d.x, -d.x, d.z < 0.0), 2.0 * d.z, select(4.0, 5.0, d.z < 0.0));
  }
  if a.y >= a.x {
    return vec4<f32>(select(d.z, -d.z, d.y < 0.0), d.x, 2.0 * d.y, select(2.0, 3.0, d.y < 0.0));
  }
  return vec4<f32>(-d.y, select(-d.z, d.z, d.x < 0.0), 2.0 * d.x, select(0.0, 1.0, d.x < 0.0));
}
// Inverse of Xenos `cube` + `mad 1.5`: maps `(s + 1, t + 1, face_id)` back to a cube direction.
fn cube_dir(c: vec3<f32>) -> vec3<f32> {
  let s = (c.x - 1.5) * 2.0;
  let t = (c.y - 1.5) * 2.0;
  switch u32(clamp(floor(c.z), 0.0, 5.0)) {
    case 0u: { return vec3<f32>(1.0, -t, -s); }
    case 1u: { return vec3<f32>(-1.0, -t, s); }
    case 2u: { return vec3<f32>(s, 1.0, t); }
    case 3u: { return vec3<f32>(s, -1.0, -t); }
    case 4u: { return vec3<f32>(s, -t, 1.0); }
    default: { return vec3<f32>(-s, -t, -1.0); }
  }
}
fn alpha_pass(a: f32, pos: vec2<f32>) -> bool {
  // Alpha to mask on a one-sample target, as Xenia: the quad's x picks the high bit of the
  // offset's index and y the low one; the pixel is covered where alpha >= 1 - offset / 4
  // (NaN is not).
  if (draw.alpha.x & 0x100u) != 0u {
    let q = vec2<u32>(floor(pos * draw.pixel.xy)) & vec2<u32>(1u);
    let offset = (draw.alpha.x >> (16u + 2u * (q.x * 2u + q.y))) & 3u;
    if !(a >= 1.0 - f32(offset) / 4.0) { return false; }
  }
  let r = bitcast<f32>(draw.alpha.y);
  switch draw.alpha.x & 7u {
    case 0u: { return false; }
    case 1u: { return a < r; }
    case 2u: { return a == r; }
    case 3u: { return a <= r; }
    case 4u: { return a > r; }
    case 5u: { return a != r; }
    case 6u: { return a >= r; }
    default: { return true; }
  }
}
";

const VERTEX_DECODE: &str = r"// An n-bit vertex component at bit `off`, signed and/or normalized like Direct3D 9.
fn vfield(w: u32, off: u32, n: u32, signed: u32, normalized: u32) -> f32 {
  if signed != 0u {
    let v = f32(extractBits(bitcast<i32>(w), off, n));
    if normalized == 0u { return v; }
    return max(v / f32((1u << (n - 1u)) - 1u), -1.0);
  }
  let v = f32(extractBits(w, off, n));
  if normalized == 0u { return v; }
  return v / f32(select((1u << n) - 1u, 0xFFFFFFFFu, n == 32u));
}
";

const INTERFACE: &str = r"
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) i0: vec4<f32>, @location(1) i1: vec4<f32>, @location(2) i2: vec4<f32>,
  @location(3) i3: vec4<f32>, @location(4) i4: vec4<f32>, @location(5) i5: vec4<f32>,
  @location(6) i6: vec4<f32>, @location(7) i7: vec4<f32>, @location(8) i8: vec4<f32>,
  @location(9) i9: vec4<f32>, @location(10) i10: vec4<f32>, @location(11) i11: vec4<f32>,
  @location(12) i12: vec4<f32>, @location(13) i13: vec4<f32>, @location(14) i14: vec4<f32>,
  @location(15) i15: vec4<f32>,
}

";

/// Xenos' generated parameter: pixel position (the sign of x tells back faces, the sign of y
/// points) and the place inside a point sprite, which the vertex entry point left there.
///
/// Its register is known only at the draw. `r[draw.expand.x]` would make the host GPU keep all of
/// `r` in memory for each pixel, in every pixel shader: a plain copy of 1200x720 took 9 ms.
fn param_gen() -> String {
    let mut s = String::from(
        "  if draw.expand.x < 16u {
    let at = abs(floor(input.pos.xy * draw.pixel.xy) - draw.pixel.zw);
    let point = draw.expand.y == 1u;
    let gen = vec2<f32>(select(-at.x, at.x, front || point), select(at.y, -at.y, point));
    switch draw.expand.x {
",
    );
    for i in 0..16 {
        let _ = writeln!(
            s,
            "      case {i}u: {{ r[{i}] = vec4<f32>(gen, select(vec2<f32>(0.0), r[{i}].xy, point)); }}"
        );
    }
    s + "      default: {}\n    }\n  }\n"
}

/// The vertex entry point: `vlist[vertex_index]` is a guest vertex index, or, with bit 31 set,
/// corner `(e >> 28) & 3` of the second triangle of the rectangle whose three vertices start at
/// `vlist[e & 0x0FFFFFFF]`, or, with bit 30 set too, corner `(e >> 28) & 3` of the quad that shows
/// the point, or the line to the next entry, there. Then Xenia's `vtx_*_fmt` fixups and the guest-to-host NDC transform.
const VS_ENTRY: &str = r"struct VsRaw { pos: vec4<f32>, oi: array<vec4<f32>, 16>, size: f32 }
@group(0) @binding(3) var<storage, read> vlist: array<u32>;

// Xenia's rectangle list geometry shader: the fourth corner mirrors the vertex opposite the
// longest edge (a, b); the second triangle is (b, a, a + b - c).
fn rect_vertex(v0: VsRaw, v1: VsRaw, v2: VsRaw, sel: u32) -> VsRaw {
  let e12 = v2.pos.xy - v1.pos.xy;
  let e20 = v0.pos.xy - v2.pos.xy;
  let e01 = v1.pos.xy - v0.pos.xy;
  let d12 = dot(e12, e12);
  let d20 = dot(e20, e20);
  let d01 = dot(e01, e01);
  var a = v1;
  var b = v2;
  var c = v0;
  if !(d20 < d12 && d01 < d12) {
    if d01 < d20 { a = v2; b = v0; c = v1; } else { a = v0; b = v1; c = v2; }
  }
  if sel == 0u { return b; }
  if sel == 1u { return a; }
  var o: VsRaw;
  o.pos = a.pos + b.pos - c.pos;
  for (var i = 0; i < 16; i++) { o.oi[i] = a.oi[i] + b.oi[i] - c.oi[i]; }
  return o;
}

// Xenia's vtx_*_fmt fixups and the guest-to-host NDC transform.
fn host_position(raw: vec4<f32>) -> vec4<f32> {
  var p = raw;
  // draw.alpha.z: PA_CL_VTE_CNTL bits 8-10 (vtx_xy_fmt, vtx_z_fmt, vtx_w0_fmt).
  let fl = draw.alpha.z;
  if (fl & 4u) == 0u { p.w = 1.0 / p.w; }
  if (fl & 1u) != 0u { p = vec4<f32>(p.xy * p.w, p.zw); }
  if (fl & 2u) != 0u { p.z = p.z * p.w; }
  return vec4<f32>(p.xyz * draw.ndc_scale.xyz + draw.ndc_offset.xyz * p.w, p.w);
}

@vertex
fn main(@builtin(vertex_index) n: u32) -> VsOut {
  let e = vlist[n];
  var v: VsRaw;
  var out: VsOut;
  let k = e & 0x0FFFFFFFu;
  let corner = vec2<u32>((e >> 28u) & 1u, (e >> 29u) & 1u);
  if (e & 0x80000000u) == 0u {
    v = xvs(e);
    out.pos = host_position(v.pos);
  } else if (e & 0x40000000u) == 0u {
    v = rect_vertex(xvs(vlist[k]), xvs(vlist[k + 1u]), xvs(vlist[k + 2u]), (e >> 28u) & 3u);
    out.pos = host_position(v.pos);
  } else if draw.expand.y == 1u {
    v = xvs(vlist[k]);
    out.pos = host_position(v.pos);
    var size = draw.size.zw;
    if v.size >= 0.0 {
      size = vec2<f32>(clamp(v.size, bitcast<f32>(draw.expand.z), bitcast<f32>(draw.expand.w)));
    }
    let side = vec2<f32>(corner) - 0.5;
    out.pos += vec4<f32>(side * vec2<f32>(1.0, -1.0) * size * draw.size.xy * out.pos.w, 0.0, 0.0);
    // A loop, since FXC (DirectX 12 without dxcompiler.dll) cannot write `oi[draw.expand.x]`.
    for (var i = 0u; i < 16u; i++) {
      if i == draw.expand.x { v.oi[i] = vec4<f32>(vec2<f32>(corner), 0.0, 0.0); }
    }
  } else {
    let other = xvs(vlist[k + 1u - corner.x]);
    v = xvs(vlist[k + corner.x]);
    out.pos = host_position(v.pos);
    let far = host_position(other.pos);
    // shortcut: a line that crosses the camera plane gets a wrong angle, clip it if one shows.
    let along = (far.xy / far.w - out.pos.xy / out.pos.w) / draw.size.xy;
    let across = vec2<f32>(-along.y, along.x) / max(length(along), 1e-6);
    // Both ends see the line from their own side: the same corner must be on the same side.
    let side = (f32(corner.y) - 0.5) * select(1.0, -1.0, corner.x == 1u) * draw.size.z;
    out.pos += vec4<f32>(across * side * draw.size.xy * out.pos.w, 0.0, 0.0);
  }
  out.i0 = v.oi[0]; out.i1 = v.oi[1]; out.i2 = v.oi[2]; out.i3 = v.oi[3];
  out.i4 = v.oi[4]; out.i5 = v.oi[5]; out.i6 = v.oi[6]; out.i7 = v.oi[7];
  out.i8 = v.oi[8]; out.i9 = v.oi[9]; out.i10 = v.oi[10]; out.i11 = v.oi[11];
  out.i12 = v.oi[12]; out.i13 = v.oi[13]; out.i14 = v.oi[14]; out.i15 = v.oi[15];
  return out;
}

";

const MEMEXPORT_VS_STUB: &str = r"
var<private> me_ea: vec4<f32> = vec4<f32>(0.0);
var<private> me_ea_ok: bool = false;
var<private> me_data: array<vec4<f32>, 5>;
var<private> me_mask: array<u32, 5>;
fn me_flush(vid: u32) {
  _ = vid;
  me_ea_ok = false;
  me_mask = array<u32, 5>(0u, 0u, 0u, 0u, 0u);
}
";

const MEMEXPORT_CS_DECLS: &str = r"
struct MemExpRec {
  ea: vec4<u32>,
  data: vec4<f32>,
  info: vec4<u32>,
}
struct MemExpOut {
  count: atomic<u32>,
  _p0: u32,
  _p1: u32,
  _p2: u32,
  recs: array<MemExpRec>,
}
@group(0) @binding(4) var<storage, read_write> memexp_out: MemExpOut;

var<private> me_ea: vec4<f32> = vec4<f32>(0.0);
var<private> me_ea_ok: bool = false;
var<private> me_data: array<vec4<f32>, 5>;
var<private> me_mask: array<u32, 5>;

fn me_flush(vid: u32) {
  if me_ea_ok {
    let ea = bitcast<vec4<u32>>(me_ea);
    for (var s: u32 = 0u; s < 5u; s = s + 1u) {
      let m = me_mask[s];
      if m != 0u {
        let idx = atomicAdd(&memexp_out.count, 1u);
        if idx < arrayLength(&memexp_out.recs) {
          memexp_out.recs[idx] = MemExpRec(ea, me_data[s], vec4<u32>(s, m, vid, 1u));
        }
        me_mask[s] = 0u;
      }
    }
  }
  me_ea_ok = false;
}
";

const MEMEXPORT_CS_ENTRY: &str = r"@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if gid.x >= draw.alpha.w { return; }
  xvs_memexport(vlist[gid.x]);
}
";

const LOCALS: &str = "  var r: array<vec4<f32>, 64>;
  var pc: u32 = 0u;
  var p0: bool = false;
  var a0: i32 = 0;
  var al: i32 = 0;
  var ps: f32 = 0.0;
  var ls_i: array<i32, 4>;
  var ls_n: array<u32, 4>;
  var ld: i32 = -1;
  var cs: array<u32, 4>;
  var cd: i32 = 0;
  var oscratch = vec4<f32>(0.0);
";

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(t: &Translated) {
        let module = naga::front::wgsl::parse_str(&t.wgsl)
            .unwrap_or_else(|e| panic!("{}\n{}", e.emit_to_string(&t.wgsl), t.wgsl));
        assert_eq!(module.entry_points.len(), 1, "one entry point");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}\n{}", t.wgsl));
    }

    /// CF slot 0: `exece` of `count` instructions at slot 1 with `sequence`, then a nop.
    fn shader(count: u32, sequence: u32, instrs: &[[u32; 3]]) -> Vec<u32> {
        let exec_lo = 1 | count << 12 | sequence << 16;
        let mut dw = vec![exec_lo, 2 << 12, 0];
        instrs.iter().for_each(|i| dw.extend_from_slice(i));
        dw
    }

    /// `max dest, r<src>, r<src>` (a move), exporting when `export`.
    fn mov(dest: u32, src: u32, export: bool) -> [u32; 3] {
        let d0 = dest | u32::from(export) << 15 | 0b1111 << 16 | 50 << 26;
        let d2 = src << 16 | src << 8 | 2 << 24 | 1 << 31 | 1 << 30;
        [d0, 0, d2]
    }

    #[test]
    fn a_vertex_shader_fetches_a_vertex_and_exports_the_position() {
        // vfetch r1, r0.x, vf0, FMT_32_32_32_32_FLOAT, stride 4; then oPos = r1.
        let vfetch = [1 << 5 | 1 << 12 | 1 << 19, 0b011_010_001_000 | 38 << 16, 4];
        let t = translate(
            ShaderStage::Vertex,
            &shader(2, 0b0001, &[vfetch, mov(62, 1, true)]),
        );
        validate(&t);
        assert_eq!(t.vertex_fetch_consts, vec![0]);
    }

    #[test]
    fn a_vertex_shader_reads_its_index_from_the_vertex_list_and_builds_rect_corners() {
        let t = translate(ShaderStage::Vertex, &shader(1, 0, &[mov(62, 0, true)]));
        validate(&t);
        let module = naga::front::wgsl::parse_str(&t.wgsl).expect("parses");
        let has = |name: &str| {
            module
                .global_variables
                .iter()
                .any(|(_, g)| g.name.as_deref() == Some(name))
        };
        assert!(
            has("vlist"),
            "vertex indices come from the vlist storage buffer"
        );
        let f = |name: &str| {
            module
                .functions
                .iter()
                .any(|(_, f)| f.name.as_deref() == Some(name))
        };
        assert!(
            f("xvs") && f("rect_vertex"),
            "the body runs per vertex, rects combine three"
        );
    }

    #[test]
    fn a_pixel_shader_samples_a_texture_and_exports_a_color() {
        // tfetch2D r0, r0.xy, tf3; then oC0 = r0.
        let tfetch = [1 | 3 << 20 | 0b01_00 << 26, 0b011_010_001_000, 1 << 14];
        let t = translate(
            ShaderStage::Pixel,
            &shader(2, 0b0001, &[tfetch, mov(0, 0, true)]),
        );
        validate(&t);
        assert_eq!(
            t.textures,
            vec![TextureUse {
                fetch_const: 3,
                dimension: 1
            }]
        );
    }

    #[test]
    fn a_texture_sampled_with_two_filters_has_two_samplers() {
        let tfetch = |filter: u32| {
            [
                1 | 3 << 20 | 0b01_00 << 26,
                0b011_010_001_000 | filter << 12,
                1 << 14,
            ]
        };
        let point = FILTER_CONST & !0xF;
        let t = translate(
            ShaderStage::Pixel,
            &shader(
                4,
                0b00_01_01_01,
                &[
                    tfetch(FILTER_CONST),
                    tfetch(point),
                    tfetch(point),
                    mov(0, 0, true),
                ],
            ),
        );
        validate(&t);
        let samplers: Vec<_> = t.samplers.iter().map(|s| (s.binding, s.filter)).collect();
        assert_eq!(samplers, [(17 + 2 * 3, FILTER_CONST), (513, point)]);
        assert_eq!(t.textures.len(), 1);
    }

    #[test]
    fn a_pixel_shader_that_picks_no_register_at_run_time_has_fixed_indices_only() {
        let t = translate(ShaderStage::Pixel, &shader(1, 0, &[mov(0, 0, true)]));
        validate(&t);
        let main = t.wgsl.split("@fragment").nth(1).expect("entry point");
        for index in main.split("r[").skip(1) {
            let index = index.split(']').next().unwrap_or_default();
            assert!(index.parse::<u32>().is_ok(), "r[{index}]\n{main}");
        }
    }

    #[test]
    fn a_conditional_exec_end_only_ends_the_shader_when_it_runs() {
        // cexece b130: oC0 = r0; cexece !b130: oC0 = r1. Kinect Sports' materials end like this,
        // the tone-mapped colour or the plain one: ending at the first leaves the colour unset.
        let cexece = |slot: u32, value: u32| (slot | 1 << 12, 4 << 12 | 130 << 2 | value << 10);
        let ((lo0, hi0), (lo1, hi1)) = (cexece(1, 1), cexece(2, 0));
        let mut dw = vec![lo0, hi0 | lo1 << 16, lo1 >> 16 | hi1 << 16];
        dw.extend(mov(0, 0, true));
        dw.extend(mov(0, 1, true));
        let t = translate(ShaderStage::Pixel, &dw);
        validate(&t);
        let first = t.wgsl.rsplit("if pc == 0u {").next().unwrap();
        let first = first.split("if pc == 1u {").next().unwrap();
        let lines: Vec<&str> = first.lines().map(str::trim).collect();
        let else_at = lines.iter().position(|l| *l == "} else {");
        let else_at = else_at.unwrap_or_else(|| panic!("no else:\n{first}"));
        assert_eq!(lines[else_at - 1], "pc = 65535u;", "{first}");
        assert_eq!(lines[else_at + 1], "pc = 1u;", "{first}");
    }

    #[test]
    fn get_weights_of_a_3d_texture_has_three() {
        // getWeights3D r0, r0.xyz, tf1; oC0 = r0.
        let weights = [
            19 | 1 << 20 | (0b10_01_00 << 26),
            0b011_010_001_000,
            2 << 14,
        ];
        let t = translate(
            ShaderStage::Pixel,
            &shader(2, 0b0001, &[weights, mov(0, 0, true)]),
        );
        validate(&t);
        assert!(t.wgsl.contains("var t1: texture_3d<f32>;"), "{}", t.wgsl);
        assert!(t.wgsl.contains("fract(at + vec3<f32>("), "{}", t.wgsl);
    }

    #[test]
    fn a_pixel_shader_samples_3d_and_cube_textures() {
        // tfetch3D r0, r0.xyz, tf1; tfetchCube r1, r0.xyz, tf2; oC0 = r0.
        let tfetch3d = [1 | 1 << 20 | (0b10_01_00 << 26), 0b011_010_001_000, 2 << 14];
        let tfetch_cube = [
            1 | (1 << 12) | 2 << 20 | (0b10_01_00 << 26),
            0b011_010_001_000,
            3 << 14,
        ];
        let t = translate(
            ShaderStage::Pixel,
            &shader(3, 0b00_01_01, &[tfetch3d, tfetch_cube, mov(0, 0, true)]),
        );
        validate(&t);
        assert!(t.wgsl.contains("var t1: texture_3d<f32>;"), "{}", t.wgsl);
        assert!(t.wgsl.contains("var t2: texture_cube<f32>;"), "{}", t.wgsl);
        assert!(t.wgsl.contains("cube_dir("), "{}", t.wgsl);
        assert_eq!(
            t.textures,
            vec![
                TextureUse {
                    fetch_const: 1,
                    dimension: 2
                },
                TextureUse {
                    fetch_const: 2,
                    dimension: 3
                },
            ]
        );
    }

    #[test]
    fn every_vector_and_scalar_opcode_translates() {
        for stage in [ShaderStage::Vertex, ShaderStage::Pixel] {
            let mut instrs = Vec::new();
            for op in 0..30u32 {
                let scalar = [
                    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                    22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 42,
                    43, 44, 45, 46, 47, 48, 49, 50,
                ];
                for &s in &scalar {
                    if (op + s) % 7 != 0 && op != 0 {
                        continue;
                    }
                    let d0 = 2 | 3 << 8 | 0b0111 << 16 | 0b1000 << 20 | s << 26;
                    let d1 = 1 << 28 | 1 << 27 | 0x1B << 16 | 1 << 24;
                    let d2 = 0x41 << 16 | 5 << 8 | 7 | op << 24 | 1 << 31 | 1 << 29;
                    instrs.push([d0, d1, d2]);
                }
            }
            // Six instructions per exec; chain execs in CF slots ahead of the instructions.
            let execs = instrs.len().div_ceil(6);
            let cf_slots = execs.div_ceil(2) as u32;
            let mut dw = vec![0u32; cf_slots as usize * 3];
            for e in 0..execs {
                let n = (instrs.len() - e * 6).min(6) as u32;
                let lo = (cf_slots + e as u32 * 6) | n << 12;
                let hi = if e + 1 == execs { 2 << 12 } else { 1 << 12 };
                let slot = e / 2 * 3;
                if e % 2 == 0 {
                    dw[slot] = lo;
                    dw[slot + 1] |= hi;
                } else {
                    dw[slot + 1] |= lo << 16;
                    dw[slot + 2] = lo >> 16 | hi << 16;
                }
            }
            instrs.iter().for_each(|i| dw.extend_from_slice(i));
            validate(&translate(stage, &dw));
        }
    }

    /// The register component a `let {name} = ...;` line reads, following every swizzle in it.
    fn picked(wgsl: &str, name: &str) -> char {
        let find = |n: &str| {
            let start = wgsl
                .find(&format!("let {n} = "))
                .unwrap_or_else(|| panic!("no {n}: {wgsl}"))
                + n.len()
                + 7;
            wgsl[start..start + wgsl[start..].find(';').unwrap()].to_string()
        };
        let mut expr = find(name);
        if expr.contains("s3v") {
            expr = expr.replace("s3v", &find("s3v"));
        }
        let mut comps: Vec<char> = "xyzw".chars().collect();
        for seg in expr
            .split('.')
            .filter(|g| !g.is_empty() && g.chars().all(|c| "xyzw".contains(c)))
        {
            comps = seg
                .chars()
                .map(|c| comps["xyzw".find(c).unwrap()])
                .collect();
        }
        comps[0]
    }

    #[test]
    fn scalar_operands_read_the_swizzled_component_of_the_raw_register_once() {
        // src3 swizzle slots (relative): x -> z, y -> y, z -> z, w -> x.
        let swz = 2 | 1 << 6;
        // mul_const_0 (42): a = c19 at slot w (x), b = r0 at slot x (z), as JD2015's UI uv shader.
        let d0 = 1 << 8 | 0b0001 << 20 | 42 << 26;
        let t = translate(ShaderStage::Vertex, &shader(1, 0, &[[d0, swz, 19]]));
        validate(&t);
        assert_eq!(picked(&t.wgsl, "sa"), 'x', "{}", t.wgsl);
        assert_eq!(picked(&t.wgsl, "sb"), 'z', "{}", t.wgsl);
        // adds (0) on temp r7 with the same swizzle: a = r7.x, b = r7.z.
        let d0 = 1 << 8 | 0b0001 << 20;
        let t = translate(
            ShaderStage::Vertex,
            &shader(1, 0, &[[d0, swz, 7 | 1 << 29]]),
        );
        validate(&t);
        assert_eq!(picked(&t.wgsl, "sa"), 'x', "{}", t.wgsl);
        assert_eq!(picked(&t.wgsl, "sb"), 'z', "{}", t.wgsl);
    }

    #[test]
    fn a_constant_and_register_scalar_op_reads_src3_as_a_constant_even_with_its_temp_bit_set() {
        // subsc0 r1.x = c5.w - r2.x: src3_sel (bit 29) is bit 1 of the temp index here, not "src3 is a temp".
        let d0 = 1 << 8 | 0b0001 << 20 | 46 << 26;
        let d2 = 5 | 2 << 24 | 1 << 29;
        let t = translate(ShaderStage::Pixel, &shader(1, 0, &[[d0, 0, d2]]));
        validate(&t);
        assert!(t.wgsl.contains("let sa = consts.c[261u]"), "{}", t.wgsl);
        assert!(t.wgsl.contains("let sb = r[2].x;"), "{}", t.wgsl);
    }

    #[test]
    fn loops_jumps_and_calls_translate() {
        // 0: loop_start (skip to 4) | 1: exec 1 alu at slot 4
        // 2: loop_end (body 1)      | 3: cjmp p0 -> 5
        // 4: call 6 (always)        | 5: exece 1 alu at slot 4
        // 6: return
        let cf = |lo: u32, hi: u32| (lo, hi);
        let list = [
            cf(4 | 1 << 16, 7 << 12),
            cf(4 | 1 << 12, 1 << 12),
            cf(1 | 1 << 16, 8 << 12),
            cf(5 | 1 << 14, 11 << 12 | 1 << 10),
            cf(6 | 1 << 13, 9 << 12),
            cf(4 | 1 << 12, 2 << 12),
            cf(0, 10 << 12),
            cf(0, 0),
        ];
        let mut dw = Vec::new();
        for pair in list.chunks(2) {
            let ((a0, a1), (b0, b1)) = (pair[0], pair[1]);
            dw.extend_from_slice(&[a0, a1 | b0 << 16, b0 >> 16 | b1 << 16]);
        }
        dw.extend_from_slice(&mov(1, 1, false));
        validate(&translate(ShaderStage::Pixel, &dw));
    }

    #[test]
    fn vertex_fetch_slice_records_tight_word_span_and_disables_if_r0x_mutated() {
        // Two vfetch on vf0 reading r0.x: stride 6, offset 0 (fmt 57 = 3 words) and offset 4 (fmt 37 = 2 words).
        let vf_a = [1 << 12 | 1 << 19, 0b011_010_001_000 | 57 << 16, 6];
        let vf_b = [2 << 12 | 1 << 19, 0b011_010_001_000 | 37 << 16, 6 | 4 << 8];
        let t = translate(
            ShaderStage::Vertex,
            &shader(3, 0b01_0101, &[vf_a, vf_b, mov(62, 1, true)]),
        );
        validate(&t);
        assert_eq!(
            t.vertex_fetch_slices,
            vec![VertexFetchSlice {
                fetch_const: 0,
                stride: 6,
                min_offset: 0,
                max_end: 6
            }]
        );

        // If an ALU writes r0.x before the vfetch, the fetch cannot be sliced by vid.
        let t2 = translate(
            ShaderStage::Vertex,
            &shader(3, 0b01_0100, &[mov(0, 1, false), vf_a, mov(62, 1, true)]),
        );
        validate(&t2);
        assert!(t2.vertex_fetch_slices.is_empty());

        // If a vfetch reads from a non-r0.x register (e.g. r1.x), slicing is disabled.
        let vf_r1 = [1 << 5 | 1 << 12 | 1 << 19, 0b011_010_001_000 | 57 << 16, 6];
        let t3 = translate(
            ShaderStage::Vertex,
            &shader(2, 0b0101, &[vf_r1, mov(62, 1, true)]),
        );
        validate(&t3);
        assert!(t3.vertex_fetch_slices.is_empty());
    }

    /// Writes the corpus translations to `generated/shaders_wgsl/` for reading.
    /// Run with `cargo test -p xenrust-gpu dump_corpus_wgsl -- --ignored`.
    #[test]
    #[ignore]
    fn dump_corpus_wgsl() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../generated");
        // `SHADERS=dir` reads another dump, such as one taken from a pipeline file, into `dir_wgsl`.
        let (dir, out) = match std::env::var("SHADERS") {
            Ok(d) => (d.clone().into(), format!("{d}_wgsl").into()),
            Err(_) => (root.join("shaders"), root.join("shaders_wgsl")),
        };
        std::fs::create_dir_all(&out).unwrap();
        for e in std::fs::read_dir::<&std::path::Path>(&dir)
            .unwrap()
            .flatten()
        {
            let name = e.file_name().to_string_lossy().into_owned();
            let stage = if name.starts_with("vs") {
                ShaderStage::Vertex
            } else {
                ShaderStage::Pixel
            };
            let bytes = std::fs::read(e.path()).unwrap();
            let dw: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            let t = translate(stage, &dw);
            let header = format!(
                "// vfetch {:?} textures {:?}\n",
                t.vertex_fetch_consts, t.textures
            );
            std::fs::write(out.join(format!("{name}.wgsl")), header + &t.wgsl).unwrap();
        }
    }

    /// Every shader JD2015 loaded in a `--dump-shaders` run, when the corpus is present locally.
    #[test]
    fn the_jd2015_shader_corpus_translates() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../generated/shaders");
        let Ok(entries) = std::fs::read_dir(&dir) else {
            eprintln!("skipped: no corpus at {}", dir.display());
            return;
        };
        let mut n = 0;
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let stage = if name.starts_with("vs") {
                ShaderStage::Vertex
            } else {
                ShaderStage::Pixel
            };
            let bytes = std::fs::read(e.path()).unwrap();
            let dw: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            let t = translate(stage, &dw);
            let module = naga::front::wgsl::parse_str(&t.wgsl)
                .unwrap_or_else(|err| panic!("{name}: {}", err.emit_to_string(&t.wgsl)));
            assert_eq!(module.entry_points.len(), 1, "{name}: one entry point");
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|err| panic!("{name}: {err:?}"));
            n += 1;
        }
        eprintln!("{n} corpus shaders translated");
    }

    #[test]
    fn memexport_shaders_translate_and_validate_compute_wgsl() {
        // Synthetic MEMEXPORT VS: ALLOC kind=3 -> eA(32), eM0(33), eM3(36).
        let cf0_lo = 2u32;
        let cf0_hi = (12u32 << 12) | (3u32 << 9);
        let cf1_lo = 1u32 | (3u32 << 12);
        let cf1_hi = 2u32 << 12;
        let mut dw = vec![
            cf0_lo,
            cf0_hi | (cf1_lo << 16),
            (cf1_lo >> 16) | (cf1_hi << 16),
        ];
        dw.extend_from_slice(&mov(32, 0, true));
        dw.extend_from_slice(&mov(33, 1, true));
        dw.extend_from_slice(&mov(36, 2, true));
        let t = translate(ShaderStage::Vertex, &dw);
        assert!(t.has_memexport);
        validate(&t);
        let cs = t.memexport_wgsl.as_deref().expect("compute wgsl");
        let module = naga::front::wgsl::parse_str(cs)
            .unwrap_or_else(|e| panic!("{}\n{cs}", e.emit_to_string(cs)));
        assert_eq!(module.entry_points.len(), 1);
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}\n{cs}"));

        // Also validate real Kinect Sports MEMEXPORT shaders when the local corpus is present.
        let ks_dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../generated/ks/shaders_bw");
        for name in ["vs_b143666d8e692ea0.bin", "vs_4033d2baed4643c5.bin"] {
            let path = ks_dir.join(name);
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let words: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            let kt = translate(ShaderStage::Vertex, &words);
            assert!(kt.has_memexport, "{name} must detect memexport");
            validate(&kt);
            let kcs = kt.memexport_wgsl.as_deref().expect("ks compute wgsl");
            let km = naga::front::wgsl::parse_str(kcs)
                .unwrap_or_else(|e| panic!("{name}: {}\n{kcs}", e.emit_to_string(kcs)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&km)
            .unwrap_or_else(|e| panic!("{name}: {e:?}\n{kcs}"));
        }
    }
}

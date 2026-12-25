//! Xenos shader microcode decoding, bit for bit as Xenia's `gpu/ucode.h` lays it out.
//!
//! A shader is a list of 96-bit slots. Control flow (CF) instructions are 48 bits, two per slot,
//! at the start of the shader; `exec` CF instructions point at later slots holding 96-bit ALU or
//! fetch instructions, with two `sequence` bits per instruction telling which kind each one is.

/// Where an `exec`, call or jump takes its condition from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cond {
    Always,
    /// Runs when bool constant `index` equals `value`.
    Bool {
        index: u32,
        value: bool,
    },
    /// Runs when the predicate register equals the value.
    Predicate(bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Exec {
    /// First instruction slot (in 96-bit units from the shader start).
    pub address: u32,
    pub count: u32,
    /// Two bits per instruction, low first: bit 0 set = fetch, clear = ALU.
    pub sequence: u32,
    /// The shader ends after this exec.
    pub end: bool,
    pub cond: Cond,
    pub predicate_clean: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cf {
    Nop,
    Exec(Exec),
    LoopStart {
        address: u32,
        loop_id: u32,
        repeat: bool,
    },
    /// `break_on`: a predicated break leaves the loop when the predicate equals it.
    LoopEnd {
        address: u32,
        loop_id: u32,
        break_on: Option<bool>,
    },
    Call {
        address: u32,
        cond: Cond,
    },
    Return,
    Jump {
        address: u32,
        cond: Cond,
    },
    Alloc {
        kind: u32,
        size: u32,
    },
    MarkVsFetchDone,
}

/// One ALU source operand as encoded; the translator resolves temp/constant addressing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AluSrc {
    /// Temp: index in bits 0..6, relative in bit 6, absolute value in bit 7. Constant: 0..255.
    pub reg: u32,
    pub is_temp: bool,
    /// Two bits per component, relative to the component (`(swz >> 2i) + i) & 3`).
    pub swizzle: u32,
    pub negate: bool,
}

/// A co-issued vector + scalar ALU instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Alu {
    pub vector_op: u32,
    pub scalar_op: u32,
    pub vector_dest: u32,
    pub vector_dest_rel: bool,
    pub scalar_dest: u32,
    pub scalar_dest_rel: bool,
    /// Both results go to export register `vector_dest` instead of temps.
    pub export: bool,
    pub vector_mask: u32,
    pub scalar_mask: u32,
    pub vector_clamp: bool,
    pub scalar_clamp: bool,
    pub abs_constants: bool,
    pub predicate: Option<bool>,
    /// Relative constants add `a0` when set, the loop counter `aL` otherwise.
    pub const_rel_a0: bool,
    /// Relative addressing of the first and second constant operands.
    pub const_rel: [bool; 2],
    pub src: [AluSrc; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VertexFetch {
    pub dest: u32,
    pub dest_rel: bool,
    /// Three bits per component: 0-3 xyzw, 4 zero, 5 one, 7 keep.
    pub dest_swizzle: u32,
    pub src: u32,
    pub src_rel: bool,
    pub src_swizzle: u32,
    /// Vertex fetch constant 0..95 (`const_index * 3 + const_index_sel`).
    pub const_index: u32,
    /// In dwords.
    pub stride: u32,
    /// In dwords.
    pub offset: i32,
    pub format: u32,
    pub signed: bool,
    pub normalized: bool,
    pub exp_adjust: i32,
    /// Reuses the previous full fetch's source, constant and stride.
    pub mini: bool,
    pub predicate: Option<bool>,
}

/// `TextureFetch::filter` when mag (2 bits), min (2), mip (2) and anisotropy (3) are all those of
/// the fetch constant, each part with all its bits set.
pub const FILTER_CONST: u32 = 0x1FF;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TextureFetch {
    /// 1 fetch; 16-19 queries; 24-26 set LOD or gradients.
    pub opcode: u32,
    pub dest: u32,
    pub dest_rel: bool,
    pub dest_swizzle: u32,
    pub src: u32,
    pub src_rel: bool,
    /// Two bits per coordinate (xyz).
    pub src_swizzle: u32,
    pub const_index: u32,
    pub unnormalized: bool,
    /// 0 1D, 1 2D, 2 3D, 3 cube.
    pub dimension: u32,
    /// Texel offsets in half texels.
    pub offset: [i32; 3],
    /// The filters the instruction asks for, or `FILTER_CONST` parts to take from the constant.
    pub filter: u32,
    /// In 1/16 of a mip level.
    pub lod_bias: i32,
    pub fetch_valid_only: bool,
    pub predicate: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fetch {
    Vertex(VertexFetch),
    Texture(TextureFetch),
}

/// Splits a 96-bit slot into its two CF instructions, each as (low 32 bits, high 16 bits).
pub fn unpack_cf_pair(dw: [u32; 3]) -> [(u32, u32); 2] {
    [
        (dw[0], dw[1] & 0xFFFF),
        ((dw[1] >> 16) | (dw[2] << 16), dw[2] >> 16),
    ]
}

/// `n` bits of `v` starting at bit `lo`.
fn bits(v: u32, lo: u32, n: u32) -> u32 {
    (v >> lo) & ((1u32 << n) - 1)
}

/// Sign-extended `n` bits of `v` starting at bit `lo`.
fn sbits(v: u32, lo: u32, n: u32) -> i32 {
    ((v << (32 - lo - n)) as i32) >> (32 - n)
}

fn bit(v: u32, lo: u32) -> bool {
    (v >> lo) & 1 != 0
}

/// `dw0` is the low 32 bits of the instruction, `dw1` the high 16.
pub fn decode_cf(dw0: u32, dw1: u32) -> Cf {
    let opcode = bits(dw1, 12, 4);
    let exec = |cond, end, predicate_clean| {
        Cf::Exec(Exec {
            address: bits(dw0, 0, 12),
            count: bits(dw0, 12, 3),
            sequence: bits(dw0, 16, 12),
            end,
            cond,
            predicate_clean,
        })
    };
    let bool_cond = Cond::Bool {
        index: bits(dw1, 2, 8),
        value: bit(dw1, 10),
    };
    // Calls and jumps: unconditional, else predicated, else on a bool constant.
    let branch_cond = if bit(dw0, 13) {
        Cond::Always
    } else if bit(dw0, 14) {
        Cond::Predicate(bit(dw1, 10))
    } else {
        bool_cond
    };
    match opcode {
        1 | 2 => exec(Cond::Always, opcode == 2, bit(dw1, 9)),
        3 | 4 => exec(bool_cond, opcode == 4, false),
        13 | 14 => exec(bool_cond, opcode == 14, true),
        5 | 6 => exec(Cond::Predicate(bit(dw1, 10)), opcode == 6, bit(dw1, 9)),
        7 => Cf::LoopStart {
            address: bits(dw0, 0, 13),
            loop_id: bits(dw0, 16, 5),
            repeat: bit(dw0, 13),
        },
        8 => Cf::LoopEnd {
            address: bits(dw0, 0, 13),
            loop_id: bits(dw0, 16, 5),
            break_on: bit(dw0, 21).then_some(bit(dw1, 10)),
        },
        9 => Cf::Call {
            address: bits(dw0, 0, 13),
            cond: branch_cond,
        },
        10 => Cf::Return,
        11 => Cf::Jump {
            address: bits(dw0, 0, 13),
            cond: branch_cond,
        },
        12 => Cf::Alloc {
            kind: bits(dw1, 9, 2),
            size: bits(dw0, 0, 3),
        },
        15 => Cf::MarkVsFetchDone,
        _ => Cf::Nop,
    }
}

pub fn decode_alu(dw: [u32; 3]) -> Alu {
    let [d0, d1, d2] = dw;
    let src = |i: u32| AluSrc {
        reg: bits(d2, 16 - 8 * i, 8),
        is_temp: bit(d2, 31 - i),
        swizzle: bits(d1, 16 - 8 * i, 8),
        negate: bit(d1, 26 - i),
    };
    Alu {
        vector_op: bits(d2, 24, 5),
        scalar_op: bits(d0, 26, 6),
        vector_dest: bits(d0, 0, 6),
        vector_dest_rel: bit(d0, 6),
        scalar_dest: bits(d0, 8, 6),
        scalar_dest_rel: bit(d0, 14),
        export: bit(d0, 15),
        vector_mask: bits(d0, 16, 4),
        scalar_mask: bits(d0, 20, 4),
        vector_clamp: bit(d0, 24),
        scalar_clamp: bit(d0, 25),
        abs_constants: bit(d0, 7),
        predicate: bit(d1, 28).then_some(bit(d1, 27)),
        const_rel_a0: bit(d1, 29),
        const_rel: [bit(d1, 31), bit(d1, 30)],
        src: [src(0), src(1), src(2)],
    }
}

pub fn decode_fetch(dw: [u32; 3]) -> Fetch {
    let [d0, d1, d2] = dw;
    let opcode = bits(d0, 0, 5);
    if opcode == 0 {
        return Fetch::Vertex(VertexFetch {
            dest: bits(d0, 12, 6),
            dest_rel: bit(d0, 18),
            dest_swizzle: bits(d1, 0, 12),
            src: bits(d0, 5, 6),
            src_rel: bit(d0, 11),
            src_swizzle: bits(d0, 30, 2),
            const_index: bits(d0, 20, 5) * 3 + bits(d0, 25, 2),
            stride: bits(d2, 0, 8),
            offset: sbits(d2, 8, 23),
            format: bits(d1, 16, 6),
            signed: bit(d1, 12),
            normalized: !bit(d1, 13),
            exp_adjust: sbits(d1, 24, 6),
            mini: bit(d1, 30),
            predicate: bit(d1, 31).then_some(bit(d2, 31)),
        });
    }
    Fetch::Texture(TextureFetch {
        opcode,
        dest: bits(d0, 12, 6),
        dest_rel: bit(d0, 18),
        dest_swizzle: bits(d1, 0, 12),
        src: bits(d0, 5, 6),
        src_rel: bit(d0, 11),
        src_swizzle: bits(d0, 26, 6),
        const_index: bits(d0, 20, 5),
        unnormalized: bit(d0, 25),
        dimension: bits(d2, 14, 2),
        offset: [sbits(d2, 16, 5), sbits(d2, 21, 5), sbits(d2, 26, 5)],
        filter: bits(d1, 12, 9),
        lod_bias: sbits(d2, 2, 7),
        fetch_valid_only: bit(d0, 19),
        predicate: bit(d1, 31).then_some(bit(d2, 31)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_holds_two_cf_instructions() {
        let pair = unpack_cf_pair([0x1111_2222, 0x3333_4444, 0x5555_6666]);
        assert_eq!(pair[0], (0x1111_2222, 0x4444));
        assert_eq!(pair[1], (0x6666_3333, 0x5555));
    }

    #[test]
    fn exec_fields() {
        let dw0 = 0x12 | 5 << 12 | 0b1001 << 16;
        let dw1 = 2 << 12 | 1 << 9; // exece, predicate clean
        let want = Exec {
            address: 0x12,
            count: 5,
            sequence: 0b1001,
            end: true,
            cond: Cond::Always,
            predicate_clean: true,
        };
        assert_eq!(decode_cf(dw0, dw1), Cf::Exec(want));
    }

    #[test]
    fn conditional_execs_read_a_bool_constant_or_the_predicate() {
        let Cf::Exec(e) = decode_cf(3, 3 << 12 | 0x2A << 2 | 1 << 10) else {
            panic!("cexec");
        };
        assert_eq!(
            (e.cond, e.end),
            (
                Cond::Bool {
                    index: 0x2A,
                    value: true
                },
                false
            )
        );
        let Cf::Exec(e) = decode_cf(3, 14 << 12 | 0x05 << 2) else {
            panic!("cexece pred clean");
        };
        assert_eq!(
            (e.cond, e.end),
            (
                Cond::Bool {
                    index: 5,
                    value: false
                },
                true
            )
        );
        let Cf::Exec(e) = decode_cf(3, 6 << 12) else {
            panic!("exece predicated");
        };
        assert_eq!((e.cond, e.end), (Cond::Predicate(false), true));
    }

    #[test]
    fn loops_jumps_calls_and_alloc() {
        assert_eq!(
            decode_cf(7 | 1 << 13 | 3 << 16, 7 << 12),
            Cf::LoopStart {
                address: 7,
                loop_id: 3,
                repeat: true
            }
        );
        assert_eq!(
            decode_cf(2 | 4 << 16 | 1 << 21, 8 << 12 | 1 << 10),
            Cf::LoopEnd {
                address: 2,
                loop_id: 4,
                break_on: Some(true)
            }
        );
        assert_eq!(
            decode_cf(9 | 1 << 13, 11 << 12),
            Cf::Jump {
                address: 9,
                cond: Cond::Always
            }
        );
        assert_eq!(
            decode_cf(9 | 1 << 14, 11 << 12),
            Cf::Jump {
                address: 9,
                cond: Cond::Predicate(false)
            }
        );
        assert_eq!(
            decode_cf(4, 9 << 12 | 0x11 << 2 | 1 << 10),
            Cf::Call {
                address: 4,
                cond: Cond::Bool {
                    index: 0x11,
                    value: true
                }
            }
        );
        assert_eq!(decode_cf(0, 10 << 12), Cf::Return);
        assert_eq!(
            decode_cf(3, 12 << 12 | 2 << 9),
            Cf::Alloc { kind: 2, size: 3 }
        );
        assert_eq!(decode_cf(0, 15 << 12), Cf::MarkVsFetchDone);
    }

    #[test]
    fn alu_fields() {
        let dw0 = 5 | 1 << 15 | 0b1010 << 16 | 0b0101 << 20 | 1 << 24 | 22 << 26;
        let dw1 = 0x1B << 16 | 1 << 25 | 1 << 27 | 1 << 28 | 1 << 30;
        let dw2 = 0x83 << 16 | 7 << 8 | 255 | 11 << 24 | 1 << 31;
        let alu = decode_alu([dw0, dw1, dw2]);
        assert_eq!((alu.vector_op, alu.scalar_op), (11, 22));
        assert_eq!((alu.vector_dest, alu.export), (5, true));
        assert_eq!((alu.vector_mask, alu.scalar_mask), (0b1010, 0b0101));
        assert!(alu.vector_clamp && !alu.scalar_clamp);
        assert_eq!(alu.predicate, Some(true));
        assert_eq!(alu.const_rel, [false, true]);
        let s1 = AluSrc {
            reg: 0x83,
            is_temp: true,
            swizzle: 0x1B,
            negate: false,
        };
        let s2 = AluSrc {
            reg: 7,
            is_temp: false,
            swizzle: 0,
            negate: true,
        };
        let s3 = AluSrc {
            reg: 255,
            is_temp: false,
            swizzle: 0,
            negate: false,
        };
        assert_eq!(alu.src, [s1, s2, s3]);
    }

    #[test]
    fn vertex_fetch_fields() {
        let dw0 = 3 << 5 | 4 << 12 | 1 << 19 | 2 << 20 | 1 << 25 | 1 << 30;
        let dw1 = 0b111_101_001_000 | 1 << 12 | 57 << 16 | 0b11_1101 << 24 | 1 << 31;
        let dw2 = 12 | ((-5i32 as u32) & 0x7F_FFFF) << 8 | 1 << 31;
        let Fetch::Vertex(v) = decode_fetch([dw0, dw1, dw2]) else {
            panic!("vertex fetch");
        };
        assert_eq!((v.src, v.dest, v.src_swizzle), (3, 4, 1));
        assert_eq!(v.const_index, 7);
        assert_eq!(v.dest_swizzle, 0b111_101_001_000);
        assert_eq!((v.format, v.signed, v.normalized), (57, true, true));
        assert_eq!((v.exp_adjust, v.stride, v.offset), (-3, 12, -5));
        assert_eq!((v.mini, v.predicate), (false, Some(true)));
    }

    #[test]
    fn texture_fetch_fields() {
        let dw0 = 1 | 2 << 5 | 6 << 12 | 9 << 20 | 1 << 25 | 0b10_01_00 << 26;
        let dw1 = 0b001_000_010_011;
        let dw2 = ((-16i32 as u32) & 0x7F) << 2 | 1 << 14 | ((-2i32 as u32) & 0x1F) << 16 | 3 << 21;
        let Fetch::Texture(t) = decode_fetch([dw0, dw1, dw2]) else {
            panic!("texture fetch");
        };
        assert_eq!((t.opcode, t.src, t.dest, t.const_index), (1, 2, 6, 9));
        assert_eq!(
            (t.src_swizzle, t.dest_swizzle),
            (0b10_01_00, 0b001_000_010_011)
        );
        assert!(t.unnormalized);
        assert_eq!((t.dimension, t.lod_bias, t.offset), (1, -16, [-2, 3, 0]));
        assert_eq!(t.predicate, None);
    }
}

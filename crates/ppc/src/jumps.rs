//! Finds the C library's `setjmp` and `longjmp`, which no translated function can do by itself:
//! `longjmp` returns into the middle of a function that called `setjmp` some calls ago.

use std::collections::BTreeSet;

use xenrust_xex::XexImage;

use crate::analysis::BinaryAnalysis;

/// Where a game has `setjmp` and `longjmp`, and which functions call `setjmp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuestJumps {
    pub setjmp: u32,
    pub longjmp: u32,
    pub setjmp_callers: BTreeSet<u32>,
}

/// Finds `setjmp` and `longjmp` by the jump buffer they fill and read back. `None` when the game
/// lacks either.
pub fn locate_jumps(xex: &XexImage, analysis: &BinaryAnalysis) -> Option<GuestJumps> {
    let find = |opcode| {
        analysis
            .functions
            .values()
            .find(|f| {
                let len = f.end.saturating_sub(f.start) as usize;
                xex.guest_slice(f.start, len)
                    .is_some_and(|code| moves_saved_fprs(code, opcode))
            })
            .map(|f| f.start)
    };
    let setjmp = find(STFD)?;
    let longjmp = find(LFD)?;
    let setjmp_callers = analysis
        .functions
        .values()
        .filter(|f| f.direct_calls.contains(&setjmp))
        .map(|f| f.start)
        .collect();
    Some(GuestJumps {
        setjmp,
        longjmp,
        setjmp_callers,
    })
}

const LFD: u32 = 50;
const STFD: u32 = 54;

/// Whether `code` moves f14 to f31 between the registers and the start of a buffer, in order. The
/// compiler's own save and restore helpers use negative offsets from the end of a stack frame.
fn moves_saved_fprs(code: &[u8], opcode: u32) -> bool {
    let words: Vec<u32> = code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_be_bytes(*w))
        .collect();
    words.windows(18).any(|run| {
        let buffer = run[0] & 0x001F_0000;
        (0u32..)
            .zip(run)
            .all(|(i, &w)| w == (opcode << 26) | ((14 + i) << 21) | buffer | (i * 8))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fprs(opcode: u32, base: u32, offset: impl Fn(u32) -> u32) -> Vec<u8> {
        (0..18u32)
            .flat_map(|i| {
                ((opcode << 26) | ((14 + i) << 21) | (base << 16) | (offset(i) & 0xFFFF))
                    .to_be_bytes()
            })
            .collect()
    }

    #[test]
    fn the_jump_buffer_tells_setjmp_and_longjmp_from_the_stack_frame_helpers() {
        let mflr = 0x7C08_02A6u32.to_be_bytes();
        let setjmp = [mflr.to_vec(), fprs(STFD, 3, |i| i * 8)].concat();
        let longjmp = [mflr.to_vec(), fprs(LFD, 7, |i| i * 8)].concat();
        let savefpr = fprs(STFD, 12, |i| (i * 8).wrapping_sub(0x98));
        assert!(moves_saved_fprs(&setjmp, STFD));
        assert!(!moves_saved_fprs(&setjmp, LFD));
        assert!(moves_saved_fprs(&longjmp, LFD));
        assert!(!moves_saved_fprs(&savefpr, STFD));
        assert!(!moves_saved_fprs(&setjmp[..40], STFD));
    }
}

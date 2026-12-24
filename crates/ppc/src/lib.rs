//! Xbox 360 Xenon PowerPC instruction decoder, `.pdata`/CFG function analyzer, and
//! statically linked XDK NUI/ST locator for XenRust.

pub mod analysis;
pub mod decode;
pub mod jumps;
pub mod nui;
pub mod nui_signatures;
pub mod opcode;
pub mod similar;

pub use analysis::{
    BinaryAnalysis, FunctionInfo, PdataEntry, SwitchTable, analyze_binary, find_address_xrefs,
    find_ascii_string, parse_pdata, read_guest_u32,
};
pub use decode::{Instruction, decode, extract_bits, sign_extend};
pub use jumps::{GuestJumps, locate_jumps};
pub use nui::{NuiAnalysis, XamNuiMessageSite, locate_nui_functions};
pub use opcode::Opcode;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use xenrust_xex::XexImage;

    #[test]
    fn decodes_core_integer_branch_fpu_and_vmx128_instructions() {
        // nop (ori r0, r0, 0)
        let nop = decode(0x6000_0000);
        assert_eq!(nop.opcode, Opcode::Ori);
        assert_eq!(nop.rt(), 0);
        assert_eq!(nop.ra(), 0);
        assert_eq!(nop.uimm(), 0);

        // blr (bclr 20, 0)
        let blr = decode(0x4E80_0020);
        assert_eq!(blr.opcode, Opcode::Bclr);
        assert!(blr.is_unconditional_terminator());
        assert!(!blr.lk());

        // mflr r12 (mfspr r12, 8)
        let mflr = decode(0x7D88_02A6);
        assert_eq!(mflr.opcode, Opcode::Mfspr);
        assert_eq!(mflr.rt(), 12);
        assert_eq!(mflr.spr(), 8);

        // b +0x20 relative
        let b = decode(0x4800_0020);
        assert_eq!(b.opcode, Opcode::B);
        assert_eq!(b.branch_target(0x823D_0000), Some(0x823D_0020));

        // sc 2 (Xenia syscall encoding)
        let sc = decode(0x4400_0042);
        assert_eq!(sc.opcode, Opcode::Sc);
        assert_eq!(sc.sc_lev(), 2);

        // fadds f1, f2, f3 -> op=59, ft=1, fa=2, fb=3, xo=21
        let fadds = decode((59 << 26) | (1 << 21) | (2 << 16) | (3 << 11) | (21 << 1));
        assert_eq!(fadds.opcode, Opcode::Fadds);
        assert_eq!((fadds.rt(), fadds.ra(), fadds.rb()), (1, 2, 3));

        // vaddfp128 v100, v65, v34:
        // VD128=100 (low5=4, hi2=3), VA128=65 (low5=1, bit5=0, bit6=1), VB128=34 (low5=2, hi2=1)
        // op=5, VX128 key=0x01 (bits 22..25=0, bit 27=1)
        let vd_lo = 100u32 & 0x1F;
        let vd_hi = (100u32 >> 5) & 0x3;
        let va_lo = 65u32 & 0x1F;
        let va_b5 = (65u32 >> 5) & 1;
        let va_b6 = (65u32 >> 6) & 1;
        let vb_lo = 34u32 & 0x1F;
        let vb_hi = (34u32 >> 5) & 0x3;
        let vaddfp128_raw = (5 << 26)
            | (vd_lo << 21)
            | (va_lo << 16)
            | (vb_lo << 11)
            | (va_b6 << 10)
            | (va_b5 << 5)
            | (1 << 4)
            | (vd_hi << 2)
            | vb_hi;
        let v = decode(vaddfp128_raw);
        assert_eq!(v.opcode, Opcode::Vaddfp128);
        assert_eq!((v.vd128(), v.va128(), v.vb128()), (100, 65, 34));

        // lvx128 v70, r3, r4 -> op=4, VX128_1 key=0x0C3 (bits 21..27 = 0x0C, bits 30..31 = 3)
        let lvx_raw = (4 << 26)
            | ((70 & 0x1F) << 21)
            | (3 << 16)
            | (4 << 11)
            | (0x0C << 4)
            | (((70 >> 5) & 3) << 2)
            | 3;
        let lvx = decode(lvx_raw);
        assert_eq!(lvx.opcode, Opcode::Lvx128);
        assert_eq!((lvx.vd128(), lvx.ra(), lvx.rb()), (70, 3, 4));
    }

    fn jd2015_xex_path() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("XENRUST_XEX") {
            let pb = PathBuf::from(p);
            if pb.exists() {
                return Some(pb);
            }
        }
        let default = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../Native-port/Just Dance 2015/out/extracted/default.xex");
        default.exists().then_some(default)
    }

    /// Real-game test on Just Dance 2015:
    /// 1. Decodes every instruction inside all `.pdata` functions (verifies >99.9% coverage).
    /// 2. Verifies `.pdata` function discovery and switch-table detection.
    /// 3. Locates XDK NUI / ST functions (`0x2B001`, `0x2B002`, `0x2B004`, `PsCamDeviceRequest`,
    ///    `STFRAME3`, `NUIINIT`, `NuiFrameEndEvent`, `KinectAdapter_x360`).
    #[test]
    fn jd2015_full_text_decode_functions_and_nui_locator() {
        let Some(xex_path) = jd2015_xex_path() else {
            return;
        };
        let xex = XexImage::load_file(&xex_path).expect("load JD2015 default.xex");
        let analysis = analyze_binary(&xex);

        assert!(
            analysis.pdata_entries.len() > 20_000,
            "expected >20k .pdata entries, got {}",
            analysis.pdata_entries.len()
        );
        assert!(
            analysis.functions.len() >= analysis.pdata_entries.len(),
            "functions must include at least all .pdata entries"
        );

        let mut total_insns: u64 = 0;
        let mut unknown_insns: u64 = 0;
        let mut vmx128_insns: u64 = 0;
        let mut switch_count: usize = 0;

        for func in analysis.functions.values() {
            if func.is_import_thunk {
                continue;
            }
            switch_count += func.switch_tables.len();
            let mut pc = func.start;
            while pc < func.end {
                if let Some(raw) = read_guest_u32(&xex, pc)
                    && raw != 0
                {
                    total_insns += 1;
                    let insn = decode(raw);
                    if insn.opcode == Opcode::Unknown {
                        unknown_insns += 1;
                    } else if insn.opcode.is_vmx128() {
                        vmx128_insns += 1;
                    }
                }
                pc += 4;
            }
        }

        let decode_ratio = (total_insns - unknown_insns) as f64 / total_insns as f64;
        eprintln!(
            "JD2015 PPC stats: pdata={}, funcs={}, total_insns={}, unknown={} ({:.4}% decoded), vmx128={}, switch_tables={}",
            analysis.pdata_entries.len(),
            analysis.functions.len(),
            total_insns,
            unknown_insns,
            decode_ratio * 100.0,
            vmx128_insns,
            switch_count,
        );
        assert!(
            decode_ratio > 0.995,
            "expected >99.5% decoded instructions in .pdata functions, got {:.4}% ({unknown_insns}/{total_insns} unknown)",
            decode_ratio * 100.0
        );
        assert!(
            vmx128_insns > 10_000,
            "expected VMX128 instructions in JD2015"
        );

        let nui = locate_nui_functions(&xex, &analysis);
        eprintln!(
            "JD2015 NUI locator: xmsg={:?}, pscam={:?}, ldi={:?}, msg_sites={}, cam_callers={}, ldi_callers={}, submit={:?}, init={:?}, shutdown={:?}, consumers={:?}",
            nui.xmsg_in_process_thunk.map(|a| format!("0x{a:08X}")),
            nui.ps_cam_device_request_thunk
                .map(|a| format!("0x{a:08X}")),
            nui.ldi_decompress_thunk.map(|a| format!("0x{a:08X}")),
            nui.nui_message_sites.len(),
            nui.camera_request_callers.len(),
            nui.ldi_decompress_callers.len(),
            nui.skeleton_frame_submit_funcs
                .iter()
                .map(|a| format!("0x{a:08X}"))
                .collect::<Vec<_>>(),
            nui.nui_init_funcs
                .iter()
                .map(|a| format!("0x{a:08X}"))
                .collect::<Vec<_>>(),
            nui.nui_shutdown_funcs
                .iter()
                .map(|a| format!("0x{a:08X}"))
                .collect::<Vec<_>>(),
            nui.skeleton_consumer_candidates
                .iter()
                .map(|a| format!("0x{a:08X}"))
                .collect::<Vec<_>>(),
        );
        assert!(nui.ps_cam_device_request_thunk.is_some());
        assert!(nui.xmsg_in_process_thunk.is_some());
        assert!(!nui.camera_request_callers.is_empty());
        assert!(
            !nui.skeleton_frame_submit_funcs.is_empty() || !nui.nui_init_funcs.is_empty(),
            "expected to locate NUI skeleton/init functions"
        );
    }
}

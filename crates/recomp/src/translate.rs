use std::collections::{BTreeMap, BTreeSet};

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    Block, BlockArg, ConstantData, Endianness, InstBuilder, MemFlagsData, StackSlot, StackSlotData,
    StackSlotKind, Type, Value, types,
};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::{FunctionBuilder, Switch, Variable};
use cranelift_module::{FuncId, Module};

use xenrust_cpu::{XER_CA, ctx_offset, ppc_mask32, ppc_mask64};
use xenrust_ppc::{FunctionInfo, Instruction, Opcode, decode};

/// Runtime helper FuncIds declared in the Cranelift module.
#[derive(Debug, Clone, Copy)]
pub struct RuntimeHelpers {
    /// `extern "C" fn(ctx: *mut CpuContext, raw: u32, cia: u32)`
    pub exec_fallback: FuncId,
    /// `CallConv::PreserveAll` cold trampoline around `exec_fallback`.
    pub exec_fallback_pa: FuncId,
    /// `extern "C" fn(ctx: *mut CpuContext, target: u32)`
    pub call_indirect: FuncId,
    /// `extern "C" fn(ctx: *mut CpuContext, lib_id: u32, ordinal: u32)`
    pub call_import: FuncId,
    /// `extern "C" fn(ctx: *mut CpuContext, hook_id: u32)`
    pub call_hook: FuncId,
    /// `extern "C" fn(ctx: *mut CpuContext, addr: u32)`: runs `addr` in the interpreter.
    pub call_interpreted: FuncId,
    /// `extern "C" fn(ctx: *mut CpuContext, addr: u32)`: runs the guest's `longjmp` at `addr`.
    pub longjmp: FuncId,
    /// `extern "C" fn(ctx: *mut CpuContext, addr: u32) -> u32`
    pub mmio_read32: FuncId,
    /// `extern "C" fn(ctx: *mut CpuContext, addr: u32, val: u32)`
    pub mmio_write32: FuncId,
    /// `extern "C" fn(ctx: *mut CpuContext, target: u32) -> u64`: the `tail` entry of the
    /// compiled function at `target`, or 0.
    pub resolve_tail: FuncId,
    /// `extern "C" fn(ctx: *mut CpuContext) -> u64`
    pub timebase: FuncId,
}

/// Statistics collected while translating a function or binary.
#[derive(Debug, Clone, Copy, Default)]
pub struct TranslateStats {
    pub total_insns: u64,
    pub native_insns: u64,
    pub fallback_insns: u64,
}

/// Translates a single Xbox 360 import thunk into a direct native call to `xenrust_call_import`.
pub fn translate_import_thunk<M: Module>(
    module: &mut M,
    builder: &mut FunctionBuilder<'_>,
    helpers: RuntimeHelpers,
    lib_id: u32,
    ordinal: u16,
) {
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    builder.seal_block(entry);

    let ctx = builder.block_params(entry)[0];
    let fref = module.declare_func_in_func(helpers.call_import, builder.func);
    let lib_v = builder.ins().iconst(types::I32, i64::from(lib_id));
    let ord_v = builder.ins().iconst(types::I32, i64::from(ordinal));
    builder.ins().call(fref, &[ctx, lib_v, ord_v]);
    builder.ins().return_(&[]);
}

/// Translates a native hook replacement (e.g., XDK NUI skeleton replacement per ADR-007).
pub fn translate_hook_stub<M: Module>(
    module: &mut M,
    builder: &mut FunctionBuilder<'_>,
    helpers: RuntimeHelpers,
    hook_id: u32,
) {
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    builder.seal_block(entry);

    let ctx = builder.block_params(entry)[0];
    let fref = module.declare_func_in_func(helpers.call_hook, builder.func);
    let hid = builder.ins().iconst(types::I32, i64::from(hook_id));
    builder.ins().call(fref, &[ctx, hid]);
    builder.ins().return_(&[]);
}

/// Emits a function whose body the runtime runs instead: `helper(ctx, addr)`.
pub fn translate_runtime_stub<M: Module>(
    module: &mut M,
    builder: &mut FunctionBuilder<'_>,
    helper: FuncId,
    addr: u32,
) {
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    builder.seal_block(entry);

    let ctx = builder.block_params(entry)[0];
    let fref = module.declare_func_in_func(helper, builder.func);
    let addr = builder.ins().iconst(types::I32, i64::from(addr));
    builder.ins().call(fref, &[ctx, addr]);
    builder.ins().return_(&[]);
}

/// Translates one Xenon PowerPC function into Cranelift IR.
///
/// `code` holds the raw big-endian bytes covering `[func.start, func.end)`.
pub fn translate_function<M: Module>(
    module: &mut M,
    builder: &mut FunctionBuilder<'_>,
    func: &FunctionInfo,
    code: &[u8],
    known_funcs: &BTreeMap<u32, FuncId>,
    helpers: RuntimeHelpers,
    probe: bool,
) -> TranslateStats {
    let mut stats = TranslateStats::default();
    let word_count = code.len() / 4;
    if word_count == 0 {
        let entry = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        builder.seal_block(entry);
        builder.ins().return_(&[]);
        return stats;
    }

    let mut insns: Vec<(u32, Instruction)> = Vec::with_capacity(word_count);
    for (i, chunk) in code.as_chunks::<4>().0.iter().enumerate() {
        let pc = func.start + (i as u32) * 4;
        insns.push((pc, decode(u32::from_be_bytes(*chunk))));
    }

    // Collect switch tables indexed by `bctr` address.
    let mut switch_by_pc: BTreeMap<u32, &[u32]> = BTreeMap::new();
    for sw in &func.switch_tables {
        switch_by_pc.insert(sw.bctr_addr, &sw.targets);
    }

    // 1. Identify all block-starting PCs inside [func.start, func.end).
    let mut block_starts: BTreeSet<u32> = BTreeSet::new();
    block_starts.insert(func.start);
    for &(pc, insn) in &insns {
        let next = pc + 4;
        match insn.opcode {
            Opcode::B | Opcode::Bc => {
                if let Some(target) = insn.branch_target(pc)
                    && !insn.lk()
                    && target >= func.start
                    && target < func.end
                    && (target - func.start).is_multiple_of(4)
                {
                    block_starts.insert(target);
                }
                if next < func.end {
                    block_starts.insert(next);
                }
            }
            Opcode::Bclr | Opcode::Bcctr => {
                if let Some(targets) = switch_by_pc.get(&pc) {
                    for &t in *targets {
                        if t >= func.start && t < func.end && (t - func.start).is_multiple_of(4) {
                            block_starts.insert(t);
                        }
                    }
                }
                if next < func.end {
                    block_starts.insert(next);
                }
            }
            _ => {}
        }
    }

    // 2. Create Cranelift blocks for each block start, plus a dedicated entry block.
    let mf_trusted = MemFlagsData::trusted();
    let mf_guest = MemFlagsData::new();
    let mf_bitcast = MemFlagsData::new().with_endianness(Endianness::Little);

    let entry_block = builder.create_block();
    builder.append_block_params_for_function_params(entry_block);
    builder.switch_to_block(entry_block);
    let ctx = builder.block_params(entry_block)[0];
    let mem_base = builder
        .ins()
        .load(types::I64, mf_trusted, ctx, ctx_offset::MEM_BASE);
    if probe {
        // A probe reports the function's guest address as a hook id (>= 0x8000_0000) on entry.
        let fref = module.declare_func_in_func(helpers.call_hook, builder.func);
        let id = builder
            .ins()
            .iconst(types::I32, i64::from(func.start as i32));
        builder.ins().call(fref, &[ctx, id]);
    }

    // Promote touched GPRs to function-wide Cranelift SSA `Variable`s for multi-block functions
    // (up to 700 blocks) that either contain a real loop with moderate call density (>= 10 insns
    // per call, covering VP8 decoders + `0x82C3E400` / `0x82CFFC10`) or have very low call
    // density (>= 40 insns per call, covering straight-line VMX kernels) while skipping call-heavy
    // acyclic glue wrappers.
    let call_sites = insns
        .iter()
        .filter(|&&(_, i)| {
            matches!(
                i.opcode,
                Opcode::B | Opcode::Bc | Opcode::Bclr | Opcode::Bcctr
            ) && i.lk()
        })
        .count();
    let has_loop = insns.iter().any(|&(pc, insn)| {
        matches!(insn.opcode, Opcode::B | Opcode::Bc)
            && !insn.lk()
            && insn
                .branch_target(pc)
                .is_some_and(|t| t >= func.start && t <= pc)
    });
    let (ssa_used_gprs, ssa_written_gprs) = if block_starts.len() >= 2
        && block_starts.len() <= 1200
        && ((has_loop && insns.len() >= call_sites * 10) || insns.len() >= call_sites * 40)
    {
        scan_gpr_usage(&insns)
    } else {
        (0, 0)
    };
    let mut gpr_vars: [Option<Variable>; 32] = [None; 32];
    for (r, slot) in gpr_vars.iter_mut().enumerate() {
        if (ssa_used_gprs >> r) & 1 != 0 {
            let var = builder.declare_var(types::I64);
            let v = builder
                .ins()
                .load(types::I64, mf_trusted, ctx, ctx_offset::gpr(r as u8));
            builder.def_var(var, v);
            *slot = Some(var);
        }
    }

    // Forward constant-splat dataflow: tracks VRs holding known `vspltisb`/`vspltish`/`vspltisw`
    // immediates across blocks so `vslh`/`vsrah`/`vsrh`/`vrlh`/etc. compile to single SSE2 shifts.
    let block_vr_splats = compute_vr_splats(&insns, &block_starts, &switch_by_pc);

    let mut pc_to_block: BTreeMap<u32, Block> = BTreeMap::new();
    for &bpc in &block_starts {
        pc_to_block.insert(bpc, builder.create_block());
    }
    let first_block = pc_to_block[&func.start];
    builder.ins().jump(first_block, &[]);

    // 3. Emit each basic block.
    let mut emitter = Emitter {
        module,
        builder,
        ctx,
        mem_base,
        mf_trusted,
        mf_guest,
        mf_bitcast,
        func,
        known_funcs,
        helpers,
        pc_to_block: &pc_to_block,
        switch_by_pc: &switch_by_pc,
        stats: &mut stats,
        gpr_vars,
        ssa_used_gprs,
        ssa_written_gprs,
        gpr_cache: [None; 32],
        fpr_cache: [None; 32],
        vr_cache: [None; 128],
        vr_splat: [None; 128],
        cr_cache: None,
        xer_cache: None,
        mmio_out_slot: None,
    };

    let mut terminated = true;
    let mut idx = 0usize;
    while idx < insns.len() {
        let (pc, insn) = insns[idx];
        if let Some(&blk) = emitter.pc_to_block.get(&pc) {
            if !terminated {
                emitter.flush_and_clear_regs();
                emitter.builder.ins().jump(blk, &[]);
            }
            emitter.builder.switch_to_block(blk);
            emitter.clear_regs();
            if let Some(splats) = block_vr_splats.get(&pc) {
                emitter.vr_splat = *splats;
            }
            terminated = false;
        }
        if terminated {
            // Unreachable padding or dead instructions between blocks.
            idx += 1;
            continue;
        }
        if let Some(&(next_pc, next_insn)) = insns.get(idx + 1)
            && !emitter.pc_to_block.contains_key(&next_pc)
            && emitter.try_emit_stvlx_stvrx_pair(pc, insn, next_pc, next_insn)
        {
            idx += 2;
            continue;
        }
        terminated = emitter.emit_insn(pc, insn);
        idx += 1;
    }

    if !terminated {
        emitter.flush_and_clear_regs();
        emitter.flush_ssa_gprs();
        if emitter.known_funcs.contains_key(&func.end) {
            emitter.emit_tail_call(func.end);
        } else {
            emitter.builder.ins().return_(&[]);
        }
    }

    builder.seal_all_blocks();
    stats
}

/// Conservatively collects `(used_mask, written_mask)` of PPC GPRs touched by `insns`.
/// Every `store_gpr` register MUST appear in `written_mask` (and `used_mask`).
fn scan_gpr_usage(insns: &[(u32, Instruction)]) -> (u32, u32) {
    let mut used = 0u32;
    let mut written = 0u32;
    let mut mark_r = |r: u8| used |= 1u32 << (r & 31);
    let mut mark_w = |r: u8| written |= 1u32 << (r & 31);
    for &(_, insn) in insns {
        match insn.opcode {
            Opcode::B | Opcode::Bc | Opcode::Bclr | Opcode::Bcctr => {}
            // Pure FP register-to-register ops touch no GPRs.
            Opcode::Fadd
            | Opcode::Fadds
            | Opcode::Fsub
            | Opcode::Fsubs
            | Opcode::Fmul
            | Opcode::Fmuls
            | Opcode::Fdiv
            | Opcode::Fdivs
            | Opcode::Fmadd
            | Opcode::Fmadds
            | Opcode::Fmsub
            | Opcode::Fmsubs
            | Opcode::Fnmadd
            | Opcode::Fnmadds
            | Opcode::Fnmsub
            | Opcode::Fnmsubs
            | Opcode::Fsel
            | Opcode::Frsp
            | Opcode::Fneg
            | Opcode::Fabs
            | Opcode::Fnabs
            | Opcode::Fmr
            | Opcode::Fcmpu
            | Opcode::Fcmpo
            | Opcode::Fcfid
            | Opcode::Fctiw
            | Opcode::Fctiwz
            | Opcode::Fctid
            | Opcode::Fctidz
            | Opcode::Fsqrt
            | Opcode::Fsqrts
            | Opcode::Fres
            | Opcode::Frsqrte => {}
            // FP/VMX loads & stores only use `ra` (if != 0) and `rb` (for indexed forms) as GPRs.
            Opcode::Lfs | Opcode::Lfd | Opcode::Stfs | Opcode::Stfd => {
                if insn.ra() != 0 {
                    mark_r(insn.ra());
                }
            }
            Opcode::Lfsu | Opcode::Lfdu | Opcode::Stfsu | Opcode::Stfdu => {
                if insn.ra() != 0 {
                    mark_w(insn.ra());
                }
            }
            Opcode::Lfsx
            | Opcode::Lfdx
            | Opcode::Stfsx
            | Opcode::Stfdx
            | Opcode::Lvx
            | Opcode::Lvxl
            | Opcode::Lvx128
            | Opcode::Lvxl128
            | Opcode::Stvx
            | Opcode::Stvxl
            | Opcode::Stvx128
            | Opcode::Stvxl128
            | Opcode::Lvlx
            | Opcode::Lvlxl
            | Opcode::Lvlx128
            | Opcode::Lvlxl128
            | Opcode::Lvrx
            | Opcode::Lvrxl
            | Opcode::Lvrx128
            | Opcode::Lvrxl128
            | Opcode::Stvlx
            | Opcode::Stvlxl
            | Opcode::Stvlx128
            | Opcode::Stvlxl128
            | Opcode::Stvrx
            | Opcode::Stvrxl
            | Opcode::Stvrx128
            | Opcode::Stvrxl128
            | Opcode::Lvsl
            | Opcode::Lvsl128
            | Opcode::Lvsr
            | Opcode::Lvsr128
            | Opcode::Stvewx
            | Opcode::Stvewx128
            | Opcode::Stvehx => {
                if insn.ra() != 0 {
                    mark_r(insn.ra());
                }
                mark_r(insn.rb());
            }
            // Non-memory VMX ALU ops touch no GPRs.
            Opcode::Vaddfp
            | Opcode::Vaddfp128
            | Opcode::Vsubfp
            | Opcode::Vsubfp128
            | Opcode::Vmulfp128
            | Opcode::Vmaddfp
            | Opcode::Vmaddfp128
            | Opcode::Vmaddcfp128
            | Opcode::Vnmsubfp128
            | Opcode::Vmsum3fp128
            | Opcode::Vmsum4fp128
            | Opcode::Vand
            | Opcode::Vand128
            | Opcode::Vandc
            | Opcode::Vandc128
            | Opcode::Vor
            | Opcode::Vor128
            | Opcode::Vxor
            | Opcode::Vxor128
            | Opcode::Vnor
            | Opcode::Vnor128
            | Opcode::Vspltw
            | Opcode::Vspltw128
            | Opcode::Vspltisw
            | Opcode::Vspltisw128
            | Opcode::Vspltisb
            | Opcode::Vspltish
            | Opcode::Vpermwi128
            | Opcode::Vsldoi
            | Opcode::Vsldoi128
            | Opcode::Vmrghw
            | Opcode::Vmrghw128
            | Opcode::Vmrglw
            | Opcode::Vmrglw128
            | Opcode::Vmrghb
            | Opcode::Vmrglb
            | Opcode::Vcfsx
            | Opcode::Vcsxwfp128
            | Opcode::Vctsxs
            | Opcode::Vcfpsxws128
            | Opcode::Vctuxs
            | Opcode::Vcfpuxws128
            | Opcode::Vrfin
            | Opcode::Vrfin128
            | Opcode::Vrfim
            | Opcode::Vrfim128
            | Opcode::Vmaxfp
            | Opcode::Vmaxfp128
            | Opcode::Vminfp
            | Opcode::Vminfp128
            | Opcode::Vaddsws
            | Opcode::Vsubsws
            | Opcode::Vsububs
            | Opcode::Vaddsbs
            | Opcode::Vsubsbs
            | Opcode::Vaddubs
            | Opcode::Vaddubm
            | Opcode::Vmaxub
            | Opcode::Vaddshs
            | Opcode::Vupkhsb
            | Opcode::Vupkhsb128
            | Opcode::Vupklsb
            | Opcode::Vupklsb128
            | Opcode::Vupkhsh
            | Opcode::Vupkhsh128
            | Opcode::Vupklsh
            | Opcode::Vupklsh128
            | Opcode::Vpkuwus
            | Opcode::Vpkuwus128
            | Opcode::Vpkuhus
            | Opcode::Vpkuhus128
            | Opcode::Vpkshus
            | Opcode::Vpkshus128
            | Opcode::Vpkshss
            | Opcode::Vpkshss128
            | Opcode::Vpkswss
            | Opcode::Vpkswss128
            | Opcode::Vrlimi128
            | Opcode::Vcmpgtub
            | Opcode::Vcmpgtsb
            | Opcode::Vslb
            | Opcode::Vsrb
            | Opcode::Vsrab
            | Opcode::Vslh
            | Opcode::Vsrh
            | Opcode::Vsrah
            | Opcode::Vsraw
            | Opcode::Vsraw128
            | Opcode::Vperm
            | Opcode::Vperm128
            | Opcode::Vsel
            | Opcode::Vsel128
            | Opcode::Vsububm
            | Opcode::Vminub
            | Opcode::Vmaxsb
            | Opcode::Vminsb
            | Opcode::Vavgub
            | Opcode::Vadduhm
            | Opcode::Vsubuhm
            | Opcode::Vsubshs
            | Opcode::Vadduhs
            | Opcode::Vsubuhs
            | Opcode::Vmaxsh
            | Opcode::Vminsh
            | Opcode::Vmaxuh
            | Opcode::Vminuh
            | Opcode::Vavguh
            | Opcode::Vadduwm
            | Opcode::Vsubuwm
            | Opcode::Vadduws
            | Opcode::Vsubuws
            | Opcode::Vmaxuw
            | Opcode::Vminuw
            | Opcode::Vmaxsw
            | Opcode::Vminsw
            | Opcode::Vcmpequb
            | Opcode::Vcmpequh
            | Opcode::Vcmpequw
            | Opcode::Vcmpequw128
            | Opcode::Vcmpgtuh
            | Opcode::Vcmpgtsh
            | Opcode::Vcmpgtuw
            | Opcode::Vcmpgtsw
            | Opcode::Vcmpeqfp
            | Opcode::Vcmpeqfp128
            | Opcode::Vcmpgtfp
            | Opcode::Vcmpgtfp128
            | Opcode::Vcmpgefp
            | Opcode::Vcmpgefp128
            | Opcode::Vmrghh
            | Opcode::Vmrglh
            | Opcode::Vspltb
            | Opcode::Vsplth
            | Opcode::Vslw
            | Opcode::Vslw128
            | Opcode::Vsrw
            | Opcode::Vsrw128
            | Opcode::Vrlb
            | Opcode::Vrlh
            | Opcode::Vrlw
            | Opcode::Vrlw128
            | Opcode::Vsl
            | Opcode::Vsr
            | Opcode::Vslo
            | Opcode::Vslo128
            | Opcode::Vsro
            | Opcode::Vsro128
            | Opcode::Vrefp
            | Opcode::Vrefp128
            | Opcode::Vrsqrtefp
            | Opcode::Vrsqrtefp128
            | Opcode::Vcfux
            | Opcode::Vcuxwfp128
            | Opcode::Vnmsubfp => {}
            // Condition register logic, and `dcbz`, write no GPRs.
            Opcode::Crand
            | Opcode::Crandc
            | Opcode::Creqv
            | Opcode::Crnand
            | Opcode::Crnor
            | Opcode::Cror
            | Opcode::Crorc
            | Opcode::Crxor => {}
            Opcode::Dcbz | Opcode::Dcbz128 => {
                if insn.ra() != 0 {
                    mark_r(insn.ra());
                }
                mark_r(insn.rb());
            }
            Opcode::Isync
            | Opcode::Sync
            | Opcode::Eieio
            | Opcode::Mtmsr
            | Opcode::Mtmsrd
            | Opcode::Twi
            | Opcode::Tdi
            | Opcode::Tw
            | Opcode::Td
            | Opcode::Dcbf
            | Opcode::Dcbst
            | Opcode::Dcbt
            | Opcode::Dcbtst
            | Opcode::Dcbi
            | Opcode::Icbi => {}
            // Integer D/DS-form stores: read `rt` and `ra` (no write unless update-form).
            Opcode::Stb | Opcode::Sth | Opcode::Stw | Opcode::Std => {
                mark_r(insn.rt());
                if insn.ra() != 0 {
                    mark_r(insn.ra());
                }
            }
            Opcode::Stbu | Opcode::Sthu | Opcode::Stwu | Opcode::Stdu => {
                mark_r(insn.rt());
                mark_w(insn.ra());
            }
            Opcode::Stbx
            | Opcode::Sthx
            | Opcode::Stwx
            | Opcode::Stdx
            | Opcode::Sthbrx
            | Opcode::Stwbrx
            | Opcode::Stdbrx => {
                mark_r(insn.rt());
                if insn.ra() != 0 {
                    mark_r(insn.ra());
                }
                mark_r(insn.rb());
            }
            Opcode::Stbux | Opcode::Sthux | Opcode::Stwux | Opcode::Stdux => {
                mark_r(insn.rt());
                mark_w(insn.ra());
                mark_r(insn.rb());
            }
            // Integer D/DS-form loads: write `rt`, read `ra` (also write `ra` if update).
            Opcode::Lbz | Opcode::Lhz | Opcode::Lha | Opcode::Lwz | Opcode::Lwa | Opcode::Ld => {
                mark_w(insn.rt());
                if insn.ra() != 0 {
                    mark_r(insn.ra());
                }
            }
            Opcode::Lbzu | Opcode::Lhzu | Opcode::Lhau | Opcode::Lwzu | Opcode::Ldu => {
                mark_w(insn.rt());
                mark_w(insn.ra());
            }
            Opcode::Lbzx
            | Opcode::Lhzx
            | Opcode::Lhax
            | Opcode::Lwzx
            | Opcode::Lwax
            | Opcode::Ldx
            | Opcode::Lhbrx
            | Opcode::Lwbrx
            | Opcode::Ldbrx => {
                mark_w(insn.rt());
                if insn.ra() != 0 {
                    mark_r(insn.ra());
                }
                mark_r(insn.rb());
            }
            Opcode::Lbzux
            | Opcode::Lhzux
            | Opcode::Lhaux
            | Opcode::Lwzux
            | Opcode::Lwaux
            | Opcode::Ldux => {
                mark_w(insn.rt());
                mark_w(insn.ra());
                mark_r(insn.rb());
            }
            // Compares only read `ra` (and `rb` for register forms).
            Opcode::Cmpi | Opcode::Cmpli => {
                mark_r(insn.ra());
            }
            Opcode::Cmp | Opcode::Cmpl => {
                mark_r(insn.ra());
                mark_r(insn.rb());
            }
            // Everything else (ALU, shift, rotate, SPR, CR, fallback): conservatively cover rt/ra/rb.
            _ => {
                mark_w(insn.rt());
                mark_w(insn.ra());
                mark_r(insn.rb());
            }
        }
    }
    (used | written, written)
}

/// Known uniform splat immediate held by a vector register: `(elem_bytes, simm5)`.
/// - `elem_bytes == 1`: `vspltisb`
/// - `elem_bytes == 2`: `vspltish`
/// - `elem_bytes == 4`: `vspltisw` / `vspltisw128`
type VrSplat = (u8, i8);

#[derive(Clone, Copy, PartialEq, Eq)]
enum VrAccess {
    None,
    Native { read: u128, write: u128 },
    ClobberAll,
}

#[inline]
fn vr_bit(r: u8) -> u128 {
    1u128 << (r & 127)
}

/// Classifies how a PPC instruction touches vector registers (`v0..v127`) in native translation.
/// Any call or non-native fallback conservatively returns `VrAccess::ClobberAll`.
fn vr_access(insn: Instruction) -> VrAccess {
    use Opcode::*;
    match insn.opcode {
        // Calls and fallback-capable branches clobber all VRs for dataflow purposes.
        B | Bc | Bclr | Bcctr if insn.lk() => VrAccess::ClobberAll,
        B | Bc | Bclr | Bcctr => VrAccess::None,

        // Native vector stores (read VR only).
        Stvx | Stvxl | Stvlx | Stvlxl | Stvrx | Stvrxl | Stvewx | Stvehx => VrAccess::Native {
            read: vr_bit(insn.rt()),
            write: 0,
        },
        Stvx128 | Stvxl128 | Stvlx128 | Stvlxl128 | Stvrx128 | Stvrxl128 | Stvewx128 => {
            VrAccess::Native {
                read: vr_bit(insn.vd128()),
                write: 0,
            }
        }

        // Native vector loads & immediate splats (write VR only).
        Lvx | Lvxl | Lvlx | Lvlxl | Lvrx | Lvrxl | Lvsl | Lvsr | Vspltisb | Vspltish | Vspltisw => {
            VrAccess::Native {
                read: 0,
                write: vr_bit(insn.rt()),
            }
        }
        Lvx128 | Lvxl128 | Lvlx128 | Lvlxl128 | Lvrx128 | Lvrxl128 | Lvsl128 | Lvsr128
        | Vspltisw128 => VrAccess::Native {
            read: 0,
            write: vr_bit(insn.vd128()),
        },

        // Native unary AltiVec ops.
        Vspltw | Vspltb | Vsplth | Vupkhsb | Vupklsb | Vupkhsh | Vupklsh | Vcfsx | Vcfux
        | Vctsxs | Vctuxs | Vrfin | Vrfim | Vrefp | Vrsqrtefp => VrAccess::Native {
            read: vr_bit(insn.rb()),
            write: vr_bit(insn.rt()),
        },

        // Native unary VMX128 ops.
        Vspltw128 | Vpermwi128 | Vupkhsb128 | Vupklsb128 | Vupkhsh128 | Vupklsh128 | Vcsxwfp128
        | Vcuxwfp128 | Vcfpsxws128 | Vcfpuxws128 | Vrfin128 | Vrfim128 | Vrefp128
        | Vrsqrtefp128 => VrAccess::Native {
            read: vr_bit(insn.vb128()),
            write: vr_bit(insn.vd128()),
        },

        Vrlimi128 => VrAccess::Native {
            read: vr_bit(insn.vd128()) | vr_bit(insn.vb128()),
            write: vr_bit(insn.vd128()),
        },

        // Native binary AltiVec ops.
        Vaddfp | Vsubfp | Vand | Vandc | Vor | Vxor | Vnor | Vsldoi | Vmrghw | Vmrglw | Vmrghb
        | Vmrglb | Vmrghh | Vmrglh | Vmaxfp | Vminfp | Vaddsws | Vsubsws | Vsububs | Vaddsbs
        | Vsubsbs | Vaddubs | Vaddubm | Vmaxub | Vaddshs | Vsububm | Vminub | Vmaxsb | Vminsb
        | Vavgub | Vadduhm | Vsubuhm | Vsubshs | Vadduhs | Vsubuhs | Vmaxsh | Vminsh | Vmaxuh
        | Vminuh | Vavguh | Vadduwm | Vsubuwm | Vadduws | Vsubuws | Vmaxuw | Vminuw | Vmaxsw
        | Vminsw | Vpkuwus | Vpkuhus | Vpkshus | Vpkshss | Vpkswss | Vcmpgtub | Vcmpgtsb
        | Vcmpequb | Vcmpequh | Vcmpequw | Vcmpgtuh | Vcmpgtsh | Vcmpgtuw | Vcmpgtsw | Vcmpeqfp
        | Vcmpgtfp | Vcmpgefp | Vslb | Vsrb | Vsrab | Vslh | Vsrh | Vsrah | Vslw | Vsrw | Vsraw
        | Vrlb | Vrlh | Vrlw | Vsl | Vsr | Vslo | Vsro => VrAccess::Native {
            read: vr_bit(insn.ra()) | vr_bit(insn.rb()),
            write: vr_bit(insn.rt()),
        },

        // Native binary VMX128 ops.
        Vaddfp128 | Vsubfp128 | Vmulfp128 | Vmsum3fp128 | Vmsum4fp128 | Vand128 | Vandc128
        | Vor128 | Vxor128 | Vnor128 | Vsldoi128 | Vmrghw128 | Vmrglw128 | Vmaxfp128
        | Vminfp128 | Vpkuwus128 | Vpkuhus128 | Vpkshus128 | Vpkshss128 | Vpkswss128
        | Vcmpequw128 | Vcmpeqfp128 | Vcmpgtfp128 | Vcmpgefp128 | Vsraw128 | Vslw128 | Vsrw128
        | Vrlw128 | Vslo128 | Vsro128 => VrAccess::Native {
            read: vr_bit(insn.va128()) | vr_bit(insn.vb128()),
            write: vr_bit(insn.vd128()),
        },

        // Native ternary AltiVec / VMX128 ops.
        Vmaddfp | Vnmsubfp | Vperm | Vsel => VrAccess::Native {
            read: vr_bit(insn.ra()) | vr_bit(insn.rb()) | vr_bit(insn.fc()),
            write: vr_bit(insn.rt()),
        },
        Vmaddfp128 | Vmaddcfp128 | Vnmsubfp128 | Vsel128 => VrAccess::Native {
            read: vr_bit(insn.va128()) | vr_bit(insn.vb128()) | vr_bit(insn.vd128()),
            write: vr_bit(insn.vd128()),
        },
        Vperm128 => VrAccess::Native {
            read: vr_bit(insn.va128()) | vr_bit(insn.vb128()) | vr_bit(insn.vc128()),
            write: vr_bit(insn.vd128()),
        },

        // Native non-VR instructions (integer, FP, CR, SPR, memory, cache): touch no VRs.
        Add | Addc | Adde | Addze | Addme | Subf | Subfc | Subfe | Subfze | Subfme | Neg
        | Mullw | Mulld | Divw | Divwu
            if !insn.oe() =>
        {
            VrAccess::None
        }
        Addi | Addis | Addic | AddicDot | Subfic | Mulli | Mulhw | Mulhwu | Mulhd | Mulhdu
        | Cmpi | Cmpli | Cmp | Cmpl | Ori | Oris | Xori | Xoris | AndiDot | AndisDot | And
        | Andc | Or | Orc | Xor | Nand | Nor | Eqv | Extsb | Extsh | Extsw | Cntlzw | Cntlzd
        | Slw | Srw | Sraw | Srawi | Sld | Srd | Srad | Sradi | Rlwinm | Rlwnm | Rlwimi
        | Rldicl | Rldicr | Rldic | Rldimi | Rldcl | Rldcr | Mfcr | Mfspr | Mtspr | Mftb
        | Mfmsr | Crand | Crandc | Creqv | Crnand | Crnor | Cror | Crorc | Crxor | Isync | Sync
        | Eieio | Mtmsr | Mtmsrd | Twi | Tdi | Tw | Td | Dcbf | Dcbst | Dcbt | Dcbtst | Dcbi
        | Icbi | Dcbz | Dcbz128 | Lbz | Lbzu | Lbzx | Lbzux | Lhz | Lhzu | Lhzx | Lhzux | Lha
        | Lhau | Lhax | Lhaux | Lwz | Lwzu | Lwzx | Lwzux | Lwbrx | Lwa | Lwax | Lwaux | Ld
        | Ldu | Ldx | Ldux | Ldbrx | Lhbrx | Stb | Stbu | Stbx | Stbux | Sth | Sthu | Sthx
        | Sthux | Sthbrx | Stw | Stwu | Stwx | Stwux | Stwbrx | Std | Stdu | Stdx | Stdux
        | Stdbrx | Lfs | Lfsu | Lfsx | Lfsux | Lfd | Lfdu | Lfdx | Lfdux | Stfs | Stfsu | Stfsx
        | Stfsux | Stfd | Stfdu | Stfdx | Stfdux | Stfiwx | Fmr | Fneg | Fabs | Fnabs | Frsp
        | Fadd | Fadds | Fsub | Fsubs | Fmul | Fmuls | Fdiv | Fdivs | Fsqrt | Fsqrts | Fmadd
        | Fmadds | Fmsub | Fmsubs | Fnmadd | Fnmadds | Fnmsub | Fnmsubs | Fsel | Fcmpu | Fcmpo
        | Fcfid | Fctiw | Fctiwz | Fctid | Fctidz => VrAccess::None,

        // Any other opcode falls back to the interpreter and may touch any VR.
        _ => VrAccess::ClobberAll,
    }
}

/// Uniform shift amount for lanes of `elem_bits` (`8`, `16`, or `32`) when every lane of `splat`
/// carries the same low shift bits.
fn uniform_shift(splat: VrSplat, elem_bits: u8) -> Option<u8> {
    let (w, imm) = splat;
    let u = imm as u8;
    match (elem_bits, w) {
        (8, 1) => Some(u & 7),
        (8, 2 | 4) if imm == 0 || imm == -1 => Some(u & 7),
        (16, 1 | 2) => Some(u & 15),
        (16, 4) if imm == 0 || imm == -1 => Some(u & 15),
        (32, 1 | 2 | 4) => Some(u & 31),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SplatLat {
    Unreached,
    Const(VrSplat),
    Varying,
}

impl SplatLat {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unreached, x) | (x, Self::Unreached) => x,
            (Self::Const(a), Self::Const(b)) if a == b => Self::Const(a),
            _ => Self::Varying,
        }
    }
}

/// Forward CFG dataflow computing known `vspltisb`/`vspltish`/`vspltisw` constants at each basic
/// block entry so VMX shifts/rotates inside loops emit single SSE2 immediate-shift instructions.
fn compute_vr_splats(
    insns: &[(u32, Instruction)],
    block_starts: &BTreeSet<u32>,
    switch_by_pc: &BTreeMap<u32, &[u32]>,
) -> BTreeMap<u32, [Option<VrSplat>; 128]> {
    if block_starts.len() < 2 || block_starts.len() > 200 {
        return BTreeMap::new();
    }
    let has_shift = insns.iter().any(|&(_, i)| {
        matches!(
            i.opcode,
            Opcode::Vslb
                | Opcode::Vsrb
                | Opcode::Vsrab
                | Opcode::Vslh
                | Opcode::Vsrh
                | Opcode::Vsrah
                | Opcode::Vslw
                | Opcode::Vslw128
                | Opcode::Vsrw
                | Opcode::Vsrw128
                | Opcode::Vsraw
                | Opcode::Vsraw128
                | Opcode::Vrlb
                | Opcode::Vrlh
                | Opcode::Vrlw
                | Opcode::Vrlw128
        )
    });
    let has_splat = insns.iter().any(|&(_, i)| {
        matches!(
            i.opcode,
            Opcode::Vspltisb | Opcode::Vspltish | Opcode::Vspltisw | Opcode::Vspltisw128
        )
    });
    if !has_shift || !has_splat {
        return BTreeMap::new();
    }

    let blocks: Vec<u32> = block_starts.iter().copied().collect();
    let idx_of: BTreeMap<u32, usize> = blocks.iter().enumerate().map(|(i, &pc)| (pc, i)).collect();
    // Slice instructions into per-block ranges and compute CFG successors.
    let mut ranges: Vec<(usize, usize)> = vec![(0, 0); blocks.len()];
    let mut cur_blk = None;
    for (i, &(pc, _)) in insns.iter().enumerate() {
        if let Some(&bi) = idx_of.get(&pc) {
            if let Some((prev_bi, start)) = cur_blk {
                ranges[prev_bi] = (start, i);
            }
            cur_blk = Some((bi, i));
        }
    }
    if let Some((prev_bi, start)) = cur_blk {
        ranges[prev_bi] = (start, insns.len());
    }

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    for (bi, &(s, e)) in ranges.iter().enumerate() {
        if s >= e {
            continue;
        }
        let mut ended = false;
        for &(pc, insn) in &insns[s..e] {
            let next_pc = pc + 4;
            match insn.opcode {
                Opcode::B if !insn.lk() => {
                    if let Some(t) = insn.branch_target(pc)
                        && let Some(&ti) = idx_of.get(&t)
                    {
                        succs[bi].push(ti);
                    }
                    ended = true;
                    break;
                }
                Opcode::Bc if !insn.lk() => {
                    if let Some(t) = insn.branch_target(pc)
                        && let Some(&ti) = idx_of.get(&t)
                    {
                        succs[bi].push(ti);
                    }
                    if !insn.is_unconditional_bo()
                        && let Some(&ni) = idx_of.get(&next_pc)
                    {
                        succs[bi].push(ni);
                    }
                    ended = true;
                    break;
                }
                Opcode::Bclr if !insn.lk() => {
                    if !insn.is_unconditional_bo()
                        && let Some(&ni) = idx_of.get(&next_pc)
                    {
                        succs[bi].push(ni);
                    }
                    ended = true;
                    break;
                }
                Opcode::Bcctr if !insn.lk() => {
                    let Some(targets) = switch_by_pc.get(&pc) else {
                        // Unresolved indirect branch inside function: stay intra-block only.
                        return BTreeMap::new();
                    };
                    for &t in *targets {
                        if let Some(&ti) = idx_of.get(&t) {
                            succs[bi].push(ti);
                        }
                    }
                    if (insn.rt() & 0x10) == 0
                        && let Some(&ni) = idx_of.get(&next_pc)
                    {
                        succs[bi].push(ni);
                    }
                    ended = true;
                    break;
                }
                _ => {}
            }
        }
        if !ended {
            let next_pc = insns[e - 1].0 + 4;
            if let Some(&ni) = idx_of.get(&next_pc) {
                succs[bi].push(ni);
            }
        }
    }

    let mut in_state = vec![[SplatLat::Unreached; 128]; blocks.len()];
    in_state[0] = [SplatLat::Varying; 128];
    let mut work = vec![0usize];
    let mut queued = vec![false; blocks.len()];
    queued[0] = true;

    while let Some(bi) = work.pop() {
        queued[bi] = false;
        let mut state = in_state[bi];
        let (s, e) = ranges[bi];
        for &(_, insn) in &insns[s..e] {
            match insn.opcode {
                Opcode::Vspltisb => {
                    state[usize::from(insn.rt() & 127)] = SplatLat::Const((1, insn.simm5() as i8));
                }
                Opcode::Vspltish => {
                    state[usize::from(insn.rt() & 127)] = SplatLat::Const((2, insn.simm5() as i8));
                }
                Opcode::Vspltisw => {
                    state[usize::from(insn.rt() & 127)] = SplatLat::Const((4, insn.simm5() as i8));
                }
                Opcode::Vspltisw128 => {
                    state[usize::from(insn.vd128() & 127)] =
                        SplatLat::Const((4, insn.simm5() as i8));
                }
                _ => match vr_access(insn) {
                    VrAccess::None => {}
                    VrAccess::Native { mut write, .. } => {
                        while write != 0 {
                            let r = write.trailing_zeros() as usize;
                            write &= write - 1;
                            state[r] = SplatLat::Varying;
                        }
                    }
                    VrAccess::ClobberAll => {
                        state = [SplatLat::Varying; 128];
                    }
                },
            }
            if matches!(
                insn.opcode,
                Opcode::B | Opcode::Bc | Opcode::Bclr | Opcode::Bcctr
            ) && !insn.lk()
            {
                break;
            }
        }
        for &si in &succs[bi] {
            let mut changed = false;
            for r in 0..128 {
                let merged = in_state[si][r].join(state[r]);
                if merged != in_state[si][r] {
                    in_state[si][r] = merged;
                    changed = true;
                }
            }
            if changed && !queued[si] {
                queued[si] = true;
                work.push(si);
            }
        }
    }

    let mut out = BTreeMap::new();
    for (bi, &pc) in blocks.iter().enumerate() {
        let mut arr = [None; 128];
        let mut any = false;
        for (r, &lat) in in_state[bi].iter().enumerate() {
            if let SplatLat::Const(c) = lat {
                arr[r] = Some(c);
                any = true;
            }
        }
        if any {
            out.insert(pc, arr);
        }
    }
    out
}

struct Emitter<'a, 'b, M: Module> {
    module: &'a mut M,
    builder: &'a mut FunctionBuilder<'b>,
    ctx: Value,
    mem_base: Value,
    mf_trusted: MemFlagsData,
    mf_guest: MemFlagsData,
    mf_bitcast: MemFlagsData,
    func: &'a FunctionInfo,
    known_funcs: &'a BTreeMap<u32, FuncId>,
    helpers: RuntimeHelpers,
    pc_to_block: &'a BTreeMap<u32, Block>,
    switch_by_pc: &'a BTreeMap<u32, &'a [u32]>,
    stats: &'a mut TranslateStats,
    /// Function-wide Cranelift SSA variables for touched GPRs (multi-block functions <= 1200 blocks).
    gpr_vars: [Option<Variable>; 32],
    ssa_used_gprs: u32,
    ssa_written_gprs: u32,
    /// Per-basic-block write-back caches for PPC architectural registers.
    /// Eliminates redundant `[ctx + off]` loads/stores and x86 store-forwarding stalls
    /// inside straight-line sequences; flushed before every call, fallback, and block exit.
    gpr_cache: [Option<(Value, bool)>; 32],
    fpr_cache: [Option<(Value, bool)>; 32],
    vr_cache: [Option<(Value, Type, bool)>; 128],
    /// Known uniform `vspltis*` constants held in VRs at the current point in the block.
    vr_splat: [Option<VrSplat>; 128],
    cr_cache: Option<(Value, bool)>,
    xer_cache: Option<(Value, bool)>,
    /// Shared 4-byte stack slot receiving results from `PreserveAll` cold `mmio_read32` calls.
    mmio_out_slot: Option<StackSlot>,
}

impl<'a, 'b, M: Module> Emitter<'a, 'b, M> {
    fn clear_regs(&mut self) {
        self.gpr_cache = [None; 32];
        self.fpr_cache = [None; 32];
        self.vr_cache = [None; 128];
        self.vr_splat = [None; 128];
        self.cr_cache = None;
        self.xer_cache = None;
    }

    fn flush_ssa_gprs(&mut self) {
        let mut mask = self.ssa_written_gprs;
        while mask != 0 {
            let r = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(var) = self.gpr_vars[r] {
                let v = self.builder.use_var(var);
                self.builder
                    .ins()
                    .store(self.mf_trusted, v, self.ctx, ctx_offset::gpr(r as u8));
            }
        }
    }

    fn reload_ssa_gprs(&mut self) {
        let mut mask = self.ssa_used_gprs;
        while mask != 0 {
            let r = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(var) = self.gpr_vars[r] {
                let v = self.builder.ins().load(
                    types::I64,
                    self.mf_trusted,
                    self.ctx,
                    ctx_offset::gpr(r as u8),
                );
                self.builder.def_var(var, v);
            }
        }
    }

    fn flush_gpr(&mut self, reg: u8) {
        let idx = usize::from(reg & 31);
        if self.gpr_vars[idx].is_some() {
            return;
        }
        if let Some((v, true)) = self.gpr_cache[idx] {
            self.builder
                .ins()
                .store(self.mf_trusted, v, self.ctx, ctx_offset::gpr(reg));
            self.gpr_cache[idx] = Some((v, false));
        }
    }

    fn flush_vr(&mut self, vr: u8) {
        let idx = usize::from(vr & 127);
        if let Some((v, ty, true)) = self.vr_cache[idx] {
            self.builder
                .ins()
                .store(self.mf_trusted, v, self.ctx, ctx_offset::vr(vr & 127));
            self.vr_cache[idx] = Some((v, ty, false));
        }
    }

    fn flush_and_clear_regs(&mut self) {
        for (i, slot) in self.gpr_cache.iter_mut().enumerate() {
            if let Some((v, true)) = *slot {
                self.builder
                    .ins()
                    .store(self.mf_trusted, v, self.ctx, ctx_offset::gpr(i as u8));
            }
            *slot = None;
        }
        for (i, slot) in self.fpr_cache.iter_mut().enumerate() {
            if let Some((v, true)) = *slot {
                self.builder
                    .ins()
                    .store(self.mf_trusted, v, self.ctx, ctx_offset::fpr(i as u8));
            }
            *slot = None;
        }
        for (i, slot) in self.vr_cache.iter_mut().enumerate() {
            if let Some((v, _, true)) = *slot {
                self.builder
                    .ins()
                    .store(self.mf_trusted, v, self.ctx, ctx_offset::vr(i as u8));
            }
            *slot = None;
        }
        self.vr_splat = [None; 128];
        if let Some((v, true)) = self.cr_cache.take() {
            self.builder
                .ins()
                .store(self.mf_trusted, v, self.ctx, ctx_offset::CR);
        }
        if let Some((v, true)) = self.xer_cache.take() {
            self.builder
                .ins()
                .store(self.mf_trusted, v, self.ctx, ctx_offset::XER);
        }
    }

    #[inline]
    fn load_gpr(&mut self, reg: u8) -> Value {
        let idx = usize::from(reg & 31);
        if let Some(var) = self.gpr_vars[idx] {
            return self.builder.use_var(var);
        }
        if let Some((v, _)) = self.gpr_cache[idx] {
            return v;
        }
        let v =
            self.builder
                .ins()
                .load(types::I64, self.mf_trusted, self.ctx, ctx_offset::gpr(reg));
        self.gpr_cache[idx] = Some((v, false));
        v
    }

    #[inline]
    fn load_gpr_or_zero(&mut self, reg: u8) -> Value {
        if reg == 0 {
            self.builder.ins().iconst(types::I64, 0)
        } else {
            self.load_gpr(reg)
        }
    }

    #[inline]
    fn store_gpr(&mut self, reg: u8, val: Value) {
        let idx = usize::from(reg & 31);
        if let Some(var) = self.gpr_vars[idx] {
            debug_assert!(
                (self.ssa_written_gprs >> idx) & 1 != 0,
                "GPR r{idx} written without being in ssa_written_gprs"
            );
            self.builder.def_var(var, val);
            return;
        }
        self.gpr_cache[idx] = Some((val, true));
    }

    #[inline]
    fn load_fpr(&mut self, reg: u8) -> Value {
        let idx = usize::from(reg & 31);
        if let Some((v, _)) = self.fpr_cache[idx] {
            return v;
        }
        let v =
            self.builder
                .ins()
                .load(types::F64, self.mf_trusted, self.ctx, ctx_offset::fpr(reg));
        self.fpr_cache[idx] = Some((v, false));
        v
    }

    #[inline]
    fn store_fpr(&mut self, reg: u8, val: Value) {
        self.fpr_cache[usize::from(reg & 31)] = Some((val, true));
    }

    #[inline]
    fn load_vr_lane(&mut self, vr: u8, lane: i32) -> Value {
        let idx = usize::from(vr & 127);
        if let Some((v, ty, _)) = self.vr_cache[idx] {
            let v32 = if ty == types::I32X4 {
                v
            } else {
                self.builder.ins().bitcast(types::I32X4, self.mf_bitcast, v)
            };
            return self.builder.ins().extractlane(v32, lane as u8);
        }
        self.builder.ins().load(
            types::I32,
            self.mf_trusted,
            self.ctx,
            ctx_offset::vr(vr & 127) + lane * 4,
        )
    }

    #[inline]
    fn store_vr_lane(&mut self, vr: u8, lane: i32, val: Value) {
        let idx = usize::from(vr & 127);
        self.vr_splat[idx] = None;
        if let Some((v, ty, _)) = self.vr_cache[idx] {
            let v32 = if ty == types::I32X4 {
                v
            } else {
                self.builder.ins().bitcast(types::I32X4, self.mf_bitcast, v)
            };
            let updated = self.builder.ins().insertlane(v32, val, lane as u8);
            self.vr_cache[idx] = Some((updated, types::I32X4, true));
            return;
        }
        self.builder.ins().store(
            self.mf_trusted,
            val,
            self.ctx,
            ctx_offset::vr(vr & 127) + lane * 4,
        );
    }

    /// Vector register `vr` as a SIMD value of type `ty`. Its four words are stored in host
    /// order, so big-endian byte `k` is SIMD byte `k ^ 3` and big-endian halfword `h` is SIMD
    /// halfword `h ^ 1`.
    fn load_vr_vec(&mut self, vr: u8, ty: Type) -> Value {
        let idx = usize::from(vr & 127);
        if let Some((v, cty, _)) = self.vr_cache[idx] {
            return if cty == ty {
                v
            } else {
                self.builder.ins().bitcast(ty, self.mf_bitcast, v)
            };
        }
        let v = self
            .builder
            .ins()
            .load(ty, self.mf_trusted, self.ctx, ctx_offset::vr(vr & 127));
        self.vr_cache[idx] = Some((v, ty, false));
        v
    }

    fn store_vr_vec(&mut self, vr: u8, v: Value) {
        let idx = usize::from(vr & 127);
        self.vr_splat[idx] = None;
        let ty = self.builder.func.dfg.value_type(v);
        self.vr_cache[idx] = Some((v, ty, true));
    }

    /// Constant `I8X16` vector from 16 raw bytes.
    fn const_i8x16(&mut self, bytes: [u8; 16]) -> Value {
        let h = self
            .builder
            .func
            .dfg
            .constants
            .insert(ConstantData::from(bytes.as_slice()));
        self.builder.ins().vconst(types::I8X16, h)
    }

    /// The four lanes of `v` times `scale` (a power of two from a conversion's immediate).
    fn scale_f32x4(&mut self, v: Value, scale: f32) -> Value {
        if scale == 1.0 {
            return v;
        }
        let s = self.builder.ins().f32const(scale);
        let s = self.builder.ins().splat(types::F32X4, s);
        self.builder.ins().fmul(v, s)
    }

    /// Byte `m` of the result is byte `mask[m]` of the SIMD bytes of `a` then `b`.
    fn shuffle_bytes(&mut self, a: Value, b: Value, mask: impl Fn(usize) -> usize) -> Value {
        let bytes: Vec<u8> = (0..16).map(|m| mask(m) as u8).collect();
        let imm = self
            .builder
            .func
            .dfg
            .immediates
            .push(ConstantData::from(bytes));
        self.builder.ins().shuffle(a, b, imm)
    }

    /// Stores bytes `p..p + size` of the big-endian block value `block` at `aligned + p` when
    /// `cond` is non-zero. Returns the next position: `p + size` if it stored, `p` if not.
    fn store_block_chunk(
        &mut self,
        aligned: Value,
        block: Value,
        p: Value,
        size: i64,
        cond: Value,
    ) -> Value {
        let store_blk = self.builder.create_block();
        let next = self.builder.create_block();
        self.builder.append_block_param(next, types::I64);
        self.builder
            .ins()
            .brif(cond, store_blk, &[], next, &[BlockArg::Value(p)]);

        self.builder.switch_to_block(store_blk);
        let bits = self.builder.ins().ishl_imm_s(p, 3);
        let top = self.builder.ins().ishl(block, bits);
        let amt = self.builder.ins().iconst(types::I64, 128 - 8 * size);
        let chunk = self.builder.ins().ushr(top, amt);
        let (lo, _) = self.builder.ins().isplit(chunk);
        let v = match size {
            8 => self.builder.ins().bswap(lo),
            4 => {
                let w = self.builder.ins().ireduce(types::I32, lo);
                self.builder.ins().bswap(w)
            }
            2 => {
                let h = self.builder.ins().ireduce(types::I16, lo);
                self.builder.ins().bswap(h)
            }
            _ => self.builder.ins().ireduce(types::I8, lo),
        };
        let addr = self.builder.ins().iadd(aligned, p);
        let ptr = self.guest_ptr(addr);
        self.builder.ins().store(self.mf_guest, v, ptr, 0);
        let np = self.builder.ins().iadd_imm_s(p, size);
        self.builder.ins().jump(next, &[BlockArg::Value(np)]);

        self.builder.switch_to_block(next);
        self.builder.block_params(next)[0]
    }

    /// Emits standalone `stvlx*` reading `s` from `ctx.vr[s]` (caller must have flushed `s`).
    fn emit_stvlx_from_ctx(&mut self, s: u8, ea: Value) {
        let aligned = self.builder.ins().band_imm_s(ea, !0xF);
        let eb = self.builder.ins().band_imm_s(ea, 0xF);
        let whole = self.builder.create_block();
        let part = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.ins().brif(eb, part, &[], whole, &[]);

        self.builder.switch_to_block(whole);
        let wv = self.builder.ins().load(
            types::I8X16,
            self.mf_trusted,
            self.ctx,
            ctx_offset::vr(s & 127),
        );
        let raw = self.shuffle_bytes(wv, wv, |m| m ^ 3);
        let ptr = self.guest_ptr(aligned);
        self.builder.ins().store(self.mf_guest, raw, ptr, 0);
        self.builder.ins().jump(done, &[]);

        // Naturally aligned pieces from `eb` up to 16.
        self.builder.switch_to_block(part);
        let hi = self.builder.ins().load(
            types::I64,
            self.mf_trusted,
            self.ctx,
            ctx_offset::vr(s & 127),
        );
        let lo = self.builder.ins().load(
            types::I64,
            self.mf_trusted,
            self.ctx,
            ctx_offset::vr(s & 127) + 8,
        );
        // Reassemble big-endian i128 from the 4 host-endian 32-bit lanes `[w0, w1, w2, w3]`.
        let hi_be = self.builder.ins().rotl_imm_s(hi, 32);
        let lo_be = self.builder.ins().rotl_imm_s(lo, 32);
        let pv = self.builder.ins().iconcat(lo_be, hi_be);
        let bits = self.builder.ins().ishl_imm_s(eb, 3);
        let block = self.builder.ins().ushr(pv, bits);
        let mut p = eb;
        for size in [1, 2, 4, 8] {
            let cond = self.builder.ins().band_imm_s(p, size);
            p = self.store_block_chunk(aligned, block, p, size, cond);
        }
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
    }

    /// Emits standalone `stvrx*` reading `s` from `ctx.vr[s]` (caller must have flushed `s`).
    fn emit_stvrx_from_ctx(&mut self, s: u8, ea: Value) {
        let aligned = self.builder.ins().band_imm_s(ea, !0xF);
        let eb = self.builder.ins().band_imm_s(ea, 0xF);
        let parts = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.ins().brif(eb, parts, &[], done, &[]);

        self.builder.switch_to_block(parts);
        let hi = self.builder.ins().load(
            types::I64,
            self.mf_trusted,
            self.ctx,
            ctx_offset::vr(s & 127),
        );
        let lo = self.builder.ins().load(
            types::I64,
            self.mf_trusted,
            self.ctx,
            ctx_offset::vr(s & 127) + 8,
        );
        let hi_be = self.builder.ins().rotl_imm_s(hi, 32);
        let lo_be = self.builder.ins().rotl_imm_s(lo, 32);
        let pv = self.builder.ins().iconcat(lo_be, hi_be);
        let bits = self.builder.ins().ishl_imm_s(eb, 3);
        let full = self.builder.ins().iconst(types::I64, 128);
        let amt = self.builder.ins().isub(full, bits);
        let block = self.builder.ins().ishl(pv, amt);
        let mut p = self.builder.ins().iconst(types::I64, 0);
        for size in [8, 4, 2, 1] {
            let cond = self.builder.ins().band_imm_s(eb, size);
            p = self.store_block_chunk(aligned, block, p, size, cond);
        }
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
    }

    /// Fuses adjacent `stvlx* s, ea1` + `stvrx* s, ea2` on the same VR into a single unaligned
    /// 16-byte host store when `ea2 == ea1 + 16` (no 32-bit wrap), routing the rare mismatched
    /// case to the `PreserveAll` fallback trampoline so zero dead chunk code bloats the hot loop.
    fn try_emit_stvlx_stvrx_pair(
        &mut self,
        pc_a: u32,
        a: Instruction,
        pc_b: u32,
        b: Instruction,
    ) -> bool {
        let sa = match a.opcode {
            Opcode::Stvlx | Opcode::Stvlxl => a.rt(),
            Opcode::Stvlx128 | Opcode::Stvlxl128 => a.vd128(),
            _ => return false,
        };
        let sb = match b.opcode {
            Opcode::Stvrx | Opcode::Stvrxl => b.rt(),
            Opcode::Stvrx128 | Opcode::Stvrxl128 => b.vd128(),
            _ => return false,
        };
        if sa != sb {
            return false;
        }
        self.stats.native_insns += 2;
        let a_ra = (a.ra() != 0).then(|| (a.ra(), self.load_gpr(a.ra())));
        let a_rb = (a.rb(), self.load_gpr(a.rb()));
        let b_ra = (b.ra() != 0).then(|| (b.ra(), self.load_gpr(b.ra())));
        let b_rb = (b.rb(), self.load_gpr(b.rb()));
        let ea1 = match a_ra {
            Some((_, base)) => self.builder.ins().iadd(base, a_rb.1),
            None => a_rb.1,
        };
        let ea2 = match b_ra {
            Some((_, base)) => self.builder.ins().iadd(base, b_rb.1),
            None => b_rb.1,
        };
        let ea1_32 = self.builder.ins().ireduce(types::I32, ea1);
        let ea2_32 = self.builder.ins().ireduce(types::I32, ea2);
        let ea1_u64 = self.builder.ins().uextend(types::I64, ea1_32);
        let ea2_u64 = self.builder.ins().uextend(types::I64, ea2_32);
        let expect = self.builder.ins().iadd_imm_s(ea1_u64, 16);
        let is_pair = self.builder.ins().icmp(IntCC::Equal, ea2_u64, expect);

        let v = self.load_vr_vec(sa, types::I8X16);
        let fast_blk = self.builder.create_block();
        let slow_blk = self.builder.create_block();
        self.builder.set_cold_block(slow_blk);
        let done = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_pair, fast_blk, &[], slow_blk, &[]);

        self.builder.switch_to_block(fast_blk);
        let raw = self.shuffle_bytes(v, v, |m| m ^ 3);
        let ptr = self.builder.ins().iadd(self.mem_base, ea1_u64);
        self.builder.ins().store(self.mf_guest, raw, ptr, 0);
        self.builder.ins().jump(done, &[]);

        // Cold mismatch path: write only the operands `stvlx*`/`stvrx*` read into `ctx` and
        // invoke the `PreserveAll` fallback wrapper (neither instruction modifies any register).
        self.builder.switch_to_block(slow_blk);
        self.builder
            .ins()
            .store(self.mf_trusted, v, self.ctx, ctx_offset::vr(sa & 127));
        let mut flushed_gprs = 0u32;
        for (reg, val) in a_ra.into_iter().chain([a_rb]).chain(b_ra).chain([b_rb]) {
            let bit = 1u32 << (reg & 31);
            if flushed_gprs & bit == 0 {
                flushed_gprs |= bit;
                self.builder
                    .ins()
                    .store(self.mf_trusted, val, self.ctx, ctx_offset::gpr(reg));
            }
        }
        let fref = self
            .module
            .declare_func_in_func(self.helpers.exec_fallback_pa, self.builder.func);
        for (pc, insn) in [(pc_a, a), (pc_b, b)] {
            let raw_v = self.builder.ins().iconst(types::I32, i64::from(insn.raw));
            let cia_v = self.builder.ins().iconst(types::I32, i64::from(pc));
            self.builder.ins().call(fref, &[self.ctx, raw_v, cia_v]);
        }
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
        true
    }

    #[inline]
    fn load_cr(&mut self) -> Value {
        if let Some((v, _)) = self.cr_cache {
            return v;
        }
        let v = self
            .builder
            .ins()
            .load(types::I32, self.mf_trusted, self.ctx, ctx_offset::CR);
        self.cr_cache = Some((v, false));
        v
    }

    #[inline]
    fn store_cr(&mut self, val: Value) {
        self.cr_cache = Some((val, true));
    }

    #[inline]
    fn load_xer(&mut self) -> Value {
        if let Some((v, _)) = self.xer_cache {
            return v;
        }
        let v = self
            .builder
            .ins()
            .load(types::I32, self.mf_trusted, self.ctx, ctx_offset::XER);
        self.xer_cache = Some((v, false));
        v
    }

    #[inline]
    fn store_xer(&mut self, val: Value) {
        self.xer_cache = Some((val, true));
    }

    fn set_xer_ca(&mut self, carry_i8: Value) {
        let xer = self.load_xer();
        let cleared = self
            .builder
            .ins()
            .band_imm_s(xer, i64::from(!XER_CA as i32));
        let ext = self.builder.ins().uextend(types::I32, carry_i8);
        let shifted = self.builder.ins().ishl_imm_s(ext, 29);
        let updated = self.builder.ins().bor(cleared, shifted);
        self.store_xer(updated);
    }

    fn xer_ca_u64(&mut self) -> Value {
        let xer = self.load_xer();
        let bit = self.builder.ins().ushr_imm_s(xer, 29);
        let masked = self.builder.ins().band_imm_s(bit, 1);
        self.builder.ins().uextend(types::I64, masked)
    }

    fn set_cr_field_bits(&mut self, field: u8, bits4: Value) {
        let shift = i64::from((7 - (field & 7)) * 4);
        let mask = !(0xFu32 << (shift as u32));
        let cr = self.load_cr();
        let cleared = self.builder.ins().band_imm_s(cr, i64::from(mask as i32));
        let placed = self.builder.ins().ishl_imm_s(bits4, shift);
        let updated = self.builder.ins().bor(cleared, placed);
        self.store_cr(updated);
    }

    /// Updates CR0 using Xbox 360 32-bit computation mode (`MSR.SF = 0`):
    /// truncates `res` to `i32` and compares signed against `0`.
    fn update_cr0(&mut self, res: Value) {
        let res32 = self.builder.ins().ireduce(types::I32, res);
        let zero32 = self.builder.ins().iconst(types::I32, 0);
        self.emit_cr_compare_signed(0, res32, zero32);
    }

    fn emit_cr_compare_signed(&mut self, crfd: u8, a: Value, b: Value) {
        let lt = self.builder.ins().icmp(IntCC::SignedLessThan, a, b);
        let gt = self.builder.ins().icmp(IntCC::SignedGreaterThan, a, b);
        let eq = self.builder.ins().icmp(IntCC::Equal, a, b);
        self.pack_cr_field(crfd, lt, gt, eq);
    }

    fn emit_cr_compare_unsigned(&mut self, crfd: u8, a: Value, b: Value) {
        let lt = self.builder.ins().icmp(IntCC::UnsignedLessThan, a, b);
        let gt = self.builder.ins().icmp(IntCC::UnsignedGreaterThan, a, b);
        let eq = self.builder.ins().icmp(IntCC::Equal, a, b);
        self.pack_cr_field(crfd, lt, gt, eq);
    }

    fn pack_cr_field(&mut self, crfd: u8, lt: Value, gt: Value, eq: Value) {
        let lt32 = self.builder.ins().uextend(types::I32, lt);
        let gt32 = self.builder.ins().uextend(types::I32, gt);
        let eq32 = self.builder.ins().uextend(types::I32, eq);
        let xer = self.load_xer();
        let so32 = self.builder.ins().ushr_imm_s(xer, 31);
        let b3 = self.builder.ins().ishl_imm_s(lt32, 3);
        let b2 = self.builder.ins().ishl_imm_s(gt32, 2);
        let b1 = self.builder.ins().ishl_imm_s(eq32, 1);
        let t0 = self.builder.ins().bor(b3, b2);
        let t1 = self.builder.ins().bor(b1, so32);
        let bits = self.builder.ins().bor(t0, t1);
        self.set_cr_field_bits(crfd, bits);
    }

    fn guest_ptr(&mut self, ea64: Value) -> Value {
        let ea32 = self.builder.ins().ireduce(types::I32, ea64);
        let off = self.builder.ins().uextend(types::I64, ea32);
        self.builder.ins().iadd(self.mem_base, off)
    }

    fn ea_d(&mut self, insn: Instruction) -> Value {
        let base = self.load_gpr_or_zero(insn.ra());
        self.builder.ins().iadd_imm_s(base, i64::from(insn.simm()))
    }

    fn ea_ds(&mut self, insn: Instruction) -> Value {
        let base = self.load_gpr_or_zero(insn.ra());
        self.builder.ins().iadd_imm_s(base, i64::from(insn.ds()))
    }

    fn ea_x(&mut self, insn: Instruction) -> Value {
        let base = self.load_gpr_or_zero(insn.ra());
        let idx = self.load_gpr(insn.rb());
        self.builder.ins().iadd(base, idx)
    }

    /// Reads a 32-bit big-endian guest word, routing `0x7FC8_0000..0x8000_0000` to MMIO.
    fn load_guest_be32_mmio(&mut self, ea64: Value, swap_for_le: bool) -> Value {
        let ea32 = self.builder.ins().ireduce(types::I32, ea64);
        let rel = self.builder.ins().iadd_imm_s(ea32, -(0x7FC8_0000i64));
        let is_mmio = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, rel, 0x0038_0000);

        let mmio_blk = self.builder.create_block();
        self.builder.set_cold_block(mmio_blk);
        let ram_blk = self.builder.create_block();
        let merge_blk = self.builder.create_block();
        self.builder.append_block_param(merge_blk, types::I32);

        self.builder
            .ins()
            .brif(is_mmio, mmio_blk, &[], ram_blk, &[]);

        self.builder.switch_to_block(mmio_blk);
        let slot = *self.mmio_out_slot.get_or_insert_with(|| {
            self.builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                4,
                2,
            ))
        });
        let out_ptr = self.builder.ins().stack_addr(types::I64, slot, 0);
        let fref = self
            .module
            .declare_func_in_func(self.helpers.mmio_read32, self.builder.func);
        self.builder.ins().call(fref, &[self.ctx, ea32, out_ptr]);
        let mut mv = self
            .builder
            .ins()
            .load(types::I32, self.mf_trusted, out_ptr, 0);
        if swap_for_le {
            mv = self.builder.ins().bswap(mv);
        }
        self.builder.ins().jump(merge_blk, &[BlockArg::Value(mv)]);

        self.builder.switch_to_block(ram_blk);
        let off = self.builder.ins().uextend(types::I64, ea32);
        let ptr = self.builder.ins().iadd(self.mem_base, off);
        let raw = self.builder.ins().load(types::I32, self.mf_guest, ptr, 0);
        let rv = if swap_for_le {
            raw
        } else {
            self.builder.ins().bswap(raw)
        };
        self.builder.ins().jump(merge_blk, &[BlockArg::Value(rv)]);

        self.builder.switch_to_block(merge_blk);
        self.builder.block_params(merge_blk)[0]
    }

    /// Writes a 32-bit big-endian guest word, routing `0x7FC8_0000..0x8000_0000` to MMIO.
    fn store_guest_be32_mmio(&mut self, ea64: Value, val32: Value, swap_for_le: bool) {
        let ea32 = self.builder.ins().ireduce(types::I32, ea64);
        let rel = self.builder.ins().iadd_imm_s(ea32, -(0x7FC8_0000i64));
        let is_mmio = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, rel, 0x0038_0000);

        let mmio_blk = self.builder.create_block();
        self.builder.set_cold_block(mmio_blk);
        let ram_blk = self.builder.create_block();
        let merge_blk = self.builder.create_block();

        self.builder
            .ins()
            .brif(is_mmio, mmio_blk, &[], ram_blk, &[]);

        self.builder.switch_to_block(mmio_blk);
        let fref = self
            .module
            .declare_func_in_func(self.helpers.mmio_write32, self.builder.func);
        let mv = if swap_for_le {
            self.builder.ins().bswap(val32)
        } else {
            val32
        };
        self.builder.ins().call(fref, &[self.ctx, ea32, mv]);
        self.builder.ins().jump(merge_blk, &[]);

        self.builder.switch_to_block(ram_blk);
        let off = self.builder.ins().uextend(types::I64, ea32);
        let ptr = self.builder.ins().iadd(self.mem_base, off);
        let sv = if swap_for_le {
            val32
        } else {
            self.builder.ins().bswap(val32)
        };
        self.builder.ins().store(self.mf_guest, sv, ptr, 0);
        self.builder.ins().jump(merge_blk, &[]);

        self.builder.switch_to_block(merge_blk);
    }

    fn emit_fallback(&mut self, pc: u32, raw: u32) {
        self.flush_and_clear_regs();
        self.flush_ssa_gprs();
        self.stats.fallback_insns += 1;
        let fref = self
            .module
            .declare_func_in_func(self.helpers.exec_fallback, self.builder.func);
        let raw_v = self.builder.ins().iconst(types::I32, i64::from(raw));
        let cia_v = self.builder.ins().iconst(types::I32, i64::from(pc));
        self.builder.ins().call(fref, &[self.ctx, raw_v, cia_v]);
        self.reload_ssa_gprs();
    }

    fn emit_call_target(&mut self, target: u32) {
        self.flush_and_clear_regs();
        self.flush_ssa_gprs();
        if let Some(&fid) = self.known_funcs.get(&target) {
            let fref = self.module.declare_func_in_func(fid, self.builder.func);
            self.builder.ins().call(fref, &[self.ctx]);
        } else {
            let fref = self
                .module
                .declare_func_in_func(self.helpers.call_indirect, self.builder.func);
            let tv = self.builder.ins().iconst(types::I32, i64::from(target));
            self.builder.ins().call(fref, &[self.ctx, tv]);
        }
    }

    /// Whether a guest tail branch can be a real tail call (`return_call`): this function and
    /// every guest function use Cranelift's `tail` convention (the object compiler, ADR-041;
    /// the JIT tests keep the C convention and the old call-then-return).
    fn tail_calls(&self) -> bool {
        self.builder.func.signature.call_conv == CallConv::Tail
    }

    /// Ends the block by continuing in guest function `target`, which returns straight to our
    /// caller. A real tail call, so guest tail-branch loops do not grow the host stack.
    fn emit_tail_call(&mut self, target: u32) {
        match self.known_funcs.get(&target) {
            Some(&fid) if self.tail_calls() => {
                self.flush_and_clear_regs();
                self.flush_ssa_gprs();
                let fref = self.module.declare_func_in_func(fid, self.builder.func);
                self.builder.ins().return_call(fref, &[self.ctx]);
            }
            _ => {
                self.emit_call_target(target);
                self.builder.ins().return_(&[]);
            }
        }
    }

    /// `bctr` to a computed address, as a tail call into the compiled function's `tail` entry
    /// (`xenrust_resolve_tail`), or through `xenrust_call_indirect` when it has none.
    fn emit_tail_indirect(&mut self, target32: Value) {
        let indirect = self
            .module
            .declare_func_in_func(self.helpers.call_indirect, self.builder.func);
        if !self.tail_calls() {
            self.builder.ins().call(indirect, &[self.ctx, target32]);
            self.builder.ins().return_(&[]);
            return;
        }
        let resolve = self
            .module
            .declare_func_in_func(self.helpers.resolve_tail, self.builder.func);
        let call = self.builder.ins().call(resolve, &[self.ctx, target32]);
        let entry = self.builder.inst_results(call)[0];
        let (tail_blk, slow_blk) = (self.builder.create_block(), self.builder.create_block());
        self.builder.ins().brif(entry, tail_blk, &[], slow_blk, &[]);
        self.builder.switch_to_block(tail_blk);
        let sig = self.builder.func.signature.clone();
        let sig_ref = self.builder.import_signature(sig);
        self.builder
            .ins()
            .return_call_indirect(sig_ref, entry, &[self.ctx]);
        self.builder.switch_to_block(slow_blk);
        self.builder.ins().call(indirect, &[self.ctx, target32]);
        self.builder.ins().return_(&[]);
    }

    fn eval_bo_bi(&mut self, bo: u8, bi: u8) -> Value {
        let ctr_ok = if (bo & 0x04) == 0 {
            let ctr =
                self.builder
                    .ins()
                    .load(types::I64, self.mf_trusted, self.ctx, ctx_offset::CTR);
            let dec = self.builder.ins().iadd_imm_s(ctr, -1);
            self.builder
                .ins()
                .store(self.mf_trusted, dec, self.ctx, ctx_offset::CTR);
            // Only the low 32 bits count, as on the console (Xenia truncates the same way).
            let dec32 = self.builder.ins().ireduce(types::I32, dec);
            if (bo & 0x02) != 0 {
                self.builder.ins().icmp_imm_s(IntCC::Equal, dec32, 0)
            } else {
                self.builder.ins().icmp_imm_s(IntCC::NotEqual, dec32, 0)
            }
        } else {
            self.builder.ins().iconst(types::I8, 1)
        };

        let cond_ok = if (bo & 0x10) == 0 {
            let cr = self.load_cr();
            let bit = self.builder.ins().ushr_imm_s(cr, i64::from(31 - (bi & 31)));
            let bit1 = self.builder.ins().band_imm_s(bit, 1);
            let expect = i64::from((bo & 0x08) != 0);
            self.builder.ins().icmp_imm_s(IntCC::Equal, bit1, expect)
        } else {
            self.builder.ins().iconst(types::I8, 1)
        };

        self.builder.ins().band(ctr_ok, cond_ok)
    }

    /// Emits IR for one instruction. Returns `true` if the current Cranelift block is terminated.
    fn emit_insn(&mut self, pc: u32, insn: Instruction) -> bool {
        self.stats.total_insns += 1;
        let next_pc = pc.wrapping_add(4);

        match insn.opcode {
            // =========================================================================
            // Branches & calls (Step 4.2 + 4.4)
            // =========================================================================
            Opcode::B => {
                self.stats.native_insns += 1;
                let target = insn.branch_target(pc).unwrap_or(next_pc);
                if insn.lk() {
                    let lr_v = self.builder.ins().iconst(types::I64, i64::from(next_pc));
                    self.builder
                        .ins()
                        .store(self.mf_trusted, lr_v, self.ctx, ctx_offset::LR);
                    self.emit_call_target(target);
                    self.reload_ssa_gprs();
                    return false;
                }
                self.flush_and_clear_regs();
                if let Some(&blk) = self.pc_to_block.get(&target) {
                    self.builder.ins().jump(blk, &[]);
                } else {
                    // Tail call outside this function
                    self.emit_tail_call(target);
                }
                true
            }
            Opcode::Bc => {
                self.stats.native_insns += 1;
                let target = insn.branch_target(pc).unwrap_or(next_pc);
                let taken = self.eval_bo_bi(insn.rt(), insn.ra());
                if insn.lk() {
                    let lr_v = self.builder.ins().iconst(types::I64, i64::from(next_pc));
                    self.builder
                        .ins()
                        .store(self.mf_trusted, lr_v, self.ctx, ctx_offset::LR);
                    self.flush_and_clear_regs();
                    let call_blk = self.builder.create_block();
                    let cont_blk = self.builder.create_block();
                    self.builder.ins().brif(taken, call_blk, &[], cont_blk, &[]);
                    self.builder.switch_to_block(call_blk);
                    self.emit_call_target(target);
                    self.reload_ssa_gprs();
                    self.builder.ins().jump(cont_blk, &[]);
                    self.builder.switch_to_block(cont_blk);
                    return false;
                }
                self.flush_and_clear_regs();
                let fall_blk = self.pc_to_block.get(&next_pc).copied();
                if let Some(&tblk) = self.pc_to_block.get(&target) {
                    if insn.is_unconditional_bo() {
                        self.builder.ins().jump(tblk, &[]);
                    } else if let Some(fblk) = fall_blk {
                        self.builder.ins().brif(taken, tblk, &[], fblk, &[]);
                    } else {
                        let ret_blk = self.builder.create_block();
                        self.builder.ins().brif(taken, tblk, &[], ret_blk, &[]);
                        self.builder.switch_to_block(ret_blk);
                        self.flush_ssa_gprs();
                        self.builder.ins().return_(&[]);
                    }
                    true
                } else {
                    // Conditional tail call
                    let tail_blk = self.builder.create_block();
                    let cont_blk = fall_blk.unwrap_or_else(|| self.builder.create_block());
                    self.builder.ins().brif(taken, tail_blk, &[], cont_blk, &[]);
                    self.builder.switch_to_block(tail_blk);
                    self.emit_tail_call(target);
                    if fall_blk.is_none() {
                        self.builder.switch_to_block(cont_blk);
                        self.flush_ssa_gprs();
                        if self.known_funcs.contains_key(&next_pc) {
                            self.emit_tail_call(next_pc);
                        } else {
                            self.builder.ins().return_(&[]);
                        }
                    }
                    true
                }
            }
            Opcode::Bclr => {
                self.stats.native_insns += 1;
                let taken = self.eval_bo_bi(insn.rt(), insn.ra());
                if insn.lk() {
                    let lr_old = self.builder.ins().load(
                        types::I64,
                        self.mf_trusted,
                        self.ctx,
                        ctx_offset::LR,
                    );
                    let target32 = self.builder.ins().ireduce(types::I32, lr_old);
                    let lr_new = self.builder.ins().iconst(types::I64, i64::from(next_pc));
                    self.builder
                        .ins()
                        .store(self.mf_trusted, lr_new, self.ctx, ctx_offset::LR);
                    self.flush_and_clear_regs();
                    let call_blk = self.builder.create_block();
                    let cont_blk = self.builder.create_block();
                    self.builder.ins().brif(taken, call_blk, &[], cont_blk, &[]);
                    self.builder.switch_to_block(call_blk);
                    self.flush_ssa_gprs();
                    let fref = self
                        .module
                        .declare_func_in_func(self.helpers.call_indirect, self.builder.func);
                    self.builder.ins().call(fref, &[self.ctx, target32]);
                    self.reload_ssa_gprs();
                    self.builder.ins().jump(cont_blk, &[]);
                    self.builder.switch_to_block(cont_blk);
                    return false;
                }
                self.flush_and_clear_regs();
                if insn.is_unconditional_bo() {
                    self.flush_ssa_gprs();
                    self.builder.ins().return_(&[]);
                    return true;
                }
                let ret_blk = self.builder.create_block();
                let fall_blk = self
                    .pc_to_block
                    .get(&next_pc)
                    .copied()
                    .unwrap_or_else(|| self.builder.create_block());
                self.builder.ins().brif(taken, ret_blk, &[], fall_blk, &[]);
                self.builder.switch_to_block(ret_blk);
                self.flush_ssa_gprs();
                self.builder.ins().return_(&[]);
                if !self.pc_to_block.contains_key(&next_pc) {
                    self.builder.switch_to_block(fall_blk);
                    self.flush_ssa_gprs();
                    if self.known_funcs.contains_key(&next_pc) {
                        self.emit_tail_call(next_pc);
                    } else {
                        self.builder.ins().return_(&[]);
                    }
                }
                true
            }
            Opcode::Bcctr => {
                self.stats.native_insns += 1;
                let ctr =
                    self.builder
                        .ins()
                        .load(types::I64, self.mf_trusted, self.ctx, ctx_offset::CTR);
                let target32 = self.builder.ins().ireduce(types::I32, ctr);
                let cond_ok = if (insn.rt() & 0x10) == 0 {
                    let cr = self.load_cr();
                    let bit = self
                        .builder
                        .ins()
                        .ushr_imm_s(cr, i64::from(31 - (insn.ra() & 31)));
                    let bit1 = self.builder.ins().band_imm_s(bit, 1);
                    let expect = i64::from((insn.rt() & 0x08) != 0);
                    self.builder.ins().icmp_imm_s(IntCC::Equal, bit1, expect)
                } else {
                    self.builder.ins().iconst(types::I8, 1)
                };

                if insn.lk() {
                    let lr_new = self.builder.ins().iconst(types::I64, i64::from(next_pc));
                    self.builder
                        .ins()
                        .store(self.mf_trusted, lr_new, self.ctx, ctx_offset::LR);
                    self.flush_and_clear_regs();
                    let call_blk = self.builder.create_block();
                    let cont_blk = self.builder.create_block();
                    self.builder
                        .ins()
                        .brif(cond_ok, call_blk, &[], cont_blk, &[]);
                    self.builder.switch_to_block(call_blk);
                    self.flush_ssa_gprs();
                    let fref = self
                        .module
                        .declare_func_in_func(self.helpers.call_indirect, self.builder.func);
                    self.builder.ins().call(fref, &[self.ctx, target32]);
                    self.reload_ssa_gprs();
                    self.builder.ins().jump(cont_blk, &[]);
                    self.builder.switch_to_block(cont_blk);
                    return false;
                }

                self.flush_and_clear_regs();

                // Switch table multi-way jump if detected for this `bctr`!
                if let Some(&targets) = self.switch_by_pc.get(&pc) {
                    let default_blk = self.builder.create_block();
                    let mut sw = Switch::new();
                    let mut seen = BTreeSet::new();
                    for &t in targets {
                        if seen.insert(t)
                            && let Some(&tblk) = self.pc_to_block.get(&t)
                        {
                            sw.set_entry(u128::from(t), tblk);
                        }
                    }
                    sw.emit(self.builder, target32, default_blk);
                    self.builder.switch_to_block(default_blk);
                    self.flush_ssa_gprs();
                    self.emit_tail_indirect(target32);
                    return true;
                }

                let call_blk = self.builder.create_block();
                if insn.is_unconditional_bo() {
                    self.builder.ins().jump(call_blk, &[]);
                    self.builder.switch_to_block(call_blk);
                    self.flush_ssa_gprs();
                    self.emit_tail_indirect(target32);
                    return true;
                }
                let fall_blk = self
                    .pc_to_block
                    .get(&next_pc)
                    .copied()
                    .unwrap_or_else(|| self.builder.create_block());
                self.builder
                    .ins()
                    .brif(cond_ok, call_blk, &[], fall_blk, &[]);
                self.builder.switch_to_block(call_blk);
                self.flush_ssa_gprs();
                self.emit_tail_indirect(target32);
                if !self.pc_to_block.contains_key(&next_pc) {
                    self.builder.switch_to_block(fall_blk);
                    self.flush_ssa_gprs();
                    if self.known_funcs.contains_key(&next_pc) {
                        self.emit_tail_call(next_pc);
                    } else {
                        self.builder.ins().return_(&[]);
                    }
                }
                true
            }

            // =========================================================================
            // Integer immediate, arithmetic, compare, logical, rotate/shift (Step 4.2)
            // =========================================================================
            Opcode::Addi => {
                self.stats.native_insns += 1;
                let base = self.load_gpr_or_zero(insn.ra());
                let res = self.builder.ins().iadd_imm_s(base, i64::from(insn.simm()));
                self.store_gpr(insn.rt(), res);
                false
            }
            Opcode::Addis => {
                self.stats.native_insns += 1;
                let base = self.load_gpr_or_zero(insn.ra());
                let res = self
                    .builder
                    .ins()
                    .iadd_imm_s(base, i64::from(insn.simm()) << 16);
                self.store_gpr(insn.rt(), res);
                false
            }
            Opcode::Addic | Opcode::AddicDot => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let imm = i64::from(insn.simm());
                let res = self.builder.ins().iadd_imm_s(a, imm);
                let a32 = self.builder.ins().ireduce(types::I32, a);
                let b32 = self.builder.ins().iconst(types::I32, imm);
                let (_, carry) = self.builder.ins().uadd_overflow(a32, b32);
                self.store_gpr(insn.rt(), res);
                self.set_xer_ca(carry);
                if insn.opcode == Opcode::AddicDot {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Subfic => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let imm = i64::from(insn.simm());
                let b = self.builder.ins().iconst(types::I64, imm);
                let res = self.builder.ins().isub(b, a);
                let a32 = self.builder.ins().ireduce(types::I32, a);
                let na32 = self.builder.ins().bnot(a32);
                let b32 = self.builder.ins().iconst(types::I32, imm);
                let one32 = self.builder.ins().iconst(types::I32, 1);
                let (s1, c1) = self.builder.ins().uadd_overflow(na32, b32);
                let (_, c2) = self.builder.ins().uadd_overflow(s1, one32);
                let carry = self.builder.ins().bor(c1, c2);
                self.store_gpr(insn.rt(), res);
                self.set_xer_ca(carry);
                false
            }
            Opcode::Mulli => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let res = self.builder.ins().imul_imm_s(a, i64::from(insn.simm()));
                self.store_gpr(insn.rt(), res);
                false
            }
            Opcode::Cmpi => {
                self.stats.native_insns += 1;
                let raw_a = self.load_gpr(insn.ra());
                let a = if insn.cmp_l() {
                    raw_a
                } else {
                    let a32 = self.builder.ins().ireduce(types::I32, raw_a);
                    self.builder.ins().sextend(types::I64, a32)
                };
                let b = self
                    .builder
                    .ins()
                    .iconst(types::I64, i64::from(insn.simm()));
                self.emit_cr_compare_signed(insn.crfd(), a, b);
                false
            }
            Opcode::Cmpli => {
                self.stats.native_insns += 1;
                let raw_a = self.load_gpr(insn.ra());
                let a = if insn.cmp_l() {
                    raw_a
                } else {
                    let a32 = self.builder.ins().ireduce(types::I32, raw_a);
                    self.builder.ins().uextend(types::I64, a32)
                };
                let b = self
                    .builder
                    .ins()
                    .iconst(types::I64, i64::from(insn.uimm()));
                self.emit_cr_compare_unsigned(insn.crfd(), a, b);
                false
            }
            Opcode::Cmp => {
                self.stats.native_insns += 1;
                let ra = self.load_gpr(insn.ra());
                let rb = self.load_gpr(insn.rb());
                let (a, b) = if insn.cmp_l() {
                    (ra, rb)
                } else {
                    let a32 = self.builder.ins().ireduce(types::I32, ra);
                    let b32 = self.builder.ins().ireduce(types::I32, rb);
                    (
                        self.builder.ins().sextend(types::I64, a32),
                        self.builder.ins().sextend(types::I64, b32),
                    )
                };
                self.emit_cr_compare_signed(insn.crfd(), a, b);
                false
            }
            Opcode::Cmpl => {
                self.stats.native_insns += 1;
                let ra = self.load_gpr(insn.ra());
                let rb = self.load_gpr(insn.rb());
                let (a, b) = if insn.cmp_l() {
                    (ra, rb)
                } else {
                    let a32 = self.builder.ins().ireduce(types::I32, ra);
                    let b32 = self.builder.ins().ireduce(types::I32, rb);
                    (
                        self.builder.ins().uextend(types::I64, a32),
                        self.builder.ins().uextend(types::I64, b32),
                    )
                };
                self.emit_cr_compare_unsigned(insn.crfd(), a, b);
                false
            }
            Opcode::Ori => {
                self.stats.native_insns += 1;
                if insn.raw != 0x6000_0000 {
                    let s = self.load_gpr(insn.rt());
                    let res = self.builder.ins().bor_imm_s(s, i64::from(insn.uimm()));
                    self.store_gpr(insn.ra(), res);
                }
                false
            }
            Opcode::Oris => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let res = self
                    .builder
                    .ins()
                    .bor_imm_s(s, i64::from(insn.uimm()) << 16);
                self.store_gpr(insn.ra(), res);
                false
            }
            Opcode::Xori => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let res = self.builder.ins().bxor_imm_s(s, i64::from(insn.uimm()));
                self.store_gpr(insn.ra(), res);
                false
            }
            Opcode::Xoris => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let res = self
                    .builder
                    .ins()
                    .bxor_imm_s(s, i64::from(insn.uimm()) << 16);
                self.store_gpr(insn.ra(), res);
                false
            }
            Opcode::AndiDot => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let res = self.builder.ins().band_imm_s(s, i64::from(insn.uimm()));
                self.store_gpr(insn.ra(), res);
                self.update_cr0(res);
                false
            }
            Opcode::AndisDot => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let res = self
                    .builder
                    .ins()
                    .band_imm_s(s, i64::from(insn.uimm()) << 16);
                self.store_gpr(insn.ra(), res);
                self.update_cr0(res);
                false
            }
            Opcode::Add if !insn.oe() => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let b = self.load_gpr(insn.rb());
                let res = self.builder.ins().iadd(a, b);
                self.store_gpr(insn.rt(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Addc if !insn.oe() => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let b = self.load_gpr(insn.rb());
                let res = self.builder.ins().iadd(a, b);
                let a32 = self.builder.ins().ireduce(types::I32, a);
                let b32 = self.builder.ins().ireduce(types::I32, b);
                let (_, carry) = self.builder.ins().uadd_overflow(a32, b32);
                self.store_gpr(insn.rt(), res);
                self.set_xer_ca(carry);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Adde | Opcode::Addze | Opcode::Addme if !insn.oe() => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let b = match insn.opcode {
                    Opcode::Adde => self.load_gpr(insn.rb()),
                    Opcode::Addze => self.builder.ins().iconst(types::I64, 0),
                    _ => self.builder.ins().iconst(types::I64, -1),
                };
                let c = self.xer_ca_u64();
                let s64 = self.builder.ins().iadd(a, b);
                let res = self.builder.ins().iadd(s64, c);
                let a32 = self.builder.ins().ireduce(types::I32, a);
                let b32 = self.builder.ins().ireduce(types::I32, b);
                let c32 = self.builder.ins().ireduce(types::I32, c);
                let (s1, c1) = self.builder.ins().uadd_overflow(a32, b32);
                let (_, c2) = self.builder.ins().uadd_overflow(s1, c32);
                let carry = self.builder.ins().bor(c1, c2);
                self.store_gpr(insn.rt(), res);
                self.set_xer_ca(carry);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Subf if !insn.oe() => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let b = self.load_gpr(insn.rb());
                let res = self.builder.ins().isub(b, a);
                self.store_gpr(insn.rt(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Subfc if !insn.oe() => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let b = self.load_gpr(insn.rb());
                let res = self.builder.ins().isub(b, a);
                let a32 = self.builder.ins().ireduce(types::I32, a);
                let na32 = self.builder.ins().bnot(a32);
                let b32 = self.builder.ins().ireduce(types::I32, b);
                let one32 = self.builder.ins().iconst(types::I32, 1);
                let (s1, c1) = self.builder.ins().uadd_overflow(na32, b32);
                let (_, c2) = self.builder.ins().uadd_overflow(s1, one32);
                let carry = self.builder.ins().bor(c1, c2);
                self.store_gpr(insn.rt(), res);
                self.set_xer_ca(carry);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Subfe | Opcode::Subfze | Opcode::Subfme if !insn.oe() => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let na = self.builder.ins().bnot(a);
                let b = match insn.opcode {
                    Opcode::Subfe => self.load_gpr(insn.rb()),
                    Opcode::Subfze => self.builder.ins().iconst(types::I64, 0),
                    _ => self.builder.ins().iconst(types::I64, -1),
                };
                let c = self.xer_ca_u64();
                let s64 = self.builder.ins().iadd(na, b);
                let res = self.builder.ins().iadd(s64, c);
                let na32 = self.builder.ins().ireduce(types::I32, na);
                let b32 = self.builder.ins().ireduce(types::I32, b);
                let c32 = self.builder.ins().ireduce(types::I32, c);
                let (s1, c1) = self.builder.ins().uadd_overflow(na32, b32);
                let (_, c2) = self.builder.ins().uadd_overflow(s1, c32);
                let carry = self.builder.ins().bor(c1, c2);
                self.store_gpr(insn.rt(), res);
                self.set_xer_ca(carry);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Neg if !insn.oe() => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let res = self.builder.ins().ineg(a);
                self.store_gpr(insn.rt(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Mullw if !insn.oe() => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let b = self.load_gpr(insn.rb());
                let a32 = self.builder.ins().ireduce(types::I32, a);
                let b32 = self.builder.ins().ireduce(types::I32, b);
                let as64 = self.builder.ins().sextend(types::I64, a32);
                let bs64 = self.builder.ins().sextend(types::I64, b32);
                let res = self.builder.ins().imul(as64, bs64);
                self.store_gpr(insn.rt(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Mulhw => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let b = self.load_gpr(insn.rb());
                let a32 = self.builder.ins().ireduce(types::I32, a);
                let b32 = self.builder.ins().ireduce(types::I32, b);
                let as64 = self.builder.ins().sextend(types::I64, a32);
                let bs64 = self.builder.ins().sextend(types::I64, b32);
                let prod = self.builder.ins().imul(as64, bs64);
                let hi = self.builder.ins().ushr_imm_s(prod, 32);
                self.store_gpr(insn.rt(), hi);
                if insn.rc() {
                    self.update_cr0(hi);
                }
                false
            }
            Opcode::Mulhwu => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let b = self.load_gpr(insn.rb());
                let a32 = self.builder.ins().ireduce(types::I32, a);
                let b32 = self.builder.ins().ireduce(types::I32, b);
                let au64 = self.builder.ins().uextend(types::I64, a32);
                let bu64 = self.builder.ins().uextend(types::I64, b32);
                let prod = self.builder.ins().imul(au64, bu64);
                let hi = self.builder.ins().ushr_imm_s(prod, 32);
                self.store_gpr(insn.rt(), hi);
                if insn.rc() {
                    self.update_cr0(hi);
                }
                false
            }
            Opcode::Mulld if !insn.oe() => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let b = self.load_gpr(insn.rb());
                let res = self.builder.ins().imul(a, b);
                self.store_gpr(insn.rt(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Mulhd => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let b = self.load_gpr(insn.rb());
                let res = self.builder.ins().smulhi(a, b);
                self.store_gpr(insn.rt(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Mulhdu => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let b = self.load_gpr(insn.rb());
                let res = self.builder.ins().umulhi(a, b);
                self.store_gpr(insn.rt(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::And
            | Opcode::Andc
            | Opcode::Or
            | Opcode::Orc
            | Opcode::Xor
            | Opcode::Nand
            | Opcode::Nor
            | Opcode::Eqv => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let b = self.load_gpr(insn.rb());
                let res = match insn.opcode {
                    Opcode::And => self.builder.ins().band(s, b),
                    Opcode::Andc => self.builder.ins().band_not(s, b),
                    Opcode::Or => self.builder.ins().bor(s, b),
                    Opcode::Orc => self.builder.ins().bor_not(s, b),
                    Opcode::Xor => self.builder.ins().bxor(s, b),
                    Opcode::Nand => {
                        let t = self.builder.ins().band(s, b);
                        self.builder.ins().bnot(t)
                    }
                    Opcode::Nor => {
                        let t = self.builder.ins().bor(s, b);
                        self.builder.ins().bnot(t)
                    }
                    Opcode::Eqv => {
                        let t = self.builder.ins().bxor(s, b);
                        self.builder.ins().bnot(t)
                    }
                    _ => s,
                };
                self.store_gpr(insn.ra(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Extsb | Opcode::Extsh | Opcode::Extsw => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let res = match insn.opcode {
                    Opcode::Extsb => {
                        let v8 = self.builder.ins().ireduce(types::I8, s);
                        self.builder.ins().sextend(types::I64, v8)
                    }
                    Opcode::Extsh => {
                        let v16 = self.builder.ins().ireduce(types::I16, s);
                        self.builder.ins().sextend(types::I64, v16)
                    }
                    _ => {
                        let v32 = self.builder.ins().ireduce(types::I32, s);
                        self.builder.ins().sextend(types::I64, v32)
                    }
                };
                self.store_gpr(insn.ra(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Cntlzw => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let s32 = self.builder.ins().ireduce(types::I32, s);
                let clz = self.builder.ins().clz(s32);
                let res = self.builder.ins().uextend(types::I64, clz);
                self.store_gpr(insn.ra(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Cntlzd => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let res = self.builder.ins().clz(s);
                self.store_gpr(insn.ra(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Slw | Opcode::Srw => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let s32 = self.builder.ins().ireduce(types::I32, s);
                let b = self.load_gpr(insn.rb());
                let sh = self.builder.ins().band_imm_s(b, 0x3F);
                let sh32 = self.builder.ins().ireduce(types::I32, sh);
                let in_range = self
                    .builder
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThan, sh32, 32);
                let shifted = if insn.opcode == Opcode::Slw {
                    self.builder.ins().ishl(s32, sh32)
                } else {
                    self.builder.ins().ushr(s32, sh32)
                };
                let zero = self.builder.ins().iconst(types::I32, 0);
                let res32 = self.builder.ins().select(in_range, shifted, zero);
                let res = self.builder.ins().uextend(types::I64, res32);
                self.store_gpr(insn.ra(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Srad | Opcode::Sradi => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let sh = if insn.opcode == Opcode::Sradi {
                    (self.builder.ins()).iconst(types::I64, i64::from(insn.sh64()))
                } else {
                    let b = self.load_gpr(insn.rb());
                    self.builder.ins().band_imm_s(b, 0x7F)
                };
                // Shift amounts 64..127 fill with the sign: clamp the shift to 63.
                let last = self.builder.ins().iconst(types::I64, 63);
                let eff = self.builder.ins().umin(sh, last);
                let res = self.builder.ins().sshr(s, eff);
                // CA: negative source and some 1 bits shifted out.
                let back = self.builder.ins().ishl(res, eff);
                let lost = self.builder.ins().icmp(IntCC::NotEqual, back, s);
                let all = (self.builder.ins()).icmp_imm_s(IntCC::UnsignedGreaterThan, sh, 63);
                let lost = self.builder.ins().bor(lost, all);
                let neg = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, s, 0);
                let ca = self.builder.ins().band(neg, lost);
                self.set_xer_ca(ca);
                self.store_gpr(insn.ra(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Divw | Opcode::Divwu => {
                self.stats.native_insns += 1;
                let a = self.load_gpr(insn.ra());
                let b = self.load_gpr(insn.rb());
                let a = self.builder.ins().ireduce(types::I32, a);
                let b = self.builder.ins().ireduce(types::I32, b);
                // What x86 traps on gives zero.
                let mut bad = self.builder.ins().icmp_imm_s(IntCC::Equal, b, 0);
                if insn.opcode == Opcode::Divw {
                    let min = (self.builder.ins()).icmp_imm_s(IntCC::Equal, a, i64::from(i32::MIN));
                    let minus = self.builder.ins().icmp_imm_s(IntCC::Equal, b, -1);
                    let over = self.builder.ins().band(min, minus);
                    bad = self.builder.ins().bor(bad, over);
                }
                let one = self.builder.ins().iconst(types::I32, 1);
                let zero = self.builder.ins().iconst(types::I32, 0);
                let b = self.builder.ins().select(bad, one, b);
                let q = if insn.opcode == Opcode::Divw {
                    self.builder.ins().sdiv(a, b)
                } else {
                    self.builder.ins().udiv(a, b)
                };
                let q = self.builder.ins().select(bad, zero, q);
                let res = self.builder.ins().uextend(types::I64, q);
                self.store_gpr(insn.rt(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Mfmsr => {
                self.stats.native_insns += 1;
                let zero = self.builder.ins().iconst(types::I64, 0);
                self.store_gpr(insn.rt(), zero);
                false
            }
            Opcode::Crand
            | Opcode::Crandc
            | Opcode::Creqv
            | Opcode::Crnand
            | Opcode::Crnor
            | Opcode::Cror
            | Opcode::Crorc
            | Opcode::Crxor => {
                self.stats.native_insns += 1;
                let cr = self.load_cr();
                let at = |bit: u8| i64::from(31 - (bit & 31));
                let a = self.builder.ins().ushr_imm_s(cr, at(insn.ra()));
                let b = self.builder.ins().ushr_imm_s(cr, at(insn.rb()));
                let r = match insn.opcode {
                    Opcode::Crand => self.builder.ins().band(a, b),
                    Opcode::Crandc => self.builder.ins().band_not(a, b),
                    Opcode::Crxor => self.builder.ins().bxor(a, b),
                    Opcode::Cror => self.builder.ins().bor(a, b),
                    Opcode::Crorc => self.builder.ins().bor_not(a, b),
                    other => {
                        let r = match other {
                            Opcode::Creqv => self.builder.ins().bxor(a, b),
                            Opcode::Crnand => self.builder.ins().band(a, b),
                            _ => self.builder.ins().bor(a, b),
                        };
                        self.builder.ins().bnot(r)
                    }
                };
                let r = self.builder.ins().band_imm_s(r, 1);
                let r = self.builder.ins().ishl_imm_s(r, at(insn.rt()));
                let keep = !(1i32 << at(insn.rt()));
                let cr = self.builder.ins().band_imm_s(cr, i64::from(keep));
                let cr = self.builder.ins().bor(cr, r);
                self.store_cr(cr);
                false
            }
            // As Xenia: dcbz clears 32 bytes, dcbz128 the whole 128-byte cache line.
            Opcode::Dcbz | Opcode::Dcbz128 => {
                self.stats.native_insns += 1;
                let size: i64 = if insn.opcode == Opcode::Dcbz { 32 } else { 128 };
                let ea = self.ea_x(insn);
                let line = self.builder.ins().band_imm_s(ea, !(size - 1));
                let ptr = self.guest_ptr(line);
                let zero = self.const_i8x16([0; 16]);
                for i in 0..(size as i32 / 16) {
                    self.builder.ins().store(self.mf_guest, zero, ptr, i * 16);
                }
                false
            }
            Opcode::Sraw | Opcode::Srawi => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let s32 = self.builder.ins().ireduce(types::I32, s);
                let sh = if insn.opcode == Opcode::Srawi {
                    self.builder.ins().iconst(types::I64, i64::from(insn.rb()))
                } else {
                    let b = self.load_gpr(insn.rb());
                    self.builder.ins().band_imm_s(b, 0x3F)
                };
                // Shift amounts 32..63 fill with the sign: clamp the shift to 31.
                let sh32 = self.builder.ins().ireduce(types::I32, sh);
                let thirty_one = self.builder.ins().iconst(types::I32, 31);
                let eff = self.builder.ins().umin(sh32, thirty_one);
                let res32 = self.builder.ins().sshr(s32, eff);
                let res = self.builder.ins().sextend(types::I64, res32);
                // CA: negative source and some 1 bits shifted out.
                let one = self.builder.ins().iconst(types::I64, 1);
                let bit = self.builder.ins().ishl(one, sh);
                let mask = self.builder.ins().iadd_imm_s(bit, -1);
                let low = self.builder.ins().uextend(types::I64, s32);
                let lost = self.builder.ins().band(low, mask);
                let any_lost = self.builder.ins().icmp_imm_s(IntCC::NotEqual, lost, 0);
                let neg = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, s32, 0);
                let ca = self.builder.ins().band(neg, any_lost);
                self.set_xer_ca(ca);
                self.store_gpr(insn.ra(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Sld | Opcode::Srd => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let b = self.load_gpr(insn.rb());
                let sh = self.builder.ins().band_imm_s(b, 0x7F);
                let in_range = self
                    .builder
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThan, sh, 64);
                let shifted = if insn.opcode == Opcode::Sld {
                    self.builder.ins().ishl(s, sh)
                } else {
                    self.builder.ins().ushr(s, sh)
                };
                let zero = self.builder.ins().iconst(types::I64, 0);
                let res = self.builder.ins().select(in_range, shifted, zero);
                self.store_gpr(insn.ra(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Rlwimi => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let s32 = self.builder.ins().ireduce(types::I32, s);
                let rot32 = self.builder.ins().rotl_imm_s(s32, i64::from(insn.rb()));
                let rot64 = self.builder.ins().uextend(types::I64, rot32);
                let mask = ppc_mask32(insn.fc(), insn.me());
                let mask_v = self.builder.ins().iconst(types::I64, mask as i64);
                let nmask_v = self.builder.ins().iconst(types::I64, (!mask) as i64);
                let old = self.load_gpr(insn.ra());
                let p1 = self.builder.ins().band(rot64, mask_v);
                let p2 = self.builder.ins().band(old, nmask_v);
                let res = self.builder.ins().bor(p1, p2);
                self.store_gpr(insn.ra(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Rlwinm | Opcode::Rlwnm => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let s32 = self.builder.ins().ireduce(types::I32, s);
                let rot32 = if insn.opcode == Opcode::Rlwinm {
                    self.builder.ins().rotl_imm_s(s32, i64::from(insn.rb()))
                } else {
                    let b = self.load_gpr(insn.rb());
                    let sh = self.builder.ins().ireduce(types::I32, b);
                    self.builder.ins().rotl(s32, sh)
                };
                let rot64 = self.builder.ins().uextend(types::I64, rot32);
                let mask = ppc_mask32(insn.fc(), insn.me());
                let mask_v = self.builder.ins().iconst(types::I64, mask as i64);
                let res = self.builder.ins().band(rot64, mask_v);
                self.store_gpr(insn.ra(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Rldicl | Opcode::Rldcl => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let rot = if insn.opcode == Opcode::Rldicl {
                    self.builder.ins().rotl_imm_s(s, i64::from(insn.sh64()))
                } else {
                    let b = self.load_gpr(insn.rb());
                    self.builder.ins().rotl(s, b)
                };
                let mask = ppc_mask64(insn.mb64(), 63);
                let mask_v = self.builder.ins().iconst(types::I64, mask as i64);
                let res = self.builder.ins().band(rot, mask_v);
                self.store_gpr(insn.ra(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Rldicr | Opcode::Rldcr => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let rot = if insn.opcode == Opcode::Rldicr {
                    self.builder.ins().rotl_imm_s(s, i64::from(insn.sh64()))
                } else {
                    let b = self.load_gpr(insn.rb());
                    self.builder.ins().rotl(s, b)
                };
                let mask = ppc_mask64(0, insn.mb64());
                let mask_v = self.builder.ins().iconst(types::I64, mask as i64);
                let res = self.builder.ins().band(rot, mask_v);
                self.store_gpr(insn.ra(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }
            Opcode::Rldic | Opcode::Rldimi => {
                self.stats.native_insns += 1;
                let s = self.load_gpr(insn.rt());
                let sh = insn.sh64();
                let rot = self.builder.ins().rotl_imm_s(s, i64::from(sh));
                let mask = ppc_mask64(insn.mb64(), 63u8.saturating_sub(sh));
                let mask_v = self.builder.ins().iconst(types::I64, mask as i64);
                let masked = self.builder.ins().band(rot, mask_v);
                let res = if insn.opcode == Opcode::Rldimi {
                    let old = self.load_gpr(insn.ra());
                    let nmask_v = self.builder.ins().iconst(types::I64, (!mask) as i64);
                    let kept = self.builder.ins().band(old, nmask_v);
                    self.builder.ins().bor(masked, kept)
                } else {
                    masked
                };
                self.store_gpr(insn.ra(), res);
                if insn.rc() {
                    self.update_cr0(res);
                }
                false
            }

            // =========================================================================
            // CR & SPR
            // =========================================================================
            Opcode::Mfcr => {
                self.stats.native_insns += 1;
                let cr = self.load_cr();
                let cr64 = self.builder.ins().uextend(types::I64, cr);
                self.store_gpr(insn.rt(), cr64);
                false
            }
            Opcode::Mfspr => {
                self.stats.native_insns += 1;
                let val = match insn.spr() {
                    1 => {
                        let x = self.load_xer();
                        self.builder.ins().uextend(types::I64, x)
                    }
                    8 => self.builder.ins().load(
                        types::I64,
                        self.mf_trusted,
                        self.ctx,
                        ctx_offset::LR,
                    ),
                    9 => self.builder.ins().load(
                        types::I64,
                        self.mf_trusted,
                        self.ctx,
                        ctx_offset::CTR,
                    ),
                    268 | 269 => {
                        let fref = self
                            .module
                            .declare_func_in_func(self.helpers.timebase, self.builder.func);
                        let call = self.builder.ins().call(fref, &[self.ctx]);
                        let tb = self.builder.inst_results(call)[0];
                        if insn.spr() == 269 {
                            self.builder.ins().ushr_imm_s(tb, 32)
                        } else {
                            tb
                        }
                    }
                    _ => self.builder.ins().iconst(types::I64, 0),
                };
                self.store_gpr(insn.rt(), val);
                false
            }
            Opcode::Mtspr => {
                self.stats.native_insns += 1;
                let val = self.load_gpr(insn.rt());
                match insn.spr() {
                    1 => {
                        let v32 = self.builder.ins().ireduce(types::I32, val);
                        self.store_xer(v32);
                    }
                    8 => {
                        self.builder
                            .ins()
                            .store(self.mf_trusted, val, self.ctx, ctx_offset::LR);
                    }
                    9 => {
                        self.builder
                            .ins()
                            .store(self.mf_trusted, val, self.ctx, ctx_offset::CTR);
                    }
                    _ => {}
                }
                false
            }
            Opcode::Mftb => {
                self.stats.native_insns += 1;
                let fref = self
                    .module
                    .declare_func_in_func(self.helpers.timebase, self.builder.func);
                let call = self.builder.ins().call(fref, &[self.ctx]);
                let tb = self.builder.inst_results(call)[0];
                let val = if insn.spr() == 269 {
                    self.builder.ins().ushr_imm_s(tb, 32)
                } else {
                    tb
                };
                self.store_gpr(insn.rt(), val);
                false
            }
            // A full `sync` also keeps a later load behind an earlier store, which x86 does not.
            Opcode::Sync if insn.raw & 0x0060_0000 == 0 => {
                self.stats.native_insns += 1;
                self.builder.ins().fence();
                false
            }
            // `lwsync` and the like: x86 keeps this order by itself, but Cranelift must not
            // reuse a value read before the barrier.
            Opcode::Isync | Opcode::Sync | Opcode::Eieio => {
                self.stats.native_insns += 1;
                self.builder.ins().sequence_point();
                false
            }
            Opcode::Mtmsr
            | Opcode::Mtmsrd
            // Traps: the interpreter fallback already discarded their outcome.
            | Opcode::Twi
            | Opcode::Tdi
            | Opcode::Tw
            | Opcode::Td
            | Opcode::Dcbf
            | Opcode::Dcbst
            | Opcode::Dcbt
            | Opcode::Dcbtst
            | Opcode::Dcbi
            | Opcode::Icbi => {
                self.stats.native_insns += 1;
                false
            }

            // =========================================================================
            // Big-endian integer loads & stores (Step 4.2)
            // =========================================================================
            Opcode::Lbz | Opcode::Lbzu | Opcode::Lbzx | Opcode::Lbzux => {
                self.stats.native_insns += 1;
                let ea = if matches!(insn.opcode, Opcode::Lbz | Opcode::Lbzu) {
                    self.ea_d(insn)
                } else {
                    self.ea_x(insn)
                };
                let ptr = self.guest_ptr(ea);
                let v8 = self.builder.ins().load(types::I8, self.mf_guest, ptr, 0);
                let v64 = self.builder.ins().uextend(types::I64, v8);
                self.store_gpr(insn.rt(), v64);
                if matches!(insn.opcode, Opcode::Lbzu | Opcode::Lbzux) {
                    let ea32 = self.builder.ins().ireduce(types::I32, ea);
                    let ea_z = self.builder.ins().uextend(types::I64, ea32);
                    self.store_gpr(insn.ra(), ea_z);
                }
                false
            }
            Opcode::Lhz | Opcode::Lhzu | Opcode::Lhzx | Opcode::Lhzux => {
                self.stats.native_insns += 1;
                let ea = if matches!(insn.opcode, Opcode::Lhz | Opcode::Lhzu) {
                    self.ea_d(insn)
                } else {
                    self.ea_x(insn)
                };
                let ptr = self.guest_ptr(ea);
                let raw = self.builder.ins().load(types::I16, self.mf_guest, ptr, 0);
                let v16 = self.builder.ins().bswap(raw);
                let v64 = self.builder.ins().uextend(types::I64, v16);
                self.store_gpr(insn.rt(), v64);
                if matches!(insn.opcode, Opcode::Lhzu | Opcode::Lhzux) {
                    let ea32 = self.builder.ins().ireduce(types::I32, ea);
                    let ea_z = self.builder.ins().uextend(types::I64, ea32);
                    self.store_gpr(insn.ra(), ea_z);
                }
                false
            }
            Opcode::Lha | Opcode::Lhau | Opcode::Lhax | Opcode::Lhaux => {
                self.stats.native_insns += 1;
                let ea = if matches!(insn.opcode, Opcode::Lha | Opcode::Lhau) {
                    self.ea_d(insn)
                } else {
                    self.ea_x(insn)
                };
                let ptr = self.guest_ptr(ea);
                let raw = self.builder.ins().load(types::I16, self.mf_guest, ptr, 0);
                let v16 = self.builder.ins().bswap(raw);
                let v64 = self.builder.ins().sextend(types::I64, v16);
                self.store_gpr(insn.rt(), v64);
                if matches!(insn.opcode, Opcode::Lhau | Opcode::Lhaux) {
                    let ea32 = self.builder.ins().ireduce(types::I32, ea);
                    let ea_z = self.builder.ins().uextend(types::I64, ea32);
                    self.store_gpr(insn.ra(), ea_z);
                }
                false
            }
            Opcode::Lwz | Opcode::Lwzu | Opcode::Lwzx | Opcode::Lwzux | Opcode::Lwbrx => {
                self.stats.native_insns += 1;
                let ea = if matches!(insn.opcode, Opcode::Lwz | Opcode::Lwzu) {
                    self.ea_d(insn)
                } else {
                    self.ea_x(insn)
                };
                // Guest stacks live in `0x7000_0000..0x7EF0_0000`, never in MMIO (`0x7FC8_0000+`).
                let v32 = if matches!(insn.opcode, Opcode::Lwz | Opcode::Lwzu) && insn.ra() == 1 {
                    let ptr = self.guest_ptr(ea);
                    let raw = self.builder.ins().load(types::I32, self.mf_guest, ptr, 0);
                    self.builder.ins().bswap(raw)
                } else {
                    self.load_guest_be32_mmio(ea, insn.opcode == Opcode::Lwbrx)
                };
                let v64 = self.builder.ins().uextend(types::I64, v32);
                self.store_gpr(insn.rt(), v64);
                if matches!(insn.opcode, Opcode::Lwzu | Opcode::Lwzux) {
                    let ea32 = self.builder.ins().ireduce(types::I32, ea);
                    let ea_z = self.builder.ins().uextend(types::I64, ea32);
                    self.store_gpr(insn.ra(), ea_z);
                }
                false
            }
            Opcode::Lwa | Opcode::Lwax | Opcode::Lwaux => {
                self.stats.native_insns += 1;
                let ea = if insn.opcode == Opcode::Lwa {
                    self.ea_ds(insn)
                } else {
                    self.ea_x(insn)
                };
                let ptr = self.guest_ptr(ea);
                let raw = self.builder.ins().load(types::I32, self.mf_guest, ptr, 0);
                let v32 = self.builder.ins().bswap(raw);
                let v64 = self.builder.ins().sextend(types::I64, v32);
                self.store_gpr(insn.rt(), v64);
                if insn.opcode == Opcode::Lwaux {
                    let ea32 = self.builder.ins().ireduce(types::I32, ea);
                    let ea_z = self.builder.ins().uextend(types::I64, ea32);
                    self.store_gpr(insn.ra(), ea_z);
                }
                false
            }
            Opcode::Ld | Opcode::Ldu | Opcode::Ldx | Opcode::Ldux | Opcode::Ldbrx => {
                self.stats.native_insns += 1;
                let ea = if matches!(insn.opcode, Opcode::Ld | Opcode::Ldu) {
                    self.ea_ds(insn)
                } else {
                    self.ea_x(insn)
                };
                let ptr = self.guest_ptr(ea);
                let raw = self.builder.ins().load(types::I64, self.mf_guest, ptr, 0);
                let v64 = if insn.opcode == Opcode::Ldbrx {
                    raw
                } else {
                    self.builder.ins().bswap(raw)
                };
                self.store_gpr(insn.rt(), v64);
                if matches!(insn.opcode, Opcode::Ldu | Opcode::Ldux) {
                    let ea32 = self.builder.ins().ireduce(types::I32, ea);
                    let ea_z = self.builder.ins().uextend(types::I64, ea32);
                    self.store_gpr(insn.ra(), ea_z);
                }
                false
            }
            Opcode::Lhbrx => {
                self.stats.native_insns += 1;
                let ea = self.ea_x(insn);
                let ptr = self.guest_ptr(ea);
                let v16 = self.builder.ins().load(types::I16, self.mf_guest, ptr, 0);
                let v64 = self.builder.ins().uextend(types::I64, v16);
                self.store_gpr(insn.rt(), v64);
                false
            }
            Opcode::Stb | Opcode::Stbu | Opcode::Stbx | Opcode::Stbux => {
                self.stats.native_insns += 1;
                let ea = if matches!(insn.opcode, Opcode::Stb | Opcode::Stbu) {
                    self.ea_d(insn)
                } else {
                    self.ea_x(insn)
                };
                let ptr = self.guest_ptr(ea);
                let v = self.load_gpr(insn.rt());
                let v8 = self.builder.ins().ireduce(types::I8, v);
                self.builder.ins().store(self.mf_guest, v8, ptr, 0);
                if matches!(insn.opcode, Opcode::Stbu | Opcode::Stbux) {
                    let ea32 = self.builder.ins().ireduce(types::I32, ea);
                    let ea_z = self.builder.ins().uextend(types::I64, ea32);
                    self.store_gpr(insn.ra(), ea_z);
                }
                false
            }
            Opcode::Sth | Opcode::Sthu | Opcode::Sthx | Opcode::Sthux | Opcode::Sthbrx => {
                self.stats.native_insns += 1;
                let ea = if matches!(insn.opcode, Opcode::Sth | Opcode::Sthu) {
                    self.ea_d(insn)
                } else {
                    self.ea_x(insn)
                };
                let ptr = self.guest_ptr(ea);
                let v = self.load_gpr(insn.rt());
                let v16 = self.builder.ins().ireduce(types::I16, v);
                let sv = if insn.opcode == Opcode::Sthbrx {
                    v16
                } else {
                    self.builder.ins().bswap(v16)
                };
                self.builder.ins().store(self.mf_guest, sv, ptr, 0);
                if matches!(insn.opcode, Opcode::Sthu | Opcode::Sthux) {
                    let ea32 = self.builder.ins().ireduce(types::I32, ea);
                    let ea_z = self.builder.ins().uextend(types::I64, ea32);
                    self.store_gpr(insn.ra(), ea_z);
                }
                false
            }
            Opcode::Stw | Opcode::Stwu | Opcode::Stwx | Opcode::Stwux | Opcode::Stwbrx => {
                self.stats.native_insns += 1;
                let ea = if matches!(insn.opcode, Opcode::Stw | Opcode::Stwu) {
                    self.ea_d(insn)
                } else {
                    self.ea_x(insn)
                };
                if matches!(insn.opcode, Opcode::Stw | Opcode::Stwu) && insn.ra() == 1 {
                    let v = self.load_gpr(insn.rt());
                    let v32 = self.builder.ins().ireduce(types::I32, v);
                    let sv = self.builder.ins().bswap(v32);
                    let ptr = self.guest_ptr(ea);
                    self.builder.ins().store(self.mf_guest, sv, ptr, 0);
                } else {
                    // Anchor `rt` with a side-effecting store in the dominating block when dirty so
                    // Cranelift's egraph elaborator cannot sink/clone a long pure chain into both
                    // `mmio_blk` and `ram_blk`.
                    self.flush_gpr(insn.rt());
                    let v = self.load_gpr(insn.rt());
                    let v32 = self.builder.ins().ireduce(types::I32, v);
                    self.store_guest_be32_mmio(ea, v32, insn.opcode == Opcode::Stwbrx);
                }
                if matches!(insn.opcode, Opcode::Stwu | Opcode::Stwux) {
                    let ea32 = self.builder.ins().ireduce(types::I32, ea);
                    let ea_z = self.builder.ins().uextend(types::I64, ea32);
                    self.store_gpr(insn.ra(), ea_z);
                }
                false
            }
            Opcode::Std | Opcode::Stdu | Opcode::Stdx | Opcode::Stdux | Opcode::Stdbrx => {
                self.stats.native_insns += 1;
                let ea = if matches!(insn.opcode, Opcode::Std | Opcode::Stdu) {
                    self.ea_ds(insn)
                } else {
                    self.ea_x(insn)
                };
                let ptr = self.guest_ptr(ea);
                let v = self.load_gpr(insn.rt());
                let sv = if insn.opcode == Opcode::Stdbrx {
                    v
                } else {
                    self.builder.ins().bswap(v)
                };
                self.builder.ins().store(self.mf_guest, sv, ptr, 0);
                if matches!(insn.opcode, Opcode::Stdu | Opcode::Stdux) {
                    let ea32 = self.builder.ins().ireduce(types::I32, ea);
                    let ea_z = self.builder.ins().uextend(types::I64, ea32);
                    self.store_gpr(insn.ra(), ea_z);
                }
                false
            }

            // =========================================================================
            // Floating-point loads, stores & arithmetic (Step 4.3)
            // =========================================================================
            Opcode::Lfs | Opcode::Lfsu | Opcode::Lfsx | Opcode::Lfsux => {
                self.stats.native_insns += 1;
                let ea = if matches!(insn.opcode, Opcode::Lfs | Opcode::Lfsu) {
                    self.ea_d(insn)
                } else {
                    self.ea_x(insn)
                };
                let ptr = self.guest_ptr(ea);
                let raw = self.builder.ins().load(types::I32, self.mf_guest, ptr, 0);
                let sw = self.builder.ins().bswap(raw);
                let f32v = self.builder.ins().bitcast(types::F32, self.mf_guest, sw);
                let f64v = self.builder.ins().fpromote(types::F64, f32v);
                self.store_fpr(insn.rt(), f64v);
                if matches!(insn.opcode, Opcode::Lfsu | Opcode::Lfsux) {
                    let ea32 = self.builder.ins().ireduce(types::I32, ea);
                    let ea_z = self.builder.ins().uextend(types::I64, ea32);
                    self.store_gpr(insn.ra(), ea_z);
                }
                false
            }
            Opcode::Lfd | Opcode::Lfdu | Opcode::Lfdx | Opcode::Lfdux => {
                self.stats.native_insns += 1;
                let ea = if matches!(insn.opcode, Opcode::Lfd | Opcode::Lfdu) {
                    self.ea_d(insn)
                } else {
                    self.ea_x(insn)
                };
                let ptr = self.guest_ptr(ea);
                let raw = self.builder.ins().load(types::I64, self.mf_guest, ptr, 0);
                let sw = self.builder.ins().bswap(raw);
                let f64v = self.builder.ins().bitcast(types::F64, self.mf_guest, sw);
                self.store_fpr(insn.rt(), f64v);
                if matches!(insn.opcode, Opcode::Lfdu | Opcode::Lfdux) {
                    let ea32 = self.builder.ins().ireduce(types::I32, ea);
                    let ea_z = self.builder.ins().uextend(types::I64, ea32);
                    self.store_gpr(insn.ra(), ea_z);
                }
                false
            }
            Opcode::Stfs | Opcode::Stfsu | Opcode::Stfsx | Opcode::Stfsux => {
                self.stats.native_insns += 1;
                let ea = if matches!(insn.opcode, Opcode::Stfs | Opcode::Stfsu) {
                    self.ea_d(insn)
                } else {
                    self.ea_x(insn)
                };
                let ptr = self.guest_ptr(ea);
                let f64v = self.load_fpr(insn.rt());
                let f32v = self.builder.ins().fdemote(types::F32, f64v);
                let i32v = self.builder.ins().bitcast(types::I32, self.mf_guest, f32v);
                let sw = self.builder.ins().bswap(i32v);
                self.builder.ins().store(self.mf_guest, sw, ptr, 0);
                if matches!(insn.opcode, Opcode::Stfsu | Opcode::Stfsux) {
                    let ea32 = self.builder.ins().ireduce(types::I32, ea);
                    let ea_z = self.builder.ins().uextend(types::I64, ea32);
                    self.store_gpr(insn.ra(), ea_z);
                }
                false
            }
            Opcode::Stfd | Opcode::Stfdu | Opcode::Stfdx | Opcode::Stfdux => {
                self.stats.native_insns += 1;
                let ea = if matches!(insn.opcode, Opcode::Stfd | Opcode::Stfdu) {
                    self.ea_d(insn)
                } else {
                    self.ea_x(insn)
                };
                let ptr = self.guest_ptr(ea);
                let f64v = self.load_fpr(insn.rt());
                let i64v = self.builder.ins().bitcast(types::I64, self.mf_guest, f64v);
                let sw = self.builder.ins().bswap(i64v);
                self.builder.ins().store(self.mf_guest, sw, ptr, 0);
                if matches!(insn.opcode, Opcode::Stfdu | Opcode::Stfdux) {
                    let ea32 = self.builder.ins().ireduce(types::I32, ea);
                    let ea_z = self.builder.ins().uextend(types::I64, ea32);
                    self.store_gpr(insn.ra(), ea_z);
                }
                false
            }
            Opcode::Stfiwx => {
                self.stats.native_insns += 1;
                let ea = self.ea_x(insn);
                let ptr = self.guest_ptr(ea);
                let f64v = self.load_fpr(insn.rt());
                let i64v = self.builder.ins().bitcast(types::I64, self.mf_guest, f64v);
                let low32 = self.builder.ins().ireduce(types::I32, i64v);
                let sw = self.builder.ins().bswap(low32);
                self.builder.ins().store(self.mf_guest, sw, ptr, 0);
                false
            }
            Opcode::Fadds
            | Opcode::Fadd
            | Opcode::Fsubs
            | Opcode::Fsub
            | Opcode::Fdivs
            | Opcode::Fdiv => {
                self.stats.native_insns += 1;
                let a = self.load_fpr(insn.ra());
                let b = self.load_fpr(insn.rb());
                let r = match insn.opcode {
                    Opcode::Fadds | Opcode::Fadd => self.builder.ins().fadd(a, b),
                    Opcode::Fsubs | Opcode::Fsub => self.builder.ins().fsub(a, b),
                    _ => self.builder.ins().fdiv(a, b),
                };
                let out = if matches!(insn.opcode, Opcode::Fadds | Opcode::Fsubs | Opcode::Fdivs) {
                    let f32v = self.builder.ins().fdemote(types::F32, r);
                    self.builder.ins().fpromote(types::F64, f32v)
                } else {
                    r
                };
                self.store_fpr(insn.rt(), out);
                false
            }
            Opcode::Fmuls | Opcode::Fmul => {
                self.stats.native_insns += 1;
                let a = self.load_fpr(insn.ra());
                let c = self.load_fpr(insn.fc());
                let r = self.builder.ins().fmul(a, c);
                let out = if insn.opcode == Opcode::Fmuls {
                    let f32v = self.builder.ins().fdemote(types::F32, r);
                    self.builder.ins().fpromote(types::F64, f32v)
                } else {
                    r
                };
                self.store_fpr(insn.rt(), out);
                false
            }
            Opcode::Fsqrts | Opcode::Fsqrt => {
                self.stats.native_insns += 1;
                let b = self.load_fpr(insn.rb());
                let r = self.builder.ins().sqrt(b);
                let out = if insn.opcode == Opcode::Fsqrts {
                    let f32v = self.builder.ins().fdemote(types::F32, r);
                    self.builder.ins().fpromote(types::F64, f32v)
                } else {
                    r
                };
                self.store_fpr(insn.rt(), out);
                false
            }
            Opcode::Fmadds
            | Opcode::Fmadd
            | Opcode::Fmsubs
            | Opcode::Fmsub
            | Opcode::Fnmadds
            | Opcode::Fnmadd
            | Opcode::Fnmsubs
            | Opcode::Fnmsub => {
                self.stats.native_insns += 1;
                let a = self.load_fpr(insn.ra());
                let b = self.load_fpr(insn.rb());
                let c = self.load_fpr(insn.fc());
                let prod = self.builder.ins().fmul(a, c);
                let acc = match insn.opcode {
                    Opcode::Fmadds | Opcode::Fmadd | Opcode::Fnmadds | Opcode::Fnmadd => {
                        self.builder.ins().fadd(prod, b)
                    }
                    _ => self.builder.ins().fsub(prod, b),
                };
                let signed = match insn.opcode {
                    Opcode::Fnmadds | Opcode::Fnmadd | Opcode::Fnmsubs | Opcode::Fnmsub => {
                        self.builder.ins().fneg(acc)
                    }
                    _ => acc,
                };
                let out = if matches!(
                    insn.opcode,
                    Opcode::Fmadds | Opcode::Fmsubs | Opcode::Fnmadds | Opcode::Fnmsubs
                ) {
                    let f32v = self.builder.ins().fdemote(types::F32, signed);
                    self.builder.ins().fpromote(types::F64, f32v)
                } else {
                    signed
                };
                self.store_fpr(insn.rt(), out);
                false
            }
            Opcode::Fsel => {
                self.stats.native_insns += 1;
                let a = self.load_fpr(insn.ra());
                let b = self.load_fpr(insn.rb());
                let c = self.load_fpr(insn.fc());
                let zero = self.builder.ins().f64const(0.0);
                let ge = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::GreaterThanOrEqual, a, zero);
                let out = self.builder.ins().select(ge, c, b);
                self.store_fpr(insn.rt(), out);
                false
            }
            Opcode::Frsp => {
                self.stats.native_insns += 1;
                let b = self.load_fpr(insn.rb());
                let f32v = self.builder.ins().fdemote(types::F32, b);
                let f64v = self.builder.ins().fpromote(types::F64, f32v);
                self.store_fpr(insn.rt(), f64v);
                false
            }
            Opcode::Fneg => {
                self.stats.native_insns += 1;
                let b = self.load_fpr(insn.rb());
                let r = self.builder.ins().fneg(b);
                self.store_fpr(insn.rt(), r);
                false
            }
            Opcode::Fabs => {
                self.stats.native_insns += 1;
                let b = self.load_fpr(insn.rb());
                let r = self.builder.ins().fabs(b);
                self.store_fpr(insn.rt(), r);
                false
            }
            Opcode::Fnabs => {
                self.stats.native_insns += 1;
                let b = self.load_fpr(insn.rb());
                let a = self.builder.ins().fabs(b);
                let r = self.builder.ins().fneg(a);
                self.store_fpr(insn.rt(), r);
                false
            }
            Opcode::Fmr => {
                self.stats.native_insns += 1;
                let b = self.load_fpr(insn.rb());
                self.store_fpr(insn.rt(), b);
                false
            }
            Opcode::Fcmpu | Opcode::Fcmpo => {
                self.stats.native_insns += 1;
                let a = self.load_fpr(insn.ra());
                let b = self.load_fpr(insn.rb());
                let lt = self.builder.ins().fcmp(FloatCC::LessThan, a, b);
                let gt = self.builder.ins().fcmp(FloatCC::GreaterThan, a, b);
                let eq = self.builder.ins().fcmp(FloatCC::Equal, a, b);
                let un = self.builder.ins().fcmp(FloatCC::Unordered, a, b);
                let lt32 = self.builder.ins().uextend(types::I32, lt);
                let gt32 = self.builder.ins().uextend(types::I32, gt);
                let eq32 = self.builder.ins().uextend(types::I32, eq);
                let un32 = self.builder.ins().uextend(types::I32, un);
                let b3 = self.builder.ins().ishl_imm_s(lt32, 3);
                let b2 = self.builder.ins().ishl_imm_s(gt32, 2);
                let b1 = self.builder.ins().ishl_imm_s(eq32, 1);
                let t0 = self.builder.ins().bor(b3, b2);
                let t1 = self.builder.ins().bor(b1, un32);
                let bits = self.builder.ins().bor(t0, t1);
                self.set_cr_field_bits(insn.crfd(), bits);
                false
            }
            Opcode::Fcfid => {
                self.stats.native_insns += 1;
                let b = self.load_fpr(insn.rb());
                let bi = self.builder.ins().bitcast(types::I64, self.mf_guest, b);
                let f = self.builder.ins().fcvt_from_sint(types::F64, bi);
                self.store_fpr(insn.rt(), f);
                false
            }
            Opcode::Fctiw | Opcode::Fctiwz | Opcode::Fctid | Opcode::Fctidz => {
                self.stats.native_insns += 1;
                let b = self.load_fpr(insn.rb());
                // shortcut: the non-z forms round to nearest even, ignoring FPSCR[RN] (as the interpreter does).
                let r = if matches!(insn.opcode, Opcode::Fctiwz | Opcode::Fctidz) {
                    self.builder.ins().trunc(b)
                } else {
                    self.builder.ins().nearest(b)
                };
                let nan = self.builder.ins().fcmp(FloatCC::Unordered, b, b);
                let bits = if matches!(insn.opcode, Opcode::Fctiw | Opcode::Fctiwz) {
                    let iv = self.builder.ins().fcvt_to_sint_sat(types::I32, r);
                    let min = self.builder.ins().iconst(types::I32, i64::from(i32::MIN));
                    let iv = self.builder.ins().select(nan, min, iv);
                    self.builder.ins().uextend(types::I64, iv)
                } else {
                    let iv = self.builder.ins().fcvt_to_sint_sat(types::I64, r);
                    let min = self.builder.ins().iconst(types::I64, i64::MIN);
                    self.builder.ins().select(nan, min, iv)
                };
                let f = self.builder.ins().bitcast(types::F64, self.mf_guest, bits);
                self.store_fpr(insn.rt(), f);
                false
            }

            // =========================================================================
            // Hot VMX128 native paths (Step 4.3 + full 128-bit SIMD)
            // =========================================================================
            Opcode::Lvx | Opcode::Lvxl | Opcode::Lvx128 | Opcode::Lvxl128 => {
                self.stats.native_insns += 1;
                let ea = self.ea_x(insn);
                let aligned = self.builder.ins().band_imm_s(ea, !0xFi64);
                let ptr = self.guest_ptr(aligned);
                let dst = if insn.opcode.is_vmx128() {
                    insn.vd128()
                } else {
                    insn.rt()
                };
                let raw = self.builder.ins().load(types::I8X16, self.mf_guest, ptr, 0);
                // Byte-swap each 32-bit word: guest BE byte k sits at SIMD byte k ^ 3.
                let v = self.shuffle_bytes(raw, raw, |m| m ^ 3);
                self.store_vr_vec(dst, v);
                false
            }
            Opcode::Stvx | Opcode::Stvxl | Opcode::Stvx128 | Opcode::Stvxl128 => {
                self.stats.native_insns += 1;
                let ea = self.ea_x(insn);
                let aligned = self.builder.ins().band_imm_s(ea, !0xFi64);
                let ptr = self.guest_ptr(aligned);
                let src = if insn.opcode.is_vmx128() {
                    insn.vd128()
                } else {
                    insn.rt()
                };
                let v = self.load_vr_vec(src, types::I8X16);
                let raw = self.shuffle_bytes(v, v, |m| m ^ 3);
                self.builder.ins().store(self.mf_guest, raw, ptr, 0);
                false
            }
            Opcode::Vaddfp
            | Opcode::Vaddfp128
            | Opcode::Vsubfp
            | Opcode::Vsubfp128
            | Opcode::Vmulfp128 => {
                self.stats.native_insns += 1;
                let (d, a, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.va128(), insn.vb128())
                } else {
                    (insn.rt(), insn.ra(), insn.rb())
                };
                // One SIMD op for the four lanes: the same IEEE result per lane as scalar code.
                let va = self.load_vr_vec(a, types::F32X4);
                let vb = self.load_vr_vec(b, types::F32X4);
                let out = match insn.opcode {
                    Opcode::Vaddfp | Opcode::Vaddfp128 => self.builder.ins().fadd(va, vb),
                    Opcode::Vsubfp | Opcode::Vsubfp128 => self.builder.ins().fsub(va, vb),
                    _ => self.builder.ins().fmul(va, vb),
                };
                self.store_vr_vec(d, out);
                false
            }
            Opcode::Vmaddfp128 | Opcode::Vmaddcfp128 | Opcode::Vnmsubfp128 => {
                self.stats.native_insns += 1;
                let d = insn.vd128();
                let va = self.load_vr_vec(insn.va128(), types::F32X4);
                let vb = self.load_vr_vec(insn.vb128(), types::F32X4);
                let vd = self.load_vr_vec(d, types::F32X4);
                // Multiply, then add: two roundings, as the interpreter does.
                let out = match insn.opcode {
                    Opcode::Vmaddfp128 => {
                        let p = self.builder.ins().fmul(va, vb);
                        self.builder.ins().fadd(p, vd)
                    }
                    Opcode::Vmaddcfp128 => {
                        let p = self.builder.ins().fmul(va, vd);
                        self.builder.ins().fadd(p, vb)
                    }
                    _ => {
                        let p = self.builder.ins().fmul(va, vb);
                        let diff = self.builder.ins().fsub(p, vd);
                        self.builder.ins().fneg(diff)
                    }
                };
                self.store_vr_vec(d, out);
                false
            }
            Opcode::Vmsum3fp128 | Opcode::Vmsum4fp128 => {
                self.stats.native_insns += 1;
                let va = self.load_vr_vec(insn.va128(), types::F32X4);
                let vb = self.load_vr_vec(insn.vb128(), types::F32X4);
                let p = self.builder.ins().fmul(va, vb);
                // Keep exact left-to-right IEEE accumulation order matching the interpreter.
                let p0 = self.builder.ins().extractlane(p, 0);
                let p1 = self.builder.ins().extractlane(p, 1);
                let p2 = self.builder.ins().extractlane(p, 2);
                let s01 = self.builder.ins().fadd(p0, p1);
                let mut sum = self.builder.ins().fadd(s01, p2);
                if insn.opcode == Opcode::Vmsum4fp128 {
                    let p3 = self.builder.ins().extractlane(p, 3);
                    sum = self.builder.ins().fadd(sum, p3);
                }
                let out = self.builder.ins().splat(types::F32X4, sum);
                self.store_vr_vec(insn.vd128(), out);
                false
            }
            Opcode::Vand
            | Opcode::Vand128
            | Opcode::Vandc
            | Opcode::Vandc128
            | Opcode::Vor
            | Opcode::Vor128
            | Opcode::Vxor
            | Opcode::Vxor128
            | Opcode::Vnor
            | Opcode::Vnor128 => {
                self.stats.native_insns += 1;
                let (d, a, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.va128(), insn.vb128())
                } else {
                    (insn.rt(), insn.ra(), insn.rb())
                };
                let va = self.load_vr_vec(a, types::I32X4);
                let vb = self.load_vr_vec(b, types::I32X4);
                let r = match insn.opcode {
                    Opcode::Vand | Opcode::Vand128 => self.builder.ins().band(va, vb),
                    Opcode::Vandc | Opcode::Vandc128 => self.builder.ins().band_not(va, vb),
                    Opcode::Vor | Opcode::Vor128 => self.builder.ins().bor(va, vb),
                    Opcode::Vxor | Opcode::Vxor128 => self.builder.ins().bxor(va, vb),
                    _ => {
                        let t = self.builder.ins().bor(va, vb);
                        self.builder.ins().bnot(t)
                    }
                };
                self.store_vr_vec(d, r);
                false
            }
            Opcode::Vspltw | Opcode::Vspltw128 => {
                self.stats.native_insns += 1;
                let (d, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.vb128())
                } else {
                    (insn.rt(), insn.rb())
                };
                let lane = usize::from(insn.ra() & 3);
                let src = self.load_vr_vec(b, types::I8X16);
                let v = self.shuffle_bytes(src, src, |m| 4 * lane + m % 4);
                self.store_vr_vec(d, v);
                false
            }
            Opcode::Vspltisw | Opcode::Vspltisw128 => {
                self.stats.native_insns += 1;
                let d = if insn.opcode.is_vmx128() {
                    insn.vd128()
                } else {
                    insn.rt()
                };
                let imm = insn.simm5();
                let v = self.builder.ins().iconst(types::I32, i64::from(imm));
                let v = self.builder.ins().splat(types::I32X4, v);
                self.store_vr_vec(d, v);
                self.vr_splat[usize::from(d & 127)] = Some((4, imm as i8));
                false
            }
            Opcode::Vpermwi128 => {
                self.stats.native_insns += 1;
                let perm = usize::from(insn.vperm_imm());
                let src = self.load_vr_vec(insn.vb128(), types::I8X16);
                // Word `j` of the result is word `sel[j]`; words sit in SIMD bytes 4w..4w+3.
                let sel = [(perm >> 6) & 3, (perm >> 4) & 3, (perm >> 2) & 3, perm & 3];
                let v = self.shuffle_bytes(src, src, |m| 4 * sel[m / 4] + m % 4);
                self.store_vr_vec(insn.vd128(), v);
                false
            }
            Opcode::Vsldoi | Opcode::Vsldoi128 => {
                self.stats.native_insns += 1;
                let (d, a, b, sh) = if insn.opcode == Opcode::Vsldoi128 {
                    (
                        insn.vd128(),
                        insn.va128(),
                        insn.vb128(),
                        insn.vsldoi128_sh(),
                    )
                } else {
                    (insn.rt(), insn.ra(), insn.rb(), insn.fc() & 0xF)
                };
                // Big-endian byte k of the result is byte k + sh of a:b; big-endian byte k of a
                // register is SIMD byte k ^ 3.
                let va = self.load_vr_vec(a, types::I8X16);
                let vb = self.load_vr_vec(b, types::I8X16);
                let sh = usize::from(sh);
                let v = self.shuffle_bytes(va, vb, |m| {
                    let j = (m ^ 3) + sh;
                    if j < 16 { j ^ 3 } else { 16 + ((j - 16) ^ 3) }
                });
                self.store_vr_vec(d, v);
                false
            }
            Opcode::Vmrghw | Opcode::Vmrghw128 | Opcode::Vmrglw | Opcode::Vmrglw128 => {
                self.stats.native_insns += 1;
                let (d, a, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.va128(), insn.vb128())
                } else {
                    (insn.rt(), insn.ra(), insn.rb())
                };
                let base = if matches!(insn.opcode, Opcode::Vmrghw | Opcode::Vmrghw128) {
                    0
                } else {
                    2
                };
                // Words a[base], b[base], a[base + 1], b[base + 1]; b's bytes follow a's.
                let va = self.load_vr_vec(a, types::I8X16);
                let vb = self.load_vr_vec(b, types::I8X16);
                let src = [base, 4 + base, base + 1, 4 + base + 1];
                let v = self.shuffle_bytes(va, vb, |m| 4 * src[m / 4] + m % 4);
                self.store_vr_vec(d, v);
                false
            }
            Opcode::Lvlx | Opcode::Lvlxl | Opcode::Lvlx128 | Opcode::Lvlxl128 => {
                self.stats.native_insns += 1;
                let d = if insn.opcode.is_vmx128() {
                    insn.vd128()
                } else {
                    insn.rt()
                };
                // SIMD byte `m` is PPC big-endian byte `m ^ 3`, taking guest byte `(m ^ 3) + eb`
                // if `< 16`, else `0`. `swizzle` zeroes lanes with index >= 16.
                let ea = self.ea_x(insn);
                let aligned = self.builder.ins().band_imm_s(ea, !0xFi64);
                let ptr = self.guest_ptr(aligned);
                let raw = self.builder.ins().load(types::I8X16, self.mf_guest, ptr, 0);
                let eb = self.builder.ins().band_imm_s(ea, 0xF);
                let eb8 = self.builder.ins().ireduce(types::I8, eb);
                let eb_v = self.builder.ins().splat(types::I8X16, eb8);
                let base = self.const_i8x16([3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12]);
                let idx = self.builder.ins().iadd(base, eb_v);
                let v = self.builder.ins().swizzle(raw, idx);
                self.store_vr_vec(d, v);
                false
            }
            Opcode::Lvrx | Opcode::Lvrxl | Opcode::Lvrx128 | Opcode::Lvrxl128 => {
                self.stats.native_insns += 1;
                let d = if insn.opcode.is_vmx128() {
                    insn.vd128()
                } else {
                    insn.rt()
                };
                // The bytes of the block before `ea`, moved to the right end. An aligned `ea`
                // gives zero and reads nothing: the next page may not be mapped.
                let ea = self.ea_x(insn);
                let eb = self.builder.ins().band_imm_s(ea, 0xF);
                let load_blk = self.builder.create_block();
                let zero_blk = self.builder.create_block();
                let done = self.builder.create_block();
                self.builder.append_block_param(done, types::I8X16);
                self.builder.ins().brif(eb, load_blk, &[], zero_blk, &[]);

                self.builder.switch_to_block(load_blk);
                let aligned = self.builder.ins().band_imm_s(ea, !0xFi64);
                let ptr = self.guest_ptr(aligned);
                let raw = self.builder.ins().load(types::I8X16, self.mf_guest, ptr, 0);
                let eb8 = self.builder.ins().ireduce(types::I8, eb);
                let eb_v = self.builder.ins().splat(types::I8X16, eb8);
                // Wrapping `(m ^ 3) + eb - 16`: yields `0..eb` where `(m ^ 3) + eb >= 16`
                // and `240..255` (>= 16, zeroed by `swizzle`) otherwise.
                let rmask = self.const_i8x16([
                    243, 242, 241, 240, 247, 246, 245, 244, 251, 250, 249, 248, 255, 254, 253, 252,
                ]);
                let idx = self.builder.ins().iadd(rmask, eb_v);
                let v = self.builder.ins().swizzle(raw, idx);
                self.builder.ins().jump(done, &[BlockArg::Value(v)]);

                self.builder.switch_to_block(zero_blk);
                let zero = self.const_i8x16([0; 16]);
                self.builder.ins().jump(done, &[BlockArg::Value(zero)]);

                self.builder.switch_to_block(done);
                let res = self.builder.block_params(done)[0];
                self.store_vr_vec(d, res);
                false
            }
            Opcode::Stvewx | Opcode::Stvewx128 => {
                self.stats.native_insns += 1;
                let s = if insn.opcode.is_vmx128() {
                    insn.vd128()
                } else {
                    insn.rt()
                };
                // Flush `s` so the dynamic lane-indexed load from `ctx` sees the latest value.
                self.flush_vr(s);
                // Lane `(ea >> 2) & 3` of the register sits at byte offset `ea & 0xC`.
                let ea = self.ea_x(insn);
                let lane_off = self.builder.ins().band_imm_s(ea, 0xC);
                let p = self.builder.ins().iadd(self.ctx, lane_off);
                let w = self.builder.ins().load(
                    types::I32,
                    self.mf_trusted,
                    p,
                    ctx_offset::vr(s & 127),
                );
                let sw = self.builder.ins().bswap(w);
                let aligned = self.builder.ins().band_imm_s(ea, !3);
                let ptr = self.guest_ptr(aligned);
                self.builder.ins().store(self.mf_guest, sw, ptr, 0);
                false
            }
            Opcode::Stvehx => {
                self.stats.native_insns += 1;
                let s = insn.rt();
                self.flush_vr(s);
                // Big-endian halfword offset `ea & 0xE` sits at host offset `(ea & 0xE) ^ 2`
                // inside `ctx.vr[s]` (four host-endian 32-bit words).
                let ea = self.ea_x(insn);
                let be_off = self.builder.ins().band_imm_s(ea, 0xE);
                let host_off = self.builder.ins().bxor_imm_s(be_off, 2);
                let p = self.builder.ins().iadd(self.ctx, host_off);
                let h = self.builder.ins().load(
                    types::I16,
                    self.mf_trusted,
                    p,
                    ctx_offset::vr(s & 127),
                );
                let sw = self.builder.ins().bswap(h);
                let aligned = self.builder.ins().band_imm_s(ea, !1);
                let ptr = self.guest_ptr(aligned);
                self.builder.ins().store(self.mf_guest, sw, ptr, 0);
                false
            }
            Opcode::Vcfsx | Opcode::Vcsxwfp128 | Opcode::Vcfux | Opcode::Vcuxwfp128 => {
                self.stats.native_insns += 1;
                let (d, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.vb128())
                } else {
                    (insn.rt(), insn.rb())
                };
                let signed = matches!(insn.opcode, Opcode::Vcfsx | Opcode::Vcsxwfp128);
                let scale = 2.0f32.powi(-i32::from(insn.ra()));
                let w = self.load_vr_vec(b, types::I32X4);
                let f = if signed {
                    self.builder.ins().fcvt_from_sint(types::F32X4, w)
                } else {
                    self.builder.ins().fcvt_from_uint(types::F32X4, w)
                };
                let out = self.scale_f32x4(f, scale);
                self.store_vr_vec(d, out);
                false
            }
            Opcode::Vrefp | Opcode::Vrefp128 | Opcode::Vrsqrtefp | Opcode::Vrsqrtefp128 => {
                self.stats.native_insns += 1;
                let (d, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.vb128())
                } else {
                    (insn.rt(), insn.rb())
                };
                let vb = self.load_vr_vec(b, types::F32X4);
                let denom = if matches!(insn.opcode, Opcode::Vrsqrtefp | Opcode::Vrsqrtefp128) {
                    self.builder.ins().sqrt(vb)
                } else {
                    vb
                };
                let one = self.builder.ins().f32const(1.0);
                let one = self.builder.ins().splat(types::F32X4, one);
                let out = self.builder.ins().fdiv(one, denom);
                self.store_vr_vec(d, out);
                false
            }
            Opcode::Vctsxs | Opcode::Vcfpsxws128 | Opcode::Vctuxs | Opcode::Vcfpuxws128 => {
                self.stats.native_insns += 1;
                let (d, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.vb128())
                } else {
                    (insn.rt(), insn.rb())
                };
                let signed = matches!(insn.opcode, Opcode::Vctsxs | Opcode::Vcfpsxws128);
                let scale = 2.0f32.powi(i32::from(insn.ra()));
                let vb = self.load_vr_vec(b, types::F32X4);
                let f = self.scale_f32x4(vb, scale);
                // Saturating, truncating, NaN to 0: the same as the interpreter's clamp and `as`.
                let w = if signed {
                    self.builder.ins().fcvt_to_sint_sat(types::I32X4, f)
                } else {
                    self.builder.ins().fcvt_to_uint_sat(types::I32X4, f)
                };
                self.store_vr_vec(d, w);
                false
            }
            Opcode::Vrfin | Opcode::Vrfin128 | Opcode::Vrfim | Opcode::Vrfim128 => {
                self.stats.native_insns += 1;
                let (d, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.vb128())
                } else {
                    (insn.rt(), insn.rb())
                };
                let vb = self.load_vr_vec(b, types::F32X4);
                let out = if matches!(insn.opcode, Opcode::Vrfin | Opcode::Vrfin128) {
                    self.builder.ins().nearest(vb)
                } else {
                    self.builder.ins().floor(vb)
                };
                self.store_vr_vec(d, out);
                false
            }
            Opcode::Vmaxfp | Opcode::Vmaxfp128 | Opcode::Vminfp | Opcode::Vminfp128 => {
                self.stats.native_insns += 1;
                let (d, a, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.va128(), insn.vb128())
                } else {
                    (insn.rt(), insn.ra(), insn.rb())
                };
                let cc = if matches!(insn.opcode, Opcode::Vmaxfp | Opcode::Vmaxfp128) {
                    FloatCC::GreaterThan
                } else {
                    FloatCC::LessThan
                };
                let va = self.load_vr_vec(a, types::F32X4);
                let vb = self.load_vr_vec(b, types::F32X4);
                // Rust's `max`/`min`, as the interpreter does: a NaN operand yields the other one.
                let pick_a = self.builder.ins().fcmp(cc, va, vb);
                let pick_a = self.builder.ins().bitcast(types::F32X4, self.mf_guest, pick_a);
                let r = self.builder.ins().bitselect(pick_a, va, vb);
                let b_nan = self.builder.ins().fcmp(FloatCC::Unordered, vb, vb);
                let b_nan = self.builder.ins().bitcast(types::F32X4, self.mf_guest, b_nan);
                let out = self.builder.ins().bitselect(b_nan, va, r);
                self.store_vr_vec(d, out);
                false
            }
            Opcode::Vmaddfp | Opcode::Vnmsubfp => {
                self.stats.native_insns += 1;
                let va = self.load_vr_vec(insn.ra(), types::F32X4);
                let vb = self.load_vr_vec(insn.rb(), types::F32X4);
                let vc = self.load_vr_vec(insn.fc(), types::F32X4);
                let p = self.builder.ins().fmul(va, vc);
                let out = if insn.opcode == Opcode::Vmaddfp {
                    self.builder.ins().fadd(p, vb)
                } else {
                    let d = self.builder.ins().fsub(p, vb);
                    self.builder.ins().fneg(d)
                };
                self.store_vr_vec(insn.rt(), out);
                false
            }
            Opcode::Vaddsws | Opcode::Vsubsws => {
                self.stats.native_insns += 1;
                let va = self.load_vr_vec(insn.ra(), types::I32X4);
                let vb = self.load_vr_vec(insn.rb(), types::I32X4);
                let (res, ovf) = if insn.opcode == Opcode::Vaddsws {
                    let s = self.builder.ins().iadd(va, vb);
                    let x1 = self.builder.ins().bxor(va, s);
                    let x2 = self.builder.ins().bxor(vb, s);
                    (s, self.builder.ins().band(x1, x2))
                } else {
                    let d = self.builder.ins().isub(va, vb);
                    let x1 = self.builder.ins().bxor(va, vb);
                    let x2 = self.builder.ins().bxor(va, d);
                    (d, self.builder.ins().band(x1, x2))
                };
                // Sign bit of `ovf` marks signed 32-bit overflow; clamp to i32::MAX / i32::MIN.
                let mask = self.builder.ins().sshr_imm_s(ovf, 31);
                let sign = self.builder.ins().sshr_imm_s(va, 31);
                let kmax = self.builder.ins().iconst(types::I32, i64::from(i32::MAX));
                let kmax = self.builder.ins().splat(types::I32X4, kmax);
                let sat = self.builder.ins().bxor(sign, kmax);
                let out = self.builder.ins().bitselect(mask, sat, res);
                self.store_vr_vec(insn.rt(), out);
                false
            }
            Opcode::Vsububs
            | Opcode::Vaddsbs
            | Opcode::Vsubsbs
            | Opcode::Vaddubs
            | Opcode::Vaddubm
            | Opcode::Vmaxub
            | Opcode::Vaddshs
            | Opcode::Vsububm
            | Opcode::Vminub
            | Opcode::Vmaxsb
            | Opcode::Vminsb
            | Opcode::Vavgub
            | Opcode::Vadduhm
            | Opcode::Vsubuhm
            | Opcode::Vsubshs
            | Opcode::Vadduhs
            | Opcode::Vsubuhs
            | Opcode::Vmaxsh
            | Opcode::Vminsh
            | Opcode::Vmaxuh
            | Opcode::Vminuh
            | Opcode::Vavguh
            | Opcode::Vadduwm
            | Opcode::Vsubuwm
            | Opcode::Vadduws
            | Opcode::Vsubuws
            | Opcode::Vmaxuw
            | Opcode::Vminuw
            | Opcode::Vmaxsw
            | Opcode::Vminsw => {
                self.stats.native_insns += 1;
                // Lane-wise: the SIMD byte order does not matter.
                let ty = match insn.opcode {
                    Opcode::Vadduwm
                    | Opcode::Vsubuwm
                    | Opcode::Vadduws
                    | Opcode::Vsubuws
                    | Opcode::Vmaxuw
                    | Opcode::Vminuw
                    | Opcode::Vmaxsw
                    | Opcode::Vminsw => types::I32X4,
                    Opcode::Vaddshs
                    | Opcode::Vsubshs
                    | Opcode::Vadduhm
                    | Opcode::Vsubuhm
                    | Opcode::Vadduhs
                    | Opcode::Vsubuhs
                    | Opcode::Vmaxsh
                    | Opcode::Vminsh
                    | Opcode::Vmaxuh
                    | Opcode::Vminuh
                    | Opcode::Vavguh => types::I16X8,
                    _ => types::I8X16,
                };
                let a = self.load_vr_vec(insn.ra(), ty);
                let b = self.load_vr_vec(insn.rb(), ty);
                let r = match insn.opcode {
                    Opcode::Vsububs | Opcode::Vsubuhs => self.builder.ins().usub_sat(a, b),
                    Opcode::Vsubsbs | Opcode::Vsubshs => self.builder.ins().ssub_sat(a, b),
                    Opcode::Vaddubs | Opcode::Vadduhs => self.builder.ins().uadd_sat(a, b),
                    Opcode::Vaddubm | Opcode::Vadduhm | Opcode::Vadduwm => {
                        self.builder.ins().iadd(a, b)
                    }
                    Opcode::Vsububm | Opcode::Vsubuhm | Opcode::Vsubuwm => {
                        self.builder.ins().isub(a, b)
                    }
                    Opcode::Vmaxub | Opcode::Vmaxuh | Opcode::Vmaxuw => {
                        self.builder.ins().umax(a, b)
                    }
                    Opcode::Vminub | Opcode::Vminuh | Opcode::Vminuw => {
                        self.builder.ins().umin(a, b)
                    }
                    Opcode::Vmaxsb | Opcode::Vmaxsh | Opcode::Vmaxsw => {
                        self.builder.ins().smax(a, b)
                    }
                    Opcode::Vminsb | Opcode::Vminsh | Opcode::Vminsw => {
                        self.builder.ins().smin(a, b)
                    }
                    Opcode::Vavgub | Opcode::Vavguh => self.builder.ins().avg_round(a, b),
                    // x86 has no saturating word math.
                    Opcode::Vadduws => {
                        let sum = self.builder.ins().iadd(a, b);
                        let over = self.builder.ins().icmp(IntCC::UnsignedLessThan, sum, a);
                        self.builder.ins().bor(sum, over)
                    }
                    Opcode::Vsubuws => {
                        let top = self.builder.ins().umax(a, b);
                        self.builder.ins().isub(top, b)
                    }
                    _ => self.builder.ins().sadd_sat(a, b),
                };
                self.store_vr_vec(insn.rt(), r);
                false
            }
            Opcode::Vmrghb | Opcode::Vmrglb => {
                self.stats.native_insns += 1;
                let base = if insn.opcode == Opcode::Vmrghb { 0 } else { 8 };
                let a = self.load_vr_vec(insn.ra(), types::I8X16);
                let b = self.load_vr_vec(insn.rb(), types::I8X16);
                // Big-endian byte k is a[base + k/2] for even k, b[base + k/2] for odd k.
                let r = self.shuffle_bytes(a, b, |m| {
                    let k = m ^ 3;
                    ((base + k / 2) ^ 3) + 16 * (k % 2)
                });
                self.store_vr_vec(insn.rt(), r);
                false
            }
            Opcode::Vmrghh | Opcode::Vmrglh => {
                self.stats.native_insns += 1;
                let base = if insn.opcode == Opcode::Vmrghh { 0 } else { 4 };
                let a = self.load_vr_vec(insn.ra(), types::I8X16);
                let b = self.load_vr_vec(insn.rb(), types::I8X16);
                // The same with halfwords: big-endian halfword h is SIMD halfword h ^ 1.
                let r = self.shuffle_bytes(a, b, |m| {
                    let k = (m / 2) ^ 1;
                    2 * ((base + k / 2) ^ 1) + m % 2 + 16 * (k % 2)
                });
                self.store_vr_vec(insn.rt(), r);
                false
            }
            Opcode::Vspltb | Opcode::Vsplth => {
                self.stats.native_insns += 1;
                let b = self.load_vr_vec(insn.rb(), types::I8X16);
                let n = usize::from(insn.ra());
                let r = if insn.opcode == Opcode::Vspltb {
                    self.shuffle_bytes(b, b, |_| (n & 15) ^ 3)
                } else {
                    self.shuffle_bytes(b, b, |m| 2 * ((n & 7) ^ 1) + m % 2)
                };
                self.store_vr_vec(insn.rt(), r);
                false
            }
            Opcode::Vupkhsb | Opcode::Vupkhsb128 | Opcode::Vupklsb | Opcode::Vupklsb128 => {
                self.stats.native_insns += 1;
                let (d, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.vb128())
                } else {
                    (insn.rt(), insn.rb())
                };
                let base = if matches!(insn.opcode, Opcode::Vupkhsb | Opcode::Vupkhsb128) {
                    0
                } else {
                    8
                };
                let v = self.load_vr_vec(b, types::I8X16);
                // SIMD halfword n is big-endian halfword n ^ 1, from big-endian byte (n ^ 1) + base.
                let x = self.shuffle_bytes(v, v, |n| ((n ^ 1) + base) ^ 3);
                let r = self.builder.ins().swiden_low(x);
                self.store_vr_vec(d, r);
                false
            }
            Opcode::Vupkhsh | Opcode::Vupkhsh128 | Opcode::Vupklsh | Opcode::Vupklsh128 => {
                self.stats.native_insns += 1;
                let (d, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.vb128())
                } else {
                    (insn.rt(), insn.rb())
                };
                let base = if matches!(insn.opcode, Opcode::Vupkhsh | Opcode::Vupkhsh128) {
                    0usize
                } else {
                    4usize
                };
                let v = self.load_vr_vec(b, types::I8X16);
                // Put BE halfwords `base..base+4` into SIMD halfwords `0..4`; BE halfword `h`
                // sits at SIMD halfword `h ^ 1`.
                let x = self.shuffle_bytes(v, v, |m| {
                    if m < 8 {
                        2 * ((base + m / 2) ^ 1) + (m % 2)
                    } else {
                        0
                    }
                });
                let x16 = self.builder.ins().bitcast(types::I16X8, self.mf_bitcast, x);
                let r = self.builder.ins().swiden_low(x16);
                self.store_vr_vec(d, r);
                false
            }
            Opcode::Vpkuwus | Opcode::Vpkuwus128 => {
                self.stats.native_insns += 1;
                let (d, a, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.va128(), insn.vb128())
                } else {
                    (insn.rt(), insn.ra(), insn.rb())
                };
                let va = self.load_vr_vec(a, types::I32X4);
                let vb = self.load_vr_vec(b, types::I32X4);
                let cmax = self.builder.ins().iconst(types::I32, 0xFFFF);
                let cmax = self.builder.ins().splat(types::I32X4, cmax);
                let va = self.builder.ins().umin(va, cmax);
                let vb = self.builder.ins().umin(vb, cmax);
                let p = self.builder.ins().unarrow(va, vb);
                let p8 = self.builder.ins().bitcast(types::I8X16, self.mf_bitcast, p);
                // Swap adjacent halfwords inside each 32-bit word into host word order.
                let r = self.shuffle_bytes(p8, p8, |m| m ^ 2);
                self.store_vr_vec(d, r);
                false
            }
            Opcode::Vpkuhus | Opcode::Vpkuhus128 => {
                self.stats.native_insns += 1;
                let (d, a, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.va128(), insn.vb128())
                } else {
                    (insn.rt(), insn.ra(), insn.rb())
                };
                let va = self.load_vr_vec(a, types::I16X8);
                let vb = self.load_vr_vec(b, types::I16X8);
                let c255 = self.builder.ins().iconst(types::I16, 255);
                let c255 = self.builder.ins().splat(types::I16X8, c255);
                let va = self.builder.ins().umin(va, c255);
                let vb = self.builder.ins().umin(vb, c255);
                let p = self.builder.ins().unarrow(va, vb);
                // `unarrow` keeps SIMD halfword order; big-endian byte k needs halfword k.
                let r = self.shuffle_bytes(p, p, |m| m ^ 2);
                self.store_vr_vec(d, r);
                false
            }
            Opcode::Vrlimi128 => {
                self.stats.native_insns += 1;
                let (d, b) = (insn.vd128(), insn.vb128());
                let (mask, rot) = (insn.ra(), usize::from(insn.vx128_z()));
                let vd = self.load_vr_vec(d, types::I8X16);
                let vb = self.load_vr_vec(b, types::I8X16);
                let src: [usize; 4] = std::array::from_fn(|i| {
                    if (mask >> (3 - i)) & 1 != 0 {
                        4 + ((i + rot) & 3)
                    } else {
                        i
                    }
                });
                let v = self.shuffle_bytes(vd, vb, |m| 4 * src[m / 4] + m % 4);
                self.store_vr_vec(d, v);
                false
            }
            Opcode::Vspltisb | Opcode::Vspltish => {
                self.stats.native_insns += 1;
                let imm = insn.simm5();
                let (elem_bytes, word) = if insn.opcode == Opcode::Vspltisb {
                    (1u8, u32::from(imm as u8) * 0x0101_0101)
                } else {
                    (2u8, u32::from(imm as i16 as u16) * 0x0001_0001)
                };
                let w = self.builder.ins().iconst(types::I32, i64::from(word));
                let v = self.builder.ins().splat(types::I32X4, w);
                let d = insn.rt();
                self.store_vr_vec(d, v);
                self.vr_splat[usize::from(d & 127)] = Some((elem_bytes, imm as i8));
                false
            }
            Opcode::Vcmpgtub
            | Opcode::Vcmpgtsb
            | Opcode::Vcmpequb
            | Opcode::Vcmpequh
            | Opcode::Vcmpequw
            | Opcode::Vcmpequw128
            | Opcode::Vcmpgtuh
            | Opcode::Vcmpgtsh
            | Opcode::Vcmpgtuw
            | Opcode::Vcmpgtsw
            | Opcode::Vcmpeqfp
            | Opcode::Vcmpeqfp128
            | Opcode::Vcmpgtfp
            | Opcode::Vcmpgtfp128
            | Opcode::Vcmpgefp
            | Opcode::Vcmpgefp128 => {
                self.stats.native_insns += 1;
                let (d, a, b, rc) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.va128(), insn.vb128(), insn.vx128_rc())
                } else {
                    (insn.rt(), insn.ra(), insn.rb(), insn.vc_rc())
                };
                let (eq, gtu, gts) = (
                    IntCC::Equal,
                    IntCC::UnsignedGreaterThan,
                    IntCC::SignedGreaterThan,
                );
                let int = match insn.opcode {
                    Opcode::Vcmpequb => Some((types::I8X16, eq)),
                    Opcode::Vcmpgtub => Some((types::I8X16, gtu)),
                    Opcode::Vcmpgtsb => Some((types::I8X16, gts)),
                    Opcode::Vcmpequh => Some((types::I16X8, eq)),
                    Opcode::Vcmpgtuh => Some((types::I16X8, gtu)),
                    Opcode::Vcmpgtsh => Some((types::I16X8, gts)),
                    Opcode::Vcmpequw | Opcode::Vcmpequw128 => Some((types::I32X4, eq)),
                    Opcode::Vcmpgtuw => Some((types::I32X4, gtu)),
                    Opcode::Vcmpgtsw => Some((types::I32X4, gts)),
                    _ => None,
                };
                let ty = int.map_or(types::F32X4, |(ty, _)| ty);
                let va = self.load_vr_vec(a, ty);
                let vb = self.load_vr_vec(b, ty);
                let m = match (int, insn.opcode) {
                    (Some((_, cc)), _) => self.builder.ins().icmp(cc, va, vb),
                    (_, Opcode::Vcmpeqfp | Opcode::Vcmpeqfp128) => {
                        self.builder.ins().fcmp(FloatCC::Equal, va, vb)
                    }
                    (_, Opcode::Vcmpgtfp | Opcode::Vcmpgtfp128) => {
                        self.builder.ins().fcmp(FloatCC::GreaterThan, va, vb)
                    }
                    _ => (self.builder.ins()).fcmp(FloatCC::GreaterThanOrEqual, va, vb),
                };
                self.store_vr_vec(d, m);
                if rc {
                    // CR6: 0b1000 when every byte compared true, 0b0010 when none did.
                    let all = self.builder.ins().vall_true(m);
                    let any = self.builder.ins().vany_true(m);
                    let all = self.builder.ins().uextend(types::I32, all);
                    let any = self.builder.ins().uextend(types::I32, any);
                    let none = self.builder.ins().bxor_imm_s(any, 1);
                    let t = self.builder.ins().ishl_imm_s(all, 3);
                    let f = self.builder.ins().ishl_imm_s(none, 1);
                    let bits = self.builder.ins().bor(t, f);
                    self.set_cr_field_bits(6, bits);
                }
                false
            }
            Opcode::Vslb
            | Opcode::Vsrb
            | Opcode::Vsrab
            | Opcode::Vslh
            | Opcode::Vsrh
            | Opcode::Vsrah
            | Opcode::Vrlb
            | Opcode::Vrlh => {
                self.stats.native_insns += 1;
                let is_byte = matches!(
                    insn.opcode,
                    Opcode::Vslb | Opcode::Vsrb | Opcode::Vsrab | Opcode::Vrlb
                );
                let (ty, lanes, bits) = if is_byte {
                    (types::I8X16, 16u8, 8u8)
                } else {
                    (types::I16X8, 8u8, 16u8)
                };
                let a = self.load_vr_vec(insn.ra(), ty);
                if let Some(amt) = self.vr_splat[usize::from(insn.rb() & 127)]
                    .and_then(|s| uniform_shift(s, bits))
                {
                    let r = if amt == 0 {
                        a
                    } else {
                        match insn.opcode {
                            Opcode::Vslb | Opcode::Vslh => {
                                self.builder.ins().ishl_imm_s(a, i64::from(amt))
                            }
                            Opcode::Vsrb | Opcode::Vsrh => {
                                self.builder.ins().ushr_imm_s(a, i64::from(amt))
                            }
                            Opcode::Vsrab | Opcode::Vsrah => {
                                self.builder.ins().sshr_imm_s(a, i64::from(amt))
                            }
                            _ => {
                                let lo = self.builder.ins().ishl_imm_s(a, i64::from(amt));
                                let hi = self.builder.ins().ushr_imm_s(a, i64::from(bits - amt));
                                self.builder.ins().bor(lo, hi)
                            }
                        }
                    };
                    self.store_vr_vec(insn.rt(), r);
                } else if matches!(insn.opcode, Opcode::Vslh | Opcode::Vsrh | Opcode::Vsrah) {
                    // Runtime-uniform halfword shift (e.g. WMV motion-comp `v1` passed in as a
                    // splat): single SSE2 `psllw`/`psrlw`/`psraw` when all 8 lanes match lane 0,
                    // with an out-of-line cold scalar loop otherwise.
                    let b = self.load_vr_vec(insn.rb(), types::I16X8);
                    let k15 = self.builder.ins().iconst(types::I16, 15);
                    let mask = self.builder.ins().splat(types::I16X8, k15);
                    let bm = self.builder.ins().band(b, mask);
                    let lane0 = self.builder.ins().extractlane(bm, 0);
                    let uni = self.builder.ins().splat(types::I16X8, lane0);
                    let eq = self.builder.ins().icmp(IntCC::Equal, bm, uni);
                    let is_uni = self.builder.ins().vall_true(eq);

                    let fast_blk = self.builder.create_block();
                    let slow_blk = self.builder.create_block();
                    self.builder.set_cold_block(slow_blk);
                    let done = self.builder.create_block();
                    self.builder.append_block_param(done, types::I16X8);
                    self.builder
                        .ins()
                        .brif(is_uni, fast_blk, &[], slow_blk, &[]);

                    self.builder.switch_to_block(fast_blk);
                    let sh = self.builder.ins().uextend(types::I32, lane0);
                    let rf = match insn.opcode {
                        Opcode::Vslh => self.builder.ins().ishl(a, sh),
                        Opcode::Vsrh => self.builder.ins().ushr(a, sh),
                        _ => self.builder.ins().sshr(a, sh),
                    };
                    self.builder.ins().jump(done, &[BlockArg::Value(rf)]);

                    self.builder.switch_to_block(slow_blk);
                    let mut rs = a;
                    for i in 0..8u8 {
                        let x = self.builder.ins().extractlane(a, i);
                        let n = self.builder.ins().extractlane(bm, i);
                        let y = match insn.opcode {
                            Opcode::Vslh => self.builder.ins().ishl(x, n),
                            Opcode::Vsrh => self.builder.ins().ushr(x, n),
                            _ => self.builder.ins().sshr(x, n),
                        };
                        rs = self.builder.ins().insertlane(rs, y, i);
                    }
                    self.builder.ins().jump(done, &[BlockArg::Value(rs)]);

                    self.builder.switch_to_block(done);
                    let res = self.builder.block_params(done)[0];
                    self.store_vr_vec(insn.rt(), res);
                } else {
                    let b = self.load_vr_vec(insn.rb(), ty);
                    // Each element shifts/rotates by its own amount, modulo element width.
                    let mut r = a;
                    for i in 0..lanes {
                        let x = self.builder.ins().extractlane(a, i);
                        let n = self.builder.ins().extractlane(b, i);
                        let y = match insn.opcode {
                            Opcode::Vslb | Opcode::Vslh => self.builder.ins().ishl(x, n),
                            Opcode::Vsrb | Opcode::Vsrh => self.builder.ins().ushr(x, n),
                            Opcode::Vsrab | Opcode::Vsrah => self.builder.ins().sshr(x, n),
                            _ => self.builder.ins().rotl(x, n),
                        };
                        r = self.builder.ins().insertlane(r, y, i);
                    }
                    self.store_vr_vec(insn.rt(), r);
                }
                false
            }
            Opcode::Vsraw
            | Opcode::Vsraw128
            | Opcode::Vslw
            | Opcode::Vslw128
            | Opcode::Vsrw
            | Opcode::Vsrw128
            | Opcode::Vrlw
            | Opcode::Vrlw128 => {
                self.stats.native_insns += 1;
                let (d, a, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.va128(), insn.vb128())
                } else {
                    (insn.rt(), insn.ra(), insn.rb())
                };
                if let Some(amt) =
                    self.vr_splat[usize::from(b & 127)].and_then(|s| uniform_shift(s, 32))
                {
                    let va = self.load_vr_vec(a, types::I32X4);
                    let r = if amt == 0 {
                        va
                    } else {
                        match insn.opcode {
                            Opcode::Vslw | Opcode::Vslw128 => {
                                self.builder.ins().ishl_imm_s(va, i64::from(amt))
                            }
                            Opcode::Vsrw | Opcode::Vsrw128 => {
                                self.builder.ins().ushr_imm_s(va, i64::from(amt))
                            }
                            Opcode::Vsraw | Opcode::Vsraw128 => {
                                self.builder.ins().sshr_imm_s(va, i64::from(amt))
                            }
                            _ => {
                                let lo = self.builder.ins().ishl_imm_s(va, i64::from(amt));
                                let hi = self.builder.ins().ushr_imm_s(va, i64::from(32 - amt));
                                self.builder.ins().bor(lo, hi)
                            }
                        }
                    };
                    self.store_vr_vec(d, r);
                } else {
                    let mut out = Vec::with_capacity(4);
                    for lane in 0..4 {
                        let x = self.load_vr_lane(a, lane);
                        let n = self.load_vr_lane(b, lane);
                        out.push(match insn.opcode {
                            Opcode::Vslw | Opcode::Vslw128 => self.builder.ins().ishl(x, n),
                            Opcode::Vsrw | Opcode::Vsrw128 => self.builder.ins().ushr(x, n),
                            Opcode::Vsraw | Opcode::Vsraw128 => self.builder.ins().sshr(x, n),
                            _ => self.builder.ins().rotl(x, n),
                        });
                    }
                    for (lane, v) in (0..).zip(out) {
                        self.store_vr_lane(d, lane, v);
                    }
                }
                false
            }
            Opcode::Vslo | Opcode::Vslo128 | Opcode::Vsro | Opcode::Vsro128 => {
                self.stats.native_insns += 1;
                let (d, a, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.va128(), insn.vb128())
                } else {
                    (insn.rt(), insn.ra(), insn.rb())
                };
                let va = self.load_vr_vec(a, types::I8X16);
                let vb = self.load_vr_vec(b, types::I8X16);
                // Big-endian byte 15 sits at SIMD byte 12; shift count in octets is `(b[15] >> 3) & 15`.
                let b15 = self.builder.ins().extractlane(vb, 12);
                let sh = self.builder.ins().ushr_imm_s(b15, 3);
                let sh = self.builder.ins().band_imm_s(sh, 0xF);
                let sh_v = self.builder.ins().splat(types::I8X16, sh);
                let lin = self.shuffle_bytes(va, va, |m| m ^ 3);
                let base = self.const_i8x16([3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12]);
                let idx = if matches!(insn.opcode, Opcode::Vslo | Opcode::Vslo128) {
                    self.builder.ins().iadd(base, sh_v)
                } else {
                    self.builder.ins().isub(base, sh_v)
                };
                let r = self.builder.ins().swizzle(lin, idx);
                self.store_vr_vec(d, r);
                false
            }
            Opcode::Vsl | Opcode::Vsr => {
                self.stats.native_insns += 1;
                let va = self.load_vr_vec(insn.ra(), types::I64X2);
                let vb = self.load_vr_vec(insn.rb(), types::I8X16);
                let b15 = self.builder.ins().extractlane(vb, 12);
                let sh8 = self.builder.ins().band_imm_s(b15, 7);
                let sh = self.builder.ins().uextend(types::I32, sh8);
                let w01 = self.builder.ins().extractlane(va, 0);
                let w23 = self.builder.ins().extractlane(va, 1);
                let hi_be = self.builder.ins().rotl_imm_s(w01, 32);
                let lo_be = self.builder.ins().rotl_imm_s(w23, 32);
                let pv = self.builder.ins().iconcat(lo_be, hi_be);
                let shifted = if insn.opcode == Opcode::Vsl {
                    self.builder.ins().ishl(pv, sh)
                } else {
                    self.builder.ins().ushr(pv, sh)
                };
                let (lo, hi) = self.builder.ins().isplit(shifted);
                let hi_w = self.builder.ins().rotl_imm_s(hi, 32);
                let lo_w = self.builder.ins().rotl_imm_s(lo, 32);
                let r = self.builder.ins().splat(types::I64X2, hi_w);
                let r = self.builder.ins().insertlane(r, lo_w, 1);
                self.store_vr_vec(insn.rt(), r);
                false
            }
            Opcode::Vpkshus | Opcode::Vpkshus128 | Opcode::Vpkshss | Opcode::Vpkshss128 => {
                self.stats.native_insns += 1;
                let (d, a, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.va128(), insn.vb128())
                } else {
                    (insn.rt(), insn.ra(), insn.rb())
                };
                let va = self.load_vr_vec(a, types::I16X8);
                let vb = self.load_vr_vec(b, types::I16X8);
                let p = if matches!(insn.opcode, Opcode::Vpkshus | Opcode::Vpkshus128) {
                    self.builder.ins().unarrow(va, vb)
                } else {
                    self.builder.ins().snarrow(va, vb)
                };
                // Narrowing keeps SIMD halfword order; big-endian byte k needs halfword k.
                let r = self.shuffle_bytes(p, p, |m| m ^ 2);
                self.store_vr_vec(d, r);
                false
            }
            Opcode::Vpkswss | Opcode::Vpkswss128 => {
                self.stats.native_insns += 1;
                let (d, a, b) = if insn.opcode.is_vmx128() {
                    (insn.vd128(), insn.va128(), insn.vb128())
                } else {
                    (insn.rt(), insn.ra(), insn.rb())
                };
                let va = self.load_vr_vec(a, types::I32X4);
                let vb = self.load_vr_vec(b, types::I32X4);
                let p = self.builder.ins().snarrow(va, vb);
                let p8 = self.builder.ins().bitcast(types::I8X16, self.mf_bitcast, p);
                let r = self.shuffle_bytes(p8, p8, |m| m ^ 2);
                self.store_vr_vec(d, r);
                false
            }
            Opcode::Vperm | Opcode::Vperm128 => {
                self.stats.native_insns += 1;
                let (d, a, b, c) = if insn.opcode == Opcode::Vperm128 {
                    (insn.vd128(), insn.va128(), insn.vb128(), insn.vc128())
                } else {
                    (insn.rt(), insn.ra(), insn.rb(), insn.fc())
                };
                let va = self.load_vr_vec(a, types::I8X16);
                let vb = self.load_vr_vec(b, types::I8X16);
                let vc = self.load_vr_vec(c, types::I8X16);
                let splat = |s: &mut Self, n: i64| {
                    let k = s.builder.ins().iconst(types::I8, n);
                    s.builder.ins().splat(types::I8X16, k)
                };
                let (k31, k3, k16) = (splat(self, 31), splat(self, 3), splat(self, 16));
                // SIMD byte m takes big-endian byte c[m] & 31 of a:b, which is SIMD byte
                // (c[m] & 31) ^ 3. `swizzle` gives 0 for indexes past 15.
                let idx = self.builder.ins().band(vc, k31);
                let idx = self.builder.ins().bxor(idx, k3);
                let from_a = self.builder.ins().swizzle(va, idx);
                let idx_b = self.builder.ins().isub(idx, k16);
                let from_b = self.builder.ins().swizzle(vb, idx_b);
                let r = self.builder.ins().bor(from_a, from_b);
                self.store_vr_vec(d, r);
                false
            }
            Opcode::Vsel | Opcode::Vsel128 => {
                self.stats.native_insns += 1;
                // `vsel128` takes its mask from the destination register.
                let (d, a, b, c) = if insn.opcode == Opcode::Vsel128 {
                    (insn.vd128(), insn.va128(), insn.vb128(), insn.vd128())
                } else {
                    (insn.rt(), insn.ra(), insn.rb(), insn.fc())
                };
                let va = self.load_vr_vec(a, types::I32X4);
                let vb = self.load_vr_vec(b, types::I32X4);
                let vc = self.load_vr_vec(c, types::I32X4);
                let out = self.builder.ins().bitselect(vc, vb, va);
                self.store_vr_vec(d, out);
                false
            }
            Opcode::Lvsl | Opcode::Lvsl128 | Opcode::Lvsr | Opcode::Lvsr128 => {
                self.stats.native_insns += 1;
                let d = if insn.opcode.is_vmx128() {
                    insn.vd128()
                } else {
                    insn.rt()
                };
                let ea = self.ea_x(insn);
                let eb = self.builder.ins().band_imm_s(ea, 0xF);
                let eb8 = self.builder.ins().ireduce(types::I8, eb);
                let sh8 = if matches!(insn.opcode, Opcode::Lvsl | Opcode::Lvsl128) {
                    eb8
                } else {
                    let c16 = self.builder.ins().iconst(types::I8, 16);
                    self.builder.ins().isub(c16, eb8)
                };
                let sh_v = self.builder.ins().splat(types::I8X16, sh8);
                let base = self.const_i8x16([3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12]);
                let out = self.builder.ins().iadd(sh_v, base);
                self.store_vr_vec(d, out);
                false
            }
            Opcode::Stvlx | Opcode::Stvlxl | Opcode::Stvlx128 | Opcode::Stvlxl128 => {
                self.stats.native_insns += 1;
                let s = if insn.opcode.is_vmx128() {
                    insn.vd128()
                } else {
                    insn.rt()
                };
                // Anchor `s` with a side-effecting store in the dominating block so Cranelift's
                // egraph elaborator never clones the pure VMX expression tree that computed `s`
                // into `whole` and each `store_block_chunk` sibling arm.
                self.flush_vr(s);
                let ea = self.ea_x(insn);
                self.emit_stvlx_from_ctx(s, ea);
                false
            }
            Opcode::Stvrx | Opcode::Stvrxl | Opcode::Stvrx128 | Opcode::Stvrxl128 => {
                self.stats.native_insns += 1;
                let s = if insn.opcode.is_vmx128() {
                    insn.vd128()
                } else {
                    insn.rt()
                };
                // Anchor `s` before branching so `store_block_chunk` arms cannot clone its DAG.
                self.flush_vr(s);
                let ea = self.ea_x(insn);
                self.emit_stvrx_from_ctx(s, ea);
                false
            }

            // =========================================================================
            // All remaining rare/complex instructions: exact C-ABI fallback to xenrust-cpu
            // =========================================================================
            _ => {
                let _ = self.func;
                self.emit_fallback(pc, insn.raw);
                false
            }
        }
    }
}

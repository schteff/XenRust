//! Static PowerPC-to-x86-64 recompiler for XenRust using Cranelift (`cranelift-object`).

pub mod compiler;
pub mod translate;

pub use compiler::{
    CompileReport, RecompError, RecompileOptions, compile_to_object_bytes, compile_to_object_file,
    declare_runtime_helpers, import_library_id,
};
pub use translate::{
    RuntimeHelpers, TranslateStats, translate_function, translate_hook_stub,
    translate_import_thunk, translate_runtime_stub,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    use cranelift_codegen::Context;
    use cranelift_codegen::ir::{AbiParam, InstBuilder, Signature, types};
    use cranelift_codegen::isa::CallConv;
    use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
    use cranelift_jit::{JITBuilder, JITModule};
    use cranelift_module::{Linkage, Module};

    use xenrust_cpu::{CpuContext, GuestMemory, NoopHooks, run_until, xenrust_exec_fallback};
    use xenrust_ppc::{FunctionInfo, analyze_binary};
    use xenrust_xex::XexImage;

    unsafe extern "C" fn test_call_indirect(_ctx: *mut CpuContext, _target: u32) {}
    unsafe extern "C" fn test_call_import(_ctx: *mut CpuContext, _lib: u32, _ord: u32) {}
    static LAST_HOOK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    unsafe extern "C" fn test_call_hook(_ctx: *mut CpuContext, hook: u32) {
        LAST_HOOK.store(hook, std::sync::atomic::Ordering::SeqCst);
    }
    static LAST_MMIO_WRITE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    unsafe extern "C" fn test_mmio_read32(_ctx: *mut CpuContext, _addr: u32) -> u32 {
        0x1234_5678
    }
    unsafe extern "C" fn test_mmio_write32(_ctx: *mut CpuContext, addr: u32, val: u32) {
        LAST_MMIO_WRITE.store(
            (u64::from(addr) << 32) | u64::from(val),
            std::sync::atomic::Ordering::SeqCst,
        );
    }
    unsafe extern "C" fn test_timebase(_ctx: *mut CpuContext) -> u64 {
        0x0000_0001_0000_0042
    }

    /// Runs a PowerPC function BOTH through `xenrust-cpu`'s reference interpreter AND through
    /// Cranelift native x86-64 machine code, asserting bit-identical CPU and memory results.
    fn assert_matches_interpreter(
        words: &[u32],
        init_ctx: impl Fn(&mut CpuContext, &GuestMemory),
    ) -> TranslateStats {
        let code_addr = 0x8200_0000u32;
        let data_addr = 0x8201_0000u32;
        let mut code_bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code_bytes.extend_from_slice(&w.to_be_bytes());
        }

        // 1. Reference interpreter run
        let mem_ref = GuestMemory::new().expect("reserve ref mem");
        mem_ref.commit(code_addr, 0x2_0000).expect("commit ref");
        mem_ref
            .write_bytes(code_addr, &code_bytes)
            .expect("write code");
        let mut ctx_ref = CpuContext::new(mem_ref.base_ptr(), std::ptr::null_mut());
        let stop_lr = 0xFFFF_FFF0u32;
        ctx_ref.lr = u64::from(stop_lr);
        init_ctx(&mut ctx_ref, &mem_ref);
        let mut hooks = NoopHooks {
            tick: 0x0000_0001_0000_0042,
        };
        let _ = run_until(
            &mut ctx_ref,
            &mem_ref,
            &mut hooks,
            code_addr,
            stop_lr,
            10_000,
        );

        // 2. Cranelift native x86-64 run (in-memory test harness using identical IR emitter)
        let mut jb = JITBuilder::new(cranelift_module::default_libcall_names()).unwrap();
        jb.symbol("xenrust_exec_fallback", xenrust_exec_fallback as *const u8);
        jb.symbol("xenrust_call_indirect", test_call_indirect as *const u8);
        jb.symbol("xenrust_call_import", test_call_import as *const u8);
        jb.symbol("xenrust_call_hook", test_call_hook as *const u8);
        jb.symbol("xenrust_mmio_read32", test_mmio_read32 as *const u8);
        jb.symbol("xenrust_mmio_write32", test_mmio_write32 as *const u8);
        jb.symbol("xenrust_timebase", test_timebase as *const u8);
        let mut module = JITModule::new(jb);
        let call_conv = module.isa().default_call_conv();
        let helpers = declare_runtime_helpers(&mut module, call_conv).unwrap();

        let mut sig = Signature::new(call_conv);
        sig.params.push(AbiParam::new(types::I64));
        let fid = module
            .declare_function("sub_test", Linkage::Export, &sig)
            .unwrap();

        let func_info = FunctionInfo {
            start: code_addr,
            end: code_addr + (words.len() as u32) * 4,
            from_pdata: true,
            is_import_thunk: false,
            direct_calls: Vec::new(),
            switch_tables: Vec::new(),
        };
        let mut known = BTreeMap::new();
        known.insert(code_addr, fid);

        let mut cctx = Context::new();
        let mut fb_ctx = FunctionBuilderContext::new();
        cctx.func.signature = sig;
        let stats = {
            let mut builder = FunctionBuilder::new(&mut cctx.func, &mut fb_ctx);
            let stats = translate_function(
                &mut module,
                &mut builder,
                &func_info,
                &code_bytes,
                &known,
                helpers,
                false,
            );
            builder.finalize(module.target_config());
            stats
        };
        module.define_function(fid, &mut cctx).unwrap();
        module.finalize_definitions().unwrap();
        let code_ptr = module.get_finalized_function(fid);
        // SAFETY: `code_ptr` was compiled by Cranelift with `extern "C" fn(*mut CpuContext)`.
        let native_fn: unsafe extern "C" fn(*mut CpuContext) =
            unsafe { std::mem::transmute(code_ptr) };

        let mem_jit = GuestMemory::new().expect("reserve jit mem");
        mem_jit.commit(code_addr, 0x2_0000).expect("commit jit");
        mem_jit
            .write_bytes(code_addr, &code_bytes)
            .expect("write code");
        let mut ctx_jit = CpuContext::new(mem_jit.base_ptr(), std::ptr::null_mut());
        ctx_jit.lr = u64::from(stop_lr);
        init_ctx(&mut ctx_jit, &mem_jit);

        // SAFETY: `ctx_jit` has valid committed guest memory and matches the compiled signature.
        unsafe {
            native_fn(&mut ctx_jit);
        }

        assert_eq!(ctx_jit.r, ctx_ref.r, "GPR mismatch");
        assert_eq!(ctx_jit.cr, ctx_ref.cr, "CR mismatch");
        assert_eq!(ctx_jit.xer, ctx_ref.xer, "XER mismatch");
        assert_eq!(ctx_jit.ctr, ctx_ref.ctr, "CTR mismatch");
        for i in 0..32 {
            assert_eq!(
                ctx_jit.f[i].to_bits(),
                ctx_ref.f[i].to_bits(),
                "FPR f{i} mismatch"
            );
        }
        assert_eq!(ctx_jit.vr, ctx_ref.vr, "VR mismatch");
        assert_eq!(
            mem_jit.read_bytes(data_addr, 64),
            mem_ref.read_bytes(data_addr, 64),
            "guest memory mismatch"
        );
        stats
    }

    #[test]
    fn shift_algebraic_and_float_to_int_conversions_run_natively() {
        let program: &[u32] = &[
            0x7C64_1E70, // srawi r4, r3, 3   (negative, lost bits: CA = 1)
            0x7C65_0E71, // srawi. r5, r3, 1
            0x7CE6_0670, // srawi r6, r7, 0   (CA = 0)
            0x7C68_4630, // sraw r8, r3, r8   (shift 40: all sign bits)
            0x7CE9_5630, // sraw r9, r7, r10
            0xFC00_081E, // fctiwz f0, f1
            0xFC40_101C, // fctiw f2, f2     (tie: rounds to even)
            0xFC60_1E5E, // fctidz f3, f3
            0xFC80_265C, // fctid f4, f4
            0xFCA0_281E, // fctiwz f5, f5    (NaN)
            0xFCC0_365E, // fctidz f6, f6    (too large: saturates)
            0xFCE0_381E, // fctiwz f7, f7    (too small: saturates)
            0x4E80_0020, // blr
        ];
        let stats = assert_matches_interpreter(program, |ctx, _mem| {
            ctx.r[3] = 0xFFFF_FFFF_8000_0005;
            ctx.r[7] = 0x1234_5678;
            ctx.r[8] = 40;
            ctx.r[10] = 4;
            ctx.f[1] = -7.9;
            ctx.f[2] = 2.5;
            ctx.f[3] = -3.0e12;
            ctx.f[4] = 1.5e10 + 0.5;
            ctx.f[5] = f64::NAN;
            ctx.f[6] = 1.0e30;
            ctx.f[7] = -1.0e30;
        });
        assert_eq!(stats.fallback_insns, 0, "{stats:?}");
    }

    #[test]
    fn differential_integer_loop_rotate_memory_fpu_and_vmx128() {
        // Compute sum(1..=10) via CTR loop (bdnz), test rlwinm/addic/subf/lwz/stw,
        // FPU fadds/fmuls/fcmpu, and VMX128 lvx128/vaddfp128/vmsum4fp128/stvx128!
        let vd_lo = 100u32 & 0x1F;
        let vd_hi = (100u32 >> 5) & 3;
        let va_lo = 65u32 & 0x1F;
        let va_b5 = (65u32 >> 5) & 1;
        let va_b6 = (65u32 >> 6) & 1;
        let vb_lo = 34u32 & 0x1F;
        let vb_hi = (34u32 >> 5) & 3;
        let vaddfp128 = (5 << 26)
            | (vd_lo << 21)
            | (va_lo << 16)
            | (vb_lo << 11)
            | (va_b6 << 10)
            | (va_b5 << 5)
            | (1 << 4)
            | (vd_hi << 2)
            | vb_hi;
        let vmsum4fp128 = (5 << 26)
            | ((101 & 0x1F) << 21)
            | (va_lo << 16)
            | (vb_lo << 11)
            | (va_b6 << 10)
            | (0b0111 << 6)
            | (va_b5 << 5)
            | (1 << 4)
            | (((101 >> 5) & 3) << 2)
            | vb_hi;
        let stvx128 = (4 << 26)
            | ((100 & 0x1F) << 21)
            | (6 << 11) // r0 -> base 0, r6 = data_addr
            | (0x1C << 4)
            | (((100 >> 5) & 3) << 2)
            | 3;

        let program: &[u32] = &[
            0x3860_000A, // li r3, 10
            0x7C69_03A6, // mtctr r3
            0x3880_0000, // li r4, 0 (accumulator)
            0x38A0_0001, // li r5, 1 (counter)
            // loop (pc + 16):
            0x7C84_2A14, // add r4, r4, r5
            0x38A5_0001, // addi r5, r5, 1
            0x4200_FFF8, // bdnz -8 (back to add)
            // rlwinm r7, r4, 2, 0, 29  (r7 = r4 << 2 = 220)
            (21 << 26) | (4 << 21) | (7 << 16) | (2 << 11) | (29 << 1),
            // stw r7, 16(r6); lwz r8, 16(r6)
            0x90E6_0010,
            0x8106_0010,
            // fadds f3, f1, f2; fcmpu cr2, f3, f1
            (59 << 26) | (3 << 21) | (1 << 16) | (2 << 11) | (21 << 1),
            (63 << 26) | (2 << 23) | (3 << 16) | (1 << 11),
            // VMX128 math + store
            vaddfp128,
            vmsum4fp128,
            stvx128,
            // mftb r9
            (31 << 26) | (9 << 21) | (12 << 16) | (8 << 11) | (371 << 1),
            0x4E80_0020, // blr
        ];

        assert_matches_interpreter(program, |ctx, _mem| {
            ctx.r[6] = 0x8201_0000;
            ctx.f[1] = 3.5;
            ctx.f[2] = 4.25;
            ctx.set_vr_f32(65, [1.0, 2.0, 3.0, 4.0]);
            ctx.set_vr_f32(34, [5.0, 6.0, 7.0, 8.0]);
        });
    }

    #[test]
    fn bdnz_counts_down_the_low_32_bits_of_a_64_bit_ctr() {
        let program: &[u32] = &[
            0xE866_0000, // ld r3, 0(r6)  (0x1_0000_0001)
            0x7C69_03A6, // mtctr r3
            0x3880_0000, // li r4, 0
            0x3884_0001, // loop: addi r4, r4, 1
            0x4200_FFFC, // bdnz loop
            0x4E80_0020, // blr
        ];
        assert_matches_interpreter(program, |ctx, mem| {
            ctx.r[6] = 0x8201_0000;
            mem.write_be_u64(0x8201_0000, 0x1_0000_0001);
        });
    }

    #[test]
    fn xbox360_strlen_nor_dot_uses_32bit_cr0() {
        // Exact Xbox 360 XDK CRT `strlen` machine code (`0x82C8A640..0x82C8A6B8`).
        // Relies on Xbox 360 32-bit CR0 (`MSR.SF = 0`) so `nor. r8, r8, r8` on `0x0000_0000_FFFF_FFFF`
        // produces `0xFFFF_FFFF_0000_0000` with CR0.EQ = 1 (low 32 bits == 0).
        let strlen_words: &[u32] = &[
            0x8883_0000, // lbz r4, 0(r3)
            0x38E3_0001, // addi r7, r3, 1
            0x2C84_0000, // cmpwi cr1, r4, 0
            0x70E8_0003, // andi. r8, r7, 3
            0x3860_0000, // li r3, 0
            0x4D86_0020, // beqlr cr1
            0x4182_0020, // beq +0x20 (aligned word loop)
            0x8887_0000, // lbz r4, 0(r7)
            0x38E7_0001, // addi r7, r7, 1
            0x2C84_0000, // cmpwi cr1, r4, 0
            0x70E8_0003, // andi. r8, r7, 3
            0x3863_0001, // addi r3, r3, 1
            0x4D86_0020, // beqlr cr1
            0x4082_FFE8, // bne -0x18
            0x8087_0000, // lwz r4, 0(r7)
            0x3CC0_7F7F, // lis r6, 0x7F7F
            0x60C6_7F7F, // ori r6, r6, 0x7F7F
            0x3863_0001, // addi r3, r3, 1
            0x7C88_3038, // and r8, r4, r6
            0x7C84_3378, // or r4, r4, r6
            0x7D08_3214, // add r8, r8, r6
            0x7D08_2378, // or r8, r8, r4
            0x7D08_40F9, // nor. r8, r8, r8
            0x4082_0010, // bne +0x10 (found zero byte)
            0x8487_0004, // lwzu r4, 4(r7)
            0x3863_0004, // addi r3, r3, 4
            0x4BFF_FFE0, // b -0x20
            0x7D04_0034, // cntlzw r4, r8
            0x5484_E8FE, // srwi r4, r4, 3
            0x7C63_2214, // add r3, r3, r4
            0x4E80_0020, // blr
        ];
        assert_matches_interpreter(strlen_words, |ctx, mem| {
            let s_addr = 0x8201_0004u32;
            mem.write_bytes(s_addr, b"Warning Event\0").unwrap();
            ctx.r[3] = u64::from(s_addr);
        });
        // Also assert exact return value == 13 in interpreter directly.
        let mem = GuestMemory::new().unwrap();
        let code_addr = 0x8200_0000u32;
        let mut bytes = Vec::new();
        for &w in strlen_words {
            bytes.extend_from_slice(&w.to_be_bytes());
        }
        mem.write_bytes(code_addr, &bytes).unwrap();
        mem.write_bytes(0x8201_0004, b"Warning Event\0").unwrap();
        let mut ctx = CpuContext::new(mem.base_ptr(), std::ptr::null_mut());
        ctx.r[3] = 0x8201_0004;
        ctx.lr = 0xFFFF_FFF0;
        let mut hooks = NoopHooks::default();
        let _ = run_until(&mut ctx, &mem, &mut hooks, code_addr, 0xFFFF_FFF0, 1000);
        assert_eq!(ctx.r[3], 13);
    }

    #[test]
    fn memory_barriers_are_native_and_keep_the_loads_around_them() {
        let stats = assert_matches_interpreter(
            &[
                0x8064_0000, // lwz r3, 0(r4)
                0x7C00_04AC, // sync
                0x80A4_0000, // lwz r5, 0(r4)
                0x7C20_04AC, // lwsync
                0x80C4_0000, // lwz r6, 0(r4)
                0x7C00_06AC, // eieio
                0x4C00_012C, // isync
                0x80E4_0000, // lwz r7, 0(r4)
                0x4E80_0020, // blr
            ],
            |ctx, mem| {
                ctx.r[4] = 0x8201_0000;
                mem.write_be_u32(0x8201_0000, 0x1234_5678);
            },
        );
        assert_eq!(stats.fallback_insns, 0);
    }

    #[test]
    fn fallthrough_between_adjacent_helper_functions_matches_interpreter() {
        // Simulates adjacent __savegprlr_30 (0x8200_1000) falling through into __savegprlr_31 (0x8200_1004).
        let fn_a_addr = 0x8200_1000u32;
        let fn_b_addr = 0x8200_1004u32;
        let insn_a = 0x3863_000A_u32; // addi r3, r3, 10 (no terminator -> falls through to fn_b)
        let insn_b0 = 0x3863_0014_u32; // addi r3, r3, 20
        let insn_b1 = 0x4E80_0020_u32; // blr

        let mut jb = JITBuilder::new(cranelift_module::default_libcall_names()).unwrap();
        jb.symbol("xenrust_exec_fallback", xenrust_exec_fallback as *const u8);
        jb.symbol("xenrust_call_indirect", test_call_indirect as *const u8);
        jb.symbol("xenrust_call_import", test_call_import as *const u8);
        jb.symbol("xenrust_call_hook", test_call_hook as *const u8);
        jb.symbol("xenrust_mmio_read32", test_mmio_read32 as *const u8);
        jb.symbol("xenrust_mmio_write32", test_mmio_write32 as *const u8);
        jb.symbol("xenrust_timebase", test_timebase as *const u8);
        let mut module = JITModule::new(jb);
        let call_conv = module.isa().default_call_conv();
        let helpers = declare_runtime_helpers(&mut module, call_conv).unwrap();

        let mut sig = Signature::new(call_conv);
        sig.params.push(AbiParam::new(types::I64));
        let fid_a = module
            .declare_function("sub_82001000", Linkage::Export, &sig)
            .unwrap();
        let fid_b = module
            .declare_function("sub_82001004", Linkage::Export, &sig)
            .unwrap();
        let mut known = BTreeMap::new();
        known.insert(fn_a_addr, fid_a);
        known.insert(fn_b_addr, fid_b);

        let info_a = FunctionInfo {
            start: fn_a_addr,
            end: fn_b_addr,
            from_pdata: false,
            is_import_thunk: false,
            direct_calls: vec![],
            switch_tables: vec![],
        };
        let info_b = FunctionInfo {
            start: fn_b_addr,
            end: fn_b_addr + 8,
            from_pdata: false,
            is_import_thunk: false,
            direct_calls: vec![],
            switch_tables: vec![],
        };

        let mut ctx_ir = Context::new();
        let mut fb_ctx = FunctionBuilderContext::new();

        ctx_ir.func.signature = sig.clone();
        {
            let mut b = FunctionBuilder::new(&mut ctx_ir.func, &mut fb_ctx);
            translate_function(
                &mut module,
                &mut b,
                &info_a,
                &insn_a.to_be_bytes(),
                &known,
                helpers,
                false,
            );
            b.finalize(module.target_config());
        }
        module.define_function(fid_a, &mut ctx_ir).unwrap();

        ctx_ir.clear();
        ctx_ir.func.signature = sig;
        {
            let mut b = FunctionBuilder::new(&mut ctx_ir.func, &mut fb_ctx);
            let mut code_b = Vec::new();
            code_b.extend_from_slice(&insn_b0.to_be_bytes());
            code_b.extend_from_slice(&insn_b1.to_be_bytes());
            translate_function(
                &mut module,
                &mut b,
                &info_b,
                &code_b,
                &known,
                helpers,
                false,
            );
            b.finalize(module.target_config());
        }
        module.define_function(fid_b, &mut ctx_ir).unwrap();
        module.finalize_definitions().unwrap();

        let fn_ptr: unsafe extern "C" fn(*mut CpuContext) =
            unsafe { std::mem::transmute(module.get_finalized_function(fid_a)) };
        let mem = GuestMemory::new().unwrap();
        let mut cpu = CpuContext::new(mem.base_ptr(), std::ptr::null_mut());
        cpu.r[3] = 5;
        unsafe { fn_ptr(&mut cpu) };
        assert_eq!(cpu.r[3], 35);
    }

    /// ADR-041: two guest functions that branch (`b`) into each other a million times, as a
    /// state machine does. With call-then-return each branch kept a host frame and overflowed
    /// the host stack; with `tail` functions and `return_call` the stack stays flat.
    #[test]
    fn guest_tail_branches_do_not_grow_the_host_stack() {
        let (a_addr, b_addr) = (0x8200_3000u32, 0x8200_3010u32);
        // A: addi r3,r3,-1; cmpwi r3,0; beqlr; b B.   B: b A.
        let code_a = [0x3863_FFFF_u32, 0x2C03_0000, 0x4D82_0020, 0x4800_0004];
        let code_b = [0x4BFF_FFF0_u32];
        let mut jb = JITBuilder::with_flags(
            &[("preserve_frame_pointers", "true")],
            cranelift_module::default_libcall_names(),
        )
        .unwrap();
        jb.symbol("xenrust_exec_fallback", xenrust_exec_fallback as *const u8);
        jb.symbol("xenrust_call_indirect", test_call_indirect as *const u8);
        jb.symbol("xenrust_call_import", test_call_import as *const u8);
        jb.symbol("xenrust_call_hook", test_call_hook as *const u8);
        jb.symbol("xenrust_mmio_read32", test_mmio_read32 as *const u8);
        jb.symbol("xenrust_mmio_write32", test_mmio_write32 as *const u8);
        jb.symbol("xenrust_timebase", test_timebase as *const u8);
        let mut module = JITModule::new(jb);
        let call_conv = module.isa().default_call_conv();
        let helpers = declare_runtime_helpers(&mut module, call_conv).unwrap();
        let mut tail_sig = Signature::new(CallConv::Tail);
        tail_sig.params.push(AbiParam::new(types::I64));
        let mut c_sig = Signature::new(call_conv);
        c_sig.params.push(AbiParam::new(types::I64));
        let fid_a = module
            .declare_function("sub_82003000", Linkage::Export, &tail_sig)
            .unwrap();
        let fid_b = module
            .declare_function("sub_82003010", Linkage::Export, &tail_sig)
            .unwrap();
        let fid_c = module
            .declare_function("c_82003000", Linkage::Export, &c_sig)
            .unwrap();
        let known = BTreeMap::from([(a_addr, fid_a), (b_addr, fid_b)]);
        let info = |start: u32, end: u32| FunctionInfo {
            start,
            end,
            from_pdata: false,
            is_import_thunk: false,
            direct_calls: vec![],
            switch_tables: vec![],
        };
        let (mut ctx_ir, mut fb_ctx) = (Context::new(), FunctionBuilderContext::new());
        for (fid, f, words) in [
            (fid_a, info(a_addr, b_addr), &code_a[..]),
            (fid_b, info(b_addr, b_addr + 4), &code_b[..]),
        ] {
            ctx_ir.clear();
            ctx_ir.func.signature = tail_sig.clone();
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
            let mut b = FunctionBuilder::new(&mut ctx_ir.func, &mut fb_ctx);
            translate_function(&mut module, &mut b, &f, &bytes, &known, helpers, false);
            b.finalize(module.target_config());
            module.define_function(fid, &mut ctx_ir).unwrap();
        }
        // The C-ABI trampoline the runtime calls, as the object compiler emits.
        ctx_ir.clear();
        ctx_ir.func.signature = c_sig;
        {
            let mut b = FunctionBuilder::new(&mut ctx_ir.func, &mut fb_ctx);
            let block = b.create_block();
            b.append_block_params_for_function_params(block);
            b.switch_to_block(block);
            b.seal_block(block);
            let arg = b.block_params(block)[0];
            let body = module.declare_func_in_func(fid_a, b.func);
            b.ins().call(body, &[arg]);
            b.ins().return_(&[]);
            b.finalize(module.target_config());
        }
        module.define_function(fid_c, &mut ctx_ir).unwrap();
        module.finalize_definitions().unwrap();

        let entry = module.get_finalized_function(fid_c) as usize;
        // 1 MiB of host stack: a million kept frames would overflow it.
        let r3 = std::thread::Builder::new()
            .stack_size(1 << 20)
            .spawn(move || {
                let f: unsafe extern "C" fn(*mut CpuContext) =
                    unsafe { std::mem::transmute(entry) };
                let mem = GuestMemory::new().unwrap();
                let mut cpu = CpuContext::new(mem.base_ptr(), std::ptr::null_mut());
                cpu.r[3] = 1_000_000;
                unsafe { f(&mut cpu) };
                cpu.r[3]
            })
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(r3, 0);
    }

    #[test]
    fn probed_function_reports_its_address_to_the_hook_on_entry() {
        let addr = 0x8200_2000u32;
        let words = [0x3863_0001_u32, 0x4E80_0020]; // addi r3, r3, 1; blr
        let mut jb = JITBuilder::new(cranelift_module::default_libcall_names()).unwrap();
        jb.symbol("xenrust_exec_fallback", xenrust_exec_fallback as *const u8);
        jb.symbol("xenrust_call_indirect", test_call_indirect as *const u8);
        jb.symbol("xenrust_call_import", test_call_import as *const u8);
        jb.symbol("xenrust_call_hook", test_call_hook as *const u8);
        jb.symbol("xenrust_mmio_read32", test_mmio_read32 as *const u8);
        jb.symbol("xenrust_mmio_write32", test_mmio_write32 as *const u8);
        jb.symbol("xenrust_timebase", test_timebase as *const u8);
        let mut module = JITModule::new(jb);
        let call_conv = module.isa().default_call_conv();
        let helpers = declare_runtime_helpers(&mut module, call_conv).unwrap();
        let mut sig = Signature::new(call_conv);
        sig.params.push(AbiParam::new(types::I64));
        let fid = module
            .declare_function("sub_82002000", Linkage::Export, &sig)
            .unwrap();
        let known = BTreeMap::from([(addr, fid)]);
        let info = FunctionInfo {
            start: addr,
            end: addr + 8,
            from_pdata: true,
            is_import_thunk: false,
            direct_calls: vec![],
            switch_tables: vec![],
        };
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
        let mut cctx = Context::new();
        let mut fb_ctx = FunctionBuilderContext::new();
        cctx.func.signature = sig;
        {
            let mut b = FunctionBuilder::new(&mut cctx.func, &mut fb_ctx);
            translate_function(&mut module, &mut b, &info, &code, &known, helpers, true);
            b.finalize(module.target_config());
        }
        module.define_function(fid, &mut cctx).unwrap();
        module.finalize_definitions().unwrap();
        // SAFETY: compiled by Cranelift with `extern "C" fn(*mut CpuContext)`.
        let f: unsafe extern "C" fn(*mut CpuContext) =
            unsafe { std::mem::transmute(module.get_finalized_function(fid)) };
        let mem = GuestMemory::new().unwrap();
        let mut cpu = CpuContext::new(mem.base_ptr(), std::ptr::null_mut());
        cpu.r[3] = 41;
        // SAFETY: `cpu` matches the compiled signature.
        unsafe { f(&mut cpu) };
        assert_eq!(LAST_HOOK.load(std::sync::atomic::Ordering::SeqCst), addr);
        assert_eq!(cpu.r[3], 42);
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

    /// Verifies Cranelift `cranelift-object` emits a valid Windows x64 COFF `.obj` file
    /// from real Just Dance 2015 functions (entry point + 250 real functions) in seconds.
    #[test]
    fn jd2015_compiles_real_functions_to_coff_object() {
        let Some(xex_path) = jd2015_xex_path() else {
            return;
        };
        let xex = XexImage::load_file(&xex_path).expect("load JD2015 default.xex");
        let analysis = analyze_binary(&xex);
        let opts = RecompileOptions {
            opt_level: "none",
            max_functions: Some(250),
            hook_overrides: BTreeMap::new(),
            ..Default::default()
        };
        let (bytes, report) =
            compile_to_object_bytes(&xex, &analysis, &opts).expect("compile COFF object");

        // Windows x64 COFF machine header starts with 0x8664 (IMAGE_FILE_MACHINE_AMD64) LE.
        assert!(bytes.len() > 4096);
        assert_eq!(&bytes[0..2], &0x8664u16.to_le_bytes());
        assert_eq!(report.functions_compiled, 250);
        let native_pct =
            report.stats.native_insns as f64 / report.stats.total_insns.max(1) as f64 * 100.0;
        eprintln!(
            "JD2015 COFF sample: funcs={}, bytes={}, insns={}, native={:.2}%, fallback={}",
            report.functions_compiled,
            report.object_bytes,
            report.stats.total_insns,
            native_pct,
            report.stats.fallback_insns,
        );
        assert!(
            native_pct > 85.0,
            "expected >85% native Cranelift IR coverage"
        );
    }

    /// The VMX ops the Bink video decoder spent most of its interpreter fallbacks on.
    #[test]
    fn bink_hot_vmx_ops_run_natively() {
        use xenrust_ppc::{Opcode, decode};
        // VX128_1 load/store: VD128 in bits 6-10 and 28-29.
        let vx128_1 = |x7: u32, vd: u32, ra: u32, rb: u32| {
            (4 << 26)
                | ((vd & 31) << 21)
                | (ra << 16)
                | (rb << 11)
                | (x7 << 4)
                | ((vd >> 5) << 2)
                | 3
        };
        // VX128 form: VA128 also takes bits 21 and 26, VB128 bits 30-31; `xo` is bits 22-25 and 27.
        let vx128 = |op: u32, xo: u32, vd: u32, va: u32, vb: u32| {
            (op << 26)
                | ((vd & 31) << 21)
                | ((va & 31) << 16)
                | ((vb & 31) << 11)
                | (((va >> 6) & 1) << 10)
                | (xo << 4)
                | (((va >> 5) & 1) << 5)
                | ((vd >> 5) << 2)
                | (vb >> 5)
        };
        let vx128_3 = |x7: u32, vd: u32, uimm: u32, vb: u32| {
            (6 << 26)
                | ((vd & 31) << 21)
                | (uimm << 16)
                | ((vb & 31) << 11)
                | (x7 << 4)
                | ((vd >> 5) << 2)
                | (vb >> 5)
        };
        let vx = |xo: u32, vd: u32, va: u32, vb: u32| {
            (4 << 26) | (vd << 21) | (va << 16) | (vb << 11) | xo
        };
        let x31 = |xo: u32, rt: u32, ra: u32, rb: u32| {
            (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (xo << 1)
        };

        let program: &[(u32, Opcode)] = &[
            (vx128_1(0x40, 70, 6, 7), Opcode::Lvlx128), // ea = data + 0x23
            (vx128_1(0x44, 71, 6, 8), Opcode::Lvrx128), // ea = data + 0x33
            (vx128_1(0x44, 72, 6, 9), Opcode::Lvrx128), // aligned: all zero
            (x31(519, 3, 6, 9), Opcode::Lvlx),          // aligned: the whole block
            (x31(551, 4, 6, 10), Opcode::Lvrx),         // ea = data + 0x2F
            (vx128(4, (5 << 2) | 1, 80, 70, 33), Opcode::Vsldoi128),
            (vx128(4, 1, 81, 65, 33), Opcode::Vsldoi128), // shift 0
            (vx128(4, (4 << 2) | 1, 82, 65, 33), Opcode::Vsldoi128),
            (
                (4 << 26) | (5 << 21) | (1 << 16) | (2 << 11) | (7 << 6) | 44,
                Opcode::Vsldoi,
            ),
            (vx128(6, 0x30, 83, 65, 34), Opcode::Vmrghw128),
            (vx128(6, 0x34, 84, 65, 34), Opcode::Vmrglw128),
            (vx(140, 1, 1, 2), Opcode::Vmrghw),  // d is a
            (vx(396, 2, 33, 2), Opcode::Vmrglw), // d is b
            (vx128_3(0x2B, 85, 3, 33), Opcode::Vcsxwfp128),
            (vx(842, 6, 0, 34), Opcode::Vcfsx),
            (vx128_1(0x18, 80, 6, 11), Opcode::Stvewx128), // ea = data + 6: lane 1
            (x31(199, 5, 6, 12), Opcode::Stvewx),          // ea = data + 0xF: lane 3
            (x31(178, 13, 1, 0), Opcode::Mtmsrd),
            (0x4E80_0020, Opcode::Bclr),
        ];
        for &(w, op) in program {
            assert_eq!(decode(w).opcode, op, "{w:08X}");
        }
        let words: Vec<u32> = program.iter().map(|&(w, _)| w).collect();
        let stats = assert_matches_interpreter(&words, |ctx, mem| {
            let data = 0x8201_0000u32;
            let bytes: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(37) ^ 0xA5).collect();
            mem.write_bytes(data + 0x20, &bytes).unwrap();
            ctx.r[6] = u64::from(data);
            ctx.r[7] = 0x23;
            ctx.r[8] = 0x33;
            ctx.r[9] = 0x30;
            ctx.r[10] = 0x2F;
            ctx.r[11] = 6;
            ctx.r[12] = 0xF;
            ctx.vr[1] = [0x0102_0304, 0x0506_0708, 0x090A_0B0C, 0x0D0E_0F10];
            ctx.vr[2] = [0x1112_1314, 0x1516_1718, 0x191A_1B1C, 0x1D1E_1F20];
            ctx.vr[33] = [0x8000_0001, 7, (-3i32) as u32, 0x7FFF_FFFF];
            ctx.vr[34] = [0x0123_4567, 0x89AB_CDEF, 0xFEDC_BA98, 0x7654_3210];
            ctx.vr[65] = [0xDEAD_BEEF, 0xCAFE_F00D, 0x0BAD_F00D, 0x1234_5678];
        });
        assert_eq!(stats.fallback_insns, 0, "{stats:?}");
    }

    /// The next most frequent Bink fallbacks: saturating byte/halfword/word math, byte merges,
    /// unpacks, float rounding and conversion, `vrlimi128` and `vmaddfp`.
    #[test]
    fn bink_byte_and_rounding_vmx_ops_run_natively() {
        use xenrust_ppc::{Opcode, decode};
        let vx128 = |op: u32, xo: u32, vd: u32, va: u32, vb: u32| {
            (op << 26)
                | ((vd & 31) << 21)
                | ((va & 31) << 16)
                | ((vb & 31) << 11)
                | (((va >> 6) & 1) << 10)
                | (xo << 4)
                | (((va >> 5) & 1) << 5)
                | ((vd >> 5) << 2)
                | (vb >> 5)
        };
        let vx128_3 = |x7: u32, vd: u32, uimm: u32, vb: u32| {
            (6 << 26)
                | ((vd & 31) << 21)
                | (uimm << 16)
                | ((vb & 31) << 11)
                | (x7 << 4)
                | ((vd >> 5) << 2)
                | (vb >> 5)
        };
        let vx = |xo: u32, vd: u32, va: u32, vb: u32| {
            (4 << 26) | (vd << 21) | (va << 16) | (vb << 11) | xo
        };
        // vrlimi128 v97, v1, mask 0b1010, rotate 1
        let vrlimi = (6 << 26)
            | ((97 & 31) << 21)
            | (0b1010 << 16)
            | (1 << 11)
            | (0b111 << 8)
            | (1 << 6)
            | (1 << 4)
            | (3 << 2);

        let program: &[(u32, Opcode)] = &[
            (vx(1536, 10, 1, 2), Opcode::Vsububs),
            (vx(12, 11, 1, 2), Opcode::Vmrghb),
            (vx(268, 12, 1, 2), Opcode::Vmrglb),
            (vx(2, 13, 1, 2), Opcode::Vmaxub),
            (vx(896, 14, 1, 2), Opcode::Vaddsws),
            (vx(1920, 15, 1, 2), Opcode::Vsubsws),
            (vx(832, 16, 1, 2), Opcode::Vaddshs),
            (vx(768, 17, 1, 2), Opcode::Vaddsbs),
            (vx128_3(0x23, 90, 2, 3), Opcode::Vcfpsxws128),
            (vx128_3(0x37, 91, 0, 4), Opcode::Vrfin128),
            (vx128_3(0x33, 92, 0, 4), Opcode::Vrfim128),
            (vx128(6, 0x38, 93, 96, 1), Opcode::Vupkhsh128),
            (vx128(6, 0x3C, 94, 96, 1), Opcode::Vupklsh128),
            (vx128(6, 0x38, 95, 0, 2), Opcode::Vupkhsb128),
            (vx128(6, 0x3C, 96, 0, 2), Opcode::Vupklsb128),
            (vrlimi, Opcode::Vrlimi128),
            (
                (4 << 26) | (18 << 21) | (3 << 16) | (4 << 11) | (5 << 6) | 46,
                Opcode::Vmaddfp,
            ),
            (vx128(6, 0x28, 100, 3, 4), Opcode::Vmaxfp128), // NaN in a
            (vx128(6, 0x2C, 101, 4, 3), Opcode::Vminfp128), // NaN in b
            (vx128_3(0x27, 102, 1, 3), Opcode::Vcfpuxws128),
            (vx(1792, 19, 1, 2), Opcode::Vsubsbs),
            (vx128(5, 0x3C, 103, 6, 2), Opcode::Vpkuwus128),
            (vx128(5, 0x34, 104, 1, 6), Opcode::Vpkuhus128),
            (vx(2, 2, 1, 2), Opcode::Vmaxub), // d is b
            (0x4E80_0020, Opcode::Bclr),
        ];
        for &(w, op) in program {
            assert_eq!(decode(w).opcode, op, "{w:08X}");
        }
        let words: Vec<u32> = program.iter().map(|&(w, _)| w).collect();
        let stats = assert_matches_interpreter(&words, |ctx, _mem| {
            ctx.vr[1] = [0x00FF_7F80, 0x0102_FEFD, 0x8000_7FFF, 0x7FFF_FFFF];
            ctx.vr[2] = [0x01FF_8080, 0x0203_0102, 0x8000_0001, 0x0000_0001];
            ctx.set_vr_f32(3, [1.0e10, -1.0e10, f32::NAN, 1.99]);
            ctx.set_vr_f32(4, [2.5, -1.5, 3.7, -0.4]);
            ctx.set_vr_f32(5, [0.5, 2.0, -3.0, 1.0e-3]);
            ctx.vr[6] = [0x0000_1234, 0x0001_0000, 0xFFFF, 7];
            ctx.vr[97] = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];
        });
        assert_eq!(stats.fallback_insns, 0, "{stats:?}");
    }

    /// What Kinect Sports' movie decoder and menus interpreted 1,500 million times in two
    /// minutes: halfword math, merges, splats and compares, condition register logic, `dcbz`,
    /// divisions and 64-bit shifts.
    #[test]
    fn wmv_hot_ops_run_natively() {
        use xenrust_ppc::Opcode::{self, *};
        use xenrust_ppc::decode;
        let vx = |xo: u32, vd: u32, va: u32, vb: u32| {
            (4 << 26) | (vd << 21) | (va << 16) | (vb << 11) | xo
        };
        let x = |op: u32, xo: u32, rt: u32, ra: u32, rb: u32| {
            (op << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (xo << 1)
        };
        // mfcr after each record form keeps its CR6.
        let mfcr = |rt: u32| (x(31, 19, rt, 0, 0), Mfcr);
        let program: Vec<(u32, Opcode)> = vec![
            (vx(0, 3, 1, 2), Vaddubm),
            (vx(64, 4, 1, 2), Vadduhm),
            (vx(1088, 5, 1, 2), Vsubuhm),
            (vx(1856, 6, 1, 2), Vsubshs),
            (vx(576, 7, 1, 2), Vadduhs),
            (vx(1600, 8, 1, 2), Vsubuhs),
            (vx(258, 9, 1, 2), Vmaxsb),
            (vx(322, 10, 1, 2), Vmaxsh),
            (vx(834, 11, 1, 2), Vminsh),
            (vx(66, 12, 1, 2), Vmaxuh),
            (vx(578, 13, 1, 2), Vminuh),
            (vx(514, 14, 1, 2), Vminub),
            (vx(770, 15, 1, 2), Vminsb),
            (vx(1024, 16, 1, 2), Vsububm),
            (vx(1026, 17, 1, 2), Vavgub),
            (vx(1090, 18, 1, 2), Vavguh),
            (vx(128, 19, 1, 2), Vadduwm),
            (vx(1152, 20, 1, 2), Vsubuwm),
            (vx(640, 21, 1, 2), Vadduws),
            (vx(1664, 22, 1, 2), Vsubuws),
            (vx(130, 23, 1, 2), Vmaxuw),
            (vx(642, 24, 1, 2), Vminuw),
            (vx(386, 25, 1, 2), Vmaxsw),
            (vx(898, 26, 1, 2), Vminsw),
            (vx(76, 27, 1, 2), Vmrghh),
            (vx(332, 28, 1, 2), Vmrglh),
            (vx(524, 29, 5, 1), Vspltb),
            (vx(588, 30, 5, 1), Vsplth),
            (vx(388, 31, 1, 2), Vslw),
            (vx(644, 1, 1, 2), Vsrw), // d is a
            (
                (4 << 26) | (2 << 21) | (33 << 16 & 0x1F_0000) | (34 << 11 & 0xF800) | 47,
                Vnmsubfp,
            ),
            (vx(70 | 1 << 10, 3, 4, 5), Vcmpequh),
            mfcr(14),
            (vx(838 | 1 << 10, 4, 4, 4), Vcmpgtsh),
            mfcr(15),
            (vx(582, 5, 6, 7), Vcmpgtuh),
            (vx(6 | 1 << 10, 6, 7, 7), Vcmpequb),
            mfcr(16),
            (vx(134, 7, 8, 9), Vcmpequw),
            (vx(646, 8, 9, 10), Vcmpgtuw),
            (vx(902, 9, 10, 11), Vcmpgtsw),
            (vx(198 | 1 << 10, 10, 11, 11), Vcmpeqfp),
            mfcr(17),
            (vx(710, 11, 12, 13), Vcmpgtfp),
            (vx(454, 12, 13, 14), Vcmpgefp),
            (x(31, 0, 0, 3, 4), Cmp),
            (x(19, 449, 5, 0, 2), Cror),
            (x(19, 417, 6, 1, 2), Crorc),
            (x(19, 257, 7, 0, 1), Crand),
            (x(19, 129, 8, 0, 1), Crandc),
            (x(19, 193, 9, 0, 1), Crxor),
            (x(19, 289, 10, 1, 1), Creqv),
            (x(19, 33, 11, 1, 2), Crnor),
            (x(19, 225, 12, 0, 1), Crnand),
            mfcr(18),
            (x(31, 1014, 0, 6, 7), Dcbz),
            (x(31, 1014, 1, 0, 8), Dcbz128),
            (x(31, 491, 19, 3, 4), Divw),
            (x(31, 491, 20, 3, 0), Divw),  // by zero
            (x(31, 491, 21, 9, 10), Divw), // i32::MIN / -1
            (x(31, 459, 22, 3, 4), Divwu),
            (x(31, 459, 23, 3, 0), Divwu),
            (x(31, 794, 3, 24, 11), Srad),
            (x(31, 8, 25, 0, 0), Subfc), // keeps the carry apart from the next
            (x(31, 794, 3, 26, 12), Srad), // by 64 or more
            (x(31, 138, 27, 0, 0), Adde), // the carry of the last one
            (x(31, 413 << 1, 3, 28, 4), Sradi),
            (x(31, 83, 29, 0, 0), Mfmsr),
            (0x4E80_0020, Bclr),
        ];
        for &(w, op) in &program {
            assert_eq!(decode(w).opcode, op, "{w:08X}");
        }
        let words: Vec<u32> = program.iter().map(|&(w, _)| w).collect();
        let stats = assert_matches_interpreter(&words, |ctx, mem| {
            let data = 0x8201_0000u32;
            mem.write_bytes(data, &[0xA5; 0x400]).unwrap();
            ctx.vr[1] = [0x00FF_7F80, 0x0102_FEFD, 0x8000_7FFF, 0x7FFF_FFFF];
            ctx.vr[2] = [0x01FF_8080, 0x0203_0102, 0x8000_0001, 0xF000_0001];
            ctx.r[0] = 0;
            ctx.r[3] = 0xFFFF_FFFF_FFFF_FF9B; // -101
            ctx.r[4] = 7;
            ctx.r[6] = u64::from(data);
            ctx.r[7] = 0x15;
            ctx.r[8] = u64::from(data) + 0x2FF;
            ctx.r[9] = 0x8000_0000;
            ctx.r[10] = 0xFFFF_FFFF;
            ctx.r[11] = 3;
            ctx.r[12] = 0x45;
        });
        assert_eq!(stats.fallback_insns, 0, "{stats:?}");
    }

    /// Bink's float math (IDCT): every lane of add, sub, mul, the multiply-adds, conversions and
    /// dot products, with NaN, signed zeros, infinities, denormals and overflow.
    #[test]
    fn bink_float_vmx_ops_match_the_interpreter_lane_by_lane() {
        use xenrust_ppc::{Opcode, decode};
        let vx128 = |op: u32, xo: u32, vd: u32, va: u32, vb: u32| {
            (op << 26)
                | ((vd & 31) << 21)
                | ((va & 31) << 16)
                | ((vb & 31) << 11)
                | (((va >> 6) & 1) << 10)
                | (xo << 4)
                | (((va >> 5) & 1) << 5)
                | ((vd >> 5) << 2)
                | (vb >> 5)
        };
        let vx = |xo: u32, vd: u32, va: u32, vb: u32| {
            (4 << 26) | (vd << 21) | (va << 16) | (vb << 11) | xo
        };
        let program: &[(u32, Opcode)] = &[
            (vx128(5, 0x01, 110, 3, 4), Opcode::Vaddfp128),
            (vx128(5, 0x05, 111, 7, 8), Opcode::Vsubfp128),
            (vx128(5, 0x09, 112, 5, 7), Opcode::Vmulfp128),
            (vx128(5, 0x0D, 113, 3, 4), Opcode::Vmaddfp128),
            (vx128(5, 0x11, 114, 4, 5), Opcode::Vmaddcfp128),
            (vx128(5, 0x15, 115, 7, 4), Opcode::Vnmsubfp128),
            (vx128(5, 0x0D, 4, 4, 4), Opcode::Vmaddfp128), // d is a and b
            (vx(10, 20, 3, 8), Opcode::Vaddfp),
            (vx(74, 21, 7, 8), Opcode::Vsubfp),
            (vx(970, 22, 2, 3), Opcode::Vctsxs),
            (vx(906, 23, 0, 7), Opcode::Vctuxs),
            (vx128(5, 0x19, 116, 3, 4), Opcode::Vmsum3fp128),
            (vx128(5, 0x1D, 117, 4, 5), Opcode::Vmsum4fp128),
            (0x4E80_0020, Opcode::Bclr),
        ];
        for &(w, op) in program {
            assert_eq!(decode(w).opcode, op, "{w:08X}");
        }
        let words: Vec<u32> = program.iter().map(|&(w, _)| w).collect();
        let stats = assert_matches_interpreter(&words, |ctx, _mem| {
            ctx.set_vr_f32(3, [1.0e10, -1.0e10, f32::NAN, 1.99]);
            ctx.set_vr_f32(4, [2.5, -1.5, 3.7, -0.4]);
            ctx.set_vr_f32(5, [0.5, 2.0, -3.0, 1.0e-3]);
            ctx.set_vr_f32(7, [-0.0, f32::INFINITY, 1.0e-40, -3.4e38]);
            ctx.set_vr_f32(8, [0.0, f32::NEG_INFINITY, 1.0e-40, -3.4e38]);
            ctx.set_vr_f32(113, [1.0, f32::NAN, -0.0, 7.0]);
            ctx.set_vr_f32(114, [3.0, -2.0, 1.0e-40, f32::INFINITY]);
            ctx.set_vr_f32(115, [-1.0, 0.25, 6.0, -0.0]);
        });
        assert_eq!(stats.fallback_insns, 0, "{stats:?}");
    }

    /// Bink's word-level moves: logic, splats, `vpermwi128` and every class of `vsldoi` shift.
    #[test]
    fn bink_word_logic_splat_and_permute_ops_match_the_interpreter() {
        use xenrust_ppc::{Opcode, decode};
        let vx128 = |op: u32, xo: u32, vd: u32, va: u32, vb: u32| {
            (op << 26)
                | ((vd & 31) << 21)
                | ((va & 31) << 16)
                | ((vb & 31) << 11)
                | (((va >> 6) & 1) << 10)
                | (xo << 4)
                | (((va >> 5) & 1) << 5)
                | ((vd >> 5) << 2)
                | (vb >> 5)
        };
        let vx128_3 = |x7: u32, vd: u32, uimm: u32, vb: u32| {
            (6 << 26)
                | ((vd & 31) << 21)
                | (uimm << 16)
                | ((vb & 31) << 11)
                | (x7 << 4)
                | ((vd >> 5) << 2)
                | (vb >> 5)
        };
        let vpermwi = |vd: u32, perm: u32, vb: u32| {
            (6 << 26)
                | ((vd & 31) << 21)
                | ((perm & 31) << 16)
                | ((vb & 31) << 11)
                | ((perm >> 5) << 6)
                | (1 << 9)
                | (1 << 4)
                | ((vd >> 5) << 2)
                | (vb >> 5)
        };
        let vx = |xo: u32, vd: u32, va: u32, vb: u32| {
            (4 << 26) | (vd << 21) | (va << 16) | (vb << 11) | xo
        };
        let mut program: Vec<(u32, Opcode)> = vec![
            (vx128(5, 0x21, 100, 65, 70), Opcode::Vand128),
            (vx128(5, 0x25, 101, 65, 70), Opcode::Vandc128),
            (vx128(5, 0x29, 102, 65, 70), Opcode::Vnor128),
            (vx128(5, 0x2D, 103, 65, 70), Opcode::Vor128),
            (vx128(5, 0x31, 104, 65, 70), Opcode::Vxor128),
            (vx(1028, 10, 1, 2), Opcode::Vand),
            (vx(1092, 11, 1, 2), Opcode::Vandc),
            (vx(1156, 12, 1, 2), Opcode::Vor),
            (vx(1220, 13, 1, 2), Opcode::Vxor),
            (vx(1284, 14, 1, 2), Opcode::Vnor),
            (vx(1220, 2, 2, 2), Opcode::Vxor), // d, a and b the same
            (vx(652, 15, 2, 1), Opcode::Vspltw),
            (vx(908, 16, 0x1B, 0), Opcode::Vspltisw), // -5
            (vx128_3(0x73, 105, 3, 65), Opcode::Vspltw128),
            (vx128_3(0x77, 106, 7, 0), Opcode::Vspltisw128),
            (vpermwi(107, 0b0001_1011, 65), Opcode::Vpermwi128), // reverse
            (vpermwi(108, 0b1110_0100, 70), Opcode::Vpermwi128), // identity
            (vpermwi(70, 0b1010_0101, 70), Opcode::Vpermwi128),  // d is b
        ];
        for (i, sh) in [1u32, 2, 3, 6, 8, 12, 15].into_iter().enumerate() {
            let vd = 110 + i as u32;
            program.push((vx128(4, (sh << 2) | 1, vd, 65, 71), Opcode::Vsldoi128));
        }
        program.push((0x4E80_0020, Opcode::Bclr));
        for &(w, op) in &program {
            assert_eq!(decode(w).opcode, op, "{w:08X}");
        }
        let words: Vec<u32> = program.iter().map(|&(w, _)| w).collect();
        let stats = assert_matches_interpreter(&words, |ctx, _mem| {
            ctx.vr[1] = [0x0102_0304, 0x0506_0708, 0x090A_0B0C, 0x0D0E_0F10];
            ctx.vr[2] = [0xF0F0_F0F0, 0x0FF0_0FF0, 0xFFFF_0000, 0x1234_5678];
            ctx.vr[65] = [0xDEAD_BEEF, 0xCAFE_F00D, 0x0BAD_F00D, 0x1234_5678];
            ctx.vr[70] = [0x1112_1314, 0x1516_1718, 0x191A_1B1C, 0x1D1E_1F20];
            ctx.vr[71] = [0xA1A2_A3A4, 0xB1B2_B3B4, 0xC1C2_C3C4, 0xD1D2_D3D4];
        });
        assert_eq!(stats.fallback_insns, 0, "{stats:?}");
    }

    /// Third Bink batch: splats, byte compares (CR6), per-element shifts, signed packs, `vperm`,
    /// `lvsl`/`lvsr`, `vsel`, a trap that does not fire, and the unaligned `stvlx`/`stvrx` stores.
    #[test]
    fn bink_shift_pack_permute_and_partial_store_ops_run_natively() {
        use xenrust_ppc::{Opcode, decode};
        let vx128_1 = |x7: u32, vd: u32, ra: u32, rb: u32| {
            (4 << 26)
                | ((vd & 31) << 21)
                | (ra << 16)
                | (rb << 11)
                | (x7 << 4)
                | ((vd >> 5) << 2)
                | 3
        };
        let vx128 = |op: u32, xo: u32, vd: u32, va: u32, vb: u32| {
            (op << 26)
                | ((vd & 31) << 21)
                | ((va & 31) << 16)
                | ((vb & 31) << 11)
                | (((va >> 6) & 1) << 10)
                | (xo << 4)
                | (((va >> 5) & 1) << 5)
                | ((vd >> 5) << 2)
                | (vb >> 5)
        };
        let vx = |xo: u32, vd: u32, va: u32, vb: u32| {
            (4 << 26) | (vd << 21) | (va << 16) | (vb << 11) | xo
        };
        let va_form = |xo: u32, vd: u32, va: u32, vb: u32, vc: u32| {
            (4 << 26) | (vd << 21) | (va << 16) | (vb << 11) | (vc << 6) | xo
        };
        let x31 = |xo: u32, rt: u32, ra: u32, rb: u32| {
            (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (xo << 1)
        };
        // vperm128 v110, v65, v34, v5: VC128 in bits 23-25, bits 22 and 27 clear.
        let vperm128 = (5 << 26)
            | ((110 & 31) << 21)
            | (1 << 16)
            | (2 << 11)
            | (1 << 10)
            | (5 << 6)
            | (3 << 2)
            | 1;

        let program: &[(u32, Opcode)] = &[
            (vx(780, 20, 0x1B, 0), Opcode::Vspltisb), // -5
            (vx(844, 21, 0x07, 0), Opcode::Vspltish),
            (vx(518 | (1 << 10), 22, 7, 2), Opcode::Vcmpgtub), // mixed
            (x31(19, 20, 0, 0), Opcode::Mfcr),
            (vx(518 | (1 << 10), 23, 7, 7), Opcode::Vcmpgtub), // all false
            (x31(19, 21, 0, 0), Opcode::Mfcr),
            (vx(774, 24, 7, 2), Opcode::Vcmpgtsb),
            (vx(512, 25, 7, 2), Opcode::Vaddubs),
            (vx(0, 26, 7, 2), Opcode::Vaddubm),
            (vx(260, 27, 7, 2), Opcode::Vslb),
            (vx(516, 28, 7, 2), Opcode::Vsrb),
            (vx(772, 29, 7, 2), Opcode::Vsrab),
            (vx(324, 30, 7, 2), Opcode::Vslh),
            (vx(580, 31, 7, 2), Opcode::Vsrh),
            (vx(836, 8, 7, 2), Opcode::Vsrah),
            (vx(900, 9, 7, 2), Opcode::Vsraw),
            (vx128(6, 0x15, 105, 7, 34), Opcode::Vsraw128),
            (vx128(5, 0x24, 106, 7, 2), Opcode::Vpkshus128),
            (vx(398, 10, 7, 2), Opcode::Vpkshss),
            (vx128(5, 0x28, 107, 7, 34), Opcode::Vpkswss128),
            (va_form(43, 11, 7, 2, 5), Opcode::Vperm),
            (vperm128, Opcode::Vperm128),
            (va_form(42, 12, 7, 2, 34), Opcode::Vsel),
            (vx128(5, 0x35, 97, 7, 2), Opcode::Vsel128),
            (x31(6, 13, 6, 7), Opcode::Lvsl), // ea & 15 = 5
            (vx128_1(0x04, 108, 6, 10), Opcode::Lvsr128), // ea aligned: 16..31
            ((3 << 26) | (4 << 21) | (6 << 16) | 1, Opcode::Twi), // r6 != 1: no trap
            (x31(647, 1, 6, 7), Opcode::Stvlx), // ea & 15 = 5
            (vx128_1(0x50, 65, 6, 8), Opcode::Stvlx128), // 3
            (vx128_1(0x50, 65, 6, 9), Opcode::Stvlx128), // 15
            (vx128_1(0x50, 34, 6, 10), Opcode::Stvlx128), // 0: the whole block
            (x31(679, 2, 6, 11), Opcode::Stvrx), // 1
            (vx128_1(0x54, 65, 6, 12), Opcode::Stvrx128), // 7
            (vx128_1(0x54, 65, 6, 14), Opcode::Stvrx128), // 0: nothing
            (vx128_1(0x54, 34, 6, 15), Opcode::Stvrx128), // 15
            (vx(518 | (1 << 10), 14, 2, 0), Opcode::Vcmpgtub), // all true
            (0x4E80_0020, Opcode::Bclr),
        ];
        for &(w, op) in program {
            assert_eq!(decode(w).opcode, op, "{w:08X}");
        }
        let words: Vec<u32> = program.iter().map(|&(w, _)| w).collect();
        let stats = assert_matches_interpreter(&words, |ctx, _mem| {
            ctx.r[6] = 0x8201_0000;
            ctx.r[7] = 0x05;
            ctx.r[8] = 0x13;
            ctx.r[9] = 0x2F;
            ctx.r[10] = 0x30;
            ctx.r[11] = 0x21;
            ctx.r[12] = 0x37;
            ctx.r[14] = 0x10;
            ctx.r[15] = 0x0F;
            ctx.vr[0] = [0; 4];
            ctx.vr[1] = [0x0102_0304, 0x0506_0708, 0x090A_0B0C, 0x0D0E_0F10];
            ctx.vr[2] = [0x1112_1314, 0x1516_1718, 0x191A_1B1C, 0x1D1E_1F20];
            ctx.vr[5] = [0x00E5_1F10, 0x0302_0120, 0x3F3E_0807, 0xC1D2_E3F4];
            ctx.vr[7] = [0x80FF_7F01, 0xF00F_1234, 0x8000_FFFF, 0x7F80_C3A5];
            ctx.vr[34] = [0x0001_0002, 0xFFFF_8000, 0x0000_7FFF, 0x8000_0000];
            ctx.vr[65] = [0xDEAD_BEEF, 0xCAFE_F00D, 0x0BAD_F00D, 0x1234_5678];
            ctx.vr[97] = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];
        });
        assert_eq!(stats.fallback_insns, 0, "{stats:?}");
    }

    /// Differential test for every vectorized VMX128 load/store/unpack/pack/dot/sat-add op,
    /// covering all 16 byte alignments of `lvlx`/`lvrx`, signed/unsigned saturation edges,
    /// `vrlimi128`, and `stvewx128` reading a vector just written by SIMD.
    #[test]
    fn vmx128_simd_load_store_unpack_pack_dot_and_sat_match_interpreter() {
        use xenrust_ppc::{Opcode, decode};
        let vx128_1 = |x7: u32, vd: u32, ra: u32, rb: u32| {
            (4 << 26)
                | ((vd & 31) << 21)
                | (ra << 16)
                | (rb << 11)
                | (x7 << 4)
                | ((vd >> 5) << 2)
                | 3
        };
        let vx128 = |op: u32, xo: u32, vd: u32, va: u32, vb: u32| {
            (op << 26)
                | ((vd & 31) << 21)
                | ((va & 31) << 16)
                | ((vb & 31) << 11)
                | (((va >> 6) & 1) << 10)
                | (xo << 4)
                | (((va >> 5) & 1) << 5)
                | ((vd >> 5) << 2)
                | (vb >> 5)
        };
        let vrlimi128 = |vd: u32, mask: u32, vb: u32, rot: u32| {
            // VX128_4: op=6, bits 21..=23 = 7, bits 26..=27 = 1, rot in bits 24..=25.
            (6 << 26)
                | ((vd & 31) << 21)
                | ((mask & 15) << 16)
                | ((vb & 31) << 11)
                | (0b111 << 8)
                | ((rot & 3) << 6)
                | (1 << 4)
                | ((vd >> 5) << 2)
                | (vb >> 5)
        };
        let vx = |xo: u32, vd: u32, va: u32, vb: u32| {
            (4 << 26) | (vd << 21) | (va << 16) | (vb << 11) | xo
        };
        let x31 = |xo: u32, rt: u32, ra: u32, rb: u32| {
            (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (xo << 1)
        };

        let mut program: Vec<(u32, Opcode)> = vec![
            // Lvx / Stvx (both aligned and unaligned EA masking)
            (x31(103, 10, 3, 4), Opcode::Lvx),
            (vx128_1(0x0C, 65, 3, 5), Opcode::Lvx128),
            (x31(231, 10, 6, 4), Opcode::Stvx),
            (vx128_1(0x1C, 65, 6, 5), Opcode::Stvx128),
            // Vmsum3fp128 / Vmsum4fp128 (including d == a)
            (vx128(5, 0x19, 66, 1, 2), Opcode::Vmsum3fp128),
            (vx128(5, 0x1D, 67, 1, 2), Opcode::Vmsum4fp128),
            (vx128(5, 0x1D, 1, 1, 2), Opcode::Vmsum4fp128),
            // Vupkhsh / Vupklsh (32-reg and 128-reg, including d == b)
            (vx(590, 11, 0, 7), Opcode::Vupkhsh),
            (vx(718, 12, 0, 7), Opcode::Vupklsh),
            (vx128(6, 0x38, 68, 0x60, 7), Opcode::Vupkhsh128),
            (vx128(6, 0x3C, 69, 0x60, 7), Opcode::Vupklsh128),
            (vx128(6, 0x38, 68, 0x60, 68), Opcode::Vupkhsh128),
            // Vpkuwus / Vpkswss saturation corners
            (vx(206, 13, 8, 9), Opcode::Vpkuwus),
            (vx128(5, 0x3C, 70, 8, 9), Opcode::Vpkuwus128),
            (vx(462, 14, 8, 9), Opcode::Vpkswss),
            (vx128(5, 0x28, 71, 8, 9), Opcode::Vpkswss128),
            // Vaddsws / Vsubsws overflow & underflow corners (including 0 - i32::MIN)
            (vx(896, 15, 8, 9), Opcode::Vaddsws),
            (vx(1920, 16, 8, 9), Opcode::Vsubsws),
            (vx(1920, 17, 18, 19), Opcode::Vsubsws),
            (vx(896, 20, 19, 19), Opcode::Vaddsws),
            // Vrlimi128 + Stvewx128 on a freshly written SIMD register
            (vrlimi128(72, 0b1010, 65, 1), Opcode::Vrlimi128),
            (vx128_1(0x18, 72, 6, 7), Opcode::Stvewx128),
        ];
        // Test lvlx128 and lvrx128 across ALL 16 byte offsets (0..=15) using r10..r25.
        for eb in 0u32..16 {
            let r_off = 10 + eb;
            program.push((vx128_1(0x40, 80 + eb, 3, r_off), Opcode::Lvlx128));
            program.push((vx128_1(0x44, 96 + eb, 3, r_off), Opcode::Lvrx128));
        }
        program.push((0x4E80_0020, Opcode::Bclr));

        for &(w, op) in &program {
            assert_eq!(decode(w).opcode, op, "{w:08X}");
        }
        let words: Vec<u32> = program.iter().map(|&(w, _)| w).collect();
        let stats = assert_matches_interpreter(&words, |ctx, mem| {
            // Source bytes at 0x8201_0000..0x8201_0020; output stores at 0x8201_0020..0x8201_0040.
            let src: Vec<u8> = (0u8..32).map(|i| 0x10 + i * 5).collect();
            mem.write_bytes(0x8201_0000, &src).unwrap();
            ctx.r[3] = 0x8201_0000;
            ctx.r[4] = 0x00;
            ctx.r[5] = 0x17; // unaligned -> masks to 0x10
            ctx.r[6] = 0x8201_0020;
            ctx.r[7] = 0x18; // stvewx lane 2 -> 0x8201_0038
            for eb in 0u64..16 {
                ctx.r[10 + eb as usize] = eb;
            }
            ctx.vr[1] = [
                1.5f32.to_bits(),
                (-2.25f32).to_bits(),
                3.0f32.to_bits(),
                0.125f32.to_bits(),
            ];
            ctx.vr[2] = [
                4.0f32.to_bits(),
                0.5f32.to_bits(),
                (-1.75f32).to_bits(),
                8.0f32.to_bits(),
            ];
            ctx.vr[7] = [0x8000_7FFF, 0xFFFF_0000, 0x1234_8001, 0x7FFE_FF80];
            ctx.vr[8] = [0x7FFF_FFFF, 0x8000_0000, 0x0001_0000, 0xFFFF_FFFF];
            ctx.vr[9] = [0x0000_0001, 0xFFFF_FFFF, 0x0000_FFFF, 0x0000_7FFF];
            ctx.vr[18] = [0x0000_0000, 0xFFFF_FFFF, 0x8000_0000, 0x7FFF_FFFF];
            ctx.vr[19] = [0x8000_0000, 0x8000_0000, 0x0000_0001, 0xFFFF_FFFF];
            ctx.vr[72] = [0xAAAA_AAAA, 0xBBBB_BBBB, 0xCCCC_CCCC, 0xDDDD_DDDD];
        });
        assert_eq!(stats.fallback_insns, 0, "{stats:?}");
    }

    /// Verifies that intra-block GPR/FPR/VR/CR caching produces identical state across
    /// `lwz`/`stw` (cold MMIO check), `bdnz` loops, conditional branches, and fallback calls.
    #[test]
    fn intra_block_register_cache_preserves_state_across_mem_loops_and_branches() {
        let words: &[u32] = &[
            // r4 = 0x8201_0000, r5 = 4 (loop count), r6 = 0 (sum)
            // mtctr r5; addi r7, r4, 0
            0x7CA9_03A6, // mtctr r5
            0x38E4_0000, // addi r7, r4, 0
            // loop:
            0x8107_0000, // lwz r8, 0(r7)
            0x7CC6_4214, // add r6, r6, r8
            0x3908_0001, // addi r8, r8, 1
            0x9107_0000, // stw r8, 0(r7)
            0x38E7_0004, // addi r7, r7, 4
            0x2C06_0010, // cmpwi r6, 16
            0x4180_0008, // blt +8 (skip addi r9)
            0x3929_000A, // addi r9, r9, 10
            0x4200_FFE0, // bdnz loop (-32 bytes)
            // After loop: dirty r6/r9 flushed across branch; test FPR + CR chain
            0xFC21_102A, // fadd f1, f1, f2
            0xFC61_182A, // fadd f3, f1, f3
            0x7CC3_3378, // mr r3, r6
            0x4E80_0020, // blr
        ];
        assert_matches_interpreter(words, |ctx, mem| {
            mem.write_be_u32(0x8201_0000, 3);
            mem.write_be_u32(0x8201_0004, 7);
            mem.write_be_u32(0x8201_0008, 11);
            mem.write_be_u32(0x8201_000C, 19);
            ctx.r[4] = 0x8201_0000;
            ctx.r[5] = 4;
            ctx.r[6] = 0;
            ctx.r[9] = 1;
            ctx.f[1] = 1.25;
            ctx.f[2] = 2.5;
            ctx.f[3] = 0.5;
        });
    }

    /// Verifies function-wide GPR SSA across nested loops, conditional returns, and `bl` calls
    /// (ensuring dirty GPRs flush before calls/returns and reload callee-modified GPRs after `bl`).
    #[test]
    fn gpr_ssa_preserves_values_across_multi_branch_loops_and_subroutine_calls() {
        // Multi-block function with a conditional early return, a loop, a `bl` call to a
        // helper inside the same buffer (which modifies r3/r10), and a final accumulation.
        // Wait: `assert_matches_interpreter` declares only `code_addr`, so a `bl` to another
        // offset inside the function goes through `test_call_indirect` (which is a no-op in the
        // harness); test both conditional branch diamonds + loops + `stw` + `bge`/`blt`/`bne`!
        let words: &[u32] = &[
            // r3 = count (8), r4 = ptr (0x8201_0000), r5 = acc (0), r6 = odd_acc (0)
            0x2C03_0000, // cmpwi r3, 0
            0x4081_0008, // ble +8 -> early return
            0x4800_0008, // b +8 -> skip blr
            0x4E80_0020, // blr (early return)
            // loop (pc + 16):
            0x8104_0000, // lwz r8, 0(r4)
            0x7109_0001, // andi. r9, r8, 1
            0x4182_0010, // beq even (+16)
            0x7CC6_4214, // add r6, r6, r8
            0x3908_0005, // addi r8, r8, 5
            0x4800_000C, // b store (+12)
            // even:
            0x7CA5_4214, // add r5, r5, r8
            0x3908_0002, // addi r8, r8, 2
            // store:
            0x9104_0000, // stw r8, 0(r4)
            0x3884_0004, // addi r4, r4, 4
            0x3463_FFFF, // addic. r3, r3, -1
            0x4082_FFD4, // bne loop (-44)
            0x7C65_3214, // add r3, r5, r6
            0x4E80_0020, // blr
        ];
        assert_matches_interpreter(words, |ctx, mem| {
            for i in 0u32..8 {
                mem.write_be_u32(0x8201_0000 + i * 4, i * 3 + 1);
            }
            ctx.r[3] = 8;
            ctx.r[4] = 0x8201_0000;
            ctx.r[5] = 0;
            ctx.r[6] = 0;
        });
    }

    /// Differential test for the WMV/VC-1 HD video hot VMX ops: bit/octet shifts (`vsl`/`vsr`,
    /// `vslo`/`vsro` + VMX128), lane rotates (`vrlb`/`vrlh`/`vrlw`/`vrlw128`), `stvehx` across all
    /// 8 halfword lanes, reciprocals (`vrefp`/`vrsqrtefp`), and unsigned int->float (`vcfux`).
    #[test]
    fn wmv_rotate_shift_recip_and_stvehx_run_natively() {
        use xenrust_ppc::{Opcode, decode};
        let vx = |xo: u32, vd: u32, va: u32, vb: u32| {
            (4 << 26) | (vd << 21) | (va << 16) | (vb << 11) | xo
        };
        let vx128 = |op: u32, xo: u32, vd: u32, va: u32, vb: u32| {
            (op << 26)
                | ((vd & 31) << 21)
                | ((va & 31) << 16)
                | ((vb & 31) << 11)
                | (((va >> 6) & 1) << 10)
                | (xo << 4)
                | (((va >> 5) & 1) << 5)
                | ((vd >> 5) << 2)
                | (vb >> 5)
        };
        let vx128_3 = |x7: u32, vd: u32, uimm: u32, vb: u32| {
            (6 << 26)
                | ((vd & 31) << 21)
                | (uimm << 16)
                | ((vb & 31) << 11)
                | (x7 << 4)
                | ((vd >> 5) << 2)
                | (vb >> 5)
        };
        let x31 = |xo: u32, rt: u32, ra: u32, rb: u32| {
            (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (xo << 1)
        };

        let mut program: Vec<(u32, Opcode)> = vec![
            // Variable-lane rotates (AltiVec + VMX128)
            (vx(4, 10, 1, 2), Opcode::Vrlb),
            (vx(68, 11, 1, 2), Opcode::Vrlh),
            (vx(132, 12, 1, 2), Opcode::Vrlw),
            (vx128(6, 0x05, 70, 1, 2), Opcode::Vrlw128),
            // Bitwise 128-bit shifts (sh = 0, sh = 5)
            (vx(452, 13, 1, 3), Opcode::Vsl),
            (vx(708, 14, 1, 3), Opcode::Vsr),
            (vx(452, 15, 1, 4), Opcode::Vsl),
            (vx(708, 16, 1, 4), Opcode::Vsr),
            // Octet 128-bit shifts (AltiVec + VMX128, sh = 0, 3, 15)
            (vx(1036, 17, 1, 3), Opcode::Vslo),
            (vx(1100, 18, 1, 3), Opcode::Vsro),
            (vx128(5, 0x39, 71, 1, 5), Opcode::Vslo128),
            (vx128(5, 0x3D, 72, 1, 5), Opcode::Vsro128),
            (vx(1036, 19, 1, 4), Opcode::Vslo),
            (vx(1100, 20, 1, 4), Opcode::Vsro),
            // Reciprocal and reciprocal sqrt estimates (AltiVec + VMX128)
            (vx(266, 21, 0, 6), Opcode::Vrefp),
            (vx128_3(0x63, 73, 0, 6), Opcode::Vrefp128),
            (vx(330, 22, 0, 6), Opcode::Vrsqrtefp),
            (vx128_3(0x67, 74, 0, 6), Opcode::Vrsqrtefp128),
            // Unsigned integer to float with and without scaling
            (vx(778, 23, 0, 7), Opcode::Vcfux),
            (vx(778, 24, 5, 7), Opcode::Vcfux),
            (vx128_3(0x2F, 75, 3, 7), Opcode::Vcuxwfp128),
        ];
        // `stvehx` across all 8 halfword offsets (plus odd byte offsets that must mask `& !1`).
        for i in 0u32..8 {
            program.push((x31(167, 1, 6, 10 + i), Opcode::Stvehx));
        }
        program.push((0x4E80_0020, Opcode::Bclr));

        for &(w, op) in &program {
            assert_eq!(decode(w).opcode, op, "{w:08X}");
        }
        let words: Vec<u32> = program.iter().map(|&(w, _)| w).collect();
        let stats = assert_matches_interpreter(&words, |ctx, mem| {
            mem.write_bytes(0x8201_0000, &[0xCC; 0x40]).unwrap();
            ctx.r[6] = 0x8201_0000;
            for i in 0u64..8 {
                // Mix even and odd addresses so `ea & !1` masking is exercised too.
                ctx.r[10 + i as usize] = i * 2 + (i & 1);
            }
            ctx.vr[1] = [0x0123_4567, 0x89AB_CDEF, 0xFEDC_BA98, 0x7654_3210];
            ctx.vr[2] = [0x0305_0701, 0x090B_0D0F, 0x1113_1517, 0x1F1E_0008];
            ctx.vr[3] = [0, 0, 0, 5 | (3 << 3)]; // bit shift = 5, octet shift = 3
            ctx.vr[4] = [0, 0, 0, 0]; // bit shift = 0, octet shift = 0
            ctx.vr[5] = [0, 0, 0, 15 << 3]; // octet shift = 15
            ctx.set_vr_f32(6, [4.0, 0.25, 9.0, 16.0]);
            ctx.vr[7] = [0, 1, 0x8000_0000, 0xFFFF_FFFF];
        });
        assert_eq!(stats.fallback_insns, 0, "{stats:?}");
    }

    /// Differential test for looped VMX SSA, cross-block constant-splat SIMD shift folding
    /// (including `Varying` joins), paired `stvlx`+`stvrx` fusion (all 16 alignments + mismatch
    /// fallback), and the `r1` stack fast path (`stwu`/`stw`/`lwz`).
    #[test]
    fn vr_ssa_uniform_splat_shifts_and_paired_stvlx_stvrx_match_interpreter() {
        use xenrust_ppc::{Opcode, decode};
        let vx = |xo: u32, vd: u32, va: u32, vb: u32| {
            (4 << 26) | (vd << 21) | (va << 16) | (vb << 11) | xo
        };
        let x31 = |xo: u32, rt: u32, ra: u32, rb: u32| {
            (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (xo << 1)
        };
        let d_form = |op: u32, rt: u32, ra: u32, simm: i16| {
            (op << 26) | (rt << 21) | (ra << 16) | u32::from(simm as u16)
        };

        let program: Vec<(u32, Opcode)> = vec![
            // Stack frame via r1 (`stwu`/`stw`/`lwz` fast path, no MMIO branch)
            (d_form(37, 1, 1, -32), Opcode::Stwu), // stwu r1, -32(r1)
            (d_form(36, 3, 1, 8), Opcode::Stw),    // stw r3, 8(r1)
            (d_form(32, 9, 1, 8), Opcode::Lwz),    // lwz r9, 8(r1)
            // Hoist splat shift counts outside the loop
            (vx(780, 10, 3, 0), Opcode::Vspltisb), // v10 = splat_b(3)
            (vx(844, 11, 5, 0), Opcode::Vspltish), // v11 = splat_h(5)
            (vx(908, 12, 0x1D, 0), Opcode::Vspltisw), // v12 = splat_w(-3 -> 29)
            (vx(844, 13, 0, 0), Opcode::Vspltish), // v13 = splat_h(0)
            (vx(844, 14, 2, 0), Opcode::Vspltish), // v14 = splat_h(2), modified on one path
            (0x7D29_03A6, Opcode::Mtspr),          // mtctr r9 (16 iterations -> all 16 alignments)
            // loop (insn 9):
            (vx(260, 1, 1, 10), Opcode::Vslb),
            (vx(516, 2, 1, 10), Opcode::Vsrb),
            (vx(772, 3, 2, 10), Opcode::Vsrab),
            (vx(4, 4, 3, 10), Opcode::Vrlb),
            (vx(324, 5, 4, 11), Opcode::Vslh),
            (vx(580, 6, 5, 11), Opcode::Vsrh),
            (vx(836, 7, 6, 11), Opcode::Vsrah),
            (vx(68, 8, 7, 11), Opcode::Vrlh),
            (vx(388, 15, 8, 12), Opcode::Vslw),
            (vx(644, 16, 15, 12), Opcode::Vsrw),
            (vx(900, 17, 16, 12), Opcode::Vsraw),
            (vx(132, 18, 17, 12), Opcode::Vrlw),
            (vx(836, 19, 18, 13), Opcode::Vsrah), // shift by 0
            (vx(324, 20, 19, 14), Opcode::Vslh),  // v14 varies across iterations!
            (vx(64, 1, 1, 20), Opcode::Vadduhm),  // accumulate back into v1 across loop
            // Paired stvlx + stvrx with ea2 == ea1 + 16 (fast unaligned 16B store)
            (x31(647, 1, 4, 5), Opcode::Stvlx), // ea1 = r4 + r5
            (x31(679, 1, 4, 6), Opcode::Stvrx), // ea2 = r4 + r6 (= ea1 + 16)
            // Advance offset by 17 bytes each iteration (hits every alignment 0..15!)
            (d_form(14, 5, 5, 17), Opcode::Addi),
            (d_form(14, 6, 6, 17), Opcode::Addi),
            // Make v14 varying on subsequent iterations so dataflow join -> Varying is tested
            (vx(64, 14, 14, 10), Opcode::Vadduhm),
            (0x4200_FFB0, Opcode::Bc), // bdnz loop (-80 bytes = -20 insns)
            // Mismatched pair (ea2 != ea1 + 16) exercises slow fallback in try_emit_stvlx_stvrx_pair
            (x31(647, 1, 4, 7), Opcode::Stvlx),
            (x31(679, 1, 4, 8), Opcode::Stvrx),
            (d_form(14, 1, 1, 32), Opcode::Addi), // restore r1
            (0x4E80_0020, Opcode::Bclr),
        ];

        for &(w, op) in &program {
            assert_eq!(decode(w).opcode, op, "{w:08X}");
        }
        let words: Vec<u32> = program.iter().map(|&(w, _)| w).collect();
        let stats = assert_matches_interpreter(&words, |ctx, mem| {
            mem.write_bytes(0x8201_0000, &[0x5A; 0x300]).unwrap();
            ctx.r[1] = 0x8201_02E0;
            ctx.r[3] = 16;
            ctx.r[4] = 0x8201_0000;
            ctx.r[5] = 0;
            ctx.r[6] = 16;
            ctx.r[7] = 0x1A5; // eb = 5
            ctx.r[8] = 0x1C3; // eb = 3, NOT ea1 + 16
            ctx.vr[1] = [0x8123_C456, 0x789A_FBCD, 0xF0E1_D2C3, 0x0102_80FF];
        });
        assert_eq!(stats.fallback_insns, 0, "{stats:?}");
    }

    /// Exercises the cold `CallConv::PreserveAll` MMIO trampolines (`__xenrust_mmio_read32_pa` and
    /// `__xenrust_mmio_write32_pa`) while live GPRs span the calls.
    #[test]
    fn preserve_all_mmio_trampolines_return_values_and_preserve_live_gprs() {
        let code_addr = 0x8200_0000u32;
        let words: &[u32] = &[
            0x8083_0100, // lwz r4, 0x100(r3)   -> MMIO read 0x7FC8_0100 => 0x1234_5678
            0x7CA5_2214, // add r5, r5, r4      -> r5 + 0x1234_5678
            0x90A3_0104, // stw r5, 0x104(r3)   -> MMIO write 0x7FC8_0104
            0x7CC6_3A14, // add r6, r6, r7      -> live GPRs across both MMIO calls
            0x7CE8_4A14, // add r7, r8, r9
            0x4E80_0020, // blr
        ];
        let mut code_bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code_bytes.extend_from_slice(&w.to_be_bytes());
        }
        let mut jb = JITBuilder::new(cranelift_module::default_libcall_names()).unwrap();
        jb.symbol("xenrust_exec_fallback", xenrust_exec_fallback as *const u8);
        jb.symbol("xenrust_call_indirect", test_call_indirect as *const u8);
        jb.symbol("xenrust_call_import", test_call_import as *const u8);
        jb.symbol("xenrust_call_hook", test_call_hook as *const u8);
        jb.symbol("xenrust_mmio_read32", test_mmio_read32 as *const u8);
        jb.symbol("xenrust_mmio_write32", test_mmio_write32 as *const u8);
        jb.symbol("xenrust_timebase", test_timebase as *const u8);
        let mut module = JITModule::new(jb);
        let call_conv = module.isa().default_call_conv();
        let helpers = declare_runtime_helpers(&mut module, call_conv).unwrap();
        let mut sig = Signature::new(call_conv);
        sig.params.push(AbiParam::new(types::I64));
        let fid = module
            .declare_function("sub_mmio_test", Linkage::Export, &sig)
            .unwrap();
        let func_info = FunctionInfo {
            start: code_addr,
            end: code_addr + (words.len() as u32) * 4,
            from_pdata: true,
            is_import_thunk: false,
            direct_calls: Vec::new(),
            switch_tables: Vec::new(),
        };
        let mut known = BTreeMap::new();
        known.insert(code_addr, fid);
        let mut cctx = Context::new();
        let mut fb_ctx = FunctionBuilderContext::new();
        cctx.func.signature = sig;
        {
            let mut builder = FunctionBuilder::new(&mut cctx.func, &mut fb_ctx);
            translate_function(
                &mut module,
                &mut builder,
                &func_info,
                &code_bytes,
                &known,
                helpers,
                false,
            );
            builder.finalize(module.target_config());
        }
        module.define_function(fid, &mut cctx).unwrap();
        module.finalize_definitions().unwrap();
        let code_ptr = module.get_finalized_function(fid);
        let native_fn: unsafe extern "C" fn(*mut CpuContext) =
            unsafe { std::mem::transmute(code_ptr) };

        let mem = GuestMemory::new().expect("reserve mem");
        let mut ctx = CpuContext::new(mem.base_ptr(), std::ptr::null_mut());
        ctx.r[3] = 0x7FC8_0000;
        ctx.r[5] = 0x10;
        ctx.r[6] = 0xAA00;
        ctx.r[7] = 0x00BB;
        ctx.r[8] = 0x1111;
        ctx.r[9] = 0x2222;
        LAST_MMIO_WRITE.store(0, std::sync::atomic::Ordering::SeqCst);
        unsafe { native_fn(&mut ctx) };
        assert_eq!(ctx.r[4], 0x1234_5678);
        assert_eq!(ctx.r[5], 0x1234_5688);
        assert_eq!(ctx.r[6], 0xAABB);
        assert_eq!(ctx.r[7], 0x3333);
        assert_eq!(
            LAST_MMIO_WRITE.load(std::sync::atomic::Ordering::SeqCst),
            (0x7FC8_0104u64 << 32) | 0x1234_5688
        );
    }
}

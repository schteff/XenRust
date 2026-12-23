//! Host side of the guest's `longjmp`: leaves the host frames of every guest function called since
//! `setjmp`, as the guest's own stack does.

use std::arch::naked_asm;
use std::cell::{Cell, RefCell};
use std::ffi::c_void;

use xenrust_cpu::CpuContext;

use crate::runtime::RecompiledFn;

/// A call from interpreted code that a `longjmp` can end.
#[derive(Clone, Copy)]
struct Landing {
    /// Host stack pointer in `call_with_landing`, its caller's registers saved above.
    host_sp: usize,
    /// Guest stack pointer of the calling function: `setjmp` stored the same one.
    guest_sp: u32,
    indirect_depth: u32,
}

std::thread_local! {
    static LANDINGS: RefCell<Vec<Landing>> = const { RefCell::new(Vec::new()) };
    /// Nested `XenRuntime::handle_indirect` calls on this host thread.
    pub(crate) static INDIRECT_DEPTH: Cell<u32> = const { Cell::new(0) };
}

struct Call {
    f: RecompiledFn,
    ctx: *mut CpuContext,
}

/// Calls `f(ctx)`. Returns true when a `longjmp` back to the calling guest function ended the
/// call: execution goes on at `ctx.lr`, with the registers the guest's `longjmp` restored.
pub(crate) fn call_catching_longjmp(f: RecompiledFn, ctx: &mut CpuContext) -> bool {
    let landings = LANDINGS.with_borrow_mut(|l| {
        l.push(Landing {
            host_sp: 0,
            guest_sp: ctx.r[1] as u32,
            indirect_depth: INDIRECT_DEPTH.get(),
        });
        l.len()
    });
    let mut call = Call { f, ctx };
    // SAFETY: `run_call` gets the `Call` it expects, alive until this returns.
    let jumped = unsafe { call_with_landing(run_call, (&raw mut call).cast()) } != 0;
    LANDINGS.with_borrow_mut(|l| l.truncate(landings - 1));
    jumped
}

/// Ends the calls down to the one made by the guest function whose stack pointer the guest's
/// `longjmp` just restored. Returns when no interpreted function on this thread has it.
///
/// # Safety
/// Only compiled guest code and the runtime's calls into it may lie between here and that call:
/// their host frames are dropped without running destructors.
pub(crate) unsafe fn finish_longjmp(ctx: &CpuContext) {
    let guest_sp = ctx.r[1] as u32;
    let landing =
        LANDINGS.with_borrow(|l| l.iter().rev().find(|l| l.guest_sp == guest_sp).copied());
    if let Some(landing) = landing {
        INDIRECT_DEPTH.set(landing.indirect_depth);
        // SAFETY: the landing's `call_with_landing` is still running further up this stack, as
        // `call_catching_longjmp` removes it when that returns.
        unsafe { land(landing.host_sp) }
    }
}

extern "win64" fn run_call(call: *mut c_void, host_sp: usize) {
    LANDINGS.with_borrow_mut(|l| {
        if let Some(landing) = l.last_mut() {
            landing.host_sp = host_sp;
        }
    });
    // SAFETY: `call_catching_longjmp` passes its live `Call`.
    unsafe {
        let call = &*call.cast::<Call>();
        (call.f)(call.ctx);
    }
}

/// Restores the registers `call_with_landing` saved and returns `rax` to its caller.
macro_rules! leave {
    () => {
        "
        movaps xmm6, [rsp + 0x20]
        movaps xmm7, [rsp + 0x30]
        movaps xmm8, [rsp + 0x40]
        movaps xmm9, [rsp + 0x50]
        movaps xmm10, [rsp + 0x60]
        movaps xmm11, [rsp + 0x70]
        movaps xmm12, [rsp + 0x80]
        movaps xmm13, [rsp + 0x90]
        movaps xmm14, [rsp + 0xA0]
        movaps xmm15, [rsp + 0xB0]
        add rsp, 0xC8
        pop r15
        pop r14
        pop r13
        pop r12
        pop rsi
        pop rdi
        pop rbx
        pop rbp
        ret
        "
    };
}

/// Saves the registers a Windows x64 function must keep, then calls `f(arg, host_sp)`. Returns 0
/// when `f` returns, 1 when `land(host_sp)` ends it.
#[unsafe(naked)]
unsafe extern "win64" fn call_with_landing(
    f: extern "win64" fn(*mut c_void, usize),
    arg: *mut c_void,
) -> u32 {
    naked_asm!(
        "
        push rbp
        push rbx
        push rdi
        push rsi
        push r12
        push r13
        push r14
        push r15
        sub rsp, 0xC8
        movaps [rsp + 0x20], xmm6
        movaps [rsp + 0x30], xmm7
        movaps [rsp + 0x40], xmm8
        movaps [rsp + 0x50], xmm9
        movaps [rsp + 0x60], xmm10
        movaps [rsp + 0x70], xmm11
        movaps [rsp + 0x80], xmm12
        movaps [rsp + 0x90], xmm13
        movaps [rsp + 0xA0], xmm14
        movaps [rsp + 0xB0], xmm15
        mov rax, rcx
        mov rcx, rdx
        mov rdx, rsp
        call rax
        xor eax, eax
        ",
        leave!()
    )
}

/// Makes the `call_with_landing` that has `host_sp` return 1.
#[unsafe(naked)]
unsafe extern "win64" fn land(host_sp: usize) -> ! {
    naked_asm!("mov rsp, rcx", "mov eax, 1", leave!())
}

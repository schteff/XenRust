use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use xenrust_cpu::{CpuContext, GuestMemory};
use xenrust_gpu::{
    SWAP_SIGNATURE, make_packet_type0, make_packet_type2, make_packet_type3, pm4_op, reg,
};

use crate::dispatcher::kind;
use crate::objects::{KernelFile, KernelObject, setup_guest_thread, status};
use crate::runtime::XenRuntime;

/// Complete list of all 207 `xboxkrnl.exe` ordinals imported by Just Dance 2015,
/// used to verify 100% dispatch coverage in unit tests.
pub const JD2015_XBOXKRNL_ORDINALS: &[u16] = &[
    0x0001, 0x0003, 0x0009, 0x000A, 0x000B, 0x000D, 0x000E, 0x000F, 0x0010, 0x0015, 0x0019, 0x001B,
    0x0021, 0x0028, 0x002C, 0x0034, 0x0035, 0x0037, 0x0039, 0x003B, 0x003C, 0x0041, 0x0045, 0x0047,
    0x004D, 0x0052, 0x0053, 0x0054, 0x0059, 0x005A, 0x005D, 0x005F, 0x0066, 0x006B, 0x006C, 0x006D,
    0x006F, 0x0072, 0x0074, 0x0075, 0x007A, 0x007B, 0x007D, 0x0081, 0x0083, 0x0084, 0x0087, 0x0088,
    0x0089, 0x008F, 0x0090, 0x0092, 0x0095, 0x0097, 0x0099, 0x009A, 0x009D, 0x00A6, 0x00AD, 0x00AF,
    0x00B0, 0x00B1, 0x00B4, 0x00B6, 0x00B7, 0x00B8, 0x00BA, 0x00BD, 0x00BE, 0x00C2, 0x00C4, 0x00C5,
    0x00C6, 0x00CC, 0x00CE, 0x00CF, 0x00D1, 0x00D2, 0x00D4, 0x00D5, 0x00D9, 0x00DA, 0x00DB, 0x00DC,
    0x00DF, 0x00E0, 0x00E4, 0x00E7, 0x00E8, 0x00EC, 0x00EE, 0x00EF, 0x00F0, 0x00F1, 0x00F2, 0x00F3,
    0x00F5, 0x00F6, 0x00F7, 0x00FD, 0x00FE, 0x00FF, 0x0100, 0x0101, 0x0102, 0x0103, 0x0104, 0x0105,
    0x0109, 0x010E, 0x010F, 0x0110, 0x0119, 0x011A, 0x011B, 0x011D, 0x0121, 0x0124, 0x0125, 0x0126,
    0x0127, 0x012B, 0x012C, 0x012D, 0x012E, 0x012F, 0x0130, 0x0133, 0x0135, 0x0136, 0x013A, 0x013B,
    0x013D, 0x013F, 0x0140, 0x0141, 0x0142, 0x0143, 0x0147, 0x0149, 0x014D, 0x0152, 0x0153, 0x0154,
    0x0155, 0x0156, 0x0158, 0x018A, 0x0192, 0x0193, 0x0194, 0x0195, 0x0196, 0x0197, 0x0199, 0x01A1,
    0x01A5, 0x01AE, 0x01B1, 0x01B4, 0x01B6, 0x01B9, 0x01BA, 0x01BD, 0x01BE, 0x01BF, 0x01C0, 0x01C1,
    0x01C2, 0x01C3, 0x01C5, 0x01C6, 0x01C7, 0x01C9, 0x01CA, 0x01D3, 0x01D4, 0x01D5, 0x01D9, 0x01DC,
    0x01DF, 0x01F3, 0x01F4, 0x01F5, 0x01F8, 0x01FF, 0x0224, 0x0226, 0x0246, 0x0256, 0x0257, 0x0259,
    0x025A, 0x025B, 0x0266, 0x0269, 0x026A, 0x02B1, 0x02E1, 0x030D, 0x0320, 0x0321, 0x0322, 0x0332,
    0x0334, 0x0335, 0x034C,
];

/// Returns `true` if `ordinal` is explicitly handled by `dispatch_xboxkrnl`.
/// `xboxkrnl.exe` ordinals Kinect Sports imports that Just Dance 2015 does not (ADR-039):
/// timers, IO completion ports, the audio ducker and LDI reset.
pub const KINECT_SPORTS_XBOXKRNL_ORDINALS: &[u16] = &[
    0x00CD, 0x00D3, 0x00D7, 0x00F4, 0x00F8, 0x00FA, 0x00FC, 0x02E2, 0x034D, 0x0350, 0x0351, 0x0353,
    0x0355, 0x0357,
];

pub fn is_handled_ordinal(ordinal: u16) -> bool {
    JD2015_XBOXKRNL_ORDINALS.contains(&ordinal)
        || KINECT_SPORTS_XBOXKRNL_ORDINALS.contains(&ordinal)
}

/// Dispatches an `xboxkrnl.exe` import call using PowerPC calling conventions (`r3..r10` -> `r3`).
pub fn dispatch_xboxkrnl(rt: &XenRuntime, ctx: &mut CpuContext, ordinal: u16) {
    let mem = &rt.memory;
    let a0 = ctx.r[3] as u32;
    let a1 = ctx.r[4] as u32;
    let a2 = ctx.r[5] as u32;
    let a3 = ctx.r[6] as u32;
    let a4 = ctx.r[7] as u32;
    let a5 = ctx.r[8] as u32;

    let ret: u64 = match ordinal {
        // =========================================================================
        // Memory (15)
        // =========================================================================
        0x0009 | 0x000A => {
            // ExAllocatePool(size) / ExAllocatePoolWithTag(size, tag)
            u64::from(mem.alloc_system(a0.max(16), 16).unwrap_or(0))
        }
        0x000B => {
            // ExAllocatePoolTypeWithTag(size, tag, type)
            u64::from(mem.alloc_system(a0.max(16), 16).unwrap_or(0))
        }
        0x000F => 0, // ExFreePool
        0x002C => {
            // InterlockedPopEntrySList(header): X_SLIST_HEADER is { next: be u32, depth: be u16,
            // sequence: be u16 }, swapped as one u64 like the guest's own ldarx/stdcx pushes.
            loop {
                let old = mem.atomic_load_be_u64(a0);
                let first = (old >> 32) as u32;
                if first == 0 {
                    break 0;
                }
                let depth = u64::from(((old >> 16) as u16).wrapping_sub(1));
                let new = u64::from(mem.read_be_u32(first)) << 32 | depth << 16 | (old & 0xFFFF);
                if mem.atomic_cas_be_u64(a0, old, new) {
                    break u64::from(first);
                }
            }
        }
        0x00BA => {
            // MmAllocatePhysicalMemoryEx(flags, size, protect, min, max, align)
            let align = a5.max(0x1000);
            match mem.alloc_physical(a1, align) {
                Ok(addr) => u64::from(addr),
                Err(_) => {
                    eprintln!(
                        "[OOM] MmAllocatePhysicalMemoryEx(size=0x{a1:X}, align=0x{align:X}) failed!"
                    );
                    0
                }
            }
        }
        // MmFreePhysicalMemory(type, address). Never freeing ran JD2015 out of physical memory
        // after long play; free_physical holds the range back a while, because the asynchronous
        // GPU command processor and XMA contexts can still read a block the game just freed.
        0x00BD => {
            mem.free_physical(a1);
            0
        }
        0x00BE => u64::from(GuestMemory::virtual_to_physical(a0)), // MmGetPhysicalAddress
        0x00C2 => u64::from(mem.physical_to_virtual(a0)),          // MmMapIoSpace
        0x00C4 => 0x04, // MmQueryAddressProtect -> PAGE_READWRITE
        0x00C5 => u64::from(mem.query_allocation_size(a0).unwrap_or(0x1000)), // MmQueryAllocationSize
        0x00C6 => {
            // MmQueryStatistics(stats_ptr)
            if a0 != 0 {
                mem.write_be_u32(a0 + 4, 0x0002_0000); // total physical pages (512 MiB / 4 KiB)
                mem.write_be_u32(a0 + 12, 0x0001_4000); // available pages (~320 MiB)
            }
            u64::from(status::SUCCESS)
        }
        0x00CC => {
            // NtAllocateVirtualMemory(base_ptr_ptr, size_ptr, alloc_type, protect, region_type)
            let req = if a0 != 0 { mem.read_be_u32(a0) } else { 0 };
            let raw_size = if a1 != 0 { mem.read_be_u32(a1) } else { 0x1000 };
            let large = (a2 & 0x2000_0000) != 0;
            let aligned_size = if large {
                (raw_size.max(0x1000) + 0xFFFF) & !0xFFFF
            } else {
                (raw_size.max(0x1000) + 0xFFF) & !0xFFF
            };
            match mem.alloc_virtual(req, aligned_size, large) {
                Ok(addr) => {
                    if a0 != 0 {
                        mem.write_be_u32(a0, addr);
                    }
                    if a1 != 0 {
                        mem.write_be_u32(a1, aligned_size);
                    }
                    u64::from(status::SUCCESS)
                }
                Err(_) => {
                    eprintln!(
                        "[OOM] NtAllocateVirtualMemory(req=0x{req:X}, size=0x{raw_size:X}, type=0x{a2:X}) failed!"
                    );
                    u64::from(status::NO_MEMORY)
                }
            }
        }
        0x00DC => {
            // NtFreeVirtualMemory(base_ptr_ptr, size_ptr, free_type)
            let base = if a0 != 0 { mem.read_be_u32(a0) } else { 0 };
            let size = if a1 != 0 { mem.read_be_u32(a1) } else { 0 };
            if rt.is_tracing() {
                eprintln!(
                    "[VM] NtFreeVirtualMemory(base=0x{base:08X}, size=0x{size:X}, type=0x{a2:X}) LR=0x{:08X}",
                    ctx.lr as u32
                );
            }
            if base != 0 && size > 0 && size <= 0x1000_0000 && mem.is_committed(base) {
                // Zero freed/decommitted pages so subsequent MEM_COMMIT without MEM_NOZERO sees clean zeros.
                let chunk = [0u8; 4096];
                let mut rem = size;
                let mut cur = base;
                while rem > 0 {
                    let n = rem.min(4096);
                    let _ = mem.write_bytes(cur, &chunk[..n as usize]);
                    cur = cur.wrapping_add(n);
                    rem -= n;
                }
            }
            u64::from(status::SUCCESS)
        }
        0x00EE => {
            // NtQueryVirtualMemory(base_addr, info_ptr)
            if a1 != 0 {
                mem.write_be_u32(a1, a0 & !0xFFF);
                mem.write_be_u32(a1 + 4, a0 & !0xFFF);
                mem.write_be_u32(a1 + 8, 0x04);
                mem.write_be_u32(a1 + 12, mem.query_allocation_size(a0).unwrap_or(0x1_0000));
                mem.write_be_u32(a1 + 16, 0x1000); // MEM_COMMIT
                mem.write_be_u32(a1 + 20, 0x04);
            }
            u64::from(status::SUCCESS)
        }

        // =========================================================================
        // Threads, Synchronization & TLS (58)
        // =========================================================================
        0x000D => {
            // ExCreateThread(handle_ptr, stack_size, tid_ptr, xapi_startup, start_addr, start_param, flags)
            let flags = ctx.r[9] as u32;
            let suspended = (flags & 1) != 0;
            let tid = rt.alloc_thread_id();
            let tls_info = rt.tls_info();
            match setup_guest_thread(mem, tid, a1, tls_info, a3, a4, a5, suspended) {
                Ok(thread) => {
                    let thread_arc = Arc::new(Mutex::new(thread));
                    rt.register_thread_by_tid(tid, Arc::clone(&thread_arc));
                    let h = rt.insert_object(KernelObject::Thread(Arc::clone(&thread_arc)));
                    if a0 != 0 {
                        mem.write_be_u32(a0, h);
                    }
                    if a2 != 0 {
                        mem.write_be_u32(a2, tid);
                    }
                    rt.record_spawned_thread(tid, a4, a5);
                    if !suspended {
                        rt.maybe_spawn_guest_thread(&thread_arc);
                    }
                    u64::from(status::SUCCESS)
                }
                Err(_) => u64::from(status::NO_MEMORY),
            }
        }
        0x0019 => {
            // ExTerminateThread(exit_code)
            let tid = current_tid(mem, ctx);
            rt.mark_thread_terminated(tid);
            ctx.halted = 1;
            u64::from(status::SUCCESS)
        }
        0x005A => {
            // KeDelayExecutionThread(mode, alertable, interval_ptr)
            // shortcut: an alertable sleep ends within 100 ms, since a timer's APC, which would end
            // it, is not queued; let it last once those are delivered.
            let alertable = a1 & 0xFF != 0;
            if alertable && rt.run_user_apcs(ctx) {
                return finish(ctx, u64::from(status::USER_APC));
            }
            let most = if alertable {
                Duration::from_millis(100)
            } else {
                Duration::MAX
            };
            match parse_nt_timeout(mem, a2).map(|d| d.min(most)) {
                Some(d) if !d.is_zero() => std::thread::sleep(d),
                _ => yield_sleep_zero(),
            }
            u64::from(status::SUCCESS)
        }
        0x0066 => 1,          // KeGetCurrentProcessType -> X_PROCTYPE_TITLE (1)
        0x0081 => 0,          // KeQueryBasePriorityThread
        0x0083 => 50_000_000, // KeQueryPerformanceFrequency (50 MHz Xenon timebase)
        0x0084 => {
            // KeQuerySystemTime(time_ptr) -> Windows 100ns FILETIME ticks since 1601-01-01
            if a0 != 0 {
                mem.write_be_u64(a0, filetime_now());
            }
            0
        }
        0x00D1 => {
            // NtCreateEvent(handle_ptr, attr_ptr, event_type, initial_state); type 0 notification, 1 sync
            let kind = if a2 == 0 {
                kind::NOTIFICATION_EVENT
            } else {
                kind::SYNCHRONIZATION_EVENT
            };
            new_handle(rt, a0, |obj| {
                rt.dispatcher.init(mem, obj, kind, i32::from(a3 != 0))
            })
        }
        0x00D7 => {
            // NtCreateTimer(handle_ptr, attr_ptr, type): 0 notification, 1 synchronization.
            let kind = if a2 == 0 {
                kind::NOTIFICATION_TIMER
            } else {
                kind::SYNCHRONIZATION_TIMER
            };
            new_handle(rt, a0, |obj| rt.dispatcher.init(mem, obj, kind, 0))
        }
        0x00FA => {
            // NtSetTimerEx(handle, due_ptr, apc_routine, mode, apc_arg, resume, period_ms, ...)
            // shortcut: the APC routine is not queued; queue it when a title's timer needs one.
            let Some(obj) = handle_object(rt, mem, ctx, a0) else {
                return finish(ctx, u64::from(status::INVALID_HANDLE));
            };
            let period = ctx.r[9] as u32;
            let period = (period != 0).then(|| Duration::from_millis(u64::from(period)));
            rt.arm_timer(obj, due_in(mem.read_be_u64(a1) as i64), period);
            u64::from(status::SUCCESS)
        }
        0x00CD => {
            // NtCancelTimer(handle, current_state_ptr)
            let Some(obj) = handle_object(rt, mem, ctx, a0) else {
                return finish(ctx, u64::from(status::INVALID_HANDLE));
            };
            rt.cancel_timer(obj);
            if a1 != 0 {
                mem.write_be_u32(a1, 0);
            }
            u64::from(status::SUCCESS)
        }
        0x00D3 => {
            // NtCreateIoCompletion(handle_ptr, access, attr_ptr, threads): a semaphore that
            // counts the queued packets.
            new_handle(rt, a0, |obj| {
                rt.dispatcher.init_semaphore(mem, obj, 0, i32::MAX)
            })
        }
        0x00F8 => {
            // NtSetIoCompletion(handle, key, apc_context, status, bytes)
            let Some(obj) = handle_object(rt, mem, ctx, a0) else {
                return finish(ctx, u64::from(status::INVALID_HANDLE));
            };
            rt.post_io_completion(obj, [a1, a2, a3, a4]);
            u64::from(status::SUCCESS)
        }
        0x00F4 => {
            // NtRemoveIoCompletion(handle, key_ptr, apc_context_ptr, io_status_ptr, timeout_ptr)
            let Some(obj) = handle_object(rt, mem, ctx, a0) else {
                return finish(ctx, u64::from(status::INVALID_HANDLE));
            };
            let timeout = parse_nt_timeout(mem, a4);
            let r = rt
                .dispatcher
                .wait(mem, &[obj], false, current_kthread(mem, ctx), timeout);
            if r == status::SUCCESS
                && let Some([key, apc, st, bytes]) = rt.take_io_completion(obj)
            {
                for (ptr, v) in [(a1, key), (a2, apc), (a3, st), (a3.wrapping_add(4), bytes)] {
                    if ptr > 4 {
                        mem.write_be_u32(ptr, v);
                    }
                }
            }
            u64::from(r)
        }
        // XAudioEnableDucker and the ducker getters (level, threshold, attack/release/hold
        // times): no ducking, every value 0.
        0x034D | 0x0350 | 0x0351 | 0x0353 | 0x0355 | 0x0357 => {
            if a0 != 0 && ordinal != 0x034D {
                mem.write_be_u32(a0, 0);
            }
            0
        }
        0x00F6 => {
            // NtSetEvent(handle, prev_ptr)
            let Some(obj) = handle_object(rt, mem, ctx, a0) else {
                return finish(ctx, u64::from(status::INVALID_HANDLE));
            };
            let prev = rt.dispatcher.set(mem, obj);
            if a1 != 0 {
                mem.write_be_u32(a1, prev as u32);
            }
            u64::from(status::SUCCESS)
        }
        0x00CE => {
            // NtClearEvent(handle)
            let Some(obj) = handle_object(rt, mem, ctx, a0) else {
                return finish(ctx, u64::from(status::INVALID_HANDLE));
            };
            rt.dispatcher.reset(mem, obj);
            u64::from(status::SUCCESS)
        }
        0x009D => u64::from(rt.dispatcher.set(mem, a0) as u32), // KeSetEvent(event, inc, wait)
        0x008F => u64::from(rt.dispatcher.reset(mem, a0) as u32), // KeResetEvent(event)
        0x0074 => {
            // KeInitializeSemaphore(sem, count, limit)
            rt.dispatcher.init_semaphore(mem, a0, a1 as i32, a2 as i32);
            0
        }
        0x0088 => {
            // KeReleaseSemaphore(sem, increment, adjustment, wait)
            u64::from(rt.dispatcher.release_semaphore(mem, a0, a2 as i32) as u32)
        }
        0x0072 => {
            // KeInitializeMutant(mutant, initial_owner)
            let owner = if a1 != 0 {
                current_kthread(mem, ctx)
            } else {
                0
            };
            rt.dispatcher.init_mutant(mem, a0, owner);
            0
        }
        0x0087 => {
            // KeReleaseMutant(mutant, increment, abandoned, wait)
            let me = current_kthread(mem, ctx);
            u64::from(rt.dispatcher.release_mutant(mem, a0, me) as u32)
        }
        0x00D4 => {
            // NtCreateMutant(handle_ptr, attr_ptr, initial_owner)
            let owner = if a2 != 0 {
                current_kthread(mem, ctx)
            } else {
                0
            };
            new_handle(rt, a0, |obj| rt.dispatcher.init_mutant(mem, obj, owner))
        }
        0x00F2 => {
            // NtReleaseMutant(handle, prev_ptr)
            let Some(obj) = handle_object(rt, mem, ctx, a0) else {
                return finish(ctx, u64::from(status::INVALID_HANDLE));
            };
            let prev = rt
                .dispatcher
                .release_mutant(mem, obj, current_kthread(mem, ctx));
            if a1 != 0 {
                mem.write_be_u32(a1, prev as u32);
            }
            u64::from(status::SUCCESS)
        }
        0x00D5 => {
            // NtCreateSemaphore(handle_ptr, attr_ptr, count, max_count)
            new_handle(rt, a0, |obj| {
                rt.dispatcher.init_semaphore(mem, obj, a2 as i32, a3 as i32)
            })
        }
        0x00F3 => {
            // NtReleaseSemaphore(handle, release_count, prev_ptr)
            let Some(obj) = handle_object(rt, mem, ctx, a0) else {
                return finish(ctx, u64::from(status::INVALID_HANDLE));
            };
            let prev = rt.dispatcher.release_semaphore(mem, obj, a1 as i32);
            if a2 != 0 {
                mem.write_be_u32(a2, prev as u32);
            }
            u64::from(status::SUCCESS)
        }
        0x00FD => {
            // NtWaitForSingleObjectEx(handle, mode, alertable, timeout_ptr)
            let timeout = parse_nt_timeout(mem, a3);
            let obj = handle_object(rt, mem, ctx, a0).unwrap_or(0);
            u64::from(wait(rt, ctx, &[obj], false, a2, timeout))
        }
        0x00FE => {
            // NtWaitForMultipleObjectsEx(count, handles_ptr, wait_type, mode, alertable, timeout_ptr)
            let timeout = parse_nt_timeout(mem, a5);
            let objs: Vec<u32> = (0..a0.min(64))
                .map(|i| handle_object(rt, mem, ctx, mem.read_be_u32(a1 + i * 4)).unwrap_or(0))
                .collect();
            u64::from(wait(rt, ctx, &objs, a2 == 0, a4, timeout))
        }
        0x00B0 => {
            // KeWaitForSingleObject(obj, reason, mode, alertable, timeout_ptr)
            let timeout = parse_nt_timeout(mem, a4);
            u64::from(wait(rt, ctx, &[a0], false, a3, timeout))
        }
        0x00AF => {
            // KeWaitForMultipleObjects(count, objs_ptr, wait_type, reason, mode, alertable, timeout_ptr, wait_blocks)
            let timeout = parse_nt_timeout(mem, ctx.r[9] as u32);
            let objs: Vec<u32> = (0..a0.min(64))
                .map(|i| mem.read_be_u32(a1 + i * 4))
                .collect();
            u64::from(wait(rt, ctx, &objs, a2 == 0, a5, timeout))
        }
        0x00FC => {
            // NtSuspendThread(handle, prev_count_ptr)
            let Some(t) = rt.get_thread(a0) else {
                return finish(ctx, u64::from(status::INVALID_HANDLE));
            };
            let prev = rt.suspend_thread(&t, current_kthread(mem, ctx));
            if a1 != 0 {
                mem.write_be_u32(a1, prev);
            }
            u64::from(status::SUCCESS)
        }
        0x00F5 | 0x0092 => {
            // NtResumeThread / KeResumeThread
            if let Some(t) = rt.get_thread(a0) {
                let prev = {
                    let mut g = t.lock().unwrap_or_else(|e| e.into_inner());
                    let prev = u32::from(g.suspended);
                    g.suspended = false;
                    prev
                };
                rt.notify_resume();
                rt.maybe_spawn_guest_thread(&t);
                if ordinal == 0x00F5 && a1 != 0 {
                    mem.write_be_u32(a1, prev);
                }
                if ordinal == 0x0092 {
                    u64::from(prev)
                } else {
                    u64::from(status::SUCCESS)
                }
            } else {
                u64::from(status::SUCCESS)
            }
        }
        0x0101 => {
            std::thread::yield_now();
            u64::from(status::SUCCESS)
        }
        0x012E | 0x012F => {
            // RtlInitializeCriticalSection / RtlInitializeCriticalSectionAndSpinCount
            if a0 != 0 {
                mem.write_be_u32(a0 + 0x10, u32::MAX); // lock_count = -1
                mem.write_be_u32(a0 + 0x14, 0); // recursion_count
                mem.write_be_u32(a0 + 0x18, 0); // owning_thread
                rt.forget_critical_section(a0);
            }
            u64::from(status::SUCCESS)
        }
        0x0125 => {
            // RtlEnterCriticalSection
            if a0 != 0 {
                let tid = current_tid(mem, ctx);
                let cs = rt.critical_section(a0);
                if !crate::dispatcher::wait_report()
                    || cs.acquire(tid, Some(Duration::from_secs(5))) != status::SUCCESS
                {
                    if crate::dispatcher::wait_report() {
                        eprintln!(
                            "[wait] {} (tid {tid}) waits >5 s for critical section 0x{a0:08X} of tid {}, {}",
                            std::thread::current().name().unwrap_or("?"),
                            mem.read_be_u32(a0 + 0x18),
                            crate::dispatcher::guest_chain(mem)
                        );
                    }
                    let _ = cs.acquire(tid, None);
                }
                let rec = mem.read_be_u32(a0 + 0x14);
                mem.write_be_u32(a0 + 0x14, rec.wrapping_add(1));
                mem.write_be_u32(a0 + 0x18, tid);
            }
            0
        }
        0x0141 => {
            // RtlTryEnterCriticalSection -> 1 if acquired, 0 if contended
            if a0 != 0 {
                let tid = current_tid(mem, ctx);
                let cs = rt.critical_section(a0);
                if cs.acquire(tid, Some(Duration::ZERO)) == status::SUCCESS {
                    let rec = mem.read_be_u32(a0 + 0x14);
                    mem.write_be_u32(a0 + 0x14, rec.wrapping_add(1));
                    mem.write_be_u32(a0 + 0x18, tid);
                    1
                } else {
                    0
                }
            } else {
                1
            }
        }
        0x0130 => {
            // RtlLeaveCriticalSection
            if a0 != 0 {
                let rec = mem.read_be_u32(a0 + 0x14).saturating_sub(1);
                mem.write_be_u32(a0 + 0x14, rec);
                if rec == 0 {
                    mem.write_be_u32(a0 + 0x18, 0);
                }
                let cs = rt.critical_section(a0);
                let _ = cs.release();
            }
            0
        }
        0x0152 => u64::from(rt.tls_alloc()), // KeTlsAlloc
        0x0153 => u64::from(u32::from(rt.tls_free(a0))), // KeTlsFree
        0x0154 => {
            // KeTlsGetValue(slot)
            let dyn_addr = current_tls_dynamic(mem, ctx);
            if dyn_addr != 0 && a0 < 1024 {
                u64::from(mem.read_be_u32(dyn_addr + a0 * 4))
            } else {
                0
            }
        }
        0x0155 => {
            // KeTlsSetValue(slot, val)
            let dyn_addr = current_tls_dynamic(mem, ctx);
            if dyn_addr != 0 && a0 < 1024 {
                mem.write_be_u32(dyn_addr + a0 * 4, a1);
                1
            } else {
                0
            }
        }
        // KeSetAffinityThread(thread, affinity, previous_ptr) / KeSetBasePriorityThread(thread,
        // increment) -> previous: kept per thread; the host ignores them (ADR-036).
        0x0097 | 0x0099 => rt.thread_by_kthread(a0).map_or(0, |t| {
            let mut g = t.lock().unwrap_or_else(|e| e.into_inner());
            if ordinal == 0x0097 {
                if a2 != 0 {
                    mem.write_be_u32(a2, g.affinity);
                }
                u64::from(std::mem::replace(&mut g.affinity, a1))
            } else {
                u64::from(std::mem::replace(&mut g.priority, a1 as i32) as u32)
            }
        }),
        // Remaining sync/DPC/APC/spinlock/priority stubs that cleanly succeed
        0x004D | 0x0054 | 0x005D | 0x005F | 0x006B | 0x006C | 0x006D | 0x006F | 0x0075 | 0x007A
        | 0x007B | 0x007D | 0x0089 | 0x0090 | 0x0095 | 0x009A | 0x00A6 | 0x00B1 | 0x00B4
        | 0x01DF => 0,

        // =========================================================================
        // File I/O & Object Manager (37)
        // =========================================================================
        0x00CF => {
            // NtClose(handle)
            let _ = rt.close_handle(a0);
            u64::from(status::SUCCESS)
        }
        0x00D2 | 0x00DF => {
            // NtCreateFile / NtOpenFile(handle_ptr, access, obj_attr_ptr, io_status_ptr, ...)
            let path = read_object_attr_path(mem, a2);
            // NtCreateFile: disposition in r10, options at r1+0x54; NtOpenFile: FILE_OPEN, r8.
            let (disposition, options) = if ordinal == 0x00D2 {
                (ctx.r[10] as u32, mem.read_be_u32(ctx.r[1] as u32 + 0x54))
            } else {
                (1, ctx.r[8] as u32)
            };
            if let Some(host) = rt.vfs.host_path(&path) {
                let opened = crate::vfs::open_host(&host, disposition, options & 1 != 0);
                rt.record_file_open(path.clone(), opened.is_ok());
                match opened {
                    Ok((is_dir, size, info)) => {
                        let kf = KernelFile {
                            guest_path: path,
                            iso_path: None,
                            is_dir,
                            size,
                            cursor: 0,
                            dir_entries: Vec::new(),
                            dir_cursor: 0,
                            dir_mask: String::new(),
                            host_path: Some(host),
                        };
                        let h = rt.insert_object(KernelObject::File(Arc::new(Mutex::new(kf))));
                        if a0 != 0 {
                            mem.write_be_u32(a0, h);
                        }
                        if a3 != 0 {
                            mem.write_be_u32(a3, status::SUCCESS);
                            mem.write_be_u32(a3 + 4, info);
                        }
                        u64::from(status::SUCCESS)
                    }
                    Err(e) => u64::from(e),
                }
            } else if let Some((_, true, _)) = rt.vfs.stat(&path).filter(|_| options & 0x40 != 0) {
                // FILE_NON_DIRECTORY_FILE on a directory, as the console and Xenia: Kinect
                // Sports opens `dir\` + an empty name and must not read the directory as text.
                rt.record_file_open(path, false);
                u64::from(status::FILE_IS_A_DIRECTORY)
            } else if let Some((disc_path, is_dir, size)) = rt.vfs.stat(&path) {
                rt.record_file_open(path.clone(), true);
                let dir_entries = if is_dir {
                    rt.vfs.list_dir(&path)
                } else {
                    Vec::new()
                };
                let kf = KernelFile {
                    guest_path: path,
                    iso_path: Some(disc_path),
                    is_dir,
                    size,
                    cursor: 0,
                    dir_entries,
                    dir_cursor: 0,
                    dir_mask: String::new(),
                    host_path: None,
                };
                let h = rt.insert_object(KernelObject::File(Arc::new(Mutex::new(kf))));
                if a0 != 0 {
                    mem.write_be_u32(a0, h);
                }
                if a3 != 0 {
                    mem.write_be_u32(a3, status::SUCCESS);
                    mem.write_be_u32(a3 + 4, 1); // FILE_OPENED
                }
                u64::from(status::SUCCESS)
            } else {
                let st = missing_file_status(rt, &path);
                rt.record_file_open(path, false);
                u64::from(st)
            }
        }
        0x00F0 => {
            // NtReadFile(handle, event, apc, apc_ctx, io_status_ptr, buffer, length, byte_offset_ptr)
            let io_status = a4;
            let buf_addr = a5;
            let len = ctx.r[9] as u32 as usize;
            let off_ptr = ctx.r[10] as u32;
            if let Some(f_mtx) = rt.get_file(a0) {
                let mut f = f_mtx.lock().unwrap_or_else(|e| e.into_inner());
                let offset = if off_ptr != 0 {
                    let raw_off = mem.read_be_u64(off_ptr) as i64;
                    if raw_off < 0 {
                        f.cursor
                    } else {
                        raw_off as u64
                    }
                } else {
                    f.cursor
                };
                if rt.is_tracing() {
                    eprintln!(
                        "[VFS] READ `{}` off=0x{offset:X} len=0x{len:X} -> buf=0x{buf_addr:08X} (file_size=0x{:X})",
                        f.guest_path, f.size
                    );
                }
                if offset >= f.current_size() {
                    if io_status != 0 {
                        mem.write_be_u32(io_status, status::END_OF_FILE);
                        mem.write_be_u32(io_status + 4, 0);
                    }
                    u64::from(status::END_OF_FILE)
                } else {
                    let mut tmp = vec![0u8; len];
                    let read_n = match &f.host_path {
                        Some(p) => crate::vfs::read_host_at(p, offset, &mut tmp),
                        None => f
                            .iso_path
                            .as_deref()
                            .and_then(|p| rt.vfs.read_at(p, offset, &mut tmp)),
                    }
                    .unwrap_or(0);
                    let _ = mem.write_bytes(buf_addr, &tmp[..read_n]);
                    f.cursor = offset + read_n as u64;
                    if io_status != 0 {
                        mem.write_be_u32(io_status, status::SUCCESS);
                        mem.write_be_u32(io_status + 4, read_n as u32);
                    }
                    if a1 != 0
                        && let Some(ev) = handle_object(rt, mem, ctx, a1)
                    {
                        rt.dispatcher.set(mem, ev);
                    }
                    rt.queue_user_apc(a2, a3, io_status);
                    u64::from(status::SUCCESS)
                }
            } else {
                u64::from(status::INVALID_HANDLE)
            }
        }
        0x00FF => {
            // NtWriteFile(handle, event, apc, apc_ctx, io_status_ptr, buffer, length, byte_offset_ptr)
            // Only host save files take writes; any other handle keeps the old silent success.
            let (len, off_ptr) = (ctx.r[9] as u32, ctx.r[10] as u32);
            let file = rt.get_file(a0);
            let mut f = file
                .as_ref()
                .map(|f| f.lock().unwrap_or_else(|e| e.into_inner()));
            match f.as_mut().and_then(|f| f.host_path.clone().map(|p| (f, p))) {
                Some((f, host)) => {
                    let raw = if off_ptr != 0 {
                        mem.read_be_u64(off_ptr)
                    } else {
                        u64::MAX - 1
                    };
                    let offset = match raw {
                        u64::MAX => f.current_size(), // FILE_WRITE_TO_END_OF_FILE
                        r if (r as i64) < 0 => f.cursor,
                        r => r,
                    };
                    let data = mem.read_bytes(a5, len as usize);
                    if crate::vfs::write_host_at(&host, offset, &data).is_ok() {
                        f.cursor = offset + u64::from(len);
                        if a4 != 0 {
                            mem.write_be_u32(a4, status::SUCCESS);
                            mem.write_be_u32(a4 + 4, len);
                        }
                        if a1 != 0
                            && let Some(ev) = handle_object(rt, mem, ctx, a1)
                        {
                            rt.dispatcher.set(mem, ev);
                        }
                        rt.queue_user_apc(a2, a3, a4);
                        u64::from(status::SUCCESS)
                    } else {
                        u64::from(status::UNSUCCESSFUL)
                    }
                }
                None => u64::from(status::SUCCESS),
            }
        }
        0x00E7 => {
            // NtQueryFullAttributesFile(obj_attr_ptr, info_ptr) -> FILE_NETWORK_OPEN_INFORMATION (0x38 bytes)
            let path = read_object_attr_path(mem, a0);
            if let Some((_, is_dir, size)) = rt.vfs.stat(&path) {
                rt.record_file_open(format!("stat:{path}"), true);
                if a1 != 0 {
                    let _ = mem.write_bytes(a1, &[0u8; 0x38]);
                    mem.write_be_u64(a1 + 0x20, size); // AllocationSize
                    mem.write_be_u64(a1 + 0x28, size); // EndOfFile
                    mem.write_be_u32(a1 + 0x30, if is_dir { 0x10 } else { 0x80 }); // FileAttributes
                }
                u64::from(status::SUCCESS)
            } else {
                rt.record_file_open(format!("stat:{path}"), false);
                u64::from(missing_file_status(rt, &path))
            }
        }
        0x00E8 => {
            // NtQueryInformationFile(handle, io_status, info_ptr, length, info_class)
            if a4 == 27 {
                // XFileXctdCompressionInformation: disc files are not XCTD-compressed; as Xenia.
                // Kinect Sports asks for every asset file and read zeros as "compressed".
                if a1 != 0 {
                    mem.write_be_u32(a1, status::INVALID_PARAMETER);
                    mem.write_be_u32(a1 + 4, 0);
                }
                return finish(ctx, u64::from(status::INVALID_PARAMETER));
            }
            if let Some(f_mtx) = rt.get_file(a0) {
                let f = f_mtx.lock().unwrap_or_else(|e| e.into_inner());
                let size = f.current_size();
                let mut written = 0u32;
                if a2 != 0 && a3 > 0 {
                    let clear_len = (a3 as usize).min(4096);
                    let _ = mem.write_bytes(a2, &vec![0u8; clear_len]);
                    match a4 {
                        4 => {
                            // FileBasicInformation (0x28 bytes)
                            if a3 >= 0x28 {
                                mem.write_be_u32(a2 + 0x20, if f.is_dir { 0x10 } else { 0x80 });
                                written = 0x28;
                            }
                        }
                        5 => {
                            // FileStandardInformation (0x18 bytes)
                            if a3 >= 0x18 {
                                mem.write_be_u64(a2, size);
                                mem.write_be_u64(a2 + 8, size);
                                mem.write_be_u32(a2 + 16, 1);
                                mem.write_u8(a2 + 21, u8::from(f.is_dir));
                                written = 0x18;
                            }
                        }
                        14 => {
                            // FilePositionInformation (8 bytes)
                            if a3 >= 8 {
                                mem.write_be_u64(a2, f.cursor);
                                written = 8;
                            }
                        }
                        34 => {
                            // FileNetworkOpenInformation (0x38 bytes)
                            if a3 >= 0x38 {
                                mem.write_be_u64(a2 + 0x20, size);
                                mem.write_be_u64(a2 + 0x28, size);
                                mem.write_be_u32(a2 + 0x30, if f.is_dir { 0x10 } else { 0x80 });
                                written = 0x38;
                            }
                        }
                        _ => {
                            written = a3.min(0x38);
                        }
                    }
                }
                if a1 != 0 {
                    mem.write_be_u32(a1, status::SUCCESS);
                    mem.write_be_u32(a1 + 4, written);
                }
                u64::from(status::SUCCESS)
            } else {
                u64::from(status::INVALID_HANDLE)
            }
        }
        0x00EF => {
            // NtQueryVolumeInformationFile(handle, io_status, info_ptr, length, info_class)
            let Some(f) = rt.get_file(a0) else {
                return finish(ctx, u64::from(status::INVALID_HANDLE));
            };
            let host = f
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .host_path
                .is_some();
            let _ = mem.write_bytes(a2, &vec![0u8; a3.min(0x200) as usize]);
            let written = match a4 {
                // FileFsSizeInformation: total and free units, sectors per unit, bytes per sector.
                // XAPI's XCTD reader (Kinect Sports bundles) needs 512-byte sectors, as Xenia.
                3 if a3 >= 0x18 => {
                    mem.write_be_u64(a2, 0x0080_0000);
                    mem.write_be_u64(a2 + 8, if host { 0x0040_0000 } else { 0 });
                    mem.write_be_u32(a2 + 0x10, 1);
                    mem.write_be_u32(a2 + 0x14, 0x200);
                    0x18
                }
                // FileFsAttributeInformation: attributes, longest name, file system name.
                5 if a3 >= 0x10 => {
                    mem.write_be_u32(a2 + 4, 255);
                    mem.write_be_u32(a2 + 8, 4);
                    let _ = mem.write_bytes(a2 + 12, if host { b"FATX" } else { b"GDFX" });
                    0x10
                }
                _ => a3.min(0x18),
            };
            if a1 != 0 {
                mem.write_be_u32(a1, status::SUCCESS);
                mem.write_be_u32(a1 + 4, written);
            }
            u64::from(status::SUCCESS)
        }
        0x00F7 => {
            // NtSetInformationFile(handle, io_status, info_ptr, length, info_class)
            if a2 != 0
                && let Some(f_mtx) = rt.get_file(a0)
            {
                let mut f = f_mtx.lock().unwrap_or_else(|e| e.into_inner());
                match (a4, &f.host_path) {
                    (14, _) => f.cursor = mem.read_be_u64(a2), // FilePositionInformation
                    (20, Some(p)) => {
                        // FileEndOfFileInformation: a save file shrinks or grows to this size.
                        let len = mem.read_be_u64(a2);
                        let file = std::fs::OpenOptions::new().write(true).open(p);
                        let _ = file.and_then(|file| file.set_len(len));
                    }
                    _ => {}
                }
            }
            u64::from(status::SUCCESS)
        }
        0x00E4 => {
            // NtQueryDirectoryFile(handle, event, apc, apc_ctx, io_status, info, length,
            // file_name_mask, restart_scan): one X_FILE_DIRECTORY_INFORMATION a call, from the
            // disc or a mounted content folder (`dlc:\`, `save:\`).
            let (io_status, info, length, mask) = (a4, a5, ctx.r[9] as u32, ctx.r[10] as u32);
            let restart = mem.read_be_u32(ctx.r[1] as u32 + 0x54) & 0xFF != 0;
            let Some(file) = rt.get_file(a0) else {
                return finish(ctx, u64::from(status::INVALID_HANDLE));
            };
            let mut f = file.lock().unwrap_or_else(|e| e.into_inner());
            if f.dir_entries.is_empty()
                && let Some(host) = f.host_path.as_ref().filter(|h| h.is_dir())
            {
                let mut names: Vec<String> = std::fs::read_dir(host)
                    .map(|rd| {
                        rd.flatten()
                            .filter_map(|e| e.file_name().into_string().ok())
                            .collect()
                    })
                    .unwrap_or_default();
                names.sort();
                f.dir_entries = names;
            }
            if restart {
                f.dir_cursor = 0;
            }
            // Only the first call of a search has the pattern: FindNextFile gives none.
            if mask != 0 && mem.read_be_u16(mask) != 0 {
                let len = mem.read_be_u16(mask) as usize;
                let text = mem.read_bytes(mem.read_be_u32(mask + 4), len);
                f.dir_mask = String::from_utf8_lossy(&text).into_owned();
            } else if f.dir_mask.is_empty() {
                f.dir_mask = "*".to_string();
            }
            let mask = f.dir_mask.clone();
            let first = f.dir_cursor == 0;
            let next = (f.dir_cursor..f.dir_entries.len())
                .find(|&i| wildcard_match(&mask, &f.dir_entries[i]));
            let (st, written) = match next {
                None if first && mask != "*" => (status::NO_SUCH_FILE, 0),
                None => (status::NO_MORE_FILES, 0),
                Some(i) => {
                    let name = f.dir_entries[i].clone();
                    let child = format!("{}\\{name}", f.guest_path.trim_end_matches('\\'));
                    let (is_dir, size) = rt.vfs.stat(&child).map_or((false, 0), |(_, d, n)| (d, n));
                    let need = 0x40 + name.len() as u32;
                    if length < need {
                        (0x8000_0005, 0) // STATUS_BUFFER_OVERFLOW
                    } else {
                        f.dir_cursor = i + 1;
                        let _ = mem.write_bytes(info, &[0; 0x40]);
                        mem.write_be_u64(info + 0x28, size); // end of file
                        mem.write_be_u64(info + 0x30, size.next_multiple_of(0x1000));
                        mem.write_be_u32(info + 0x38, if is_dir { 0x10 } else { 0x80 });
                        mem.write_be_u32(info + 0x3C, name.len() as u32);
                        let _ = mem.write_bytes(info + 0x40, name.as_bytes());
                        (status::SUCCESS, need)
                    }
                }
            };
            if io_status != 0 {
                mem.write_be_u32(io_status, st);
                mem.write_be_u32(io_status + 4, written);
            }
            u64::from(st)
        }
        0x0103 => {
            // ObCreateSymbolicLink(name_ansi, target_ansi)
            let name = read_ansi_string(mem, a0);
            let target = read_ansi_string(mem, a1);
            rt.vfs.create_symlink(&name, &target);
            u64::from(status::SUCCESS)
        }
        0x0104 => {
            let name = read_ansi_string(mem, a0);
            let _ = rt.vfs.delete_symlink(&name);
            u64::from(status::SUCCESS)
        }
        0x0021 | 0x0034 | 0x0035 | 0x0037 | 0x0039 | 0x003B | 0x003C | 0x0041 | 0x0045 | 0x0047
        | 0x00D9 | 0x00DB | 0x00E0 | 0x00EC | 0x00F1 | 0x0100 | 0x0102 | 0x0105 | 0x0109
        | 0x010F | 0x0259 | 0x025A => u64::from(status::SUCCESS),
        0x0110 => {
            // ObReferenceObjectByHandle(handle, object_type_ptr, out_object_ptr)
            let obj = handle_object(rt, mem, ctx, a0);
            if a2 != 0 {
                mem.write_be_u32(a2, obj.unwrap_or(0));
            }
            u64::from(if obj.is_some() {
                status::SUCCESS
            } else {
                status::INVALID_HANDLE
            })
        }
        0x010E => {
            // ObOpenObjectByPointer(object_ptr, out_handle_ptr)
            let h = rt.insert_object(KernelObject::Dispatcher(a0));
            if a1 != 0 {
                mem.write_be_u32(a1, h);
            }
            u64::from(status::SUCCESS)
        }
        0x00DA => {
            // NtDuplicateObject(handle, new_handle_ptr, options); options bit 0 closes the source
            let dup = if a0 == CURRENT_THREAD {
                Some(rt.insert_object(KernelObject::Dispatcher(current_kthread(mem, ctx))))
            } else {
                rt.duplicate_handle(a0)
            };
            if a1 != 0 {
                mem.write_be_u32(a1, dup.unwrap_or(0));
            }
            if a2 & 1 != 0 {
                rt.close_handle(a0);
            }
            u64::from(if dup.is_some() {
                status::SUCCESS
            } else {
                status::INVALID_HANDLE
            })
        }

        // =========================================================================
        // Strings / Rtl / Crypto / XEX (25 + misc)
        // =========================================================================
        0x011A => {
            // RtlCompareMemory(s1, s2, len) -> count of matching bytes
            let mut n = 0u32;
            while n < a2 {
                if mem.read_u8(a0.wrapping_add(n)) != mem.read_u8(a1.wrapping_add(n)) {
                    break;
                }
                n += 1;
            }
            u64::from(n)
        }
        0x011B => {
            // RtlCompareMemoryUlong(src, len, pattern)
            let mut off = 0u32;
            while off + 4 <= a1 {
                if mem.read_be_u32(a0.wrapping_add(off)) != a2 {
                    break;
                }
                off += 4;
            }
            u64::from(off)
        }
        0x0126 => {
            // RtlFillMemoryUlong(dst, len, pattern)
            let mut off = 0u32;
            while off + 4 <= a1 {
                mem.write_be_u32(a0.wrapping_add(off), a2);
                off += 4;
            }
            0
        }
        0x012C => {
            // RtlInitAnsiString(dest_ptr, src_cstr)
            if a0 != 0 {
                let s = mem.read_c_string(a1, 4096);
                let len = s.len().min(0xFFFE) as u16;
                mem.write_be_u16(a0, len);
                mem.write_be_u16(a0 + 2, len + 1);
                mem.write_be_u32(a0 + 4, a1);
            }
            0
        }
        0x012D => {
            // RtlInitUnicodeString(dest_ptr, src_wstr)
            if a0 != 0 {
                let mut chars = 0u16;
                if a1 != 0 {
                    while chars < 0x7FFE && mem.read_be_u16(a1 + u32::from(chars) * 2) != 0 {
                        chars += 1;
                    }
                }
                mem.write_be_u16(a0, chars * 2);
                mem.write_be_u16(a0 + 2, (chars + 1) * 2);
                mem.write_be_u32(a0 + 4, a1);
            }
            0
        }
        0x012B => {
            // RtlImageXexHeaderField(xex_header_base, key)
            u64::from(rt.lookup_xex_header_field(a1))
        }
        0x0135 => u64::from(nt_status_to_dos_error(a0)), // RtlNtStatusToDosError
        0x0124 => u64::from((a0 as u8 as char).to_ascii_lowercase() as u16), // RtlDowncaseUnicodeChar
        0x0149 => u64::from((a0 as u8 as char).to_ascii_uppercase() as u16), // RtlUpcaseUnicodeChar
        0x0133 => {
            // RtlMultiByteToUnicodeN(uni_dst, max_bytes, res_bytes_ptr, mb_src, mb_len)
            let count = (a1 / 2).min(a4);
            for i in 0..count {
                let b = mem.read_u8(a3.wrapping_add(i));
                mem.write_be_u16(a0.wrapping_add(i * 2), u16::from(b));
            }
            if a2 != 0 {
                mem.write_be_u32(a2, count * 2);
            }
            u64::from(status::SUCCESS)
        }
        0x0143 => {
            // RtlUnicodeToMultiByteN(mb_dst, max_bytes, res_bytes_ptr, uni_src, uni_bytes)
            let count = a1.min(a4 / 2);
            for i in 0..count {
                let ch = mem.read_be_u16(a3.wrapping_add(i * 2));
                mem.write_u8(a0.wrapping_add(i), (ch & 0xFF) as u8);
            }
            if a2 != 0 {
                mem.write_be_u32(a2, count);
            }
            u64::from(status::SUCCESS)
        }
        0x0119 | 0x011D | 0x0121 | 0x0127 | 0x0136 | 0x013A | 0x013B | 0x013D | 0x013F | 0x0140
        | 0x0142 | 0x0147 | 0x014D | 0x01A5 => 0,

        // =========================================================================
        // Video / GPU (21)
        // =========================================================================
        0x01C3 => {
            // VdInitializeRingBuffer(ptr, size_log2)
            {
                let mut gpu = rt.gpu.lock().unwrap_or_else(|e| e.into_inner());
                gpu.initialize_ring_buffer(a0, a1);
            }
            rt.reset_cp_ptrs();
            rt.start_cp_thread();
            0
        }
        0x01B6 => {
            // VdEnableRingBufferRPtrWriteBack(ptr, block_size_log2)
            let mut gpu = rt.gpu.lock().unwrap_or_else(|e| e.into_inner());
            gpu.enable_rptr_writeback(a0, a1);
            0
        }
        0x01BD => {
            // VdGetSystemCommandBuffer(p0_ptr, p1_ptr)
            if a0 != 0 {
                let _ = mem.write_bytes(a0, &[0u8; 0x94]);
                mem.write_be_u32(a0, 0xBEEF_0000);
            }
            if a1 != 0 {
                mem.write_be_u32(a1, 0xBEEF_0001);
            }
            0
        }
        0x01CA => {
            // VdQueryVideoMode(mode_ptr) -> 1280x720 60 Hz progressive
            if a0 != 0 {
                mem.write_be_u32(a0, 1280);
                mem.write_be_u32(a0 + 4, 720);
                mem.write_be_u32(a0 + 8, 0); // not interlaced
                mem.write_be_u32(a0 + 12, 1); // widescreen
                mem.write_be_u32(a0 + 16, 1); // hi-def
                mem.write_be_u32(a0 + 20, 60.0f32.to_bits());
                mem.write_be_u32(a0 + 24, 1); // NTSC / 60Hz
            }
            0
        }
        0x01C9 => 0x07, // VdQueryVideoFlags (widescreen | HD)
        0x01C6 => 1,    // VdIsHSIOTrainingSucceeded
        0x025B => {
            // VdSwap(buffer, fetch, unk2, unk3, unk4, frontbuffer_ptr, format_ptr, color_space_ptr,
            //        width_ptr, height_ptr): the last two are stack args at r1+0x54 and r1+0x5C.
            // Writes the same 64 dwords as Xenia: the frontbuffer fetch constant, then XE_SWAP.
            let sp = ctx.r[1] as u32;
            let width = mem.read_be_u32(mem.read_be_u32(sp + 0x54));
            let height = mem.read_be_u32(mem.read_be_u32(sp + 0x5C));
            let mut fetch = [0u32; 6];
            for (i, f) in fetch.iter_mut().enumerate() {
                *f = mem.read_be_u32(a1 + (i as u32) * 4);
            }
            // The D3D texture header holds a virtual address; the GPU works on physical ones.
            let frontbuffer_phys = GuestMemory::virtual_to_physical(fetch[1] & 0xFFFF_F000);
            fetch[1] = (fetch[1] & 0xFFF) | frontbuffer_phys;
            let mut pkts = vec![make_packet_type0(
                reg::SHADER_CONSTANT_FETCH_BASE as u16,
                6,
                false,
            )];
            pkts.extend(fetch);
            pkts.extend([
                make_packet_type3(pm4_op::XE_SWAP, 4),
                SWAP_SIGNATURE,
                frontbuffer_phys,
                width,
                height,
            ]);
            pkts.resize(64, make_packet_type2());
            for (i, &w) in pkts.iter().enumerate() {
                mem.write_be_u32(a0 + (i as u32) * 4, w);
            }
            let wait = rt
                .swap_pacer
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .delay(std::time::Instant::now());
            if !wait.is_zero() {
                std::thread::sleep(wait);
            }
            0
        }
        0x01D5 => {
            // VdSetGraphicsInterruptCallback(callback, user_data)
            rt.set_gfx_interrupt_callback(a0, a1);
            0
        }
        0x01B1 | 0x01B4 | 0x01B9 | 0x01BA | 0x01C2 | 0x01C5 | 0x01C7 | 0x01D3 | 0x01D4 | 0x01D9
        | 0x01DC | 0x0269 | 0x026A => 0,

        // =========================================================================
        // Audio / XMA2 (11)
        // =========================================================================
        0x01F3 => {
            // XAudioRegisterRenderDriverClient(callback_ptr, handle_ptr)
            let (cb, arg) = if a0 != 0 {
                (mem.read_be_u32(a0), mem.read_be_u32(a0 + 4))
            } else {
                (0, 0)
            };
            // The callback gets a pointer to a word holding its context, not the context itself.
            if let Ok(wrapped) = mem.alloc_system(4, 4) {
                mem.write_be_u32(wrapped, arg);
                let id = rt.audio.register_client(cb, wrapped);
                if a1 != 0 {
                    mem.write_be_u32(a1, 0x4155_0000 | (id & 0xFFFF));
                }
                rt.start_audio_thread();
                u64::from(status::SUCCESS)
            } else {
                u64::from(status::NO_MEMORY)
            }
        }
        0x01F4 => {
            let _ = rt.audio.unregister_client(a0 & 0xFFFF);
            u64::from(status::SUCCESS)
        }
        0x01F5 => {
            // XAudioSubmitRenderDriverFrame(client_id, frame_ptr)
            if a1 != 0 {
                let bytes = mem.read_bytes(a1, xenrust_audio::XAUDIO_FRAME_BYTES);
                rt.audio.submit_render_frame(a0 & 0xFFFF, &bytes);
            }
            u64::from(status::SUCCESS)
        }
        0x01F8 => {
            if a1 != 0 {
                mem.write_be_u32(a1, 1.0f32.to_bits());
            }
            u64::from(status::SUCCESS)
        }
        0x01FF => {
            if a0 != 0 {
                mem.write_be_u32(a0, rt.audio.speaker_config());
            }
            u64::from(status::SUCCESS)
        }
        0x0224 => {
            // XMACreateContext(out_context_ptr): the guest pointer of the slot's XMA_CONTEXT_DATA.
            if let Some(idx) = rt.audio.alloc_xma_context() {
                if a0 != 0 {
                    mem.write_be_u32(a0, rt.xma_contexts + idx * 64);
                }
                u64::from(status::SUCCESS)
            } else {
                u64::from(status::NO_MEMORY)
            }
        }
        0x0226 => {
            // XMAReleaseContext(context_ptr)
            rt.audio
                .free_xma_context(a0.wrapping_sub(rt.xma_contexts) / 64);
            u64::from(status::SUCCESS)
        }
        0x034C => {
            if a0 != 0 {
                mem.write_be_u32(a0, rt.audio.driver_tic());
            }
            u64::from(status::SUCCESS)
        }
        0x0320..=0x0322 => u64::from(status::SUCCESS),

        // =========================================================================
        // Kinect / NUI Camera / LDI Decompression (6)
        // =========================================================================
        0x030D => {
            // PsCamDeviceRequest(request_ptr)
            if a0 != 0 {
                let code = mem.read_be_u32(a0);
                match code {
                    0x00 => {
                        // Get state: 4 = camera present & idle, 2 = streaming
                        let st = if rt.nui_streaming() { 2u32 } else { 4u32 };
                        mem.write_be_u32(a0 + 4, st);
                        u64::from(status::SUCCESS)
                    }
                    0x02 => {
                        rt.set_nui_streaming(false);
                        u64::from(status::SUCCESS)
                    }
                    0x1B => {
                        rt.set_nui_streaming(true);
                        u64::from(status::SUCCESS)
                    }
                    0x0D => u64::from(status::NOT_SUPPORTED), // fall back to legacy calibration
                    0x05 => u64::from(status::PENDING),
                    _ => u64::from(status::SUCCESS),
                }
            } else {
                u64::from(status::INVALID_PARAMETER)
            }
        }
        0x00B6 => {
            // LDICreateDecompression(block_max_ptr, config_ptr, alloc, free, work, src_min_ptr, handle_ptr)
            let handle_ptr = ctx.r[9] as u32;
            if a1 == 0 || handle_ptr == 0 {
                return finish(ctx, u64::from(crate::ldi::BAD_PARAMETERS));
            }
            let created = rt
                .ldi
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .create(mem.read_be_u32(a1));
            match created {
                Ok(h) => {
                    if a0 != 0 && !(1..=crate::ldi::FRAME).contains(&mem.read_be_u32(a0)) {
                        mem.write_be_u32(a0, crate::ldi::FRAME);
                    }
                    if a5 != 0 {
                        mem.write_be_u32(a5, crate::ldi::FRAME + 6144);
                    }
                    mem.write_be_u32(handle_ptr, h);
                    u64::from(crate::ldi::SUCCESS)
                }
                Err(e) => u64::from(e),
            }
        }
        0x00B7 => {
            // LDIDecompress(handle, src, src_size, dst, dst_size_ptr)
            if a1 == 0 || a3 == 0 || a4 == 0 {
                return finish(ctx, u64::from(crate::ldi::BAD_PARAMETERS));
            }
            let src = mem.read_bytes(a1, a2 as usize);
            let out = rt.ldi.lock().unwrap_or_else(|e| e.into_inner()).decompress(
                a0,
                &src,
                mem.read_be_u32(a4),
            );
            match out {
                Ok(data) => {
                    let _ = mem.write_bytes(a3, &data);
                    u64::from(crate::ldi::SUCCESS)
                }
                Err(e) => {
                    mem.write_be_u32(a4, 0);
                    u64::from(e)
                }
            }
        }
        0x00B8 => u64::from(rt.ldi.lock().unwrap_or_else(|e| e.into_inner()).destroy(a0)),
        0x02E2 => u64::from(rt.ldi.lock().unwrap_or_else(|e| e.into_inner()).reset(a0)),
        0x02B1 | 0x02E1 => u64::from(status::SUCCESS),

        // =========================================================================
        // Misc / Crypto / Module / Diagnostics (21 + 13 vars)
        // =========================================================================
        0x0003 => {
            // DbgPrint(fmt)
            let msg = mem.read_c_string(a0, 512);
            rt.log_debug(&msg);
            0
        }
        0x0001 | 0x0028 | 0x0052 | 0x0053 => {
            ctx.halted = 1;
            0
        }
        0x0010 => {
            // ExGetXConfigSetting(category, setting, buf, size, req_size_ptr)
            if a2 != 0 && (a0, a1) == (3, 0x09) {
                // XCONFIG_USER_LANGUAGE
                if a3 >= 4 {
                    mem.write_be_u32(a2, rt.language());
                } else if a3 >= 1 {
                    mem.write_u8(a2, rt.language() as u8);
                }
            } else if a2 != 0 && (a0, a1, a3) == (3, 0x0E, 1) {
                // XCONFIG_USER_COUNTRY: the language's country (103 US, 31 ES). Kinect Sports
                // builds its culture ("en-US", "es-ES") from it; garbage gave an empty one and a crash.
                mem.write_u8(a2, rt.country());
            } else if a2 != 0 && a3 >= 4 {
                // Any other setting (video, audio, retail flags...): 1, as before languages
                // existed; never the language, which changed them for every language but English.
                mem.write_be_u32(a2, 1);
            }
            if a4 != 0 {
                mem.write_be_u32(a4, a3.min(4));
            }
            u64::from(status::SUCCESS)
        }
        0x018A => {
            // XeCryptRandom(buf, len)
            let mut seed = rt.timebase() ^ 0x5EED_CAFE_1234_5678;
            for i in 0..a1 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                mem.write_u8(a0.wrapping_add(i), (seed >> 33) as u8);
            }
            0
        }
        0x0194 => 1, // XexCheckExecutablePrivilege -> granted
        0x0195 => {
            // XexGetModuleHandle(name_ptr, handle_ptr)
            if a1 != 0 {
                mem.write_be_u32(a1, rt.main_module_handle());
            }
            u64::from(status::SUCCESS)
        }
        0x0196 => {
            // XexGetModuleSection(handle, name_ptr, data_ptr, size_ptr)
            let sec_name = mem.read_c_string(a1, 32);
            if let Some((va, sz)) = rt.lookup_section(&sec_name) {
                if a2 != 0 {
                    mem.write_be_u32(a2, va);
                }
                if a3 != 0 {
                    mem.write_be_u32(a3, sz);
                }
                u64::from(status::SUCCESS)
            } else {
                u64::from(status::OBJECT_NAME_NOT_FOUND)
            }
        }
        0x0197 => {
            // XexGetProcedureAddress(handle, ordinal_or_name, out_addr_ptr): JD2015 only looks up
            // xam ordinals (XexGetModuleHandle hands every module the same handle).
            let proc = (a1 < 0x1_0000)
                .then(|| rt.xam_procedure(a1 as u16))
                .flatten();
            if a2 != 0 {
                mem.write_be_u32(a2, proc.unwrap_or(0));
            }
            if proc.is_some() {
                u64::from(status::SUCCESS)
            } else {
                0xC000_0139 // STATUS_ENTRYPOINT_NOT_FOUND
            }
        }
        0x0199 => {
            // XexLoadImage(name_ptr, flags, min_ver, out_handle_ptr)
            let name = mem.read_c_string(a0, 128);
            if name.eq_ignore_ascii_case("xam.xex") || name.eq_ignore_ascii_case("xboxkrnl.exe") {
                if a3 != 0 {
                    mem.write_be_u32(a3, rt.main_module_handle());
                }
                u64::from(status::SUCCESS)
            } else {
                if a3 != 0 {
                    mem.write_be_u32(a3, 0);
                }
                0xC000_0135 // STATUS_DLL_NOT_FOUND (e.g. xbdm.xex on retail)
            }
        }
        0x0015 | 0x0192 | 0x01A1 | 0x0246 | 0x0256 | 0x0257 | 0x0332 | 0x0334 | 0x0335 => {
            u64::from(status::SUCCESS)
        }
        // Kernel data variables (normally read via type-0 slot, never called)
        0x000E | 0x001B | 0x0059 | 0x00AD | 0x0156 | 0x0158 | 0x0193 | 0x01AE | 0x01BE | 0x01BF
        | 0x01C0 | 0x01C1 | 0x0266 => 0,

        _ => {
            rt.record_unhandled_import("xboxkrnl.exe", ordinal);
            0
        }
    };

    ctx.r[3] = ret;
}

/// Ends an import early with `ret` in r3.
fn finish(ctx: &mut CpuContext, ret: u64) {
    ctx.r[3] = ret;
}

/// Waits for `objs`. If that would block and the wait is alertable, the thread's completion
/// routines run instead, and end it.
fn wait(
    rt: &XenRuntime,
    ctx: &mut CpuContext,
    objs: &[u32],
    all: bool,
    alertable: u32,
    timeout: Option<Duration>,
) -> u32 {
    let (mem, me) = (&rt.memory, current_kthread(&rt.memory, ctx));
    if alertable & 0xFF != 0 {
        let now = (rt.dispatcher).wait(mem, objs, all, me, Some(Duration::ZERO));
        if now != status::TIMEOUT {
            return now;
        }
        if rt.run_user_apcs(ctx) {
            return status::USER_APC;
        }
    }
    rt.dispatcher.wait(mem, objs, all, me, timeout)
}

/// `NtCurrentThread()` pseudo handle.
const CURRENT_THREAD: u32 = 0xFFFF_FFFE;

/// The running thread's KTHREAD (PCR+0x100); the dispatcher's notion of "who owns a mutant".
fn current_kthread(mem: &GuestMemory, ctx: &CpuContext) -> u32 {
    let pcr = ctx.r[13] as u32;
    if pcr == 0 {
        0
    } else {
        mem.read_be_u32(pcr + 0x100)
    }
}

/// The guest object behind a handle, including the current-thread pseudo handle.
pub(crate) fn handle_object(
    rt: &XenRuntime,
    mem: &GuestMemory,
    ctx: &CpuContext,
    handle: u32,
) -> Option<u32> {
    if handle == CURRENT_THREAD {
        return Some(current_kthread(mem, ctx));
    }
    rt.object_ptr(handle)
}

/// Allocates a dispatcher header, lets `init` fill it, and writes its new handle to `handle_ptr`.
// shortcut: headers are never freed on NtClose (32 bytes each), add a free list if titles churn them.
fn new_handle(rt: &XenRuntime, handle_ptr: u32, init: impl FnOnce(u32)) -> u64 {
    let Ok(obj) = rt.memory.alloc_system(0x20, 16) else {
        return u64::from(status::NO_MEMORY);
    };
    init(obj);
    let h = rt.insert_object(KernelObject::Dispatcher(obj));
    if handle_ptr != 0 {
        rt.memory.write_be_u32(handle_ptr, h);
    }
    u64::from(status::SUCCESS)
}

fn current_tid(mem: &GuestMemory, ctx: &CpuContext) -> u32 {
    let pcr = ctx.r[13] as u32;
    if pcr == 0 {
        return 1;
    }
    let kthread = mem.read_be_u32(pcr + 0x100);
    if kthread == 0 {
        1
    } else {
        mem.read_be_u32(kthread + 0x14C).max(1)
    }
}

fn current_tls_dynamic(mem: &GuestMemory, ctx: &CpuContext) -> u32 {
    let pcr = ctx.r[13] as u32;
    if pcr == 0 {
        return 0;
    }
    let kthread = mem.read_be_u32(pcr + 0x100);
    if kthread == 0 {
        0
    } else {
        mem.read_be_u32(kthread + 0x068)
    }
}

/// `RtlNtStatusToDosError` for the statuses XenRust returns (Windows' table). Titles test the
/// Win32 code: Kinect Sports takes 2/3 (file/path not found) as optional and anything else as a
/// disc error. shortcut: other statuses keep their low 16 bits, as before.
fn nt_status_to_dos_error(st: u32) -> u32 {
    match st {
        0x0000_0103 => 997,             // PENDING -> ERROR_IO_PENDING
        0x0000_0102 => 258,             // TIMEOUT -> WAIT_TIMEOUT
        0x8000_0005 => 234,             // BUFFER_OVERFLOW -> ERROR_MORE_DATA
        0x8000_0006 => 18,              // NO_MORE_FILES
        0xC000_0001 => 31,              // UNSUCCESSFUL -> ERROR_GEN_FAILURE
        0xC000_0002 => 1,               // NOT_IMPLEMENTED -> ERROR_INVALID_FUNCTION
        0xC000_0008 => 6,               // INVALID_HANDLE
        0xC000_000D => 87,              // INVALID_PARAMETER
        0xC000_000F | 0xC000_0034 => 2, // NO_SUCH_FILE, OBJECT_NAME_NOT_FOUND
        0xC000_0011 => 38,              // END_OF_FILE -> ERROR_HANDLE_EOF
        0xC000_0017 => 8,               // NO_MEMORY -> ERROR_NOT_ENOUGH_MEMORY
        0xC000_0022 | 0xC000_00BA => 5, // ACCESS_DENIED, FILE_IS_A_DIRECTORY
        0xC000_0023 => 122,             // BUFFER_TOO_SMALL -> ERROR_INSUFFICIENT_BUFFER
        0xC000_0033 => 123,             // OBJECT_NAME_INVALID -> ERROR_INVALID_NAME
        0xC000_0035 => 183,             // OBJECT_NAME_COLLISION -> ERROR_ALREADY_EXISTS
        0xC000_003A => 3,               // OBJECT_PATH_NOT_FOUND
        0xC000_0043 => 32,              // SHARING_VIOLATION
        0xC000_007F => 112,             // DISK_FULL
        0xC000_00BB => 50,              // NOT_SUPPORTED
        0xC000_0101 => 145,             // DIRECTORY_NOT_EMPTY
        0xC000_0103 => 267,             // NOT_A_DIRECTORY -> ERROR_DIRECTORY
        _ => st & 0xFFFF,
    }
}

/// NT's answer for a path that does not exist: a missing parent folder (or device, such as an
/// absent `UPDATE:`) is `OBJECT_PATH_NOT_FOUND`, a missing last name `OBJECT_NAME_NOT_FOUND`.
/// Kinect Sports tells an absent title update or DLC (path) from a missing asset file (name).
fn missing_file_status(rt: &XenRuntime, path: &str) -> u32 {
    match path.trim_end_matches('\\').rsplit_once('\\') {
        Some((parent, _)) if rt.vfs.stat(parent).is_none() => status::OBJECT_PATH_NOT_FOUND,
        _ => status::OBJECT_NAME_NOT_FOUND,
    }
}

/// Now, in 100 ns units since 1601-01-01.
pub fn filetime_now() -> u64 {
    let unix_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    116_444_736_000_000_000u64.saturating_add(unix_ns / 100)
}

/// How long until an NT time: negative is relative (100 ns units), positive an absolute FILETIME.
fn due_in(raw: i64) -> Duration {
    if raw <= 0 {
        return Duration::from_micros(raw.unsigned_abs() / 10);
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64
        / 100
        + 116_444_736_000_000_000;
    Duration::from_micros((raw as u64).saturating_sub(now) / 10)
}

fn parse_nt_timeout(mem: &GuestMemory, ptr: u32) -> Option<Duration> {
    if ptr == 0 {
        return None;
    }
    Some(due_in(mem.read_be_u64(ptr) as i64))
}

fn read_ansi_string(mem: &GuestMemory, ansi_ptr: u32) -> String {
    if ansi_ptr == 0 {
        return String::new();
    }
    let len = usize::from(mem.read_be_u16(ansi_ptr));
    let buf_ptr = mem.read_be_u32(ansi_ptr + 4);
    if buf_ptr == 0 || len == 0 {
        return String::new();
    }
    let bytes = mem.read_bytes(buf_ptr, len);
    String::from_utf8_lossy(&bytes).into_owned()
}

fn read_object_attr_path(mem: &GuestMemory, attr_ptr: u32) -> String {
    if attr_ptr == 0 {
        return String::new();
    }
    let name_ptr = mem.read_be_u32(attr_ptr + 4);
    read_ansi_string(mem, name_ptr)
}

/// Number of lightweight user-space `spin_loop` polls per `yield_now()` syscall during tight
/// `Sleep(0)` loops (e.g., VP8's row-dependency spin-wait at `0x82CFE9F8`). Avoids trapping into
/// Windows `SwitchToThread` 500k+ times/sec without introducing timer-resolution sleep stalls.
const SLEEP_ZERO_YIELD_INTERVAL: u32 = 8;

/// Returns `true` when this `Sleep(0)` call should invoke `std::thread::yield_now()`.
#[inline]
fn should_yield_sleep_zero(counter: u32) -> bool {
    counter.is_multiple_of(SLEEP_ZERO_YIELD_INTERVAL)
}

fn yield_sleep_zero() {
    thread_local! {
        static CALLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    let n = CALLS.with(|c| {
        let v = c.get();
        c.set(v.wrapping_add(1));
        v
    });
    if should_yield_sleep_zero(n) {
        std::thread::yield_now();
    } else {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// `NtQueryDirectoryFile`'s name mask: `*` any run, `?` one character, case-insensitive.
fn wildcard_match(mask: &str, name: &str) -> bool {
    fn go(m: &[u8], n: &[u8]) -> bool {
        match (m.first(), n.first()) {
            (None, None) => true,
            (Some(b'*'), _) => go(&m[1..], n) || (!n.is_empty() && go(m, &n[1..])),
            (Some(b'?'), Some(_)) => go(&m[1..], &n[1..]),
            (Some(a), Some(b)) => a.eq_ignore_ascii_case(b) && go(&m[1..], &n[1..]),
            _ => false,
        }
    }
    go(mask.as_bytes(), name.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_and_sleeps_last_as_long_as_the_game_asks() {
        // Waits over 1 s used to end at 1 s, absolute ones at 10 ms, and sleeps at 100 ms.
        let rt = XenRuntime::new().expect("runtime");
        let mem = &rt.memory;
        let due = mem.alloc_system(8, 8).unwrap();
        assert_eq!(parse_nt_timeout(mem, 0), None, "no pointer: for ever");
        mem.write_be_u64(due, (-50_000_000i64) as u64);
        assert_eq!(parse_nt_timeout(mem, due), Some(Duration::from_secs(5)));
        mem.write_be_u64(due, filetime_now() + 20_000_000);
        let left = parse_nt_timeout(mem, due).unwrap();
        assert!((1.5..=2.0).contains(&left.as_secs_f32()), "{left:?}");
        mem.write_be_u64(due, 1);
        assert_eq!(
            parse_nt_timeout(mem, due),
            Some(Duration::ZERO),
            "long past"
        );

        let mut ctx = CpuContext::new(mem.base_ptr(), std::ptr::null_mut());
        mem.write_be_u64(due, (-1_500_000i64) as u64);
        ctx.r[3..6].copy_from_slice(&[1, 0, u64::from(due)]);
        let start = std::time::Instant::now();
        dispatch_xboxkrnl(&rt, &mut ctx, 0x005A);
        assert!(start.elapsed() >= Duration::from_millis(150));
    }

    #[test]
    fn xconfig_gives_the_language_its_country_and_1_for_other_settings() {
        let rt = XenRuntime::new().expect("runtime");
        rt.set_language(crate::locale::XboxLanguage::Spanish);
        let mut ctx = CpuContext::new(rt.memory.base_ptr(), std::ptr::null_mut());
        let buf = rt.memory.alloc_system(4, 4).unwrap();
        // ExGetXConfigSetting(XCONFIG_USER_CATEGORY, setting, buf, size, null).
        let mut get = |setting: u64, size: u64| {
            rt.memory.write_be_u32(buf, 0xDEAD_BEEF);
            ctx.r[3..8].copy_from_slice(&[3, setting, u64::from(buf), size, 0]);
            dispatch_xboxkrnl(&rt, &mut ctx, 0x0010);
            if size == 1 {
                u32::from(rt.memory.read_u8(buf))
            } else {
                rt.memory.read_be_u32(buf)
            }
        };
        assert_eq!(get(0x09, 4), 5, "language: Spanish");
        assert_eq!(get(0x0E, 1), 31, "country: Spain, not 88 (Russia)");
        assert_eq!(
            get(0x0A, 4),
            1,
            "video flags: as before languages, not the language"
        );
    }

    #[test]
    fn sleep_zero_yields_periodically_between_spin_hints() {
        let yields: Vec<u32> = (0..24).filter(|&i| should_yield_sleep_zero(i)).collect();
        assert_eq!(yields, vec![0, 8, 16]);
    }
}

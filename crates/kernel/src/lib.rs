//! Native Xbox 360 Kernel, XAM, ISO-backed VFS, and Kinect bridge for XenRust (Steps 5.1–5.4).

pub mod avatar;
pub mod content;
pub mod dispatcher;
mod jumps;
pub mod ldi;
pub mod locale;
pub mod objects;
pub mod runtime;
pub mod vfs;
pub mod xam;
pub mod xboxkrnl;
pub mod xctd;

pub use avatar::{
    AvatarAppearance, AvatarBodyType, AvatarFileFormat, AvatarProfile, DETAIL_TEX_SIZE,
    detail_uv_for_pos, render_detail_atlas_rgba, sample_detail_overlay,
};
pub use locale::XboxLanguage;
pub use objects::{
    HandleTable, KernelFile, KernelMutant, KernelObject, KernelThread, NotifyListener,
    init_thread_context, setup_guest_thread, status,
};
pub use runtime::{
    FuncTableEntry, KinectMotorCmd, KinectPreview, KinectUiMode, PresentedFrame, RecompiledFn,
    RuntimeInterpreterHooks, XenRuntime, current_guest_ctx, xenrust_call_hook, xenrust_call_import,
    xenrust_call_indirect, xenrust_call_interpreted, xenrust_longjmp, xenrust_mmio_read32,
    xenrust_mmio_write32, xenrust_resolve_tail, xenrust_timebase,
};
pub use vfs::{IpkHeader, UBIART_IPK_MAGIC, VirtualFs};
pub use xam::{JD2015_XAM_ORDINALS, dispatch_nui_hook, dispatch_xam, nui_hook};
pub use xboxkrnl::{JD2015_XBOXKRNL_ORDINALS, dispatch_xboxkrnl};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use xenrust_cpu::CpuContext;
    use xenrust_kinect::frame::{FRAME_SIZE, SkeletonFrame};
    use xenrust_xex::XexImage;

    #[test]
    fn lookup_compiled_handles_dense_direct_sparse_and_dynamic_tables() {
        unsafe extern "C" fn f1(_ctx: *mut CpuContext) {}
        unsafe extern "C" fn f2(_ctx: *mut CpuContext) {}
        unsafe extern "C" fn f3(_ctx: *mut CpuContext) {}

        // 1. Dense static table uses O(1) direct table and skips dynamic mutex when empty.
        let rt = XenRuntime::new().expect("create runtime");
        rt.register_function_table(&[
            FuncTableEntry {
                guest_addr: 0x8200_0104,
                _pad: 0,
                host_fn: f2,
                tail_fn: 0,
            },
            FuncTableEntry {
                guest_addr: 0x8200_0000,
                _pad: 0,
                host_fn: f1,
                tail_fn: 0,
            },
        ]);
        assert!(rt.lookup_compiled(0x8200_0000).is_some());
        assert!(rt.lookup_compiled(0x8200_0104).is_some());
        assert_eq!(
            rt.lookup_compiled(0x8200_0000).unwrap() as usize,
            f1 as *const () as usize
        );
        assert_eq!(
            rt.lookup_compiled(0x8200_0104).unwrap() as usize,
            f2 as *const () as usize
        );
        // Misses: below base, unaligned inside range, gap inside range, above max.
        assert!(rt.lookup_compiled(0x81FF_FFFC).is_none());
        assert!(rt.lookup_compiled(0x8200_0002).is_none());
        assert!(rt.lookup_compiled(0x8200_0004).is_none());
        assert!(rt.lookup_compiled(0x8200_0108).is_none());
        // Dynamic registration still works alongside the static table.
        rt.register_function(0x8300_0000, f3);
        assert_eq!(
            rt.lookup_compiled(0x8300_0000).unwrap() as usize,
            f3 as *const () as usize
        );

        // 2. Sparse static table (>32 MiB span) falls back cleanly to binary search.
        let rt_sparse = XenRuntime::new().expect("create runtime");
        rt_sparse.register_function_table(&[
            FuncTableEntry {
                guest_addr: 0x8200_0000,
                _pad: 0,
                host_fn: f1,
                tail_fn: 0,
            },
            FuncTableEntry {
                guest_addr: 0x9000_0000,
                _pad: 0,
                host_fn: f2,
                tail_fn: 0,
            },
        ]);
        assert_eq!(
            rt_sparse.lookup_compiled(0x8200_0000).unwrap() as usize,
            f1 as *const () as usize
        );
        assert_eq!(
            rt_sparse.lookup_compiled(0x9000_0000).unwrap() as usize,
            f2 as *const () as usize
        );
        assert!(rt_sparse.lookup_compiled(0x8800_0000).is_none());
    }

    #[test]
    fn swaps_wait_for_the_next_60hz_slot_and_late_swaps_never_wait() {
        use std::time::{Duration, Instant};
        let ms = |n: f64| Duration::from_secs_f64(n / 1000.0);
        let t0 = Instant::now();
        let mut p = runtime::SwapPacer::default();
        assert_eq!(p.delay(t0), Duration::ZERO);
        // A swap 1 ms later waits out the rest of the frame; so does the next one.
        let d = p.delay(t0 + ms(1.0));
        assert!(d > ms(15.6) && d < ms(15.7), "{d:?}");
        let d = p.delay(t0 + ms(17.0));
        assert!(d > ms(16.2) && d < ms(16.4), "{d:?}");
        // Late swaps go at once and do not bank the time they missed.
        assert_eq!(p.delay(t0 + ms(80.0)), Duration::ZERO);
        let d = p.delay(t0 + ms(81.0));
        assert!(d > ms(15.6) && d < ms(15.7), "{d:?}");
    }

    #[test]
    fn covers_all_388_jd2015_imports_with_zero_gaps() {
        assert_eq!(JD2015_XBOXKRNL_ORDINALS.len(), 207);
        assert_eq!(JD2015_XAM_ORDINALS.len(), 181);
        for &ord in JD2015_XBOXKRNL_ORDINALS {
            assert!(xboxkrnl::is_handled_ordinal(ord));
        }
        for &ord in JD2015_XAM_ORDINALS {
            assert!(xam::is_handled_ordinal(ord));
        }
    }

    #[test]
    fn xma_create_context_hands_out_guest_pointers_that_release_takes_back() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        let out = rt.memory.alloc_system(8, 8).unwrap();
        let create = |ctx: &mut CpuContext| {
            ctx.r[3] = u64::from(out);
            rt.handle_import(ctx, 0, 0x0224);
            assert_eq!(ctx.r[3], 0, "XMACreateContext succeeds");
            rt.memory.read_be_u32(out)
        };
        let (a, b) = (create(&mut ctx), create(&mut ctx));
        // Games copy their 64-byte XMA_CONTEXT_DATA straight into the pointer: it must be guest physical RAM.
        assert!(a >= 0xA000_0000, "context pointer {a:#X}");
        assert_eq!(b, a + 64);
        rt.memory.write_be_u32(b + 60, 0x1234_5678);
        assert_eq!(rt.memory.read_be_u32(b + 60), 0x1234_5678);
        ctx.r[3] = u64::from(a);
        rt.handle_import(&mut ctx, 0, 0x0226);
        assert_eq!(
            create(&mut ctx),
            a,
            "XMAReleaseContext frees the slot its pointer names"
        );
    }

    #[test]
    fn xam_input_get_keystroke_ex_writes_the_pressed_pad_button_then_reports_empty() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        rt.input.lock().unwrap().script = vec![(0.0, xenrust_input::buttons::A)];
        let (user, ks) = (
            rt.memory.alloc_system(4, 4).unwrap(),
            rt.memory.alloc_system(8, 8).unwrap(),
        );
        rt.memory.write_be_u32(user, 0xFF);
        let poll = |ctx: &mut CpuContext| {
            // XINPUT_FLAG_ANY_USER | XINPUT_FLAG_KEYBOARD, as JD2015 asks.
            (ctx.r[3], ctx.r[4], ctx.r[5]) = (u64::from(user), 0x4000_0002, u64::from(ks));
            rt.handle_import(ctx, 1, 0x0198);
            ctx.r[3]
        };
        assert_eq!(poll(&mut ctx), 0);
        // X_INPUT_KEYSTROKE { virtual_key, unicode, flags: be u16, user_index, hid_code: u8 }
        assert_eq!(rt.memory.read_bytes(ks, 8), [0x58, 0x00, 0, 0, 0, 1, 0, 0]);
        assert_eq!(
            rt.memory.read_be_u32(user),
            0,
            "ANY_USER returns the user who pressed"
        );
        assert_eq!(poll(&mut ctx), 0x10D2, "ERROR_EMPTY while A stays held");
    }

    #[test]
    fn xam_input_get_capabilities_ex_reads_the_user_from_its_second_argument() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        let caps = rt.memory.alloc_system(32, 8).unwrap();
        for (user, want) in [(0, 0), (3, 1167)] {
            // XamInputGetCapabilitiesEx(unk = 1, user_index, flags = GAMEPAD, caps_ex)
            (ctx.r[3], ctx.r[4], ctx.r[5], ctx.r[6]) = (1, user, 1, u64::from(caps));
            rt.handle_import(&mut ctx, 1, 0x02AD);
            assert_eq!(ctx.r[3], want, "user {user}");
        }
        assert_eq!(
            rt.memory.read_bytes(caps, 2),
            [0, 0],
            "caps zeroed for an absent pad"
        );
        (ctx.r[3], ctx.r[4], ctx.r[5], ctx.r[6]) = (1, 0xFF, 1, u64::from(caps));
        rt.handle_import(&mut ctx, 1, 0x02AD);
        assert_eq!(
            rt.memory.read_bytes(caps, 2),
            [1, 1],
            "XINPUT_DEVTYPE_GAMEPAD on slot 0"
        );
    }

    #[test]
    fn xam_show_device_selector_ui_picks_the_hard_drive_and_completes_the_overlapped() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        let (dev, ov) = (
            rt.memory.alloc_system(4, 4).unwrap(),
            rt.memory.alloc_system(0x1C, 8).unwrap(),
        );
        rt.memory.write_be_u32(ov, 997);
        // XamShowDeviceSelectorUI(user, content_type, flags, total_requested, device_id_ptr, overlapped)
        ctx.r[3..9].copy_from_slice(&[0, 1, 0, 0x10_0000, u64::from(dev), u64::from(ov)]);
        rt.handle_import(&mut ctx, 1, 0x02CB);
        assert_eq!(ctx.r[3], 997, "ERROR_IO_PENDING");
        assert_eq!(rt.memory.read_be_u32(dev), 1, "the HDD device id");
        assert_eq!(rt.memory.read_be_u32(ov), 0, "XAM_OVERLAPPED.result");
    }

    #[test]
    fn the_games_kinect_tuner_asks_the_camera_thread_to_tilt_once() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        assert!(!rt.take_kinect_tune_request());
        rt.handle_import(&mut ctx, 1, 0x046B); // XamShowNuiTroubleshooterUI
        assert_eq!(ctx.r[3], 0);
        assert!(rt.take_kinect_tune_request());
        assert!(!rt.take_kinect_tune_request(), "one request, one tune");
    }

    /// An empty folder under `target/` for one test's saves.
    fn test_save_root(name: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-saves")
            .join(name);
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// A runtime whose saves go to `root`, with a zeroed stack so stack arguments read 0.
    fn runtime_with_saves(root: &Path) -> (XenRuntime, CpuContext) {
        let mut rt = XenRuntime::new().expect("create runtime");
        rt.vfs.set_save_root(root.to_path_buf());
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        let stack = rt.memory.alloc_system(0x100, 16).unwrap();
        let _ = rt.memory.write_bytes(stack, &[0; 0x100]);
        ctx.r[1] = u64::from(stack);
        (rt, ctx)
    }

    fn guest_bytes(rt: &XenRuntime, bytes: &[u8]) -> u32 {
        let p = rt
            .memory
            .alloc_system(bytes.len().max(4) as u32, 8)
            .unwrap();
        let _ = rt.memory.write_bytes(p, bytes);
        p
    }

    /// A guest `OBJECT_ATTRIBUTES` naming `path`.
    fn guest_object_attributes(rt: &XenRuntime, path: &str) -> u32 {
        let text = guest_bytes(rt, path.as_bytes());
        let ansi = guest_bytes(rt, &[0; 8]);
        rt.memory.write_be_u16(ansi, path.len() as u16);
        rt.memory.write_be_u16(ansi + 2, path.len() as u16);
        rt.memory.write_be_u32(ansi + 4, text);
        let attr = guest_bytes(rt, &[0; 0xC]);
        rt.memory.write_be_u32(attr + 4, ansi);
        attr
    }

    /// A saved-game `XCONTENT_DATA` on the hard drive (device 1) named `file_name`.
    fn guest_content_data(rt: &XenRuntime, file_name: &str) -> u32 {
        let d = guest_bytes(rt, &[0; 0x134]);
        rt.memory.write_be_u32(d, 1);
        rt.memory.write_be_u32(d + 4, 1);
        for (i, c) in "Just Dance 2015".encode_utf16().enumerate() {
            rt.memory.write_be_u16(d + 8 + 2 * i as u32, c);
        }
        let _ = rt.memory.write_bytes(d + 0x108, file_name.as_bytes());
        d
    }

    /// XamContentCreateEx(user 0, root_name, content_data, flags, disposition_ptr, 0, 0, size).
    fn content_create(
        rt: &XenRuntime,
        ctx: &mut CpuContext,
        root: u32,
        data: u32,
        flags: u64,
    ) -> (u64, u32) {
        let disposition = guest_bytes(rt, &[0; 4]);
        let args = [0, root, data, 0, disposition, 0, 0, 0x62_9000].map(u64::from);
        ctx.r[3..11].copy_from_slice(&args);
        ctx.r[6] = flags;
        rt.handle_import(ctx, 1, 0x0259);
        (ctx.r[3], rt.memory.read_be_u32(disposition))
    }

    #[test]
    fn data_patches_change_only_matching_bytes_even_across_reads() {
        let p = [vfs::DataPatch {
            path: "Bundle_X360.ipk",
            offset: 10,
            original: b"abcd",
            replacement: b"ABCD",
        }];
        let mut whole = *b"0123456789abcdef";
        vfs::apply_patches(&p, "bundle_x360.ipk", 0, &mut whole);
        assert_eq!(&whole, b"0123456789ABCDef");
        // A read that ends inside the patch, then the read that follows it.
        let (mut head, mut tail) = (*b"89ab", *b"cdef");
        vfs::apply_patches(&p, "Bundle_X360.ipk", 8, &mut head);
        vfs::apply_patches(&p, "Bundle_X360.ipk", 12, &mut tail);
        assert_eq!((&head, &tail), (b"89AB", b"CDef"));
        // Other bytes there (another edition of the game) and other files stay as they are.
        let mut other = *b"89xbcd";
        vfs::apply_patches(&p, "Bundle_X360.ipk", 8, &mut other);
        assert_eq!(&other, b"89xbcd");
        let mut file = *b"abcd";
        vfs::apply_patches(&p, "Song_X360.ipk", 10, &mut file);
        assert_eq!(&file, b"abcd");
        // The shipped patches only shrink a scale, the last 8 bytes of an actor's position,
        // depth, angle and scale, to 0.001. A scale of 0 made the hand's hit test pick the
        // hidden button, so A on a song opened the online mode.
        let tiny = 0.001f32.to_be_bytes();
        for patch in vfs::JD2015_DATA_PATCHES {
            assert_eq!(patch.original.len(), 24);
            assert_eq!(patch.replacement.len(), 24);
            assert_eq!(patch.replacement[16..20], tiny);
            assert_eq!(patch.replacement[20..], tiny);
            assert_eq!(patch.original[..16], patch.replacement[..16]);
        }
    }

    #[test]
    fn reading_profile_settings_first_tells_the_size() {
        // Without the size Kinect Party gets no voice engine and crashes.
        let root = test_save_root("profile");
        let (rt, mut ctx) = runtime_with_saves(&root);
        let m = &rt.memory;
        // A number, and a text of up to 0x20 bytes.
        let ids = [0x1004_0001u32, 0x4020_0002].map(u32::to_be_bytes).concat();
        let ids = guest_bytes(&rt, &ids);
        let (size, buf) = (guest_bytes(&rt, &[0; 4]), guest_bytes(&rt, &[0xFF; 0x80]));
        let stack = ctx.r[1] as u32;
        let mut read = |user: u32, buf: u32| {
            for (r, a) in (ctx.r[3..].iter_mut()).zip([0, user, 0, 0, 2, ids, size, buf]) {
                *r = u64::from(a);
            }
            rt.handle_import(&mut ctx, 1, 0x0219);
            ctx.r[3] as u32
        };
        assert_eq!(read(0, 0), 122, "ERROR_INSUFFICIENT_BUFFER");
        assert_eq!(m.read_be_u32(size), 8 + 2 * 0x28 + 0x20);
        assert_eq!(read(3, buf), 0x65B, "nobody is signed in there");
        assert_eq!(read(0, buf), 0);
        assert_eq!((m.read_be_u32(buf), m.read_be_u32(buf + 4)), (2, buf + 8));
        // The second setting: no value, its id and its type.
        assert_eq!(m.read_be_u32(buf + 0x30), 0);
        assert_eq!(m.read_be_u32(buf + 0x40), 0x4020_0002);
        assert_eq!(m.read_u8(buf + 0x48), 4);
        // With an overlapped block the results go there.
        let ov = guest_bytes(&rt, &[0; 0x1C]);
        m.write_be_u32(stack + 0x54, ov);
        assert_eq!(read(0, buf), 997, "ERROR_IO_PENDING");
        assert_eq!((m.read_be_u32(ov), m.read_be_u32(ov + 0x18)), (0, 0));
        assert_eq!(read(3, buf), 997);
        assert_eq!(m.read_be_u32(ov), 0x65B);
        assert_eq!(m.read_be_u32(ov + 0x18), 0x8007_0525);
    }

    #[test]
    fn a_read_s_completion_routine_runs_in_the_next_alertable_wait() {
        // Kinect Party reads a table of contents this way and waits for the routine's event.
        extern "C" fn routine(ctx: *mut CpuContext) {
            // SAFETY: called by the runtime with its live context.
            let ctx = unsafe { &mut *ctx };
            // SAFETY: the context's runtime outlives the call.
            let rt = unsafe { &*(ctx.runtime as *const XenRuntime) };
            // Its context: the event to set and where to leave its arguments.
            let at = ctx.r[3] as u32;
            rt.memory.write_be_u32(at + 4, ctx.r[4] as u32);
            ctx.r[3] = u64::from(rt.memory.read_be_u32(at));
            ctx.r[4] = 0;
            rt.handle_import(ctx, 0, 0x00F6); // NtSetEvent
            ctx.r[1] = 0;
        }
        let root = test_save_root("apc");
        let (rt, mut ctx) = runtime_with_saves(&root);
        let m = &rt.memory;
        rt.register_function(0x8200_0100, routine);
        let save = guest_bytes(&rt, b"save\0");
        let data = guest_content_data(&rt, "savegame");
        assert_eq!(content_create(&rt, &mut ctx, save, data, 2), (0, 1));
        let call = |ctx: &mut CpuContext, ordinal: u16, args: &[u32]| {
            for (r, a) in ctx.r[3..].iter_mut().zip(args) {
                *r = u64::from(*a);
            }
            rt.handle_import(ctx, 0, ordinal);
            ctx.r[3] as u32
        };
        let (out, io, now) = (
            guest_bytes(&rt, &[0; 8]),
            guest_bytes(&rt, &[0; 8]),
            guest_bytes(&rt, &[0; 8]),
        );
        let attr = guest_object_attributes(&rt, "save:\\savedata");
        // FILE_OPEN_IF, then six bytes to read.
        let open = [out, 0x4010_0080, attr, io, 0, 0x80, 0, 3];
        assert_eq!(call(&mut ctx, 0x00D2, &open), 0);
        let file = m.read_be_u32(out);
        let text = guest_bytes(&rt, b"dancer");
        assert_eq!(
            call(&mut ctx, 0x00FF, &[file, 0, 0, 0, io, text, 6, now]),
            0
        );
        // NtCreateEvent(out, attr, notification, unsignaled)
        assert_eq!(call(&mut ctx, 0x00D1, &[out, 0, 0, 0]), 0);
        let event = m.read_be_u32(out);
        let context = guest_bytes(&rt, &event.to_be_bytes().repeat(2));
        let (sp, buf) = (ctx.r[1], guest_bytes(&rt, &[0; 8]));

        // NtWaitForSingleObjectEx(event, mode, alertable, timeout)
        let (alertable, plain) = ([event, 1, 1, now], [event, 1, 0, now]);
        // XAPI marks the routine with the lowest bit. A read that fails calls none.
        let mut read = [file, 0, 0x8200_0101, context, io, buf, 6, now];
        read[7] = guest_bytes(&rt, &100u64.to_be_bytes());
        assert_eq!(call(&mut ctx, 0x00F0, &read), status::END_OF_FILE);
        assert_eq!(call(&mut ctx, 0x00FD, &alertable), status::TIMEOUT);

        read[7] = now;
        assert_eq!(call(&mut ctx, 0x00F0, &read), 0);
        // Not in a wait that isn't alertable, nor in another thread's.
        assert_eq!(call(&mut ctx, 0x00FD, &plain), status::TIMEOUT);
        std::thread::scope(|s| {
            s.spawn(|| {
                let runtime = (&rt as *const XenRuntime).cast_mut().cast();
                let mut other = CpuContext::new(rt.memory.base_ptr(), runtime);
                assert_eq!(call(&mut other, 0x00FD, &alertable), status::TIMEOUT);
            });
        });
        assert_eq!(call(&mut ctx, 0x00FD, &alertable), status::USER_APC);
        assert_eq!(m.read_be_u32(context + 4), io, "the io status block");
        assert_eq!(ctx.r[1], sp, "the waiting function's stack");
        // Once only, and what it set ends the wait.
        assert_eq!(call(&mut ctx, 0x00FD, &alertable), 0);
    }

    #[test]
    fn content_paths_stay_inside_their_save_folder() {
        let vfs = vfs::VirtualFs::new();
        let dir = PathBuf::from("saves").join("pkg");
        vfs.mount_content("save", dir.clone());
        assert_eq!(vfs.host_path("save:\\savedata"), Some(dir.join("savedata")));
        assert_eq!(
            vfs.host_path("\\??\\SAVE:\\a\\b"),
            Some(dir.join("a").join("b"))
        );
        assert_eq!(vfs.host_path("save:\\..\\..\\outside"), None);
        assert_eq!(vfs.host_path("game:\\default.xex"), None);
        vfs.unmount_content("SAVE");
        assert_eq!(vfs.host_path("save:\\savedata"), None);
    }

    #[test]
    fn content_create_mounts_a_host_save_folder_the_game_writes_and_reads() {
        let root = test_save_root("create");
        let (rt, mut ctx) = runtime_with_saves(&root);
        let m = &rt.memory;
        let save = guest_bytes(&rt, b"save\0");
        let data = guest_content_data(&rt, "savegame");
        // CREATE_ALWAYS | 0x10, as JD2015 saves.
        assert_eq!(
            content_create(&rt, &mut ctx, save, data, 0x12),
            (0, 1),
            "created"
        );
        let package = root
            .join(format!("{:08X}", rt.title_id()))
            .join("00000001")
            .join("savegame");
        assert!(package.is_dir(), "{}", package.display());

        // NtCreateFile(handle_ptr, access, obj_attr, io_status, alloc, attributes, share, FILE_OPEN_IF)
        let (handle, io) = (guest_bytes(&rt, &[0; 4]), guest_bytes(&rt, &[0; 8]));
        let open = |ctx: &mut CpuContext, disposition: u32| {
            let attr = guest_object_attributes(&rt, "save:\\savedata");
            let args = [handle, 0x4010_0080, attr, io, 0, 0x80, 0, disposition].map(u64::from);
            ctx.r[3..11].copy_from_slice(&args);
            rt.handle_import(ctx, 0, 0x00D2);
            ctx.r[3]
        };
        assert_eq!(open(&mut ctx, 3), 0);
        assert_eq!(m.read_be_u32(io + 4), 2, "FILE_CREATED");
        let h = m.read_be_u32(handle);
        // NtWriteFile(handle, event, apc, apc_context, io_status, buffer, length, byte_offset)
        let text = guest_bytes(&rt, b"dancer");
        ctx.r[3..11].copy_from_slice(&[h, 0, 0, 0, io, text, 6, 0].map(u64::from));
        rt.handle_import(&mut ctx, 0, 0x00FF);
        assert_eq!((ctx.r[3], m.read_be_u32(io + 4)), (0, 6));
        assert_eq!(std::fs::read(package.join("savedata")).unwrap(), b"dancer");
        // NtReadFile from byte 2.
        let (offset, out) = (guest_bytes(&rt, &[0; 8]), guest_bytes(&rt, &[0; 8]));
        m.write_be_u64(offset, 2);
        ctx.r[3..11].copy_from_slice(&[h, 0, 0, 0, io, out, 4, offset].map(u64::from));
        rt.handle_import(&mut ctx, 0, 0x00F0);
        assert_eq!(ctx.r[3], 0);
        assert_eq!(m.read_bytes(out, 4), b"ncer");
        assert_eq!(open(&mut ctx, 3), 0);
        assert_eq!(m.read_be_u32(io + 4), 1, "FILE_OPENED");

        // XamContentClose(root_name, overlapped): `save:` is gone, the files stay.
        ctx.r[3..5].copy_from_slice(&[u64::from(save), 0]);
        rt.handle_import(&mut ctx, 1, 0x025A);
        assert_eq!(ctx.r[3], 0);
        // No `save:` device any more: the path, not just the name, is missing (as NT and Xenia).
        assert_eq!(open(&mut ctx, 3), 0xC000_003A, "OBJECT_PATH_NOT_FOUND");
        assert!(package.join("savedata").is_file());

        assert_eq!(
            content_create(&rt, &mut ctx, save, data, 3),
            (0, 2),
            "OPEN_EXISTING"
        );
        assert_eq!(
            content_create(&rt, &mut ctx, save, data, 1).0,
            0xB7,
            "CREATE_NEW: exists"
        );
        let bad = guest_content_data(&rt, "..");
        assert_eq!(
            content_create(&rt, &mut ctx, save, bad, 2).0,
            0x7B,
            "ERROR_INVALID_NAME"
        );
    }

    #[test]
    fn downloadable_content_is_enumerated_and_opens_fully_licensed() {
        let root = test_save_root("dlc");
        let (rt, mut ctx) = runtime_with_saves(&root);
        let m = &rt.memory;
        // An installed package: its folder and header, as content::install_dlc leaves them.
        let types = root.join(format!("{:08X}", rt.title_id())).join("00000002");
        std::fs::create_dir_all(types.join("CC5E005D")).unwrap();
        let mut header = [0u8; content::CONTENT_DATA_SIZE];
        header[..4].copy_from_slice(&1u32.to_be_bytes());
        header[4..8].copy_from_slice(&2u32.to_be_bytes());
        header[0x108..0x110].copy_from_slice(b"CC5E005D");
        std::fs::write(types.join("CC5E005D.header"), header).unwrap();

        // XamContentCreateEnumerator(0xFE, any device, type 2, 0, 8 a call, size_ptr, handle_ptr),
        // as JD2015 lists its songs.
        let (size, handle) = (guest_bytes(&rt, &[0; 4]), guest_bytes(&rt, &[0; 4]));
        ctx.r[3..10].copy_from_slice(&[0xFE, 0, 2, 0, 8, size, handle].map(u64::from));
        rt.handle_import(&mut ctx, 1, 0x025C);
        assert_eq!((ctx.r[3], m.read_be_u32(size)), (0, 8 * 0x134));
        // XamEnumerate(handle, 0, buffer, size, returned_ptr, no overlapped): the package, then none.
        let (buf, returned) = (guest_bytes(&rt, &[0; 8 * 0x134]), guest_bytes(&rt, &[0; 4]));
        let enumerate = |ctx: &mut CpuContext| {
            let h = m.read_be_u32(handle);
            ctx.r[3..9].copy_from_slice(&[h, 0, buf, 8 * 0x134, returned, 0].map(u64::from));
            rt.handle_import(ctx, 1, 0x0250);
            (ctx.r[3], m.read_be_u32(returned))
        };
        assert_eq!(enumerate(&mut ctx), (0, 1));
        assert_eq!(m.read_bytes(buf, 0x134), header);
        assert_eq!(enumerate(&mut ctx), (0x12, 0), "ERROR_NO_MORE_FILES");

        // XamContentCreateEx(OPEN_EXISTING) on the listed data: mounted and fully licensed.
        let (dlc, disposition, license) = (
            guest_bytes(&rt, b"dlc\0"),
            guest_bytes(&rt, &[0; 4]),
            guest_bytes(&rt, &[0; 4]),
        );
        let args = [0, dlc, buf, 3, disposition, license, 0, 0].map(u64::from);
        ctx.r[3..11].copy_from_slice(&args);
        rt.handle_import(&mut ctx, 1, 0x0259);
        let got = (ctx.r[3], m.read_be_u32(disposition), m.read_be_u32(license));
        assert_eq!(got, (0, 2, 0xFFFF_FFFF));
        assert_eq!(
            rt.vfs.host_path("dlc:\\songs"),
            Some(types.join("CC5E005D").join("songs"))
        );
    }

    #[test]
    fn a_directory_search_keeps_its_pattern() {
        let root = test_save_root("dirpattern");
        let (rt, mut ctx) = runtime_with_saves(&root);
        let m = &rt.memory;
        let dir = root.join("pkg");
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["a.sav", "b.txt", "c.sav", "d.txt"] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        rt.vfs.mount_content("save", dir);
        let (handle, io) = (guest_bytes(&rt, &[0; 4]), guest_bytes(&rt, &[0; 8]));
        let attr = guest_object_attributes(&rt, "save:\\");
        ctx.r[3..9].copy_from_slice(&[handle, 0x10_0001, attr, io, 7, 1].map(u64::from));
        rt.handle_import(&mut ctx, 0, 0x00DF);
        let (h, info) = (m.read_be_u32(handle), guest_bytes(&rt, &[0; 0x200]));
        let mask = guest_bytes(&rt, &[0; 8]);
        m.write_be_u16(mask, 5);
        m.write_be_u32(mask + 4, guest_bytes(&rt, b"*.sav"));
        // FindFirstFile gives the pattern, FindNextFile gives none.
        let mut query = |mask: u32| {
            ctx.r[3..11].copy_from_slice(&[h, 0, 0, 0, io, info, 0x200, mask].map(u64::from));
            rt.handle_import(&mut ctx, 0, 0x00E4);
            (ctx.r[3], m.read_bytes(info + 0x40, 5))
        };
        assert_eq!(query(mask), (0, b"a.sav".to_vec()));
        assert_eq!(query(0), (0, b"c.sav".to_vec()));
        assert_eq!(query(0).0, 0x8000_0006, "NO_MORE_FILES");
    }

    #[test]
    fn directory_queries_list_a_mounted_content_folder() {
        let root = test_save_root("dirquery");
        let (rt, mut ctx) = runtime_with_saves(&root);
        let m = &rt.memory;
        let dir = root.join("pkg");
        std::fs::create_dir_all(dir.join("BreakFreeDLC")).unwrap();
        std::fs::write(dir.join("readme.txt"), b"hi").unwrap();
        rt.vfs.mount_content("dlc", dir);
        // NtOpenFile(handle_ptr, access, obj_attr, io_status, share, FILE_DIRECTORY_FILE), as
        // JD2015 opens a DLC's root.
        let (handle, io) = (guest_bytes(&rt, &[0; 4]), guest_bytes(&rt, &[0; 8]));
        let attr = guest_object_attributes(&rt, "dlc:\\");
        ctx.r[3..9].copy_from_slice(&[handle, 0x10_0001, attr, io, 7, 1].map(u64::from));
        rt.handle_import(&mut ctx, 0, 0x00DF);
        assert_eq!(ctx.r[3], 0);
        let h = m.read_be_u32(handle);
        let info = guest_bytes(&rt, &[0; 0x200]);
        // NtQueryDirectoryFile(handle, 0, 0, 0, io_status, info, length, mask): one entry a call.
        let query = |ctx: &mut CpuContext, mask: u32| {
            ctx.r[3..11].copy_from_slice(&[h, 0, 0, 0, io, info, 0x200, mask].map(u64::from));
            rt.handle_import(ctx, 0, 0x00E4);
            let len = m.read_be_u32(info + 0x3C) as usize;
            let name = String::from_utf8(m.read_bytes(info + 0x40, len)).unwrap();
            (ctx.r[3], m.read_be_u32(info + 0x38), name)
        };
        assert_eq!(query(&mut ctx, 0), (0, 0x10, "BreakFreeDLC".into()));
        assert_eq!(query(&mut ctx, 0), (0, 0x80, "readme.txt".into()));
        assert_eq!(m.read_be_u64(info + 0x28), 2, "size");
        assert_eq!(query(&mut ctx, 0).0, 0x8000_0006, "NO_MORE_FILES");
        // RestartScan (the 9th argument, on the stack) with a mask.
        m.write_be_u32(ctx.r[1] as u32 + 0x54, 1);
        let mask = guest_bytes(&rt, &[0; 8]);
        let text = guest_bytes(&rt, b"*.TXT");
        m.write_be_u16(mask, 5);
        m.write_be_u32(mask + 4, text);
        assert_eq!(query(&mut ctx, mask), (0, 0x80, "readme.txt".into()));
        let none = guest_bytes(&rt, &[0; 8]);
        let text = guest_bytes(&rt, b"*.bin");
        m.write_be_u16(none, 5);
        m.write_be_u32(none + 4, text);
        assert_eq!(query(&mut ctx, none).0, 0xC000_000F, "NO_SUCH_FILE");
    }

    /// The Break Free DLC, when the user's copy is unpacked under `generated/dlc_test`.
    #[test]
    #[ignore]
    fn a_real_just_dance_2015_dlc_installs_once() {
        let name = "CC5E005D5D6651AAA29A7B59043245BCE20904E455";
        let package = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../generated/dlc_test/555308CD/00000002")
            .join(name);
        let root = test_save_root("dlc_real");
        assert!(content::install_dlc(&root, &package).unwrap());
        assert!(!content::install_dlc(&root, &package).unwrap(), "installed");
        let listed = content::list(&root, 0x5553_08CD, 2);
        assert_eq!(listed.len(), 1);
        assert_eq!(&listed[0][0x108..0x132], name.as_bytes());
        let fat = root
            .join("555308CD/00000002")
            .join(name)
            .join("BreakFreeDLC/secure_fat.gf");
        assert_eq!(std::fs::metadata(fat).unwrap().len(), 2001);
    }

    #[test]
    fn content_get_creator_says_the_local_profile_made_its_saves() {
        let root = test_save_root("creator");
        let (rt, mut ctx) = runtime_with_saves(&root);
        let m = &rt.memory;
        let save = guest_bytes(&rt, b"save\0");
        let data = guest_content_data(&rt, "savegame");
        let (is_creator, xuid) = (guest_bytes(&rt, &[0; 4]), guest_bytes(&rt, &[0; 8]));
        let creator = |ctx: &mut CpuContext, data: u32| {
            // XamContentGetCreator(user, content_data, is_creator_ptr, creator_xuid_ptr, overlapped)
            ctx.r[3..8].copy_from_slice(&[0, data, is_creator, xuid, 0].map(u64::from));
            rt.handle_import(ctx, 1, 0x0262);
            ctx.r[3]
        };
        assert_eq!(
            creator(&mut ctx, data),
            3,
            "ERROR_PATH_NOT_FOUND before it is saved"
        );
        assert_eq!(content_create(&rt, &mut ctx, save, data, 0x12).0, 0);
        assert_eq!(creator(&mut ctx, data), 0);
        assert_eq!(m.read_be_u32(is_creator), 1);
        assert_eq!(m.read_be_u64(xuid), 0xE000_0000_0000_0001);
    }

    #[test]
    fn aggregate_enumeration_lists_the_saves_found_on_disk() {
        let root = test_save_root("enumerate");
        let (rt, mut ctx) = runtime_with_saves(&root);
        let m = &rt.memory;
        let save = guest_bytes(&rt, b"save\0");
        let data = guest_content_data(&rt, "savegame");
        assert_eq!(content_create(&rt, &mut ctx, save, data, 0x12).0, 0);

        // XamContentAggregateCreateEnumerator(xuid, device, content_type, title, handle_out)
        let handle = guest_bytes(&rt, &[0; 4]);
        ctx.r[3..8].copy_from_slice(&[0xE000_0000_0000_0001, 1, 1, 0, u64::from(handle)]);
        rt.handle_import(&mut ctx, 1, 0x0279);
        let out = guest_bytes(&rt, &[0; 4]);
        ctx.r[3..5].copy_from_slice(&[u64::from(m.read_be_u32(handle)), u64::from(out)]);
        rt.handle_import(&mut ctx, 1, 0x024F);
        let private = m.read_be_u32(out);
        // X_ENUMERATE_PARAM { user, flags, private + 0x18, buffer, size, items, items_returned_ptr }
        let (buffer, returned) = (guest_bytes(&rt, &[0; 0x200]), guest_bytes(&rt, &[0; 4]));
        let param = guest_bytes(&rt, &[0; 0x1C]);
        for (i, v) in [0, 0, private + 0x18, buffer, 0x200, 1, returned]
            .into_iter()
            .enumerate()
        {
            m.write_be_u32(param + 4 * i as u32, v);
        }
        let next = |ctx: &mut CpuContext| {
            ctx.r[3..7].copy_from_slice(&[0xFE, 0x2_000E, u64::from(param), 0]);
            rt.handle_import(ctx, 1, 0x01F4);
            (ctx.r[3], m.read_be_u32(returned))
        };
        assert_eq!(next(&mut ctx), (0, 1));
        // XCONTENT_AGGREGATE_DATA { XCONTENT_DATA, xuid @0x138, title_id @0x140 }
        assert_eq!(m.read_bytes(buffer + 0x108, 9), b"savegame\0");
        assert_eq!(m.read_bytes(buffer, 0x134), m.read_bytes(data, 0x134));
        assert_eq!(m.read_be_u64(buffer + 0x138), 0xE000_0000_0000_0001);
        assert_eq!(m.read_be_u32(buffer + 0x140), rt.title_id());
        assert_eq!(next(&mut ctx), (0x8007_0012, 0), "no more saves");
    }

    #[test]
    fn xam_content_get_device_data_describes_the_hard_drive_with_room_to_save() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        let data = rt.memory.alloc_system(0x50, 8).unwrap();
        // XamContentGetDeviceData(device_id, X_CONTENT_DEVICE_DATA*)
        ctx.r[3..5].copy_from_slice(&[1, u64::from(data)]);
        rt.handle_import(&mut ctx, 1, 0x025E);
        assert_eq!(ctx.r[3], 0);
        let m = &rt.memory;
        assert_eq!(
            (m.read_be_u32(data), m.read_be_u32(data + 4)),
            (1, 1),
            "id, HDD"
        );
        assert_eq!(m.read_be_u64(data + 8), 20 << 30, "total bytes");
        assert_eq!(m.read_be_u64(data + 0x10), 10 << 30, "free bytes");
        let name: Vec<u16> = (0..10)
            .map(|i| m.read_be_u16(data + 0x18 + 2 * i))
            .collect();
        assert_eq!(String::from_utf16_lossy(&name), "Hard Drive");
        assert_eq!(m.read_be_u16(data + 0x18 + 20), 0);

        ctx.r[3..5].copy_from_slice(&[7, u64::from(data)]);
        rt.handle_import(&mut ctx, 1, 0x025E);
        assert_eq!(ctx.r[3], 0x48F, "ERROR_DEVICE_NOT_CONNECTED");
    }

    #[test]
    fn xam_task_schedule_runs_the_task_with_its_message_before_returning() {
        let rt = XenRuntime::new().expect("create runtime");
        let thread = setup_guest_thread(&rt.memory, 1, 0x2_0000, None, 0, 0x8200_0000, 0, false)
            .expect("setup thread");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        init_thread_context(&mut ctx, &thread);
        // The task: `*r3 = 0x77`.
        let code = rt.memory.alloc_system(0x10, 16).unwrap();
        for (i, w) in [0x3880_0077u32, 0x9083_0000, 0x4E80_0020]
            .into_iter()
            .enumerate()
        {
            rt.memory.write_be_u32(code + i as u32 * 4, w);
        }
        let (message, handle) = (
            rt.memory.alloc_system(4, 4).unwrap(),
            rt.memory.alloc_system(4, 4).unwrap(),
        );
        let (sp, lr) = (ctx.r[1], 0x8200_1234);
        ctx.lr = lr;
        // XamTaskSchedule(callback, message, unknown, handle_ptr)
        ctx.r[3..7].copy_from_slice(&[u64::from(code), u64::from(message), 0, u64::from(handle)]);
        rt.handle_import(&mut ctx, 1, 0x01AF);
        assert_eq!(ctx.r[3], 0);
        assert_eq!(rt.memory.read_be_u32(message), 0x77, "the task ran");
        assert_ne!(rt.memory.read_be_u32(handle), 0);
        assert_eq!(
            (ctx.r[1], ctx.lr),
            (sp, lr),
            "the caller's stack and link survive"
        );
    }

    #[test]
    fn unseeded_indirect_targets_are_counted_most_called_first() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        rt.handle_indirect(&mut ctx, 0xFFFF_FFF0);
        rt.handle_indirect(&mut ctx, 0);
        rt.handle_indirect(&mut ctx, 0);
        assert_eq!(rt.missing_targets(), [(0, 2), (0xFFFF_FFF0, 1)]);
    }

    /// Guest code at a fresh address, outside every compiled function.
    fn guest_code(rt: &XenRuntime, words: &[u32]) -> u32 {
        let at = rt.memory.alloc_system(words.len() as u32 * 4, 16).unwrap();
        for (i, &w) in words.iter().enumerate() {
            rt.memory.write_be_u32(at + i as u32 * 4, w);
        }
        at
    }

    #[test]
    fn interpreted_code_always_runs_to_its_own_return() {
        // Just Dance 2015 inflates its songs in a switch the recompiler had missed. A stop after
        // 1,000,000 instructions left it halfway, with the caller's stack and registers lost.
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(rt.memory.base_ptr(), (&raw const rt).cast_mut().cast());
        let code = guest_code(
            &rt,
            &[
                0x9421_FFE0, // stwu r1, -0x20(r1)
                0x3C80_0010, // lis r4, 0x10
                0x7C89_03A6, // mtctr r4
                0x3863_0001, // addi r3, r3, 1
                0x4200_FFFC, // bdnz -4
                0x3821_0020, // addi r1, r1, 0x20
                0x4E80_0020, // blr
            ],
        );
        let sp = u64::from(rt.memory.alloc_system(0x100, 16).unwrap()) + 0x80;
        (ctx.r[1], ctx.lr) = (sp, 0xFFFF_FFF0);
        ctx.halted = 1; // an earlier bad call on this thread must not turn later ones into nothing
        rt.handle_indirect(&mut ctx, code);
        assert_eq!((ctx.r[3], ctx.r[1]), (0x10_0000, sp));
    }

    #[test]
    fn interpreted_code_calls_compiled_functions_through_ctr() {
        unsafe extern "C" fn compiled(ctx: *mut CpuContext) {
            // SAFETY: the test's own context.
            unsafe { (*ctx).r[3] = 0x55 };
        }
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(rt.memory.base_ptr(), (&raw const rt).cast_mut().cast());
        rt.register_function(0x8300_0000, compiled);
        let code = guest_code(
            &rt,
            &[
                0x7D88_02A6, // mflr r12
                0x7C89_03A6, // mtctr r4
                0x4E80_0421, // bctrl
                0x7D88_03A6, // mtlr r12
                0x3863_0001, // addi r3, r3, 1
                0x4E80_0020, // blr
            ],
        );
        (ctx.r[4], ctx.lr) = (0x8300_0000, 0xFFFF_FFF0);
        rt.handle_indirect(&mut ctx, code);
        assert_eq!(ctx.r[3], 0x56);
    }

    /// A small `setjmp` and `longjmp`, and a function that calls one and then, through compiled
    /// code, a function that calls the other. Returns the function.
    fn guest_that_jumps(rt: &XenRuntime) -> u32 {
        unsafe extern "C" fn longjmp(ctx: *mut CpuContext) {
            // SAFETY: the test's own context, whose r31 the guest code keeps.
            unsafe { xenrust_longjmp(ctx, (*ctx).r[31] as u32) };
        }
        unsafe extern "C" fn through_compiled_code(ctx: *mut CpuContext) {
            // SAFETY: the test's own context.
            unsafe {
                xenrust_call_indirect(ctx, (*ctx).r[30] as u32);
                (*ctx).r[29] = 0xBAD; // longjmp must not come back here
            }
        }
        rt.register_function(0x8300_0000, longjmp);
        rt.register_function(0x8300_0010, through_compiled_code);
        guest_code(
            rt,
            &[
                0x7D88_02A6, // mflr r12
                0x9421_FFE0, // stwu r1, -0x20(r1)
                0x9181_0010, // stw r12, 0x10(r1)
                0x7C89_03A6, // mtctr r4: setjmp
                0x4E80_0421, // bctrl
                0x2C03_0000, // cmpwi r3, 0
                0x4082_000C, // bne +12
                0x7CA9_03A6, // mtctr r5: the compiled function
                0x4E80_0421, // bctrl
                0x8181_0010, // lwz r12, 0x10(r1)
                0x7D88_03A6, // mtlr r12
                0x3821_0020, // addi r1, r1, 0x20
                0x4E80_0020, // blr
            ],
        )
    }

    #[test]
    fn longjmp_goes_on_where_setjmp_returned() {
        // Kinect Party's Lua handles a script error this way. Without the jump, the game went on
        // after its `longjmp` call, as if nothing handled the error, and crashed.
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(rt.memory.base_ptr(), (&raw const rt).cast_mut().cast());
        let buffer = u64::from(rt.memory.alloc_system(0x10, 16).unwrap());
        // The buffer is at r6: stw r1, 0(r6); mflr r0; stw r0, 4(r6); li r3, 0; blr
        let setjmp = guest_code(
            &rt,
            &[
                0x9026_0000,
                0x7C08_02A6,
                0x9006_0004,
                0x3860_0000,
                0x4E80_0020,
            ],
        );
        // lwz r1, 0(r6); lwz r0, 4(r6); mtlr r0; li r3, 7; blr
        let longjmp = guest_code(
            &rt,
            &[
                0x8026_0000,
                0x8006_0004,
                0x7C08_03A6,
                0x3860_0007,
                0x4E80_0020,
            ],
        );
        // stwu r1, -0x40(r1); mtctr r7; bctrl
        let thrower = guest_code(&rt, &[0x9421_FFC0, 0x7CE9_03A6, 0x4E80_0421]);
        let code = guest_that_jumps(&rt);
        let sp = u64::from(rt.memory.alloc_system(0x400, 16).unwrap()) + 0x300;
        for _ in 0..1000 {
            (ctx.r[1], ctx.lr) = (sp, 0xFFFF_FFF0);
            (ctx.r[4], ctx.r[5]) = (u64::from(setjmp), 0x8300_0010);
            (ctx.r[6], ctx.r[7]) = (buffer, 0x8300_0000);
            (ctx.r[29], ctx.r[30]) = (0, u64::from(thrower));
            ctx.r[31] = u64::from(longjmp);
            // SAFETY: `ctx.runtime` points to the live `rt`.
            unsafe { xenrust_call_interpreted(&mut ctx, code) };
            assert_eq!((ctx.r[3], ctx.r[29], ctx.r[1]), (7, 0, sp));
            assert_eq!(ctx.halted, 0);
        }
    }

    #[test]
    fn a_call_into_data_is_reported_and_not_run_as_code() {
        unsafe extern "C" fn compiled(_: *mut CpuContext) {}
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(rt.memory.base_ptr(), (&raw const rt).cast_mut().cast());
        rt.register_function_table(&[crate::runtime::FuncTableEntry {
            guest_addr: 0x823D_0000,
            _pad: 0,
            host_fn: compiled,
            tail_fn: 0,
        }]);
        let data = guest_code(&rt, &[0x3860_0009, 0x4E80_0020]); // li r3, 9; blr
        ctx.r[3] = 1;
        rt.handle_indirect(&mut ctx, data);
        assert_eq!(ctx.r[3], 1);
        assert_eq!(rt.missing_targets(), [(data, 1)]);
    }

    #[test]
    fn xam_procedures_looked_up_at_run_time_are_called_like_imports() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        let (slot, handle_out, buf) = (
            rt.memory.alloc_system(4, 4).unwrap(),
            rt.memory.alloc_system(4, 4).unwrap(),
            rt.memory.alloc_system(0x138, 8).unwrap(),
        );
        let module = u64::from(rt.main_module_handle());
        // XexGetProcedureAddress(xam, XamContentAggregateCreateEnumerator, out)
        ctx.r[3..6].copy_from_slice(&[module, 0x279, u64::from(slot)]);
        rt.handle_import(&mut ctx, 0, 0x0197);
        assert_eq!(ctx.r[3], 0, "STATUS_SUCCESS");
        let proc = rt.memory.read_be_u32(slot);
        assert_ne!(proc, 0);

        // (xuid, device_id, content_type, title_id, handle_out): the saves on the hard drive.
        ctx.r[3..8].copy_from_slice(&[0xE000_0000_0000_0001, 1, 1, 0, u64::from(handle_out)]);
        rt.handle_indirect(&mut ctx, proc);
        assert_eq!(ctx.r[3], 0);
        let h = rt.memory.read_be_u32(handle_out);
        assert_ne!(h, 0);
        // XamEnumerate(handle, flags, buffer, size, items_returned, overlapped): no saves yet.
        ctx.r[3..9].copy_from_slice(&[u64::from(h), 0, u64::from(buf), 0x138, 0, 0]);
        rt.handle_import(&mut ctx, 1, 0x0250);
        assert_eq!(ctx.r[3], 0x12, "ERROR_NO_MORE_FILES");

        // The title's XEnumerate reads the enumerator's private structure and asks app 0xFE.
        let (out, param, ov, len) = (
            rt.memory.alloc_system(4, 4).unwrap(),
            rt.memory.alloc_system(0x1C, 4).unwrap(),
            rt.memory.alloc_system(0x1C, 8).unwrap(),
            rt.memory.alloc_system(4, 4).unwrap(),
        );
        // XamGetPrivateEnumStructureFromHandle(handle, out_ptr)
        ctx.r[3..5].copy_from_slice(&[u64::from(h), u64::from(out)]);
        rt.handle_import(&mut ctx, 1, 0x024F);
        assert_eq!(ctx.r[3], 0);
        let private = rt.memory.read_be_u32(out);
        assert_eq!(rt.memory.read_be_u32(private), 0xFE, "app id");
        assert_eq!(
            rt.memory.read_be_u32(private + 4),
            0x2_000E,
            "XEnumerateCrossTitle"
        );
        assert_eq!(rt.memory.read_be_u32(private + 0x1C), h, "aggregate handle");
        // XMsgInProcessCall(0xFE, 0x2000E, X_ENUMERATE_PARAM, 0): the hard drive holds no saves.
        rt.memory.write_be_u32(param + 0x18, len);
        rt.memory.write_be_u32(len, 7);
        ctx.r[3..7].copy_from_slice(&[0xFE, 0x2_000E, u64::from(param), 0]);
        rt.handle_import(&mut ctx, 1, 0x01F4);
        assert_eq!(
            ctx.r[3], 0x8007_0012,
            "HRESULT_FROM_WIN32(ERROR_NO_MORE_FILES)"
        );
        assert_eq!(rt.memory.read_be_u32(len), 0, "items returned");
        // XMsgCompleteIORequest(overlapped, result, extended_error, length)
        rt.memory.write_be_u32(ov, 997);
        ctx.r[3..7].copy_from_slice(&[u64::from(ov), 0x65B, 0x8007_0012, 0]);
        rt.handle_import(&mut ctx, 1, 0x01F5);
        assert_eq!(
            rt.memory.read_be_u32(ov + 0x18),
            0x8007_0012,
            "extended error"
        );
        // XamGetOverlappedResult(overlapped, length_ptr, wait)
        ctx.r[3..6].copy_from_slice(&[u64::from(ov), u64::from(len), 1]);
        rt.handle_import(&mut ctx, 1, 0x01FB);
        assert_eq!(ctx.r[3], 0x65B);

        ctx.r[3..6].copy_from_slice(&[module, 0x7FF, u64::from(slot)]);
        rt.handle_import(&mut ctx, 0, 0x0197);
        assert_eq!(
            ctx.r[3], 0xC000_0139,
            "an export XenRust lacks stays not found"
        );
        assert_eq!(rt.memory.read_be_u32(slot), 0);
    }

    #[test]
    fn system_listeners_get_the_startup_notifications_and_the_device_selector_ui_pair() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        let (id, param, dev, ov) = (
            rt.memory.alloc_system(4, 4).unwrap(),
            rt.memory.alloc_system(4, 4).unwrap(),
            rt.memory.alloc_system(4, 4).unwrap(),
            rt.memory.alloc_system(0x1C, 8).unwrap(),
        );
        let listener = |ctx: &mut CpuContext, areas: u64| {
            ctx.r[3] = areas; // XamNotifyCreateListener(areas)
            rt.handle_import(ctx, 1, 0x028A);
            ctx.r[3]
        };
        let system = listener(&mut ctx, 0x3);
        let live_only = listener(&mut ctx, 0x2);
        let late_system = listener(&mut ctx, 0x1);
        let drain = |ctx: &mut CpuContext, h: u64| {
            let mut got = Vec::new();
            loop {
                // XNotifyGetNext(handle, match_id, id_ptr, param_ptr) -> BOOL
                ctx.r[3..7].copy_from_slice(&[h, 0, u64::from(id), u64::from(param)]);
                rt.handle_import(ctx, 1, 0x028B);
                if ctx.r[3] == 0 {
                    assert_eq!(rt.memory.read_be_u32(id), 0);
                    return got;
                }
                got.push((rt.memory.read_be_u32(id), rt.memory.read_be_u32(param)));
            }
        };
        // XN_SYS_UI off, SIGNINCHANGED, STORAGEDEVICESCHANGED: once, to the first system listener.
        assert_eq!(drain(&mut ctx, system), [(0x09, 0), (0x0A, 1), (0x0B, 0)]);
        assert_eq!(drain(&mut ctx, live_only), []);
        assert_eq!(drain(&mut ctx, late_system), []);

        ctx.r[3..9].copy_from_slice(&[0, 1, 0, 0x10_0000, u64::from(dev), u64::from(ov)]);
        rt.handle_import(&mut ctx, 1, 0x02CB);
        assert_eq!(
            drain(&mut ctx, system),
            [(0x09, 1), (0x09, 0)],
            "XN_SYS_UI on, off"
        );
        assert_eq!(drain(&mut ctx, late_system), [(0x09, 1), (0x09, 0)]);
        assert_eq!(drain(&mut ctx, live_only), []);

        // XamShowNuiDeviceSelectorUI(tracking_id, then the same): Kinect Sports will not save, nor
        // leave its player menu, without a device.
        rt.memory.write_be_u32(dev, 0);
        rt.memory.write_be_u32(ov, 0xBAD);
        ctx.r[3..10].copy_from_slice(&[1, 0, 1, 0, 0x10_0000, u64::from(dev), u64::from(ov)]);
        rt.handle_import(&mut ctx, 1, 0x0470);
        assert_eq!(ctx.r[3], 0x3E5, "ERROR_IO_PENDING, like 0x02CB");
        assert_eq!(rt.memory.read_be_u32(dev), 1, "the hard drive");
        assert_eq!(rt.memory.read_be_u32(ov), 0, "completed");
        assert_eq!(drain(&mut ctx, system), [(0x09, 1), (0x09, 0)]);

        // XamShowSigninUI and XamShowNuiSigninUI: Kinect Sports ignores its menus until they close.
        for ordinal in [0x02BC, 0x047A] {
            rt.handle_import(&mut ctx, 1, ordinal);
            assert_eq!(ctx.r[3], 0);
            let got = drain(&mut ctx, system);
            assert_eq!(got, [(0x09, 1), (0x09, 0)], "{ordinal:#x}");
        }
    }

    #[test]
    fn the_kernel_clock_variable_follows_real_time() {
        // KeTimeStampBundle { interrupt time, system time: u64 in 100 ns, tick count: ms }.
        // GetTickCount reads it: Kinect Sports draws its loading screen every 33 of its ms.
        let rt = std::sync::Arc::new(XenRuntime::new().expect("create runtime"));
        rt.enable_native_threads();
        let bundle = rt.memory.alloc_system(0x20, 16).unwrap();
        rt.start_kernel_clock(bundle);
        let read = || {
            (
                rt.memory.read_be_u64(bundle),
                rt.memory.read_be_u64(bundle + 8),
                rt.memory.read_be_u32(bundle + 16),
            )
        };
        let wait = std::time::Duration::from_millis(60);
        std::thread::sleep(wait);
        let before = read();
        std::thread::sleep(wait);
        let after = read();
        assert!(
            (40..500).contains(&(after.2 - before.2)),
            "{before:?} {after:?}"
        );
        for (a, b) in [(before.0, after.0), (before.1, after.1)] {
            assert!(
                (400_000..5_000_000).contains(&(b - a)),
                "{before:?} {after:?}"
            );
        }
        assert!(after.1 > 130_000_000_000_000_000, "a FILETIME: {}", after.1);
    }

    #[test]
    fn interlocked_pop_entry_slist_pops_the_entries_a_guest_pushed() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        let m = &rt.memory;
        // X_SLIST_HEADER { next: be u32, depth: be u16, sequence: be u16 } holding e1 -> e2.
        let (head, e1, e2) = (
            m.alloc_system(8, 8).unwrap(),
            m.alloc_system(8, 8).unwrap(),
            m.alloc_system(8, 8).unwrap(),
        );
        m.write_be_u32(e2, 0);
        m.write_be_u32(e1, e2);
        m.write_be_u32(head, e1);
        m.write_be_u32(head + 4, 2 << 16 | 7);
        for want in [e1, e2, 0] {
            ctx.r[3] = u64::from(head);
            rt.handle_import(&mut ctx, 0, 0x002C);
            assert_eq!(ctx.r[3], u64::from(want));
        }
        assert_eq!(m.read_be_u32(head + 4), 7, "depth 0, sequence kept");
    }

    #[test]
    fn kernel_memory_events_tls_and_nui_kinect_injection() {
        let rt = XenRuntime::new().expect("create runtime");
        let thread = setup_guest_thread(&rt.memory, 1, 0x2_0000, None, 0, 0x8200_0000, 0, false)
            .expect("setup thread");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        init_thread_context(&mut ctx, &thread);

        // KeTlsAlloc -> KeTlsSetValue -> KeTlsGetValue
        rt.handle_import(&mut ctx, 0, 0x0152);
        let slot = ctx.r[3] as u32;
        assert_eq!(slot, 0);
        ctx.r[3] = u64::from(slot);
        ctx.r[4] = 0xCAFE_BABE;
        rt.handle_import(&mut ctx, 0, 0x0155);
        assert_eq!(ctx.r[3], 1);
        ctx.r[3] = u64::from(slot);
        rt.handle_import(&mut ctx, 0, 0x0154);
        assert_eq!(ctx.r[3], 0xCAFE_BABE);

        // NtCreateEvent -> NtSetEvent -> NtWaitForSingleObjectEx
        let h_out = rt.memory.alloc_system(16, 16).unwrap();
        ctx.r[3] = u64::from(h_out);
        ctx.r[4] = 0;
        ctx.r[5] = 0; // manual reset
        ctx.r[6] = 0; // initially unsignaled
        rt.handle_import(&mut ctx, 0, 0x00D1);
        assert_eq!(ctx.r[3], 0);
        let ev_handle = rt.memory.read_be_u32(h_out);
        ctx.r[3] = u64::from(ev_handle);
        ctx.r[4] = 0;
        rt.handle_import(&mut ctx, 0, 0x00F6); // NtSetEvent
        ctx.r[3] = u64::from(ev_handle);
        ctx.r[6] = 0;
        rt.handle_import(&mut ctx, 0, 0x00FD); // NtWaitForSingleObjectEx
        assert_eq!(ctx.r[3], 0);

        // Native Kinect skeleton frame injection via XamNuiGetDeviceStatus + NUI hook (ADR-007)
        let mut skel = SkeletonFrame::default();
        skel.skeletons[0].tracking_id = 777;
        skel.skeletons[0].state = 2;
        rt.update_skeleton(skel);

        let status_buf = rt.memory.alloc_system(32, 16).unwrap();
        ctx.r[3] = u64::from(status_buf);
        rt.handle_import(&mut ctx, 1, 0x0885); // XamNuiGetDeviceStatus
        assert_eq!(ctx.r[3], 0);
        assert_eq!(rt.memory.read_be_u32(status_buf + 0x0C), 3);

        let skel_buf = rt.memory.alloc_system(FRAME_SIZE as u32, 16).unwrap();
        ctx.r[4] = u64::from(skel_buf);
        dispatch_nui_hook(&rt, &mut ctx, nui_hook::SKELETON_GET_NEXT_FRAME);
        assert_eq!(ctx.r[3], 0);
        // Tracking ID lives at 0x30 (header) + 0x04 inside slot 0
        assert_eq!(rt.memory.read_be_u32(skel_buf + 0x34), 777);
    }

    /// Runs one NUI hook with `args` in r3.. and returns r3.
    fn nui_hook_call(rt: &XenRuntime, ctx: &mut CpuContext, hook: u32, args: &[u32]) -> u32 {
        for (i, &a) in args.iter().enumerate() {
            ctx.r[3 + i] = u64::from(a);
        }
        dispatch_nui_hook(rt, ctx, hook);
        ctx.r[3] as u32
    }

    #[test]
    fn audio_pump_calls_each_registered_client_with_its_argument_word() {
        let rt = XenRuntime::new().expect("create runtime");
        let thread = setup_guest_thread(&rt.memory, 1, 0x2_0000, None, 0, 0x8200_0000, 0, false)
            .expect("setup thread");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        init_thread_context(&mut ctx, &thread);
        // The game's render callback: `*(*r3) = 0x55`.
        let code = rt.memory.alloc_system(0x10, 16).unwrap();
        for (i, w) in [0x8083_0000u32, 0x38A0_0055, 0x90A4_0000, 0x4E80_0020]
            .into_iter()
            .enumerate()
        {
            rt.memory.write_be_u32(code + i as u32 * 4, w);
        }
        let result = rt.memory.alloc_system(4, 4).unwrap();
        let regs = rt.memory.alloc_system(0x10, 4).unwrap();
        rt.memory.write_be_u32(regs, code); // XAUDIO_DRIVER_CLIENT_REGISTER.callback
        rt.memory.write_be_u32(regs + 4, result); // .context
        ctx.r[3] = u64::from(regs);
        ctx.r[4] = u64::from(regs + 8);
        rt.handle_import(&mut ctx, 0, 0x01F3); // XAudioRegisterRenderDriverClient
        assert_eq!(
            rt.memory.read_be_u32(regs + 8) & 0xFFFF_0000,
            0x4155_0000,
            "driver handle"
        );

        rt.pump_audio_clients(&mut ctx);
        assert_eq!(
            rt.memory.read_be_u32(result),
            0x55,
            "the callback ran with r3 -> its context"
        );
    }

    #[test]
    fn apu_registers_go_to_the_xma_unit_not_the_gpu() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        // SAFETY: `ctx.runtime` points to the live `rt`.
        let base = unsafe { xenrust_mmio_read32(&mut ctx, 0x7FEA_1800) }.swap_bytes();
        assert_eq!(
            base,
            xenrust_cpu::GuestMemory::virtual_to_physical(rt.xma_contexts)
        );
    }

    #[test]
    fn probe_hooks_count_calls_per_guest_function() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        for id in [0x82CA_74B8, 0x82CA_7308, 0x82CA_74B8] {
            // SAFETY: `ctx.runtime` points to the live `rt`.
            unsafe { xenrust_call_hook(&mut ctx, id) };
        }
        let counts = rt.probe_counts();
        let calls: Vec<(u32, u64)> = counts.iter().map(|&(a, n, _, _)| (a, n)).collect();
        assert_eq!(calls, vec![(0x82CA_7308, 1), (0x82CA_74B8, 2)]);
        assert!(counts.iter().all(|&(_, _, first, last)| first <= last));
    }

    #[test]
    fn nui_frame_end_event_is_signalled_by_each_new_skeleton() {
        let rt = XenRuntime::new().expect("create runtime");
        let thread = setup_guest_thread(&rt.memory, 1, 0x2_0000, None, 0, 0x8200_0000, 0, false)
            .expect("setup thread");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        init_thread_context(&mut ctx, &thread);
        let buf = rt.memory.alloc_system(0x40, 16).unwrap();
        let zero_timeout = buf + 0x30; // i64 0: poll
        let wait = |ctx: &mut CpuContext, h: u32| {
            for (i, a) in [h, 0, 0, zero_timeout].into_iter().enumerate() {
                ctx.r[3 + i] = u64::from(a);
            }
            rt.handle_import(ctx, 0, 0x00FD);
            ctx.r[3] as u32
        };
        // The game's auto-reset "frame end" event (NtCreateEvent type 1).
        for (i, a) in [buf, 0, 1, 0].into_iter().enumerate() {
            ctx.r[3 + i] = u64::from(a);
        }
        rt.handle_import(&mut ctx, 0, 0x00D1);
        let ev = rt.memory.read_be_u32(buf);

        assert_eq!(
            nui_hook_call(&rt, &mut ctx, nui_hook::NUI_INITIALIZE, &[0x400B, u32::MAX]),
            0
        );
        assert_eq!(
            nui_hook_call(&rt, &mut ctx, nui_hook::SET_FRAME_END_EVENT, &[ev, 0]),
            0
        );
        assert_eq!(
            nui_hook_call(&rt, &mut ctx, nui_hook::SKELETON_TRACKING_ENABLE, &[0, 2]),
            0
        );
        assert_eq!(wait(&mut ctx, ev), status::TIMEOUT, "no skeleton yet");
        rt.update_skeleton(xenrust_kinect::standing_player(0.0));
        assert_eq!(wait(&mut ctx, ev), 0, "a new skeleton ends a NUI frame");
        assert_eq!(wait(&mut ctx, ev), status::TIMEOUT);

        // Each frame the game reads carries a new frame number (+0x08) and time stamp (+0x00).
        let frame = rt.memory.alloc_system(FRAME_SIZE as u32, 16).unwrap();
        assert_eq!(
            nui_hook_call(
                &rt,
                &mut ctx,
                nui_hook::SKELETON_GET_NEXT_FRAME,
                &[0, frame]
            ),
            0
        );
        let (n1, t1) = (
            rt.memory.read_be_u32(frame + 8),
            rt.memory.read_be_u64(frame),
        );
        assert_eq!(rt.memory.read_be_u32(frame + 0x30), 2, "slot 0 tracked");
        rt.update_skeleton(xenrust_kinect::standing_player(0.0));
        nui_hook_call(
            &rt,
            &mut ctx,
            nui_hook::SKELETON_GET_NEXT_FRAME,
            &[0, frame],
        );
        assert_eq!(rt.memory.read_be_u32(frame + 8), n1 + 1);
        assert!(rt.memory.read_be_u64(frame) > t1);
    }

    #[test]
    fn a_notification_listener_is_signalled_while_it_has_notifications() {
        // Kinect Sports waits on its listener handle before XNotifyGetNext; a listener that never
        // blocks turned that thread into a spin of 4 M calls a second.
        let rt = XenRuntime::new().expect("create runtime");
        let thread = setup_guest_thread(&rt.memory, 1, 0x2_0000, None, 0, 0x8200_0000, 0, false)
            .expect("setup thread");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        init_thread_context(&mut ctx, &thread);
        let poll = rt.memory.alloc_system(8, 8).unwrap();
        let wait = |ctx: &mut CpuContext, h: u32| {
            ctx.r[3..7].copy_from_slice(&[h, 0, 0, poll].map(u64::from));
            rt.handle_import(ctx, 0, 0x00FD);
            ctx.r[3] as u32
        };
        // The first system listener starts with three sign-in/storage notifications.
        let h = rt.create_notify_listener(1);
        assert_eq!(wait(&mut ctx, h), 0);
        while rt.next_notification(h, 0).is_some() {}
        assert_eq!(wait(&mut ctx, h), status::TIMEOUT, "empty queue");
        rt.broadcast_notification(0x0A, 1);
        assert_eq!(wait(&mut ctx, h), 0, "a new notification");
    }

    #[test]
    fn initializing_a_critical_section_frees_one_left_held_at_that_address() {
        // Kinect Sports frees audio objects with their critical section held, then builds new
        // ones in the same memory.
        let rt = XenRuntime::new().expect("create runtime");
        let cs = rt.memory.alloc_system(0x20, 16).unwrap();
        let call = |tid: u32, ordinal: u16| {
            let t = setup_guest_thread(&rt.memory, tid, 0x2_0000, None, 0, 0, 0, false).unwrap();
            let mut ctx = CpuContext::new(
                rt.memory.base_ptr(),
                (&rt as *const XenRuntime).cast_mut().cast(),
            );
            init_thread_context(&mut ctx, &t);
            ctx.r[3] = u64::from(cs);
            rt.handle_import(&mut ctx, 0, ordinal);
            ctx.r[3]
        };
        const INIT: u16 = 0x012E;
        const TRY_ENTER: u16 = 0x0141;
        call(1, INIT);
        assert_eq!(call(1, TRY_ENTER), 1);
        assert_eq!(call(2, TRY_ENTER), 0, "held by thread 1");
        call(2, INIT);
        assert_eq!(call(2, TRY_ENTER), 1, "a new critical section is free");
    }

    #[test]
    fn a_thread_that_suspends_itself_waits_for_resume() {
        // Kinect Sports' job workers SuspendThread themselves until the scheduler resumes them.
        let rt = Arc::new(XenRuntime::new().expect("create runtime"));
        let mut thread =
            setup_guest_thread(&rt.memory, 9, 0x2_0000, None, 0, 0x8200_0000, 0, false)
                .expect("setup thread");
        thread.started = true;
        let thread_arc = Arc::new(std::sync::Mutex::new(thread.clone()));
        let h = rt.insert_object(KernelObject::Thread(Arc::clone(&thread_arc)));
        let prev = rt.memory.alloc_system(8, 4).unwrap();
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker = {
            let (rt, done) = (Arc::clone(&rt), Arc::clone(&done));
            std::thread::spawn(move || {
                let mut ctx =
                    CpuContext::new(rt.memory.base_ptr(), Arc::as_ptr(&rt).cast_mut().cast());
                init_thread_context(&mut ctx, &thread);
                ctx.r[3..5].copy_from_slice(&[u64::from(h), u64::from(prev)]);
                rt.handle_import(&mut ctx, 0, 0x00FC); // NtSuspendThread(self)
                done.store(true, std::sync::atomic::Ordering::Release);
                ctx.r[3]
            })
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !thread_arc.lock().unwrap().suspended && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(
            thread_arc.lock().unwrap().suspended,
            "worker suspended itself"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            !done.load(std::sync::atomic::Ordering::Acquire),
            "still suspended"
        );
        let thread2 = setup_guest_thread(&rt.memory, 10, 0x2_0000, None, 0, 0x8200_0000, 0, false)
            .expect("setup thread");
        let mut ctx = CpuContext::new(rt.memory.base_ptr(), Arc::as_ptr(&rt).cast_mut().cast());
        init_thread_context(&mut ctx, &thread2);
        ctx.r[3..5].copy_from_slice(&[u64::from(h), 0]);
        rt.handle_import(&mut ctx, 0, 0x00F5); // NtResumeThread
        assert_eq!(worker.join().unwrap(), 0);
        assert_eq!(rt.memory.read_be_u32(prev), 0, "was running");
    }

    #[test]
    fn io_completion_ports_and_timers_wake_their_waiters() {
        let rt = Arc::new(XenRuntime::new().expect("create runtime"));
        rt.enable_native_threads();
        let thread = setup_guest_thread(&rt.memory, 1, 0x2_0000, None, 0, 0x8200_0000, 0, false)
            .expect("setup thread");
        let mut ctx = CpuContext::new(rt.memory.base_ptr(), Arc::as_ptr(&rt).cast_mut().cast());
        init_thread_context(&mut ctx, &thread);
        let buf = rt.memory.alloc_system(0x80, 16).unwrap();
        let call = |ctx: &mut CpuContext, ord: u16, args: &[u32]| {
            for (i, a) in args.iter().enumerate() {
                ctx.r[3 + i] = u64::from(*a);
            }
            rt.handle_import(ctx, 0, ord);
            ctx.r[3] as u32
        };
        let (poll, wait_1s) = (buf + 0x40, buf + 0x48);
        rt.memory.write_be_u64(wait_1s, (-10_000_000i64) as u64);

        // NtCreateIoCompletion, NtSetIoCompletion(key 7, apc 8, status 0, 42 bytes), Remove.
        assert_eq!(call(&mut ctx, 0x00D3, &[buf, 0, 0, 1]), 0);
        let port = rt.memory.read_be_u32(buf);
        let (key, apc, iosb) = (buf + 0x10, buf + 0x14, buf + 0x18);
        assert_eq!(
            call(&mut ctx, 0x00F4, &[port, key, apc, iosb, poll]),
            status::TIMEOUT
        );
        assert_eq!(call(&mut ctx, 0x00F8, &[port, 7, 8, 0, 42]), 0);
        assert_eq!(call(&mut ctx, 0x00F4, &[port, key, apc, iosb, poll]), 0);
        assert_eq!(
            [key, apc, iosb, iosb + 4].map(|p| rt.memory.read_be_u32(p)),
            [7, 8, 0, 42]
        );

        // NtCreateTimer (synchronization), NtSetTimerEx 20 ms ahead, then wait on it.
        assert_eq!(call(&mut ctx, 0x00D7, &[buf + 4, 0, 1]), 0);
        let timer = rt.memory.read_be_u32(buf + 4);
        rt.memory.write_be_u64(buf + 0x50, (-200_000i64) as u64);
        assert_eq!(
            call(&mut ctx, 0x00FA, &[timer, buf + 0x50, 0, 1, 0, 0, 0]),
            0
        );
        assert_eq!(
            call(&mut ctx, 0x00FD, &[timer, 0, 0, poll]),
            status::TIMEOUT
        );
        assert_eq!(
            call(&mut ctx, 0x00FD, &[timer, 0, 0, wait_1s]),
            0,
            "timer fired"
        );
        // A cancelled timer never fires.
        assert_eq!(
            call(&mut ctx, 0x00FA, &[timer, buf + 0x50, 0, 1, 0, 0, 0]),
            0
        );
        assert_eq!(call(&mut ctx, 0x00CD, &[timer, 0]), 0);
        std::thread::sleep(std::time::Duration::from_millis(60));
        assert_eq!(
            call(&mut ctx, 0x00FD, &[timer, 0, 0, poll]),
            status::TIMEOUT
        );
    }

    #[test]
    fn the_skeleton_tracking_event_is_signalled_by_each_new_skeleton() {
        // Kinect Sports has no NuiSetFrameEndEvent: its skeleton thread passes an event to
        // NuiSkeletonTrackingEnable and waits on it without a timeout (ADR-039).
        let rt = XenRuntime::new().expect("create runtime");
        let thread = setup_guest_thread(&rt.memory, 1, 0x2_0000, None, 0, 0x8200_0000, 0, false)
            .expect("setup thread");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        init_thread_context(&mut ctx, &thread);
        let buf = rt.memory.alloc_system(0x40, 16).unwrap();
        let zero_timeout = buf + 0x30;
        let wait = |ctx: &mut CpuContext, h: u32| {
            for (i, a) in [h, 0, 0, zero_timeout].into_iter().enumerate() {
                ctx.r[3 + i] = u64::from(a);
            }
            rt.handle_import(ctx, 0, 0x00FD);
            ctx.r[3] as u32
        };
        for (i, a) in [buf, 0, 1, 0].into_iter().enumerate() {
            ctx.r[3 + i] = u64::from(a);
        }
        rt.handle_import(&mut ctx, 0, 0x00D1);
        let ev = rt.memory.read_be_u32(buf);

        assert_eq!(
            nui_hook_call(&rt, &mut ctx, nui_hook::SKELETON_TRACKING_ENABLE, &[ev, 0]),
            0
        );
        assert_eq!(wait(&mut ctx, ev), status::TIMEOUT, "no skeleton yet");
        rt.update_skeleton(xenrust_kinect::standing_player(0.0));
        assert_eq!(wait(&mut ctx, ev), 0, "a new skeleton frame is ready");
        assert_eq!(
            nui_hook_call(&rt, &mut ctx, nui_hook::SKELETON_TRACKING_DISABLE, &[]),
            0
        );
    }

    #[test]
    fn nui_depth_streams_deliver_the_player_silhouette_once_per_skeleton() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        let out = rt.memory.alloc_system(16, 16).unwrap();
        let mut open = |kind: u32, res: u32, at: u32| {
            let hr = nui_hook_call(
                &rt,
                &mut ctx,
                nui_hook::IMAGE_STREAM_OPEN,
                &[kind, res, 0, 1, 0, at],
            );
            assert_eq!(hr, 0);
            rt.memory.read_be_u32(at)
        };
        // JD2015 opens depth+player 320x240, a 80x60 one, colour 640x480 and depth 320x240.
        let (depth, color) = (open(0, 1, out), open(1, 2, out + 4));
        let next = |ctx: &mut CpuContext, stream: u32| {
            rt.memory.write_be_u32(out + 8, 0);
            let hr = nui_hook_call(
                &rt,
                ctx,
                nui_hook::IMAGE_STREAM_GET_NEXT_FRAME,
                &[stream, 0, out + 8],
            );
            (hr, rt.memory.read_be_u32(out + 8))
        };
        // The game skips a stream whose frame pointer stays 0.
        assert_eq!(
            next(&mut ctx, depth),
            (0x8301_0001, 0),
            "E_NUI_FRAME_NO_DATA"
        );
        let player = xenrust_kinect::standing_player(0.0);
        rt.update_skeleton(player.clone());
        let (hr, frame) = next(&mut ctx, depth);
        assert!(
            hr == 0 && frame != 0,
            "S_OK and a frame: {hr:#x} {frame:#x}"
        );
        assert_eq!(rt.memory.read_be_u32(frame + 0xC), 0, "depth+player");
        assert_eq!(rt.memory.read_be_u32(frame + 0x10), 1, "320x240");
        // pFrameTexture: a D3D texture header whose fetch constant (+0x1C) the game's LockRect reads.
        let tex = rt.memory.read_be_u32(frame + 0x14);
        let fetch = std::array::from_fn(|i| rt.memory.read_be_u32(tex + 0x1C + 4 * i as u32));
        let t = xenrust_gpu::texture::TextureFetch::decode(fetch);
        assert_eq!(
            (t.format, t.width, t.height, t.tiled, t.pitch, t.dimension),
            (24, 320, 240, false, 384, 1),
            "linear k_16 2D"
        );
        // The XDK hand tracker (Kinect Sports' cursor) refuses any other D3DFORMAT than
        // 0x1A220058, which GetLevelDesc builds from the swizzle and num_format (integer).
        assert_eq!(fetch[3] & 0x1FFF, 0x688 << 1 | 1, "integer samples");
        // The game copies LockRect pitch x height bytes into its own 320x240 k_16 texture, whose
        // rows are 256-byte aligned (768 bytes), so ours must match. LockRect also hands back
        // the base as written: it must be the CPU address (the GPU ignores the top bits).
        assert!(t.base >= 0xA000_0000, "CPU address {:#x}", t.base);
        let spine = player.skeletons[0].joints[xenrust_kinect::frame::joint::SPINE];
        let [u, v] = xenrust_kinect::depth::depth_pixel(spine, 320, 240);
        let px = t.base + v as u32 * 768 + u as u32 * 2;
        let chest = rt.memory.read_be_u16(px);
        assert_eq!(chest & 7, 1, "player 1 at {} mm", chest >> 3);
        assert_eq!(
            next(&mut ctx, depth),
            (0x8301_0001, 0),
            "one frame per skeleton"
        );
        assert_eq!(next(&mut ctx, color), (0x8301_0001, 0), "no colour picture");
    }

    #[test]
    fn nui_capture_timestamps_preserve_camera_dt_and_share_320x240_depth() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        let out = rt.memory.alloc_system(32, 16).unwrap();
        let skel_buf = rt.memory.alloc_system(FRAME_SIZE as u32, 16).unwrap();

        // Simulate two camera frames captured exactly 33 ms apart, even if delivered after
        // variable pose inference delays.
        let t_base = std::time::Instant::now() + std::time::Duration::from_millis(50);
        let player = xenrust_kinect::standing_player(0.0);
        rt.update_skeleton_at(player.clone(), t_base);
        assert_eq!(
            nui_hook_call(
                &rt,
                &mut ctx,
                nui_hook::SKELETON_GET_NEXT_FRAME,
                &[0, skel_buf]
            ),
            0
        );
        let ts1 = rt.memory.read_be_u64(skel_buf);
        let num1 = rt.memory.read_be_u32(skel_buf + 8);

        rt.update_skeleton_at(
            player.clone(),
            t_base + std::time::Duration::from_millis(33),
        );
        assert_eq!(
            nui_hook_call(
                &rt,
                &mut ctx,
                nui_hook::SKELETON_GET_NEXT_FRAME,
                &[0, skel_buf]
            ),
            0
        );
        let ts2 = rt.memory.read_be_u64(skel_buf);
        let num2 = rt.memory.read_be_u32(skel_buf + 8);
        assert_eq!(num2, num1 + 1);
        assert_eq!(ts2 - ts1, 33, "liTimeStamp must reflect camera capture dt");

        // Open both 320x240 depth+player (kind=0) and 320x240 depth-only (kind=3) streams:
        // Stream 3 reuses Stream 0's rasterization with low 3 player-index bits cleared.
        let mut open = |kind: u32, res: u32, at: u32| {
            assert_eq!(
                nui_hook_call(
                    &rt,
                    &mut ctx,
                    nui_hook::IMAGE_STREAM_OPEN,
                    &[kind, res, 0, 1, 0, at]
                ),
                0
            );
            rt.memory.read_be_u32(at)
        };
        let (s_idx, s_plain) = (open(0, 1, out), open(3, 1, out + 4));
        let mut fetch_stream = |stream: u32| {
            rt.memory.write_be_u32(out + 8, 0);
            assert_eq!(
                nui_hook_call(
                    &rt,
                    &mut ctx,
                    nui_hook::IMAGE_STREAM_GET_NEXT_FRAME,
                    &[stream, 0, out + 8]
                ),
                0
            );
            let f = rt.memory.read_be_u32(out + 8);
            assert_eq!(rt.memory.read_be_u64(f), ts2);
            assert_eq!(rt.memory.read_be_u32(f + 8), num2);
            let tex = rt.memory.read_be_u32(f + 0x14);
            let fetch = std::array::from_fn(|i| rt.memory.read_be_u32(tex + 0x1C + 4 * i as u32));
            xenrust_gpu::texture::TextureFetch::decode(fetch).base
        };
        let base_idx = fetch_stream(s_idx);
        let base_plain = fetch_stream(s_plain);
        // Kinect Party copies 320 rows of the 240: they must not reach the next thing in memory.
        assert!(base_plain.abs_diff(base_idx) >= 320 * 768);
        let spine = player.skeletons[0].joints[xenrust_kinect::frame::joint::SPINE];
        let [u, v] = xenrust_kinect::depth::depth_pixel(spine, 320, 240);
        let off = v as u32 * 768 + u as u32 * 2;
        let px_idx = rt.memory.read_be_u16(base_idx + off);
        let px_plain = rt.memory.read_be_u16(base_plain + off);
        assert_eq!(px_idx & 7, 1, "stream 0 has player index 1");
        assert_eq!(px_plain & 7, 0, "stream 3 masks off player index");
        assert_eq!(
            px_idx & !7,
            px_plain,
            "stream 0 and 3 share identical depth"
        );
    }

    #[test]
    fn a_real_kinects_measured_depth_reaches_every_depth_stream() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        let out = rt.memory.alloc_system(32, 16).unwrap();
        // Left half: player 1 at 1 m; right half: wall at 3 m.
        let (near, far) = (1000 << 3 | 1, 3000 << 3);
        let depth = (0..320 * 240)
            .map(|i| if i % 320 < 160 { near } else { far })
            .collect();
        let player = xenrust_kinect::standing_player(0.0);
        rt.update_kinect_at(player, Some(depth), std::time::Instant::now());
        for (at, res, w) in [(out, 1, 320u32), (out + 4, 0, 80)] {
            assert_eq!(
                nui_hook_call(
                    &rt,
                    &mut ctx,
                    nui_hook::IMAGE_STREAM_OPEN,
                    &[0, res, 0, 1, 0, at]
                ),
                0
            );
            let stream = rt.memory.read_be_u32(at);
            assert_eq!(
                nui_hook_call(
                    &rt,
                    &mut ctx,
                    nui_hook::IMAGE_STREAM_GET_NEXT_FRAME,
                    &[stream, 0, out + 8]
                ),
                0
            );
            let f = rt.memory.read_be_u32(out + 8);
            let tex = rt.memory.read_be_u32(f + 0x14);
            let fetch = std::array::from_fn(|i| rt.memory.read_be_u32(tex + 0x1C + 4 * i as u32));
            let base = xenrust_gpu::texture::TextureFetch::decode(fetch).base;
            let row = base + 10 * (w * 2).next_multiple_of(256);
            assert_eq!(
                rt.memory.read_be_u16(row + w / 2),
                near,
                "{w}: measured, not drawn"
            );
            assert_eq!(rt.memory.read_be_u16(row + 3 * w / 2), far, "{w}");
        }
    }

    #[test]
    fn the_depth_streams_carry_the_player_index_or_not_by_their_type() {
        // Drawn from the skeleton, then measured by a camera: everything is player 1.
        for measured in [false, true] {
            let rt = XenRuntime::new().expect("create runtime");
            let mut ctx = CpuContext::new(
                rt.memory.base_ptr(),
                (&rt as *const XenRuntime).cast_mut().cast(),
            );
            let out = rt.memory.alloc_system(32, 16).unwrap();
            let player = xenrust_kinect::standing_player(0.0);
            let spine = player.skeletons[0].joints[xenrust_kinect::frame::joint::SPINE];
            let depth = measured.then(|| vec![1000 << 3 | 1; 320 * 240]);
            rt.update_kinect_at(player, depth, std::time::Instant::now());
            // Type, resolution, width, height, player index.
            for (kind, res, w, h, index) in [
                (0, 1, 320u32, 240, 1),
                (3, 1, 320, 240, 0),
                (4, 1, 320, 240, 1),
                (5, 1, 320, 240, 0),
                (7, 0, 80, 60, 1),
                (8, 0, 80, 60, 0),
            ] {
                let open = [kind, res, 0, 1, 0, out];
                nui_hook_call(&rt, &mut ctx, nui_hook::IMAGE_STREAM_OPEN, &open);
                let next = [rt.memory.read_be_u32(out), 0, out + 8];
                assert_eq!(
                    nui_hook_call(&rt, &mut ctx, nui_hook::IMAGE_STREAM_GET_NEXT_FRAME, &next),
                    0,
                    "type {kind}, measured {measured}"
                );
                let tex = rt.memory.read_be_u32(rt.memory.read_be_u32(out + 8) + 0x14);
                let fetch =
                    std::array::from_fn(|i| rt.memory.read_be_u32(tex + 0x1C + 4 * i as u32));
                let base = xenrust_gpu::texture::TextureFetch::decode(fetch).base;
                let [x, y] = xenrust_kinect::depth::depth_pixel(spine, w as usize, h);
                let at = base + y as u32 * (w * 2).next_multiple_of(256) + x as u32 * 2;
                let px = rt.memory.read_be_u16(at);
                assert_eq!(px & 7, index, "type {kind}, measured {measured}");
                assert_ne!(px >> 3, 0, "type {kind}, measured {measured}");
            }
        }
    }

    #[test]
    fn the_colour_stream_delivers_the_camera_picture_mirrored() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        let out = rt.memory.alloc_system(32, 16).unwrap();
        let open = [1, 2, 0, 1, 0, out];
        nui_hook_call(&rt, &mut ctx, nui_hook::IMAGE_STREAM_OPEN, &open);
        let next = [rt.memory.read_be_u32(out), 0, out + 8];
        let mut next =
            || nui_hook_call(&rt, &mut ctx, nui_hook::IMAGE_STREAM_GET_NEXT_FRAME, &next);
        let no_data = 0x8301_0001;
        rt.update_skeleton(xenrust_kinect::standing_player(0.0));
        assert_eq!(next(), no_data, "no camera");

        // The camera's top left pixel, and the last of its second row.
        let mut rgb = vec![0; 640 * 480 * 3];
        rgb[..3].copy_from_slice(&[200, 100, 50]);
        rgb[(2 * 640 - 1) * 3..][..3].copy_from_slice(&[1, 2, 3]);
        rt.set_nui_color(rgb);
        rt.update_skeleton(xenrust_kinect::standing_player(0.0));
        assert_eq!(next(), 0);
        assert_eq!(next(), no_data, "one picture per camera frame");
        let tex = rt.memory.read_be_u32(rt.memory.read_be_u32(out + 8) + 0x14);
        let fetch = std::array::from_fn(|i| rt.memory.read_be_u32(tex + 0x1C + 4 * i as u32));
        let t = xenrust_gpu::texture::TextureFetch::decode(fetch);
        assert_eq!((t.format, t.width, t.height, t.pitch), (6, 640, 480, 640));
        // X8R8G8B8, big-endian.
        assert_eq!(rt.memory.read_be_u32(t.base + 639 * 4), 0xFFC8_6432);
        assert_eq!(rt.memory.read_be_u32(t.base + 640 * 4), 0xFF01_0203);
    }

    #[test]
    fn colour_pictures_from_before_and_after_the_stream_opens_are_delivered() {
        let rt = XenRuntime::new().expect("create runtime");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        let picture = |v: u8| rt.set_nui_color([v, 0, 0].repeat(640 * 480));
        picture(1);
        picture(2);
        let out = rt.memory.alloc_system(32, 16).unwrap();
        let open = [1, 2, 0, 1, 0, out];
        nui_hook_call(&rt, &mut ctx, nui_hook::IMAGE_STREAM_OPEN, &open);
        let next = [rt.memory.read_be_u32(out), 0, out + 8];
        for v in 2..5 {
            if v > 2 {
                picture(v);
            }
            // Twice: a camera may be slower than the skeletons.
            for _ in 0..2 {
                rt.update_skeleton(xenrust_kinect::standing_player(0.0));
                let got =
                    nui_hook_call(&rt, &mut ctx, nui_hook::IMAGE_STREAM_GET_NEXT_FRAME, &next);
                assert_eq!(got, 0, "picture {v}");
                let tex = rt.memory.read_be_u32(rt.memory.read_be_u32(out + 8) + 0x14);
                let base = rt.memory.read_be_u32(tex + 0x20) & !0xFFF;
                let pixel = 0xFF00_0000 | u32::from(v) << 16;
                for at in [0, 640 * 480 - 1] {
                    assert_eq!(rt.memory.read_be_u32(base + at * 4), pixel, "picture {v}");
                }
            }
            let (a, b) = (rt.nui_color().unwrap(), rt.nui_color().unwrap());
            assert_eq!(a[..4], [255, v, 0, 0], "ready to copy");
            assert!(std::sync::Arc::ptr_eq(&a, &b), "converted once");
        }
    }

    #[test]
    fn lock_free_handle_cache_sharded_cs_and_import_counters_match_semantics() {
        let rt = XenRuntime::new().expect("create runtime");
        let obj = rt.memory.alloc_system(0x20, 16).unwrap();
        let h1 = rt.insert_object(KernelObject::Dispatcher(obj));
        assert_eq!(rt.object_ptr(h1), Some(obj));
        let h2 = rt
            .duplicate_handle(h1)
            .expect("duplicate dispatcher handle");
        assert_eq!(rt.object_ptr(h2), Some(obj));
        assert!(rt.close_handle(h1));
        assert_eq!(
            rt.object_ptr(h1),
            None,
            "closed handle must clear fast cache"
        );
        assert_eq!(rt.object_ptr(h2), Some(obj), "duplicate remains valid");

        // Sharded critical sections return the same Arc across lookups.
        let cs_a = rt.critical_section(0x8200_1000);
        let cs_b = rt.critical_section(0x8200_1000);
        let cs_c = rt.critical_section(0x8200_1040);
        assert!(std::sync::Arc::ptr_eq(&cs_a, &cs_b));
        assert!(!std::sync::Arc::ptr_eq(&cs_a, &cs_c));

        // Lock-free import histogram records both xboxkrnl and xam ordinals accurately.
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        rt.handle_import(&mut ctx, 0, 0x01C6); // VdIsHSIOTrainingSucceeded
        rt.handle_import(&mut ctx, 0, 0x01C6);
        rt.handle_import(&mut ctx, 1, 0x004B); // NetDll_XNetGetEthernetLinkStatus
        let hist = rt.import_histogram();
        assert_eq!(hist.get(&(0, 0x01C6)), Some(&2));
        assert_eq!(hist.get(&(1, 0x004B)), Some(&1));
    }

    #[test]
    fn nt_handles_and_ke_pointers_share_one_dispatcher() {
        let rt = XenRuntime::new().expect("create runtime");
        let thread = setup_guest_thread(&rt.memory, 1, 0x2_0000, None, 0, 0x8200_0000, 0, false)
            .expect("setup thread");
        let mut ctx = CpuContext::new(
            rt.memory.base_ptr(),
            (&rt as *const XenRuntime).cast_mut().cast(),
        );
        init_thread_context(&mut ctx, &thread);
        let buf = rt.memory.alloc_system(0x40, 16).unwrap();
        let zero_timeout = buf + 0x30; // i64 0: poll
        let mut call = |ord: u16, args: &[u32]| {
            for (i, &a) in args.iter().enumerate() {
                ctx.r[3 + i] = u64::from(a);
            }
            rt.handle_import(&mut ctx, 0, ord);
            ctx.r[3] as u32
        };

        // Two auto-reset events; WaitAny on both returns the index of the one that was set.
        assert_eq!(call(0x00D1, &[buf, 0, 1, 0]), 0);
        assert_eq!(call(0x00D1, &[buf + 4, 0, 1, 0]), 0);
        let (h0, h1) = (rt.memory.read_be_u32(buf), rt.memory.read_be_u32(buf + 4));
        call(0x00F6, &[h1, 0]); // NtSetEvent
        assert_eq!(call(0x00FE, &[2, buf, 1, 0, 0, zero_timeout]), 1);
        assert_eq!(
            call(0x00FE, &[2, buf, 1, 0, 0, zero_timeout]),
            status::TIMEOUT
        );

        // A handle's object is the guest header Ke* calls see.
        assert_eq!(call(0x0110, &[h0, 0, buf + 8]), 0); // ObReferenceObjectByHandle
        let ev0 = rt.memory.read_be_u32(buf + 8);
        assert_ne!(ev0, 0);
        call(0x009D, &[ev0, 0, 0]); // KeSetEvent
        assert_eq!(call(0x00FD, &[h0, 0, 0, zero_timeout]), 0);
        assert_eq!(call(0x00FD, &[h0, 0, 0, zero_timeout]), status::TIMEOUT);

        // NtDuplicateObject gives a second handle to the same object.
        assert_eq!(call(0x00DA, &[h0, buf + 12, 0]), 0);
        let dup = rt.memory.read_be_u32(buf + 12);
        assert_ne!(dup, h0);
        call(0x0110, &[dup, 0, buf + 16]);
        assert_eq!(rt.memory.read_be_u32(buf + 16), ev0);

        // The current-thread pseudo handle refers to this thread's KTHREAD.
        call(0x0110, &[0xFFFF_FFFE, 0, buf + 20]);
        assert_eq!(rt.memory.read_be_u32(buf + 20), thread.kthread_addr);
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

    /// Real-game verification: loads JD2015 into `XenRuntime`, confirms EVERY SINGLE ONE
    /// of JD2015's 388 imports is handled, mounts the ISO, and verifies IPK v5 header reading.
    #[test]
    fn jd2015_loads_into_runtime_and_mounts_iso_ipk() {
        let Some(xex_path) = jd2015_xex_path() else {
            return;
        };
        let xex = XexImage::load_file(&xex_path).expect("load default.xex");
        for lib in &xex.import_libraries {
            for imp in &lib.imports {
                if lib.name.eq_ignore_ascii_case("xboxkrnl.exe") {
                    assert!(
                        xboxkrnl::is_handled_ordinal(imp.ordinal),
                        "missing xboxkrnl ordinal 0x{:04X}",
                        imp.ordinal
                    );
                } else if lib.name.eq_ignore_ascii_case("xam.xex") {
                    assert!(
                        xam::is_handled_ordinal(imp.ordinal),
                        "missing xam ordinal 0x{:04X}",
                        imp.ordinal
                    );
                }
            }
        }

        let mut rt = XenRuntime::new().expect("create runtime");
        let iso_path = xex_path
            .parent()
            .and_then(Path::parent)
            .and_then(Path::parent)
            .map(|p| p.join("iso/Just Dance 2015 (Europe).iso"));
        if let Some(p) = iso_path.filter(|p| p.exists()) {
            rt.vfs.mount_iso(&p).expect("mount JD2015 ISO");
            let (_, is_dir, size) = rt.vfs.stat("game:\\default.xex").expect("stat default.xex");
            assert!(!is_dir);
            assert_eq!(size, 17_580_032);
            // Verify reading an actual UbiArt IPK v5 bundle header from inside the ISO!
            if let Some(ipk_name) = rt
                .vfs
                .list_dir("game:\\")
                .into_iter()
                .find(|n| n.ends_with("_X360.ipk"))
            {
                let mut hdr_bytes = [0u8; 48];
                let n = rt.vfs.read_at(&ipk_name, 0, &mut hdr_bytes).unwrap_or(0);
                assert_eq!(n, 48);
                let hdr = IpkHeader::parse(&hdr_bytes).expect("valid UbiArt IPK v5 header");
                assert!(hdr.file_count > 0);
                eprintln!(
                    "Mounted ISO IPK `{ipk_name}`: v{}, files={}",
                    hdr.version, hdr.file_count
                );
            }
        }

        let (thread, ctx) = rt.load_xex(&xex).expect("load JD2015 into runtime");
        // XexGetModuleSection finds the XEX's resources as well as its PE sections.
        for r in &xex.header.resources {
            assert_eq!(rt.lookup_section(&r.name), Some((r.address, r.size)));
        }
        assert_eq!(rt.title_id(), 0x5553_08CD);
        assert_eq!(thread.start_addr, 0x82B7_B178);
        assert_eq!(ctx.pc, 0x82B7_B178);
        assert_ne!(ctx.r[1], 0);
        assert_ne!(ctx.r[13], 0);
    }

    #[test]
    fn native_thread_spawn_and_wait_runs_compiled_worker() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU32, Ordering};

        static WORKER_PARAM: AtomicU32 = AtomicU32::new(0);
        unsafe extern "C" fn mock_worker(ctx: *mut CpuContext) {
            let c = unsafe { &mut *ctx };
            WORKER_PARAM.store(c.r[3] as u32, Ordering::SeqCst);
        }

        let rt = Arc::new(XenRuntime::new().expect("runtime"));
        rt.enable_native_threads();
        rt.register_function_table(&[FuncTableEntry {
            guest_addr: 0x8200_2000,
            _pad: 0,
            host_fn: mock_worker,
            tail_fn: 0,
        }]);

        let main_t = setup_guest_thread(&rt.memory, 1, 0x2_0000, None, 0, 0x8200_1000, 0, false)
            .expect("main thread");
        let mut ctx = CpuContext::new(rt.memory.base_ptr(), Arc::as_ptr(&rt).cast_mut().cast());
        init_thread_context(&mut ctx, &main_t);

        let handle_out = rt.memory.alloc_system(16, 16).expect("handle out");
        ctx.r[3] = u64::from(handle_out);
        ctx.r[4] = 0x2_0000;
        ctx.r[5] = 0;
        ctx.r[6] = 0; // no xapi_startup
        ctx.r[7] = 0x8200_2000; // start_addr
        ctx.r[8] = 0xDEAD_BEEF; // start_param
        ctx.r[9] = 0; // run immediately
        rt.handle_import(&mut ctx, 0, 0x000D); // ExCreateThread
        assert_eq!(ctx.r[3], u64::from(status::SUCCESS));

        let th_handle = rt.memory.read_be_u32(handle_out);
        assert_ne!(th_handle, 0);

        // Wait on thread handle until worker completes!
        ctx.r[3] = u64::from(th_handle);
        ctx.r[4] = 0;
        ctx.r[5] = 0;
        ctx.r[6] = 0; // infinite wait
        rt.handle_import(&mut ctx, 0, 0x00FD); // NtWaitForSingleObjectEx
        assert_eq!(ctx.r[3], u64::from(status::SUCCESS));
        assert_eq!(WORKER_PARAM.load(Ordering::SeqCst), 0xDEAD_BEEF);
    }

    /// `ExTerminateThread` never returns on the console, so what follows the call in the recompiled
    /// code (often the next function) must not run.
    #[cfg(windows)]
    #[test]
    fn a_native_worker_stops_at_ex_terminate_thread() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        static STARTED: AtomicBool = AtomicBool::new(false);
        static RAN_ON: AtomicBool = AtomicBool::new(false);
        unsafe extern "C" fn worker(ctx: *mut CpuContext) {
            STARTED.store(true, Ordering::SeqCst);
            // SAFETY: the runtime passes the thread's own context.
            unsafe { crate::runtime::xenrust_call_import(ctx, 0, 0x0019) }; // ExTerminateThread
            RAN_ON.store(true, Ordering::SeqCst);
        }

        let rt = Arc::new(XenRuntime::new().expect("runtime"));
        rt.enable_native_threads();
        rt.register_function_table(&[FuncTableEntry {
            guest_addr: 0x8200_2000,
            _pad: 0,
            host_fn: worker,
            tail_fn: 0,
        }]);
        let main_t = setup_guest_thread(&rt.memory, 1, 0x2_0000, None, 0, 0x8200_1000, 0, false)
            .expect("main thread");
        let mut ctx = CpuContext::new(rt.memory.base_ptr(), Arc::as_ptr(&rt).cast_mut().cast());
        init_thread_context(&mut ctx, &main_t);
        let handle_out = rt.memory.alloc_system(16, 16).expect("handle out");
        ctx.r[3..10].copy_from_slice(&[u64::from(handle_out), 0x2_0000, 0, 0, 0x8200_2000, 0, 0]);
        let references = Arc::strong_count(&rt);
        rt.handle_import(&mut ctx, 0, 0x000D); // ExCreateThread
        ctx.r[3..7].copy_from_slice(&[u64::from(rt.memory.read_be_u32(handle_out)), 0, 0, 0]);
        rt.handle_import(&mut ctx, 0, 0x00FD); // NtWaitForSingleObjectEx
        assert_eq!(ctx.r[3], u64::from(status::SUCCESS), "waiters are woken");
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(STARTED.load(Ordering::SeqCst));
        assert!(
            !RAN_ON.load(Ordering::SeqCst),
            "ran on past ExTerminateThread"
        );
        assert_eq!(
            Arc::strong_count(&rt),
            references,
            "the worker let go of the runtime"
        );
    }

    #[test]
    fn the_gpu_waits_for_the_interrupt_handler() {
        use std::time::{Duration, Instant};
        use xenrust_gpu::pm4::{make_packet_type3, pm4_op, reg};

        let rt = Arc::new(XenRuntime::new().expect("runtime"));
        rt.enable_native_threads();
        let ring = rt.memory.alloc_physical(0x1000, 0x1000).expect("ring");
        let seen = rt.memory.alloc_physical(0x100, 0x100).expect("seen");
        let phys = xenrust_cpu::GuestMemory::virtual_to_physical;
        let mut ctx = CpuContext::new(rt.memory.base_ptr(), Arc::as_ptr(&rt).cast_mut().cast());
        ctx.r[3..5].copy_from_slice(&[u64::from(phys(ring)), 8]);
        rt.handle_import(&mut ctx, 0, 0x01C3); // VdInitializeRingBuffer

        // callback(source, seen): seen[source] = source
        let cb = rt.memory.alloc_system(0x10, 16).unwrap();
        for (i, w) in [0x5465_103A, 0x7C65_212E, 0x4E80_0020].iter().enumerate() {
            rt.memory.write_be_u32(cb + i as u32 * 4, *w); // slwi r5, r3, 2; stwx r3, r5, r4; blr
        }
        rt.set_gfx_interrupt_callback(cb, seen);

        // The packet after the interrupt sees what the handler did: seen[1] == 1 -> seen[2] = 7.
        let pkts = [
            make_packet_type3(pm4_op::INTERRUPT, 1),
            1,
            make_packet_type3(pm4_op::COND_WRITE, 6),
            0x113,
            (phys(seen) + 4) | 2,
            1,
            u32::MAX,
            (phys(seen) + 8) | 2,
            7,
        ];
        for (i, w) in pkts.iter().enumerate() {
            rt.memory.write_be_u32(ring + i as u32 * 4, *w);
        }
        let wptr = 0x7FC8_0000 + reg::CP_RB_WPTR as u32 * 4;
        rt.mmio_write32(wptr, pkts.len() as u32);
        let deadline = Instant::now() + Duration::from_secs(2);
        while rt.memory.read_be_u32(seen + 4) == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(rt.memory.read_be_u32(seen + 4), 1, "handler ran");
        assert_eq!(rt.memory.read_be_u32(seen + 8), 7, "before the next packet");
    }

    #[test]
    fn display_registers_do_not_wait_for_the_command_processor() {
        let rt = Arc::new(XenRuntime::new().expect("runtime"));
        rt.enable_native_threads();
        let mut ctx = CpuContext::new(rt.memory.base_ptr(), Arc::as_ptr(&rt).cast_mut().cast());
        let ring = rt.memory.alloc_physical(0x1000, 0x1000).expect("ring");
        let phys = xenrust_cpu::GuestMemory::virtual_to_physical(ring);
        ctx.r[3..5].copy_from_slice(&[u64::from(phys), 8]);
        rt.handle_import(&mut ctx, 0, 0x01C3); // VdInitializeRingBuffer
        let busy = rt.gpu.lock().unwrap(); // a long drain
        let (tx, rx) = std::sync::mpsc::channel();
        let vblank = Arc::clone(&rt);
        std::thread::spawn(move || {
            vblank.mmio_write32(0x7FC8_6110, 0x1000); // D1GRPH_PRIMARY_SURFACE_ADDRESS
            let _ = tx.send(vblank.mmio_read32(0x7FC8_6544)); // D1MODE_VBLANK_STATUS
        });
        let status = rx.recv_timeout(std::time::Duration::from_secs(1));
        drop(busy);
        assert_eq!(status, Ok(1));
    }

    #[test]
    fn async_cp_thread_drains_ring_buffer_and_updates_rptr_without_blocking() {
        use std::sync::Arc;
        use std::time::{Duration, Instant};
        use xenrust_cpu::GuestMemory;
        use xenrust_gpu::pm4::{make_packet_type0, make_packet_type3, pm4_op, reg};
        const GPU_MMIO_BASE: u32 = 0x7FC8_0000;

        let rt = Arc::new(XenRuntime::new().expect("runtime"));
        rt.enable_native_threads();
        let ring = rt.memory.alloc_physical(0x1000, 0x1000).expect("ring");
        let wb = rt.memory.alloc_physical(0x100, 0x100).expect("wb");
        let ring_phys = GuestMemory::virtual_to_physical(ring);
        let wb_phys = GuestMemory::virtual_to_physical(wb);

        let mut ctx = CpuContext::new(rt.memory.base_ptr(), Arc::as_ptr(&rt).cast_mut().cast());
        ctx.r[3] = u64::from(ring_phys);
        ctx.r[4] = 8; // 512 dwords
        rt.handle_import(&mut ctx, 0, 0x01C3); // VdInitializeRingBuffer (spawns async CP thread)
        ctx.r[3] = u64::from(wb_phys);
        ctx.r[4] = 0;
        rt.handle_import(&mut ctx, 0, 0x01B6); // VdEnableRingBufferRPtrWriteBack

        // Write a register write + XE_SWAP packet into the ring buffer, then bump CP_RB_WPTR via MMIO.
        let pkts = [
            make_packet_type0(0x2000, 1, false),
            0x0000_0500,
            make_packet_type3(pm4_op::XE_SWAP, 4),
            xenrust_gpu::pm4::SWAP_SIGNATURE,
            0,
            64,
            64,
        ];
        for (i, &w) in pkts.iter().enumerate() {
            rt.memory.write_be_u32(ring + (i as u32) * 4, w);
        }
        let wptr_addr = GPU_MMIO_BASE + (reg::CP_RB_WPTR as u32) * 4;
        let rptr_addr = GPU_MMIO_BASE + (reg::CP_RB_RPTR as u32) * 4;
        rt.mmio_write32(wptr_addr, pkts.len() as u32);
        assert_eq!(rt.mmio_read32(wptr_addr), pkts.len() as u32);

        let deadline = Instant::now() + Duration::from_secs(2);
        while rt.swap_count() == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(rt.swap_count(), 1, "async CP processed XE_SWAP");
        assert_eq!(rt.mmio_read32(rptr_addr), pkts.len() as u32);
        assert_eq!(rt.memory.read_be_u32(wb), pkts.len() as u32);
        assert_eq!(rt.gpu.lock().unwrap().regs[0x2000], 0x0000_0500);
    }

    #[test]
    fn kinect_guide_and_tuner_emit_sys_ui_suppress_game_input_and_report_tilt() {
        let rt = XenRuntime::new().expect("runtime");
        let mut ctx = CpuContext::new(rt.memory.base_ptr(), std::ptr::null_mut());
        // Register a system notification listener and drain its initial startup notices.
        let listener = rt.create_notify_listener(1);
        while rt.next_notification(listener, 0).is_some() {}

        // 1. Headless mode: 0x0356 (Guide) and 0x046B (Tuner) open & close XN_SYS_UI right away.
        assert!(!rt.is_windowed());
        dispatch_xam(&rt, &mut ctx, 0x0356);
        assert_eq!(rt.kinect_ui_mode(), KinectUiMode::None);
        assert_eq!(rt.next_notification(listener, 0x09), Some((0x09, 1)));
        assert_eq!(rt.next_notification(listener, 0x09), Some((0x09, 0)));

        dispatch_xam(&rt, &mut ctx, 0x046B);
        assert!(rt.take_kinect_tune_request());
        assert_eq!(rt.kinect_ui_mode(), KinectUiMode::None);
        assert_eq!(rt.next_notification(listener, 0x09), Some((0x09, 1)));
        assert_eq!(rt.next_notification(listener, 0x09), Some((0x09, 0)));

        // 2. Windowed mode: 0x0356 opens Guide, sets XamIsUIActive, suppresses game input.
        rt.set_windowed(true);
        rt.input.lock().unwrap().script = vec![(0.0, xenrust_input::buttons::Y)];
        dispatch_xam(&rt, &mut ctx, 0x0356);
        assert_eq!(rt.kinect_ui_mode(), KinectUiMode::Guide);
        assert_eq!(rt.next_notification(listener, 0x09), Some((0x09, 1)));
        assert_eq!(rt.next_notification(listener, 0x09), None);

        dispatch_xam(&rt, &mut ctx, 0x02EC); // XamIsUIActive
        assert_eq!(ctx.r[3], 1);

        let state_ptr = rt.memory.alloc_system(0x20, 4).expect("state");
        ctx.r[3] = 0;
        ctx.r[4] = 0;
        ctx.r[5] = u64::from(state_ptr);
        dispatch_xam(&rt, &mut ctx, 0x0191); // XamInputGetState -> suppressed (buttons = 0)
        assert_eq!(ctx.r[3], 0);
        assert_eq!(rt.memory.read_be_u16(state_ptr + 4), 0);

        let ks_ptr = rt.memory.alloc_system(0x10, 4).expect("ks");
        ctx.r[3] = 0;
        ctx.r[4] = 0;
        ctx.r[5] = u64::from(ks_ptr);
        dispatch_xam(&rt, &mut ctx, 0x0198); // XamInputGetKeystrokeEx -> ERROR_EMPTY
        assert_eq!(ctx.r[3], 0x10D2);

        rt.close_kinect_ui();
        assert_eq!(rt.kinect_ui_mode(), KinectUiMode::None);
        assert_eq!(rt.next_notification(listener, 0x09), Some((0x09, 0)));
        assert_eq!(
            rt.take_kinect_motor_cmds(),
            vec![KinectMotorCmd::CancelAutoTune]
        );
        dispatch_xam(&rt, &mut ctx, 0x02EC);
        assert_eq!(ctx.r[3], 0);

        // 3. Windowed 0x046B opens Tuner (auto-only) and requests auto-tune.
        dispatch_xam(&rt, &mut ctx, 0x046B);
        assert_eq!(rt.kinect_ui_mode(), KinectUiMode::Tuner);
        assert!(rt.take_kinect_tune_request());
        assert_eq!(rt.next_notification(listener, 0x09), Some((0x09, 1)));
        rt.close_kinect_ui();
        assert_eq!(rt.next_notification(listener, 0x09), Some((0x09, 0)));

        // 4. XamNuiCameraElevationGetAngle (0x0881) reports live tilt angle from KinectPreview.
        rt.update_kinect_telemetry(true, Some(-7.4), "OK".into(), false, 100);
        let angle_ptr = rt.memory.alloc_system(8, 4).expect("angle");
        ctx.r[3] = u64::from(angle_ptr);
        dispatch_xam(&rt, &mut ctx, 0x0881);
        assert_eq!(ctx.r[3], 0);
        assert_eq!(rt.memory.read_be_u32(angle_ptr) as i32, -7);
    }
}

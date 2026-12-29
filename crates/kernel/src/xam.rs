use crate::avatar;
use std::sync::{Arc, Mutex};

use xenrust_cpu::CpuContext;
use xenrust_input::gamepad_capabilities_be;

use crate::content;
use crate::objects::KernelObject;
use crate::runtime::{KinectUiMode, XenRuntime};

/// The local profile's XUID (offline, so the top nibble is 0xE).
const LOCAL_XUID: u64 = 0xE000_0000_0000_0001;
/// `XCONTENT_AGGREGATE_DATA`: `XCONTENT_DATA`, then xuid at 0x138 and title id at 0x140.
const AGGREGATE_DATA_SIZE: u32 = 0x148;

/// Complete list of all 181 `xam.xex` ordinals imported by Just Dance 2015.
pub const JD2015_XAM_ORDINALS: &[u16] = &[
    0x0001, 0x0002, 0x0003, 0x0004, 0x0006, 0x0007, 0x0008, 0x0009, 0x000B, 0x000C, 0x000D, 0x000E,
    0x000F, 0x0010, 0x0012, 0x0014, 0x0015, 0x0016, 0x0018, 0x0019, 0x001A, 0x001B, 0x001D, 0x001E,
    0x0020, 0x0021, 0x0022, 0x0033, 0x0034, 0x0036, 0x0037, 0x0038, 0x0039, 0x003A, 0x003F, 0x0040,
    0x0041, 0x0042, 0x0043, 0x0044, 0x0049, 0x004A, 0x004B, 0x0054, 0x0070, 0x00C9, 0x00CA, 0x00CB,
    0x00CC, 0x00CD, 0x00CE, 0x00CF, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x00D5, 0x00D7, 0x00D8, 0x00DC,
    0x0135, 0x0136, 0x0190, 0x0191, 0x0192, 0x0195, 0x0198, 0x01A4, 0x01A6, 0x01A7, 0x01A8, 0x01A9,
    0x01AF, 0x01B1, 0x01B3, 0x01CF, 0x01EA, 0x01EC, 0x01F4, 0x01F5, 0x01F6, 0x01F7, 0x01F8, 0x01FB,
    0x01FC, 0x0208, 0x020A, 0x020E, 0x0210, 0x0211, 0x0212, 0x0217, 0x0218, 0x0219, 0x021A, 0x0222,
    0x0227, 0x0231, 0x0232, 0x024E, 0x024F, 0x0250, 0x0259, 0x025A, 0x025B, 0x025C, 0x025D, 0x025E,
    0x025F, 0x0262, 0x0265, 0x0266, 0x0269, 0x0270, 0x0271, 0x0280, 0x0282, 0x028A, 0x028B, 0x028C,
    0x02AD, 0x02B4, 0x02B5, 0x02B7, 0x02BC, 0x02BF, 0x02C1, 0x02C7, 0x02CA, 0x02CB, 0x02CE, 0x02D5,
    0x02DC, 0x02E7, 0x02EC, 0x02EE, 0x02F5, 0x0316, 0x0317, 0x0318, 0x0356, 0x03CB, 0x03CC, 0x03D1,
    0x03D2, 0x046B, 0x0470, 0x0472, 0x0477, 0x0478, 0x0479, 0x047A, 0x0482, 0x0483, 0x0484, 0x0485,
    0x048E, 0x0490, 0x04BC, 0x04BD, 0x04BE, 0x04BF, 0x04EE, 0x05D7, 0x0686, 0x07E1, 0x0849, 0x084A,
    0x0863, 0x0865, 0x0869, 0x086A, 0x086D, 0x0870, 0x0873, 0x0880, 0x0881, 0x0883, 0x0885, 0x0895,
    0x08DD,
];

/// xam exports JD2015 looks up with `XexGetProcedureAddress` instead of importing:
/// `XamContentAggregateCreateEnumerator`, which lists the saves on the chosen device.
pub const JD2015_XAM_DYNAMIC_ORDINALS: &[u16] = &[0x0279];

/// Hook IDs installed by `xenrust-recomp` to replace statically linked XDK NUI/ST functions
/// directly with `crates/kinect` (ADR-007).
pub mod nui_hook {
    pub const SKELETON_GET_NEXT_FRAME: u32 = 1;
    pub const NUI_INITIALIZE: u32 = 2;
    pub const NUI_SHUTDOWN: u32 = 3;
    pub const SET_FRAME_END_EVENT: u32 = 4;
    pub const SKELETON_TRACKING_ENABLE: u32 = 5;
    pub const IMAGE_STREAM_OPEN: u32 = 6;
    pub const IMAGE_STREAM_GET_NEXT_FRAME: u32 = 7;
    pub const SKELETON_TRACKING_DISABLE: u32 = 8;
}

/// `xam.xex` ordinals Kinect Sports imports that Just Dance 2015 does not (ADR-039): sockets
/// and QoS (offline), voice, avatars, NUI system screens.
pub const KINECT_SPORTS_XAM_ORDINALS: &[u16] = &[
    0x0005, 0x000A, 0x0011, 0x0013, 0x0017, 0x001C, 0x001F, 0x0023, 0x0035, 0x003C, 0x003E, 0x0045,
    0x0046, 0x0047, 0x0048, 0x01A0, 0x01A1, 0x0213, 0x02D9, 0x030C, 0x030D, 0x030E, 0x030F, 0x03CD,
    0x0474, 0x0476, 0x047B, 0x0497, 0x05DC, 0x05DD, 0x05DE, 0x05E0, 0x05E1, 0x05E3, 0x05E7, 0x05EB,
    0x05EF, 0x05F1, 0x06A5,
];

pub fn is_handled_ordinal(ordinal: u16) -> bool {
    JD2015_XAM_ORDINALS.contains(&ordinal) || KINECT_SPORTS_XAM_ORDINALS.contains(&ordinal)
}

/// Dispatches an `xam.xex` import call (`r3..r10` -> `r3`).
/// Completes `XAM_OVERLAPPED { result, length, context, event, completion_routine, completion_context,
/// extended_error }` now and signals its event; returns `ERROR_IO_PENDING` for the call.
/// shortcut: completion routines (APCs) are not queued, add them when a title passes one.
fn complete_overlapped(rt: &XenRuntime, ctx: &CpuContext, ov: u32, result: u32) -> u64 {
    complete_overlapped_ex(rt, ctx, ov, result, result, 0)
}

/// `complete_overlapped` with the extended error and length a title reports itself.
fn complete_overlapped_ex(
    rt: &XenRuntime,
    ctx: &CpuContext,
    ov: u32,
    result: u32,
    extended_error: u32,
    length: u32,
) -> u64 {
    let mem = &rt.memory;
    mem.write_be_u32(ov, result);
    mem.write_be_u32(ov + 4, length);
    mem.write_be_u32(ov + 0x18, extended_error);
    let event = mem.read_be_u32(ov + 0xC);
    if let Some(obj) = (event != 0)
        .then(|| crate::xboxkrnl::handle_object(rt, mem, ctx, event))
        .flatten()
    {
        rt.dispatcher.set(mem, obj);
    }
    997
}

pub fn dispatch_xam(rt: &XenRuntime, ctx: &mut CpuContext, ordinal: u16) {
    let mem = &rt.memory;
    let a0 = ctx.r[3] as u32;
    let a1 = ctx.r[4] as u32;
    let a2 = ctx.r[5] as u32;
    let a3 = ctx.r[6] as u32;

    let ret: u64 = match ordinal {
        // =========================================================================
        // Memory & Tasks
        // =========================================================================
        0x01EA => {
            // XamAlloc(flags, size, out_ptr)
            match mem.alloc_pool(a1) {
                Ok(addr) => {
                    if a2 != 0 {
                        mem.write_be_u32(a2, addr);
                    }
                    0
                }
                Err(_) => 0x8007_000E, // E_OUTOFMEMORY
            }
        }
        0x01EC => 0, // XamFree
        0x01AF => {
            // XamTaskSchedule(callback, message, unknown, handle_ptr): runs callback(message).
            // shortcut: the task runs to its end on the caller's thread before this returns; JD2015
            // only schedules XEnumerate's task and waits for it. Give tasks a thread if one loops.
            let (sp, lr, pc) = (ctx.r[1], ctx.lr, ctx.pc);
            ctx.r[3] = u64::from(a1);
            ctx.lr = 0xFFFF_FFF0;
            ctx.halted = 0;
            rt.execute_guest_entry(ctx, a0);
            (ctx.r[1], ctx.lr, ctx.pc, ctx.halted) = (sp, lr, pc, 0);
            if a3 != 0 {
                // A placeholder task handle: the task is over, nothing waits on it.
                mem.write_be_u32(
                    a3,
                    rt.insert_object(KernelObject::Enumerator(Arc::default())),
                );
            }
            0
        }
        0x01B1 => 0, // XamTaskCloseHandle
        0x01B3 => 0, // XamTaskShouldExit -> false

        // =========================================================================
        // Input (wired directly to crates/input)
        // =========================================================================
        0x0190 | 0x02AD => {
            // XamInputGetCapabilities(user_index, flags, caps_ptr) and
            // XamInputGetCapabilitiesEx(unk, user_index, flags, caps_ex_ptr): caps_ex has 12 more bytes.
            let (user, caps, size) = if ordinal == 0x02AD {
                (a1, a3, 32)
            } else {
                (a0, a2, 20)
            };
            if caps != 0 {
                let _ = mem.write_bytes(caps, &[0; 32][..size]);
            }
            if ordinal == 0x02AD && a0 > 1 {
                0x32 // ERROR_NOT_SUPPORTED
            } else if user == 0 || user == 0xFF {
                if caps != 0 {
                    let _ = mem.write_bytes(caps, &gamepad_capabilities_be());
                }
                0
            } else {
                u64::from(xenrust_input::ERROR_DEVICE_NOT_CONNECTED)
            }
        }
        0x0191 | 0x0195 => {
            // XamInputGetState(user_index, flags, state_ptr)
            let mut input = rt.input.lock().unwrap_or_else(|e| e.into_inner());
            match input.get_state(a0) {
                Ok(mut state) => {
                    if rt.is_ui_active() {
                        state.gamepad = Default::default();
                    }
                    if a2 != 0 {
                        let _ = mem.write_bytes(a2, &state.to_guest_be());
                    }
                    0
                }
                Err(code) => u64::from(code),
            }
        }
        0x0192 => {
            // XamInputSetState(user_index, flags, vib_ptr)
            let (l, r) = if a2 != 0 {
                (mem.read_be_u16(a2), mem.read_be_u16(a2 + 2))
            } else {
                (0, 0)
            };
            let mut input = rt.input.lock().unwrap_or_else(|e| e.into_inner());
            u64::from(input.set_vibration(a0, l, r))
        }
        0x0198 => {
            // XamInputGetKeystrokeEx(user_index_ptr, flags, keystroke_ptr): X_INPUT_KEYSTROKE is
            // { virtual_key, unicode, flags: be u16, user_index, hid_code: u8 }.
            if a2 == 0 {
                0xA0 // ERROR_BAD_ARGUMENTS
            } else if rt.is_ui_active() {
                // Keep key tracking synchronized while the host system UI owns focus so no
                // button press leaks to the game behind it.
                let user = if a0 != 0 { mem.read_be_u32(a0) } else { 0xFF };
                let _ = rt
                    .input
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_keystroke(user);
                let _ = mem.write_bytes(a2, &[0u8; 8]);
                0x10D2 // ERROR_EMPTY
            } else {
                let user = if a0 != 0 { mem.read_be_u32(a0) } else { 0xFF };
                let key = rt
                    .input
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_keystroke(user);
                let mut out = [0u8; 8];
                if let Ok(Some((vk, flags, idx))) = key {
                    out[..2].copy_from_slice(&vk.to_be_bytes());
                    out[4..6].copy_from_slice(&flags.to_be_bytes());
                    out[6] = idx;
                }
                let _ = mem.write_bytes(a2, &out);
                match key {
                    Ok(Some((_, _, idx))) => {
                        if a1 & 0x4000_0000 != 0 && a0 != 0 {
                            mem.write_be_u32(a0, u32::from(idx)); // XINPUT_FLAG_ANY_USER: who pressed
                        }
                        0
                    }
                    Ok(None) => 0x10D2, // ERROR_EMPTY
                    Err(code) => u64::from(code),
                }
            }
        }

        // =========================================================================
        // Kinect / NUI (wired directly to crates/kinect, ADR-003 & ADR-007!)
        // =========================================================================
        0x0885 => {
            // XamNuiGetDeviceStatus(status_ptr) -> 24-byte X_NUI_DEVICE_STATUS
            if a0 != 0 {
                let _ = mem.write_bytes(a0, &[0u8; 24]);
                mem.write_be_u32(a0 + 0x0C, 3); // bit 0: camera present, bit 1: mic ready
            }
            0
        }
        0x08DD => {
            // XamNuiGetDeviceSerialNumber(buf, len)
            if a0 != 0 && a1 > 0 {
                let serial = b"XENRUST-WEBCAM-001\0";
                let n = serial.len().min(a1 as usize);
                let _ = mem.write_bytes(a0, &serial[..n]);
            }
            0
        }
        0x0870 => {
            // XamNuiCameraTiltGetStatus(status_ptr, size) -> 0x50-byte 'XtSs' block
            if a0 != 0 {
                let _ = mem.write_bytes(a0, &[0u8; 0x50]);
                mem.write_be_u32(a0, 0x5874_5373); // 'XtSs'
                let skel = rt.latest_skeleton();
                for (i, &c) in skel.floor.iter().enumerate() {
                    mem.write_be_u32(a0 + 0x30 + (i as u32) * 4, c.to_bits());
                }
            }
            0
        }
        0x0881 => {
            // XamNuiCameraElevationGetAngle(out_angle_ptr) -> live sensor tilt in degrees
            if a0 != 0 {
                let deg = rt.kinect_tilt().map_or(0, |d| d.round() as i32);
                mem.write_be_u32(a0, deg as u32);
            }
            0
        }
        0x0869 => {
            // XamUserNuiGetUserIndex(tracking_id, out_user_idx) -> player 0
            if a1 != 0 {
                mem.write_be_u32(a1, 0);
            }
            0
        }
        0x086A => {
            // XamUserNuiGetEnrollmentIndex(tracking_id, out_idx) -> 0xFFFFFFFF (guest)
            if a1 != 0 {
                mem.write_be_u32(a1, u32::MAX);
            }
            0
        }
        0x0873 => 1, // XamNuiIdentityGetSessionId
        0x0356 => {
            // XamShowNuiGuideUI: Xbox 360 Kinect Guide (framing guide + manual tilt + auto tilt).
            println!("[kinect] game opened the Kinect Guide (ordinal 0x0356)");
            if rt.is_windowed() {
                rt.open_kinect_ui(KinectUiMode::Guide);
            } else {
                system_ui_opened_and_closed(rt);
            }
            0
        }
        0x046B => {
            // XamShowNuiTroubleshooterUI ("Kinect Tuner" / "Kinect Config"): automatic tilt only.
            println!("[kinect] game opened the Kinect tuner (ordinal 0x046b)");
            rt.request_kinect_tune();
            if rt.is_windowed() {
                rt.open_kinect_ui(KinectUiMode::Tuner);
            } else {
                system_ui_opened_and_closed(rt);
            }
            0
        }
        0x0849 | 0x084A | 0x0863 | 0x0865 | 0x086D | 0x0880 | 0x0883 | 0x0895 | 0x0472 | 0x0477
        | 0x0478 | 0x0479 => 0,
        // XamShowNuiGamerCardUIForXUID / XamShowNuiMarketplaceUI / XamShowNuiControllerRequiredUI
        // and XamShowGoldUpgradeUI: system screens XenRust does not draw.
        0x0474 | 0x0476 | 0x047B | 0x06A5 => 0,
        0x02D9 => {
            // XamShowDirtyDiscErrorUI(user): the game gave up reading its disc.
            eprintln!("[xam] the game reports a disc read error (XamShowDirtyDiscErrorUI)");
            0
        }

        // =========================================================================
        // Avatars (Kinect Sports): everyone gets the title's own default body.
        // =========================================================================
        0x05DC | 0x05DD | 0x05E3 => 0, // XamAvatarInitialize / Shutdown / SetCustomAsset
        0x05E0 => {
            // XamAvatarGetAssetsResultSize(mask, result_size_ptr, gpu_size_ptr)
            mem.write_be_u32(a1, avatar::RESULT_SIZE);
            mem.write_be_u32(a2, 0);
            0
        }
        0x05E1 => {
            // XamAvatarGetAssets(metadata, mask, flags, result, gpu_buffer, overlapped). Kinect
            // Sports walks the result even when the call fails (Xenia 4D5308C9 note), so it must
            // succeed.
            if a3 != 0 {
                let body = rt.avatar_body(avatar::dressed_by_title(a1));
                let profile = rt.avatar_profile();
                avatar::write_assets_with_profile(mem, a3, a0, a1, body.as_ref(), profile.as_ref());
            }
            match ctx.r[8] as u32 {
                0 => 0,
                ov => complete_overlapped(rt, ctx, ov, 0),
            }
        }
        0x05E7 => match a3 {
            // XamAvatarLoadAnimation(asset_id, flags, out, overlapped)
            0 => 0,
            ov => complete_overlapped(rt, ctx, ov, 0),
        },
        0x05EB => {
            // XamAvatarGetMetadataRandom(body_type, count, metadata, overlapped)
            let count = (a1 as usize).clamp(1, 16);
            static RAND_SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
            if a2 != 0 {
                for i in 0..count {
                    let seed = RAND_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    avatar::write_random_metadata(
                        mem,
                        a2 + (i as u32) * avatar::METADATA_SIZE as u32,
                        seed,
                        a0,
                    );
                }
            }
            match a3 {
                0 => 0,
                ov => complete_overlapped(rt, ctx, ov, 0),
            }
        }
        0x05EF => {
            // XamAvatarGetMetadataSignedOutProfile(index, metadata, overlapped)
            if a1 != 0 {
                avatar::write_random_metadata(mem, a1, a0.wrapping_add(100), 0);
            }
            match a2 {
                0 => 0,
                ov => complete_overlapped(rt, ctx, ov, 0),
            }
        }
        0x05DE => {
            // XamAvatarGetManifestLocalUser(user, metadata, overlapped): returns the user's
            // uploaded Xbox 360 avatar if configured, otherwise ERROR_FUNCTION_FAILED.
            if let Some(profile) = rt.avatar_profile() {
                profile.write_manifest(mem, a1);
                match a2 {
                    0 => 0,
                    ov => complete_overlapped(rt, ctx, ov, 0),
                }
            } else {
                match a2 {
                    0 => 0x8000_4005,
                    ov => complete_overlapped_ex(rt, ctx, ov, 0x65B, 0x8000_4005, 0),
                }
            }
        }
        0x05F1 => rt
            .avatar_profile()
            .map_or(1, |p| u64::from(p.body_type.as_u32())), // XamAvatarManifestGetBodyType

        // =========================================================================
        // Voice: no headset
        // =========================================================================
        0x030C => {
            // XamVoiceCreate(user, max_packets, out_voice)
            mem.write_be_u32(a2, 0);
            5 // ERROR_ACCESS_DENIED
        }
        0x030E => 0x8007_00AA,         // XamVoiceSubmitPacket -> busy
        0x030D | 0x030F | 0x0497 => 0, // HeadsetPresent / Close / IsActiveProcess
        0x01A0 | 0x01A1 => 0,          // XamEnableInactivityProcessing / ResetInactivity
        0x0213 => {
            // XamUserAreUsersFriends(user, xuids, count, are_friends, overlapped): offline.
            mem.write_be_u32(a3, 0);
            match ctx.r[7] as u32 {
                0 => 0,
                ov => complete_overlapped(rt, ctx, ov, 0),
            }
        }

        // =========================================================================
        // XAM Messaging (`XMsgInProcessCall` / `0xFE` NUI app messages)
        // =========================================================================
        0x01F4 | 0x01F6 => {
            // XMsgInProcessCall(app_id, msg_id, buf_ptr, buf_size)
            if a0 == 0xFE {
                match a1 {
                    0x0002_B001 => rt.set_nui_streaming(true),
                    0x0002_B002 => {
                        // Intercept NUI skeleton worker submission and inject native Kinect frame!
                        if a2 != 0 && a3 >= xenrust_kinect::frame::FRAME_SIZE as u32 {
                            let frame_bytes = rt.latest_skeleton().to_xbox_bytes();
                            let _ = mem.write_bytes(a2, &frame_bytes);
                        }
                    }
                    0x0002_B004 => rt.set_nui_streaming(false),
                    0x0002_C00C => return ctx.r[3] = 0x8000_4005, // E_FAIL (no biometric profiles)
                    0x0002_000E => {
                        // XEnumerateCrossTitle(X_ENUMERATE_PARAM { user, flags, private + 0x18,
                        // buffer, size, items, items_returned_ptr }): the next saves on disk.
                        let n = if a2 != 0 { next_saves(rt, a2) } else { 0 };
                        let items_returned = if a2 != 0 {
                            mem.read_be_u32(a2 + 0x18)
                        } else {
                            0
                        };
                        if items_returned != 0 {
                            mem.write_be_u32(items_returned, n);
                        }
                        // HRESULT_FROM_WIN32(ERROR_NO_MORE_FILES) once every save was listed.
                        return ctx.r[3] = if n > 0 { 0 } else { 0x8007_0012 };
                    }
                    _ => {}
                }
            }
            0
        }
        // XMsgCompleteIORequest(overlapped, result, extended_error, length)
        0x01F5 => {
            complete_overlapped_ex(rt, ctx, a0, a1, a2, a3);
            0
        }
        0x01FB => {
            // XamGetOverlappedResult(overlapped, length_ptr, wait)
            // shortcut: XAM work here completes before its call returns, so nothing waits.
            let result = mem.read_be_u32(a0);
            if result == 997 {
                996 // ERROR_IO_INCOMPLETE
            } else {
                if result == 0 && a1 != 0 {
                    mem.write_be_u32(a1, mem.read_be_u32(a0 + 4));
                }
                u64::from(result)
            }
        }
        0x024F => {
            // XamGetPrivateEnumStructureFromHandle(handle, out_ptr): aggregate enumerators only.
            let p = rt.object_ptr(a0).unwrap_or(0);
            if a1 != 0 {
                mem.write_be_u32(a1, p);
            }
            if p != 0 { 0 } else { 6 } // ERROR_INVALID_HANDLE
        }
        0x01F7 | 0x01F8 | 0x01FC => 0,

        // =========================================================================
        // User Profile, Content, Enumerators, Notifications & UI
        // =========================================================================
        0x0210 => {
            // XamUserGetSigninState(user_index) -> 1 = signed in locally for slot 0
            u64::from(u32::from(a0 == 0))
        }
        0x0219 => {
            // XamUserReadProfileSettings(title_id, user, xuid_count, xuids, count, ids,
            // buffer_size_ptr, buffer, overlapped). A first call without a buffer asks for its size.
            let (count, ids) = (ctx.r[7] as u32, ctx.r[8] as u32);
            let (size_ptr, buf) = (ctx.r[9] as u32, ctx.r[10] as u32);
            let ov = mem.read_be_u32(ctx.r[1] as u32 + 0x54);
            if !(1..=32).contains(&count) || size_ptr == 0 {
                return ctx.r[3] = 87; // ERROR_INVALID_PARAMETER
            }
            let id = |i: u32| mem.read_be_u32(ids + i * 4);
            // Each user's settings, then the data of the text and binary ones.
            let data = |id: u32| {
                if matches!(id >> 28, 4 | 6) {
                    id >> 16 & 0xFFF
                } else {
                    0
                }
            };
            let each: u32 = (0..count).map(|i| 0x28 + data(id(i))).sum();
            let users = if a3 != 0 { a2.min(16) } else { 1 };
            let (have, need) = (mem.read_be_u32(size_ptr), 8 + users * each);
            if buf == 0 || have < need {
                mem.write_be_u32(size_ptr, need);
                return ctx.r[3] = 122; // ERROR_INSUFFICIENT_BUFFER
            }
            let known = match a3 {
                0 => a1 == 0,
                xuids => users > 0 && mem.read_be_u64(xuids) == LOCAL_XUID,
            };
            // ERROR_FUNCTION_FAILED with "no such user", or the settings: none was ever written, so
            // their source stays 0, "no value".
            let (result, extended) = if known { (0, 0) } else { (0x65B, 0x8007_0525) };
            if known {
                let _ = mem.write_bytes(buf, &vec![0; need as usize]);
                mem.write_be_u32(buf, count);
                mem.write_be_u32(buf + 4, buf + 8);
                for i in 0..count {
                    let setting = buf + 8 + i * 0x28;
                    match a3 {
                        0 => mem.write_be_u32(setting + 8, a1),
                        _ => mem.write_be_u64(setting + 8, LOCAL_XUID),
                    }
                    mem.write_be_u32(setting + 0x10, id(i));
                    mem.write_u8(setting + 0x18, (id(i) >> 28) as u8);
                }
            }
            match ov {
                0 => u64::from(result),
                ov => complete_overlapped_ex(rt, ctx, ov, result, extended, 0),
            }
        }
        0x020A => {
            // XamUserGetXUID(user_index, flags, xuid_ptr)
            if a0 == 0 && a2 != 0 {
                mem.write_be_u64(a2, 0xE000_0000_0000_0001);
                0
            } else {
                0x8000_4005
            }
        }
        0x020E => {
            // XamUserGetName(user_index, name_buf, len)
            if a0 == 0 && a1 != 0 && a2 > 0 {
                let name = b"XenRustPlayer\0";
                let n = name.len().min(a2 as usize);
                let _ = mem.write_bytes(a1, &name[..n]);
                0
            } else {
                0x8000_4005
            }
        }
        0x0227 => {
            // XamUserGetSigninInfo(user_index, flags, info_ptr)
            if a0 == 0 && a2 != 0 {
                let _ = mem.write_bytes(a2, &[0u8; 40]);
                mem.write_be_u64(a2, 0xE000_0000_0000_0001); // xuid
                mem.write_be_u32(a2 + 12, 1); // signed in locally
                let name = b"XenRustPlayer\0";
                let _ = mem.write_bytes(a2 + 24, name);
                0
            } else {
                0x8000_4005
            }
        }
        0x0212 => {
            // XamUserCheckPrivilege(user_index, priv, out_result)
            if a2 != 0 {
                mem.write_be_u32(a2, 1);
            }
            0
        }
        0x025C if a2 == 2 && a1 <= 1 => {
            // XamContentCreateEnumerator(user, device, content_type, flags, items_per_enumerate,
            // buffer_size_ptr, handle_ptr) for downloadable content: the packages installed in
            // the save folder (`content::install_dlc`), on any device or the hard drive.
            let mut left = rt
                .vfs
                .save_root()
                .map(|root| content::list(root, rt.title_id(), 2))
                .unwrap_or_default();
            left.reverse();
            let h = rt.insert_object(KernelObject::ContentEnumerator(Arc::new(Mutex::new(left))));
            let (per_call, size_ptr, handle_ptr) =
                (ctx.r[7] as u32, ctx.r[8] as u32, ctx.r[9] as u32);
            if size_ptr != 0 {
                mem.write_be_u32(
                    size_ptr,
                    per_call.max(1) * content::CONTENT_DATA_SIZE as u32,
                );
            }
            if handle_ptr != 0 {
                mem.write_be_u32(handle_ptr, h);
            }
            0
        }
        0x0231 | 0x024E | 0x025C | 0x025D | 0x0279 | 0x02EE => {
            // Create enumerator handle -> returns valid handle; XamEnumerate yields 0 items
            let private = Arc::new(Mutex::new(0));
            let h = rt.insert_object(KernelObject::Enumerator(Arc::clone(&private)));
            if ordinal == 0x0279
                && let Ok(p) = mem.alloc_system(0x28, 4)
            {
                // X_KENUMERATOR { app 0xFE, open/close messages, user any, 1 item, flags }, then
                // { "XEN" signature, handle, content type, next save }: the title's XEnumerate
                // sends its open message to app 0xFE.
                for (i, v) in [0xFE, 0x2_000E, 0x2_0010, 0xFF, 1, 0, 0x5845_4E00, h, a2, 0]
                    .into_iter()
                    .enumerate()
                {
                    mem.write_be_u32(p + 4 * i as u32, v);
                }
                *private.lock().unwrap_or_else(|e| e.into_inner()) = p;
            }
            let (buf_size_ptr, handle_ptr) = match ordinal {
                0x0231 => (ctx.r[7] as u32, ctx.r[8] as u32), // XamProfileCreateEnumerator
                0x024E => (0u32, ctx.r[10] as u32),           // XamCreateEnumeratorHandle
                0x025C => (ctx.r[8] as u32, ctx.r[9] as u32), // XamContentCreateEnumerator
                0x025D => (ctx.r[6] as u32, ctx.r[7] as u32), // XamContentCreateDeviceEnumerator
                0x0279 => (0, ctx.r[7] as u32),               // XamContentAggregateCreateEnumerator
                0x02EE => (ctx.r[9] as u32, ctx.r[10] as u32), // XamUserCreateAchievementEnumerator
                _ => (0, 0),
            };
            if buf_size_ptr >= 0x1000 && mem.is_committed(buf_size_ptr) {
                mem.write_be_u32(buf_size_ptr, 0x1000);
            }
            if handle_ptr >= 0x1000 && mem.is_committed(handle_ptr) {
                mem.write_be_u32(handle_ptr, h);
            }
            0
        }
        0x0250 | 0x0232 => match rt.get_content_enumerator(a0).filter(|_| ordinal == 0x0250) {
            None => 0x0000_0012, // XamEnumerate -> ERROR_NO_MORE_FILES (18)
            Some(left) => {
                // XamEnumerate(handle, flags, buffer, buffer_size, items_returned_ptr, overlapped)
                let (returned, ov) = (ctx.r[7] as u32, ctx.r[8] as u32);
                let mut left = left.lock().unwrap_or_else(|e| e.into_inner());
                let fit = a3 as usize / content::CONTENT_DATA_SIZE;
                let batch: Vec<_> = (0..fit).map_while(|_| left.pop()).collect();
                for (i, d) in batch.iter().enumerate() {
                    let _ = mem.write_bytes(a2 + (i * content::CONTENT_DATA_SIZE) as u32, d);
                }
                let n = batch.len() as u32;
                let result = if n == 0 { 0x12 } else { 0 };
                if returned != 0 {
                    mem.write_be_u32(returned, n);
                }
                if ov != 0 {
                    let extended = if n == 0 { 0x8007_0012 } else { 0 };
                    complete_overlapped_ex(rt, ctx, ov, result, extended, n)
                } else {
                    u64::from(result)
                }
            }
        },
        0x0265 => 0, // XamContentGetDeviceState -> ready
        0x025E => {
            // XamContentGetDeviceData(device_id, X_CONTENT_DEVICE_DATA*): the one hard drive, id 1.
            if a0 != 1 {
                0x48F // ERROR_DEVICE_NOT_CONNECTED
            } else {
                let _ = mem.write_bytes(a1, &[0; 0x50]);
                mem.write_be_u32(a1, 1);
                mem.write_be_u32(a1 + 4, 1); // HDD
                mem.write_be_u64(a1 + 8, 20 << 30);
                mem.write_be_u64(a1 + 0x10, 10 << 30);
                for (i, c) in "Hard Drive".encode_utf16().enumerate() {
                    mem.write_be_u16(a1 + 0x18 + 2 * i as u32, c);
                }
                0
            }
        }
        0x0266 => {
            // XamContentGetLicenseMask(mask_ptr, overlapped) -> full retail license
            if a0 != 0 {
                mem.write_be_u32(a0, 0xFFFF_FFFF);
            }
            0
        }
        0x028A => u64::from(rt.create_notify_listener(ctx.r[3])), // XamNotifyCreateListener(areas)
        0x02CB | 0x0470 => {
            // XamShowDeviceSelectorUI(user, content_type, flags, total_requested: u64, device_id_ptr,
            // overlapped): no UI, the hard drive (device 1) is chosen, as Xenia does headless.
            // XamShowNuiDeviceSelectorUI takes a tracking id before them.
            let first = if ordinal == 0x0470 { 4 } else { 3 };
            let (dev, ov) = (ctx.r[first + 4] as u32, ctx.r[first + 5] as u32);
            if ov == 0 || dev == 0 {
                0x57 // ERROR_INVALID_PARAMETER
            } else {
                mem.write_be_u32(dev, 1);
                system_ui_opened_and_closed(rt);
                complete_overlapped(rt, ctx, ov, 0)
            }
        }
        0x02BC | 0x047A => {
            // XamShowSigninUI(panes, flags) / XamShowNuiSigninUI(tracking_id, user, flags): player
            // 0 is always signed in, so there is nothing to choose.
            system_ui_opened_and_closed(rt);
            0
        }
        0x028B => {
            // XNotifyGetNext(handle, match_id, id_ptr, param_ptr) -> BOOL
            let next = rt.next_notification(a0, a1);
            let (id, param) = next.unwrap_or((0, 0));
            for (ptr, v) in [(a2, id), (a3, param)] {
                if ptr != 0 {
                    mem.write_be_u32(ptr, v);
                }
            }
            u64::from(next.is_some())
        }
        0x02EC => u64::from(rt.is_ui_active()), // XamIsUIActive
        0x0259 => {
            // XamContentCreateEx(user, root_name, content_data, flags, disposition_ptr,
            //                    license_mask_ptr, cache_size, content_size, overlapped)
            let overlapped = mem.read_be_u32(ctx.r[1] as u32 + 0x54);
            let (result, disposition) = match rt.vfs.save_root() {
                Some(root) => {
                    let mut data = [0u8; content::CONTENT_DATA_SIZE];
                    mem.read_bytes_into(a2, &mut data);
                    match content::create(root, rt.title_id(), &data, a3 & 0xF) {
                        Ok((dir, d)) => {
                            rt.vfs.mount_content(&mem.read_c_string(a1, 64), dir);
                            (0, d)
                        }
                        Err(e) => (e, 0),
                    }
                }
                None => (0, 0), // no save folder: nothing is mounted and writes fail
            };
            let (a4, a5) = (ctx.r[7] as u32, ctx.r[8] as u32);
            if a4 != 0 {
                mem.write_be_u32(a4, disposition);
            }
            if a5 != 0 && result == 0 {
                // Saves carry no license; downloadable content (type 2) is fully licensed.
                let dlc = mem.read_be_u32(a2 + 4) == 2;
                mem.write_be_u32(a5, if dlc { 0xFFFF_FFFF } else { 0 });
            }
            if overlapped != 0 {
                let extended = if result == 0 { 0 } else { 0x8007_0000 | result };
                complete_overlapped_ex(rt, ctx, overlapped, result, extended, disposition)
            } else {
                u64::from(result)
            }
        }
        0x0262 => {
            // XamContentGetCreator(user, content_data, is_creator_ptr, creator_xuid_ptr, overlapped)
            // The local profile made every save on disk.
            let mut data = [0u8; content::CONTENT_DATA_SIZE];
            mem.read_bytes_into(a1, &mut data);
            let found = rt
                .vfs
                .save_root()
                .is_some_and(|root| content::exists(root, rt.title_id(), &data));
            let saved_game = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) == 1;
            if found && a2 != 0 {
                mem.write_be_u32(a2, u32::from(saved_game));
            }
            if found && a3 != 0 {
                mem.write_be_u64(a3, if saved_game { LOCAL_XUID } else { 0 });
            }
            let result = if found {
                0
            } else {
                content::ERROR_PATH_NOT_FOUND
            };
            let overlapped = ctx.r[7] as u32;
            if overlapped != 0 {
                let extended = if found { 0 } else { 0x8007_0000 | result };
                complete_overlapped_ex(rt, ctx, overlapped, result, extended, 0)
            } else {
                u64::from(result)
            }
        }
        0x025A => {
            // XamContentClose(root_name, overlapped): the files stay in the save folder.
            rt.vfs.unmount_content(&mem.read_c_string(a0, 64));
            if a1 != 0 {
                complete_overlapped(rt, ctx, a1, 0)
            } else {
                0
            }
        }
        0x025B => {
            // XamContentDelete(user, content_data, overlapped)
            let mut data = [0u8; content::CONTENT_DATA_SIZE];
            mem.read_bytes_into(a1, &mut data);
            let deleted = match rt.vfs.save_root() {
                Some(root) => content::delete(root, rt.title_id(), &data),
                None => Err(content::ERROR_PATH_NOT_FOUND),
            };
            let result = deleted.err().unwrap_or(0);
            if a2 != 0 {
                let extended = if result == 0 { 0 } else { 0x8007_0000 | result };
                complete_overlapped_ex(rt, ctx, a2, result, extended, 0)
            } else {
                u64::from(result)
            }
        }
        0x0208 | 0x0211 | 0x0217 | 0x0218 | 0x021A | 0x0222 | 0x025F | 0x0269 | 0x0270 | 0x0271
        | 0x028C | 0x02B4 | 0x02B5 | 0x02B7 | 0x02BF | 0x02C1 | 0x02C7 | 0x02CA | 0x02CE
        | 0x02D5 | 0x02DC | 0x02E7 => 0,

        // =========================================================================
        // Video / Audio / System info
        // =========================================================================
        0x03CB => 0x0003_0000, // XGetAVPack -> HDMI
        0x03D1 => {
            // XGetVideoMode(mode_ptr)
            if a0 != 0 {
                mem.write_be_u32(a0, 1280);
                mem.write_be_u32(a0 + 4, 720);
                mem.write_be_u32(a0 + 12, 1);
                mem.write_be_u32(a0 + 16, 1);
                mem.write_be_u32(a0 + 20, 60.0f32.to_bits());
            }
            0
        }
        0x01CF => u64::from(rt.title_id()), // XamGetCurrentTitleId
        0x03CC => u64::from(rt.game_region()), // XGetGameRegion
        0x03D2 | 0x03CD => u64::from(rt.language()), // XamGetLanguage / XGetLanguage
        // XamGetLocaleEx gives an XC_LOCALE, not a language.
        // shortcut: always the one it gave before, whatever the language; map them if a game minds.
        0x05D7 => 1,
        0x0280 => {
            // XamGetExecutionId(out_ptr_ptr)
            if a0 != 0 {
                mem.write_be_u32(a0, rt.execution_id_guest_addr());
            }
            0
        }
        0x0282 => 0x2004_0900, // XamGetSystemVersion
        0x01A9 => {
            ctx.halted = 1;
            0
        }
        0x01A4 | 0x01A6 | 0x01A7 | 0x01A8 | 0x02F5 | 0x0318 | 0x048E | 0x0490 | 0x0686 | 0x07E1 => {
            0
        }

        // =========================================================================
        // Offline Networking / HTTP / Online stubs (73 ordinals, offline per MAP.md)
        // =========================================================================
        0x004B => 0, // NetDll_XNetGetEthernetLinkStatus -> offline
        0x0001..=0x0070
        | 0x00C9..=0x00DC
        | 0x0135
        | 0x0136
        | 0x0316
        | 0x0317
        | 0x0482..=0x0485
        | 0x04BC..=0x04BF
        | 0x04EE => 0,

        _ => {
            rt.record_unhandled_import("xam.xex", ordinal);
            0
        }
    };

    ctx.r[3] = ret;
}

/// Writes the saves after the aggregate enumerator's cursor into an `X_ENUMERATE_PARAM`'s buffer
/// as `XCONTENT_AGGREGATE_DATA` and moves the cursor. Returns how many it wrote.
fn next_saves(rt: &XenRuntime, param: u32) -> u32 {
    let mem = &rt.memory;
    let Some(root) = rt.vfs.save_root() else {
        return 0;
    };
    // `private + 0x18` points at our signature; the content type and cursor follow the handle.
    let sig = mem.read_be_u32(param + 8);
    if sig < 0x18 || mem.read_be_u32(sig) != 0x5845_4E00 {
        return 0;
    }
    let (content_type, cursor) = (mem.read_be_u32(sig + 8), mem.read_be_u32(sig + 0xC));
    let (buffer, size, items) = (
        mem.read_be_u32(param + 0xC),
        mem.read_be_u32(param + 0x10),
        mem.read_be_u32(param + 0x14),
    );
    let saves = content::list(root, rt.title_id(), content_type);
    let next = saves.iter().skip(cursor as usize);
    let n = next
        .clone()
        .count()
        .min(items as usize)
        .min((size / AGGREGATE_DATA_SIZE) as usize);
    for (i, data) in next.take(n).enumerate() {
        let p = buffer + i as u32 * AGGREGATE_DATA_SIZE;
        let _ = mem.write_bytes(p, &[0; AGGREGATE_DATA_SIZE as usize]);
        let _ = mem.write_bytes(p, data);
        mem.write_be_u64(p + 0x138, LOCAL_XUID);
        mem.write_be_u32(p + 0x140, rt.title_id());
    }
    mem.write_be_u32(sig + 0xC, cursor + n as u32);
    n as u32
}

/// `XN_SYS_UI` on, then off: a system screen XenRust does not draw "closed" right away. Titles
/// wait for the pair before they take input again.
fn system_ui_opened_and_closed(rt: &XenRuntime) {
    rt.broadcast_notification(0x09, 1);
    rt.broadcast_notification(0x09, 0);
}

/// The depth picture of image stream `stream` for the newest skeletons, as a `NUI_IMAGE_FRAME`
/// whose `pFrameTexture` is a linear k_16 D3D texture: one per skeleton frame, else None.
/// JD2015 locks the texture and copies pitch x height bytes into its own (ADR-028).
/// The colour stream gets the camera's picture the same way, as X8R8G8B8.
fn next_image_frame(rt: &XenRuntime, stream: u32) -> Option<u32> {
    let (kind, res) = (stream & 0xFF, (stream >> 8) & 0xFF);
    // 16-bit depth << 3, with the player index in the low bits: 0, 4 (in colour space) and
    // 7 (80x60). Without it: 3, 5 (in colour space) and 8 (80x60).
    // 1 colour, which the camera has at 640x480 only.
    let color = kind == 1 && res == 2;
    let index = [0, 4, 7].contains(&kind);
    if stream >> 16 != 0x4E55 || !(color || index || [3, 5, 8].contains(&kind)) {
        return None;
    }
    let (w, h) = match res {
        0 => (80u32, 60u32),
        1 => (320, 240),
        2 => (640, 480),
        _ => return None,
    };
    // Linear rows are 256-byte aligned, like the game's own 320x240 copy (768 bytes); LockRect
    // reports the fetch constant's pitch, so both must agree.
    let pitch = (w * if color { 4 } else { 2 }).next_multiple_of(256);
    let mem = &rt.memory;
    let (skel, number, ms) = rt.latest_skeleton_snapshot();
    let mut images = rt.nui_images.lock().unwrap_or_else(|e| e.into_inner());
    if let std::collections::btree_map::Entry::Vacant(e) = images.entry(stream) {
        let frame = mem.alloc_system(0x80, 0x40).ok()?;
        // The Kinect library rounds the height up to 32 rows and puts its pictures one after
        // another. Kinect Party counts on it: it copies 320 rows of a 320x240 picture.
        let room = pitch * h.next_multiple_of(32) * 2;
        let pixels = mem.alloc_physical(room, 0x1000).ok()?;
        // D3D texture header after the frame: Common (texture), ReferenceCount, fences,
        // Identifier, BaseFlush, MipFlush, then the 6-dword texture fetch constant.
        let header = [3, 1, 0, 0, 0, 0xFFFF_0000, 0xFFFF_0000];
        let mut fetch = [
            2 | (pitch / 64) << 22, // texture, pitch in 32 texels, linear
            // k_16, 8in16, base as the CPU address: LockRect returns it unchanged, the GPU
            // drops the top bits.
            24 | 1 << 6 | (pixels & 0xFFFF_F000),
            (w - 1) | (h - 1) << 13, // size
            0x688 << 1 | 1,          // swizzle xyzw, integer samples (D3DFORMAT 0x1A220058)
            0,                       // one mip level
            1 << 9,                  // 2D
        ];
        if color {
            fetch[0] = 2 | (pitch / 128) << 22;
            fetch[1] = 6 | 2 << 6 | (pixels & 0xFFFF_F000); // k_8_8_8_8, 8in32
            fetch[3] = 0xA0A << 1; // swizzle zyx1, fractions
        }
        for (i, v) in header.iter().chain(&fetch).enumerate() {
            mem.write_be_u32(frame + 0x40 + 4 * i as u32, *v);
        }
        e.insert((frame, pixels, 0));
    }
    let (frame, pixels, last) = images.get_mut(&stream)?;
    if number == 0 || *last == number {
        return None;
    }
    *last = number;
    let depth = if color {
        Vec::new()
    } else if (w, h) == (320, 240) || rt.nui_depth_measured() {
        let mut d = rt.nui_depth_320(number, &skel);
        if (w, h) != (320, 240) {
            // Nearest pixel of the camera's 320x240 picture.
            let (w, h) = (w as usize, h as usize);
            d = (0..w * h)
                .map(|i| d[(i / w) * 240 / h * 320 + (i % w) * 320 / w])
                .collect();
        }
        if !index {
            for px in &mut d {
                *px &= !7;
            }
        }
        d
    } else {
        xenrust_kinect::depth::player_depth(&skel, w as usize, h as usize, index)
    };
    if color {
        let _ = mem.write_bytes(*pixels, &rt.nui_color()?);
    } else {
        let mut rows = vec![0u8; (pitch * h) as usize];
        for (row, line) in rows
            .chunks_mut(pitch as usize)
            .zip(depth.chunks(w as usize))
        {
            for (px, d) in row.chunks_mut(2).zip(line) {
                px.copy_from_slice(&d.to_be_bytes());
            }
        }
        let _ = mem.write_bytes(*pixels, &rows);
    }
    // NUI_IMAGE_FRAME: liTimeStamp, dwFrameNumber, eImageType, eResolution, pFrameTexture,
    // dwFrameFlags, ViewArea (zoom, centre x, centre y).
    mem.write_be_u64(*frame, ms);
    for (i, v) in [number, kind, res, *frame + 0x40, 0, 0, 0, 0]
        .iter()
        .enumerate()
    {
        mem.write_be_u32(*frame + 8 + 4 * i as u32, *v);
    }
    Some(*frame)
}

/// Executes a native NUI/Kinect hook override installed at recompile time (ADR-007).
pub fn dispatch_nui_hook(rt: &XenRuntime, ctx: &mut CpuContext, hook_id: u32) {
    match hook_id {
        nui_hook::SKELETON_GET_NEXT_FRAME => {
            // HRESULT NuiSkeletonGetNextFrame(DWORD dwMillisecondsToWait, NUI_SKELETON_FRAME *pFrame)
            let frame_ptr = ctx.r[4] as u32;
            if frame_ptr != 0 {
                let (skel, number, ms) = rt.latest_skeleton_snapshot();
                let bytes = skel.to_xbox_bytes();
                let _ = rt.memory.write_bytes(frame_ptr, &bytes);
                // liTimeStamp (+0x00) and dwFrameNumber (+0x08) of NUI_SKELETON_FRAME.
                rt.memory.write_be_u64(frame_ptr, ms);
                rt.memory.write_be_u32(frame_ptr + 8, number);
                ctx.r[3] = 0; // S_OK
            } else {
                ctx.r[3] = 0x8007_0057; // E_INVALIDARG
            }
        }
        nui_hook::NUI_INITIALIZE => {
            rt.set_nui_streaming(true);
            ctx.r[3] = 0;
        }
        nui_hook::NUI_SHUTDOWN => {
            rt.set_nui_streaming(false);
            ctx.r[3] = 0;
        }
        nui_hook::SET_FRAME_END_EVENT => {
            // NuiSetFrameEndEvent(HANDLE hEvent, DWORD dwFlags)
            let obj = crate::xboxkrnl::handle_object(rt, &rt.memory, ctx, ctx.r[3] as u32);
            rt.set_nui_frame_event(obj.unwrap_or(0));
            ctx.r[3] = 0;
        }
        nui_hook::SKELETON_TRACKING_ENABLE => {
            // NuiSkeletonTrackingEnable(HANDLE hNextFrameEvent, DWORD dwFlags): signalled per
            // skeleton like the frame end event (Kinect Sports waits on it, JD2015 passes 0).
            let ev = ctx.r[3] as u32;
            let obj = (ev != 0)
                .then(|| crate::xboxkrnl::handle_object(rt, &rt.memory, ctx, ev))
                .flatten();
            rt.set_nui_skeleton_event(obj.unwrap_or(0));
            ctx.r[3] = 0;
        }
        nui_hook::IMAGE_STREAM_OPEN => {
            // NuiImageStreamOpen(type, resolution, flags, frame_limit, hNextFrameEvent, phStream)
            // The handle carries the stream's type and resolution.
            let out = ctx.r[8] as u32;
            if out != 0 {
                let (kind, res) = (ctx.r[3] as u32 & 0xFF, ctx.r[4] as u32 & 0xFF);
                rt.memory.write_be_u32(out, 0x4E55_0000 | res << 8 | kind);
            }
            ctx.r[3] = 0;
        }
        nui_hook::IMAGE_STREAM_GET_NEXT_FRAME => {
            // NuiImageStreamGetNextFrame(hStream, dwMillisecondsToWait, const NUI_IMAGE_FRAME **)
            ctx.r[3] = match next_image_frame(rt, ctx.r[3] as u32) {
                Some(frame) => {
                    rt.memory.write_be_u32(ctx.r[5] as u32, frame);
                    0
                }
                None => 0x8301_0001, // E_NUI_FRAME_NO_DATA: the game skips the stream
            };
        }
        _ => {
            ctx.r[3] = 0;
        }
    }
}

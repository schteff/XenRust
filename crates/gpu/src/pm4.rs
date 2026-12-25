use xenrust_cpu::GuestMemory;

/// Number of 32-bit registers in the Xenos GPU register file.
pub const REGISTER_FILE_SIZE: usize = 0x5000;

/// Key Xenos GPU dword register indices (from Xenia `registers.h` / `register_table.inc`).
pub mod reg {
    pub const CP_RB_BASE: usize = 0x01C0;
    pub const CP_RB_CNTL: usize = 0x01C1;
    pub const CP_RB_RPTR_ADDR: usize = 0x01C3;
    pub const CP_RB_RPTR: usize = 0x01C4;
    pub const CP_RB_WPTR: usize = 0x01C5;
    pub const SCRATCH_UMSK: usize = 0x01DC;
    pub const SCRATCH_ADDR: usize = 0x01DD;
    pub const SCRATCH_REG0: usize = 0x0578;
    pub const RB_EDRAM_TIMING: usize = 0x0F00;
    pub const RB_BC_CONTROL: usize = 0x0F01;
    pub const RB_SURFACE_INFO: usize = 0x2000;
    pub const RB_COLOR_INFO: usize = 0x2001;
    pub const RB_DEPTH_INFO: usize = 0x2002;
    pub const RB_COLOR1_INFO: usize = 0x2003;
    pub const RB_COLOR2_INFO: usize = 0x2004;
    pub const RB_COLOR3_INFO: usize = 0x2005;
    pub const SQ_PROGRAM_CNTL: usize = 0x2180;
    pub const RB_MODECONTROL: usize = 0x2208;
    pub const RB_COPY_CONTROL: usize = 0x2318;
    pub const RB_COPY_DEST_BASE: usize = 0x2319;
    pub const RB_COPY_DEST_PITCH: usize = 0x231A;
    pub const RB_COPY_DEST_INFO: usize = 0x231B;
    pub const RB_COPY_SURFACE_SLICE: usize = 0x2323;
    pub const SHADER_CONSTANT_ALU_BASE: usize = 0x4000;
    pub const SHADER_CONSTANT_FETCH_BASE: usize = 0x4800;
    pub const SHADER_CONSTANT_BOOL_BASE: usize = 0x4900;
    pub const SHADER_CONSTANT_LOOP_BASE: usize = 0x4908;
}

/// PM4 Type-3 command opcodes (from Xenia `xenos.h`).
pub mod pm4_op {
    pub const NOP: u8 = 0x10;
    pub const REG_RMW: u8 = 0x21;
    pub const DRAW_INDX: u8 = 0x22;
    pub const VIZ_QUERY: u8 = 0x23;
    pub const WAIT_FOR_IDLE: u8 = 0x26;
    pub const IM_LOAD: u8 = 0x27;
    pub const IM_LOAD_IMMEDIATE: u8 = 0x2B;
    pub const SET_CONSTANT: u8 = 0x2D;
    pub const LOAD_ALU_CONSTANT: u8 = 0x2F;
    pub const DRAW_INDX_2: u8 = 0x36;
    pub const INDIRECT_BUFFER_PFD: u8 = 0x37;
    pub const INVALIDATE_STATE: u8 = 0x3B;
    pub const WAIT_REG_MEM: u8 = 0x3C;
    pub const MEM_WRITE: u8 = 0x3D;
    pub const REG_TO_MEM: u8 = 0x3E;
    pub const INDIRECT_BUFFER: u8 = 0x3F;
    pub const COND_WRITE: u8 = 0x45;
    pub const EVENT_WRITE: u8 = 0x46;
    pub const ME_INIT: u8 = 0x48;
    pub const SET_BIN_MASK: u8 = 0x50;
    pub const SET_BIN_SELECT: u8 = 0x51;
    pub const INTERRUPT: u8 = 0x54;
    pub const SET_CONSTANT2: u8 = 0x55;
    pub const SET_SHADER_CONSTANTS: u8 = 0x56;
    pub const EVENT_WRITE_SHD: u8 = 0x58;
    pub const EVENT_WRITE_EXT: u8 = 0x5A;
    pub const EVENT_WRITE_ZPD: u8 = 0x5B;
    pub const WAIT_IB_PFD_COMPLETE: u8 = 0x5D;
    pub const CONTEXT_UPDATE: u8 = 0x5E;
    pub const XE_SWAP: u8 = 0x64;
}

pub const SWAP_SIGNATURE: u32 = 0x5357_4150; // "SWAP"

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderStage {
    Vertex,
    Pixel,
}

/// High-level GPU event emitted by the PM4 command processor for the renderer / swapchain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuCommand {
    LoadShader {
        stage: ShaderStage,
        dwords: Vec<u32>,
    },
    Draw {
        prim_type: u8,
        source_select: u8,
        index_is_u32: bool,
        num_indices: u32,
        index_phys_addr: u32,
        is_resolve_copy: bool,
    },
    Swap {
        /// Texture fetch constant 0 as `VdSwap` wrote it: the frontbuffer's layout and format.
        fetch: [u32; 6],
        frontbuffer_phys: u32,
        width: u32,
        height: u32,
        frame_index: u64,
        /// The renderer's last resolve into the frontbuffer as `(width, height, RGBA8)`, if any.
        frame: Option<(u32, u32, Vec<u8>)>,
    },
}

/// Xenos PM4 Command Processor: ring buffer, register file, indirect buffers, and events.
pub struct CommandProcessor {
    pub regs: Vec<u32>,
    pub ring_base_phys: u32,
    pub ring_size_dwords: u32,
    pub read_ptr: u32,
    pub write_ptr: u32,
    pub rptr_writeback_phys: u32,
    pub bin_mask: u64,
    pub bin_select: u64,
    pub frame_counter: u64,
    /// Xenia's `counter_`: counts vblanks and swaps; `EVENT_WRITE_SHD` fences can write it.
    pub vblank_counter: u32,
    pub packets_processed: u64,
    /// `DRAW_INDX` / `DRAW_INDX_2` packets seen, resolves included.
    pub draws_processed: u64,
    pub pending_commands: Vec<GpuCommand>,
    /// Diagnostics: draws per `[RB_SURFACE_INFO, RB_COLOR_INFO, RB_DEPTH_INFO, RB_MODECONTROL]`.
    pub draw_targets: std::collections::BTreeMap<[u32; 4], u64>,
    /// Diagnostics: resolves per `[surface, color, depth, copy_control, dest_info, dest_pitch,
    /// window_offset, vf0 rect x0|y0<<16, x1|y1<<16]`.
    pub resolve_states: std::collections::BTreeMap<[u32; 9], u64>,
    /// Diagnostics: constant packets per `[opcode, first register]`.
    pub constant_packets: std::collections::BTreeMap<[u32; 2], u64>,
    /// `PM4_INTERRUPT`s executed, for the kernel to run the guest callback on.
    pending_interrupts: Vec<CpInterrupt>,
    /// Runs the guest callback for a `PM4_INTERRUPT` before the next packet, like the real GPU,
    /// which waits for it; without it they are left for [`Self::take_interrupts`].
    pub on_interrupt: Option<Box<dyn Fn(CpInterrupt) + Send>>,
    /// Draws and resolves on the host GPU when set (ADR-014).
    pub renderer: Option<Box<crate::xenos::XenosRenderer>>,
    active_vs: Vec<u32>,
    active_ps: Vec<u32>,
    active_vs_hash: u64,
    active_ps_hash: u64,
    /// Monotonic counter bumped whenever any ALU constant register (`0x4000..0x4800`) is written.
    alu_consts_gen: u64,
    /// Reusable per-depth Type-3 PM4 packet payload buffers (eliminates millions of heap allocs).
    payload_scratch: [Vec<u32>; 5],
}

impl Default for CommandProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl CommandProcessor {
    pub fn new() -> Self {
        let mut regs = vec![0u32; REGISTER_FILE_SIZE];
        regs[reg::RB_EDRAM_TIMING] = 0x0810_0748;
        regs[reg::RB_BC_CONTROL] = 0x0000_200E;
        regs[0x1951] = 1;
        regs[0x1961] = 0x0500_02D0; // 1280x720
        Self {
            regs,
            ring_base_phys: 0,
            ring_size_dwords: 0,
            read_ptr: 0,
            write_ptr: 0,
            rptr_writeback_phys: 0,
            bin_mask: u64::MAX,
            bin_select: u64::MAX,
            frame_counter: 0,
            vblank_counter: 0,
            packets_processed: 0,
            draws_processed: 0,
            pending_commands: Vec::new(),
            draw_targets: Default::default(),
            resolve_states: Default::default(),
            constant_packets: Default::default(),
            pending_interrupts: Vec::new(),
            on_interrupt: None,
            renderer: None,
            active_vs: Vec::new(),
            active_ps: Vec::new(),
            active_vs_hash: 0,
            active_ps_hash: 0,
            alu_consts_gen: 1,
            payload_scratch: std::array::from_fn(|_| Vec::new()),
        }
    }

    fn set_shader(&mut self, stage: ShaderStage, dwords: &[u32]) {
        let hash = crate::xenos::hash_words(dwords);
        if stage == ShaderStage::Vertex {
            self.active_vs.clear();
            self.active_vs.extend_from_slice(dwords);
            self.active_vs_hash = hash;
        } else {
            self.active_ps.clear();
            self.active_ps.extend_from_slice(dwords);
            self.active_ps_hash = hash;
        }
    }

    fn render(&mut self, mem: &GuestMemory, call: crate::xenos::DrawCall) {
        if let Some(r) = self.renderer.as_mut() {
            r.draw_with_hints(
                &self.regs,
                mem,
                &call,
                &self.active_vs,
                &self.active_ps,
                self.active_vs_hash,
                self.active_ps_hash,
                self.alu_consts_gen,
            );
        }
    }

    /// One display vblank (60 Hz): advances the counter fences read.
    pub fn vblank(&mut self) {
        self.vblank_counter = self.vblank_counter.wrapping_add(1);
    }

    /// Advances the vblank counter by `n` ticks (used by the async CP thread).
    pub fn add_vblanks(&mut self, n: u32) {
        self.vblank_counter = self.vblank_counter.wrapping_add(n);
    }

    /// Updates `CP_RB_WPTR` without immediately draining (for async CP thread execution).
    pub fn set_write_ptr(&mut self, val: u32) {
        self.write_ptr = val;
        self.regs[reg::CP_RB_WPTR] = val;
    }

    /// Current primary ring buffer read pointer (`CP_RB_RPTR`).
    pub fn read_ptr(&self) -> u32 {
        self.read_ptr
    }

    fn record_target_stats(&mut self, mem: &GuestMemory) {
        let r = &self.regs;
        let key = [r[0x2000], r[0x2001], r[0x2002], r[reg::RB_MODECONTROL]];
        *self.draw_targets.entry(key).or_insert(0) += 1;
        if r[reg::RB_MODECONTROL] & 7 != 6 {
            return;
        }
        let (vf0, vf1) = (
            r[reg::SHADER_CONSTANT_FETCH_BASE],
            r[reg::SHADER_CONSTANT_FETCH_BASE + 1],
        );
        let mut rect = [0u32; 2];
        if (vf1 >> 2) & 0xFF_FFFF == 6 {
            let va = mem.physical_to_virtual(vf0 & 0x1FFF_FFFC);
            let f: Vec<f32> = (0..6)
                .map(|i| {
                    f32::from_bits(
                        gpu_swap(mem.read_be_u32(va + i * 4).swap_bytes(), vf1 & 3).swap_bytes(),
                    )
                })
                .collect();
            let (x0, x1) = (f[0].min(f[2]).min(f[4]), f[0].max(f[2]).max(f[4]));
            let (y0, y1) = (f[1].min(f[3]).min(f[5]), f[1].max(f[3]).max(f[5]));
            rect = [
                x0 as u32 & 0xFFFF | (y0 as u32) << 16,
                x1 as u32 & 0xFFFF | (y1 as u32) << 16,
            ];
        }
        let src = (r[reg::RB_COPY_CONTROL] & 7) as usize;
        let color = [0x2001, 0x2003, 0x2004, 0x2005]
            .get(src)
            .map_or(0, |&i| r[i]);
        let key = [
            r[0x2000],
            color,
            r[0x2002],
            r[reg::RB_COPY_CONTROL],
            r[reg::RB_COPY_DEST_INFO],
            r[reg::RB_COPY_DEST_PITCH],
            r[0x2080],
            rect[0],
            rect[1],
        ];
        *self.resolve_states.entry(key).or_insert(0) += 1;
    }

    /// Takes the `PM4_INTERRUPT`s executed since the last call.
    pub fn take_interrupts(&mut self) -> Vec<CpInterrupt> {
        std::mem::take(&mut self.pending_interrupts)
    }

    /// Physical address of scratch register `n`'s memory copy, if `SCRATCH_UMSK` enables it.
    fn scratch_addr(&self, n: usize) -> Option<u32> {
        (n < 8 && self.regs[reg::SCRATCH_UMSK] & (1 << n) != 0)
            .then(|| self.regs[reg::SCRATCH_ADDR] + n as u32 * 4)
    }

    /// Configures the primary PM4 ring buffer (`VdInitializeRingBuffer(ptr, size_log2)`).
    pub fn initialize_ring_buffer(&mut self, ptr_phys: u32, size_log2: u32) {
        self.ring_base_phys = ptr_phys & 0x1FFF_FFFF;
        self.ring_size_dwords = 1u32.checked_shl(size_log2 + 1).unwrap_or(0x4000);
        self.read_ptr = 0;
        self.write_ptr = 0;
        self.regs[reg::CP_RB_BASE] = self.ring_base_phys;
    }

    /// Configures read-pointer writeback (`VdEnableRingBufferRPtrWriteBack(ptr, block_size_log2)`).
    pub fn enable_rptr_writeback(&mut self, ptr_phys: u32, block_size_log2: u32) {
        self.rptr_writeback_phys = ptr_phys & 0x1FFF_FFFF;
        self.regs[reg::CP_RB_RPTR_ADDR] = self.rptr_writeback_phys;
        self.regs[reg::CP_RB_CNTL] = block_size_log2;
    }

    /// Handles a guest MMIO register read inside `0x7FC8_0000..0x7FC9_0000`.
    pub fn mmio_read32(&self, guest_addr: u32) -> u32 {
        let idx = ((guest_addr & 0xFFFF) / 4) as usize;
        if idx == reg::CP_RB_RPTR {
            return self.read_ptr;
        }
        if idx == reg::CP_RB_WPTR {
            return self.write_ptr;
        }
        self.regs.get(idx).copied().unwrap_or(0)
    }

    /// Handles a guest MMIO register write inside `0x7FC8_0000..0x7FC9_0000`.
    /// Writing `CP_RB_WPTR` (`0x01C5`) executes all pending PM4 packets in the ring buffer.
    pub fn mmio_write32(&mut self, guest_addr: u32, val: u32, mem: &GuestMemory) {
        let idx = ((guest_addr & 0xFFFF) / 4) as usize;
        if let Some(slot) = self.regs.get_mut(idx) {
            *slot = val;
        }
        if idx == reg::CP_RB_WPTR {
            self.write_ptr = val;
            self.drain_ring_buffer(mem);
        }
    }

    /// Drains PM4 packets from `read_ptr` up to `write_ptr` and writes back `read_ptr`. Stops at
    /// an unmet `WAIT_REG_MEM`, leaving `read_ptr` on it; call again to retry it.
    pub fn drain_ring_buffer(&mut self, mem: &GuestMemory) {
        if self.ring_size_dwords == 0 {
            return;
        }
        self.game_may_have_written();
        let mask = self.ring_size_dwords - 1;
        let mut guard = 0usize;
        let mut prev_frames = self.frame_counter;
        while self.read_ptr != self.write_ptr && guard < 1_000_000 {
            guard += 1;
            let mut stream = RingStream {
                base_va: mem.physical_to_virtual(self.ring_base_phys),
                mask,
                pos: self.read_ptr,
                end: self.write_ptr,
                mem,
            };
            if !self.execute_one_packet(&mut stream, mem, 0) {
                break;
            }
            self.read_ptr = stream.pos;
            if self.frame_counter != prev_frames {
                prev_frames = self.frame_counter;
                self.regs[reg::CP_RB_RPTR] = self.read_ptr;
                if self.rptr_writeback_phys != 0 {
                    let va = mem.physical_to_virtual(self.rptr_writeback_phys);
                    mem.write_be_u32(va, self.read_ptr);
                }
            }
        }
        self.finish_memexports(mem);
        self.regs[reg::CP_RB_RPTR] = self.read_ptr;
        if self.rptr_writeback_phys != 0 {
            let va = mem.physical_to_virtual(self.rptr_writeback_phys);
            mem.write_be_u32(va, self.read_ptr);
        }
    }

    /// Executes an arbitrary linear PM4 dword buffer (e.g., from `PM4_INDIRECT_BUFFER` or tests).
    pub fn execute_slice(&mut self, words: &[u32], mem: &GuestMemory) {
        let mut stream = SliceStream { words, pos: 0 };
        while stream.remaining() > 0 {
            self.execute_one_packet(&mut stream, mem, 0);
        }
        self.finish_memexports(mem);
    }

    /// Takes all queued high-level `GpuCommand`s produced since the last drain.
    pub fn take_commands(&mut self) -> Vec<GpuCommand> {
        std::mem::take(&mut self.pending_commands)
    }

    #[inline]
    fn write_reg(&mut self, idx: usize, val: u32) {
        if let Some(slot) = self.regs.get_mut(idx)
            && *slot != val
        {
            *slot = val;
            if (reg::SHADER_CONSTANT_ALU_BASE..reg::SHADER_CONSTANT_FETCH_BASE).contains(&idx) {
                self.alu_consts_gen = self.alu_consts_gen.wrapping_add(1);
            }
        }
    }

    /// Executes one packet; `false` means it is a wait that is not met yet and must be retried.
    fn execute_one_packet(
        &mut self,
        stream: &mut dyn DwordStream,
        mem: &GuestMemory,
        depth: u32,
    ) -> bool {
        let Some(pkt) = stream.next_u32() else {
            return true;
        };
        if pkt == 0 || pkt == 0x0BAD_F00D {
            return true;
        }
        self.packets_processed += 1;
        let pkt_type = pkt >> 30;
        match pkt_type {
            0 => {
                // Type 0: register write
                let base = (pkt & 0x7FFF) as usize;
                let one_reg = ((pkt >> 15) & 1) != 0;
                let count = (((pkt >> 16) & 0x3FFF) + 1) as usize;
                for i in 0..count {
                    let Some(val) = stream.next_u32() else {
                        break;
                    };
                    let dst = if one_reg { base } else { base + i };
                    self.write_reg(dst, val);
                    // Scratch registers enabled in SCRATCH_UMSK are mirrored to memory (Xenia):
                    // D3D callbacks wait on that copy before raising their interrupt.
                    if let Some(addr) = self.scratch_addr(dst.wrapping_sub(reg::SCRATCH_REG0)) {
                        self.finish_memexports(mem);
                        write_scratch(mem, addr, val);
                    }
                }
            }
            1 => {
                // Type 1: dual register write
                let r1 = (pkt & 0x7FF) as usize;
                let r2 = ((pkt >> 11) & 0x7FF) as usize;
                if let Some(v1) = stream.next_u32() {
                    self.write_reg(r1, v1);
                }
                if let Some(v2) = stream.next_u32() {
                    self.write_reg(r2, v2);
                }
            }
            2 => {
                // Type 2: NOP
            }
            3 => {
                // Type 3: command packet
                let predicate = (pkt & 1) != 0;
                let opcode = ((pkt >> 8) & 0x7F) as u8;
                let count = (((pkt >> 16) & 0x3FFF) + 1) as usize;
                let slot = (depth as usize).min(self.payload_scratch.len() - 1);
                let mut payload = std::mem::take(&mut self.payload_scratch[slot]);
                payload.clear();
                payload.reserve(count.min(65_536).saturating_sub(payload.capacity()));
                for _ in 0..count {
                    let Some(w) = stream.next_u32() else {
                        break;
                    };
                    payload.push(w);
                }
                let ok = if predicate
                    && (self.bin_select & self.bin_mask) == 0
                    && opcode != pm4_op::XE_SWAP
                {
                    true
                } else {
                    self.execute_type3(opcode, &payload, mem, depth)
                };
                self.payload_scratch[slot] = payload;
                return ok;
            }
            _ => {}
        }
        true
    }

    /// Memory exports run several at once: those that wait have to be done now.
    fn finish_memexports(&mut self, mem: &GuestMemory) {
        if let Some(r) = self.renderer.as_mut() {
            r.finish_memexports(mem);
        }
    }

    /// The commands read `len` bytes at `phys`, which a memory export may still have to write.
    fn before_reading(&mut self, mem: &GuestMemory, phys: u32, len: usize) {
        if let Some(r) = self.renderer.as_mut() {
            r.before_reading(mem, phys, len);
        }
    }

    /// The game has handed over commands, or run while these waited for it.
    fn game_may_have_written(&mut self) {
        if let Some(r) = self.renderer.as_mut() {
            r.look_again();
        }
    }

    /// Reads a register, or with `wait_info & 0x10` guest memory at `addr` (endian in bits 0-1).
    fn poll_value(&self, wait_info: u32, addr: u32, mem: &GuestMemory) -> u32 {
        if wait_info & 0x10 != 0 {
            read_gpu_mem(mem, addr)
        } else {
            self.regs.get(addr as usize).copied().unwrap_or(0)
        }
    }

    fn execute_type3(
        &mut self,
        opcode: u8,
        payload: &[u32],
        mem: &GuestMemory,
        depth: u32,
    ) -> bool {
        // These read or write guest memory, or tell the game how far the commands are.
        if matches!(
            opcode,
            pm4_op::INTERRUPT
                | pm4_op::COND_WRITE
                | pm4_op::MEM_WRITE
                | pm4_op::REG_TO_MEM
                | pm4_op::EVENT_WRITE_SHD
                | pm4_op::EVENT_WRITE_EXT
                | pm4_op::XE_SWAP
        ) || opcode == pm4_op::WAIT_REG_MEM && payload.first().is_some_and(|i| i & 0x10 != 0)
        {
            self.finish_memexports(mem);
        }
        match opcode {
            pm4_op::NOP
            | pm4_op::ME_INIT
            | pm4_op::VIZ_QUERY
            | pm4_op::INVALIDATE_STATE
            | pm4_op::WAIT_FOR_IDLE
            | pm4_op::WAIT_IB_PFD_COMPLETE
            | pm4_op::CONTEXT_UPDATE
            | pm4_op::EVENT_WRITE
            | pm4_op::EVENT_WRITE_ZPD => {}
            pm4_op::INTERRUPT if !payload.is_empty() => {
                let mask = payload[0];
                let mut scratch: Vec<(u32, u32)> = (0..8)
                    .filter_map(|n| Some((self.scratch_addr(n)?, self.regs[reg::SCRATCH_REG0 + n])))
                    .collect();
                for cpu in (0..6).filter(|cpu| mask & (1 << cpu) != 0) {
                    // Only the first restores them: each handler clears its own bit in the copy.
                    let scratch = std::mem::take(&mut scratch);
                    let irq = CpInterrupt { cpu, scratch };
                    match &self.on_interrupt {
                        Some(run) => run(irq),
                        None => self.pending_interrupts.push(irq),
                    }
                }
                self.game_may_have_written();
            }
            pm4_op::WAIT_REG_MEM if payload.len() >= 5 => {
                let (info, addr, reference, mask) =
                    (payload[0], payload[1], payload[2], payload[3]);
                let value = self.poll_value(info, addr, mem);
                if info & 0x10 != 0 {
                    // The game writes this value once what comes next is ready to be drawn.
                    self.game_may_have_written();
                }
                if !compare(value & mask, reference, info) {
                    // shortcut: a wait inside an indirect buffer is not resumable here, so it
                    // runs past; resume IBs mid-way if a game turns out to wait inside one.
                    return depth > 0;
                }
            }
            pm4_op::COND_WRITE if payload.len() >= 6 => {
                let (info, addr, reference, mask) =
                    (payload[0], payload[1], payload[2], payload[3]);
                let (dest, data) = (payload[4], payload[5]);
                if compare(self.poll_value(info, addr, mem) & mask, reference, info) {
                    if info & 0x100 != 0 {
                        write_gpu_mem(mem, dest, data);
                    } else {
                        self.write_reg(dest as usize, data);
                    }
                }
            }
            pm4_op::REG_RMW if payload.len() >= 3 => {
                let info = payload[0];
                let dest = (info & 0x1FFF) as usize;
                let and_val = if (info & 0x8000_0000) != 0 {
                    self.regs.get(payload[1] as usize).copied().unwrap_or(0)
                } else {
                    payload[1]
                };
                let or_val = if (info & 0x4000_0000) != 0 {
                    self.regs.get(payload[2] as usize).copied().unwrap_or(0)
                } else {
                    payload[2]
                };
                let cur = self.regs.get(dest).copied().unwrap_or(0);
                self.write_reg(dest, (cur & and_val) | or_val);
            }
            pm4_op::SET_CONSTANT if !payload.is_empty() => {
                if let Some(base) = constant_base(payload[0]) {
                    *self
                        .constant_packets
                        .entry([opcode.into(), base as u32])
                        .or_default() += 1;
                    for (i, &val) in payload[1..].iter().enumerate() {
                        self.write_reg(base + i, val);
                    }
                }
            }
            // These two take a plain register index, like Xenia.
            pm4_op::SET_CONSTANT2 | pm4_op::SET_SHADER_CONSTANTS if !payload.is_empty() => {
                let base = (payload[0] & 0xFFFF) as usize;
                *self
                    .constant_packets
                    .entry([opcode.into(), base as u32])
                    .or_default() += 1;
                for (i, &val) in payload[1..].iter().enumerate() {
                    self.write_reg(base + i, val);
                }
            }
            pm4_op::LOAD_ALU_CONSTANT if payload.len() >= 3 => {
                let addr_phys = payload[0] & 0x1FFF_FFFF;
                let size_dwords = (payload[2] & 0xFFF) as usize;
                self.before_reading(mem, addr_phys, size_dwords * 4);
                let va = mem.physical_to_virtual(addr_phys);
                if let Some(base) = constant_base(payload[1]) {
                    *self
                        .constant_packets
                        .entry([opcode.into(), base as u32])
                        .or_default() += 1;
                    for i in 0..size_dwords {
                        let v = mem.read_be_u32(va.wrapping_add((i as u32) * 4));
                        self.write_reg(base + i, v);
                    }
                }
            }
            pm4_op::IM_LOAD if payload.len() >= 2 => {
                let stage = if (payload[0] & 3) == 0 {
                    ShaderStage::Vertex
                } else {
                    ShaderStage::Pixel
                };
                let phys = payload[0] & 0x1FFF_FFFC;
                let size_dwords = (payload[1] & 0xFFFF) as usize;
                self.before_reading(mem, phys, size_dwords * 4);
                let va = mem.physical_to_virtual(phys);
                let mut dwords = Vec::with_capacity(size_dwords);
                for i in 0..size_dwords {
                    dwords.push(mem.read_be_u32(va.wrapping_add((i as u32) * 4)));
                }
                self.set_shader(stage, &dwords);
                self.pending_commands
                    .push(GpuCommand::LoadShader { stage, dwords });
            }
            pm4_op::IM_LOAD_IMMEDIATE if payload.len() >= 2 => {
                let stage = if (payload[0] & 3) == 0 {
                    ShaderStage::Vertex
                } else {
                    ShaderStage::Pixel
                };
                let size_dwords = (payload[1] & 0xFFFF) as usize;
                let dwords = payload[2..payload.len().min(2 + size_dwords)].to_vec();
                self.set_shader(stage, &dwords);
                self.pending_commands
                    .push(GpuCommand::LoadShader { stage, dwords });
            }
            pm4_op::DRAW_INDX if payload.len() >= 2 => {
                self.draws_processed += 1;
                self.record_target_stats(mem);
                let init = payload[1];
                let prim_type = (init & 0x3F) as u8;
                let source_select = ((init >> 6) & 3) as u8;
                let index_is_u32 = ((init >> 11) & 1) != 0;
                let num_indices = init >> 16;
                let index_phys_addr = if source_select == 0 && payload.len() >= 3 {
                    payload[2] & 0x1FFF_FFFF
                } else {
                    0
                };
                let is_resolve_copy = (self.regs[reg::RB_MODECONTROL] & 0x7) == 6;
                self.pending_commands.push(GpuCommand::Draw {
                    prim_type,
                    source_select,
                    index_is_u32,
                    num_indices,
                    index_phys_addr,
                    is_resolve_copy,
                });
                let index = match source_select {
                    0 => Some(crate::xenos::IndexSource::Dma {
                        phys: index_phys_addr,
                        wide: index_is_u32,
                        endian: payload.get(3).map_or(0, |s| s >> 30),
                    }),
                    1 => Some(crate::xenos::IndexSource::Immediate(
                        unpack_immediate_indices(
                            payload.get(2..).unwrap_or(&[]),
                            num_indices as usize,
                            index_is_u32,
                        ),
                    )),
                    2 => Some(crate::xenos::IndexSource::Auto),
                    _ => None,
                };
                if let Some(index) = index {
                    let call = crate::xenos::DrawCall {
                        prim: init & 0x3F,
                        count: num_indices,
                        index,
                    };
                    self.render(mem, call);
                }
            }
            pm4_op::DRAW_INDX_2 if !payload.is_empty() => {
                self.draws_processed += 1;
                self.record_target_stats(mem);
                let init = payload[0];
                let prim_type = (init & 0x3F) as u8;
                let source_select = ((init >> 6) & 3) as u8;
                let index_is_u32 = ((init >> 11) & 1) != 0;
                let num_indices = init >> 16;
                let is_resolve_copy = (self.regs[reg::RB_MODECONTROL] & 0x7) == 6;
                self.pending_commands.push(GpuCommand::Draw {
                    prim_type,
                    source_select,
                    index_is_u32,
                    num_indices,
                    index_phys_addr: 0,
                    is_resolve_copy,
                });
                let index = match source_select {
                    1 => Some(crate::xenos::IndexSource::Immediate(
                        unpack_immediate_indices(
                            payload.get(1..).unwrap_or(&[]),
                            num_indices as usize,
                            index_is_u32,
                        ),
                    )),
                    2 => Some(crate::xenos::IndexSource::Auto),
                    _ => None,
                };
                if let Some(index) = index {
                    self.render(
                        mem,
                        crate::xenos::DrawCall {
                            prim: init & 0x3F,
                            count: num_indices,
                            index,
                        },
                    );
                }
            }
            pm4_op::INDIRECT_BUFFER | pm4_op::INDIRECT_BUFFER_PFD
                if payload.len() >= 2 && depth < 4 =>
            {
                let phys = payload[0] & 0x1FFF_FFFF;
                let len_dwords = (payload[1] & 0xF_FFFF) as usize;
                self.before_reading(mem, phys, len_dwords * 4);
                let va = mem.physical_to_virtual(phys);
                let mut ib = Vec::with_capacity(len_dwords);
                for i in 0..len_dwords {
                    ib.push(mem.read_be_u32(va.wrapping_add((i as u32) * 4)));
                }
                let mut sub = SliceStream { words: &ib, pos: 0 };
                while sub.remaining() > 0 {
                    self.execute_one_packet(&mut sub, mem, depth + 1);
                }
            }
            pm4_op::SET_BIN_MASK if payload.len() >= 2 => {
                self.bin_mask = (u64::from(payload[0]) << 32) | u64::from(payload[1]);
            }
            pm4_op::SET_BIN_SELECT if payload.len() >= 2 => {
                self.bin_select = (u64::from(payload[0]) << 32) | u64::from(payload[1]);
            }
            pm4_op::MEM_WRITE if payload.len() >= 2 => {
                let addr = payload[0];
                for (i, &w) in payload[1..].iter().enumerate() {
                    write_gpu_mem(mem, addr.wrapping_add((i as u32) * 4), w);
                }
            }
            pm4_op::REG_TO_MEM if payload.len() >= 2 => {
                let val = self.regs.get(payload[0] as usize).copied().unwrap_or(0);
                write_gpu_mem(mem, payload[1], val);
            }
            pm4_op::EVENT_WRITE_SHD if payload.len() >= 3 => {
                let val = if payload[0] & 0x8000_0000 != 0 {
                    self.vblank_counter
                } else {
                    payload[2]
                };
                if payload[1] & !3 != 0 {
                    write_gpu_mem(mem, payload[1], val);
                }
            }
            pm4_op::EVENT_WRITE_EXT if payload.len() >= 2 => {
                // Screen extents Xenia reports: x 0..1024, y 0..1024, z 0..1 (8192 >> 3), as BE u16.
                let phys = payload[1] & 0x1FFF_FFFC;
                if phys != 0 {
                    let va = mem.physical_to_virtual(phys);
                    for (i, v) in [0u16, 1024, 0, 1024, 0, 1].into_iter().enumerate() {
                        mem.write_be_u16(va + (i as u32) * 2, v);
                    }
                }
            }
            pm4_op::XE_SWAP if payload.len() >= 4 && payload[0] == SWAP_SIGNATURE => {
                self.frame_counter += 1;
                self.vblank_counter = self.vblank_counter.wrapping_add(1);
                let f = reg::SHADER_CONSTANT_FETCH_BASE;
                let fetch = std::array::from_fn(|i| self.regs[f + i]);
                if let Some(r) = self.renderer.as_mut() {
                    r.flush();
                    r.sync_frontbuffer(mem, &crate::texture::TextureFetch::decode(fetch));
                }
                let frontbuffer_phys = payload[1] & 0x1FFF_FFFF;
                self.pending_commands.push(GpuCommand::Swap {
                    fetch,
                    frontbuffer_phys,
                    width: payload[2],
                    height: payload[3],
                    frame_index: self.frame_counter,
                    frame: self
                        .renderer
                        .as_mut()
                        .and_then(|r| r.take_frame(frontbuffer_phys)),
                });
            }
            _ => {}
        }
        true
    }
}

/// Unpacks inline indices from a `DRAW_INDX` / `DRAW_INDX_2` packet with `source_select == 1`
/// (big-endian 16-bit pairs or 32-bit words).
fn unpack_immediate_indices(words: &[u32], count: usize, wide: bool) -> Vec<u32> {
    let mut out = Vec::with_capacity(count);
    if wide {
        out.extend(words.iter().copied().take(count));
    } else {
        for &w in words {
            if out.len() >= count {
                break;
            }
            out.push((w >> 16) & 0xFFFF);
            if out.len() >= count {
                break;
            }
            out.push(w & 0xFFFF);
        }
    }
    out
}

/// First register of a `SET_CONSTANT` / `LOAD_ALU_CONSTANT` range: index in bits 0-10, block
/// type in bits 16-23. Xenia skips unknown types.
fn constant_base(offset_type: u32) -> Option<usize> {
    let index = (offset_type & 0x7FF) as usize;
    let block = match (offset_type >> 16) & 0xFF {
        0 => reg::SHADER_CONSTANT_ALU_BASE,
        1 => reg::SHADER_CONSTANT_FETCH_BASE,
        2 => reg::SHADER_CONSTANT_BOOL_BASE,
        3 => reg::SHADER_CONSTANT_LOOP_BASE,
        4 => 0x2000,
        _ => return None,
    };
    Some(block + index)
}

/// Xenos `GpuSwap`: byte order selected by the low 2 bits of a GPU address.
fn gpu_swap(v: u32, endian: u32) -> u32 {
    match endian & 3 {
        1 => ((v & 0x00FF_00FF) << 8) | ((v >> 8) & 0x00FF_00FF),
        2 => v.swap_bytes(),
        3 => v.rotate_left(16),
        _ => v,
    }
}

/// Stores like Xenia's `xe::store(TranslatePhysical(addr & ~3), GpuSwap(v, addr & 3))`.
/// A `PM4_INTERRUPT` for one CPU, with the scratch-register copies as they were when it fired.
/// D3D callbacks put their function there and the real GPU waits for the handler before it moves
/// on; this one does not wait, so the copies are put back right before the handler runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpInterrupt {
    pub cpu: u32,
    /// `(physical address, value)` of each scratch copy.
    pub scratch: Vec<(u32, u32)>,
}

impl CpInterrupt {
    /// Writes the scratch copies back as they were when the interrupt fired.
    pub fn restore_scratch(&self, mem: &GuestMemory) {
        for &(addr, val) in &self.scratch {
            write_scratch(mem, addr, val);
        }
    }
}

fn write_scratch(mem: &GuestMemory, addr: u32, val: u32) {
    mem.write_be_u32(mem.physical_to_virtual(addr & 0x1FFF_FFFC), val);
}

fn write_gpu_mem(mem: &GuestMemory, addr: u32, v: u32) {
    let va = mem.physical_to_virtual(addr & 0x1FFF_FFFC);
    mem.write_be_u32(va, gpu_swap(v, addr).swap_bytes());
}

fn read_gpu_mem(mem: &GuestMemory, addr: u32) -> u32 {
    let va = mem.physical_to_virtual(addr & 0x1FFF_FFFC);
    gpu_swap(mem.read_be_u32(va).swap_bytes(), addr)
}

/// Xenia's `MatchValueAndRef`: function in `wait_info & 7` (never, <, <=, ==, !=, >=, >, always).
fn compare(value: u32, reference: u32, wait_info: u32) -> bool {
    match wait_info & 7 {
        0 => false,
        1 => value < reference,
        2 => value <= reference,
        3 => value == reference,
        4 => value != reference,
        5 => value >= reference,
        6 => value > reference,
        _ => true,
    }
}

/// Helper to build a PM4 Type-0 packet header.
#[inline]
pub const fn make_packet_type0(base_reg: u16, count: u16, one_reg: bool) -> u32 {
    (((count - 1) as u32) << 16) | ((one_reg as u32) << 15) | (base_reg as u32)
}

/// Helper to build a PM4 Type-2 NOP packet.
#[inline]
pub const fn make_packet_type2() -> u32 {
    0x8000_0000
}

/// Helper to build a PM4 Type-3 command packet header.
#[inline]
pub const fn make_packet_type3(opcode: u8, count: u16) -> u32 {
    (3u32 << 30) | (((count - 1) as u32) << 16) | ((opcode as u32) << 8)
}

trait DwordStream {
    fn next_u32(&mut self) -> Option<u32>;
}

struct RingStream<'a> {
    base_va: u32,
    mask: u32,
    pos: u32,
    end: u32,
    mem: &'a GuestMemory,
}

impl DwordStream for RingStream<'_> {
    fn next_u32(&mut self) -> Option<u32> {
        if self.pos == self.end {
            return None;
        }
        let va = self.base_va.wrapping_add((self.pos & self.mask) * 4);
        let v = self.mem.read_be_u32(va);
        self.pos = (self.pos + 1) & self.mask;
        Some(v)
    }
}

struct SliceStream<'a> {
    words: &'a [u32],
    pos: usize,
}

impl SliceStream<'_> {
    fn remaining(&self) -> usize {
        self.words.len().saturating_sub(self.pos)
    }
}

impl DwordStream for SliceStream<'_> {
    fn next_u32(&mut self) -> Option<u32> {
        let v = self.words.get(self.pos).copied()?;
        self.pos += 1;
        Some(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const K8IN32: u32 = 2;

    #[test]
    fn draw_packets_reach_the_renderer_with_the_loaded_shaders() {
        let Ok(renderer) = crate::xenos::XenosRenderer::new() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let mem = GuestMemory::new().expect("reserve guest memory");
        let mut cp = CommandProcessor::new();
        cp.renderer = Some(Box::new(renderer));
        // `exece` of one ALU `mov` to export `dest` from r0.
        let shader = |dest: u32| {
            [
                1 | 1 << 12,
                2 << 12,
                0,
                dest | 1 << 15 | 0xF << 16 | 50 << 26,
                0,
                2 << 24 | 3 << 30,
            ]
        };
        let dest = mem.alloc_physical(0x1_0000, 0x1000).expect("dest");
        for (r, v) in [
            (0x2000, 64),                // RB_SURFACE_INFO
            (0x2104, 0xF),               // RB_COLOR_MASK
            (0x2201, 1 | 1 << 16),       // RB_BLENDCONTROL0
            (0x2082, 64 | 64 << 16),     // PA_SC_WINDOW_SCISSOR_BR
            (0x200F, 8192 | 8192 << 16), // PA_SC_SCREEN_SCISSOR_BR
            (0x231A, 64 | 64 << 16),     // RB_COPY_DEST_PITCH
            (0x231B, 6 << 7),            // RB_COPY_DEST_INFO: k_8_8_8_8
            (0x2318, 1 << 20),           // RB_COPY_CONTROL: convert
            (0x2319, GuestMemory::virtual_to_physical(dest)),
        ] {
            cp.regs[r] = v;
        }
        let mut pkts = Vec::new();
        for (stage, dest) in [(0, 62), (1, 0)] {
            pkts.extend([make_packet_type3(pm4_op::IM_LOAD_IMMEDIATE, 8), stage, 6]);
            pkts.extend(shader(dest));
        }
        let draw = [
            make_packet_type3(pm4_op::DRAW_INDX, 2),
            0,
            4 | 2 << 6 | 3 << 16,
        ];
        pkts.extend([make_packet_type0(reg::RB_MODECONTROL as u16, 1, false), 4]);
        pkts.extend(draw);
        pkts.extend([make_packet_type0(reg::RB_MODECONTROL as u16, 1, false), 6]);
        pkts.extend(draw);
        cp.execute_slice(&pkts, &mem);
        let stats = &cp.renderer.as_ref().expect("renderer").stats;
        assert_eq!((stats.draws, stats.resolves), (1, 1), "{stats:?}");
    }

    #[test]
    fn xe_swap_carries_the_frontbuffer_fetch_constant() {
        let mem = GuestMemory::new().expect("reserve guest memory");
        let mut cp = CommandProcessor::new();
        let fetch = [
            0x8A00_0002,
            0x0123_4086,
            0x059F_E4FF,
            0x0000_0D10,
            0,
            0x0000_0200,
        ];
        let mut pkts = vec![make_packet_type0(
            reg::SHADER_CONSTANT_FETCH_BASE as u16,
            6,
            false,
        )];
        pkts.extend(fetch);
        pkts.extend([
            make_packet_type3(pm4_op::XE_SWAP, 4),
            SWAP_SIGNATURE,
            0x0123_4000,
            1280,
            720,
        ]);
        cp.execute_slice(&pkts, &mem);
        let cmds = cp.take_commands();
        assert!(
            matches!(cmds.last(), Some(GpuCommand::Swap { fetch: f, .. }) if *f == fetch),
            "{cmds:?}"
        );
    }

    #[test]
    fn constant_packets_write_the_register_file_like_xenia() {
        let mem = GuestMemory::new().expect("reserve guest memory");
        let src = mem.alloc_physical(0x1000, 0x1000).expect("constants");
        mem.write_be_u32(src, 0xAAAA_0001);
        let phys = GuestMemory::virtual_to_physical(src);
        let mut cp = CommandProcessor::new();
        let pkts = [
            // SET_CONSTANT, type 2 (bool), index 1.
            make_packet_type3(pm4_op::SET_CONSTANT, 2),
            2 << 16 | 1,
            0x1111_0001,
            // SET_CONSTANT2 and SET_SHADER_CONSTANTS take a register index.
            make_packet_type3(pm4_op::SET_CONSTANT2, 2),
            0x4801,
            0x2222_0001,
            make_packet_type3(pm4_op::SET_SHADER_CONSTANTS, 2),
            0x4908,
            0x3333_0001,
            // LOAD_ALU_CONSTANT, type 3 (loop), index 2, one dword from memory.
            make_packet_type3(pm4_op::LOAD_ALU_CONSTANT, 3),
            phys,
            3 << 16 | 2,
            1,
        ];
        cp.execute_slice(&pkts, &mem);
        let got = [
            cp.regs[0x4901],
            cp.regs[0x4801],
            cp.regs[0x4908],
            cp.regs[0x490A],
        ];
        assert_eq!(got, [0x1111_0001, 0x2222_0001, 0x3333_0001, 0xAAAA_0001]);
    }

    struct Rig {
        mem: GuestMemory,
        cp: CommandProcessor,
        ring_va: u32,
        wptr: u32,
    }

    impl Rig {
        fn new() -> Self {
            let mem = GuestMemory::new().expect("reserve guest memory");
            let ring_va = mem.alloc_physical(0x1_0000, 0x1000).expect("ring");
            let mut cp = CommandProcessor::new();
            cp.initialize_ring_buffer(GuestMemory::virtual_to_physical(ring_va), 10);
            Self {
                mem,
                cp,
                ring_va,
                wptr: 0,
            }
        }

        /// A fresh zeroed dword: (virtual, physical).
        fn dword(&self) -> (u32, u32) {
            let va = self.mem.alloc_physical(0x1000, 0x1000).expect("dword");
            (va, GuestMemory::virtual_to_physical(va))
        }

        fn submit(&mut self, words: &[u32]) {
            for &w in words {
                self.mem.write_be_u32(self.ring_va + self.wptr * 4, w);
                self.wptr += 1;
            }
            let wptr_reg = 0x7FC8_0000 + (reg::CP_RB_WPTR as u32) * 4;
            self.cp.mmio_write32(wptr_reg, self.wptr, &self.mem);
        }
    }

    #[test]
    fn enabled_scratch_registers_are_mirrored_to_memory() {
        let mut r = Rig::new();
        let (va, phys) = r.dword();
        r.submit(&[
            make_packet_type0(reg::SCRATCH_UMSK as u16, 2, false),
            0b10, // only SCRATCH_REG1
            phys - 4,
            make_packet_type0(reg::SCRATCH_REG0 as u16, 2, false),
            0x1111,
            0x2222,
        ]);
        assert_eq!(r.mem.read_be_u32(va - 4), 0, "SCRATCH_REG0 is masked off");
        assert_eq!(r.mem.read_be_u32(va), 0x2222);
    }

    #[test]
    fn interrupt_queues_each_cpu_in_the_mask() {
        let mut r = Rig::new();
        r.submit(&[make_packet_type3(pm4_op::INTERRUPT, 1), 0b10_0100]);
        let cpus: Vec<u32> = r.cp.take_interrupts().iter().map(|i| i.cpu).collect();
        assert_eq!(cpus, vec![2, 5]);
        assert!(r.cp.take_interrupts().is_empty());
    }

    #[test]
    fn an_interrupt_restores_the_scratch_copies_it_fired_with() {
        let mut r = Rig::new();
        let (va, phys) = r.dword();
        // A D3D callback: function in SCRATCH_REG1, interrupt, then the function is cleared.
        r.submit(&[
            make_packet_type0(reg::SCRATCH_UMSK as u16, 2, false),
            0b10,
            phys - 4,
            make_packet_type0(reg::SCRATCH_REG0 as u16 + 1, 1, false),
            0x828F_2E10,
            make_packet_type3(pm4_op::INTERRUPT, 1),
            0b1,
            make_packet_type0(reg::SCRATCH_REG0 as u16 + 1, 1, false),
            0x0BAD_F00D,
        ]);
        assert_eq!(r.mem.read_be_u32(va), 0x0BAD_F00D);
        let irqs = r.cp.take_interrupts();
        irqs[0].restore_scratch(&r.mem);
        assert_eq!(r.mem.read_be_u32(va), 0x828F_2E10);
    }

    #[test]
    fn mem_write_honours_the_endian_mode() {
        let mut r = Rig::new();
        let (be_va, be_phys) = r.dword();
        let (le_va, le_phys) = r.dword();
        let op = make_packet_type3(pm4_op::MEM_WRITE, 2);
        r.submit(&[op, be_phys | K8IN32, 0x1122_3344, op, le_phys, 0x1122_3344]);
        assert_eq!(r.mem.read_be_u32(be_va), 0x1122_3344);
        assert_eq!(r.mem.read_be_u32(le_va), 0x4433_2211);
    }

    #[test]
    fn cond_write_writes_only_when_the_compare_matches() {
        let mut r = Rig::new();
        let (poll_va, poll) = r.dword();
        let (hit_va, hit) = r.dword();
        let (miss_va, miss) = r.dword();
        r.mem.write_be_u32(poll_va, 7);
        let op = make_packet_type3(pm4_op::COND_WRITE, 6);
        // wait_info: memory poll (0x10), memory write (0x100), function 3 = equal.
        let info = 0x110 | 3;
        r.submit(&[op, info, poll | K8IN32, 7, !0, hit | K8IN32, 0xABCD]);
        r.submit(&[op, info, poll | K8IN32, 8, !0, miss | K8IN32, 0xABCD]);
        assert_eq!(r.mem.read_be_u32(hit_va), 0xABCD);
        assert_eq!(r.mem.read_be_u32(miss_va), 0);
    }

    #[test]
    fn event_write_shd_writes_the_vblank_counter() {
        let mut r = Rig::new();
        let (va, phys) = r.dword();
        r.cp.vblank();
        r.cp.vblank();
        let op = make_packet_type3(pm4_op::EVENT_WRITE_SHD, 3);
        r.submit(&[op, 0x8000_0000, phys | K8IN32, 99]);
        assert_eq!(r.mem.read_be_u32(va), 2);
    }

    #[test]
    fn wait_reg_mem_stalls_the_ring_until_memory_matches() {
        let mut r = Rig::new();
        let (poll_va, poll) = r.dword();
        let (mark_va, mark) = r.dword();
        let wait = make_packet_type3(pm4_op::WAIT_REG_MEM, 5);
        let write = make_packet_type3(pm4_op::MEM_WRITE, 2);
        // wait_info: memory poll (0x10), function 3 = equal; wait 0x100 = sleep between polls.
        r.submit(&[
            wait,
            0x13,
            poll | K8IN32,
            1,
            !0,
            0x100,
            write,
            mark | K8IN32,
            5,
        ]);
        assert_eq!(r.mem.read_be_u32(mark_va), 0, "ran past an unmet wait");
        assert_eq!(r.cp.read_ptr, 0);

        r.mem.write_be_u32(poll_va, 1);
        r.cp.drain_ring_buffer(&r.mem);
        assert_eq!(r.mem.read_be_u32(mark_va), 5);
        assert_eq!(r.cp.read_ptr, r.wptr);
    }
}

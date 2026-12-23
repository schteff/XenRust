//! Native Xbox 360 Xenos GPU on `wgpu` for XenRust (Steps 6.1–6.4, ADR-011).

#[cfg(test)]
mod alone;
pub mod edram;
pub mod pipelines;
pub mod pm4;
pub mod renderer;
mod sender;
pub mod shader;
pub mod texture;
pub mod translate;
pub mod ucode;
pub mod xenos;

pub use edram::{EDRAM_TILE_BYTES, EDRAM_TILE_COUNT, EDRAM_TOTAL_BYTES, Edram};
pub use pm4::{
    CommandProcessor, GpuCommand, REGISTER_FILE_SIZE, SWAP_SIGNATURE, ShaderStage,
    make_packet_type0, make_packet_type2, make_packet_type3, pm4_op, reg,
};
pub use renderer::{
    GpuAdapterInfo, GpuBackendKind, GpuDeviceKind, GpuError, PRESENT_WGSL, SurfacePresenter,
    WgpuBackend, enumerate_adapters,
};
pub use shader::{
    AluInstruction, CfInstruction, FetchInstruction, TranslatedShader, decode_alu, decode_cf,
    decode_fetch, translate_xenos_to_wgsl,
};

#[cfg(test)]
mod tests {
    use super::*;
    use xenrust_cpu::GuestMemory;

    #[test]
    fn pm4_ring_buffer_processes_reg_writes_draws_and_swap() {
        let mem = GuestMemory::new().expect("reserve guest memory");
        let rb_va = mem.alloc_physical(0x1_0000, 0x1000).expect("alloc ring");
        let rb_phys = GuestMemory::virtual_to_physical(rb_va);
        let wb_va = mem.alloc_physical(0x1000, 0x1000).expect("alloc writeback");
        let wb_phys = GuestMemory::virtual_to_physical(wb_va);

        let mut cp = CommandProcessor::new();
        cp.initialize_ring_buffer(rb_phys, 10); // 2048 dwords
        cp.enable_rptr_writeback(wb_phys, 2);

        // Write packets into guest ring buffer:
        // 1. Type-0 write to RB_MODECONTROL = 4 (ColorDepth)
        // 2. Type-3 DRAW_INDX_2 (3 vertices, AutoIndex)
        // 3. Type-3 XE_SWAP (1280x720)
        let pkts: [u32; 9] = [
            make_packet_type0(reg::RB_MODECONTROL as u16, 1, false),
            4,
            make_packet_type3(pm4_op::DRAW_INDX_2, 1),
            (3 << 16) | (2 << 6) | 4, // 3 indices, kAutoIndex, triangle list
            make_packet_type3(pm4_op::XE_SWAP, 4),
            SWAP_SIGNATURE,
            0x0100_0000,
            1280,
            720,
        ];
        for (i, &w) in pkts.iter().enumerate() {
            mem.write_be_u32(rb_va + (i as u32) * 4, w);
        }

        // Guest triggers CP by writing CP_RB_WPTR MMIO register
        cp.mmio_write32(
            0x7FC8_0000 + (reg::CP_RB_WPTR as u32) * 4,
            pkts.len() as u32,
            &mem,
        );

        assert_eq!(cp.regs[reg::RB_MODECONTROL], 4);
        assert_eq!(mem.read_be_u32(wb_va), pkts.len() as u32);
        let cmds = cp.take_commands();
        assert_eq!(cmds.len(), 2);
        assert!(matches!(cmds[0], GpuCommand::Draw { num_indices: 3, .. }));
        assert!(matches!(
            cmds[1],
            GpuCommand::Swap {
                width: 1280,
                height: 720,
                frame_index: 1,
                ..
            }
        ));
    }

    #[test]
    fn xenos_shader_translates_to_valid_wgsl_and_renders_on_wgpu() {
        // Minimal Xenos VS microcode: 1 CF triple (EXEC_END addr=1, count=1, ALU) + 1 ALU triple
        // (ADDv oPos = r0 + c0, export=1, vector_dest=62, mask=0xF)
        let cf0_dw0: u32 = 1 | (1 << 12); // addr=1, count=1, seq=0 (ALU)
        let cf0_dw1: u16 = 2 << 12; // kExecEnd
        let triple0 = [cf0_dw0, u32::from(cf0_dw1), 0];

        let alu_dw0: u32 = 62 | (1 << 15) | (0xF << 16); // dest=oPos(62), export=1, mask=xyzw
        let alu_dw1: u32 = 0; // identity component-relative swizzles
        let alu_dw2: u32 = 1 << 31; // src1=r0 (sel=1), src2=c0 (sel=0), opc=0 (ADDv)
        let triple1 = [alu_dw0, alu_dw1, alu_dw2];

        let vs_dwords = [
            triple0[0], triple0[1], triple0[2], triple1[0], triple1[1], triple1[2],
        ];
        let vs = translate_xenos_to_wgsl(ShaderStage::Vertex, &vs_dwords);
        assert_eq!(vs.alu_count, 1);
        assert!(vs.wgsl.contains("oPos ="));

        // Minimal Xenos PS microcode: export oC0 = r0 + c0
        let ps_alu_dw0: u32 = (1 << 15) | (0xF << 16); // dest=oC0(0), export=1, mask=xyzw
        let ps_dwords = [
            triple0[0], triple0[1], triple0[2], ps_alu_dw0, alu_dw1, alu_dw2,
        ];
        let fs = translate_xenos_to_wgsl(ShaderStage::Pixel, &ps_dwords);
        assert_eq!(fs.alu_count, 1);
        assert!(fs.wgsl.contains("oC0 ="));

        // Validate both generated WGSL shaders + presenter WGSL on the live wgpu device!
        let _alone = crate::alone::Alone::new();
        if let Ok(gpu) = WgpuBackend::new_headless() {
            let _present_mod = gpu
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("test_present_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(PRESENT_WGSL.into()),
                });
            let pixels = gpu.render_test_frame(&vs, &fs, 64, 64);
            assert_eq!(pixels.len(), 64 * 64 * 4);
            // Clear color (0.1, 0.2, 0.4, 1.0) -> ~(26, 51, 102, 255)
            assert!(pixels[0] >= 20 && pixels[0] <= 32);
            assert!(pixels[2] >= 95 && pixels[2] <= 110);
            assert_eq!(pixels[3], 255);
            eprintln!(
                "wgpu validated Xenos WGSL shaders on adapter: {}",
                gpu.adapter_name
            );
        }
    }
}

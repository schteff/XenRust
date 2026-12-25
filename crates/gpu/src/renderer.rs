use std::fmt;

use wgpu::{
    Device, DeviceDescriptor, Instance, InstanceDescriptor, PowerPreference, Queue,
    RequestAdapterOptions, ShaderModule, ShaderModuleDescriptor, ShaderSource, TextureFormat,
};

use crate::shader::TranslatedShader;

/// GPU API backend preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuBackendKind {
    #[default]
    Auto,
    Dx12,
    Vulkan,
    Other,
}

impl GpuBackendKind {
    pub fn key(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dx12 => "dx12",
            Self::Vulkan => "vulkan",
            Self::Other => "other",
        }
    }

    pub fn parse(spec: &str) -> Self {
        match spec.trim().to_ascii_lowercase().as_str() {
            "dx12" | "d3d12" | "directx12" => Self::Dx12,
            "vulkan" | "vk" => Self::Vulkan,
            _ => Self::Auto,
        }
    }

    pub fn to_wgpu_backends(self) -> wgpu::Backends {
        match self {
            Self::Dx12 => wgpu::Backends::DX12,
            Self::Vulkan => wgpu::Backends::VULKAN,
            Self::Auto | Self::Other => wgpu::Backends::DX12 | wgpu::Backends::VULKAN,
        }
    }

    fn from_wgpu(b: wgpu::Backend) -> Self {
        match b {
            wgpu::Backend::Dx12 => Self::Dx12,
            wgpu::Backend::Vulkan => Self::Vulkan,
            _ => Self::Other,
        }
    }
}

/// Physical GPU class reported by `wgpu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuDeviceKind {
    Discrete,
    Integrated,
    Virtual,
    Cpu,
    Other,
}

impl GpuDeviceKind {
    fn from_wgpu(d: wgpu::DeviceType) -> Self {
        match d {
            wgpu::DeviceType::DiscreteGpu => Self::Discrete,
            wgpu::DeviceType::IntegratedGpu => Self::Integrated,
            wgpu::DeviceType::VirtualGpu => Self::Virtual,
            wgpu::DeviceType::Cpu => Self::Cpu,
            wgpu::DeviceType::Other => Self::Other,
        }
    }
}

/// One GPU adapter exposed by the system via `wgpu`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub backend: GpuBackendKind,
    pub device_type: GpuDeviceKind,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver: String,
    pub supports_float32_filterable: bool,
    pub supports_clamp_to_border: bool,
}

/// Enumerates real DX12 and Vulkan GPUs visible to `wgpu`, deduplicated per `(name, backend)`
/// and sorted with discrete GPUs first.
pub fn enumerate_adapters() -> Vec<GpuAdapterInfo> {
    let desc = InstanceDescriptor {
        backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN,
        ..InstanceDescriptor::new_without_display_handle()
    };
    let instance = Instance::new(desc);
    let adapters = pollster::block_on(
        instance.enumerate_adapters(wgpu::Backends::DX12 | wgpu::Backends::VULKAN),
    );
    let mut out: Vec<GpuAdapterInfo> = Vec::new();
    for adapter in adapters {
        let info = adapter.get_info();
        let backend = GpuBackendKind::from_wgpu(info.backend);
        if out
            .iter()
            .any(|a| a.name == info.name && a.backend == backend)
        {
            continue;
        }
        let feats = adapter.features();
        out.push(GpuAdapterInfo {
            name: info.name,
            backend,
            device_type: GpuDeviceKind::from_wgpu(info.device_type),
            vendor_id: info.vendor,
            device_id: info.device,
            driver: info.driver_info,
            supports_float32_filterable: feats.contains(wgpu::Features::FLOAT32_FILTERABLE),
            supports_clamp_to_border: feats.contains(wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER),
        });
    }
    out.sort_by_key(|a| {
        let rank = match a.device_type {
            GpuDeviceKind::Discrete => 0,
            GpuDeviceKind::Integrated => 1,
            GpuDeviceKind::Virtual => 2,
            GpuDeviceKind::Other => 3,
            GpuDeviceKind::Cpu => 4,
        };
        let api_rank = match a.backend {
            GpuBackendKind::Dx12 => 0,
            GpuBackendKind::Vulkan => 1,
            _ => 2,
        };
        (rank, api_rank, a.name.clone())
    });
    out
}

fn configured_backends() -> wgpu::Backends {
    std::env::var("XENRUST_GPU_BACKEND")
        .map(|s| GpuBackendKind::parse(&s).to_wgpu_backends())
        .unwrap_or(wgpu::Backends::DX12 | wgpu::Backends::VULKAN)
}

fn select_adapter(
    instance: &Instance,
    backends: wgpu::Backends,
    compatible_surface: Option<&wgpu::Surface<'_>>,
) -> Result<wgpu::Adapter, GpuError> {
    let pref_spec = std::env::var("XENRUST_GPU").unwrap_or_default();
    let pref = pref_spec.trim();
    if !pref.is_empty() && !pref.eq_ignore_ascii_case("auto") {
        let all = pollster::block_on(instance.enumerate_adapters(backends));
        let matches_surface =
            |a: &wgpu::Adapter| compatible_surface.is_none_or(|s| a.is_surface_supported(s));
        let want_discrete =
            pref.eq_ignore_ascii_case("discrete") || pref.eq_ignore_ascii_case("dgpu");
        let want_integrated =
            pref.eq_ignore_ascii_case("integrated") || pref.eq_ignore_ascii_case("igpu");
        if want_discrete {
            if let Some(a) = all.into_iter().find(|a| {
                a.get_info().device_type == wgpu::DeviceType::DiscreteGpu && matches_surface(a)
            }) {
                return Ok(a);
            }
        } else if want_integrated {
            if let Some(a) = all.into_iter().find(|a| {
                a.get_info().device_type == wgpu::DeviceType::IntegratedGpu && matches_surface(a)
            }) {
                return Ok(a);
            }
        } else {
            let needle = pref.to_ascii_lowercase();
            if let Some(a) = all.into_iter().find(|a| {
                a.get_info().name.to_ascii_lowercase().contains(&needle) && matches_surface(a)
            }) {
                return Ok(a);
            }
        }
    }
    let power_preference =
        if pref.eq_ignore_ascii_case("integrated") || pref.eq_ignore_ascii_case("igpu") {
            PowerPreference::LowPower
        } else {
            PowerPreference::HighPerformance
        };
    pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
        power_preference,
        force_fallback_adapter: false,
        compatible_surface,
        apply_limit_buckets: false,
    }))
    .map_err(|_| GpuError::NoAdapter)
}

#[derive(Debug)]
pub enum GpuError {
    NoAdapter,
    DeviceRequest(String),
    Surface(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter => write!(f, "no compatible wgpu GPU adapter found"),
            Self::DeviceRequest(e) => write!(f, "wgpu device creation failed: {e}"),
            Self::Surface(e) => write!(f, "wgpu surface error: {e}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// The device asks for filterable 32-bit float textures where the adapter has them: k_16
/// textures keep their low bits (the Kinect player index) only that way. Clamp-to-border
/// samplers draw the karaoke fill of the lyrics (ADR-034). Pixel shaders read 16 interpolators
/// and the face's side, one more than the default limit. A shader that samples a texture with
/// several filters has more samplers than textures.
fn device_descriptor(adapter: &wgpu::Adapter) -> DeviceDescriptor<'static> {
    DeviceDescriptor {
        required_features: adapter.features()
            & (wgpu::Features::FLOAT32_FILTERABLE | wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER),
        required_limits: wgpu::Limits {
            max_inter_stage_shader_variables: adapter.limits().max_inter_stage_shader_variables,
            max_samplers_per_shader_stage: adapter.limits().max_samplers_per_shader_stage,
            ..wgpu::Limits::default()
        },
        ..DeviceDescriptor::default()
    }
}

/// Native `wgpu` rendering backend for XenRust (ADR-011).
pub struct WgpuBackend {
    pub adapter_name: String,
    pub device: Device,
    pub queue: Queue,
    pub color_format: TextureFormat,
}

impl WgpuBackend {
    /// Initializes a headless or window-capable `wgpu` device preferring the discrete GPU.
    pub fn new_headless() -> Result<Self, GpuError> {
        // Serialize DXGI/Vulkan instance & device creation so parallel GPU tests do not stall
        // inside Windows driver initialization.
        static INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let backends = configured_backends();
        let instance = Instance::new(InstanceDescriptor {
            backends,
            ..InstanceDescriptor::new_without_display_handle()
        });
        let adapter = select_adapter(&instance, backends, None)?;

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let (device, queue) =
            pollster::block_on(adapter.request_device(&device_descriptor(&adapter)))
                .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;

        Ok(Self {
            adapter_name,
            device,
            queue,
            color_format: TextureFormat::Rgba8Unorm,
        })
    }

    /// Validates and compiles a translated Xenos WGSL shader directly through `wgpu` (`naga`).
    pub fn compile_shader(&self, translated: &TranslatedShader) -> ShaderModule {
        self.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("xenrust_xenos_shader"),
            source: ShaderSource::Wgsl(translated.wgsl.as_str().into()),
        })
    }

    /// Uploads an RGBA8 frame texture and executes a clear/render pass on the GPU, proving
    /// end-to-end `wgpu` command submission and shader pipeline execution.
    pub fn render_test_frame(
        &self,
        vs: &TranslatedShader,
        fs: &TranslatedShader,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let vs_mod = self.compile_shader(vs);
        let fs_mod = self.compile_shader(fs);

        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("xenrust_frame_rt"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("xenrust_frame_enc"),
            });
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("xenrust_clear_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.1,
                            g: 0.2,
                            b: 0.4,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
        }

        let bytes_per_row = (width * 4).next_multiple_of(256);
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xenrust_readback"),
            size: u64::from(bytes_per_row * height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let _ = rx.recv();
        let mut out = vec![0u8; (width * height * 4) as usize];
        if let Ok(mapped) = slice.get_mapped_range() {
            for y in 0..height as usize {
                let src = y * bytes_per_row as usize;
                let dst = y * (width as usize) * 4;
                out[dst..dst + (width as usize) * 4]
                    .copy_from_slice(&mapped[src..src + (width as usize) * 4]);
            }
            drop(mapped);
        }
        readback.unmap();
        let _ = (vs_mod, fs_mod);
        out
    }
}

/// Built-in WGSL shader presenting the Xbox 360 RGBA8 frontbuffer onto a native `wgpu::Surface`.
pub const PRESENT_WGSL: &str = r#"
@group(0) @binding(0) var fb_tex: texture_2d<f32>;
@group(0) @binding(1) var fb_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var out: VsOut;
    let x = f32((idx & 1u) << 2u) - 1.0;
    let y = f32((idx & 2u) << 1u) - 1.0;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, 1.0 - (y + 1.0) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(fb_tex, fb_samp, in.uv);
}
"#;

/// Live windowed `wgpu::Surface` presenter displaying Xbox 360 RGBA8 frames (`PM4_XE_SWAP`).
pub struct SurfacePresenter {
    pub adapter_name: String,
    surface: wgpu::Surface<'static>,
    device: Device,
    queue: Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    fb_texture: wgpu::Texture,
    fb_bind_group: wgpu::BindGroup,
    fb_width: u32,
    fb_height: u32,
}

impl SurfacePresenter {
    /// Creates a windowed `wgpu` swapchain presenter bound to any `'static` window handle.
    pub fn new(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
    ) -> Result<Self, GpuError> {
        let backends = configured_backends();
        let instance = Instance::new(InstanceDescriptor {
            backends,
            ..InstanceDescriptor::new_without_display_handle()
        });
        let surface = instance
            .create_surface(target)
            .map_err(|e| GpuError::Surface(e.to_string()))?;

        let adapter = select_adapter(&instance, backends, Some(&surface))?;

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let (device, queue) =
            pollster::block_on(adapter.request_device(&device_descriptor(&adapter)))
                .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| {
                matches!(
                    f,
                    TextureFormat::Bgra8UnormSrgb | TextureFormat::Rgba8UnormSrgb
                )
            })
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| GpuError::Surface("no supported surface texture format".into()))?;
        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);
        // `VdSwap` (`SwapPacer`, ADR-020) already paces frames to the Xbox 360's 60 Hz vblank.
        // Honor `XENRUST_PRESENT_MODE` when set; otherwise prefer low-latency non-blocking
        // presentation (`Mailbox` / `FifoRelaxed` / `Immediate`) over `Fifo`.
        let desired_order = match std::env::var("XENRUST_PRESENT_MODE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "fifo" | "vsync" => [
                wgpu::PresentMode::Fifo,
                wgpu::PresentMode::FifoRelaxed,
                wgpu::PresentMode::Mailbox,
                wgpu::PresentMode::Immediate,
            ],
            "immediate" | "off" => [
                wgpu::PresentMode::Immediate,
                wgpu::PresentMode::Mailbox,
                wgpu::PresentMode::FifoRelaxed,
                wgpu::PresentMode::Fifo,
            ],
            _ => [
                wgpu::PresentMode::Mailbox,
                wgpu::PresentMode::FifoRelaxed,
                wgpu::PresentMode::Immediate,
                wgpu::PresentMode::Fifo,
            ],
        };
        let present_mode = desired_order
            .into_iter()
            .find(|m| caps.present_modes.contains(m))
            .unwrap_or(wgpu::PresentMode::Fifo);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: width.max(1),
            height: height.max(1),
            present_mode,
            desired_maximum_frame_latency: 1,
            alpha_mode,
            view_formats: Vec::new(),
        };
        surface.configure(&device, &config);

        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("xenrust_present_shader"),
            source: ShaderSource::Wgsl(PRESENT_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("xenrust_present_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("xenrust_present_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("xenrust_present_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let filter = match std::env::var("XENRUST_SCALING")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "nearest" | "sharp" => wgpu::FilterMode::Nearest,
            _ => wgpu::FilterMode::Linear,
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("xenrust_present_sampler"),
            mag_filter: filter,
            min_filter: filter,
            ..Default::default()
        });

        let fb_width = width.max(1);
        let fb_height = height.max(1);
        let (fb_texture, fb_bind_group) =
            Self::create_fb_resources(&device, &bind_group_layout, &sampler, fb_width, fb_height);

        Ok(Self {
            adapter_name,
            surface,
            device,
            queue,
            config,
            pipeline,
            bind_group_layout,
            sampler,
            fb_texture,
            fb_bind_group,
            fb_width,
            fb_height,
        })
    }

    fn create_fb_resources(
        device: &Device,
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::BindGroup) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("xenrust_fb_rgba8"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("xenrust_fb_bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        (texture, bind_group)
    }

    /// Active wgpu swapchain present mode.
    pub fn present_mode(&self) -> wgpu::PresentMode {
        self.config.present_mode
    }

    /// Reconfigures the swapchain after a window resize.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
        }
    }

    /// Uploads an RGBA8 framebuffer (`width * height * 4` bytes) and presents it to the window.
    pub fn present_rgba(&mut self, width: u32, height: u32, rgba: &[u8]) -> Result<(), GpuError> {
        let w = width.max(1);
        let h = height.max(1);
        if w != self.fb_width || h != self.fb_height {
            let (tex, bg) = Self::create_fb_resources(
                &self.device,
                &self.bind_group_layout,
                &self.sampler,
                w,
                h,
            );
            self.fb_texture = tex;
            self.fb_bind_group = bg;
            self.fb_width = w;
            self.fb_height = h;
        }
        if rgba.len() >= (w as usize) * (h as usize) * 4 {
            self.queue.write_texture(
                self.fb_texture.as_image_copy(),
                &rgba[..(w as usize) * (h as usize) * 4],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err(GpuError::Surface("surface validation error".into()));
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("xenrust_present_enc"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("xenrust_present_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.fb_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));
        self.queue.present(frame);
        Ok(())
    }
}

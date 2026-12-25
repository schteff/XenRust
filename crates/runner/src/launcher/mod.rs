//! XenRust Xbox 360 Dashboard Launcher:
//! - Left Xbox 360 navigation blade sidebar (Library, DLC, Avatar 360, Camera & Tracking,
//!   Graphics & Display, Controls, Developer, Log)
//! - Bottom-left anchored Quick Settings panel (UI/Game language, GPU selector with live
//!   problem/trade-off advisory, Camera/Tracking selector) + iconic Xbox 360 `A` Play button
//! - Right content stage with Xbox 360 glossy cards, System Check, Hero Banner, Save/Cache tools,
//!   ISO language detection, DLC gating, and Xbox 360 Avatar upload/preview.

pub mod avatar_3d;
pub mod i18n;
pub mod kinect_preview;
pub mod sections;
pub mod settings;
pub mod theme;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Color32, CornerRadius, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, Ui,
    pos2, vec2,
};
use xenrust_gpu::{GpuAdapterInfo, GpuBackendKind, GpuDeviceKind};
use xenrust_kernel::avatar::{AvatarAppearance, HAIR, SHIRT, SHOES, TROUSERS};
use xenrust_kernel::{AvatarBodyType, AvatarProfile};
use xenrust_kinect::camera::WebcamInfo;

use crate::game_probe::{GameCapabilities, probe_game};
use crate::{linked_title, stem};

use self::i18n::UiLang;
use self::settings::{CameraMode, Game, PoseBackendPref, Settings, is_game, known_games};
use self::theme::{
    CARD_BORDER, ERR_RED, NavIcon, RUST_ORANGE, SIDEBAR_BG, SIDEBAR_BORDER, TEXT_MUTED,
    TEXT_PRIMARY, TEXT_SECONDARY, WARN_AMBER, XBOX_BLUE, XBOX_DEEP, XBOX_GREEN, XBOX_LIME,
    XBOX_YELLOW, button_legend, nav_blade_item, paint_xbox360_backdrop, play_capsule_button,
};

const LOGO_PNG: &[u8] = include_bytes!("../../../../assets/logo.png");
/// The source tree this was built from: where a new game is recompiled and linked.
pub const SOURCE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Section {
    Library,
    Dlc,
    Avatar,
    Camera,
    Graphics,
    Controls,
    Developer,
    Log,
}

impl Section {
    pub fn from_name(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "dlc" => Self::Dlc,
            "avatar" => Self::Avatar,
            "camera" | "kinect" | "tracking" => Self::Camera,
            "graphics" | "gpu" | "display" => Self::Graphics,
            "controls" | "input" => Self::Controls,
            "developer" | "dev" | "advanced" => Self::Developer,
            "log" | "logs" => Self::Log,
            _ => Self::Library,
        }
    }
}

/// Hardware detected on the host PC (GPUs, webcams, Kinect USB, Xbox controllers).
#[derive(Debug, Clone, Default)]
pub struct HardwareSnapshot {
    pub gpus: Vec<GpuAdapterInfo>,
    pub webcams: Vec<WebcamInfo>,
    pub kinect_usb: bool,
    pub controllers: [bool; 4],
}

impl HardwareSnapshot {
    pub fn scan() -> Self {
        Self {
            gpus: xenrust_gpu::enumerate_adapters(),
            webcams: xenrust_kinect::camera::list_webcams(),
            kinect_usb: xenrust_kinect::kinect360::is_sensor_connected(),
            controllers: xenrust_input::connected_controllers(),
        }
    }
}

/// Environment readiness indicators shown in the System Health Check card.
#[derive(Debug, Clone, Default)]
pub struct SystemHealth {
    pub models_ok: bool,
    pub models_path: String,
    pub ffmpeg_ok: bool,
    pub kinect_usb: bool,
    pub native_exe_ok: bool,
    pub pipeline_cache_bytes: Option<u64>,
    pub pipeline_cache_path: PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdvisoryLevel {
    Good,
    Warning,
    Caution,
}

/// Dynamic trade-off and problem advisory shown whenever the user picks a GPU or graphics API.
#[derive(Debug, Clone)]
pub struct GpuAdvisory {
    pub level: AdvisoryLevel,
    pub headline: String,
    pub short_warning: String,
    pub pros: Vec<String>,
    pub problems: Vec<String>,
}

/// Evaluates concrete benefits and potential problems of the selected GPU + API + pose backend.
pub fn evaluate_gpu_advisory(
    gpu_spec: &str,
    backend: GpuBackendKind,
    pose_backend: PoseBackendPref,
    gpus: &[GpuAdapterInfo],
    lang: UiLang,
) -> GpuAdvisory {
    let selected = find_matching_gpu(gpu_spec, backend, gpus);
    let mut pros = Vec::new();
    let mut problems = Vec::new();

    let (level, headline, short_warning) = match selected {
        Some(a) => match a.device_type {
            GpuDeviceKind::Discrete => {
                pros.push(
                    lang.t(
                        "Rendimiento óptimo: 60 FPS estables en escenas 3D y vídeo VP8/WMV.",
                        "Optimal performance: steady 60 FPS in 3D scenes and VP8/WMV video.",
                    )
                    .into(),
                );
                pros.push(
                    lang.t(
                        "Compilación rápida de shaders y caché de pipelines.",
                        "Fast shader compilation and pipeline cache warmup.",
                    )
                    .into(),
                );
                problems.push(
                    lang.t(
                        "Mayor consumo eléctrico, temperatura y ruido de ventiladores en portátiles.",
                        "Higher power draw, heat, and fan noise on laptops.",
                    )
                    .into(),
                );
                if pose_backend == PoseBackendPref::Auto {
                    problems.push(
                        lang.t(
                            "Si BlazePose DirectML también corre en esta dGPU (4 GB VRAM), puede haber competencia por VRAM o micro-tirones; cambia Tracking a CPU si lo notas.",
                            "If BlazePose DirectML also runs on this dGPU (4 GB VRAM), VRAM contention or micro-stutters can occur; switch Tracking to CPU if noticed.",
                        )
                        .into(),
                    );
                }
                if !a.supports_float32_filterable {
                    problems.push(
                        lang.t(
                            "Este adaptador no expone FLOAT32_FILTERABLE: las texturas k_16 (silueta Kinect) pueden perder precisión.",
                            "Adapter lacks FLOAT32_FILTERABLE: k_16 textures (Kinect silhouette) may lose precision.",
                        )
                        .into(),
                    );
                }
                (
                    AdvisoryLevel::Good,
                    format!(
                        "{}: {}",
                        lang.t("GPU Dedicada recomendada", "Discrete GPU recommended"),
                        a.name
                    ),
                    lang.t(
                        "60 FPS óptimos. Mayor consumo; en GPUs de 4 GB puede competir con DirectML.",
                        "Optimal 60 FPS. Higher power draw; 4 GB GPUs may contend with DirectML.",
                    )
                    .into(),
                )
            }
            GpuDeviceKind::Integrated => {
                pros.push(
                    lang.t(
                        "Bajo consumo eléctrico y menos calor; deja la GPU dedicada libre.",
                        "Low power consumption and heat; leaves discrete GPU free.",
                    )
                    .into(),
                );
                problems.push(
                    lang.t(
                        "Posibles caídas por debajo de 60 FPS en escenas 3D exigentes (p. ej. estadio y partidos de Kinect Sports).",
                        "Possible drops below 60 FPS in demanding 3D scenes (e.g. Kinect Sports stadium and matches).",
                    )
                    .into(),
                );
                problems.push(
                    lang.t(
                        "Compilación inicial de shaders más lenta y posibles tirones al construir el caché de pipelines.",
                        "Slower first-visit shader compilation and potential stutter while building the pipeline cache.",
                    )
                    .into(),
                );
                problems.push(
                    lang.t(
                        "Si el tracking también corre en la iGPU, la latencia sube a ~37–45 ms (vs ~9–12 ms en dGPU).",
                        "If tracking also runs on iGPU, latency rises to ~37–45 ms (vs ~9–12 ms on dGPU).",
                    )
                    .into(),
                );
                if !a.supports_float32_filterable || !a.supports_clamp_to_border {
                    problems.push(
                        lang.t(
                            "El driver integrado carece de funciones clave (FLOAT32_FILTERABLE / CLAMP_TO_BORDER): posibles fallos en siluetas Kinect o letras karaoke.",
                            "Integrated driver lacks key features (FLOAT32_FILTERABLE / CLAMP_TO_BORDER): possible Kinect silhouette or karaoke fill glitches.",
                        )
                        .into(),
                    );
                }
                (
                    AdvisoryLevel::Warning,
                    format!(
                        "{}: {}",
                        lang.t("GPU Integrada (riesgo de bajo rendimiento)", "Integrated GPU (performance risk)"),
                        a.name
                    ),
                    lang.t(
                        "[!] Posibles caídas <60 FPS en 3D, compilación lenta y posibles glitches en drivers integrados.",
                        "[!] Possible <60 FPS drops in 3D, slower shader builds, and driver quirks.",
                    )
                    .into(),
                )
            }
            GpuDeviceKind::Cpu | GpuDeviceKind::Virtual | GpuDeviceKind::Other => {
                problems.push(
                    lang.t(
                        "Renderizador por software o virtual: extremadamente lento e injugable a 60 FPS.",
                        "Software or virtual renderer: extremely slow and unplayable at 60 FPS.",
                    )
                    .into(),
                );
                problems.push(
                    lang.t(
                        "Úsalo solo para depuración si los drivers de tu GPU física fallan.",
                        "Use only for diagnostics if your physical GPU drivers fail.",
                    )
                    .into(),
                );
                (
                    AdvisoryLevel::Caution,
                    format!(
                        "{}: {}",
                        lang.t(
                            "Adaptador de software / virtual",
                            "Software / virtual adapter"
                        ),
                        a.name
                    ),
                    lang.t(
                        "[!] Render por software: FPS muy bajos, solo diagnóstico.",
                        "[!] Software rendering: very low FPS, diagnostics only.",
                    )
                    .into(),
                )
            }
        },
        None => {
            pros.push(
                lang.t(
                    "Selección automática: XenRust prioriza la GPU dedicada de alto rendimiento.",
                    "Automatic selection: XenRust prioritizes the high-performance discrete GPU.",
                )
                .into(),
            );
            problems.push(
                lang.t(
                    "No se detectó un adaptador específico coincidente; se usará el mejor disponible.",
                    "No exact adapter match detected; best available GPU will be used.",
                )
                .into(),
            );
            (
                AdvisoryLevel::Good,
                lang.t("Selección automática de GPU", "Automatic GPU selection")
                    .into(),
                lang.t(
                    "Prioriza GPU dedicada. Cambia abajo si quieres forzar iGPU o Vulkan.",
                    "Prefers discrete GPU. Override below to force iGPU or Vulkan.",
                )
                .into(),
            )
        }
    };

    match backend {
        GpuBackendKind::Vulkan => {
            problems.push(
                lang.t(
                    "API Vulkan: cambiar entre DX12 y Vulkan puede requerir limpiar el caché pipelines/<TITLEID>.bin si aparecen artefactos; algunos drivers iGPU de Windows son menos estables en Vulkan.",
                    "Vulkan API: switching between DX12 and Vulkan may require clearing pipelines/<TITLEID>.bin if artifacts appear; some Windows iGPU drivers are less stable on Vulkan.",
                )
                .into(),
            );
        }
        GpuBackendKind::Dx12 => {
            pros.push(
                lang.t(
                    "API Direct3D 12: recomendada en Windows para máxima compatibilidad con DirectML y drivers modernos.",
                    "Direct3D 12 API: recommended on Windows for best DirectML and modern driver stability.",
                )
                .into(),
            );
        }
        GpuBackendKind::Auto | GpuBackendKind::Other => {}
    }

    GpuAdvisory {
        level,
        headline,
        short_warning,
        pros,
        problems,
    }
}

pub fn find_matching_gpu<'a>(
    gpu_spec: &str,
    backend: GpuBackendKind,
    gpus: &'a [GpuAdapterInfo],
) -> Option<&'a GpuAdapterInfo> {
    let matches_api = |a: &GpuAdapterInfo| backend == GpuBackendKind::Auto || a.backend == backend;
    let spec = gpu_spec.trim();
    if spec.is_empty() || spec.eq_ignore_ascii_case("auto") {
        gpus.iter()
            .find(|a| a.device_type == GpuDeviceKind::Discrete && matches_api(a))
            .or_else(|| gpus.iter().find(|a| matches_api(a)))
            .or_else(|| gpus.first())
    } else if spec.eq_ignore_ascii_case("discrete") {
        gpus.iter()
            .find(|a| a.device_type == GpuDeviceKind::Discrete && matches_api(a))
            .or_else(|| {
                gpus.iter()
                    .find(|a| a.device_type == GpuDeviceKind::Discrete)
            })
    } else if spec.eq_ignore_ascii_case("integrated") {
        gpus.iter()
            .find(|a| a.device_type == GpuDeviceKind::Integrated && matches_api(a))
            .or_else(|| {
                gpus.iter()
                    .find(|a| a.device_type == GpuDeviceKind::Integrated)
            })
    } else {
        let needle = spec.to_ascii_lowercase();
        gpus.iter()
            .find(|a| a.name.to_ascii_lowercase().contains(&needle) && matches_api(a))
            .or_else(|| {
                gpus.iter()
                    .find(|a| a.name.to_ascii_lowercase().contains(&needle))
            })
    }
}

/// The executable with the title's recompiled code: this one, or `<stem>_native.exe` next to it
/// or in the source tree's `generated/`.
pub fn native_exe(title_id: u32) -> Option<PathBuf> {
    let me = std::env::current_exe().ok()?;
    if linked_title().is_some_and(|t| t.id == title_id) {
        return Some(me);
    }
    let name = format!("{}_native.exe", stem(title_id));
    [
        me.with_file_name(&name),
        Path::new(SOURCE_DIR).join("generated").join(&name),
    ]
    .into_iter()
    .find(|p| p.is_file())
}

pub fn settings_path() -> PathBuf {
    let me = std::env::current_exe().unwrap_or_default();
    let beside = me.with_file_name("xenrust_launcher.ini");
    if beside.is_file() {
        return beside;
    }
    let in_gen = Path::new(SOURCE_DIR)
        .join("generated")
        .join("xenrust_launcher.ini");
    if in_gen.is_file() {
        return in_gen;
    }
    beside
}

pub fn pipeline_cache_path(title_id: u32) -> PathBuf {
    let file = format!("{title_id:08X}.bin");
    if let Some(exe) = native_exe(title_id) {
        let beside = exe.with_file_name("pipelines").join(&file);
        if beside.is_file() {
            return beside;
        }
    }
    let generated_cache = Path::new(SOURCE_DIR)
        .join("generated")
        .join("pipelines")
        .join(&file);
    if generated_cache.is_file() {
        return generated_cache;
    }
    std::env::current_exe()
        .unwrap_or_default()
        .with_file_name("pipelines")
        .join(file)
}

pub fn unzip_dir(zip: &Path) -> PathBuf {
    zip.with_extension("")
}

pub fn scan_dlc(dir: &str, title_id: u32) -> (Vec<String>, Vec<PathBuf>) {
    if dir.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let dir = Path::new(dir);
    let names = xenrust_iso::stfs::find_packages(dir, title_id, 2)
        .into_iter()
        .map(|(_, info)| info.display_name)
        .collect();
    let zips = std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip")))
                .filter(|p| !unzip_dir(p).is_dir())
                .collect()
        })
        .unwrap_or_default();
    (names, zips)
}

pub fn check_system_health(chosen: Option<&Game>, kinect_usb: bool) -> SystemHealth {
    let models_dir = crate::find_models_dir();
    let models_ok = models_dir.join("pose_detector.onnx").is_file()
        && models_dir.join("pose_landmarks_detector.onnx").is_file();

    let has_ffmpeg = |dir: &Path| {
        dir.join("avcodec-62.dll").is_file()
            && dir.join("avutil-60.dll").is_file()
            && dir.join("swresample-6.dll").is_file()
    };
    let mut ffmpeg_ok = false;
    if let Ok(d) = std::env::var("XENRUST_FFMPEG_DIR")
        && has_ffmpeg(Path::new(&d))
    {
        ffmpeg_ok = true;
    }
    if !ffmpeg_ok
        && let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
        && has_ffmpeg(dir)
    {
        ffmpeg_ok = true;
    }
    if !ffmpeg_ok && has_ffmpeg(&Path::new(SOURCE_DIR).join("generated")) {
        ffmpeg_ok = true;
    }

    let (native_exe_ok, pipeline_cache_path, pipeline_cache_bytes) = match chosen {
        Some(g) => {
            let p = pipeline_cache_path(g.title_id);
            let sz = std::fs::metadata(&p).ok().map(|m| m.len());
            (native_exe(g.title_id).is_some(), p, sz)
        }
        None => (false, PathBuf::new(), None),
    };

    SystemHealth {
        models_ok,
        models_path: models_dir.display().to_string(),
        ffmpeg_ok,
        kinect_usb,
        native_exe_ok,
        pipeline_cache_bytes,
        pipeline_cache_path,
    }
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.0} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

/// The last 40 lines a program wrote: an error comes at the end.
fn last_lines(out: &[u8]) -> impl Iterator<Item = String> {
    let lines: Vec<String> = (String::from_utf8_lossy(out).lines().map(str::to_owned)).collect();
    let skip = lines.len().saturating_sub(40);
    lines.into_iter().skip(skip)
}

pub struct Launcher {
    pub settings: Settings,
    pub section: Section,
    pub logo: TextureHandle,
    pub covers: HashMap<u32, Option<TextureHandle>>,
    pub hardware: HardwareSnapshot,
    pub health: SystemHealth,
    pub probes: HashMap<String, GameCapabilities>,
    pub avatar_loaded: Option<AvatarProfile>,
    pub avatar_mesh: avatar_3d::AvatarMesh,
    pub avatar_yaw: f32,
    pub avatar_preview_tex: Option<(avatar_3d::AvatarRenderKey, TextureHandle)>,
    pub dlc_names: Vec<String>,
    pub dlc_filter: String,
    pub zips: Vec<PathBuf>,
    pub scanned_dlc: Option<(String, u32)>,
    pub unzip: Arc<Mutex<String>>,
    pub was_unzipping: bool,
    pub prepare: Arc<Mutex<Result<String, String>>>,
    pub logs: Arc<Mutex<Vec<String>>>,
    /// The game just started, its log, and when: the launcher closes once it is under way.
    pub started: Option<(std::process::Child, PathBuf, Instant)>,
    pub hardware_scan_count: u32,
    pub last_scan_summary: String,
    pub camera_test_status: Arc<Mutex<Option<(bool, String)>>>,
    pub status_msg: String,
    pub error: String,
    pub last_pad_poll: Instant,
    pub last_health_key: Option<u32>,
}

impl Launcher {
    pub fn log_line(&self, line: impl Into<String>) {
        let mut logs = self.logs.lock().unwrap_or_else(|e| e.into_inner());
        logs.push(line.into());
        if logs.len() > 500 {
            let drain = logs.len() - 500;
            logs.drain(0..drain);
        }
    }

    pub fn save_settings(&self) {
        let _ = std::fs::write(settings_path(), self.settings.to_text());
    }

    pub fn current_caps(&mut self) -> GameCapabilities {
        let Some(chosen) = self.settings.chosen().cloned() else {
            return GameCapabilities::default();
        };
        if let Some(c) = self.probes.get(&chosen.path) {
            return c.clone();
        }
        let caps = probe_game(Path::new(&chosen.path)).unwrap_or(GameCapabilities {
            title_id: chosen.title_id,
            ..GameCapabilities::default()
        });
        self.log_line(format!(
            "[probe] {} ({:08X}): DLC={}, Avatar={}, Idiomas={} ({})",
            chosen.name(),
            chosen.title_id,
            caps.supports_dlc,
            caps.uses_avatars,
            caps.languages.len(),
            caps.language_source
        ));
        self.probes.insert(chosen.path, caps.clone());
        caps
    }

    pub fn cover_for(&mut self, ctx: &egui::Context, title_id: u32) -> Option<TextureHandle> {
        if let Some(cached) = self.covers.get(&title_id) {
            return cached.clone();
        }
        let filename = format!("{title_id:08X}.png");
        let candidates = [
            Path::new(SOURCE_DIR)
                .join("assets")
                .join("covers")
                .join(&filename),
            std::env::current_exe()
                .unwrap_or_default()
                .with_file_name("covers")
                .join(&filename),
        ];
        let tex = candidates.into_iter().find_map(|p| {
            let bytes = std::fs::read(&p).ok()?;
            let img = image::load_from_memory(&bytes).ok()?.to_rgba8();
            let ci = egui::ColorImage::from_rgba_unmultiplied(
                [img.width() as usize, img.height() as usize],
                img.as_raw(),
            );
            Some(ctx.load_texture(
                format!("cover_{title_id:08X}"),
                ci,
                egui::TextureOptions::LINEAR,
            ))
        });
        self.covers.insert(title_id, tex.clone());
        tex
    }

    /// Returns the cached 3D Xbox 360 Avatar preview texture (rendered from the original
    /// Kinect Sports `XAVATAR_MODEL` when available locally), re-rendering only on state change.
    pub fn avatar_preview_texture(&mut self, ctx: &egui::Context) -> (TextureHandle, String, bool) {
        let female = self.settings.avatar_body == AvatarBodyType::Female;
        let key = avatar_3d::AvatarRenderKey {
            yaw_tenth_deg: (self.avatar_yaw * 10.0).round() as i32,
            female,
            skin: self.settings.avatar_skin,
            hair: self.settings.avatar_hair,
            shirt: self.settings.avatar_shirt,
            trousers: self.settings.avatar_trousers,
            shoes: self.settings.avatar_shoes,
            name: self.settings.avatar_name.clone(),
            from_original: self.avatar_mesh.from_original,
        };
        if let Some((prev_key, tex)) = &self.avatar_preview_tex
            && prev_key == &key
        {
            return (
                tex.clone(),
                self.avatar_mesh.source_label.clone(),
                self.avatar_mesh.from_original,
            );
        }
        let eye_palette = [0x3B6EA5, 0x4E3622, 0x2F7A4D, 0x5C4834, 0x2E5C8A];
        let seed = self
            .settings
            .avatar_name
            .bytes()
            .fold(0usize, |a, b| a.wrapping_mul(31).wrapping_add(b as usize));
        let style = AvatarAppearance {
            female,
            skin_color: self.settings.avatar_skin,
            hair_color: self.settings.avatar_hair,
            eye_color: eye_palette[seed % eye_palette.len()],
            shirt_color: self.settings.avatar_shirt,
            trousers_color: self.settings.avatar_trousers,
            shoes_color: self.settings.avatar_shoes,
            wears_mask: HAIR | SHIRT | TROUSERS | SHOES,
            style_variant: (seed % 4) as u8,
        };
        let img =
            avatar_3d::render_avatar_3d_image(&self.avatar_mesh, &style, self.avatar_yaw, 280, 340);
        let tex = ctx.load_texture("avatar_3d_preview", img, egui::TextureOptions::LINEAR);
        self.avatar_preview_tex = Some((key, tex.clone()));
        (
            tex,
            self.avatar_mesh.source_label.clone(),
            self.avatar_mesh.from_original,
        )
    }

    pub fn dlc_key(&self) -> (String, u32) {
        let id = self.settings.chosen().map_or(0, |g| g.title_id);
        (self.settings.dlc.clone(), id)
    }

    pub fn rescan_dlc(&mut self) {
        let key = self.dlc_key();
        (self.dlc_names, self.zips) = scan_dlc(&key.0, key.1);
        self.scanned_dlc = Some(key);
    }

    pub fn refresh_hardware(&mut self) {
        self.hardware = HardwareSnapshot::scan();
        let chosen = self.settings.chosen().cloned();
        self.health = check_system_health(chosen.as_ref(), self.hardware.kinect_usb);
        self.hardware_scan_count = self.hardware_scan_count.saturating_add(1);
        let pad_count = self.hardware.controllers.iter().filter(|&&c| c).count();
        let lang = self.settings.ui_lang;
        let kinect_txt = if self.hardware.kinect_usb {
            lang.t("Kinect 360 USB CONECTADO", "Kinect 360 USB CONNECTED")
        } else {
            lang.t("Kinect 360 USB no detectado", "Kinect 360 USB not detected")
        };
        let summary = if lang.is_es() {
            format!(
                "Escaneo #{}: {} · {} webcam(s) · {} GPU(s) · {} mando(s)",
                self.hardware_scan_count,
                kinect_txt,
                self.hardware.webcams.len(),
                self.hardware.gpus.len(),
                pad_count,
            )
        } else {
            format!(
                "Scan #{}: {} · {} webcam(s) · {} GPU(s) · {} controller(s)",
                self.hardware_scan_count,
                kinect_txt,
                self.hardware.webcams.len(),
                self.hardware.gpus.len(),
                pad_count,
            )
        };
        self.error.clear();
        self.last_scan_summary = summary.clone();
        self.status_msg = summary;
        self.log_line(format!(
            "[hw] #{} GPUs={}, Webcams={}, Kinect360={}, Mandos={}",
            self.hardware_scan_count,
            self.hardware.gpus.len(),
            self.hardware.webcams.len(),
            self.hardware.kinect_usb,
            pad_count
        ));
    }

    pub fn open_folder(&mut self, path: &Path) {
        self.error.clear();
        match open_in_explorer(path) {
            Ok(opened) => {
                self.status_msg = format!(
                    "{}: {}",
                    self.settings.ui_lang.t("Carpeta abierta", "Opened folder"),
                    opened.display()
                );
                self.log_line(format!("[explorer] {}", opened.display()));
            }
            Err(e) => {
                self.error = e.clone();
                self.log_line(format!("[explorer][ERR] {e}"));
            }
        }
    }

    pub fn refresh_health(&mut self) {
        let chosen = self.settings.chosen().cloned();
        self.health = check_system_health(chosen.as_ref(), self.hardware.kinect_usb);
        self.last_health_key = chosen.map(|g| g.title_id);
    }

    pub fn add_game(&mut self, path: &Path) {
        self.error.clear();
        self.status_msg.clear();
        match Game::identify(path) {
            Some(g) => {
                self.log_line(format!("[library] + {} ({:08X})", g.name(), g.title_id));
                self.settings.add(g);
                self.save_settings();
                self.refresh_health();
            }
            None => {
                self.error = format!(
                    "{} {}",
                    path.display(),
                    self.settings.ui_lang.t(
                        "no es un juego válido de Xbox 360",
                        "is not a valid Xbox 360 game"
                    )
                );
            }
        }
    }

    pub fn load_avatar_file(&mut self, path: &Path) {
        self.error.clear();
        self.status_msg.clear();
        match AvatarProfile::load_file(path) {
            Ok(profile) => {
                self.settings.avatar_path = path.display().to_string();
                self.settings.avatar_name.clone_from(&profile.name);
                self.settings.avatar_body = profile.body_type;
                self.settings.avatar_skin = profile.skin_color;
                self.settings.avatar_hair = profile.hair_color;
                self.settings.avatar_shirt = profile.shirt_color;
                self.settings.avatar_trousers = profile.trousers_color;
                self.settings.avatar_shoes = profile.shoes_color;
                self.log_line(format!(
                    "[avatar] cargado '{}' ({:?}) desde {}",
                    profile.name,
                    profile.format,
                    path.display()
                ));
                self.avatar_loaded = Some(profile);
                self.status_msg = self
                    .settings
                    .ui_lang
                    .t(
                        "Avatar de Xbox 360 cargado correctamente",
                        "Xbox 360 avatar loaded",
                    )
                    .into();
                self.save_settings();
            }
            Err(e) => {
                self.error = e;
            }
        }
    }

    pub fn export_current_avatar(&mut self, path: &Path) {
        let profile = AvatarProfile::from_colors(
            self.settings.avatar_name.clone(),
            self.settings.avatar_body,
            self.settings.avatar_skin,
            self.settings.avatar_hair,
            self.settings.avatar_shirt,
            self.settings.avatar_trousers,
            self.settings.avatar_shoes,
        );
        match profile.save_preset(path) {
            Ok(()) => {
                self.settings.avatar_path = path.display().to_string();
                self.avatar_loaded = Some(profile);
                self.status_msg = format!(
                    "{}: {}",
                    self.settings
                        .ui_lang
                        .t("Avatar guardado en", "Avatar saved to"),
                    path.display()
                );
                self.log_line(format!("[avatar] guardado en {}", path.display()));
                self.save_settings();
            }
            Err(e) => {
                self.error = format!("Error guardando avatar: {e}");
            }
        }
    }

    pub fn take_drop(&mut self, path: &Path) {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(ext.as_str(), "xavatar" | "xav" | "avatar") {
            self.load_avatar_file(path);
            self.section = Section::Avatar;
            return;
        }
        if is_game(path) {
            self.add_game(path);
        } else if path.is_dir() {
            self.settings.dlc = path.display().to_string();
            self.save_settings();
        } else if let Some(parent) = path.parent() {
            self.settings.dlc = parent.display().to_string();
            self.save_settings();
        }
    }

    pub fn extract_zips(&self, ctx: &egui::Context) {
        let (zips, status, logs, ctx) = (
            self.zips.clone(),
            Arc::clone(&self.unzip),
            Arc::clone(&self.logs),
            ctx.clone(),
        );
        *status.lock().unwrap_or_else(|e| e.into_inner()) = "Extrayendo...".into();
        std::thread::spawn(move || {
            for (i, zip) in zips.iter().enumerate() {
                let msg = format!("Extrayendo {} de {}...", i + 1, zips.len());
                *status.lock().unwrap_or_else(|e| e.into_inner()) = msg.clone();
                logs.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(format!("[dlc] {msg} ({})", zip.display()));
                ctx.request_repaint();
                let dir = unzip_dir(zip);
                let ok = std::fs::create_dir_all(&dir).is_ok()
                    && Command::new("tar")
                        .arg("-xf")
                        .arg(zip)
                        .arg("-C")
                        .arg(&dir)
                        .status()
                        .is_ok_and(|s| s.success());
                if !ok {
                    let _ = std::fs::remove_dir_all(&dir);
                    let err = format!("No se pudo extraer {}", zip.display());
                    *status.lock().unwrap_or_else(|e| e.into_inner()) = err.clone();
                    logs.lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(format!("[dlc][ERR] {err}"));
                    ctx.request_repaint();
                    return;
                }
            }
            status.lock().unwrap_or_else(|e| e.into_inner()).clear();
            logs.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push("[dlc] Extracción finalizada.".into());
            ctx.request_repaint();
        });
    }

    /// Whether a new preparation can begin; the message of the last one goes then. One at a time:
    /// a second would write the same files.
    fn begin_prepare(&mut self) -> bool {
        let state = self.prepare.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(&*state, Ok(step) if !step.is_empty()) {
            return false;
        }
        self.error.clear();
        true
    }

    pub fn prepare(&mut self, game: &Game, ctx: &egui::Context) {
        if !self.begin_prepare() {
            return;
        }
        let (status, logs, ctx) = (
            Arc::clone(&self.prepare),
            Arc::clone(&self.logs),
            ctx.clone(),
        );
        let set = move |s: Result<String, String>| {
            *status.lock().unwrap_or_else(|e| e.into_inner()) = s;
            ctx.request_repaint();
        };
        if !Path::new(SOURCE_DIR).join("Cargo.toml").is_file() {
            set(Err(
                "Preparar un juego necesita el código fuente de XenRust".into(),
            ));
            return;
        }
        let steps = [
            (
                "Traduciendo el juego a código nativo (1 de 2)...",
                ["recompile".to_string(), game.path.clone()],
            ),
            (
                "Creando el ejecutable nativo (2 de 2)...",
                [
                    "link".to_string(),
                    format!("generated/{}.obj", stem(game.title_id)),
                ],
            ),
        ];
        set(Ok(steps[0].0.into()));
        std::thread::spawn(move || {
            for (text, args) in steps {
                set(Ok(text.into()));
                logs.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(format!("[prepare] {text} ({args:?})"));
                let out = std::env::current_exe().and_then(|exe| {
                    Command::new(exe)
                        .args(&args)
                        .current_dir(SOURCE_DIR)
                        .stdout(Stdio::piped())
                        .stderr(Stdio::piped())
                        .output()
                });
                match out {
                    Ok(o) => {
                        let mut lg = logs.lock().unwrap_or_else(|e| e.into_inner());
                        lg.extend(last_lines(&o.stdout).map(|l| format!("  {l}")));
                        lg.extend(last_lines(&o.stderr).map(|l| format!("  [err] {l}")));
                        if !o.status.success() {
                            set(Err("Error al preparar; revisa la pestaña Registro".into()));
                            return;
                        }
                    }
                    Err(e) => {
                        logs.lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(format!("[prepare][ERR] {e}"));
                        set(Err(format!("No se pudo lanzar proceso: {e}")));
                        return;
                    }
                }
            }
            logs.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push("[prepare] Juego nativo listo para jugar.".into());
            set(Ok(String::new()));
        });
    }

    pub fn launch_kinect_preview(&mut self, ctx: &egui::Context) {
        self.error.clear();
        self.status_msg.clear();
        let lang = self.settings.ui_lang;
        let models_dir = crate::find_models_dir();
        if !models_dir.join("pose_detector.onnx").is_file()
            || !models_dir.join("pose_landmarks_detector.onnx").is_file()
        {
            let err = format!(
                "{} ({})",
                lang.t(
                    "Faltan los modelos ONNX (pose_detector.onnx / pose_landmarks_detector.onnx) en",
                    "Missing ONNX pose models in",
                ),
                models_dir.display()
            );
            *self
                .camera_test_status
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some((false, format!("[!] {err}")));
            self.error = err.clone();
            self.log_line(format!("[kinect][ERR] {err}"));
            return;
        }

        let prefer_kinect = self.settings.camera == CameraMode::Kinect;
        let cam_idx = self.settings.camera_index;
        let mut cmd = match std::env::current_exe() {
            Ok(me) => {
                let mut c = Command::new(me);
                c.arg("kinect-view");
                c
            }
            Err(_) => {
                if let Some(bin) = find_kinect_view_exe() {
                    Command::new(bin)
                } else {
                    let err = lang
                        .t(
                            "No se encontró el ejecutable para la prueba de cámara.",
                            "Could not locate executable for camera preview.",
                        )
                        .to_string();
                    *self
                        .camera_test_status
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = Some((false, format!("[!] {err}")));
                    self.error = err;
                    return;
                }
            }
        };
        if prefer_kinect {
            cmd.arg("--kinect");
        }
        cmd.args(["--camera", &cam_idx.to_string()]);
        cmd.arg("--models").arg(&models_dir);
        if self.settings.pose_backend != PoseBackendPref::Auto {
            cmd.env(
                "XENRUST_POSE_BACKEND",
                self.settings.pose_backend.env_value(),
            );
        }
        cmd.stdout(Stdio::null()).stderr(Stdio::piped());

        let launch_note = if prefer_kinect && !self.hardware.kinect_usb {
            lang.t(
                "Abriendo prueba en vivo (Kinect 360 no detectado, usará webcam como respaldo)...",
                "Opening live preview (Kinect 360 not detected, falling back to webcam)...",
            )
            .to_string()
        } else if prefer_kinect {
            lang.t(
                "Abriendo prueba en vivo con Kinect 360 USB...",
                "Opening live preview with Kinect 360 USB...",
            )
            .to_string()
        } else {
            format!(
                "{} #{cam_idx}...",
                lang.t(
                    "Abriendo prueba en vivo con Webcam",
                    "Opening live preview with Webcam"
                )
            )
        };

        match cmd.spawn() {
            Ok(child) => {
                *self
                    .camera_test_status
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) =
                    Some((true, format!("[OK] {launch_note}")));
                self.status_msg = launch_note;
                self.log_line(format!(
                    "[kinect] lanzando kinect-view (kinect={prefer_kinect}, camera={cam_idx}, models={})",
                    models_dir.display()
                ));
                let status_arc = Arc::clone(&self.camera_test_status);
                let logs_arc = Arc::clone(&self.logs);
                let ctx_clone = ctx.clone();
                std::thread::spawn(move || {
                    if let Ok(output) = child.wait_with_output()
                        && !output.status.success()
                    {
                        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                        let msg = if stderr.is_empty() {
                            format!("El visor cerró con código {:?}.", output.status.code())
                        } else {
                            stderr.lines().last().unwrap_or(&stderr).to_string()
                        };
                        *status_arc.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some((false, format!("[!] {msg}")));
                        logs_arc
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(format!("[kinect][ERR] {msg}"));
                        ctx_clone.request_repaint();
                    }
                });
            }
            Err(e) => {
                let err = format!("No se pudo abrir kinect-view: {e}");
                *self
                    .camera_test_status
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = Some((false, format!("[!] {err}")));
                self.error = err.clone();
                self.log_line(format!("[kinect][ERR] {err}"));
            }
        }
    }

    pub fn clear_pipeline_cache(&mut self, title_id: u32) {
        let p = pipeline_cache_path(title_id);
        match std::fs::remove_file(&p) {
            Ok(()) => {
                self.status_msg = self
                    .settings
                    .ui_lang
                    .t("Caché de pipelines eliminado.", "Pipeline cache cleared.")
                    .into();
                self.log_line(format!("[cache] eliminado {}", p.display()));
                self.refresh_health();
            }
            Err(e) => {
                self.error = format!("No se pudo eliminar caché: {e}");
            }
        }
    }

    pub fn backup_saves(&mut self, title_id: u32) {
        let src = self
            .settings
            .effective_saves_dir()
            .join(format!("{title_id:08X}"));
        if !src.is_dir() {
            self.error = self
                .settings
                .ui_lang
                .t(
                    "Aún no hay partidas guardadas para este título.",
                    "No saved data exists yet for this title.",
                )
                .into();
            return;
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let dst = self
            .settings
            .effective_saves_dir()
            .join(format!("backup_{title_id:08X}_{stamp}"));
        match copy_dir_recursive(&src, &dst) {
            Ok(files) => {
                self.status_msg = format!(
                    "{} ({files} archivos)",
                    self.settings
                        .ui_lang
                        .t("Respaldo creado en", "Backup created at")
                );
                self.log_line(format!(
                    "[saves] respaldo ({files} archivos) -> {}",
                    dst.display()
                ));
            }
            Err(e) => {
                self.error = format!("Error creando respaldo: {e}");
            }
        }
    }

    pub fn play(&mut self, ctx: &egui::Context) {
        if self.started.is_some() {
            return;
        }
        self.error.clear();
        let caps = self.current_caps();
        let Some(game) = self.settings.chosen().cloned() else {
            self.error = self
                .settings
                .ui_lang
                .t(
                    "Agrega primero un juego (ISO, default.xex o su carpeta)",
                    "Add a game first (ISO, default.xex, or its folder)",
                )
                .into();
            return;
        };
        if !is_game(Path::new(&game.path)) {
            self.error = format!("No se encuentra {}", game.path);
            return;
        }
        let Some(exe) = native_exe(game.title_id) else {
            self.prepare(&game, ctx);
            return;
        };
        let game_lang = self
            .settings
            .selected_language(game.title_id, &caps.languages);
        let mut args = self.settings.run_args(caps.supports_dlc, game_lang);
        // If no external avatar file was uploaded, persist the user's customized Avatar settings so
        // titles like Kinect Sports immediately pick up their chosen skin/hair/clothes/body.
        if caps.uses_avatars && !args.iter().any(|a| a == "--avatar") {
            let auto_av = self
                .settings
                .effective_saves_dir()
                .join("xenrust_avatar.xav");
            if let Some(parent) = auto_av.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let profile = AvatarProfile::from_colors(
                self.settings.avatar_name.clone(),
                self.settings.avatar_body,
                self.settings.avatar_skin,
                self.settings.avatar_hair,
                self.settings.avatar_shirt,
                self.settings.avatar_trousers,
                self.settings.avatar_shoes,
            );
            if profile.save_preset(&auto_av).is_ok() {
                args.extend(["--avatar".to_string(), auto_av.display().to_string()]);
            }
        }
        let envs = self.settings.launch_env();
        self.save_settings();
        self.log_line(format!(
            "[launch] {} {} (env: {:?})",
            exe.display(),
            args.join(" "),
            envs
        ));
        let log_path = exe.with_file_name("last_run.log");
        let log = std::fs::File::create(&log_path);
        let mut cmd = Command::new(exe);
        cmd.args(&args);
        for (k, v) in envs {
            cmd.env(k, v);
        }
        // The launcher closes and has no console: what the game says, a crash report above all,
        // would be lost.
        if let Ok(log) = log
            && let Ok(errors) = log.try_clone()
        {
            cmd.stdout(log).stderr(errors);
        }
        match cmd.spawn() {
            Ok(game) => self.started = Some((game, log_path, Instant::now())),
            Err(e) => self.error = format!("No se pudo iniciar el juego: {e}"),
        }
    }

    /// Shows what went wrong when preparing a game or starting one failed. Closes the launcher
    /// once the game has run for 5 s, or ended without an error.
    fn watch_game(&mut self, ctx: &egui::Context) {
        let mut prepare = self.prepare.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(e) = &mut *prepare {
            self.error = std::mem::take(e);
            *prepare = Ok(String::new());
        }
        drop(prepare);
        let Some((game, log, since)) = &mut self.started else {
            return;
        };
        match game.try_wait() {
            Ok(Some(status)) if !status.success() => {
                let log = std::fs::read(log).unwrap_or_default();
                let lines: Vec<String> = last_lines(&log).collect();
                let why = lines.iter().rfind(|l| !l.trim().is_empty());
                self.error = format!(
                    "{}: {}",
                    self.settings.ui_lang.t(
                        "El juego se cerró al iniciar",
                        "The game closed while starting",
                    ),
                    why.map_or_else(|| status.to_string(), |l| l.trim().to_string())
                );
                for line in lines {
                    self.log_line(format!("  [err] {line}"));
                }
                self.started = None;
            }
            Ok(None) if since.elapsed() < Duration::from_secs(5) => {
                ctx.request_repaint_after(Duration::from_millis(100));
            }
            _ => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
        }
    }

    fn paint_sidebar(&mut self, ui: &mut Ui, ctx: &egui::Context, caps: &GameCapabilities) {
        let lang = self.settings.ui_lang;
        let chosen = self.settings.chosen().cloned();
        let preparing = self
            .prepare
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        // Sidebar frame.
        let rect = ui.max_rect();
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius::ZERO, SIDEBAR_BG);
        p.line_segment(
            [
                pos2(rect.right(), rect.top()),
                pos2(rect.right(), rect.bottom()),
            ],
            Stroke::new(1.2, SIDEBAR_BORDER),
        );
        // Subtle green Xbox edge glow along top of divider.
        p.line_segment(
            [
                pos2(rect.right(), rect.top() + 14.0),
                pos2(rect.right(), rect.top() + 140.0),
            ],
            Stroke::new(1.6, Color32::from_rgba_unmultiplied(0x6C, 0xD6, 0x24, 90)),
        );

        ui.add_space(10.0);
        // 1. Brand Header (Logo + XenRust + Xbox 360 tag).
        ui.horizontal(|ui| {
            ui.add_space(12.0);
            let (logo_rect, _) = ui.allocate_exact_size(vec2(44.0, 44.0), Sense::hover());
            ui.painter().circle_filled(
                logo_rect.center(),
                24.0,
                Color32::from_rgba_unmultiplied(0x6C, 0xD6, 0x24, 34),
            );
            egui::Image::new(&self.logo)
                .corner_radius(CornerRadius::same(10))
                .paint_at(ui, logo_rect);
            ui.painter().rect_stroke(
                logo_rect,
                CornerRadius::same(10),
                Stroke::new(1.2, XBOX_GREEN),
                StrokeKind::Inside,
            );
            ui.add_space(6.0);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 1.0;
                ui.label(
                    RichText::new("XenRust")
                        .size(21.0)
                        .strong()
                        .color(Color32::WHITE),
                );
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    let (dot_r, _) = ui.allocate_exact_size(vec2(7.0, 7.0), Sense::hover());
                    ui.painter().circle_filled(dot_r.center(), 3.2, XBOX_LIME);
                    ui.label(
                        RichText::new("XBOX 360 DASHBOARD")
                            .size(9.5)
                            .strong()
                            .color(XBOX_GREEN),
                    );
                });
            });
        });

        ui.add_space(8.0);
        // Thin Xbox blade divider.
        let sep_r = Rect::from_min_size(
            pos2(rect.left() + 12.0, ui.cursor().top()),
            vec2(rect.width() - 24.0, 1.5),
        );
        ui.painter().rect_filled(
            sep_r,
            CornerRadius::same(1),
            Color32::from_rgba_unmultiplied(0x5D, 0xC2, 0x1E, 90),
        );
        ui.add_space(8.0);

        // 2. Navigation sections list (middle area, leaving clean room for bottom-left config).
        let bottom_reserved = 308.0;
        let nav_height = (ui.available_height() - bottom_reserved).max(150.0);
        egui::ScrollArea::vertical()
            .id_salt("sidebar_nav")
            .max_height(nav_height)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 3.0;
                let pad_frame = egui::Frame::NONE.inner_margin(egui::Margin::symmetric(10, 0));
                pad_frame.show(ui, |ui| {
                    let games_badge = format!("{}", self.settings.games.len());
                    if nav_blade_item(
                        ui,
                        NavIcon::Library,
                        lang.t("Biblioteca", "Library"),
                        self.section == Section::Library,
                        true,
                        Some((&games_badge, XBOX_LIME)),
                    )
                    .clicked()
                    {
                        self.section = Section::Library;
                    }

                    // DLC: ONLY enabled when the active game supports DLC!
                    let dlc_enabled = caps.supports_dlc;
                    let dlc_badge_text = if dlc_enabled {
                        if self.dlc_names.is_empty() {
                            lang.t("Activo", "Ready")
                        } else {
                            lang.t("DLC", "DLC")
                        }
                    } else {
                        lang.t("No comp.", "N/A")
                    };
                    let dlc_badge_col = if dlc_enabled { XBOX_LIME } else { TEXT_MUTED };
                    let dlc_resp = nav_blade_item(
                        ui,
                        NavIcon::Dlc,
                        lang.t("Contenido DLC", "DLC Content"),
                        self.section == Section::Dlc,
                        dlc_enabled,
                        Some((dlc_badge_text, dlc_badge_col)),
                    );
                    if !dlc_enabled {
                        dlc_resp.on_hover_text(lang.t(
                            "Desactivado: el juego seleccionado no tiene soporte para DLC.",
                            "Disabled: the selected game does not report DLC support.",
                        ));
                        if self.section == Section::Dlc {
                            self.section = Section::Library;
                        }
                    } else if dlc_resp.clicked() {
                        self.section = Section::Dlc;
                    }

                    // Avatar Xbox 360.
                    let av_badge = if caps.uses_avatars {
                        Some((lang.t("360", "360"), XBOX_LIME))
                    } else if !self.settings.avatar_path.is_empty() {
                        Some((lang.t("OK", "OK"), TEXT_SECONDARY))
                    } else {
                        None
                    };
                    if nav_blade_item(
                        ui,
                        NavIcon::Avatar,
                        lang.t("Avatar Xbox 360", "Xbox 360 Avatar"),
                        self.section == Section::Avatar,
                        true,
                        av_badge,
                    )
                    .clicked()
                    {
                        self.section = Section::Avatar;
                    }

                    // Camera & Tracking.
                    let cam_badge = match self.settings.camera {
                        CameraMode::Kinect => (
                            "Kinect",
                            if self.hardware.kinect_usb {
                                XBOX_LIME
                            } else {
                                WARN_AMBER
                            },
                        ),
                        CameraMode::Webcam => ("Cam", XBOX_BLUE),
                        CameraMode::None => ("Off", TEXT_MUTED),
                    };
                    if nav_blade_item(
                        ui,
                        NavIcon::Camera,
                        lang.t("Cámara y Tracking", "Camera & Tracking"),
                        self.section == Section::Camera,
                        true,
                        Some(cam_badge),
                    )
                    .clicked()
                    {
                        self.section = Section::Camera;
                    }

                    // Graphics & Display.
                    let active_gpu = find_matching_gpu(
                        &self.settings.gpu_adapter,
                        self.settings.gpu_backend,
                        &self.hardware.gpus,
                    );
                    let gpu_badge = match active_gpu.map(|g| g.device_type) {
                        Some(GpuDeviceKind::Discrete) => ("dGPU", XBOX_LIME),
                        Some(GpuDeviceKind::Integrated) => ("iGPU", WARN_AMBER),
                        Some(_) => ("SW", ERR_RED),
                        None => ("Auto", TEXT_SECONDARY),
                    };
                    if nav_blade_item(
                        ui,
                        NavIcon::Graphics,
                        lang.t("Gráficos y Pantalla", "Graphics & Display"),
                        self.section == Section::Graphics,
                        true,
                        Some(gpu_badge),
                    )
                    .clicked()
                    {
                        self.section = Section::Graphics;
                    }

                    // Controls.
                    let pad_count = self.hardware.controllers.iter().filter(|&&c| c).count();
                    let pad_txt = if pad_count > 0 {
                        format!("{pad_count} Pad")
                    } else {
                        lang.t("Teclado", "Keys").into()
                    };
                    if nav_blade_item(
                        ui,
                        NavIcon::Controls,
                        lang.t("Controles", "Controls"),
                        self.section == Section::Controls,
                        true,
                        Some((
                            &pad_txt,
                            if pad_count > 0 {
                                XBOX_LIME
                            } else {
                                TEXT_SECONDARY
                            },
                        )),
                    )
                    .clicked()
                    {
                        self.section = Section::Controls;
                    }

                    // Developer / Advanced.
                    let dev_active = self.settings.dev_trace
                        || self.settings.dev_fake_player
                        || self.settings.dev_dump_shaders
                        || self.settings.dev_dump_frames;
                    if nav_blade_item(
                        ui,
                        NavIcon::Developer,
                        lang.t("Avanzado / Dev", "Advanced / Dev"),
                        self.section == Section::Developer,
                        true,
                        dev_active.then_some(("ON", RUST_ORANGE)),
                    )
                    .clicked()
                    {
                        self.section = Section::Developer;
                    }

                    // Log console.
                    let log_count = self.logs.lock().unwrap_or_else(|e| e.into_inner()).len();
                    let log_badge = format!("{log_count}");
                    if nav_blade_item(
                        ui,
                        NavIcon::Log,
                        lang.t("Registro (Log)", "Log Console"),
                        self.section == Section::Log,
                        true,
                        Some((&log_badge, TEXT_SECONDARY)),
                    )
                    .clicked()
                    {
                        self.section = Section::Log;
                    }
                });
            });

        // 3. Bottom-Left Fixed Quick Settings + Play Panel (explicit user requirement #2).
        ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
            ui.add_space(10.0);
            let inner = egui::Frame::NONE.inner_margin(egui::Margin::symmetric(10, 0));
            inner.show(ui, |ui| {
                ui.set_width(ui.available_width());

                // Status / error hint at very bottom.
                let chosen_name = chosen.as_ref().map(Game::name).unwrap_or_default();
                let (bottom_line, bottom_col): (&str, Color32) = if !self.error.is_empty() {
                    (&self.error, RUST_ORANGE)
                } else if let Ok(step) = &preparing
                    && !step.is_empty()
                {
                    (step, XBOX_LIME)
                } else if !self.status_msg.is_empty() {
                    (&self.status_msg, XBOX_GREEN)
                } else if !chosen_name.is_empty() {
                    (&chosen_name, TEXT_MUTED)
                } else {
                    (
                        lang.t("Arrastra un ISO/XEX aquí", "Drop an ISO/XEX here"),
                        TEXT_MUTED,
                    )
                };
                ui.add(
                    egui::Label::new(RichText::new(bottom_line).size(10.8).color(bottom_col))
                        .truncate(),
                );
                ui.add_space(5.0);

                // Big Xbox 360 `A` Play / `X` Prepare capsule button.
                let is_ready = chosen.as_ref().is_some_and(|g| {
                    native_exe(g.title_id).is_some() && is_game(Path::new(&g.path))
                });
                let is_preparing = matches!(&preparing, Ok(s) if !s.is_empty());
                let (btn_letter, btn_label, btn_sub) = if is_preparing {
                    (
                        "...",
                        lang.t("Preparando...", "Preparing..."),
                        lang.t("Compilando nativo", "Building native"),
                    )
                } else if is_ready {
                    (
                        "A",
                        lang.t("Jugar", "Play"),
                        lang.t("Iniciar port nativo", "Launch native port"),
                    )
                } else if chosen.is_some() {
                    (
                        "X",
                        lang.t("Preparar", "Prepare"),
                        lang.t("Recompilar y enlazar", "Recompile & link"),
                    )
                } else {
                    (
                        "A",
                        lang.t("Jugar", "Play"),
                        lang.t("Agrega un juego", "Add a game"),
                    )
                };
                let play_resp = play_capsule_button(
                    ui,
                    "sidebar_play",
                    btn_letter,
                    btn_label,
                    btn_sub,
                    is_ready,
                );
                if (play_resp.clicked() && !is_preparing)
                    || (ctx.input(|i| i.key_pressed(egui::Key::Enter))
                        && !ctx.egui_wants_keyboard_input()
                        && !is_preparing)
                {
                    self.play(ctx);
                }
                ui.add_space(8.0);

                // Quick Settings Xbox 360 Panel (Bottom-Left).
                egui::Frame::NONE
                    .fill(Color32::from_rgba_premultiplied(18, 28, 23, 240))
                    .stroke(Stroke::new(1.0, CARD_BORDER))
                    .corner_radius(CornerRadius::same(9))
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.with_layout(egui::Layout::top_down(egui::Align::LEFT), |ui| {
                            ui.set_width(ui.available_width());
                            ui.spacing_mut().item_spacing.y = 5.0;

                            // Header row: Quick Settings + ES / EN toggle pills.
                            ui.horizontal(|ui| {
                                let (ir, _) =
                                    ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
                                theme::paint_nav_icon(
                                    ui.painter(),
                                    ir,
                                    NavIcon::Settings,
                                    XBOX_LIME,
                                );
                                ui.label(
                                    RichText::new(lang.t("Configuración rápida", "Quick Settings"))
                                        .size(11.8)
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.spacing_mut().item_spacing.x = 3.0;
                                        for (code, ul) in [("EN", UiLang::En), ("ES", UiLang::Es)] {
                                            let active = self.settings.ui_lang == ul;
                                            let b = ui.add(
                                                egui::Button::new(
                                                    RichText::new(code).size(10.0).strong().color(
                                                        if active {
                                                            Color32::WHITE
                                                        } else {
                                                            TEXT_MUTED
                                                        },
                                                    ),
                                                )
                                                .fill(if active {
                                                    XBOX_DEEP
                                                } else {
                                                    Color32::from_rgb(0x18, 0x23, 0x1D)
                                                })
                                                .corner_radius(CornerRadius::same(4))
                                                .min_size(vec2(24.0, 18.0)),
                                            );
                                            if b.clicked() {
                                                self.settings.ui_lang = ul;
                                                self.save_settings();
                                            }
                                        }
                                    },
                                );
                            });

                            // 1) Game Language (filtered strictly to languages detected in ISO/XEX).
                            let active_tid = chosen.as_ref().map_or(0, |g| g.title_id);
                            let cur_game_lang =
                                self.settings.selected_language(active_tid, &caps.languages);
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(lang.t("Idioma:", "Language:"))
                                        .size(11.0)
                                        .color(TEXT_SECONDARY),
                                );
                                egui::ComboBox::from_id_salt("quick_game_lang")
                                    .width(ui.available_width())
                                    .selected_text(cur_game_lang.label(lang.is_es()))
                                    .show_ui(ui, |ui| {
                                        for &l in &caps.languages {
                                            if ui
                                                .selectable_label(
                                                    cur_game_lang == l,
                                                    l.label(lang.is_es()),
                                                )
                                                .clicked()
                                            {
                                                self.settings.game_langs.insert(active_tid, l);
                                                self.save_settings();
                                            }
                                        }
                                    });
                            });

                            // 2) Graphics GPU selector + immediate live warning card!
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(lang.t("Gráfica:", "GPU:"))
                                        .size(11.0)
                                        .color(TEXT_SECONDARY),
                                );
                                let gpu_label = short_gpu_label(
                                    &self.settings.gpu_adapter,
                                    &self.hardware.gpus,
                                    lang,
                                );
                                egui::ComboBox::from_id_salt("quick_gpu")
                                    .width(ui.available_width())
                                    .selected_text(gpu_label)
                                    .show_ui(ui, |ui| {
                                        if ui
                                            .selectable_label(
                                                self.settings.gpu_adapter == "auto",
                                                lang.t(
                                                    "Auto (GPU dedicada)",
                                                    "Auto (Discrete GPU)",
                                                ),
                                            )
                                            .clicked()
                                        {
                                            self.settings.gpu_adapter = "auto".into();
                                            self.save_settings();
                                        }
                                        let mut seen_names: Vec<String> = Vec::new();
                                        for g in &self.hardware.gpus {
                                            if seen_names.contains(&g.name) {
                                                continue;
                                            }
                                            seen_names.push(g.name.clone());
                                            let tag = match g.device_type {
                                                GpuDeviceKind::Discrete => "dGPU",
                                                GpuDeviceKind::Integrated => "iGPU",
                                                _ => "SW",
                                            };
                                            let label = format!("[{tag}] {}", g.name);
                                            if ui
                                                .selectable_label(
                                                    self.settings.gpu_adapter == g.name,
                                                    label,
                                                )
                                                .clicked()
                                            {
                                                self.settings.gpu_adapter.clone_from(&g.name);
                                                self.save_settings();
                                            }
                                        }
                                    });
                            });

                            // Live contextual GPU warning box right inside bottom-left panel!
                            let adv = evaluate_gpu_advisory(
                                &self.settings.gpu_adapter,
                                self.settings.gpu_backend,
                                self.settings.pose_backend,
                                &self.hardware.gpus,
                                lang,
                            );
                            let (adv_col, adv_bg) = match adv.level {
                                AdvisoryLevel::Good => (
                                    XBOX_LIME,
                                    Color32::from_rgba_unmultiplied(0x16, 0x3A, 0x1A, 180),
                                ),
                                AdvisoryLevel::Warning => (
                                    WARN_AMBER,
                                    Color32::from_rgba_unmultiplied(0x4A, 0x31, 0x0E, 195),
                                ),
                                AdvisoryLevel::Caution => (
                                    ERR_RED,
                                    Color32::from_rgba_unmultiplied(0x4E, 0x16, 0x16, 195),
                                ),
                            };
                            let warn_resp = egui::Frame::NONE
                                .fill(adv_bg)
                                .stroke(Stroke::new(0.8, adv_col.linear_multiply(0.65)))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(egui::Margin::symmetric(7, 5))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        RichText::new(&adv.short_warning).size(10.2).color(adv_col),
                                    );
                                })
                                .response
                                .interact(Sense::click())
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text(lang.t(
                                    "Haz clic para ver el análisis detallado de problemas por GPU",
                                    "Click for full GPU problem & trade-off breakdown",
                                ));
                            if warn_resp.clicked() {
                                self.section = Section::Graphics;
                            }

                            // 3) Camera / Tracking device quick selector.
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(lang.t("Cámara:", "Camera:"))
                                        .size(11.0)
                                        .color(TEXT_SECONDARY),
                                );
                                let cam_text = match self.settings.camera {
                                    CameraMode::Kinect => "Kinect 360 (USB)".to_string(),
                                    CameraMode::Webcam => self
                                        .hardware
                                        .webcams
                                        .iter()
                                        .find(|w| w.index == self.settings.camera_index)
                                        .map_or_else(
                                            || format!("Webcam #{}", self.settings.camera_index),
                                            |w| w.name.clone(),
                                        ),
                                    CameraMode::None => lang.t("Sin cámara", "No camera").into(),
                                };
                                egui::ComboBox::from_id_salt("quick_cam")
                                    .width(ui.available_width())
                                    .selected_text(cam_text)
                                    .show_ui(ui, |ui| {
                                        if ui
                                            .selectable_label(
                                                self.settings.camera == CameraMode::Kinect,
                                                "Kinect 360 (USB)",
                                            )
                                            .clicked()
                                        {
                                            self.settings.camera = CameraMode::Kinect;
                                            self.save_settings();
                                        }
                                        if self.hardware.webcams.is_empty() {
                                            if ui
                                                .selectable_label(
                                                    self.settings.camera == CameraMode::Webcam,
                                                    "Webcam #0",
                                                )
                                                .clicked()
                                            {
                                                self.settings.camera = CameraMode::Webcam;
                                                self.settings.camera_index = 0;
                                                self.save_settings();
                                            }
                                        } else {
                                            for w in &self.hardware.webcams {
                                                let sel = self.settings.camera
                                                    == CameraMode::Webcam
                                                    && self.settings.camera_index == w.index;
                                                if ui
                                                    .selectable_label(
                                                        sel,
                                                        format!("Webcam: {}", w.name),
                                                    )
                                                    .clicked()
                                                {
                                                    self.settings.camera = CameraMode::Webcam;
                                                    self.settings.camera_index = w.index;
                                                    self.save_settings();
                                                }
                                            }
                                        }
                                        if ui
                                            .selectable_label(
                                                self.settings.camera == CameraMode::None,
                                                lang.t("Sin cámara", "No camera"),
                                            )
                                            .clicked()
                                        {
                                            self.settings.camera = CameraMode::None;
                                            self.save_settings();
                                        }
                                    });
                            });
                        });
                    });
            });
        });
    }
}

fn short_gpu_label(spec: &str, gpus: &[GpuAdapterInfo], lang: UiLang) -> String {
    if spec.is_empty() || spec.eq_ignore_ascii_case("auto") {
        if let Some(best) = gpus
            .iter()
            .find(|g| g.device_type == GpuDeviceKind::Discrete)
            .or_else(|| gpus.first())
        {
            return format!("Auto ({})", shorten(&best.name, 20));
        }
        return lang.t("Auto (dGPU)", "Auto (dGPU)").into();
    }
    shorten(spec, 26)
}

fn shorten(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

impl eframe::App for Launcher {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.draw_ui(ui);
    }
}

impl Launcher {
    pub fn draw_ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.watch_game(&ctx);

        // Handle dropped files.
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        for p in dropped {
            self.take_drop(&p);
        }

        // Poll XInput controllers smoothly every 600 ms.
        if self.last_pad_poll.elapsed() >= Duration::from_millis(600) {
            self.hardware.controllers = xenrust_input::connected_controllers();
            self.last_pad_poll = Instant::now();
        }

        // Rescan DLC / health when selected game or DLC folder changes.
        let unzipping = self.unzip.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let zips_done = self.was_unzipping && unzipping.is_empty();
        self.was_unzipping = !unzipping.is_empty();
        if self.scanned_dlc != Some(self.dlc_key()) || zips_done {
            self.rescan_dlc();
        }
        let chosen_id = self.settings.chosen().map(|g| g.title_id);
        if self.last_health_key != chosen_id {
            self.refresh_health();
        }

        let caps = self.current_caps();
        let full = ui.max_rect();
        paint_xbox360_backdrop(ui.painter(), full);

        let sidebar_w = 278.0f32.min(full.width() * 0.32).max(248.0);
        let sidebar_rect =
            Rect::from_min_max(full.min, pos2(full.left() + sidebar_w, full.bottom()));
        let content_rect = Rect::from_min_max(pos2(sidebar_rect.right(), full.top()), full.max);

        ui.scope_builder(egui::UiBuilder::new().max_rect(sidebar_rect), |ui| {
            self.paint_sidebar(ui, &ctx, &caps);
        });

        ui.scope_builder(egui::UiBuilder::new().max_rect(content_rect), |ui| {
            self.paint_content(ui, &ctx, &caps);
        });
    }
}

impl Launcher {
    fn paint_content(&mut self, ui: &mut Ui, ctx: &egui::Context, caps: &GameCapabilities) {
        let lang = self.settings.ui_lang;
        let (title, desc) = match self.section {
            Section::Library => (
                lang.t("Biblioteca de Xbox 360", "Xbox 360 Game Library"),
                lang.t(
                    "Gestiona tus juegos, idioma detectado del ISO, carpeta de progreso y estado del entorno.",
                    "Manage your titles, ISO-detected languages, save folder, and system readiness.",
                ),
            ),
            Section::Dlc => (
                lang.t("Contenido descargable (DLC)", "Downloadable Content (DLC)"),
                lang.t(
                    "Paquetes Xbox 360 STFS (LIVE/PIRS/CON) y archivos .zip compatibles con el juego activo.",
                    "Xbox 360 STFS packages (LIVE/PIRS/CON) and .zip archives for the selected title.",
                ),
            ),
            Section::Avatar => (
                lang.t("Avatar de Xbox 360", "Xbox 360 Avatar"),
                lang.t(
                    "Sube un archivo de avatar de Xbox 360 o personaliza tu perfil para títulos como Kinect Sports.",
                    "Upload an Xbox 360 avatar file or customize your profile for titles like Kinect Sports.",
                ),
            ),
            Section::Camera => (
                lang.t("Cámara y Tracking Kinect", "Camera & Kinect Tracking"),
                lang.t(
                    "Elige entre sensor Kinect 360 USB o webcam, ajusta la aceleración BlazePose y prueba el encuadre.",
                    "Choose Kinect 360 USB or webcam, configure BlazePose acceleration, and test framing.",
                ),
            ),
            Section::Graphics => (
                lang.t("Gráficos, GPU y Pantalla", "Graphics, GPU & Display"),
                lang.t(
                    "Selecciona la gráfica y API del port con diagnóstico de posibles problemas, resolución y caché.",
                    "Select rendering GPU and API with live problem diagnostics, display mode, and shader cache.",
                ),
            ),
            Section::Controls => (
                lang.t("Controles y Atajos", "Controls & Shortcuts"),
                lang.t(
                    "Estado en vivo de mandos Xbox (XInput), teclado de respaldo y atajos de Kinect Guide.",
                    "Live Xbox controller (XInput) status, keyboard fallback, and Kinect Guide hotkeys.",
                ),
            ),
            Section::Developer => (
                lang.t("Avanzado y Desarrollador", "Advanced & Developer"),
                lang.t(
                    "Opciones de depuración, jugador simulado sin cámara, volcado de shaders y variables de entorno.",
                    "Debugging options, simulated player without camera, shader dumps, and custom env vars.",
                ),
            ),
            Section::Log => (
                lang.t("Registro del sistema (Log)", "System Log"),
                lang.t(
                    "Eventos de análisis ISO/XEX, detección de hardware, preparación nativa y lanzamientos.",
                    "ISO/XEX probe output, hardware detection, native compilation, and launch commands.",
                ),
            ),
        };

        let inner = egui::Frame::NONE.inner_margin(egui::Margin {
            left: 22,
            right: 22,
            top: 16,
            bottom: 14,
        });
        inner.show(ui, |ui| {
            ui.set_width(ui.available_width());
            // Top Xbox 360 section header + controller legend.
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new(title)
                            .size(24.0)
                            .strong()
                            .color(Color32::WHITE),
                    );
                    ui.label(RichText::new(desc).size(12.2).color(TEXT_SECONDARY));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let refresh_btn = ui
                        .add(
                            egui::Button::new(
                                RichText::new(lang.t("Refrescar", "Refresh"))
                                    .size(11.5)
                                    .color(TEXT_PRIMARY),
                            )
                            .fill(Color32::from_rgb(0x1C, 0x2A, 0x22))
                            .stroke(Stroke::new(1.0, CARD_BORDER))
                            .corner_radius(CornerRadius::same(6)),
                        )
                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                    if refresh_btn.clicked() {
                        self.refresh_hardware();
                    }
                    if button_legend(ui, "Y", XBOX_YELLOW, lang.t("Prueba Kinect", "Kinect Test"))
                        .clicked()
                    {
                        self.section = Section::Camera;
                        self.launch_kinect_preview(ctx);
                    }
                    if button_legend(ui, "X", XBOX_BLUE, lang.t("Preparar", "Prepare")).clicked() {
                        if let Some(g) = self.settings.chosen().cloned() {
                            if native_exe(g.title_id).is_some() {
                                self.error.clear();
                                self.status_msg = lang
                                    .t(
                                        "El ejecutable nativo de este juego ya está listo. Pulsa Jugar.",
                                        "Native executable is already built for this game. Press Play.",
                                    )
                                    .into();
                                self.section = Section::Library;
                            } else {
                                self.prepare(&g, ctx);
                            }
                        } else {
                            self.error = lang
                                .t(
                                    "Selecciona o agrega primero un juego en Biblioteca.",
                                    "Select or add a game in Library first.",
                                )
                                .into();
                        }
                    }
                    if button_legend(ui, "A", XBOX_GREEN, lang.t("Jugar", "Play")).clicked() {
                        self.play(ctx);
                    }
                });
            });

            // Glowing Xbox 360 green header blade hairline.
            ui.add_space(7.0);
            let bar = Rect::from_min_size(ui.cursor().min, vec2(ui.available_width(), 2.0));
            ui.painter().rect_filled(
                bar,
                CornerRadius::same(1),
                Color32::from_rgba_unmultiplied(0x5D, 0xC2, 0x1E, 145),
            );
            ui.painter().rect_filled(
                Rect::from_min_size(bar.min, vec2(110.0, 2.0)),
                CornerRadius::same(1),
                XBOX_LIME,
            );
            ui.add_space(8.0);

            // Global dismissible Xbox 360 notification / error strip so every button action gives
            // unmistakable visual confirmation right where the user is looking.
            if !self.error.is_empty() || !self.status_msg.is_empty() {
                let is_err = !self.error.is_empty();
                let banner_text = if is_err {
                    self.error.clone()
                } else {
                    self.status_msg.clone()
                };
                let (fg, bg) = if is_err {
                    (ERR_RED, Color32::from_rgba_unmultiplied(0x46, 0x16, 0x16, 220))
                } else {
                    (XBOX_LIME, Color32::from_rgba_unmultiplied(0x14, 0x36, 0x1A, 220))
                };
                let mut dismiss = false;
                egui::Frame::NONE
                    .fill(bg)
                    .stroke(Stroke::new(1.0, fg.linear_multiply(0.75)))
                    .corner_radius(CornerRadius::same(7))
                    .inner_margin(egui::Margin::symmetric(10, 5))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(if is_err { "[!]" } else { "[OK]" })
                                    .size(11.8)
                                    .strong()
                                    .color(fg),
                            );
                            ui.label(RichText::new(&banner_text).size(11.8).color(TEXT_PRIMARY));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("×").size(12.0).strong().color(fg),
                                        )
                                        .frame(false),
                                    )
                                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                                    .clicked()
                                {
                                    dismiss = true;
                                }
                            });
                        });
                    });
                if dismiss {
                    self.error.clear();
                    self.status_msg.clear();
                }
                ui.add_space(6.0);
            }

            egui::ScrollArea::vertical()
                .id_salt(("section_scroll", self.section as usize))
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.spacing_mut().item_spacing.y = 11.0;
                    match self.section {
                        Section::Library => sections::draw_library(self, ui, ctx, caps),
                        Section::Dlc => sections::draw_dlc(self, ui, ctx, caps),
                        Section::Avatar => sections::draw_avatar(self, ui, caps),
                        Section::Camera => sections::draw_camera(self, ui, ctx),
                        Section::Graphics => sections::draw_graphics(self, ui),
                        Section::Controls => sections::draw_controls(self, ui),
                        Section::Developer => sections::draw_developer(self, ui, caps),
                        Section::Log => sections::draw_log(self, ui, ctx),
                    }
                    ui.add_space(8.0);
                });
        });
    }
}

fn find_kinect_view_exe() -> Option<PathBuf> {
    let me = std::env::current_exe().ok()?;
    [
        me.with_file_name("kinect-view.exe"),
        Path::new(SOURCE_DIR)
            .join("target")
            .join("release")
            .join("kinect-view.exe"),
        Path::new(SOURCE_DIR)
            .join("target")
            .join("debug")
            .join("kinect-view.exe"),
    ]
    .into_iter()
    .find(|p| p.is_file())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<usize> {
    std::fs::create_dir_all(dst)?;
    let mut count = 0;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let p = entry.path();
        let target = dst.join(entry.file_name());
        if p.is_dir() {
            count += copy_dir_recursive(&p, &target)?;
        } else {
            std::fs::copy(&p, &target)?;
            count += 1;
        }
    }
    Ok(count)
}

/// Opens a folder in Windows Explorer with a clean canonical backslash path (`explorer.exe`
/// silently fails if given `/../..` or extended `\\?\` prefixes).
pub fn open_in_explorer(path: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(path)
        .map_err(|e| format!("No se pudo crear carpeta {}: {e}", path.display()))?;
    let clean = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let s = clean.to_string_lossy();
    let stripped = s.strip_prefix(r"\\?\").unwrap_or(&s).replace('/', r"\");
    let final_path = PathBuf::from(&stripped);
    Command::new("explorer")
        .arg(&final_path)
        .spawn()
        .map_err(|e| {
            format!(
                "No se pudo abrir el Explorador en {}: {e}",
                final_path.display()
            )
        })?;
    Ok(final_path)
}

/// Windows open-file dialog for an Xbox 360 ISO or XEX.
pub fn pick_game_file() -> Option<PathBuf> {
    pick_file_with_filter("Juego de Xbox 360 (*.iso, *.xex)\0*.iso;*.xex\0Todos\0*.*\0\0")
}

/// Windows open-file dialog for an Xbox 360 Avatar file.
pub fn pick_avatar_file() -> Option<PathBuf> {
    pick_file_with_filter(
        "Avatar Xbox 360 (*.xavatar, *.bin, *.avatar, *.xav, *.json)\0*.xavatar;*.bin;*.avatar;*.xav;*.json\0Todos (*.*)\0*.*\0\0",
    )
}

/// Windows save-file dialog for exporting a custom Xbox 360 Avatar file.
pub fn save_avatar_file() -> Option<PathBuf> {
    use windows_sys::Win32::UI::Controls::Dialogs::{
        GetSaveFileNameW, OFN_NOCHANGEDIR, OFN_OVERWRITEPROMPT, OPENFILENAMEW,
    };
    let filter: Vec<u16> =
        "XenRust Avatar (*.xav)\0*.xav\0Xbox 360 Metadata (*.xavatar)\0*.xavatar\0\0"
            .encode_utf16()
            .collect();
    let def_ext: Vec<u16> = "xav\0".encode_utf16().collect();
    let mut file: Vec<u16> = "mi_avatar_360.xav".encode_utf16().collect();
    file.resize(1024, 0);
    // SAFETY: plain struct of pointers and integers.
    let mut ofn: OPENFILENAMEW = unsafe { std::mem::zeroed() };
    ofn.lStructSize = std::mem::size_of::<OPENFILENAMEW>() as u32;
    // SAFETY: returns current foreground HWND so the dialog opens on top of the launcher.
    ofn.hwndOwner = unsafe { windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow() };
    ofn.lpstrFilter = filter.as_ptr();
    ofn.lpstrFile = file.as_mut_ptr();
    ofn.nMaxFile = file.len() as u32;
    ofn.lpstrDefExt = def_ext.as_ptr();
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_NOCHANGEDIR;
    // SAFETY: buffers outlive modal dialog.
    if unsafe { GetSaveFileNameW(&mut ofn) } == 0 {
        return None;
    }
    let len = file.iter().position(|&c| c == 0).unwrap_or(file.len());
    Some(PathBuf::from(String::from_utf16_lossy(&file[..len])))
}

fn pick_file_with_filter(filter_str: &str) -> Option<PathBuf> {
    use windows_sys::Win32::UI::Controls::Dialogs::{
        GetOpenFileNameW, OFN_FILEMUSTEXIST, OFN_NOCHANGEDIR, OFN_PATHMUSTEXIST, OPENFILENAMEW,
    };
    let filter: Vec<u16> = filter_str.encode_utf16().collect();
    let mut file = vec![0u16; 1024];
    // SAFETY: plain struct of pointers and integers; zero is valid for unused fields.
    let mut ofn: OPENFILENAMEW = unsafe { std::mem::zeroed() };
    ofn.lStructSize = std::mem::size_of::<OPENFILENAMEW>() as u32;
    // SAFETY: returns current foreground HWND so the dialog opens on top of the launcher.
    ofn.hwndOwner = unsafe { windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow() };
    ofn.lpstrFilter = filter.as_ptr();
    ofn.lpstrFile = file.as_mut_ptr();
    ofn.nMaxFile = file.len() as u32;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    // SAFETY: the buffers outlive the modal call.
    if unsafe { GetOpenFileNameW(&mut ofn) } == 0 {
        return None;
    }
    let len = file.iter().position(|&c| c == 0).unwrap_or(file.len());
    Some(PathBuf::from(String::from_utf16_lossy(&file[..len])))
}

/// The Windows folder picker.
pub fn pick_folder(title: &str) -> Option<PathBuf> {
    use windows_sys::Win32::System::Com::{
        COINIT_APARTMENTTHREADED, CoInitializeEx, CoTaskMemFree, CoUninitialize,
    };
    use windows_sys::Win32::UI::Shell::{
        BIF_NEWDIALOGSTYLE, BIF_RETURNONLYFSDIRS, BROWSEINFOW, SHBrowseForFolderW,
        SHGetPathFromIDListW,
    };
    // SAFETY: SHBrowseForFolderW with BIF_NEWDIALOGSTYLE requires COM STA; balance CoUninitialize
    // only when this call initialized COM (`S_OK` == 0).
    let com_hr = unsafe { CoInitializeEx(std::ptr::null(), COINIT_APARTMENTTHREADED as u32) };
    let title: Vec<u16> = title.encode_utf16().chain([0]).collect();
    let mut name = vec![0u16; 260];
    // SAFETY: plain struct of pointers and integers.
    let mut info: BROWSEINFOW = unsafe { std::mem::zeroed() };
    // SAFETY: returns current foreground HWND so the folder picker opens on top of the launcher.
    info.hwndOwner = unsafe { windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow() };
    info.pszDisplayName = name.as_mut_ptr();
    info.lpszTitle = title.as_ptr();
    info.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
    // SAFETY: buffers outlive modal call; item list freed below.
    let list = unsafe { SHBrowseForFolderW(&info) };
    if list.is_null() {
        if com_hr == 0 {
            // SAFETY: matched to S_OK above.
            unsafe { CoUninitialize() };
        }
        return None;
    }
    let mut path = vec![0u16; 1024];
    // SAFETY: `list` returned by shell; `path` holds > MAX_PATH.
    let ok = unsafe { SHGetPathFromIDListW(list, path.as_mut_ptr()) } != 0;
    // SAFETY: allocated by shell COM allocator.
    unsafe { CoTaskMemFree(list.cast()) };
    if com_hr == 0 {
        // SAFETY: matched to S_OK above.
        unsafe { CoUninitialize() };
    }
    let len = path.iter().position(|&c| c == 0).unwrap_or(path.len());
    ok.then(|| PathBuf::from(String::from_utf16_lossy(&path[..len])))
}

fn apply_xbox360_visuals(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = theme::BG_MID;
    visuals.window_fill = theme::CARD_BG;
    visuals.extreme_bg_color = Color32::from_rgb(0x0B, 0x12, 0x0F);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(0x18, 0x24, 0x1E);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(0x18, 0x24, 0x1E);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, CARD_BORDER);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(0x21, 0x35, 0x29);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, XBOX_GREEN);
    visuals.widgets.active.bg_fill = XBOX_DEEP;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, XBOX_LIME);
    visuals.selection.bg_fill = XBOX_DEEP;
    visuals.selection.stroke = Stroke::new(1.0, XBOX_LIME);
    visuals.hyperlink_color = XBOX_LIME;
    ctx.set_visuals(visuals);
}

fn avatar_mesh_search_dirs(settings: &Settings) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    dirs.push(settings.effective_saves_dir());
    if let Some(g) = settings.chosen()
        && let Some(p) = Path::new(&g.path).parent()
    {
        dirs.push(p.to_path_buf());
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        dirs.push(dir.to_path_buf());
        dirs.push(dir.join("ks"));
    }
    dirs.push(Path::new(SOURCE_DIR).join("generated").join("ks"));
    dirs.push(PathBuf::from("generated").join("ks"));
    dirs
}

fn build_launcher(
    ctx: &egui::Context,
    initial_section: Option<&str>,
    avatar_yaw: f32,
) -> Result<(Launcher, image::DynamicImage), Box<dyn std::error::Error + Send + Sync>> {
    let mut settings =
        Settings::parse(&std::fs::read_to_string(settings_path()).unwrap_or_default());
    if settings.games.is_empty() {
        settings.games = known_games(SOURCE_DIR);
    }
    if settings.chosen().is_none() {
        if let Some(g) = Game::identify(Path::new(&settings.game)) {
            settings.add(g);
        } else {
            let linked = linked_title().map(|t| t.id);
            let first = settings
                .games
                .iter()
                .find(|g| Some(g.title_id) == linked)
                .or(settings.games.first());
            settings.game = first.map_or(String::new(), |g| g.path.clone());
        }
    }

    let hardware = HardwareSnapshot::scan();
    let chosen_clone = settings.chosen().cloned();
    let health = check_system_health(chosen_clone.as_ref(), hardware.kinect_usb);
    let avatar_loaded = if !settings.avatar_path.trim().is_empty() {
        AvatarProfile::load_file(Path::new(settings.avatar_path.trim())).ok()
    } else {
        None
    };
    let avatar_mesh = avatar_3d::AvatarMesh::load_from_dirs(&avatar_mesh_search_dirs(&settings));

    let start_section = initial_section
        .map(Section::from_name)
        .or_else(|| {
            std::env::var("XENRUST_LAUNCHER_SECTION")
                .ok()
                .map(|s| Section::from_name(&s))
        })
        .unwrap_or(Section::Library);

    let logo = image::load_from_memory(LOGO_PNG)?.crop_imm(152, 145, 720, 720);
    let small = logo
        .resize(256, 256, image::imageops::FilterType::Triangle)
        .to_rgba8();
    let image = egui::ColorImage::from_rgba_unmultiplied(
        [small.width() as usize, small.height() as usize],
        small.as_raw(),
    );
    let mut initial_logs = vec![
        "XenRust Xbox 360 Dashboard iniciado.".to_string(),
        format!(
            "[hw] {} GPU(s), {} webcam(s), Kinect 360 USB: {}",
            hardware.gpus.len(),
            hardware.webcams.len(),
            if hardware.kinect_usb {
                "conectado"
            } else {
                "no detectado"
            }
        ),
        format!("[avatar] Modelo 3D: {}", avatar_mesh.source_label),
    ];
    for g in &hardware.gpus {
        initial_logs.push(format!(
            "  GPU: {} [{:?} / {:?}] F32={}",
            g.name, g.device_type, g.backend, g.supports_float32_filterable
        ));
    }

    apply_xbox360_visuals(ctx);
    let mut launcher = Launcher {
        settings,
        section: start_section,
        logo: ctx.load_texture("logo", image, egui::TextureOptions::LINEAR),
        covers: HashMap::new(),
        hardware,
        health,
        probes: HashMap::new(),
        avatar_loaded,
        avatar_mesh,
        avatar_yaw,
        avatar_preview_tex: None,
        dlc_names: Vec::new(),
        dlc_filter: String::new(),
        zips: Vec::new(),
        scanned_dlc: None,
        unzip: Arc::default(),
        was_unzipping: false,
        prepare: Arc::new(Mutex::new(Ok(String::new()))),
        logs: Arc::new(Mutex::new(initial_logs)),
        started: None,
        hardware_scan_count: 0,
        last_scan_summary: String::new(),
        camera_test_status: Arc::new(Mutex::new(None)),
        status_msg: String::new(),
        error: String::new(),
        last_pad_poll: Instant::now(),
        last_health_key: None,
    };
    launcher.rescan_dlc();
    Ok((launcher, logo))
}

/// Strictly headless offscreen PNG capture of the real `egui` Xbox 360 Dashboard UI:
/// creates ZERO OS windows and ZERO desktop popups.
pub fn render_offscreen_png(
    section: Option<&str>,
    out_path: &Path,
    width: u32,
    height: u32,
    avatar_yaw: f32,
) -> Result<(), Box<dyn std::error::Error>> {
    let ctx = egui::Context::default();
    let (mut launcher, _) = build_launcher(&ctx, section, avatar_yaw)
        .map_err(|e| -> Box<dyn std::error::Error> { e })?;
    // If the user requested Avatar section and Kinect Sports is in the library, make sure it's
    // selected so the screenshot demonstrates live XamAvatar + original Kinect Sports 3D structure.
    if launcher.section == Section::Avatar
        && let Some(ks) = launcher
            .settings
            .games
            .iter()
            .find(|g| g.title_id == 0x4D53_08C9)
            .cloned()
    {
        launcher.settings.game = ks.path;
    }

    let mut textures: HashMap<egui::TextureId, (usize, usize, Vec<u8>)> = HashMap::new();
    let mut final_shapes = Vec::new();
    let raw_input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(
            pos2(0.0, 0.0),
            vec2(width as f32, height as f32),
        )),
        ..Default::default()
    };

    for _pass in 0..3 {
        let mut out = ctx.run_ui(raw_input.clone(), |ui| {
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show(ui, |ui| {
                    launcher.draw_ui(ui);
                });
        });
        for (id, deltas) in &out.textures_delta.set {
            for delta in deltas {
                let (dw, dh, src_rgba): (usize, usize, Vec<u8>) = match &delta.image {
                    egui::ImageData::Color(c) => {
                        let bytes: Vec<u8> = c.pixels().iter().flat_map(|p| p.to_array()).collect();
                        (c.resolution()[0], c.resolution()[1], bytes)
                    }
                };
                if let Some([px, py]) = delta.pos {
                    if let Some((tw, th, dst)) = textures.get_mut(id) {
                        for y in 0..dh {
                            let dy = py + y;
                            if dy >= *th {
                                continue;
                            }
                            for x in 0..dw {
                                let dx = px + x;
                                if dx >= *tw {
                                    continue;
                                }
                                let so = (y * dw + x) * 4;
                                let doff = (dy * *tw + dx) * 4;
                                dst[doff..doff + 4].copy_from_slice(&src_rgba[so..so + 4]);
                            }
                        }
                    }
                } else {
                    textures.insert(*id, (dw, dh, src_rgba));
                }
            }
        }
        out.textures_delta.clear();
        final_shapes = out.shapes;
    }

    let clipped = ctx.tessellate(final_shapes, 1.0);
    let w = width as usize;
    let h = height as usize;
    let mut fb = vec![0u8; w * h * 4];
    fb.as_chunks_mut::<4>().0.fill([0x0A, 0x10, 0x0E, 255]);
    let edge = |ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32| {
        (px - ax) * (by - ay) - (py - ay) * (bx - ax)
    };
    let sample_tex = |tex: &(usize, usize, Vec<u8>), u: f32, v: f32| -> [f32; 4] {
        let (tw, th, data) = tex;
        let fx = (u.clamp(0.0, 1.0) * (*tw as f32) - 0.5).clamp(0.0, (*tw as f32) - 1.001);
        let fy = (v.clamp(0.0, 1.0) * (*th as f32) - 0.5).clamp(0.0, (*th as f32) - 1.001);
        let x0 = fx as usize;
        let y0 = fy as usize;
        let x1 = (x0 + 1).min(*tw - 1);
        let y1 = (y0 + 1).min(*th - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let get = |x: usize, y: usize| {
            let o = (y * *tw + x) * 4;
            [
                data[o] as f32 / 255.0,
                data[o + 1] as f32 / 255.0,
                data[o + 2] as f32 / 255.0,
                data[o + 3] as f32 / 255.0,
            ]
        };
        let c00 = get(x0, y0);
        let c10 = get(x1, y0);
        let c01 = get(x0, y1);
        let c11 = get(x1, y1);
        std::array::from_fn(|i| {
            let top = c00[i] + (c10[i] - c00[i]) * tx;
            let bot = c01[i] + (c11[i] - c01[i]) * tx;
            top + (bot - top) * ty
        })
    };

    for cp in clipped {
        let egui::epaint::Primitive::Mesh(mesh) = cp.primitive else {
            continue;
        };
        let clip_x0 = (cp.clip_rect.min.x.floor().max(0.0) as usize).min(w);
        let clip_y0 = (cp.clip_rect.min.y.floor().max(0.0) as usize).min(h);
        let clip_x1 = (cp.clip_rect.max.x.ceil().max(0.0) as usize).min(w);
        let clip_y1 = (cp.clip_rect.max.y.ceil().max(0.0) as usize).min(h);
        if clip_x0 >= clip_x1 || clip_y0 >= clip_y1 {
            continue;
        }
        let tex = textures.get(&mesh.texture_id);
        for tri in mesh.indices.as_chunks::<3>().0 {
            let v0 = mesh.vertices[tri[0] as usize];
            let v1 = mesh.vertices[tri[1] as usize];
            let v2 = mesh.vertices[tri[2] as usize];
            let area = edge(v0.pos.x, v0.pos.y, v1.pos.x, v1.pos.y, v2.pos.x, v2.pos.y);
            if area.abs() < 1e-4 {
                continue;
            }
            let sign = if area > 0.0 { 1.0 } else { -1.0 };
            let inv = 1.0 / area.abs();
            let min_x =
                (v0.pos.x.min(v1.pos.x).min(v2.pos.x).floor().max(0.0) as usize).max(clip_x0);
            let max_x = (v0.pos.x.max(v1.pos.x).max(v2.pos.x).ceil().max(0.0) as usize)
                .min(clip_x1.saturating_sub(1));
            let min_y =
                (v0.pos.y.min(v1.pos.y).min(v2.pos.y).floor().max(0.0) as usize).max(clip_y0);
            let max_y = (v0.pos.y.max(v1.pos.y).max(v2.pos.y).ceil().max(0.0) as usize)
                .min(clip_y1.saturating_sub(1));
            if min_x > max_x || min_y > max_y {
                continue;
            }
            let c0 = v0.color.to_array().map(|c| c as f32 / 255.0);
            let c1 = v1.color.to_array().map(|c| c as f32 / 255.0);
            let c2 = v2.color.to_array().map(|c| c as f32 / 255.0);
            for py in min_y..=max_y {
                let fy = py as f32 + 0.5;
                for px in min_x..=max_x {
                    let fx = px as f32 + 0.5;
                    let w0 = edge(v1.pos.x, v1.pos.y, v2.pos.x, v2.pos.y, fx, fy) * sign;
                    let w1 = edge(v2.pos.x, v2.pos.y, v0.pos.x, v0.pos.y, fx, fy) * sign;
                    let w2 = edge(v0.pos.x, v0.pos.y, v1.pos.x, v1.pos.y, fx, fy) * sign;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let (l0, l1, l2) = (w0 * inv, w1 * inv, w2 * inv);
                    let vc = [
                        c0[0] * l0 + c1[0] * l1 + c2[0] * l2,
                        c0[1] * l0 + c1[1] * l1 + c2[1] * l2,
                        c0[2] * l0 + c1[2] * l1 + c2[2] * l2,
                        c0[3] * l0 + c1[3] * l1 + c2[3] * l2,
                    ];
                    let tc = if let Some(t) = tex {
                        let u = v0.uv.x * l0 + v1.uv.x * l1 + v2.uv.x * l2;
                        let v = v0.uv.y * l0 + v1.uv.y * l1 + v2.uv.y * l2;
                        sample_tex(t, u, v)
                    } else {
                        [1.0, 1.0, 1.0, 1.0]
                    };
                    // Premultiplied sRGB blend matching egui's OpenGL/wgpu backend.
                    let sr = vc[0] * tc[0];
                    let sg = vc[1] * tc[1];
                    let sb = vc[2] * tc[2];
                    let sa = (vc[3] * tc[3]).clamp(0.0, 1.0);
                    let inv_a = 1.0 - sa;
                    let o = (py * w + px) * 4;
                    let dr = fb[o] as f32 / 255.0;
                    let dg = fb[o + 1] as f32 / 255.0;
                    let db = fb[o + 2] as f32 / 255.0;
                    fb[o] = ((sr + dr * inv_a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    fb[o + 1] = ((sg + dg * inv_a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    fb[o + 2] = ((sb + db * inv_a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    fb[o + 3] = 255;
                }
            }
        }
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    image::save_buffer(out_path, &fb, width, height, image::ColorType::Rgba8)?;
    println!(
        "Offscreen launcher screenshot saved: {}",
        out_path.display()
    );
    Ok(())
}

/// Opens the XenRust Xbox 360 Dashboard launcher.
pub fn run(initial_section: Option<&str>) -> Result<(), Box<dyn std::error::Error>> {
    let section_owned = initial_section.map(str::to_string);
    let logo = image::load_from_memory(LOGO_PNG)?.crop_imm(152, 145, 720, 720);
    let icon = logo
        .resize(64, 64, image::imageops::FilterType::Triangle)
        .to_rgba8();
    let viewport = egui::ViewportBuilder::default()
        .with_title("XenRust — Xbox 360 Native Port")
        .with_inner_size([1160.0, 760.0])
        .with_min_inner_size([920.0, 640.0])
        .with_resizable(true)
        .with_drag_and_drop(true)
        .with_icon(egui::IconData {
            width: icon.width(),
            height: icon.height(),
            rgba: icon.into_raw(),
        });
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "XenRust",
        options,
        Box::new(move |cc| {
            let (launcher, _) = build_launcher(&cc.egui_ctx, section_owned.as_deref(), 20.0)?;
            Ok(Box::new(launcher))
        }),
    )
    .map_err(|e| e.to_string().into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use xenrust_kernel::XboxLanguage;

    #[test]
    fn settings_survive_a_round_trip_and_build_the_run_command() {
        let jd = Game {
            title_id: 0x5553_08CD,
            path: r"D:\Juegos\JD2015.iso".into(),
        };
        let other = Game {
            title_id: 0x4D53_0001,
            path: r"D:\Mis juegos\Otro de Kinect.iso".into(),
        };
        let mut s = Settings {
            game: jd.path.clone(),
            games: vec![jd, other],
            dlc: r"D:\Juegos\DLC".into(),
            saves_dir: r"D:\PartidasXbox".into(),
            camera: CameraMode::Webcam,
            camera_index: 1,
            gpu_adapter: "NVIDIA GeForce GTX 1650".into(),
            gpu_backend: GpuBackendKind::Dx12,
            ..Settings::default()
        };
        s.game_langs.insert(0x5553_08CD, XboxLanguage::Spanish);
        assert_eq!(Settings::parse(&s.to_text()), s);
        let args = s.run_args(true, XboxLanguage::Spanish);
        assert!(args.contains(&"--webcam".to_string()));
        assert!(args.contains(&"--camera-index".to_string()));
        assert!(args.contains(&"1".to_string()));
        assert!(args.contains(&"--dlc".to_string()));
        assert!(args.contains(&"--saves".to_string()));
        assert!(args.contains(&r"D:\PartidasXbox".to_string()));
        assert!(args.contains(&"--lang".to_string()));
        assert!(args.contains(&"es".to_string()));
        // When the title does NOT support DLC, --dlc must be omitted!
        let no_dlc_args = s.run_args(false, XboxLanguage::English);
        assert!(!no_dlc_args.contains(&"--dlc".to_string()));
    }

    #[test]
    fn gpu_advisory_warns_about_igpu_and_vulkan() {
        let gpus = vec![
            GpuAdapterInfo {
                name: "NVIDIA GeForce GTX 1650".into(),
                backend: GpuBackendKind::Dx12,
                device_type: GpuDeviceKind::Discrete,
                vendor_id: 0x10DE,
                device_id: 0x1F99,
                driver: String::new(),
                supports_float32_filterable: true,
                supports_clamp_to_border: true,
            },
            GpuAdapterInfo {
                name: "Intel(R) UHD Graphics".into(),
                backend: GpuBackendKind::Dx12,
                device_type: GpuDeviceKind::Integrated,
                vendor_id: 0x8086,
                device_id: 0x9BC4,
                driver: String::new(),
                supports_float32_filterable: false,
                supports_clamp_to_border: true,
            },
        ];
        let dgpu = evaluate_gpu_advisory(
            "NVIDIA GeForce GTX 1650",
            GpuBackendKind::Dx12,
            PoseBackendPref::Auto,
            &gpus,
            UiLang::Es,
        );
        assert_eq!(dgpu.level, AdvisoryLevel::Good);
        assert!(!dgpu.problems.is_empty());

        let igpu = evaluate_gpu_advisory(
            "Intel(R) UHD Graphics",
            GpuBackendKind::Vulkan,
            PoseBackendPref::Auto,
            &gpus,
            UiLang::Es,
        );
        assert_eq!(igpu.level, AdvisoryLevel::Warning);
        assert!(igpu.problems.len() >= 4);
    }

    fn find_text_center(shapes: &[egui::epaint::ClippedShape], needle: &str) -> Option<egui::Pos2> {
        fn walk(shape: &egui::Shape, clip: Rect, needle: &str, exact: bool) -> Option<egui::Pos2> {
            match shape {
                egui::Shape::Text(t) => {
                    let matched = if exact {
                        t.galley.text().trim() == needle
                    } else {
                        t.galley.text().contains(needle)
                    };
                    if matched {
                        let r = Rect::from_min_size(t.pos, t.galley.size());
                        let center = r.center();
                        if clip.contains(center) {
                            return Some(center);
                        }
                    }
                    None
                }
                egui::Shape::Vec(v) => v.iter().find_map(|s| walk(s, clip, needle, exact)),
                _ => None,
            }
        }
        shapes
            .iter()
            .find_map(|cs| walk(&cs.shape, cs.clip_rect, needle, true))
            .or_else(|| {
                shapes
                    .iter()
                    .find_map(|cs| walk(&cs.shape, cs.clip_rect, needle, false))
            })
    }

    fn run_frame(
        ctx: &egui::Context,
        launcher: &mut Launcher,
        events: Vec<egui::Event>,
    ) -> egui::FullOutput {
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(1160.0, 760.0))),
            events,
            ..Default::default()
        };
        // Exact same path as `eframe::App::ui`: runs directly on `root_ui`.
        let mut out = ctx.run_ui(raw, |ui| {
            launcher.draw_ui(ui);
        });
        out.textures_delta.clear();
        out
    }

    fn click_text(ctx: &egui::Context, launcher: &mut Launcher, needle: &str) -> egui::Pos2 {
        let out = run_frame(ctx, launcher, Vec::new());
        let pos = find_text_center(&out.shapes, needle)
            .unwrap_or_else(|| panic!("could not find button text {needle:?} on screen"));
        let _ = run_frame(ctx, launcher, vec![egui::Event::PointerMoved(pos)]);
        let _ = run_frame(
            ctx,
            launcher,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        let _ = run_frame(
            ctx,
            launcher,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        let _ = run_frame(ctx, launcher, Vec::new());
        pos
    }

    #[test]
    fn all_launcher_buttons_receive_real_egui_clicks() {
        let ini_path = settings_path();
        let orig_ini = std::fs::read_to_string(&ini_path).ok();
        let ctx = egui::Context::default();
        let (mut launcher, _) = build_launcher(&ctx, Some("camera"), 20.0).expect("build launcher");
        // Stabilize layout over 2 warmup frames (as eframe does on startup).
        let _ = run_frame(&ctx, &mut launcher, Vec::new());
        let out = run_frame(&ctx, &mut launcher, Vec::new());

        // Verify the live preview button is visibly laid out inside the Camera card.
        let preview_pos = find_text_center(&out.shapes, "Abrir prueba en vivo")
            .expect("live preview button missing");
        let _ = run_frame(
            &ctx,
            &mut launcher,
            vec![egui::Event::PointerMoved(preview_pos)],
        );

        // 1. Camera card: `Reescanear USB` button must run hardware scan + show visible summary.
        assert_eq!(launcher.hardware_scan_count, 0);
        click_text(&ctx, &mut launcher, "Reescanear USB");
        assert_eq!(
            launcher.hardware_scan_count, 1,
            "`Reescanear USB` button click was not delivered!"
        );
        assert!(!launcher.last_scan_summary.is_empty());
        assert!(!launcher.status_msg.is_empty());

        // 2. Global notification banner dismiss (`×`) must clear status.
        click_text(&ctx, &mut launcher, "×");
        assert!(launcher.status_msg.is_empty());

        // 3. Top-right `Refrescar` button must also trigger scan.
        click_text(&ctx, &mut launcher, "Refrescar");
        assert_eq!(launcher.hardware_scan_count, 2);

        // 4. Sidebar navigation to Graphics + API + GPU card row click.
        click_text(&ctx, &mut launcher, "Gráficos y Pantalla");
        assert_eq!(launcher.section, Section::Graphics);
        click_text(&ctx, &mut launcher, "Vulkan");
        assert_eq!(launcher.settings.gpu_backend, GpuBackendKind::Vulkan);
        if let Some(first_gpu) = launcher.hardware.gpus.first().cloned() {
            click_text(&ctx, &mut launcher, &first_gpu.name);
            assert_eq!(launcher.settings.gpu_adapter, first_gpu.name);
        }

        // 5. Bottom-left EN / ES language toggle pills.
        click_text(&ctx, &mut launcher, "EN");
        assert_eq!(launcher.settings.ui_lang, UiLang::En);
        click_text(&ctx, &mut launcher, "ES");
        assert_eq!(launcher.settings.ui_lang, UiLang::Es);

        // 6. Avatar section + 3D turntable angle preset click.
        click_text(&ctx, &mut launcher, "Avatar Xbox 360");
        assert_eq!(launcher.section, Section::Avatar);
        click_text(&ctx, &mut launcher, "Espalda");
        assert!((launcher.avatar_yaw - 180.0).abs() < 1.0);

        // 7. Log section + Clear log button.
        click_text(&ctx, &mut launcher, "Registro (Log)");
        assert_eq!(launcher.section, Section::Log);
        click_text(&ctx, &mut launcher, "Limpiar");
        assert!(launcher.logs.lock().unwrap().is_empty());

        // 8. Top-right clickable `(X) Preparar` header pill + Library game selection.
        click_text(&ctx, &mut launcher, "Biblioteca");
        assert_eq!(launcher.section, Section::Library);
        if launcher.settings.games.len() >= 2 {
            let other = launcher
                .settings
                .games
                .iter()
                .find(|g| g.path != launcher.settings.game)
                .cloned()
                .unwrap();
            click_text(&ctx, &mut launcher, &other.name());
            assert_eq!(launcher.settings.game, other.path);
        }

        // Restore user's ini file untouched.
        if let Some(orig) = orig_ini {
            let _ = std::fs::write(&ini_path, orig);
        } else {
            let _ = std::fs::remove_file(&ini_path);
        }
    }

    #[test]
    fn a_game_that_fails_to_prepare_or_start_says_why() {
        let ctx = egui::Context::default();
        let (mut launcher, _) = build_launcher(&ctx, None, 20.0).expect("build launcher");
        *launcher.prepare.lock().unwrap() = Err("no linker".into());
        let _ = run_frame(&ctx, &mut launcher, Vec::new());
        let out = run_frame(&ctx, &mut launcher, Vec::new());
        assert!(find_text_center(&out.shapes, "no linker").is_some());

        // A second click while a game is being prepared starts nothing.
        *launcher.prepare.lock().unwrap() = Ok("step 1".into());
        let game = Game {
            title_id: 0,
            path: "no-such-game.iso".into(),
        };
        launcher.prepare(&game, &ctx);
        assert_eq!(*launcher.prepare.lock().unwrap(), Ok("step 1".into()));
        assert_eq!(launcher.error, "no linker");
        // A new try takes the old message away.
        *launcher.prepare.lock().unwrap() = Ok(String::new());
        assert!(launcher.begin_prepare());
        assert_eq!(launcher.error, "");

        // This test program doesn't know the option either, and ends with an error.
        let log = std::env::temp_dir().join(format!("xenrust_start_{}.log", std::process::id()));
        let text: String = (0..60).map(|i| format!("line {i}\n")).collect();
        std::fs::write(&log, text + "Error: no such disc\n\n").unwrap();
        let mut game = Command::new(std::env::current_exe().unwrap())
            .arg("--no-such-option")
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        game.wait().unwrap();
        launcher.started = Some((game, log.clone(), Instant::now()));
        let _ = run_frame(&ctx, &mut launcher, Vec::new());
        let out = run_frame(&ctx, &mut launcher, Vec::new());
        assert!(find_text_center(&out.shapes, "Error: no such disc").is_some());
        assert!(launcher.started.is_none());
        let logs = launcher.logs.lock().unwrap().join("\n");
        assert!(logs.contains("line 59") && !logs.contains("line 9\n"));
        std::fs::remove_file(log).unwrap();
    }
}

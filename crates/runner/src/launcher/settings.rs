//! Launcher persistent settings (`xenrust_launcher.ini`), backwards-compatible with previous
//! XenRust launcher files (`library`, `game`, `dlc`, `camera`) plus all new GPU, display,
//! language, saves, avatar, camera index, tracking backend, and developer options.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use xenrust_gpu::GpuBackendKind;
use xenrust_kernel::{AvatarBodyType, XboxLanguage};

use super::i18n::UiLang;
use crate::{TITLES, title};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CameraMode {
    #[default]
    Kinect,
    Webcam,
    None,
}

impl CameraMode {
    pub fn key(self) -> &'static str {
        match self {
            Self::Kinect => "kinect",
            Self::Webcam => "webcam",
            Self::None => "none",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "webcam" => Self::Webcam,
            "none" => Self::None,
            _ => Self::Kinect,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum PoseBackendPref {
    #[default]
    Auto,
    Igpu,
    Cpu2,
    Cpu4,
}

impl PoseBackendPref {
    pub fn env_value(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Igpu => "igpu",
            Self::Cpu2 => "cpu:2",
            Self::Cpu4 => "cpu:4",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "igpu" | "dml" => Self::Igpu,
            "cpu" | "cpu:2" => Self::Cpu2,
            "cpu:4" => Self::Cpu4,
            _ => Self::Auto,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ResolutionPref {
    #[default]
    Hd720,
    FullHd1080,
    Fullscreen,
}

impl ResolutionPref {
    pub fn key(self) -> &'static str {
        match self {
            Self::Hd720 => "1280x720",
            Self::FullHd1080 => "1920x1080",
            Self::Fullscreen => "fullscreen",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "1920x1080" | "1080p" => Self::FullHd1080,
            "fullscreen" | "borderless" => Self::Fullscreen,
            _ => Self::Hd720,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum PresentModePref {
    #[default]
    Auto,
    Mailbox,
    Fifo,
    Immediate,
}

impl PresentModePref {
    pub fn key(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Mailbox => "mailbox",
            Self::Fifo => "fifo",
            Self::Immediate => "immediate",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "mailbox" => Self::Mailbox,
            "fifo" | "vsync" => Self::Fifo,
            "immediate" | "off" => Self::Immediate,
            _ => Self::Auto,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ScalingPref {
    #[default]
    Linear,
    Nearest,
}

impl ScalingPref {
    pub fn key(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Nearest => "nearest",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "nearest" | "sharp" => Self::Nearest,
            _ => Self::Linear,
        }
    }
}

/// One game stored in the launcher's library.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Game {
    pub title_id: u32,
    pub path: String,
}

impl Game {
    /// Reads which title an ISO, a XEX or a folder with `default.xex` holds.
    pub fn identify(path: &Path) -> Option<Self> {
        let path = if path.is_dir() {
            path.join("default.xex")
        } else {
            path.to_path_buf()
        };
        let iso = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("iso"));
        let xex = if iso {
            xenrust_iso::Xdvdfs::open_file(&path)
                .ok()?
                .read_file("default.xex")
                .ok()?
        } else {
            std::fs::read(&path).ok()?
        };
        let header = xenrust_xex::XexHeader::parse(&xex).ok()?;
        Some(Self {
            title_id: header.execution_info?.title_id,
            path: path.display().to_string(),
        })
    }

    /// The title's name, or the file's for one XenRust has no entry for.
    pub fn name(&self) -> String {
        if let Some(t) = title(self.title_id) {
            return t.name.to_string();
        }
        let path = Path::new(&self.path);
        let named = if path.ends_with("default.xex") {
            path.parent().and_then(Path::file_name)
        } else {
            path.file_stem()
        };
        named.unwrap_or_default().to_string_lossy().into_owned()
    }
}

/// All persistent launcher settings.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Settings {
    pub games: Vec<Game>,
    pub game: String,
    pub dlc: String,
    pub saves_dir: String,
    pub camera: CameraMode,
    pub camera_index: u32,
    pub pose_backend: PoseBackendPref,
    pub ui_lang: UiLang,
    /// Per-title selected Xbox 360 language (`title_id -> XboxLanguage`).
    pub game_langs: BTreeMap<u32, XboxLanguage>,
    /// `"auto"`, `"discrete"`, `"integrated"`, or a specific GPU adapter name.
    pub gpu_adapter: String,
    pub gpu_backend: GpuBackendKind,
    pub resolution: ResolutionPref,
    pub present_mode: PresentModePref,
    pub scaling: ScalingPref,
    /// User-uploaded Xbox 360 avatar file (`.xavatar`, `.bin`, STFS profile, `.xav`).
    pub avatar_path: String,
    pub avatar_name: String,
    pub avatar_body: AvatarBodyType,
    pub avatar_skin: u32,
    pub avatar_hair: u32,
    pub avatar_shirt: u32,
    pub avatar_trousers: u32,
    pub avatar_shoes: u32,
    /// Developer / Advanced options.
    pub dev_trace: bool,
    pub dev_fake_player: bool,
    pub dev_fake_script: String,
    pub dev_dump_shaders: bool,
    pub dev_dump_frames: bool,
    pub dev_extra_env: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            games: Vec::new(),
            game: String::new(),
            dlc: String::new(),
            saves_dir: String::new(),
            camera: CameraMode::Kinect,
            camera_index: 0,
            pose_backend: PoseBackendPref::Auto,
            ui_lang: UiLang::Es,
            game_langs: BTreeMap::new(),
            gpu_adapter: "auto".into(),
            gpu_backend: GpuBackendKind::Auto,
            resolution: ResolutionPref::Hd720,
            present_mode: PresentModePref::Auto,
            scaling: ScalingPref::Linear,
            avatar_path: String::new(),
            avatar_name: "Jugador 360".into(),
            avatar_body: AvatarBodyType::Male,
            avatar_skin: 0xC9_8F6B,
            avatar_hair: 0x3B_2A1E,
            avatar_shirt: 0x3D_6FB8,
            avatar_trousers: 0x3A_3D48,
            avatar_shoes: 0xD8_D8D8,
            dev_trace: false,
            dev_fake_player: false,
            dev_fake_script: "1".into(),
            dev_dump_shaders: false,
            dev_dump_frames: false,
            dev_extra_env: String::new(),
        }
    }
}

impl Settings {
    pub fn parse(text: &str) -> Self {
        let mut s = Self::default();
        let parse_hex = |v: &str| u32::from_str_radix(v.trim().trim_start_matches('#'), 16).ok();
        let parse_bool = |v: &str| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        };
        for (key, value) in text.lines().filter_map(|l| l.split_once('=')) {
            let k = key.trim();
            let v = value.trim();
            if let Some(hex_tid) = k.strip_prefix("game_lang.") {
                if let Ok(tid) = u32::from_str_radix(hex_tid, 16)
                    && let Some(lang) = XboxLanguage::parse(v)
                {
                    s.game_langs.insert(tid, lang);
                }
                continue;
            }
            match k {
                "game" => s.game = v.to_string(),
                "library" => {
                    if let Some((id, path)) = v.split_once(' ')
                        && let Ok(title_id) = u32::from_str_radix(id, 16)
                    {
                        s.games.push(Game {
                            title_id,
                            path: path.to_string(),
                        });
                    }
                }
                "dlc" => s.dlc = v.to_string(),
                "saves_dir" => s.saves_dir = v.to_string(),
                "camera" => s.camera = CameraMode::parse(v),
                "camera_index" => s.camera_index = v.parse().unwrap_or(0),
                "pose_backend" => s.pose_backend = PoseBackendPref::parse(v),
                "ui_lang" => s.ui_lang = UiLang::parse(v),
                "gpu_adapter" if !v.is_empty() => s.gpu_adapter = v.to_string(),
                "gpu_backend" => s.gpu_backend = GpuBackendKind::parse(v),
                "resolution" => s.resolution = ResolutionPref::parse(v),
                "present_mode" => s.present_mode = PresentModePref::parse(v),
                "scaling" => s.scaling = ScalingPref::parse(v),
                "avatar_path" => s.avatar_path = v.to_string(),
                "avatar_name" if !v.is_empty() => s.avatar_name = v.to_string(),
                "avatar_body" => s.avatar_body = AvatarBodyType::parse(v),
                "avatar_skin" => {
                    if let Some(c) = parse_hex(v) {
                        s.avatar_skin = c & 0xFF_FFFF;
                    }
                }
                "avatar_hair" => {
                    if let Some(c) = parse_hex(v) {
                        s.avatar_hair = c & 0xFF_FFFF;
                    }
                }
                "avatar_shirt" => {
                    if let Some(c) = parse_hex(v) {
                        s.avatar_shirt = c & 0xFF_FFFF;
                    }
                }
                "avatar_trousers" => {
                    if let Some(c) = parse_hex(v) {
                        s.avatar_trousers = c & 0xFF_FFFF;
                    }
                }
                "avatar_shoes" => {
                    if let Some(c) = parse_hex(v) {
                        s.avatar_shoes = c & 0xFF_FFFF;
                    }
                }
                "dev_trace" => s.dev_trace = parse_bool(v),
                "dev_fake_player" => s.dev_fake_player = parse_bool(v),
                "dev_fake_script" => s.dev_fake_script = v.to_string(),
                "dev_dump_shaders" => s.dev_dump_shaders = parse_bool(v),
                "dev_dump_frames" => s.dev_dump_frames = parse_bool(v),
                "dev_extra_env" => s.dev_extra_env = v.to_string(),
                _ => {}
            }
        }
        s
    }

    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for g in &self.games {
            out.push_str(&format!("library={:08X} {}\n", g.title_id, g.path));
        }
        out.push_str(&format!("game={}\n", self.game));
        out.push_str(&format!("dlc={}\n", self.dlc));
        out.push_str(&format!("saves_dir={}\n", self.saves_dir));
        out.push_str(&format!("camera={}\n", self.camera.key()));
        out.push_str(&format!("camera_index={}\n", self.camera_index));
        out.push_str(&format!("pose_backend={}\n", self.pose_backend.env_value()));
        out.push_str(&format!("ui_lang={}\n", self.ui_lang.key()));
        for (tid, lang) in &self.game_langs {
            out.push_str(&format!("game_lang.{tid:08X}={}\n", lang.code()));
        }
        out.push_str(&format!("gpu_adapter={}\n", self.gpu_adapter));
        out.push_str(&format!("gpu_backend={}\n", self.gpu_backend.key()));
        out.push_str(&format!("resolution={}\n", self.resolution.key()));
        out.push_str(&format!("present_mode={}\n", self.present_mode.key()));
        out.push_str(&format!("scaling={}\n", self.scaling.key()));
        out.push_str(&format!("avatar_path={}\n", self.avatar_path));
        out.push_str(&format!("avatar_name={}\n", self.avatar_name));
        out.push_str(&format!("avatar_body={}\n", self.avatar_body.key()));
        out.push_str(&format!("avatar_skin=#{:06X}\n", self.avatar_skin));
        out.push_str(&format!("avatar_hair=#{:06X}\n", self.avatar_hair));
        out.push_str(&format!("avatar_shirt=#{:06X}\n", self.avatar_shirt));
        out.push_str(&format!("avatar_trousers=#{:06X}\n", self.avatar_trousers));
        out.push_str(&format!("avatar_shoes=#{:06X}\n", self.avatar_shoes));
        out.push_str(&format!("dev_trace={}\n", self.dev_trace));
        out.push_str(&format!("dev_fake_player={}\n", self.dev_fake_player));
        out.push_str(&format!("dev_fake_script={}\n", self.dev_fake_script));
        out.push_str(&format!("dev_dump_shaders={}\n", self.dev_dump_shaders));
        out.push_str(&format!("dev_dump_frames={}\n", self.dev_dump_frames));
        out.push_str(&format!("dev_extra_env={}\n", self.dev_extra_env));
        out
    }

    pub fn chosen(&self) -> Option<&Game> {
        self.games.iter().find(|g| g.path == self.game)
    }

    pub fn add(&mut self, game: Game) {
        self.game.clone_from(&game.path);
        if self.chosen().is_none() {
            self.games.push(game);
        }
    }

    pub fn remove_chosen(&mut self) {
        self.games.retain(|g| g.path != self.game);
        self.game = self.games.first().map_or(String::new(), |g| g.path.clone());
    }

    /// Returns the currently selected language for `title_id`, constrained to `available` if non-empty.
    pub fn selected_language(&self, title_id: u32, available: &[XboxLanguage]) -> XboxLanguage {
        if let Some(&saved) = self.game_langs.get(&title_id)
            && (available.is_empty() || available.contains(&saved))
        {
            return saved;
        }
        // Prefer UI language if supported by the ISO, else English, else first available.
        let preferred = if self.ui_lang.is_es() {
            XboxLanguage::Spanish
        } else {
            XboxLanguage::English
        };
        if available.contains(&preferred) {
            preferred
        } else if available.contains(&XboxLanguage::English) {
            XboxLanguage::English
        } else {
            available.first().copied().unwrap_or(XboxLanguage::English)
        }
    }

    /// Effective saves directory: user's chosen path, or `saves/` beside the executable.
    pub fn effective_saves_dir(&self) -> PathBuf {
        if !self.saves_dir.trim().is_empty() {
            return PathBuf::from(self.saves_dir.trim());
        }
        std::env::current_exe()
            .unwrap_or_default()
            .with_file_name("saves")
    }

    /// Builds the `run` CLI arguments passed to the native game executable.
    pub fn run_args(&self, supports_dlc: bool, game_lang: XboxLanguage) -> Vec<String> {
        let mut args = vec!["run".to_string(), self.game.clone(), "--window".to_string()];
        match self.camera {
            CameraMode::Kinect => args.push("--kinect".into()),
            CameraMode::Webcam => args.push("--webcam".into()),
            CameraMode::None => {}
        }
        // For the Kinect too: without one the game takes the webcam.
        if self.camera != CameraMode::None && self.camera_index > 0 {
            args.extend(["--camera-index".into(), self.camera_index.to_string()]);
        }
        if supports_dlc && !self.dlc.is_empty() {
            args.extend(["--dlc".to_string(), self.dlc.clone()]);
        }
        if !self.saves_dir.trim().is_empty() {
            args.extend(["--saves".to_string(), self.saves_dir.trim().to_string()]);
        }
        args.extend(["--lang".to_string(), game_lang.code().to_string()]);
        if !self.avatar_path.trim().is_empty() && Path::new(self.avatar_path.trim()).is_file() {
            args.extend(["--avatar".to_string(), self.avatar_path.trim().to_string()]);
        }
        match self.resolution {
            ResolutionPref::Hd720 => {}
            ResolutionPref::FullHd1080 => {
                args.extend([
                    "--width".into(),
                    "1920".into(),
                    "--height".into(),
                    "1080".into(),
                ]);
            }
            ResolutionPref::Fullscreen => args.push("--fullscreen".into()),
        }
        if self.dev_trace {
            args.push("--trace".into());
        }
        if self.dev_dump_shaders {
            args.extend(["--dump-shaders".into(), "generated/shaders".into()]);
        }
        if self.dev_dump_frames {
            args.extend(["--dump-frames".into(), "generated/draws".into()]);
        }
        args
    }

    /// Environment variable overrides applied to the launched game process.
    pub fn launch_env(&self) -> Vec<(String, String)> {
        let mut envs = Vec::new();
        if !self.gpu_adapter.is_empty() && self.gpu_adapter != "auto" {
            envs.push(("XENRUST_GPU".into(), self.gpu_adapter.clone()));
        }
        if self.gpu_backend != GpuBackendKind::Auto {
            envs.push((
                "XENRUST_GPU_BACKEND".into(),
                self.gpu_backend.key().to_string(),
            ));
        }
        if self.present_mode != PresentModePref::Auto {
            envs.push((
                "XENRUST_PRESENT_MODE".into(),
                self.present_mode.key().to_string(),
            ));
        }
        if self.scaling != ScalingPref::Linear {
            envs.push(("XENRUST_SCALING".into(), self.scaling.key().to_string()));
        }
        if self.pose_backend != PoseBackendPref::Auto {
            envs.push((
                "XENRUST_POSE_BACKEND".into(),
                self.pose_backend.env_value().to_string(),
            ));
        }
        if self.dev_fake_player {
            let val = if self.dev_fake_script.trim().is_empty() {
                "1".to_string()
            } else {
                self.dev_fake_script.trim().to_string()
            };
            envs.push(("XENRUST_FAKE_PLAYER".into(), val));
        }
        for pair in self.dev_extra_env.split([';', '\n']) {
            if let Some((k, v)) = pair.split_once('=') {
                let k = k.trim();
                let v = v.trim();
                if !k.is_empty() {
                    envs.push((k.to_string(), v.to_string()));
                }
            }
        }
        envs
    }
}

/// The games of `TITLES` at their usual place next to the source tree.
pub fn known_games(source_dir: &str) -> Vec<Game> {
    TITLES
        .iter()
        .filter_map(|t| std::fs::canonicalize(Path::new(source_dir).join(t.default_path)).ok())
        .filter_map(|p| Game::identify(Path::new(p.to_str()?.trim_start_matches(r"\\?\"))))
        .collect()
}

/// Whether `path` is something `run` can start: an ISO, a XEX, or a folder with `default.xex`.
pub fn is_game(path: &Path) -> bool {
    if path.is_dir() {
        return path.join("default.xex").is_file();
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    path.is_file() && (ext.eq_ignore_ascii_case("iso") || ext.eq_ignore_ascii_case("xex"))
}

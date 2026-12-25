//! Individual right-hand sections of the XenRust Xbox 360 Dashboard launcher:
//! Library (Hero Banner + System Health Check + Game List + ISO Languages + Saves & Cache),
//! DLC (gated per-game), Xbox 360 Avatar, Camera & Tracking, Graphics & Display, Controls,
//! Developer / Advanced, and Log Console.

use std::path::Path;

use eframe::egui::{
    self, Color32, CornerRadius, Rect, RichText, Sense, Stroke, StrokeKind, Ui, pos2, vec2,
};
use xenrust_gpu::{GpuBackendKind, GpuDeviceKind};
use xenrust_kernel::AvatarBodyType;

use crate::game_probe::GameCapabilities;

use super::settings::{
    CameraMode, PoseBackendPref, PresentModePref, ResolutionPref, ScalingPref, is_game,
};
use super::theme::{
    CARD_BG_ALT, CARD_BORDER, ERR_RED, RUST_ORANGE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
    WARN_AMBER, XBOX_BLUE, XBOX_DARK_GREEN, XBOX_GREEN, XBOX_LIME, XBOX_YELLOW, badge,
    paint_procedural_xbox_cover, paint_xbox_face_button, paint_xbox_ring_of_light,
    secondary_button, section_card, warn_button, xbox_button, xbox_card,
};
use super::{
    AdvisoryLevel, Launcher, Section, evaluate_gpu_advisory, format_bytes, native_exe,
    pick_avatar_file, pick_folder, pick_game_file, save_avatar_file,
};

// =================================================================================================
// 1. LIBRARY (Hero Banner, System Health Check, Games, ISO Languages, Saves Folder & Pipeline Cache)
// =================================================================================================
pub fn draw_library(app: &mut Launcher, ui: &mut Ui, ctx: &egui::Context, caps: &GameCapabilities) {
    let lang = app.settings.ui_lang;
    let chosen = app.settings.chosen().cloned();
    let preparing = app
        .prepare
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();

    // --- Hero Banner for the selected Xbox 360 title (Idea #7) ---
    if let Some(game) = &chosen {
        let cover_tex = app.cover_for(ctx, game.title_id);
        let ready = native_exe(game.title_id).is_some() && is_game(Path::new(&game.path));
        let cur_lang = app
            .settings
            .selected_language(game.title_id, &caps.languages);

        xbox_card(
            ui,
            Some(if ready { XBOX_LIME } else { RUST_ORANGE }),
            |ui| {
                ui.horizontal(|ui| {
                    // Cover art box (custom PNG from assets/covers/<TITLEID>.png or Xbox 360 procedural).
                    let (cover_rect, _) =
                        ui.allocate_exact_size(vec2(108.0, 140.0), Sense::hover());
                    if let Some(tex) = &cover_tex {
                        egui::Image::new(tex)
                            .corner_radius(CornerRadius::same(8))
                            .paint_at(ui, cover_rect);
                        ui.painter().rect_stroke(
                            cover_rect,
                            CornerRadius::same(8),
                            Stroke::new(1.4, XBOX_GREEN),
                            StrokeKind::Inside,
                        );
                    } else {
                        paint_procedural_xbox_cover(
                            ui,
                            cover_rect,
                            &game.name(),
                            game.title_id,
                            game.title_id == 0x4D53_08C9,
                        );
                    }

                    ui.add_space(12.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 5.0;
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(game.name())
                                    .size(22.0)
                                    .strong()
                                    .color(Color32::WHITE),
                            );
                            ui.add_space(6.0);
                            badge(
                                ui,
                                &format!("ID {:08X}", game.title_id),
                                TEXT_PRIMARY,
                                Color32::from_rgb(0x1C, 0x2A, 0x22),
                            );
                        });

                        // Capability & status badges row.
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = vec2(6.0, 5.0);
                            if !is_game(Path::new(&game.path)) {
                                badge(
                                    ui,
                                    lang.t("ARCHIVO NO ENCONTRADO", "FILE MISSING"),
                                    ERR_RED,
                                    Color32::from_rgb(0x3D, 0x15, 0x15),
                                );
                            } else if ready {
                                badge(
                                    ui,
                                    lang.t("NATIVO LISTO", "NATIVE READY"),
                                    XBOX_LIME,
                                    XBOX_DARK_GREEN,
                                );
                            } else {
                                badge(
                                    ui,
                                    lang.t("SIN PREPARAR", "NOT PREPARED"),
                                    WARN_AMBER,
                                    Color32::from_rgb(0x3D, 0x29, 0x0E),
                                );
                            }

                            if caps.supports_dlc {
                                badge(
                                    ui,
                                    &format!(
                                        "{} ({})",
                                        lang.t("DLC Compatible", "DLC Supported"),
                                        app.dlc_names.len()
                                    ),
                                    XBOX_LIME,
                                    XBOX_DARK_GREEN,
                                );
                            } else {
                                badge(
                                    ui,
                                    lang.t("Sin soporte DLC", "No DLC Support"),
                                    TEXT_MUTED,
                                    Color32::from_rgb(0x1B, 0x24, 0x20),
                                );
                            }

                            if caps.uses_avatars {
                                badge(
                                    ui,
                                    lang.t("Usa Avatar Xbox 360", "Uses Xbox 360 Avatar"),
                                    XBOX_BLUE,
                                    Color32::from_rgb(0x13, 0x2A, 0x3F),
                                );
                            }

                            badge(
                                ui,
                                &format!(
                                    "{}: {}",
                                    lang.t("Idiomas en ISO", "ISO Languages"),
                                    caps.languages.len()
                                ),
                                TEXT_PRIMARY,
                                Color32::from_rgb(0x1E, 0x2E, 0x26),
                            );
                        });

                        ui.add(
                            egui::Label::new(
                                RichText::new(&game.path)
                                    .monospace()
                                    .size(11.0)
                                    .color(TEXT_MUTED),
                            )
                            .truncate(),
                        );

                        // Quick inline game language selector right on the Hero banner!
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(lang.t("Idioma al iniciar:", "Launch language:"))
                                    .size(12.2)
                                    .strong()
                                    .color(TEXT_SECONDARY),
                            );
                            egui::ComboBox::from_id_salt("hero_game_lang")
                                .width(200.0)
                                .selected_text(cur_lang.label(lang.is_es()))
                                .show_ui(ui, |ui| {
                                    for &l in &caps.languages {
                                        if ui
                                            .selectable_label(cur_lang == l, l.label(lang.is_es()))
                                            .clicked()
                                        {
                                            app.settings.game_langs.insert(game.title_id, l);
                                            app.save_settings();
                                        }
                                    }
                                });
                            ui.label(
                                RichText::new(&caps.language_source)
                                    .size(11.0)
                                    .color(TEXT_MUTED),
                            );
                        });

                        // Action shortcuts on Hero card.
                        ui.horizontal(|ui| {
                            match &preparing {
                                Ok(step) if !step.is_empty() => {
                                    ui.spinner();
                                    ui.label(RichText::new(step).size(12.0).color(XBOX_LIME));
                                }
                                _ if !ready && is_game(Path::new(&game.path)) => {
                                    // Drawn first, outside the guard, so it shows when not clicked.
                                    let prepare = xbox_button(
                                        ui,
                                        lang.t(
                                            "Preparar ejecutable nativo",
                                            "Prepare native executable",
                                        ),
                                    )
                                    .clicked();
                                    if prepare {
                                        app.prepare(game, ctx);
                                    }
                                }
                                _ => {}
                            }
                            if caps.uses_avatars
                                && secondary_button(
                                    ui,
                                    lang.t("Configurar Avatar 360", "Configure 360 Avatar"),
                                )
                                .clicked()
                            {
                                app.section = Section::Avatar;
                            }
                            if caps.supports_dlc
                                && secondary_button(ui, lang.t("Gestionar DLC", "Manage DLC"))
                                    .clicked()
                            {
                                app.section = Section::Dlc;
                            }
                        });
                    });
                });
            },
        );
    }

    // --- System Health Check strip (Idea #1) ---
    section_card(
        ui,
        lang.t("Estado del entorno (System Check)", "Environment Health (System Check)"),
        Some(lang.t(
            "Verificación automática de dependencias, sensor Kinect, audio XMA2 y caché de shaders.",
            "Automatic check of ONNX models, Kinect sensor, XMA2 audio DLLs, and shader pipeline cache.",
        )),
        XBOX_GREEN,
        |ui| {
            let h = &app.health;
            let cache_txt = match h.pipeline_cache_bytes {
                Some(b) => format!("OK ({})", format_bytes(b)),
                None => lang.t("Sin caché", "Cold").into(),
            };
            let items: [(&str, bool, String); 5] = [
                (
                    lang.t("Modelos ONNX", "ONNX Models"),
                    h.models_ok,
                    if h.models_ok { "OK".into() } else { lang.t("Faltan", "Missing").into() },
                ),
                (
                    lang.t("Audio FFmpeg", "FFmpeg Audio"),
                    h.ffmpeg_ok,
                    if h.ffmpeg_ok { "XMA2 OK".into() } else { lang.t("Opcional", "Optional").into() },
                ),
                (
                    "Kinect 360 USB",
                    h.kinect_usb,
                    if h.kinect_usb {
                        lang.t("Conectado", "Connected").into()
                    } else {
                        lang.t("No conectado", "Not found").into()
                    },
                ),
                (
                    lang.t("Binario nativo", "Native Exe"),
                    h.native_exe_ok,
                    if h.native_exe_ok {
                        lang.t("Listo", "Ready").into()
                    } else {
                        lang.t("Pendiente", "Pending").into()
                    },
                ),
                (
                    lang.t("Caché GPU", "GPU Cache"),
                    h.pipeline_cache_bytes.is_some(),
                    cache_txt,
                ),
            ];

            ui.columns(5, |cols| {
                for (col, (name, ok, val)) in cols.iter_mut().zip(items) {
                    let (fg, bg) = if ok {
                        (XBOX_LIME, Color32::from_rgba_unmultiplied(0x16, 0x35, 0x1A, 190))
                    } else {
                        (WARN_AMBER, Color32::from_rgba_unmultiplied(0x36, 0x26, 0x10, 170))
                    };
                    let resp = egui::Frame::NONE
                        .fill(bg)
                        .stroke(Stroke::new(0.8, fg.linear_multiply(0.55)))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(egui::Margin::symmetric(8, 6))
                        .show(col, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                let (dr, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                                ui.painter().circle_filled(dr.center(), 3.6, fg);
                                ui.label(RichText::new(name).size(10.8).color(TEXT_SECONDARY));
                            });
                            ui.label(RichText::new(val).size(12.0).strong().color(fg));
                        })
                        .response;
                    if name == lang.t("Modelos ONNX", "ONNX Models") {
                        resp.on_hover_text(&h.models_path);
                    }
                }
            });
        },
    );

    // --- Two-column bottom area: Games List + Saves / Progress & Cache Folder ---
    ui.columns(2, |cols| {
        // Left: Games Library list.
        section_card(
            &mut cols[0],
            lang.t("Mis juegos", "My Games"),
            Some(lang.t(
                "Agrega archivos .iso, default.xex o carpetas completas.",
                "Add .iso images, default.xex files, or extracted game folders.",
            )),
            XBOX_LIME,
            |ui| {
                if app.settings.games.is_empty() {
                    ui.label(
                        RichText::new(lang.t(
                            "No hay juegos todavía. Arrastra un ISO o pulsa Agregar.",
                            "No games yet. Drag an ISO here or click Add.",
                        ))
                        .color(TEXT_MUTED),
                    );
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt("library_games_list")
                        .max_height(155.0)
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 5.0;
                            let games = app.settings.games.clone();
                            for g in games {
                                let row_id = g.path.clone();
                                ui.push_id(row_id, |ui| {
                                    let selected = app.settings.game == g.path;
                                    let exists = is_game(Path::new(&g.path));
                                    let built = native_exe(g.title_id).is_some();
                                    let (st_txt, st_col) = if !exists {
                                        (lang.t("Falta", "Missing"), ERR_RED)
                                    } else if built {
                                        (lang.t("Listo", "Ready"), XBOX_LIME)
                                    } else {
                                        (lang.t("Preparar", "Prepare"), WARN_AMBER)
                                    };
                                    let fill = if selected {
                                        Color32::from_rgba_unmultiplied(0x1E, 0x45, 0x22, 220)
                                    } else {
                                        CARD_BG_ALT
                                    };
                                    let stroke = if selected {
                                        Stroke::new(1.2, XBOX_GREEN)
                                    } else {
                                        Stroke::new(0.8, CARD_BORDER)
                                    };
                                    let resp = egui::Frame::NONE
                                        .fill(fill)
                                        .stroke(stroke)
                                        .corner_radius(CornerRadius::same(7))
                                        .inner_margin(egui::Margin::symmetric(10, 7))
                                        .show(ui, |ui| {
                                            ui.set_width(ui.available_width());
                                            ui.horizontal(|ui| {
                                                ui.vertical(|ui| {
                                                    ui.spacing_mut().item_spacing.y = 1.0;
                                                    ui.label(
                                                        RichText::new(g.name())
                                                            .size(13.5)
                                                            .strong()
                                                            .color(Color32::WHITE),
                                                    );
                                                    ui.label(
                                                        RichText::new(format!("{:08X}", g.title_id))
                                                            .monospace()
                                                            .size(10.5)
                                                            .color(TEXT_MUTED),
                                                    );
                                                });
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(egui::Align::Center),
                                                    |ui| {
                                                        badge(
                                                            ui,
                                                            st_txt,
                                                            st_col,
                                                            Color32::from_rgba_unmultiplied(
                                                                st_col.r(),
                                                                st_col.g(),
                                                                st_col.b(),
                                                                28,
                                                            ),
                                                        );
                                                    },
                                                );
                                            });
                                        })
                                        .response
                                        .interact(Sense::click())
                                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                                        .on_hover_text(&g.path);
                                    if resp.clicked() {
                                        app.settings.game = g.path;
                                        app.error.clear();
                                        app.save_settings();
                                    }
                                });
                            }
                        });
                }

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    if xbox_button(ui, lang.t("+ ISO / XEX", "+ ISO / XEX")).clicked()
                        && let Some(p) = pick_game_file()
                    {
                        app.add_game(&p);
                    }
                    if secondary_button(ui, lang.t("+ Carpeta", "+ Folder")).clicked()
                        && let Some(p) = pick_folder(lang.t(
                            "Carpeta del juego (con default.xex)",
                            "Game folder (with default.xex)",
                        ))
                    {
                        app.add_game(&p);
                    }
                    if chosen.is_some()
                        && warn_button(ui, lang.t("Quitar", "Remove")).clicked()
                    {
                        app.settings.remove_chosen();
                        app.save_settings();
                    }
                });
            },
        );

        // Right: Saves / Progress Folder & Pipeline Cache right inside Library! (User request + Idea #3)
        section_card(
            &mut cols[1],
            lang.t("Progreso, partidas y caché", "Saves, Progress & Cache"),
            Some(lang.t(
                "Elige dónde se guarda tu progreso de Xbox 360, crea respaldos y administra el caché de shaders.",
                "Choose where your Xbox 360 game progress is saved, create backups, and manage shader cache.",
            )),
            XBOX_GREEN,
            |ui| {
                let effective_saves = app.settings.effective_saves_dir();
                ui.label(
                    RichText::new(lang.t("Carpeta de guardado activa:", "Active saves folder:"))
                        .size(11.8)
                        .strong()
                        .color(TEXT_SECONDARY),
                );
                egui::Frame::NONE
                    .fill(Color32::from_rgb(0x0D, 0x15, 0x12))
                    .stroke(Stroke::new(0.8, CARD_BORDER))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.add(
                            egui::Label::new(
                                RichText::new(effective_saves.display().to_string())
                                    .monospace()
                                    .size(11.2)
                                    .color(TEXT_PRIMARY),
                            )
                            .truncate(),
                        );
                    });

                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    if xbox_button(ui, lang.t("Elegir carpeta de progreso", "Choose saves folder"))
                        .clicked()
                        && let Some(p) = pick_folder(lang.t(
                            "Selecciona dónde guardar tus partidas y progreso",
                            "Select where to store game saves and progress",
                        ))
                    {
                        app.settings.saves_dir = p.display().to_string();
                        app.status_msg = lang
                            .t("Carpeta de progreso actualizada.", "Saves folder updated.")
                            .into();
                        app.save_settings();
                    }
                    if !app.settings.saves_dir.is_empty()
                        && secondary_button(ui, lang.t("Por defecto", "Reset default")).clicked()
                    {
                        app.settings.saves_dir.clear();
                        app.status_msg = lang
                            .t("Carpeta de progreso restablecida.", "Saves folder reset to default.")
                            .into();
                        app.save_settings();
                    }
                    if secondary_button(ui, lang.t("Abrir carpeta", "Open folder")).clicked() {
                        app.open_folder(&effective_saves);
                    }
                    if let Some(g) = &chosen
                        && secondary_button(ui, lang.t("Respaldar partidas", "Backup saves"))
                            .clicked()
                    {
                        app.backup_saves(g.title_id);
                    }
                });

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(4.0);

                // Pipeline cache row (Idea #3).
                if let Some(g) = &chosen {
                    let cache_label = match app.health.pipeline_cache_bytes {
                        Some(b) => format!(
                            "pipelines/{:08X}.bin  ({})",
                            g.title_id,
                            format_bytes(b)
                        ),
                        None => format!(
                            "pipelines/{:08X}.bin  ({})",
                            g.title_id,
                            lang.t("se creará al jugar", "created on first run")
                        ),
                    };
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(lang.t("Caché de pipelines:", "Pipeline cache:"))
                                .size(11.8)
                                .strong()
                                .color(TEXT_SECONDARY),
                        );
                        ui.label(
                            RichText::new(cache_label)
                                .monospace()
                                .size(11.2)
                                .color(TEXT_PRIMARY),
                        );
                    });
                    if app.health.pipeline_cache_bytes.is_some()
                        && warn_button(ui, lang.t("Limpiar caché de shaders", "Clear shader cache"))
                            .clicked()
                    {
                        app.clear_pipeline_cache(g.title_id);
                    }
                }
            },
        );
    });
}

// =================================================================================================
// 2. DLC (ONLY active when selected game supports DLC!)
// =================================================================================================
pub fn draw_dlc(app: &mut Launcher, ui: &mut Ui, ctx: &egui::Context, caps: &GameCapabilities) {
    let lang = app.settings.ui_lang;
    if !caps.supports_dlc {
        section_card(
            ui,
            lang.t(
                "DLC no disponible para este juego",
                "DLC unavailable for this game",
            ),
            Some(&caps.dlc_reason),
            TEXT_MUTED,
            |ui| {
                ui.label(
                    RichText::new(lang.t(
                        "Selecciona en la Biblioteca un juego con soporte de paquetes Xbox 360 STFS (por ejemplo, Just Dance 2015 o Kinect Sports) para activar esta sección.",
                        "Select a title with Xbox 360 STFS DLC support (such as Just Dance 2015 or Kinect Sports) to enable this section.",
                    ))
                    .color(TEXT_SECONDARY),
                );
            },
        );
        return;
    }

    let unzipping = app.unzip.lock().unwrap_or_else(|e| e.into_inner()).clone();
    section_card(
        ui,
        lang.t(
            "Carpeta de contenido descargable (STFS / .zip)",
            "Downloadable Content Folder (STFS / .zip)",
        ),
        Some(&caps.dlc_reason),
        XBOX_LIME,
        |ui| {
            let dlc_path = if app.settings.dlc.is_empty() {
                lang.t(
                    "Sin carpeta de DLC configurada (opcional)",
                    "No DLC folder selected (optional)",
                )
            } else {
                app.settings.dlc.as_str()
            };
            egui::Frame::NONE
                .fill(Color32::from_rgb(0x0D, 0x15, 0x12))
                .stroke(Stroke::new(0.8, CARD_BORDER))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.add(
                        egui::Label::new(RichText::new(dlc_path).monospace().size(11.8).color(
                            if app.settings.dlc.is_empty() {
                                TEXT_MUTED
                            } else {
                                TEXT_PRIMARY
                            },
                        ))
                        .truncate(),
                    );
                });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if xbox_button(ui, lang.t("Elegir carpeta DLC", "Choose DLC folder")).clicked()
                    && let Some(p) = pick_folder(lang.t(
                        "Carpeta con paquetes DLC de Xbox 360 o archivos .zip",
                        "Folder containing Xbox 360 DLC packages or .zip files",
                    ))
                {
                    app.settings.dlc = p.display().to_string();
                    app.save_settings();
                }
                if !app.settings.dlc.is_empty() {
                    if secondary_button(ui, lang.t("Abrir carpeta", "Open folder")).clicked() {
                        let p = std::path::PathBuf::from(&app.settings.dlc);
                        app.open_folder(&p);
                    }
                    if warn_button(ui, lang.t("Quitar", "Clear")).clicked() {
                        app.settings.dlc.clear();
                        app.status_msg = lang
                            .t("Carpeta DLC desvinculada.", "DLC folder cleared.")
                            .into();
                        app.save_settings();
                    }
                }
            });

            if !unzipping.is_empty() {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(RichText::new(&unzipping).color(XBOX_LIME).strong());
                });
            } else if !app.zips.is_empty() {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    badge(
                        ui,
                        &format!(
                            "{} {}",
                            app.zips.len(),
                            lang.t(".zip sin extraer", "unextracted .zip")
                        ),
                        WARN_AMBER,
                        Color32::from_rgb(0x3D, 0x29, 0x0E),
                    );
                    if xbox_button(ui, lang.t("Extraer todos los .zip", "Extract all .zip"))
                        .clicked()
                    {
                        app.error.clear();
                        app.extract_zips(ctx);
                    }
                });
            }
        },
    );

    section_card(
        ui,
        &format!(
            "{} ({})",
            lang.t(
                "Paquetes DLC detectados para este título",
                "Detected DLC Packages for Active Title"
            ),
            app.dlc_names.len()
        ),
        None,
        XBOX_GREEN,
        |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(lang.t("Filtrar:", "Filter:")).color(TEXT_SECONDARY));
                ui.add(
                    egui::TextEdit::singleline(&mut app.dlc_filter)
                        .hint_text(
                            lang.t("Buscar canción o paquete...", "Search song or package..."),
                        )
                        .desired_width(260.0),
                );
            });
            ui.add_space(6.0);
            if app.dlc_names.is_empty() {
                ui.label(
                    RichText::new(lang.t(
                        "No se encontraron paquetes STFS para el Title ID seleccionado.",
                        "No STFS packages found for the active Title ID.",
                    ))
                    .color(TEXT_MUTED),
                );
            } else {
                let needle = app.dlc_filter.trim().to_ascii_lowercase();
                egui::ScrollArea::vertical()
                    .id_salt("dlc_pkg_list")
                    .max_height(260.0)
                    .show(ui, |ui| {
                        for name in &app.dlc_names {
                            if !needle.is_empty() && !name.to_ascii_lowercase().contains(&needle) {
                                continue;
                            }
                            ui.horizontal(|ui| {
                                let (r, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                                ui.painter().circle_filled(r.center(), 3.0, XBOX_LIME);
                                ui.label(RichText::new(name).size(13.0).color(TEXT_PRIMARY));
                            });
                        }
                    });
            }
        },
    );
}

// =================================================================================================
// 3. XBOX 360 AVATAR (Upload .xavatar / .bin / STFS / .xav + Live Preview & Customizer)
// =================================================================================================
pub fn draw_avatar(app: &mut Launcher, ui: &mut Ui, caps: &GameCapabilities) {
    let lang = app.settings.ui_lang;

    // Compatibility notice for active title (e.g., Kinect Sports).
    let (status_accent, status_text) = if caps.uses_avatars {
        (XBOX_LIME, caps.avatar_reason.as_str())
    } else {
        (TEXT_SECONDARY, caps.avatar_reason.as_str())
    };
    xbox_card(ui, Some(status_accent), |ui| {
        ui.horizontal(|ui| {
            badge(
                ui,
                if caps.uses_avatars {
                    lang.t("AVATAR REQUERIDO POR EL JUEGO", "AVATAR USED BY GAME")
                } else {
                    lang.t("PERFIL GLOBAL DE AVATAR", "GLOBAL AVATAR PROFILE")
                },
                if caps.uses_avatars {
                    XBOX_LIME
                } else {
                    TEXT_SECONDARY
                },
                if caps.uses_avatars {
                    XBOX_DARK_GREEN
                } else {
                    Color32::from_rgb(0x1C, 0x26, 0x22)
                },
            );
            ui.label(RichText::new(status_text).size(12.2).color(TEXT_PRIMARY));
        });
    });

    ui.columns(2, |cols| {
        // Left: Upload Xbox 360 Avatar file + Customize colors/body.
        section_card(
            &mut cols[0],
            lang.t("Subir archivo de Avatar Xbox 360", "Upload Xbox 360 Avatar File"),
            Some(lang.t(
                "Compatible con archivos XAVATAR_METADATA (.xavatar, .bin, .avatar), paquetes STFS de perfil Xbox 360 y perfiles .xav/.json.",
                "Supports Xbox 360 XAVATAR_METADATA (.xavatar, .bin, .avatar), Xbox 360 STFS profile packages, and .xav/.json presets.",
            )),
            XBOX_LIME,
            |ui| {
                let path_txt = if app.settings.avatar_path.is_empty() {
                    lang.t(
                        "Ningún archivo subido (se usará el avatar personalizado o el cuerpo base)",
                        "No file uploaded (custom avatar or default title body will be used)",
                    )
                } else {
                    app.settings.avatar_path.as_str()
                };
                egui::Frame::NONE
                    .fill(Color32::from_rgb(0x0D, 0x15, 0x12))
                    .stroke(Stroke::new(0.8, CARD_BORDER))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.add(
                            egui::Label::new(
                                RichText::new(path_txt)
                                    .monospace()
                                    .size(11.2)
                                    .color(TEXT_PRIMARY),
                            )
                            .truncate(),
                        );
                    });

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    if xbox_button(
                        ui,
                        lang.t("Subir archivo de Avatar...", "Upload Avatar file..."),
                    )
                    .clicked()
                        && let Some(p) = pick_avatar_file()
                    {
                        app.load_avatar_file(&p);
                    }
                    if secondary_button(
                        ui,
                        lang.t("Guardar como archivo .xav / .xavatar", "Save as .xav / .xavatar"),
                    )
                    .clicked()
                        && let Some(p) = save_avatar_file()
                    {
                        app.export_current_avatar(&p);
                    }
                    if !app.settings.avatar_path.is_empty()
                        && warn_button(ui, lang.t("Quitar archivo", "Clear file")).clicked()
                    {
                        app.settings.avatar_path.clear();
                        app.avatar_loaded = None;
                        app.save_settings();
                    }
                });

                if let Some(loaded) = &app.avatar_loaded {
                    ui.add_space(5.0);
                    ui.label(
                        RichText::new(format!(
                            "[OK] {} · {:?} · {} bytes",
                            loaded.name,
                            loaded.format,
                            loaded.metadata.len()
                        ))
                        .size(11.5)
                        .color(XBOX_LIME),
                    );
                }

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(6.0);
                ui.label(
                    RichText::new(lang.t("Personalización rápida del Avatar", "Quick Avatar Customizer"))
                        .size(13.5)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.add_space(4.0);

                ui.horizontal(|ui| {
                    ui.label(RichText::new("Gamertag:").color(TEXT_SECONDARY));
                    if ui
                        .add(
                            egui::TextEdit::singleline(&mut app.settings.avatar_name)
                                .desired_width(180.0),
                        )
                        .changed()
                    {
                        app.save_settings();
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new(lang.t("Tipo de cuerpo:", "Body type:")).color(TEXT_SECONDARY));
                    if ui
                        .selectable_label(
                            app.settings.avatar_body == AvatarBodyType::Male,
                            lang.t("Masculino", "Male"),
                        )
                        .clicked()
                    {
                        app.settings.avatar_body = AvatarBodyType::Male;
                        app.save_settings();
                    }
                    if ui
                        .selectable_label(
                            app.settings.avatar_body == AvatarBodyType::Female,
                            lang.t("Femenino", "Female"),
                        )
                        .clicked()
                    {
                        app.settings.avatar_body = AvatarBodyType::Female;
                        app.save_settings();
                    }
                });

                let mut colors_changed = false;
                colors_changed |= color_swatch_row(
                    ui,
                    lang.t("Piel:", "Skin:"),
                    &mut app.settings.avatar_skin,
                    &[0xF2C2A0, 0xDFAA84, 0xC98F6B, 0x9F6748, 0x6A412B],
                );
                colors_changed |= color_swatch_row(
                    ui,
                    lang.t("Cabello:", "Hair:"),
                    &mut app.settings.avatar_hair,
                    &[0x1E1A18, 0x3B2A1E, 0x7A4E29, 0xD4A64A, 0xB83227, 0xCFD4D8],
                );
                colors_changed |= color_swatch_row(
                    ui,
                    lang.t("Camiseta:", "Shirt:"),
                    &mut app.settings.avatar_shirt,
                    &[0x5DC21E, 0x3D6FB8, 0xE86A2C, 0xC83232, 0x8E44AD, 0x222A2E],
                );
                colors_changed |= color_swatch_row(
                    ui,
                    lang.t("Pantalón:", "Trousers:"),
                    &mut app.settings.avatar_trousers,
                    &[0x3A3D48, 0x1F3B63, 0x263A29, 0x5A4634, 0x1C1E22],
                );
                colors_changed |= color_swatch_row(
                    ui,
                    lang.t("Zapatillas:", "Shoes:"),
                    &mut app.settings.avatar_shoes,
                    &[0xD8D8D8, 0x222222, 0x5DC21E, 0xE86A2C, 0x2E6BC6],
                );
                if colors_changed {
                    app.save_settings();
                }
            },
        );

        // Right: Live 3D Xbox 360 Avatar Podium Preview (real Kinect Sports XAVATAR_MODEL structure!).
        section_card(
            &mut cols[1],
            lang.t("Vista previa 3D — Estructura Kinect Sports", "3D Preview — Kinect Sports Structure"),
            Some(lang.t(
                "Renderizado en 3D usando la misma estructura del modelo XAVATAR_MODEL (1.5 m, esqueleto y atlas facial 256×256) que aparece en Kinect Sports.",
                "Rendered in 3D using the exact XAVATAR_MODEL structure (1.5 m skeleton & 256×256 facial atlas) shown in Kinect Sports.",
            )),
            XBOX_GREEN,
            |ui| {
                let ctx = ui.ctx().clone();
                let (tex, source_label, from_original) = app.avatar_preview_texture(&ctx);
                ui.vertical_centered(|ui| {
                    let desired = vec2(280.0, 340.0);
                    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click_and_drag());
                    if resp.dragged() {
                        app.avatar_yaw = (app.avatar_yaw + resp.drag_delta().x * 0.85) % 360.0;
                    }
                    egui::Image::new(&tex)
                        .corner_radius(CornerRadius::same(10))
                        .paint_at(ui, rect);
                    ui.painter().rect_stroke(
                        rect,
                        CornerRadius::same(10),
                        Stroke::new(1.3, XBOX_GREEN),
                        StrokeKind::Inside,
                    );
                    // Gamertag nameplate bar at bottom of the 3D podium viewport.
                    let plate = Rect::from_min_max(
                        pos2(rect.left() + 14.0, rect.bottom() - 28.0),
                        pos2(rect.right() - 14.0, rect.bottom() - 6.0),
                    );
                    ui.painter().rect_filled(
                        plate,
                        CornerRadius::same(6),
                        Color32::from_rgba_unmultiplied(0x0B, 0x14, 0x10, 215),
                    );
                    ui.painter().rect_stroke(
                        plate,
                        CornerRadius::same(6),
                        Stroke::new(0.8, XBOX_LIME.linear_multiply(0.6)),
                        StrokeKind::Inside,
                    );
                    ui.painter().text(
                        plate.center(),
                        egui::Align2::CENTER_CENTER,
                        format!("{}  ·  {:.0}°", app.settings.avatar_name, app.avatar_yaw),
                        egui::FontId::proportional(11.8),
                        TEXT_PRIMARY,
                    );
                });

                ui.add_space(6.0);
                // Turntable camera presets (drag the 3D viewport or click an angle).
                ui.horizontal_wrapped(|ui| {
                    for (lbl, deg) in [
                        (lang.t("Frontal", "Front"), 0.0f32),
                        ("3/4", 22.0),
                        (lang.t("Perfil", "Side"), 68.0),
                        (lang.t("Espalda", "Back"), 180.0),
                    ] {
                        let active = (app.avatar_yaw - deg).abs() < 4.0;
                        if ui.selectable_label(active, lbl).clicked() {
                            app.avatar_yaw = deg;
                        }
                    }
                });

                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    badge(
                        ui,
                        if from_original {
                            lang.t("MODELO ORIGINAL", "ORIGINAL MODEL")
                        } else {
                            lang.t("ESTRUCTURA 3D 1.5m", "3D 1.5m STRUCTURE")
                        },
                        if from_original { XBOX_LIME } else { TEXT_SECONDARY },
                        if from_original {
                            XBOX_DARK_GREEN
                        } else {
                            Color32::from_rgb(0x1C, 0x26, 0x22)
                        },
                    );
                    ui.label(
                        RichText::new(source_label)
                            .size(11.0)
                            .color(TEXT_SECONDARY),
                    );
                });

                ui.add_space(4.0);
                ui.label(
                    RichText::new(lang.t(
                        "Arrastra sobre el avatar 3D para girarlo 360°, o arrastra un archivo .xavatar / .xav sobre la ventana para cargarlo al instante.",
                        "Drag the 3D avatar to rotate 360°, or drag & drop a .xavatar / .xav file anywhere on the window to load it immediately.",
                    ))
                    .size(11.2)
                    .color(TEXT_MUTED),
                );
            },
        );
    });
}

fn color_swatch_row(ui: &mut Ui, label: &str, target: &mut u32, palette: &[u32]) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.add_sized(
            [74.0, 18.0],
            egui::Label::new(RichText::new(label).size(11.8).color(TEXT_SECONDARY)),
        );
        for &hex in palette {
            let col = Color32::from_rgb(
                ((hex >> 16) & 0xFF) as u8,
                ((hex >> 8) & 0xFF) as u8,
                (hex & 0xFF) as u8,
            );
            let (r, resp) = ui.allocate_exact_size(vec2(20.0, 20.0), Sense::click());
            ui.painter().circle_filled(r.center(), 8.0, col);
            if *target == hex {
                ui.painter()
                    .circle_stroke(r.center(), 9.5, Stroke::new(1.8, XBOX_LIME));
            } else {
                ui.painter()
                    .circle_stroke(r.center(), 8.0, Stroke::new(1.0, CARD_BORDER));
            }
            if resp.clicked() {
                *target = hex;
                changed = true;
            }
        }
    });
    changed
}

// =================================================================================================
// 4. CAMERA & TRACKING (Kinect 360 USB, Enumerated Webcams, BlazePose Backend, Live Test)
// =================================================================================================
pub fn draw_camera(app: &mut Launcher, ui: &mut Ui, ctx: &egui::Context) {
    let lang = app.settings.ui_lang;

    section_card(
        ui,
        lang.t("Dispositivo de captura", "Capture Device"),
        Some(lang.t(
            "Selecciona el sensor físico Kinect for Xbox 360 o una webcam del sistema.",
            "Choose a real Kinect for Xbox 360 sensor or any detected system webcam.",
        )),
        XBOX_LIME,
        |ui| {
            // Option 1: Kinect 360 USB.
            let k_sel = app.settings.camera == CameraMode::Kinect;
            ui.horizontal(|ui| {
                if ui
                    .radio(
                        k_sel,
                        RichText::new(lang.t(
                            "Sensor Kinect for Xbox 360 (WinUSB — profundidad IR real, motor de inclinación y LED)",
                            "Kinect for Xbox 360 Sensor (WinUSB — real IR depth, tilt motor & LED)",
                        ))
                        .size(13.2)
                        .color(TEXT_PRIMARY),
                    )
                    .clicked()
                {
                    app.settings.camera = CameraMode::Kinect;
                    app.save_settings();
                }
                badge(
                    ui,
                    if app.hardware.kinect_usb {
                        lang.t("USB CONECTADO", "USB CONNECTED")
                    } else {
                        lang.t("NO DETECTADO", "NOT DETECTED")
                    },
                    if app.hardware.kinect_usb { XBOX_LIME } else { WARN_AMBER },
                    if app.hardware.kinect_usb {
                        XBOX_DARK_GREEN
                    } else {
                        Color32::from_rgb(0x3A, 0x28, 0x0E)
                    },
                );
            });
            if k_sel && !app.hardware.kinect_usb {
                ui.label(
                    RichText::new(lang.t(
                        "[!] No se detectó 045E:02AE en USB: conecta la fuente de poder del Kinect e instala el driver WinUSB con Zadig. Si inicias sin sensor, XenRust usará la webcam automáticamente.",
                        "[!] 045E:02AE not detected on USB: plug in Kinect power and assign WinUSB via Zadig. If absent at launch, XenRust falls back to webcam.",
                    ))
                    .size(11.5)
                    .color(WARN_AMBER),
                );
            }

            ui.add_space(4.0);
            // Option 2: Webcam selector with enumerated Windows cameras.
            let w_sel = app.settings.camera == CameraMode::Webcam;
            if ui
                .radio(
                    w_sel,
                    RichText::new(lang.t(
                        "Webcam estándar (640×480 @ 30 fps — tracking 3D estimado por BlazePose)",
                        "Standard Webcam (640×480 @ 30 fps — BlazePose estimated 3D tracking)",
                    ))
                    .size(13.2)
                    .color(TEXT_PRIMARY),
                )
                .clicked()
            {
                app.settings.camera = CameraMode::Webcam;
                app.save_settings();
            }
            if w_sel {
                ui.indent("webcam_list_indent", |ui| {
                    if app.hardware.webcams.is_empty() {
                        ui.label(
                            RichText::new(lang.t(
                                "No se enumeraron webcams en Windows (se intentará el índice 0).",
                                "No webcams enumerated by Windows (will try index 0).",
                            ))
                            .size(11.5)
                            .color(WARN_AMBER),
                        );
                    } else {
                        for w in &app.hardware.webcams {
                            if ui
                                .radio(
                                    app.settings.camera_index == w.index,
                                    format!("#{}  —  {}", w.index, w.name),
                                )
                                .clicked()
                            {
                                app.settings.camera_index = w.index;
                                app.save_settings();
                            }
                        }
                    }
                    ui.label(
                        RichText::new(lang.t(
                            "Nota: una webcam no tiene motor de inclinación ni profundidad infrarroja; sitúate a ~2–3 m con buena iluminación.",
                            "Note: webcams have no tilt motor or IR depth; stand ~2–3 m away with good lighting.",
                        ))
                        .size(11.2)
                        .color(TEXT_MUTED),
                    );
                });
            }

            ui.add_space(4.0);
            if ui
                .radio(
                    app.settings.camera == CameraMode::None,
                    RichText::new(lang.t(
                        "Sin cámara (solo mando o teclado)",
                        "No camera (controller/keyboard only)",
                    ))
                    .size(13.2)
                    .color(TEXT_PRIMARY),
                )
                .clicked()
            {
                app.settings.camera = CameraMode::None;
                app.save_settings();
            }
        },
    );

    ui.columns(2, |cols| {
        // BlazePose ONNX acceleration backend.
        section_card(
            &mut cols[0],
            lang.t("Aceleración de Tracking (BlazePose ONNX)", "Tracking Backend (BlazePose ONNX)"),
            Some("XENRUST_POSE_BACKEND"),
            XBOX_GREEN,
            |ui| {
                let choices = [
                    (
                        PoseBackendPref::Auto,
                        lang.t("Auto / GPU Dedicada DirectML (~9–12 ms)", "Auto / Discrete GPU DirectML (~9–12 ms)"),
                    ),
                    (
                        PoseBackendPref::Igpu,
                        lang.t("GPU Integrada DirectML (~37–45 ms)", "Integrated GPU DirectML (~37–45 ms)"),
                    ),
                    (
                        PoseBackendPref::Cpu2,
                        lang.t("CPU — 2 hilos (~21 ms, cero carga de VRAM)", "CPU — 2 threads (~21 ms, zero VRAM load)"),
                    ),
                    (
                        PoseBackendPref::Cpu4,
                        lang.t("CPU — 4 hilos (baja latencia sin usar GPU)", "CPU — 4 threads (low latency off GPU)"),
                    ),
                ];
                for (pref, text) in choices {
                    if ui
                        .radio(app.settings.pose_backend == pref, text)
                        .clicked()
                    {
                        app.settings.pose_backend = pref;
                        app.save_settings();
                    }
                }
            },
        );

        // Quick Camera & Skeleton Test (Idea #2).
        section_card(
            &mut cols[1],
            lang.t("Prueba rápida de cámara y esqueleto", "Quick Camera & Skeleton Test"),
            Some(lang.t(
                "Abre el visor nativo kinect-view para verificar FPS, latencia, profundidad y encuadre antes de jugar.",
                "Opens the native kinect-view tool to verify FPS, latency, depth, and framing before playing.",
            )),
            XBOX_BLUE,
            |ui| {
                ui.label(
                    RichText::new(format!(
                        "{}: {}",
                        lang.t("Modelos ONNX", "ONNX Models"),
                        if app.health.models_ok {
                            lang.t("Listos (pose_detector + landmarks)", "Ready (pose_detector + landmarks)")
                        } else {
                            lang.t("Faltan archivos en models/", "Missing files in models/")
                        }
                    ))
                    .size(12.0)
                    .color(if app.health.models_ok {
                        XBOX_LIME
                    } else {
                        ERR_RED
                    }),
                );
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    if xbox_button(
                        ui,
                        lang.t("Abrir prueba en vivo (kinect-view)", "Launch live preview (kinect-view)"),
                    )
                    .clicked()
                    {
                        app.launch_kinect_preview(ctx);
                    }
                    if secondary_button(ui, lang.t("Reescanear USB", "Rescan USB")).clicked() {
                        app.refresh_hardware();
                    }
                });
                let preview_status = app
                    .camera_test_status
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                if let Some((ok, msg)) = preview_status {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(msg)
                            .size(11.4)
                            .color(if ok { XBOX_LIME } else { ERR_RED }),
                    );
                }
                if !app.last_scan_summary.is_empty() {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(&app.last_scan_summary)
                            .size(11.2)
                            .color(TEXT_SECONDARY),
                    );
                }
            },
        );
    });
}

// =================================================================================================
// 5. GRAPHICS & DISPLAY (GPU Picker + Live Problems/Trade-Offs + Display Options + Pipeline Cache)
// =================================================================================================
pub fn draw_graphics(app: &mut Launcher, ui: &mut Ui) {
    let lang = app.settings.ui_lang;

    // 1. GPU & Graphics API selection card.
    section_card(
        ui,
        lang.t("Adaptador gráfico (GPU) y API de renderizado", "Graphics Adapter (GPU) & Render API"),
        Some(lang.t(
            "Elige la tarjeta gráfica que ejecutará el renderizador Xenos (wgpu). Al cambiar de opción se muestran los posibles problemas abajo.",
            "Choose which GPU runs the Xenos (wgpu) renderer. Switching displays potential issues below.",
        )),
        XBOX_LIME,
        |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(lang.t("API gráfica:", "Graphics API:")).strong().color(TEXT_SECONDARY));
                for (bk, label) in [
                    (GpuBackendKind::Auto, lang.t("Auto (DX12 / Vulkan)", "Auto (DX12 / Vulkan)")),
                    (GpuBackendKind::Dx12, "Direct3D 12 (Recomendado)"),
                    (GpuBackendKind::Vulkan, "Vulkan"),
                ] {
                    if ui
                        .selectable_label(app.settings.gpu_backend == bk, label)
                        .clicked()
                    {
                        app.settings.gpu_backend = bk;
                        app.save_settings();
                    }
                }
            });
            ui.add_space(8.0);

            // Auto option + every real enumerated GPU.
            let mut gpu_changed = false;
            let is_auto = app.settings.gpu_adapter == "auto";
            gpu_choice_row(
                ui,
                is_auto,
                lang.t("Automático (priorizar GPU dedicada)", "Automatic (prefer discrete GPU)"),
                "AUTO",
                XBOX_LIME,
                lang.t(
                    "Selecciona automáticamente la mejor GPU disponible según la API.",
                    "Automatically selects the highest-performance GPU for the chosen API.",
                ),
                || {
                    app.settings.gpu_adapter = "auto".into();
                    gpu_changed = true;
                },
            );

            let mut shown: Vec<String> = Vec::new();
            let gpus = app.hardware.gpus.clone();
            for g in &gpus {
                if shown.contains(&g.name) {
                    continue;
                }
                shown.push(g.name.clone());
                let (tag, col) = match g.device_type {
                    GpuDeviceKind::Discrete => ("dGPU", XBOX_LIME),
                    GpuDeviceKind::Integrated => ("iGPU", WARN_AMBER),
                    GpuDeviceKind::Virtual => ("vGPU", RUST_ORANGE),
                    GpuDeviceKind::Cpu | GpuDeviceKind::Other => ("CPU/SW", ERR_RED),
                };
                let feats = format!(
                    "API: {:?} · FLOAT32_FILTERABLE: {} · CLAMP_TO_BORDER: {}",
                    g.backend,
                    if g.supports_float32_filterable { "Sí" } else { "No" },
                    if g.supports_clamp_to_border { "Sí" } else { "No" },
                );
                let sel = app.settings.gpu_adapter == g.name;
                gpu_choice_row(ui, sel, &g.name, tag, col, &feats, || {
                    app.settings.gpu_adapter.clone_from(&g.name);
                    gpu_changed = true;
                });
            }
            if gpu_changed {
                app.save_settings();
            }
        },
    );

    // 2. Dynamic GPU Problems / Warnings Card (EXACTLY what the user requested!).
    let adv = evaluate_gpu_advisory(
        &app.settings.gpu_adapter,
        app.settings.gpu_backend,
        app.settings.pose_backend,
        &app.hardware.gpus,
        lang,
    );
    let accent = match adv.level {
        AdvisoryLevel::Good => XBOX_LIME,
        AdvisoryLevel::Warning => WARN_AMBER,
        AdvisoryLevel::Caution => ERR_RED,
    };
    section_card(
        ui,
        &format!(
            "{} — {}",
            lang.t(
                "Diagnóstico e impacto de la gráfica elegida",
                "Selected GPU Impact & Potential Issues"
            ),
            adv.headline
        ),
        None,
        accent,
        |ui| {
            ui.columns(2, |cols| {
                cols[0].label(
                    RichText::new(lang.t("[+] Ventajas", "[+] Advantages"))
                        .size(13.0)
                        .strong()
                        .color(XBOX_LIME),
                );
                cols[0].add_space(4.0);
                if adv.pros.is_empty() {
                    cols[0].label(RichText::new("—").color(TEXT_MUTED));
                } else {
                    for pro in &adv.pros {
                        cols[0].label(
                            RichText::new(format!("•  {pro}"))
                                .size(12.0)
                                .color(TEXT_PRIMARY),
                        );
                    }
                }

                cols[1].label(
                    RichText::new(lang.t(
                        "[!] Posibles problemas al usar esta configuración",
                        "[!] Potential Problems with this Configuration",
                    ))
                    .size(13.0)
                    .strong()
                    .color(if adv.level == AdvisoryLevel::Caution {
                        ERR_RED
                    } else {
                        WARN_AMBER
                    }),
                );
                cols[1].add_space(4.0);
                for prob in &adv.problems {
                    cols[1].label(RichText::new(format!("•  {prob}")).size(12.0).color(
                        if adv.level == AdvisoryLevel::Caution {
                            ERR_RED
                        } else {
                            WARN_AMBER
                        },
                    ));
                }
            });
        },
    );

    // 3. Display Options (Idea #4) + Pipeline Cache (Idea #3).
    ui.columns(2, |cols| {
        section_card(
            &mut cols[0],
            lang.t("Opciones de pantalla", "Display Settings"),
            Some(lang.t(
                "Resolución inicial de la ventana, sincronización y filtro de escalado.",
                "Initial window resolution, present sync mode, and scaling filter.",
            )),
            XBOX_GREEN,
            |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(lang.t("Resolución:", "Resolution:")).color(TEXT_SECONDARY));
                    for (r, txt) in [
                        (ResolutionPref::Hd720, "1280×720 (HD 360)"),
                        (ResolutionPref::FullHd1080, "1920×1080"),
                        (ResolutionPref::Fullscreen, lang.t("Pantalla completa", "Fullscreen")),
                    ] {
                        if ui.selectable_label(app.settings.resolution == r, txt).clicked() {
                            app.settings.resolution = r;
                            app.save_settings();
                        }
                    }
                });
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(lang.t("Presentación:", "Present mode:")).color(TEXT_SECONDARY));
                    for (pm, txt) in [
                        (PresentModePref::Auto, lang.t("Auto (Baja latencia)", "Auto (Low latency)")),
                        (PresentModePref::Mailbox, "Mailbox"),
                        (PresentModePref::Fifo, "VSync (Fifo)"),
                        (PresentModePref::Immediate, lang.t("Inmediato", "Immediate")),
                    ] {
                        if ui.selectable_label(app.settings.present_mode == pm, txt).clicked() {
                            app.settings.present_mode = pm;
                            app.save_settings();
                        }
                    }
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new(lang.t("Filtro de escalado:", "Scaling filter:")).color(TEXT_SECONDARY));
                    for (sc, txt) in [
                        (ScalingPref::Linear, lang.t("Lineal (Suave)", "Linear (Smooth)")),
                        (ScalingPref::Nearest, lang.t("Nítido (Nearest)", "Sharp (Nearest)")),
                    ] {
                        if ui.selectable_label(app.settings.scaling == sc, txt).clicked() {
                            app.settings.scaling = sc;
                            app.save_settings();
                        }
                    }
                });
            },
        );

        section_card(
            &mut cols[1],
            lang.t("Caché de shaders / pipelines", "Shader & Pipeline Cache"),
            Some(lang.t(
                "Si cambias entre DX12 y Vulkan o actualizas drivers y ves fallos gráficos, limpia el caché del juego.",
                "If you switch between DX12 and Vulkan or update drivers and see visual glitches, clear the game cache.",
            )),
            RUST_ORANGE,
            |ui| {
                if let Some(g) = app.settings.chosen().cloned() {
                    ui.label(
                        RichText::new(format!("{} ({:08X})", g.name(), g.title_id))
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    let size_txt = match app.health.pipeline_cache_bytes {
                        Some(b) => format!(
                            "{}: {}",
                            lang.t("Tamaño actual", "Current size"),
                            format_bytes(b)
                        ),
                        None => lang
                            .t("No existe caché todavía para este juego.", "No pipeline cache yet for this title.")
                            .into(),
                    };
                    ui.label(RichText::new(size_txt).size(12.0).color(TEXT_SECONDARY));
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if app.health.pipeline_cache_bytes.is_some()
                            && warn_button(
                                ui,
                                lang.t("Limpiar caché de pipelines", "Clear pipeline cache"),
                            )
                            .clicked()
                        {
                            app.clear_pipeline_cache(g.title_id);
                        }
                        if let Some(dir) = app.health.pipeline_cache_path.parent().map(Path::to_path_buf)
                            && secondary_button(ui, lang.t("Abrir carpeta pipelines", "Open pipelines folder"))
                                .clicked()
                        {
                            app.open_folder(&dir);
                        }
                    });
                }
            },
        );
    });
}

fn gpu_choice_row(
    ui: &mut Ui,
    selected: bool,
    name: &str,
    tag: &str,
    tag_col: Color32,
    subtitle: &str,
    on_click: impl FnOnce(),
) {
    ui.push_id(name, |ui| {
        let fill = if selected {
            Color32::from_rgba_unmultiplied(0x1E, 0x45, 0x22, 220)
        } else {
            CARD_BG_ALT
        };
        let stroke = if selected {
            Stroke::new(1.2, XBOX_LIME)
        } else {
            Stroke::new(0.8, CARD_BORDER)
        };
        let resp = egui::Frame::NONE
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(7))
            .inner_margin(egui::Margin::symmetric(10, 7))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    badge(
                        ui,
                        tag,
                        tag_col,
                        Color32::from_rgba_unmultiplied(tag_col.r(), tag_col.g(), tag_col.b(), 30),
                    );
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(
                            RichText::new(name)
                                .size(13.0)
                                .strong()
                                .color(Color32::WHITE),
                        );
                        ui.label(RichText::new(subtitle).size(10.8).color(TEXT_MUTED));
                    });
                });
            })
            .response
            .interact(Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        if resp.clicked() {
            on_click();
        }
    });
}

// =================================================================================================
// 6. CONTROLS & SHORTCUTS (Idea #5 — Live Xbox 360 Ring of Light + Keyboard & Kinect Hotkeys)
// =================================================================================================
pub fn draw_controls(app: &mut Launcher, ui: &mut Ui) {
    let lang = app.settings.ui_lang;

    ui.columns(2, |cols| {
        section_card(
            &mut cols[0],
            lang.t("Mandos Xbox (XInput en vivo)", "Xbox Controllers (Live XInput)"),
            Some(lang.t(
                "Anillo de luz Xbox 360: los cuadrantes iluminados en verde indican mandos conectados.",
                "Xbox 360 Ring of Light: lit green quadrants show live connected XInput slots.",
            )),
            XBOX_LIME,
            |ui| {
                ui.horizontal(|ui| {
                    paint_xbox_ring_of_light(ui, app.hardware.controllers, 118.0);
                    ui.add_space(12.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 6.0;
                        for (i, &on) in app.hardware.controllers.iter().enumerate() {
                            ui.horizontal(|ui| {
                                badge(
                                    ui,
                                    &format!("P{}", i + 1),
                                    if on { XBOX_LIME } else { TEXT_MUTED },
                                    if on {
                                        XBOX_DARK_GREEN
                                    } else {
                                        Color32::from_rgb(0x1A, 0x23, 0x1E)
                                    },
                                );
                                ui.label(
                                    RichText::new(if on {
                                        lang.t("Mando conectado", "Controller connected")
                                    } else if i == 0 {
                                        lang.t("Teclado activo como respaldo", "Keyboard fallback active")
                                    } else {
                                        lang.t("Sin conectar", "Disconnected")
                                    })
                                    .size(12.2)
                                    .color(if on { XBOX_LIME } else { TEXT_SECONDARY }),
                                );
                            });
                        }
                    });
                });
            },
        );

        section_card(
            &mut cols[1],
            lang.t("Atajos de Kinect Guide y Motor", "Kinect Guide & Motor Hotkeys"),
            Some(lang.t(
                "Disponibles en cualquier momento dentro de la ventana del juego.",
                "Available anytime while playing in windowed or fullscreen mode.",
            )),
            XBOX_BLUE,
            |ui| {
                let hotkeys = [
                    ("F1", lang.t("Abrir / cerrar Kinect Guide (3 pestañas)", "Toggle Kinect Guide overlay (3 tabs)")),
                    ("Y", lang.t("Kinect Tuner (calibración automática)", "Kinect Tuner (auto tilt wizard)")),
                    ("PageUp / PageDown", lang.t("Inclinar motor Kinect ±2°", "Tilt Kinect 360 motor ±2°")),
                    ("Home", lang.t("Nivelar motor Kinect a 0°", "Level Kinect 360 motor to 0°")),
                ];
                for (key, desc) in hotkeys {
                    ui.horizontal(|ui| {
                        badge(ui, key, XBOX_LIME, Color32::from_rgb(0x18, 0x2B, 0x1E));
                        ui.label(RichText::new(desc).size(12.2).color(TEXT_PRIMARY));
                    });
                }
            },
        );
    });

    section_card(
        ui,
        lang.t(
            "Mapeo de teclado (respaldo sin mando)",
            "Keyboard Fallback Mapping",
        ),
        None,
        XBOX_GREEN,
        |ui| {
            let mappings: [(&str, Color32, &str, &str); 7] = [
                (
                    "A",
                    XBOX_GREEN,
                    "Enter",
                    lang.t("Aceptar / Seleccionar", "Confirm / Select"),
                ),
                (
                    "B",
                    ERR_RED,
                    "Esc",
                    lang.t("Atrás / Cancelar", "Back / Cancel"),
                ),
                ("X", XBOX_BLUE, "X", lang.t("Acción X", "X Action")),
                (
                    "Y",
                    XBOX_YELLOW,
                    "Y",
                    lang.t("Acción Y / Kinect Tuner", "Y Action / Kinect Tuner"),
                ),
                (
                    "S",
                    Color32::from_rgb(0x4E, 0x62, 0x56),
                    "Space",
                    lang.t("Botón Start / Pausa", "Start / Pause"),
                ),
                (
                    "<",
                    Color32::from_rgb(0x4E, 0x62, 0x56),
                    "Backspace",
                    lang.t("Botón Back", "Back Button"),
                ),
                (
                    "+",
                    Color32::from_rgb(0x4E, 0x62, 0x56),
                    lang.t("Flechas", "Arrow Keys"),
                    lang.t("Cruceta D-Pad", "D-Pad navigation"),
                ),
            ];
            for chunk in mappings.chunks(4) {
                ui.columns(4, |cols| {
                    for (idx, &(letter, col, key, meaning)) in chunk.iter().enumerate() {
                        egui::Frame::NONE
                            .fill(CARD_BG_ALT)
                            .stroke(Stroke::new(0.8, CARD_BORDER))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(egui::Margin::symmetric(10, 7))
                            .show(&mut cols[idx], |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    let (r, _) =
                                        ui.allocate_exact_size(vec2(22.0, 22.0), Sense::hover());
                                    paint_xbox_face_button(
                                        ui.painter(),
                                        r.center(),
                                        10.0,
                                        letter,
                                        col,
                                    );
                                    ui.vertical(|ui| {
                                        ui.spacing_mut().item_spacing.y = 0.0;
                                        ui.label(
                                            RichText::new(key)
                                                .strong()
                                                .size(12.2)
                                                .color(Color32::WHITE),
                                        );
                                        ui.label(
                                            RichText::new(meaning).size(10.6).color(TEXT_MUTED),
                                        );
                                    });
                                });
                            });
                    }
                });
                ui.add_space(6.0);
            }
        },
    );
}

// =================================================================================================
// 7. DEVELOPER / ADVANCED (Idea #6)
// =================================================================================================
pub fn draw_developer(app: &mut Launcher, ui: &mut Ui, caps: &GameCapabilities) {
    let lang = app.settings.ui_lang;

    section_card(
        ui,
        lang.t("Opciones de depuración y pruebas", "Debugging & Testing Options"),
        Some(lang.t(
            "Herramientas inspiradas en bbport para diagnosticar el port nativo y probar sin cámara.",
            "Tools inspired by bbport for runtime diagnostics and unattended camera-free testing.",
        )),
        RUST_ORANGE,
        |ui| {
            let mut changed = false;
            changed |= ui
                .checkbox(
                    &mut app.settings.dev_trace,
                    lang.t(
                        "Traza de imports Kernel / XAM (--trace)",
                        "Trace Kernel / XAM imports (--trace)",
                    ),
                )
                .changed();
            changed |= ui
                .checkbox(
                    &mut app.settings.dev_dump_shaders,
                    lang.t(
                        "Volcar shaders Xenos traducidos a WGSL (--dump-shaders)",
                        "Dump translated Xenos WGSL shaders (--dump-shaders)",
                    ),
                )
                .changed();
            changed |= ui
                .checkbox(
                    &mut app.settings.dev_dump_frames,
                    lang.t(
                        "Volcar fotogramas de depuración (--dump-frames)",
                        "Dump debug draw frames (--dump-frames)",
                    ),
                )
                .changed();
            changed |= ui
                .checkbox(
                    &mut app.settings.dev_fake_player,
                    lang.t(
                        "Jugador simulado sin cámara (XENRUST_FAKE_PLAYER)",
                        "Simulated player without camera (XENRUST_FAKE_PLAYER)",
                    ),
                )
                .changed();

            if app.settings.dev_fake_player {
                ui.indent("fake_player_script", |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(lang.t("Guion / valor:", "Script / value:")).color(TEXT_SECONDARY));
                        changed |= ui
                            .add(
                                egui::TextEdit::singleline(&mut app.settings.dev_fake_script)
                                    .hint_text("1 | hand | 44:-0.2/-0.95,52:down")
                                    .desired_width(280.0),
                            )
                            .changed();
                    });
                });
            }

            ui.add_space(6.0);
            ui.label(
                RichText::new(lang.t(
                    "Variables de entorno extra (separadas por `;`, ej. XENRUST_PRESS=28:Y):",
                    "Extra environment variables (semicolon-separated, e.g. XENRUST_PRESS=28:Y):",
                ))
                .size(12.0)
                .color(TEXT_SECONDARY),
            );
            changed |= ui
                .add(
                    egui::TextEdit::singleline(&mut app.settings.dev_extra_env)
                        .desired_width(ui.available_width()),
                )
                .changed();
            if changed {
                app.save_settings();
            }
        },
    );

    // Live command-line preview.
    section_card(
        ui,
        lang.t(
            "Vista previa del comando de ejecución",
            "Launch Command Preview",
        ),
        None,
        XBOX_GREEN,
        |ui| {
            let tid = app.settings.chosen().map_or(0, |g| g.title_id);
            let game_lang = app.settings.selected_language(tid, &caps.languages);
            let exe = native_exe(tid)
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "xenrust.exe".into());
            let args = app.settings.run_args(caps.supports_dlc, game_lang);
            let envs = app.settings.launch_env();
            let mut preview = String::new();
            for (k, v) in envs {
                preview.push_str(&format!("$env:{k}=\"{v}\"; "));
            }
            preview.push_str(&format!("\"{exe}\" {}", args.join(" ")));
            egui::Frame::NONE
                .fill(Color32::from_rgb(0x0A, 0x10, 0x0D))
                .stroke(Stroke::new(0.8, CARD_BORDER))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new(&preview)
                            .monospace()
                            .size(11.2)
                            .color(XBOX_LIME),
                    );
                });
        },
    );
}

// =================================================================================================
// 8. LOG CONSOLE (bbport-inspired)
// =================================================================================================
pub fn draw_log(app: &mut Launcher, ui: &mut Ui, ctx: &egui::Context) {
    let lang = app.settings.ui_lang;
    let lines = app.logs.lock().unwrap_or_else(|e| e.into_inner()).clone();
    section_card(
        ui,
        lang.t("Salida del sistema y eventos", "System Output & Events"),
        None,
        XBOX_GREEN,
        |ui| {
            ui.horizontal(|ui| {
                if secondary_button(ui, lang.t("Copiar registro", "Copy log")).clicked() {
                    ctx.copy_text(lines.join("\n"));
                    app.status_msg = lang.t("Registro copiado.", "Log copied.").into();
                }
                if warn_button(ui, lang.t("Limpiar", "Clear")).clicked() {
                    app.logs.lock().unwrap_or_else(|e| e.into_inner()).clear();
                }
            });
            ui.add_space(6.0);
            egui::Frame::NONE
                .fill(Color32::from_rgb(0x09, 0x0F, 0x0C))
                .stroke(Stroke::new(0.8, CARD_BORDER))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    egui::ScrollArea::vertical()
                        .id_salt("log_scroll")
                        .max_height(360.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            if lines.is_empty() {
                                ui.label(
                                    RichText::new(
                                        lang.t("Sin mensajes todavía.", "No log entries yet."),
                                    )
                                    .monospace()
                                    .color(TEXT_MUTED),
                                );
                            } else {
                                for line in &lines {
                                    let col = if line.contains("[ERR]") || line.contains("[err]") {
                                        ERR_RED
                                    } else if line.contains("[probe]") || line.contains("[hw]") {
                                        XBOX_LIME
                                    } else {
                                        TEXT_PRIMARY
                                    };
                                    ui.label(RichText::new(line).monospace().size(11.5).color(col));
                                }
                            }
                        });
                });
        },
    );
}

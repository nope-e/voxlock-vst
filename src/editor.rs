use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

use nih_plug::prelude::*;
use nih_plug_egui::{create_egui_editor, egui};
use parking_lot::Mutex;

use crate::analyzer::{freq_to_norm_x, AnalyzerState, ENV_HISTORY, SPEC_BINS};
use crate::enrollment::{decode_audio_file_to_16k, NeuralVoiceEnrollment};
use crate::engine::EnrollHandle;
use crate::resampler::resample_offline;
use crate::params::{IsolationMode, ThreadMode, VoxLockParams};

// Clean dark charcoal palette
const BG_ROOT: egui::Color32 = egui::Color32::from_rgb(0x13, 0x15, 0x1A);
const BG_PANEL: egui::Color32 = egui::Color32::from_rgb(0x19, 0x1C, 0x22);
const BG_PLOT: egui::Color32 = egui::Color32::from_rgb(0x11, 0x13, 0x17);
const BORDER_SUBTLE: egui::Color32 = egui::Color32::from_rgb(0x28, 0x2D, 0x37);
const TEXT_PRIMARY: egui::Color32 = egui::Color32::from_rgb(0xEA, 0xEE, 0xF5);
const TEXT_MUTED: egui::Color32 = egui::Color32::from_rgb(0x83, 0x8C, 0x9E);
const ACCENT_CYAN: egui::Color32 = egui::Color32::from_rgb(0x3D, 0xD2, 0xD8);
const ACCENT_RED: egui::Color32 = egui::Color32::from_rgb(0xE8, 0x5D, 0x6A);
const ACCENT_AMBER: egui::Color32 = egui::Color32::from_rgb(0xF0, 0xB4, 0x4C);
const ACCENT_GREEN: egui::Color32 = egui::Color32::from_rgb(0x3E, 0xC9, 0x8E);

#[derive(Clone, Copy, PartialEq, Eq)]
enum AnalyzerView {
    Spectrum,
    Envelope,
}

pub struct UiShared {
    pub analyzer: Arc<AnalyzerState>,
    pub enroller: EnrollHandle,
    pub recording: Arc<AtomicBool>,
    pub record_buf: Arc<Mutex<Vec<f32>>>,
    pub host_sample_rate: Arc<Mutex<f32>>,
    pub latency_ms: Arc<Mutex<f32>>,
    pub status_msg: Arc<Mutex<String>>,
    pub is_busy: Arc<AtomicBool>,
    pub air_neural: bool,
}

struct EditorData {
    params: Arc<VoxLockParams>,
    shared: Arc<UiShared>,
    view: AnalyzerView,
    max_record_sec: f32,
}

pub fn create_editor(
    params: Arc<VoxLockParams>,
    shared: Arc<UiShared>,
) -> Option<Box<dyn Editor>> {
    let egui_state = params.editor_state.clone();
    let user_state = EditorData {
        params,
        shared,
        view: AnalyzerView::Spectrum,
        max_record_sec: 12.0,
    };

    create_egui_editor(
        egui_state,
        user_state,
        |egui_ctx, _| {
            let mut visuals = egui::Visuals::dark();
            visuals.panel_fill = BG_ROOT;
            visuals.window_fill = BG_PANEL;
            visuals.override_text_color = Some(TEXT_PRIMARY);
            visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(0x22, 0x26, 0x2E);
            visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(0x2B, 0x30, 0x3B);
            visuals.widgets.active.bg_fill = egui::Color32::from_rgb(0x34, 0x3A, 0x47);
            egui_ctx.set_visuals(visuals);
        },
        |egui_ctx, setter, data| {
            // Handle dropped audio / JSON files anywhere on the plugin window
            let dropped: Vec<std::path::PathBuf> = egui_ctx.input(|i| {
                i.raw
                    .dropped_files
                    .iter()
                    .filter_map(|f| f.path.clone())
                    .collect()
            });
            if let Some(path) = dropped.first() {
                import_path_async(path.clone(), data.params.clone(), data.shared.clone());
            }

            // Auto-finish enrollment recording once target length is reached
            let sr = *data.shared.host_sample_rate.lock();
            if data.shared.recording.load(Ordering::Relaxed) {
                let len = data.shared.record_buf.lock().len();
                let target = (sr * data.max_record_sec) as usize;
                if target > 0 && len >= target {
                    finish_recording_async(data.params.clone(), data.shared.clone(), sr);
                }
            }

            // Continuous repaint for smooth live analyzer
            egui_ctx.request_repaint_after(std::time::Duration::from_millis(16));

            egui::TopBottomPanel::top("top_bar")
                .exact_height(46.0)
                .frame(
                    egui::Frame::NONE
                        .fill(BG_PANEL)
                        .inner_margin(egui::Margin::symmetric(14, 8))
                        .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE)),
                )
                .show(egui_ctx, |ui| draw_top_bar(ui, setter, data, sr));

            egui::TopBottomPanel::bottom("bottom_bar")
                .exact_height(126.0)
                .frame(
                    egui::Frame::NONE
                        .fill(BG_PANEL)
                        .inner_margin(egui::Margin::symmetric(20, 12))
                        .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE)),
                )
                .show(egui_ctx, |ui| draw_bottom_bar(ui, setter, data));

            egui::CentralPanel::default()
                .frame(
                    egui::Frame::NONE
                        .fill(BG_ROOT)
                        .inner_margin(egui::Margin::symmetric(14, 12)),
                )
                .show(egui_ctx, |ui| draw_analyzer_panel(ui, data, sr));
        },
    )
}

fn draw_top_bar(ui: &mut egui::Ui, setter: &ParamSetter, data: &mut EditorData, sr: f32) {
    let is_enrolled = data.shared.enroller.is_enrolled();
    let is_rec = data.shared.recording.load(Ordering::Relaxed);
    let is_busy = data.shared.is_busy.load(Ordering::Relaxed);
    let latency_ms = *data.shared.latency_ms.lock();

    ui.horizontal_centered(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;

        // Title
        ui.label(
            egui::RichText::new("VOXLOCK")
                .size(14.0)
                .strong()
                .color(TEXT_PRIMARY),
        );

        let dot_color = if is_busy {
            ACCENT_AMBER
        } else if is_rec {
            ACCENT_RED
        } else if is_enrolled {
            ACCENT_GREEN
        } else {
            TEXT_MUTED
        };
        let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
        ui.painter().circle_filled(dot_rect.center(), 3.5, dot_color);

        ui.add_space(6.0);

        // Enroll / Stop button
        let rec_progress = if is_rec {
            let len = data.shared.record_buf.lock().len() as f32;
            (len / (sr * data.max_record_sec).max(1.0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let enroll_label = if is_busy {
            "Working…".to_string()
        } else if is_rec {
            format!("Stop {:.0}%", rec_progress * 100.0)
        } else if is_enrolled {
            "Re-Enroll".to_string()
        } else {
            "Enroll".to_string()
        };
        if pill_button(
            ui,
            &enroll_label,
            is_rec,
            if is_rec { ACCENT_RED } else { ACCENT_CYAN },
            !is_busy,
        )
        .clicked()
        {
            if is_rec {
                finish_recording_async(data.params.clone(), data.shared.clone(), sr);
            } else {
                data.shared.record_buf.lock().clear();
                data.shared.recording.store(true, Ordering::Relaxed);
                *data.shared.status_msg.lock() = "Recording voice… (3–12 s)".to_string();
            }
        }

        // Load audio or JSON file
        if pill_button(ui, "Load", false, TEXT_MUTED, !is_busy && !is_rec)
            .on_hover_text("Load WAV/FLAC/MP3 audio or solovoice_tse_v2.json (or drag onto window)")
            .clicked()
        {
            let params = data.params.clone();
            let shared = data.shared.clone();
            thread::spawn(move || {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Voiceprint or Audio", &["json", "wav", "flac", "mp3"])
                    .pick_file()
                {
                    import_path_async(path, params, shared);
                }
            });
        }

        if is_enrolled
            && pill_button(ui, "Clear", false, TEXT_MUTED, !is_busy && !is_rec).clicked()
        {
            data.shared.enroller.clear();
            *data.params.enrollment_json.lock() = String::new();
            *data.shared.status_msg.lock() = "Voiceprint cleared".to_string();
        }

        ui.add_space(6.0);
        ui.separator();
        ui.add_space(4.0);

        // Mode segmented toggle
        let cur_mode = data.params.mode.value();
        if segmented_toggle(ui, "Natural", cur_mode == IsolationMode::Natural).clicked() {
            setter.begin_set_parameter(&data.params.mode);
            setter.set_parameter(&data.params.mode, IsolationMode::Natural);
            setter.end_set_parameter(&data.params.mode);
        }
        if segmented_toggle(ui, "Strict", cur_mode == IsolationMode::Strict).clicked() {
            setter.begin_set_parameter(&data.params.mode);
            setter.set_parameter(&data.params.mode, IsolationMode::Strict);
            setter.end_set_parameter(&data.params.mode);
        }

        ui.add_space(4.0);

        // Sync / Async toggle
        let cur_thr = data.params.thread_mode.value();
        let next_thr = if cur_thr == ThreadMode::Async {
            ThreadMode::Sync
        } else {
            ThreadMode::Async
        };
        let thr_label = match cur_thr {
            ThreadMode::Async => "Async",
            ThreadMode::Sync => "Sync",
        };
        if pill_button(ui, thr_label, cur_thr == ThreadMode::Async, ACCENT_CYAN, true)
            .on_hover_text("Async uses a worker thread (safer for small buffers); Sync minimizes latency")
            .clicked()
        {
            setter.begin_set_parameter(&data.params.thread_mode);
            setter.set_parameter(&data.params.thread_mode, next_thr);
            setter.end_set_parameter(&data.params.thread_mode);
        }

        // Right-aligned info + Bypass
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let bypassed = data.params.bypass.value();
            if pill_button(ui, "Bypass", bypassed, ACCENT_AMBER, true).clicked() {
                setter.begin_set_parameter(&data.params.bypass);
                setter.set_parameter(&data.params.bypass, !bypassed);
                setter.end_set_parameter(&data.params.bypass);
            }
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new(format!("{:.0} kHz · {:.0} ms", sr / 1000.0, latency_ms))
                    .size(11.0)
                    .color(TEXT_MUTED),
            );
        });
    });
}

fn draw_analyzer_panel(ui: &mut egui::Ui, data: &mut EditorData, sr: f32) {
    let snap = data.shared.analyzer.snapshot_with_fft();
    let status = data.shared.status_msg.lock().clone();
    let is_enrolled = data.shared.enroller.is_enrolled();

    // Small view toggle + telemetry strip above the canvas
    ui.horizontal(|ui| {
        if segmented_toggle(ui, "Spectrum", data.view == AnalyzerView::Spectrum).clicked() {
            data.view = AnalyzerView::Spectrum;
        }
        if segmented_toggle(ui, "Envelope", data.view == AnalyzerView::Envelope).clicked() {
            data.view = AnalyzerView::Envelope;
        }
        ui.add_space(10.0);
        if !status.is_empty() {
            ui.label(egui::RichText::new(&status).size(11.0).color(TEXT_MUTED));
        } else if !is_enrolled {
            ui.label(
                egui::RichText::new("No voiceprint — click Enroll or drop WAV/JSON")
                    .size(11.0)
                    .color(ACCENT_AMBER),
            );
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(format!("GR {:.1} dB", snap.reduction_db))
                    .size(11.0)
                    .color(ACCENT_RED),
            );
            ui.add_space(12.0);
            ui.label(
                egui::RichText::new(format!("Presence {:.0}%", snap.presence_pct))
                    .size(11.0)
                    .color(ACCENT_CYAN),
            );
        });
    });

    ui.add_space(6.0);

    let desired = ui.available_size();
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, 6.0_f32, BG_PLOT);
    painter.rect_stroke(
        rect,
        6.0_f32,
        egui::Stroke::new(1.0_f32, BORDER_SUBTLE),
        egui::StrokeKind::Inside,
    );

    // Horizontal dB grid
    for db in [-60.0f32, -45.0, -30.0, -15.0] {
        let y = db_to_y(db, rect);
        painter.line_segment(
            [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 14)),
        );
        painter.text(
            egui::pos2(rect.left() + 6.0, y - 2.0),
            egui::Align2::LEFT_BOTTOM,
            format!("{:.0}", db),
            egui::FontId::proportional(9.5),
            egui::Color32::from_rgba_unmultiplied(160, 170, 190, 90),
        );
    }

    match data.view {
        AnalyzerView::Spectrum => {
            // Vertical frequency lines
            for hz in [100.0f32, 500.0, 1000.0, 3000.0, 10000.0] {
                let x = rect.left() + freq_to_norm_x(hz, sr) * rect.width();
                painter.line_segment(
                    [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
                    egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 12)),
                );
                let label = if hz >= 1000.0 {
                    format!("{:.0}k", hz / 1000.0)
                } else {
                    format!("{:.0}", hz)
                };
                painter.text(
                    egui::pos2(x + 3.0, rect.bottom() - 4.0),
                    egui::Align2::LEFT_BOTTOM,
                    label,
                    egui::FontId::proportional(9.5),
                    egui::Color32::from_rgba_unmultiplied(160, 170, 190, 95),
                );
            }

            // 7.35 kHz linear-phase Air crossover marker
            let x_air = rect.left() + freq_to_norm_x(7350.0, sr) * rect.width();
            painter.line_segment(
                [egui::pos2(x_air, rect.top() + 2.0), egui::pos2(x_air, rect.bottom() - 2.0)],
                egui::Stroke::new(
                    1.0_f32,
                    egui::Color32::from_rgba_unmultiplied(ACCENT_CYAN.r(), ACCENT_CYAN.g(), ACCENT_CYAN.b(), 85),
                ),
            );
            painter.text(
                egui::pos2(x_air + 4.0, rect.top() + 6.0),
                egui::Align2::LEFT_TOP,
                if data.shared.air_neural {
                    "AIR 7.35k · NN"
                } else {
                    "AIR 7.35k"
                },
                egui::FontId::proportional(9.0),
                egui::Color32::from_rgba_unmultiplied(ACCENT_CYAN.r(), ACCENT_CYAN.g(), ACCENT_CYAN.b(), 150),
            );

            let mut in_pts = Vec::with_capacity(SPEC_BINS);
            let mut out_pts = Vec::with_capacity(SPEC_BINS);
            for i in 0..SPEC_BINS {
                let x = rect.left() + (i as f32 / (SPEC_BINS - 1) as f32) * rect.width();
                in_pts.push(egui::pos2(x, db_to_y(snap.in_spec_db[i], rect)));
                out_pts.push(egui::pos2(x, db_to_y(snap.out_spec_db[i], rect)));
            }

            // Soft coral suppressed difference band (between input and output)
            draw_band_mesh(
                &painter,
                &in_pts,
                &out_pts,
                egui::Color32::from_rgba_unmultiplied(ACCENT_RED.r(), ACCENT_RED.g(), ACCENT_RED.b(), 36),
            );

            // Cyan extracted output curve + subtle fill
            draw_fill_to_bottom_mesh(
                &painter,
                &out_pts,
                rect.bottom() - 1.0,
                egui::Color32::from_rgba_unmultiplied(ACCENT_CYAN.r(), ACCENT_CYAN.g(), ACCENT_CYAN.b(), 28),
            );

            painter.add(egui::Shape::line(
                in_pts,
                egui::Stroke::new(1.2_f32, egui::Color32::from_rgba_unmultiplied(185, 195, 215, 110)),
            ));
            painter.add(egui::Shape::line(out_pts, egui::Stroke::new(1.8_f32, ACCENT_CYAN)));
        }
        AnalyzerView::Envelope => {
            let mut in_pts = Vec::with_capacity(ENV_HISTORY);
            let mut out_pts = Vec::with_capacity(ENV_HISTORY);
            for i in 0..ENV_HISTORY {
                let idx = (snap.env_write + i) % ENV_HISTORY;
                let x = rect.left() + (i as f32 / (ENV_HISTORY - 1) as f32) * rect.width();
                in_pts.push(egui::pos2(x, db_to_y(snap.in_env_db[idx], rect)));
                out_pts.push(egui::pos2(x, db_to_y(snap.out_env_db[idx], rect)));
            }

            draw_band_mesh(
                &painter,
                &in_pts,
                &out_pts,
                egui::Color32::from_rgba_unmultiplied(ACCENT_RED.r(), ACCENT_RED.g(), ACCENT_RED.b(), 44),
            );

            painter.add(egui::Shape::line(
                in_pts,
                egui::Stroke::new(1.2_f32, egui::Color32::from_rgba_unmultiplied(185, 195, 215, 115)),
            ));
            painter.add(egui::Shape::line(out_pts, egui::Stroke::new(1.8_f32, ACCENT_CYAN)));
        }
    }
}

fn draw_bottom_bar(ui: &mut egui::Ui, setter: &ParamSetter, data: &EditorData) {
    ui.horizontal_centered(|ui| {
        const KNOB_SLOT_W: f32 = 88.0;
        const KNOB_SPACING: f32 = 44.0;
        let total_w = ui.available_width();
        let group_w = 3.0 * KNOB_SLOT_W + 2.0 * KNOB_SPACING;
        let pad = ((total_w - group_w) * 0.5).max(0.0);
        ui.add_space(pad);

        ui.spacing_mut().item_spacing.x = KNOB_SPACING;

        draw_knob(
            ui,
            setter,
            &data.params.air,
            "AIR",
            56.0,
            ACCENT_CYAN,
            false,
        );
        draw_knob(
            ui,
            setter,
            &data.params.isolation,
            "ISOLATION",
            68.0,
            ACCENT_CYAN,
            false,
        );
        draw_knob(
            ui,
            setter,
            &data.params.output_gain,
            "OUTPUT",
            56.0,
            TEXT_PRIMARY,
            true,
        );
    });
}

fn draw_knob(
    ui: &mut egui::Ui,
    setter: &ParamSetter,
    param: &FloatParam,
    label: &str,
    diameter: f32,
    accent: egui::Color32,
    bipolar: bool,
) {
    const KNOB_SLOT_W: f32 = 88.0;
    const KNOB_SLOT_H: f32 = 68.0;
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        let size = egui::vec2(KNOB_SLOT_W, KNOB_SLOT_H);
        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
        let center = rect.center();
        let radius = diameter * 0.42;

        if response.double_clicked() {
            setter.begin_set_parameter(param);
            setter.set_parameter_normalized(param, param.default_normalized_value());
            setter.end_set_parameter(param);
        }

        if response.drag_started() {
            setter.begin_set_parameter(param);
        }
        if response.dragged() {
            let fine = ui.input(|i| i.modifiers.shift);
            let sens = if fine { 0.0012 } else { 0.0045 };
            let delta = -response.drag_delta().y * sens;
            let next = (param.unmodulated_normalized_value() + delta).clamp(0.0, 1.0);
            setter.set_parameter_normalized(param, next);
        }
        if response.drag_stopped() {
            setter.end_set_parameter(param);
        }

        if response.hovered() {
            let scroll = ui.input(|i| i.raw_scroll_delta.y);
            if scroll.abs() > 0.1 {
                setter.begin_set_parameter(param);
                let next = (param.unmodulated_normalized_value() + scroll * 0.0008).clamp(0.0, 1.0);
                setter.set_parameter_normalized(param, next);
                setter.end_set_parameter(param);
            }
        }

        let norm = param.unmodulated_normalized_value();
        let start_angle = 135.0f32.to_radians();
        let sweep = 270.0f32.to_radians();
        let end_angle = start_angle + sweep;
        let val_angle = start_angle + sweep * norm;

        let p = ui.painter();
        p.circle_filled(center, radius * 0.78, egui::Color32::from_rgb(0x1E, 0x22, 0x2A));
        p.circle_stroke(
            center,
            radius * 0.78,
            egui::Stroke::new(1.0_f32, BORDER_SUBTLE),
        );

        // Background track arc
        draw_arc(
            p,
            center,
            radius,
            start_angle,
            end_angle,
            egui::Stroke::new(3.0_f32, egui::Color32::from_rgb(0x2D, 0x33, 0x40)),
        );

        // Active arc
        let arc_start = if bipolar { start_angle + sweep * 0.5 } else { start_angle };
        let (a0, a1) = if val_angle >= arc_start {
            (arc_start, val_angle)
        } else {
            (val_angle, arc_start)
        };
        if (a1 - a0).abs() > 0.01 {
            draw_arc(p, center, radius, a0, a1, egui::Stroke::new(3.0_f32, accent));
        }

        // Indicator line
        let inner = center + egui::vec2(val_angle.cos(), val_angle.sin()) * (radius * 0.34);
        let outer = center + egui::vec2(val_angle.cos(), val_angle.sin()) * (radius * 0.70);
        p.line_segment([inner, outer], egui::Stroke::new(2.0_f32, TEXT_PRIMARY));

        // Label + formatted value
        ui.allocate_ui_with_layout(
            egui::vec2(KNOB_SLOT_W, 30.0),
            egui::Layout::top_down(egui::Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.y = 1.0;
                ui.label(
                    egui::RichText::new(param.to_string())
                        .size(11.0)
                        .color(TEXT_PRIMARY),
                );
                ui.label(
                    egui::RichText::new(label)
                        .size(9.5)
                        .color(TEXT_MUTED),
                );
            },
        );
    });
}

fn draw_arc(
    painter: &egui::Painter,
    center: egui::Pos2,
    radius: f32,
    start: f32,
    end: f32,
    stroke: egui::Stroke,
) {
    let steps = ((end - start).abs() * 14.0).ceil().max(2.0) as usize;
    let pts: Vec<egui::Pos2> = (0..=steps)
        .map(|i| {
            let t = i as f32 / steps as f32;
            let a = start + (end - start) * t;
            center + egui::vec2(a.cos(), a.sin()) * radius
        })
        .collect();
    painter.add(egui::Shape::line(pts, stroke));
}

fn pill_button(
    ui: &mut egui::Ui,
    text: &str,
    active: bool,
    accent: egui::Color32,
    enabled: bool,
) -> egui::Response {
    let fill = if active {
        egui::Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 42)
    } else {
        egui::Color32::from_rgb(0x22, 0x26, 0x2E)
    };
    let stroke = if active {
        egui::Stroke::new(1.0_f32, accent)
    } else {
        egui::Stroke::new(1.0_f32, BORDER_SUBTLE)
    };
    let color = if !enabled {
        TEXT_MUTED
    } else if active {
        accent
    } else {
        TEXT_PRIMARY
    };

    ui.add_enabled(
        enabled,
        egui::Button::new(egui::RichText::new(text).size(11.0).color(color))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(4.0_f32)
            .min_size(egui::vec2(0.0, 24.0)),
    )
}

fn segmented_toggle(ui: &mut egui::Ui, text: &str, active: bool) -> egui::Response {
    pill_button(ui, text, active, ACCENT_CYAN, true)
}

fn draw_band_mesh(
    painter: &egui::Painter,
    top_pts: &[egui::Pos2],
    bot_pts: &[egui::Pos2],
    color: egui::Color32,
) {
    let n = top_pts.len().min(bot_pts.len());
    if n < 2 {
        return;
    }
    let mut mesh = egui::Mesh::default();
    for i in 0..n - 1 {
        let t0 = top_pts[i];
        let t1 = top_pts[i + 1];
        let b0 = egui::pos2(t0.x, bot_pts[i].y.max(t0.y));
        let b1 = egui::pos2(t1.x, bot_pts[i + 1].y.max(t1.y));
        let h0 = b0.y - t0.y;
        let h1 = b1.y - t1.y;
        if !t0.y.is_finite()
            || !t1.y.is_finite()
            || !b0.y.is_finite()
            || !b1.y.is_finite()
            || (h0 < 0.5 && h1 < 0.5)
        {
            continue;
        }
        let base = mesh.vertices.len() as u32;
        mesh.colored_vertex(t0, color);
        mesh.colored_vertex(t1, color);
        mesh.colored_vertex(b1, color);
        mesh.colored_vertex(b0, color);
        if h0 >= 0.5 {
            mesh.add_triangle(base, base + 1, base + 3);
        }
        if h1 >= 0.5 {
            mesh.add_triangle(base + 1, base + 2, base + 3);
        }
    }
    if !mesh.is_empty() {
        painter.add(egui::Shape::mesh(mesh));
    }
}

fn draw_fill_to_bottom_mesh(
    painter: &egui::Painter,
    pts: &[egui::Pos2],
    bottom_y: f32,
    color: egui::Color32,
) {
    if pts.len() < 2 || !bottom_y.is_finite() {
        return;
    }
    let mut mesh = egui::Mesh::default();
    for i in 0..pts.len() - 1 {
        let t0 = pts[i];
        let t1 = pts[i + 1];
        let b0 = egui::pos2(t0.x, bottom_y.max(t0.y));
        let b1 = egui::pos2(t1.x, bottom_y.max(t1.y));
        let h0 = b0.y - t0.y;
        let h1 = b1.y - t1.y;
        if !t0.y.is_finite() || !t1.y.is_finite() || (h0 < 0.5 && h1 < 0.5) {
            continue;
        }
        let base = mesh.vertices.len() as u32;
        mesh.colored_vertex(t0, color);
        mesh.colored_vertex(t1, color);
        mesh.colored_vertex(b1, color);
        mesh.colored_vertex(b0, color);
        if h0 >= 0.5 {
            mesh.add_triangle(base, base + 1, base + 3);
        }
        if h1 >= 0.5 {
            mesh.add_triangle(base + 1, base + 2, base + 3);
        }
    }
    if !mesh.is_empty() {
        painter.add(egui::Shape::mesh(mesh));
    }
}

fn db_to_y(db: f32, rect: egui::Rect) -> f32 {
    let top = rect.top() + 1.0;
    let bottom = (rect.bottom() - 1.0).max(top);
    if !db.is_finite() {
        return bottom;
    }
    let norm = ((db.clamp(-80.0, 0.0) + 80.0) / 80.0).clamp(0.0, 1.0);
    bottom - norm * (bottom - top)
}

fn finish_recording_async(params: Arc<VoxLockParams>, shared: Arc<UiShared>, sr: f32) {
    shared.recording.store(false, Ordering::Relaxed);
    let raw = std::mem::take(&mut *shared.record_buf.lock());
    shared.is_busy.store(true, Ordering::Relaxed);
    *shared.status_msg.lock() = "Extracting voiceprint…".to_string();

    thread::spawn(move || {
        let pcm16k = resample_offline(&raw, sr.round() as u32, 16_000);
        let res = shared.enroller.enroll_from_16k(&pcm16k);
        match res {
            Ok(enr) => {
                *params.enrollment_json.lock() = enr.to_state_string();
                *shared.status_msg.lock() = format!("Enrolled ({} phrase{})", enr.phrase_count, if enr.phrase_count == 1 { "" } else { "s" });
            }
            Err(e) => {
                *shared.status_msg.lock() = e;
            }
        }
        shared.is_busy.store(false, Ordering::Relaxed);
    });
}

fn import_path_async(path: std::path::PathBuf, params: Arc<VoxLockParams>, shared: Arc<UiShared>) {
    shared.is_busy.store(true, Ordering::Relaxed);
    *shared.status_msg.lock() = "Loading voiceprint…".to_string();

    thread::spawn(move || {
        let is_json = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("json"))
            .unwrap_or(false);

        let result = if is_json {
            NeuralVoiceEnrollment::load_from_json_file(&path).and_then(|enr| {
                shared.enroller.apply_enrollment(enr.clone())?;
                Ok(enr)
            })
        } else {
            decode_audio_file_to_16k(&path)
                .and_then(|pcm16k| shared.enroller.enroll_from_16k(&pcm16k))
        };

        match result {
            Ok(enr) => {
                *params.enrollment_json.lock() = enr.to_state_string();
                *shared.status_msg.lock() = format!(
                    "Loaded {} ({} phrase{})",
                    path.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
                    enr.phrase_count.max(1),
                    if enr.phrase_count == 1 { "" } else { "s" }
                );
            }
            Err(e) => {
                *shared.status_msg.lock() = e;
            }
        }
        shared.is_busy.store(false, Ordering::Relaxed);
    });
}

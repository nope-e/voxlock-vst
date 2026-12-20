use std::sync::Arc;

use nih_plug::prelude::*;
use nih_plug_egui::EguiState;
use parking_lot::Mutex;

#[derive(Enum, PartialEq, Eq, Clone, Copy, Debug)]
pub enum IsolationMode {
    #[name = "Natural"]
    Natural,
    #[name = "Strict"]
    Strict,
}

#[derive(Enum, PartialEq, Eq, Clone, Copy, Debug)]
pub enum ThreadMode {
    #[name = "Sync"]
    Sync,
    #[name = "Async"]
    Async,
}

#[derive(Params)]
pub struct VoxLockParams {
    #[persist = "editor-state"]
    pub editor_state: Arc<EguiState>,

    /// Serialized `NeuralVoiceEnrollment` JSON stored directly in the DAW preset state.
    #[persist = "enrollment"]
    pub enrollment_json: Mutex<String>,

    /// 0..1 target speaker isolation dry/wet amount.
    #[id = "iso"]
    pub isolation: FloatParam,

    /// 0..1 neural 7.35–24 kHz Air-band mask recovery amount (falls back to rule-based gate if model absent).
    #[id = "air"]
    pub air: FloatParam,

    /// -12..+12 dB output trim.
    #[id = "out"]
    pub output_gain: FloatParam,

    /// Natural (organic blend) vs Strict (zero dry at 100%).
    #[id = "mode"]
    pub mode: EnumParam<IsolationMode>,

    /// Sync (lower latency) vs Async (dedicated worker thread for small DAW buffers).
    #[id = "thr"]
    pub thread_mode: EnumParam<ThreadMode>,

    /// Latency-aligned bypass.
    #[id = "bypass"]
    pub bypass: BoolParam,
}

impl Default for VoxLockParams {
    fn default() -> Self {
        Self {
            editor_state: EguiState::from_size(760, 464),
            enrollment_json: Mutex::new(String::new()),

            isolation: FloatParam::new(
                "Isolation",
                0.85,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_smoother(SmoothingStyle::Linear(15.0))
            .with_unit("%")
            .with_value_to_string(formatters::v2s_f32_percentage(0))
            .with_string_to_value(formatters::s2v_f32_percentage()),

            air: FloatParam::new("Air", 0.65, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_smoother(SmoothingStyle::Linear(15.0))
                .with_unit("%")
                .with_value_to_string(formatters::v2s_f32_percentage(0))
                .with_string_to_value(formatters::s2v_f32_percentage()),

            output_gain: FloatParam::new(
                "Output",
                0.0,
                FloatRange::Linear {
                    min: -12.0,
                    max: 12.0,
                },
            )
            .with_smoother(SmoothingStyle::Linear(10.0))
            .with_unit(" dB")
            .with_value_to_string(formatters::v2s_f32_rounded(1)),

            mode: EnumParam::new("Mode", IsolationMode::Natural),
            thread_mode: EnumParam::new("Thread", ThreadMode::Async),
            bypass: BoolParam::new("Bypass", false).make_bypass(),
        }
    }
}

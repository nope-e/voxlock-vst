use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use nih_plug::prelude::*;
use parking_lot::Mutex;

pub mod air;
pub mod analyzer;
pub mod editor;
pub mod engine;
pub mod enrollment;
pub mod params;
pub mod resampler;

use analyzer::AnalyzerState;
use editor::UiShared;
use engine::{EnrollHandle, VoxLockEngine, ASYNC_EXTRA_LATENCY_48K, BASE_LATENCY_48K_SYNC};
use enrollment::NeuralVoiceEnrollment;
use params::{IsolationMode, ThreadMode, VoxLockParams};
use resampler::{StreamingResampler, HOST_SAMPLE_RATE};

pub struct VoxLockPlugin {
    params: Arc<VoxLockParams>,
    engine: Arc<Mutex<VoxLockEngine>>,
    enroller: EnrollHandle,
    analyzer: Arc<AnalyzerState>,
    recording: Arc<AtomicBool>,
    record_buf: Arc<Mutex<Vec<f32>>>,
    host_sample_rate: Arc<Mutex<f32>>,
    latency_ms: Arc<Mutex<f32>>,
    status_msg: Arc<Mutex<String>>,
    is_busy: Arc<AtomicBool>,
    air_neural: bool,

    sample_rate: f32,
    is_offline: bool,
    in_resampler: StreamingResampler,
    out_resampler: StreamingResampler,
    mono_in: Vec<f32>,
    mono_48k_in: Vec<f32>,
    mono_48k_out: Vec<f32>,
    mono_out: Vec<f32>,
    dry_aligned: Vec<f32>,
    analyzer_out: Vec<f32>,
    bypass_delay: Vec<f32>,
    bypass_pos: usize,
    reported_latency: u32,
    was_bypassed: bool,
    applied_state_hash: u64,
}

impl Default for VoxLockPlugin {
    fn default() -> Self {
        let engine = VoxLockEngine::new();
        let enroller = engine.enroll_handle();
        let air_neural = engine.air_model_ready;
        let status = if engine.model_ready {
            String::new()
        } else {
            engine.diagnostics.clone()
        };
        Self {
            params: Arc::new(VoxLockParams::default()),
            engine: Arc::new(Mutex::new(engine)),
            enroller,
            analyzer: Arc::new(AnalyzerState::new(HOST_SAMPLE_RATE as f32)),
            recording: Arc::new(AtomicBool::new(false)),
            record_buf: Arc::new(Mutex::new(Vec::with_capacity(HOST_SAMPLE_RATE * 12))),
            host_sample_rate: Arc::new(Mutex::new(HOST_SAMPLE_RATE as f32)),
            latency_ms: Arc::new(Mutex::new(
                (BASE_LATENCY_48K_SYNC + ASYNC_EXTRA_LATENCY_48K) as f32 * 1000.0
                    / HOST_SAMPLE_RATE as f32,
            )),
            status_msg: Arc::new(Mutex::new(status)),
            is_busy: Arc::new(AtomicBool::new(false)),
            air_neural,
            sample_rate: HOST_SAMPLE_RATE as f32,
            is_offline: false,
            in_resampler: StreamingResampler::new(HOST_SAMPLE_RATE as f64, HOST_SAMPLE_RATE as f64),
            out_resampler: StreamingResampler::new(HOST_SAMPLE_RATE as f64, HOST_SAMPLE_RATE as f64),
            mono_in: Vec::with_capacity(4096),
            mono_48k_in: Vec::with_capacity(4096),
            mono_48k_out: Vec::with_capacity(4096),
            mono_out: Vec::with_capacity(4096),
            dry_aligned: Vec::with_capacity(4096),
            analyzer_out: Vec::with_capacity(4096),
            bypass_delay: vec![0.0; BASE_LATENCY_48K_SYNC + ASYNC_EXTRA_LATENCY_48K + 512],
            bypass_pos: 0,
            reported_latency: (BASE_LATENCY_48K_SYNC + ASYNC_EXTRA_LATENCY_48K) as u32,
            was_bypassed: false,
            applied_state_hash: 0,
        }
    }
}

impl VoxLockPlugin {
    fn compute_latency_samples(&self, use_async: bool) -> u32 {
        let core_48k = BASE_LATENCY_48K_SYNC
            + if use_async {
                ASYNC_EXTRA_LATENCY_48K
            } else {
                0
            };
        let core_host = (core_48k as f64 * (self.sample_rate as f64 / HOST_SAMPLE_RATE as f64))
            .round() as usize;
        let rs_in = self.in_resampler.latency_in_samples();
        let rs_out = (self.out_resampler.latency_in_samples() as f64
            * (self.sample_rate as f64 / HOST_SAMPLE_RATE as f64))
            .round() as usize;
        (core_host + rs_in + rs_out) as u32
    }

    fn restore_enrollment_from_params_if_needed(&mut self) {
        let raw = self.params.enrollment_json.lock().clone();
        if raw.is_empty() {
            return;
        }
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        raw.hash(&mut h);
        let hash = h.finish();
        if hash == self.applied_state_hash {
            return;
        }
        self.applied_state_hash = hash;
        if let Some(enr) = NeuralVoiceEnrollment::from_state_string(&raw) {
            if self.enroller.apply_enrollment(enr).is_ok() {
                *self.status_msg.lock() = "Voiceprint restored".to_string();
            }
        }
    }
}

impl Plugin for VoxLockPlugin {
    const NAME: &'static str = "VoxLock";
    const VENDOR: &'static str = "SoloVoice";
    const URL: &'static str = "https://github.com/SoloVoice-AI";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(1),
            main_output_channels: NonZeroU32::new(1),
            ..AudioIOLayout::const_default()
        },
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(2),
            main_output_channels: NonZeroU32::new(2),
            ..AudioIOLayout::const_default()
        },
    ];

    const SAMPLE_ACCURATE_AUTOMATION: bool = true;

    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn initialize(
        &mut self,
        _audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        context: &mut impl InitContext<Self>,
    ) -> bool {
        self.sample_rate = buffer_config.sample_rate;
        self.is_offline = buffer_config.process_mode == ProcessMode::Offline;
        *self.host_sample_rate.lock() = self.sample_rate;
        self.analyzer.set_sample_rate(self.sample_rate);

        self.in_resampler =
            StreamingResampler::new(self.sample_rate as f64, HOST_SAMPLE_RATE as f64);
        self.out_resampler =
            StreamingResampler::new(HOST_SAMPLE_RATE as f64, self.sample_rate as f64);

        let use_async = !self.is_offline && self.params.thread_mode.value() == ThreadMode::Async;
        let bypassed = self.params.bypass.value();
        self.was_bypassed = bypassed;
        let active_lat = self.compute_latency_samples(use_async);
        let lat = if bypassed { 0 } else { active_lat };
        self.reported_latency = lat;
        self.bypass_delay = vec![0.0; active_lat.max(1) as usize];
        self.bypass_pos = 0;
        *self.latency_ms.lock() = lat as f32 * 1000.0 / self.sample_rate.max(1.0);
        context.set_latency_samples(lat);

        self.restore_enrollment_from_params_if_needed();
        self.engine.lock().reset_stream(use_async);
        true
    }

    fn reset(&mut self) {
        self.in_resampler.reset();
        self.out_resampler.reset();
        self.bypass_delay.fill(0.0);
        self.bypass_pos = 0;
        let use_async = !self.is_offline && self.params.thread_mode.value() == ThreadMode::Async;
        self.engine.lock().reset_stream(use_async);
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let num_samples = buffer.samples();
        let num_channels = buffer.channels();
        if num_samples == 0 || num_channels == 0 {
            return ProcessStatus::Normal;
        }

        // Offline render / bounce always forces Sync mode so frames are never dropped
        let use_async = !self.is_offline && self.params.thread_mode.value() == ThreadMode::Async;
        let bypassed = self.params.bypass.value();
        let active_lat = self.compute_latency_samples(use_async);
        let target_lat = if bypassed { 0 } else { active_lat };
        if target_lat != self.reported_latency {
            self.reported_latency = target_lat;
            *self.latency_ms.lock() = target_lat as f32 * 1000.0 / self.sample_rate.max(1.0);
            context.set_latency_samples(target_lat);
        }

        // Sum channels to mono input buffer
        self.mono_in.clear();
        let inv_ch = 1.0 / num_channels as f32;
        for mut frame in buffer.iter_samples() {
            let mut sum = 0.0f32;
            for ch in frame.iter_mut() {
                sum += *ch;
            }
            self.mono_in.push(sum * inv_ch);
        }

        // Feed enrollment recorder directly from raw input if active
        if self.recording.load(Ordering::Relaxed) {
            if let Some(mut rec) = self.record_buf.try_lock() {
                rec.extend_from_slice(&self.mono_in);
            }
        }

        let iso = self.params.isolation.smoothed.next_step(num_samples as u32);
        let air = self.params.air.smoothed.next_step(num_samples as u32);
        let out_db = self.params.output_gain.smoothed.next_step(num_samples as u32);
        let out_gain = util::db_to_gain(out_db);
        let strict = self.params.mode.value() == IsolationMode::Strict;

        // True zero-latency, zero-CPU bypass: leave host buffer untouched and skip inference.
        if bypassed {
            self.analyzer.push_block(&self.mono_in, &self.mono_in, 1.0);
            self.was_bypassed = true;
            return ProcessStatus::Normal;
        }

        // Flush stale buffers when transitioning back from bypass.
        if self.was_bypassed {
            self.was_bypassed = false;
            self.in_resampler.reset();
            self.out_resampler.reset();
            self.bypass_delay.resize(active_lat.max(1) as usize, 0.0);
            self.bypass_delay.fill(0.0);
            self.bypass_pos = 0;
            if let Some(mut eng) = self.engine.try_lock() {
                eng.reset_stream(use_async);
            }
        } else if self.bypass_delay.len() != active_lat.max(1) as usize {
            self.bypass_delay.resize(active_lat.max(1) as usize, 0.0);
            self.bypass_delay.fill(0.0);
            self.bypass_pos = 0;
        }

        // Keep dry reference delay line aligned strictly for analyzer comparison while active.
        let dlen = self.bypass_delay.len().max(1);
        self.dry_aligned.clear();
        for &s in &self.mono_in {
            self.dry_aligned.push(self.bypass_delay[self.bypass_pos]);
            self.bypass_delay[self.bypass_pos] = s;
            self.bypass_pos += 1;
            if self.bypass_pos >= dlen {
                self.bypass_pos = 0;
            }
        }

        // Run VoxLock engine @ 48 kHz
        let presence: f32;
        {
            self.in_resampler.process(&self.mono_in, &mut self.mono_48k_in);
            self.mono_48k_out.resize(self.mono_48k_in.len(), 0.0);

            if let Some(mut eng) = self.engine.try_lock() {
                eng.process_48k(
                    &self.mono_48k_in,
                    &mut self.mono_48k_out,
                    iso,
                    air,
                    strict,
                    use_async,
                );
                presence = eng.smoothed_presence();
            } else {
                // Fallback if briefly contended — pass dry safely
                self.mono_48k_out.copy_from_slice(&self.mono_48k_in);
                presence = 1.0;
            }

            self.out_resampler.process(&self.mono_48k_out, &mut self.mono_out);
        }

        // Write processed output
        self.analyzer_out.clear();
        for (i, mut frame) in buffer.iter_samples().enumerate() {
            let wet_s = self.mono_out.get(i).copied().unwrap_or(0.0);
            let y = wet_s * out_gain;
            self.analyzer_out.push(y);
            for ch in frame.iter_mut() {
                *ch = y;
            }
        }

        self.analyzer.push_block(&self.dry_aligned, &self.analyzer_out, presence);
        ProcessStatus::Normal
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Box<dyn Editor>> {
        let shared = Arc::new(UiShared {
            analyzer: self.analyzer.clone(),
            enroller: self.enroller.clone(),
            recording: self.recording.clone(),
            record_buf: self.record_buf.clone(),
            host_sample_rate: self.host_sample_rate.clone(),
            latency_ms: self.latency_ms.clone(),
            status_msg: self.status_msg.clone(),
            is_busy: self.is_busy.clone(),
            air_neural: self.air_neural,
        });
        editor::create_editor(self.params.clone(), shared)
    }
}

impl ClapPlugin for VoxLockPlugin {
    const CLAP_ID: &'static str = "com.solovoice.voxlock";
    const CLAP_DESCRIPTION: Option<&'static str> =
        Some("Pure VoxLock TSE-BSRNN target-speaker extraction plugin");
    const CLAP_MANUAL_URL: Option<&'static str> = Some(Self::URL);
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::AudioEffect,
        ClapFeature::Restoration,
        ClapFeature::Mono,
        ClapFeature::Stereo,
    ];
}

impl Vst3Plugin for VoxLockPlugin {
    const VST3_CLASS_ID: [u8; 16] = *b"SoloVoiceVoxLock";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[
        Vst3SubCategory::Fx,
        Vst3SubCategory::Restoration,
        Vst3SubCategory::Mono,
        Vst3SubCategory::Stereo,
    ];
}

nih_export_clap!(VoxLockPlugin);
nih_export_vst3!(VoxLockPlugin);

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};

use crossbeam_channel::{bounded, Receiver, Sender};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use parking_lot::Mutex;
use rtrb::{Consumer, Producer, RingBuffer};

use crate::air::{AirMaskRunner, ErbFilterbank48k, AIR_HOP};
use crate::enrollment::{
    check_enrollment_signal, concat_tensors_along_axis, extract_active_3sec_phrases,
    NeuralVoiceEnrollment, PHRASE_SAMPLES_16K,
};
use crate::resampler::{
    build_lowpass_fir_coeffs, LinearPhaseSplit, DECIM_FACTOR, FIR_HALF, FIR_TAPS,
    HOST_SAMPLE_RATE, UP_HIST_LEN,
};

pub const NFFT: usize = 512;
pub const HOP_16K: usize = 256; // 16 ms @ 16 kHz
pub const FRAMES_PER_INFERENCE: usize = 2; // 32 ms per ONNX call
pub const STEP_16K: usize = HOP_16K * FRAMES_PER_INFERENCE; // 512
pub const STEP_48K: usize = STEP_16K * DECIM_FACTOR; // 1536 (32 ms @ 48 kHz)
pub const HOP_48K: usize = HOP_16K * DECIM_FACTOR; // 768 (16 ms @ 48 kHz)
const NETWORK_SCALE_GAIN: f32 = -0.5;
const AIR_DELAY_CAP: usize = 8192; // power of 2
const AIR_DELAY_MASK: usize = AIR_DELAY_CAP - 1;
const AIR_ALIGN_DELAY_48K: usize = HOP_48K + FIR_HALF - 2; // 796
const OUT_RING_CAP: usize = HOST_SAMPLE_RATE; // 1 s

/// Algorithmic base latency @ 48 kHz in Sync mode (32 ms ring pre-seed + 16 ms STFT + 30 decimate + 30 interp + 16 ms Air STFT/ISTFT).
pub const BASE_LATENCY_48K_SYNC: usize = STEP_48K + HOP_48K + FIR_HALF + FIR_HALF + AIR_HOP;
/// Extra 1-step buffer budget when Async worker thread is active.
pub const ASYNC_EXTRA_LATENCY_48K: usize = STEP_48K;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

#[derive(Clone, Debug)]
pub struct AssetPaths {
    pub ort_dll: Option<PathBuf>,
    pub enroll_onnx: Option<PathBuf>,
    pub chunk_onnx: Option<PathBuf>,
    pub air_onnx: Option<PathBuf>,
    pub searched: Vec<PathBuf>,
}

/// Discovers `onnxruntime.dll` and `Models/{enroll,chunk_q8_mlp}.onnx` relative to the plugin binary.
pub fn locate_assets() -> AssetPaths {
    let mut dirs = Vec::<PathBuf>::new();

    if let Ok(env_dir) = std::env::var("VOXLOCK_MODELS_DIR") {
        let p = PathBuf::from(env_dir);
        dirs.push(p.clone());
        dirs.push(p.join("Models"));
    }

    if let Some(plugin_dir) = current_module_dir() {
        dirs.push(plugin_dir.clone());
        dirs.push(plugin_dir.join("Models"));
        if let Some(parent) = plugin_dir.parent() {
            dirs.push(parent.join("Resources"));
            dirs.push(parent.join("Resources").join("Models"));
            if let Some(gp) = parent.parent() {
                dirs.push(gp.join("Models"));
                dirs.push(gp.to_path_buf());
            }
        }
    }

    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let base = PathBuf::from(local_app).join("VoxLock");
        dirs.push(base.clone());
        dirs.push(base.join("Models"));
    }

    let find_file = |name: &str| -> Option<PathBuf> {
        dirs.iter().map(|d| d.join(name)).find(|p| p.is_file())
    };

    AssetPaths {
        ort_dll: find_file("onnxruntime.dll"),
        enroll_onnx: find_file("enroll.onnx"),
        chunk_onnx: find_file("chunk_q8_mlp.onnx"),
        air_onnx: find_file("air_mask.onnx"),
        searched: dirs,
    }
}

#[cfg(windows)]
fn current_module_dir() -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleFileNameW, GetModuleHandleExW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
        GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    };

    unsafe {
        let mut hmod: HMODULE = std::ptr::null_mut();
        let addr = current_module_dir as *const () as *const u16;
        let ok = GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            addr,
            &mut hmod,
        );
        if ok == 0 || hmod.is_null() {
            return None;
        }
        let mut buf = vec![0u16; 1024];
        let len = GetModuleFileNameW(hmod, buf.as_mut_ptr(), buf.len() as u32) as usize;
        if len == 0 {
            return None;
        }
        let s = OsString::from_wide(&buf[..len]);
        PathBuf::from(s).parent().map(|p| p.to_path_buf())
    }
}

#[cfg(not(windows))]
fn current_module_dir() -> Option<PathBuf> {
    std::env::current_exe().ok()?.parent().map(|p| p.to_path_buf())
}

pub(crate) fn ensure_ort_env(dll_path: Option<&Path>) -> Result<&'static Environment, String> {
    ORT_ENV
        .get_or_init(|| {
            let builder = if let Some(path) = dll_path {
                ort::init_from(path)
            } else {
                ort::init_from("onnxruntime.dll")
            }
            .map_err(|e| format!("ORT load failed: {e}"))?;
            builder
                .build()
                .map_err(|e| format!("ORT init failed: {e}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Shared immutable model state + enrollment tensors (kept behind Arc so UI/background tasks never block audio).
struct SharedEnrollState {
    enrollment: Option<NeuralVoiceEnrollment>,
    enroll_n_shape: Vec<usize>,
    enroll_n_data: Vec<f32>,
    k_shape: Vec<usize>,
    k_data: Vec<f32>,
    v_shape: Vec<usize>,
    v_data: Vec<f32>,
    h_init: Vec<f32>,
    c_init: Vec<f32>,
    version: u64,
}

impl Default for SharedEnrollState {
    fn default() -> Self {
        Self {
            enrollment: None,
            enroll_n_shape: Vec::new(),
            enroll_n_data: Vec::new(),
            k_shape: Vec::new(),
            k_data: Vec::new(),
            v_shape: Vec::new(),
            v_data: Vec::new(),
            h_init: Vec::new(),
            c_init: Vec::new(),
            version: 0,
        }
    }
}

struct OrtChunkRunner {
    session: Session,
    lstm_shape: Vec<usize>,
    lstm_len: usize,
    supports_dynamic_phrases: bool,
    win2: [f32; NFFT],
    stft_history: [f32; HOP_16K + STEP_16K],
    ola_buf: [f32; NFFT + STEP_16K],
    env_buf: [f32; NFFT + STEP_16K],
    h_state: Vec<f32>,
    c_state: Vec<f32>,
    applied_version: u64,
}

impl OrtChunkRunner {
    fn load(env: &Environment, chunk_path: &Path) -> Result<Self, String> {
        let session = Session::builder(env)
            .map_err(|e| format!("Session builder error: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| format!("Opt level error: {e}"))?
            .with_intra_threads(1)
            .map_err(|e| format!("Thread config error: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("Inter-thread config error: {e}"))?
            .with_config_entry("session.intra_op.allow_spinning", "0")
            .map_err(|e| format!("Spin config error: {e}"))?
            .commit_from_file(chunk_path)
            .map_err(|e| format!("Load chunk_q8_mlp.onnx failed: {e}"))?;

        let h_dims = session
            .inputs()
            .iter()
            .find(|i| i.name() == "h")
            .and_then(|i| i.dtype().tensor_shape())
            .ok_or_else(|| "Missing `h` tensor metadata in chunk model".to_string())?;
        let lstm_shape: Vec<usize> = h_dims
            .iter()
            .map(|&d| if d <= 0 { 1 } else { d as usize })
            .collect();
        let lstm_len: usize = lstm_shape.iter().product();

        let supports_dynamic_phrases = session
            .inputs()
            .iter()
            .find(|i| i.name() == "enroll_n")
            .and_then(|i| i.dtype().tensor_shape())
            .map(|sh| sh.len() > 1 && sh[1] <= 0)
            .unwrap_or(false);

        let mut win2 = [0.0f32; NFFT];
        for (n, v) in win2.iter_mut().enumerate() {
            let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * n as f32 / NFFT as f32).cos();
            *v = w * w;
        }

        let mut runner = Self {
            session,
            lstm_shape,
            lstm_len,
            supports_dynamic_phrases,
            win2,
            stft_history: [0.0; HOP_16K + STEP_16K],
            ola_buf: [0.0; NFFT + STEP_16K],
            env_buf: [0.0; NFFT + STEP_16K],
            h_state: vec![0.0; lstm_len],
            c_state: vec![0.0; lstm_len],
            applied_version: 0,
        };
        runner.reset_ola();
        Ok(runner)
    }

    fn reset_ola(&mut self) {
        self.stft_history.fill(0.0);
        self.ola_buf.fill(0.0);
        self.env_buf.fill(0.0);
        self.env_buf[..HOP_16K].copy_from_slice(&self.win2[HOP_16K..]);
    }

    fn reset_from_cached(&mut self, enroll: &SharedEnrollState) {
        if enroll.h_init.len() == self.lstm_len && enroll.c_init.len() == self.lstm_len {
            self.h_state.copy_from_slice(&enroll.h_init);
            self.c_state.copy_from_slice(&enroll.c_init);
        } else {
            self.h_state.fill(0.0);
            self.c_state.fill(0.0);
        }
        self.reset_ola();
        self.applied_version = enroll.version;
    }

    fn warm_start(&mut self, enroll: &NeuralVoiceEnrollment) -> (Vec<f32>, Vec<f32>) {
        self.h_state.fill(0.0);
        self.c_state.fill(0.0);
        self.reset_ola();

        let silence = [0.0f32; STEP_16K];
        let mut discard = [0.0f32; STEP_16K];

        // 10 steps (320 ms) ambient silence
        for _ in 0..10 {
            let _ = self.run_step_raw(&silence, enroll, &mut discard);
        }
        // Enrolled voice warmup steps
        if enroll.warmup_voice16k.len() >= STEP_16K {
            for chunk in enroll.warmup_voice16k.chunks_exact(STEP_16K) {
                let _ = self.run_step_raw(chunk, enroll, &mut discard);
            }
        }
        // 6 steps (192 ms) trailing silence
        for _ in 0..6 {
            let _ = self.run_step_raw(&silence, enroll, &mut discard);
        }

        let h_init = self.h_state.clone();
        let c_init = self.c_state.clone();
        self.reset_ola();
        (h_init, c_init)
    }

    fn run_step_raw(
        &mut self,
        new_step: &[f32],
        enroll: &NeuralVoiceEnrollment,
        out_step: &mut [f32; STEP_16K],
    ) -> Result<(), String> {
        self.run_step_tensors(
            new_step,
            &enroll.enroll_n_shape,
            &enroll.enroll_n_data,
            &enroll.k_shape,
            &enroll.k_data,
            &enroll.v_shape,
            &enroll.v_data,
            out_step,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_step_tensors(
        &mut self,
        new_step: &[f32],
        enr_shape: &[usize],
        enr_data: &[f32],
        k_shape: &[usize],
        k_data: &[f32],
        v_shape: &[usize],
        v_data: &[f32],
        out_step: &mut [f32; STEP_16K],
    ) -> Result<(), String> {
        self.stft_history.copy_within(STEP_16K..HOP_16K + STEP_16K, 0);
        self.stft_history[HOP_16K..HOP_16K + STEP_16K].copy_from_slice(&new_step[..STEP_16K]);

        let wav_val = TensorRef::from_array_view(([1usize, HOP_16K + STEP_16K], self.stft_history.as_slice()))
            .map_err(|e| e.to_string())?;
        let enr_val = TensorRef::from_array_view((enr_shape, enr_data)).map_err(|e| e.to_string())?;
        let k_val = TensorRef::from_array_view((k_shape, k_data)).map_err(|e| e.to_string())?;
        let v_val = TensorRef::from_array_view((v_shape, v_data)).map_err(|e| e.to_string())?;
        let h_val = TensorRef::from_array_view((self.lstm_shape.as_slice(), self.h_state.as_slice()))
            .map_err(|e| e.to_string())?;
        let c_val = TensorRef::from_array_view((self.lstm_shape.as_slice(), self.c_state.as_slice()))
            .map_err(|e| e.to_string())?;

        let outputs = self
            .session
            .run(ort::inputs![
                "wav" => wav_val,
                "enroll_n" => enr_val,
                "k" => k_val,
                "v" => v_val,
                "h" => h_val,
                "c" => c_val,
            ])
            .map_err(|e| format!("ORT run error: {e}"))?;

        let (_, frames) = outputs["frames"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let (_, h_out) = outputs["h_out"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let (_, c_out) = outputs["c_out"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;

        let h_copy = h_out.len().min(self.h_state.len());
        self.h_state[..h_copy].copy_from_slice(&h_out[..h_copy]);
        let c_copy = c_out.len().min(self.c_state.len());
        self.c_state[..c_copy].copy_from_slice(&c_out[..c_copy]);

        // Overlap-add k = 2 frames of length NFFT = 512 at offsets 0 and HOP_16K
        for j in 0..FRAMES_PER_INFERENCE {
            let ola_off = j * HOP_16K;
            let frame_off = j * NFFT;
            for n in 0..NFFT {
                self.ola_buf[ola_off + n] += frames[frame_off + n];
                self.env_buf[ola_off + n] += self.win2[n];
            }
        }

        // Emit STEP_16K completed samples
        for n in 0..STEP_16K {
            let denom = if self.env_buf[n] > 1e-11 {
                self.env_buf[n]
            } else {
                1.0
            };
            out_step[n] = (self.ola_buf[n] / denom) * NETWORK_SCALE_GAIN;
        }

        let tail = self.ola_buf.len() - STEP_16K;
        self.ola_buf.copy_within(STEP_16K..STEP_16K + tail, 0);
        self.ola_buf[tail..].fill(0.0);
        self.env_buf.copy_within(STEP_16K..STEP_16K + tail, 0);
        self.env_buf[tail..].fill(0.0);

        Ok(())
    }
}

#[derive(Clone)]
struct StepResult {
    tse_low_48k: [f32; STEP_48K],
    dry_low_48k: [f32; STEP_48K],
    neural_air_48k: [f32; STEP_48K],
    dry_high_48k: [f32; STEP_48K],
    raw_presence: f32,
    valid_tse: bool,
    valid_air_nn: bool,
}

impl StepResult {
    fn default_boxed() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut Self };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        let mut b = unsafe { Box::from_raw(ptr) };
        b.raw_presence = 1.0;
        b
    }
}

impl Default for StepResult {
    fn default() -> Self {
        Self {
            tse_low_48k: [0.0; STEP_48K],
            dry_low_48k: [0.0; STEP_48K],
            neural_air_48k: [0.0; STEP_48K],
            dry_high_48k: [0.0; STEP_48K],
            raw_presence: 1.0,
            valid_tse: false,
            valid_air_nn: false,
        }
    }
}

fn boxed_zeroed_f32_array<const N: usize>() -> Box<[f32; N]> {
    vec![0.0_f32; N].into_boxed_slice().try_into().unwrap()
}

struct AsyncJob {
    samples_16k: [f32; STEP_16K],
    mix_48k: [f32; STEP_48K],
    high_48k: [f32; STEP_48K],
    reset: bool,
}

#[inline]
fn upsample_16k_step(
    fir_coeffs: &[f32; FIR_TAPS],
    up_hist: &mut [f32; UP_HIST_LEN],
    in_16k: &[f32; STEP_16K],
    out_48k: &mut [f32; STEP_48K],
) {
    let mut out_idx = 0usize;
    for &s in in_16k {
        up_hist.copy_within(0..UP_HIST_LEN - 1, 1);
        up_hist[0] = s;
        for phase in 0..DECIM_FACTOR {
            let mut interp = 0.0_f32;
            let mut tap_idx = phase;
            let mut hist_idx = 0usize;
            while tap_idx < FIR_TAPS {
                interp += up_hist[hist_idx] * fir_coeffs[tap_idx];
                tap_idx += DECIM_FACTOR;
                hist_idx += 1;
            }
            out_48k[out_idx] = interp * DECIM_FACTOR as f32;
            out_idx += 1;
        }
    }
}

#[inline]
fn delay_by_hop(delay_buf: &mut [f32; AIR_HOP], src: &[f32; STEP_48K], dst: &mut [f32; STEP_48K]) {
    dst[..AIR_HOP].copy_from_slice(delay_buf);
    dst[AIR_HOP..STEP_48K].copy_from_slice(&src[..STEP_48K - AIR_HOP]);
    delay_buf.copy_from_slice(&src[STEP_48K - AIR_HOP..STEP_48K]);
}

/// Shared per-step pipeline used identically by both Sync and Async worker thread.
struct StepProcessor {
    fir_coeffs: [f32; FIR_TAPS],
    tse_runner: Option<OrtChunkRunner>,
    air_runner: Option<AirMaskRunner>,
    dry_16k_hist: [f32; HOP_16K + STEP_16K],
    up_hist_tse: [f32; UP_HIST_LEN],
    up_hist_dry: [f32; UP_HIST_LEN],
    tse_low_delay: [f32; AIR_HOP],
    dry_low_delay: [f32; AIR_HOP],
    dry_high_delay: [f32; AIR_HOP],
    tse_low_raw: Box<[f32; STEP_48K]>,
    dry_low_raw: Box<[f32; STEP_48K]>,
    air_was_active: bool,
}

impl StepProcessor {
    fn new(
        fir_coeffs: [f32; FIR_TAPS],
        tse_runner: Option<OrtChunkRunner>,
        air_runner: Option<AirMaskRunner>,
    ) -> Self {
        Self {
            fir_coeffs,
            tse_runner,
            air_runner,
            dry_16k_hist: [0.0; HOP_16K + STEP_16K],
            up_hist_tse: [0.0; UP_HIST_LEN],
            up_hist_dry: [0.0; UP_HIST_LEN],
            tse_low_delay: [0.0; AIR_HOP],
            dry_low_delay: [0.0; AIR_HOP],
            dry_high_delay: [0.0; AIR_HOP],
            tse_low_raw: boxed_zeroed_f32_array(),
            dry_low_raw: boxed_zeroed_f32_array(),
            air_was_active: false,
        }
    }

    fn reset(&mut self, enroll: Option<&SharedEnrollState>) {
        self.dry_16k_hist.fill(0.0);
        self.up_hist_tse.fill(0.0);
        self.up_hist_dry.fill(0.0);
        self.tse_low_delay.fill(0.0);
        self.dry_low_delay.fill(0.0);
        self.dry_high_delay.fill(0.0);
        self.tse_low_raw.fill(0.0);
        self.dry_low_raw.fill(0.0);
        self.air_was_active = false;
        if let Some(r) = self.tse_runner.as_mut() {
            if let Some(st) = enroll {
                r.reset_from_cached(st);
            } else {
                r.h_state.fill(0.0);
                r.c_state.fill(0.0);
                r.reset_ola();
            }
        }
        if let Some(ar) = self.air_runner.as_mut() {
            ar.reset();
        }
    }

    fn process_step(
        &mut self,
        samples_16k: &[f32; STEP_16K],
        mix_48k: &[f32; STEP_48K],
        high_48k: &[f32; STEP_48K],
        enroll_state: &Mutex<SharedEnrollState>,
        try_lock_only: bool,
        run_tse: bool,
        out: &mut StepResult,
    ) {
        self.dry_16k_hist
            .copy_within(STEP_16K..HOP_16K + STEP_16K, 0);
        self.dry_16k_hist[HOP_16K..HOP_16K + STEP_16K].copy_from_slice(samples_16k);
        let mut aligned_dry16k = [0.0_f32; STEP_16K];
        aligned_dry16k.copy_from_slice(&self.dry_16k_hist[..STEP_16K]);

        upsample_16k_step(
            &self.fir_coeffs,
            &mut self.up_hist_dry,
            &aligned_dry16k,
            &mut self.dry_low_raw,
        );
        delay_by_hop(
            &mut self.dry_low_delay,
            &self.dry_low_raw,
            &mut out.dry_low_48k,
        );
        delay_by_hop(&mut self.dry_high_delay, high_48k, &mut out.dry_high_48k);

        let mut out16k = aligned_dry16k;
        let mut valid_tse = false;

        if run_tse {
            if let Some(r) = self.tse_runner.as_mut() {
                let guard_opt = if try_lock_only {
                    enroll_state.try_lock()
                } else {
                    Some(enroll_state.lock())
                };
                if let Some(st) = guard_opt {
                    if st.version != r.applied_version {
                        r.reset_from_cached(&st);
                    }
                    if !st.enroll_n_data.is_empty()
                        && r.run_step_tensors(
                            samples_16k,
                            &st.enroll_n_shape,
                            &st.enroll_n_data,
                            &st.k_shape,
                            &st.k_data,
                            &st.v_shape,
                            &st.v_data,
                            &mut out16k,
                        )
                        .is_ok()
                    {
                        valid_tse = true;
                    }
                }
            }
        }

        if valid_tse {
            let mut out_sq = 1e-9_f32;
            let mut in_sq = 1e-9_f32;
            for i in 0..STEP_16K {
                out_sq += out16k[i] * out16k[i];
                in_sq += aligned_dry16k[i] * aligned_dry16k[i];
            }
            out.raw_presence = (out_sq / in_sq).sqrt().clamp(0.0, 1.2);
            out.valid_tse = true;

            // Always upsample pure out16k (never blended with dry) for neural Air features.
            upsample_16k_step(
                &self.fir_coeffs,
                &mut self.up_hist_tse,
                &out16k,
                &mut self.tse_low_raw,
            );
            delay_by_hop(
                &mut self.tse_low_delay,
                &self.tse_low_raw,
                &mut out.tse_low_48k,
            );

            if let Some(ar) = self.air_runner.as_mut() {
                if ar
                    .process_step(
                        mix_48k,
                        &self.tse_low_raw,
                        high_48k,
                        &mut out.neural_air_48k,
                    )
                    .is_ok()
                {
                    out.valid_air_nn = true;
                    self.air_was_active = true;
                } else {
                    out.neural_air_48k.copy_from_slice(&out.dry_high_48k);
                    out.valid_air_nn = false;
                }
            } else {
                out.neural_air_48k.copy_from_slice(&out.dry_high_48k);
                out.valid_air_nn = false;
            }
        } else {
            self.up_hist_tse = self.up_hist_dry;
            self.tse_low_delay = self.dry_low_delay;
            out.tse_low_48k.copy_from_slice(&out.dry_low_48k);
            out.neural_air_48k.copy_from_slice(&out.dry_high_48k);
            out.raw_presence = 1.0;
            out.valid_tse = false;
            out.valid_air_nn = false;
            if self.air_was_active {
                if let Some(ar) = self.air_runner.as_mut() {
                    ar.reset();
                }
                self.air_was_active = false;
            }
        }
    }
}

/// Cloneable handle allowing UI/background threads to run enrollment & swap voiceprints
/// without ever locking the real-time `VoxLockEngine` audio processor.
#[derive(Clone)]
pub struct EnrollHandle {
    enroll_state: Arc<Mutex<SharedEnrollState>>,
    enroll_session: Option<Arc<Mutex<Session>>>,
    supports_dynamic_phrases: bool,
    diagnostics: String,
}

impl EnrollHandle {
    pub fn is_enrolled(&self) -> bool {
        self.enroll_state.lock().enrollment.is_some()
    }

    pub fn clear(&self) {
        let mut st = self.enroll_state.lock();
        st.enrollment = None;
        st.enroll_n_data.clear();
        st.k_data.clear();
        st.v_data.clear();
        st.h_init.clear();
        st.c_init.clear();
        st.version = st.version.wrapping_add(1);
    }

    /// Applies an enrollment and pre-computes cached warm-start `(h_init, c_init)` states.
    pub fn apply_enrollment(&self, enrollment: NeuralVoiceEnrollment) -> Result<(), String> {
        if !enrollment.is_valid() {
            return Err("Invalid voiceprint tensors.".to_string());
        }

        let assets = locate_assets();
        let (h_init, c_init) = if let Some(chk_path) = assets.chunk_onnx {
            if let Ok(env) = ensure_ort_env(assets.ort_dll.as_deref()) {
                if let Ok(mut tmp) = OrtChunkRunner::load(env, &chk_path) {
                    tmp.warm_start(&enrollment)
                } else {
                    (Vec::new(), Vec::new())
                }
            } else {
                (Vec::new(), Vec::new())
            }
        } else {
            (Vec::new(), Vec::new())
        };

        let mut st = self.enroll_state.lock();
        st.enroll_n_shape = enrollment.enroll_n_shape.clone();
        st.enroll_n_data = enrollment.enroll_n_data.clone();
        st.k_shape = enrollment.k_shape.clone();
        st.k_data = enrollment.k_data.clone();
        st.v_shape = enrollment.v_shape.clone();
        st.v_data = enrollment.v_data.clone();
        st.h_init = h_init;
        st.c_init = c_init;
        st.version = st.version.wrapping_add(1);
        st.enrollment = Some(enrollment);
        Ok(())
    }

    /// Runs `enroll.onnx` on 16 kHz mono speech and installs the resulting voiceprint.
    pub fn enroll_from_16k(&self, pcm16k: &[f32]) -> Result<NeuralVoiceEnrollment, String> {
        check_enrollment_signal(pcm16k)?;
        let session_arc = self
            .enroll_session
            .as_ref()
            .ok_or_else(|| format!("enroll.onnx not loaded: {}", self.diagnostics))?;

        let max_phrases = if self.supports_dynamic_phrases {
            (pcm16k.len() / PHRASE_SAMPLES_16K).clamp(1, 4)
        } else {
            1
        };
        let phrases = extract_active_3sec_phrases(pcm16k, max_phrases);

        let mut enr_list = Vec::with_capacity(phrases.len());
        let mut k_list = Vec::with_capacity(phrases.len());
        let mut v_list = Vec::with_capacity(phrases.len());

        {
            let mut session = session_arc.lock();
            for phrase in &phrases {
                let input =
                    TensorRef::from_array_view(([1usize, PHRASE_SAMPLES_16K], phrase.as_slice()))
                        .map_err(|e| e.to_string())?;
                let outputs = session
                    .run(ort::inputs!["enroll" => input])
                    .map_err(|e| format!("enroll.onnx failed: {e}"))?;

                let (enr_sh, enr_d) = outputs["enroll_n"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?;
                let (k_sh, k_d) = outputs["k"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?;
                let (v_sh, v_d) = outputs["v"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?;

                enr_list.push((enr_d.to_vec(), enr_sh.iter().map(|&x| x as usize).collect()));
                k_list.push((k_d.to_vec(), k_sh.iter().map(|&x| x as usize).collect()));
                v_list.push((v_d.to_vec(), v_sh.iter().map(|&x| x as usize).collect()));
            }
        }

        let (enr_data, enr_shape) = concat_tensors_along_axis(&enr_list, 1);
        let (k_data, k_shape) = concat_tensors_along_axis(&k_list, 3);
        let (v_data, v_shape) = concat_tensors_along_axis(&v_list, 2);

        let warmup_len = (2 * 16_000).min(phrases[0].len());
        let enrollment = NeuralVoiceEnrollment {
            is_enrolled: true,
            enrolled_at: String::new(),
            phrase_count: phrases.len(),
            enroll_n_shape: enr_shape,
            enroll_n_data: enr_data,
            k_shape,
            k_data,
            v_shape,
            v_data,
            warmup_voice16k: phrases[0][..warmup_len].to_vec(),
        };

        self.apply_enrollment(enrollment.clone())?;
        Ok(enrollment)
    }
}

/// Complete pure VoxLock TSE-BSRNN 48 kHz mono streaming engine with linear-phase Air crossover.
pub struct VoxLockEngine {
    split: LinearPhaseSplit,
    down_phase: usize,

    // Strictly linear-phase delayed (mix_48k, high_48k) ring buffer @ 48 kHz
    air_delay_ring: Box<[(f32, f32); AIR_DELAY_CAP]>,
    air_delay_write: usize,

    // Staging queue
    in_16k_stage: [f32; STEP_16K],
    in_16k_fill: usize,

    // Heap-allocated Sync scratch buffers (keeps audio thread stack tiny)
    sync_mix_buf: Box<[f32; STEP_48K]>,
    sync_high_buf: Box<[f32; STEP_48K]>,
    sync_res_buf: Box<StepResult>,

    // Output 48 kHz FIFO
    out_48k_ring: Box<[f32; OUT_RING_CAP]>,
    out_read: usize,
    out_write: usize,
    out_count: usize,

    smoothed_presence: f32,

    // Models & enrollment
    enroll_state: Arc<Mutex<SharedEnrollState>>,
    sync_proc: StepProcessor,
    enroll_session: Option<Arc<Mutex<Session>>>,
    supports_dynamic_phrases: bool,
    pub model_ready: bool,
    pub air_model_ready: bool,
    pub diagnostics: String,

    // Async worker thread + lock-free SPSC queues
    async_job_tx: Producer<AsyncJob>,
    async_res_rx: Consumer<StepResult>,
    async_wake_tx: Sender<()>,
    async_shutdown: Arc<AtomicBool>,
    async_thread: Option<JoinHandle<()>>,
    async_in_flight: usize,
    async_primed: bool,
    prev_async_mode: bool,
}

impl VoxLockEngine {
    pub fn new() -> Self {
        let fir_coeffs = build_lowpass_fir_coeffs();
        let split = LinearPhaseSplit::new(fir_coeffs);
        let enroll_state = Arc::new(Mutex::new(SharedEnrollState::default()));
        let erb_fb = Arc::new(ErbFilterbank48k::new());

        let assets = locate_assets();
        let mut sync_runner = None;
        let mut async_runner = None;
        let mut sync_air = None;
        let mut async_air = None;
        let mut enroll_session = None;
        let mut supports_dynamic_phrases = false;
        let mut model_ready = false;
        let mut air_model_ready = false;
        let diagnostics: String;

        match (assets.enroll_onnx.as_deref(), assets.chunk_onnx.as_deref()) {
            (Some(enr_path), Some(chk_path)) => {
                match ensure_ort_env(assets.ort_dll.as_deref()) {
                    Ok(env) => {
                        let e_res = (|| -> Result<Session, String> {
                            Session::builder(env)
                                .map_err(|e| format!("Session builder error: {e}"))?
                                .with_optimization_level(GraphOptimizationLevel::All)
                                .map_err(|e| format!("Opt level error: {e}"))?
                                .with_intra_threads(1)
                                .map_err(|e| format!("Thread config error: {e}"))?
                                .with_inter_threads(1)
                                .map_err(|e| format!("Inter-thread config error: {e}"))?
                                .with_config_entry("session.intra_op.allow_spinning", "0")
                                .map_err(|e| format!("Spin config error: {e}"))?
                                .commit_from_file(enr_path)
                                .map_err(|e| format!("Load enroll.onnx failed: {e}"))
                        })();
                        let s_res = OrtChunkRunner::load(env, chk_path);
                        let a_res = OrtChunkRunner::load(env, chk_path);

                        match (e_res, s_res, a_res) {
                            (Ok(es), Ok(sr), Ok(ar)) => {
                                supports_dynamic_phrases = sr.supports_dynamic_phrases;
                                enroll_session = Some(Arc::new(Mutex::new(es)));
                                sync_runner = Some(sr);
                                async_runner = Some(ar);
                                model_ready = true;

                                if let Some(air_path) = assets.air_onnx.as_deref() {
                                    if let (Ok(sa), Ok(aa)) = (
                                        AirMaskRunner::load(env, air_path, erb_fb.clone()),
                                        AirMaskRunner::load(env, air_path, erb_fb.clone()),
                                    ) {
                                        sync_air = Some(sa);
                                        async_air = Some(aa);
                                        air_model_ready = true;
                                    }
                                }

                                diagnostics = format!(
                                    "Ready · {} · {}",
                                    if supports_dynamic_phrases { "multi-phrase" } else { "single-phrase" },
                                    if air_model_ready { "neural-air" } else { "rule-air" }
                                );
                            }
                            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                                diagnostics = e;
                            }
                        }
                    }
                    Err(e) => {
                        diagnostics = e;
                    }
                }
            }
            _ => {
                diagnostics = "Models missing (enroll.onnx / chunk_q8_mlp.onnx)".to_string();
            }
        }

        let sync_proc = StepProcessor::new(fir_coeffs, sync_runner, sync_air);
        let mut async_proc = StepProcessor::new(fir_coeffs, async_runner, async_air);

        let (async_job_tx, mut async_job_rx) = RingBuffer::<AsyncJob>::new(8);
        let (mut async_res_tx, async_res_rx) = RingBuffer::<StepResult>::new(8);
        let (async_wake_tx, wake_rx): (Sender<()>, Receiver<()>) = bounded(4);
        let async_shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_clone = async_shutdown.clone();
        let enroll_clone = enroll_state.clone();

        let async_thread = thread::Builder::new()
            .name("voxlock-ort-worker".to_string())
            .spawn(move || {
                let mut res_buf = StepResult::default_boxed();

                while !shutdown_clone.load(Ordering::Relaxed) {
                    let mut did_work = false;
                    while let Ok(chunk) = async_job_rx.read_chunk(1) {
                        did_work = true;
                        let (s1, s2) = chunk.as_slices();
                        let job = if !s1.is_empty() { &s1[0] } else { &s2[0] };

                        if job.reset {
                            let guard = enroll_clone.lock();
                            async_proc.reset(Some(&guard));
                            chunk.commit_all();
                            continue;
                        }

                        async_proc.process_step(
                            &job.samples_16k,
                            &job.mix_48k,
                            &job.high_48k,
                            &enroll_clone,
                            false,
                            true,
                            &mut res_buf,
                        );
                        chunk.commit_all();

                        if let Ok(mut out_chunk) = async_res_tx.write_chunk_uninit(1) {
                            let (o1, o2) = out_chunk.as_mut_slices();
                            let slot = if !o1.is_empty() { &mut o1[0] } else { &mut o2[0] };
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    res_buf.as_ref() as *const StepResult,
                                    slot.as_mut_ptr(),
                                    1,
                                );
                            }
                            unsafe { out_chunk.commit_all() };
                        }
                    }

                    if !did_work {
                        let _ = wake_rx.recv_timeout(std::time::Duration::from_millis(5));
                    }
                }
            })
            .ok();

        let mut engine = Self {
            split,
            down_phase: 0,
            air_delay_ring: vec![(0.0_f32, 0.0_f32); AIR_DELAY_CAP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            air_delay_write: 0,
            in_16k_stage: [0.0; STEP_16K],
            in_16k_fill: 0,
            sync_mix_buf: boxed_zeroed_f32_array(),
            sync_high_buf: boxed_zeroed_f32_array(),
            sync_res_buf: StepResult::default_boxed(),
            out_48k_ring: boxed_zeroed_f32_array(),
            out_read: 0,
            out_write: STEP_48K + AIR_HOP,
            out_count: STEP_48K + AIR_HOP,
            smoothed_presence: 1.0,
            enroll_state,
            sync_proc,
            enroll_session,
            supports_dynamic_phrases,
            model_ready,
            air_model_ready,
            diagnostics,
            async_job_tx,
            async_res_rx,
            async_wake_tx,
            async_shutdown,
            async_thread,
            async_in_flight: 0,
            async_primed: false,
            prev_async_mode: false,
        };
        engine.reset_stream(false);
        engine
    }

    pub fn enroll_handle(&self) -> EnrollHandle {
        EnrollHandle {
            enroll_state: self.enroll_state.clone(),
            enroll_session: self.enroll_session.clone(),
            supports_dynamic_phrases: self.supports_dynamic_phrases,
            diagnostics: self.diagnostics.clone(),
        }
    }

    pub fn is_enrolled(&self) -> bool {
        self.enroll_state.lock().enrollment.is_some()
    }

    pub fn enrollment_snapshot(&self) -> Option<NeuralVoiceEnrollment> {
        self.enroll_state.lock().enrollment.clone()
    }

    pub fn smoothed_presence(&self) -> f32 {
        self.smoothed_presence
    }

    pub fn clear_enrollment(&mut self) {
        {
            let mut st = self.enroll_state.lock();
            st.enrollment = None;
            st.enroll_n_data.clear();
            st.k_data.clear();
            st.v_data.clear();
            st.h_init.clear();
            st.c_init.clear();
            st.version = st.version.wrapping_add(1);
        }
        self.reset_stream(self.prev_async_mode);
    }

    /// Applies an enrollment and pre-computes cached warm-start `(h_init, c_init)` states.
    /// Call from a background/UI thread — NOT from the audio callback.
    pub fn apply_enrollment(&self, enrollment: NeuralVoiceEnrollment) -> Result<(), String> {
        self.enroll_handle().apply_enrollment(enrollment)
    }

    /// Runs `enroll.onnx` on 16 kHz mono speech and installs the resulting voiceprint.
    pub fn enroll_from_16k(&self, pcm16k: &[f32]) -> Result<NeuralVoiceEnrollment, String> {
        check_enrollment_signal(pcm16k)?;
        let session_arc = self
            .enroll_session
            .as_ref()
            .ok_or_else(|| format!("enroll.onnx not loaded: {}", self.diagnostics))?;

        let max_phrases = if self.supports_dynamic_phrases {
            (pcm16k.len() / PHRASE_SAMPLES_16K).clamp(1, 4)
        } else {
            1
        };
        let phrases = extract_active_3sec_phrases(pcm16k, max_phrases);

        let mut enr_list = Vec::with_capacity(phrases.len());
        let mut k_list = Vec::with_capacity(phrases.len());
        let mut v_list = Vec::with_capacity(phrases.len());

        {
            let mut session = session_arc.lock();
            for phrase in &phrases {
                let input = TensorRef::from_array_view(([1usize, PHRASE_SAMPLES_16K], phrase.as_slice()))
                    .map_err(|e| e.to_string())?;
                let outputs = session
                    .run(ort::inputs!["enroll" => input])
                    .map_err(|e| format!("enroll.onnx failed: {e}"))?;

                let (enr_sh, enr_d) = outputs["enroll_n"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?;
                let (k_sh, k_d) = outputs["k"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?;
                let (v_sh, v_d) = outputs["v"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?;

                enr_list.push((enr_d.to_vec(), enr_sh.iter().map(|&x| x as usize).collect()));
                k_list.push((k_d.to_vec(), k_sh.iter().map(|&x| x as usize).collect()));
                v_list.push((v_d.to_vec(), v_sh.iter().map(|&x| x as usize).collect()));
            }
        }

        let (enr_data, enr_shape) = concat_tensors_along_axis(&enr_list, 1);
        let (k_data, k_shape) = concat_tensors_along_axis(&k_list, 3);
        let (v_data, v_shape) = concat_tensors_along_axis(&v_list, 2);

        let warmup_len = (2 * 16_000).min(phrases[0].len());
        let enrollment = NeuralVoiceEnrollment {
            is_enrolled: true,
            enrolled_at: String::new(),
            phrase_count: phrases.len(),
            enroll_n_shape: enr_shape,
            enroll_n_data: enr_data,
            k_shape,
            k_data,
            v_shape,
            v_data,
            warmup_voice16k: phrases[0][..warmup_len].to_vec(),
        };

        self.apply_enrollment(enrollment.clone())?;
        Ok(enrollment)
    }

    /// Instantly resets streaming buffers and restores cached warm-start `(h_init, c_init)`.
    pub fn reset_stream(&mut self, async_mode: bool) {
        self.split.reset();
        self.down_phase = 0;
        self.air_delay_ring.fill((0.0, 0.0));
        self.air_delay_write = 0;
        self.in_16k_stage.fill(0.0);
        self.in_16k_fill = 0;
        self.sync_mix_buf.fill(0.0);
        self.sync_high_buf.fill(0.0);
        self.out_48k_ring.fill(0.0);
        self.out_read = 0;
        let prefill = if async_mode {
            STEP_48K + ASYNC_EXTRA_LATENCY_48K
        } else {
            STEP_48K
        };
        self.out_write = prefill;
        self.out_count = prefill;
        self.smoothed_presence = 1.0;
        self.prev_async_mode = async_mode;
        self.async_in_flight = 0;
        self.async_primed = false;

        // Drain stale async results without copying onto the stack
        let avail = self.async_res_rx.slots();
        if avail > 0 {
            if let Ok(chunk) = self.async_res_rx.read_chunk(avail) {
                chunk.commit_all();
            }
        }

        if let Some(st) = self.enroll_state.try_lock() {
            self.sync_proc.reset(Some(&st));
        } else {
            self.sync_proc.reset(None);
        }

        if let Ok(mut chunk) = self.async_job_tx.write_chunk_uninit(1) {
            let (s1, s2) = chunk.as_mut_slices();
            let slot = if !s1.is_empty() { &mut s1[0] } else { &mut s2[0] };
            unsafe {
                let p = slot.as_mut_ptr();
                std::ptr::addr_of_mut!((*p).reset).write(true);
            }
            unsafe { chunk.commit_all() };
        }
        let _ = self.async_wake_tx.try_send(());
    }

    #[inline]
    fn extract_aligned_48k(
        air_delay_ring: &[(f32, f32); AIR_DELAY_CAP],
        air_delay_write: usize,
        mix_out: &mut [f32; STEP_48K],
        high_out: &mut [f32; STEP_48K],
    ) {
        let base = air_delay_write.wrapping_sub(AIR_ALIGN_DELAY_48K);
        for k in 0..STEP_48K {
            let sample_offset_in_step = STEP_48K - k;
            let idx = base.wrapping_sub(sample_offset_in_step) & AIR_DELAY_MASK;
            let (mix_s, high_s) = air_delay_ring[idx];
            mix_out[k] = mix_s;
            high_out[k] = high_s;
        }
    }

    /// Processes a block of 48 kHz mono samples in place into `output`.
    pub fn process_48k(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        isolation_strength: f32,
        air_amount: f32,
        strict_mode: bool,
        use_async: bool,
    ) {
        if use_async != self.prev_async_mode {
            self.reset_stream(use_async);
        }

        let wet = isolation_strength.clamp(0.0, 1.0);
        let dry = 1.0 - wet;
        let air = air_amount.clamp(0.0, 1.0);
        let n = input.len().min(output.len());

        for &x in &input[..n] {
            // Strictly linear-phase complementary split @ 48 kHz (delay = FIR_HALF = 30 samples)
            let (low_48k, high_48k) = self.split.process_sample(x);
            self.air_delay_ring[self.air_delay_write] = (low_48k + high_48k, high_48k);
            self.air_delay_write = (self.air_delay_write + 1) & AIR_DELAY_MASK;

            // Decimate 3:1 directly on the already-bandlimited low_48k (phase 0 keeps FIR_HALF exact!)
            if self.down_phase == 0 {
                self.in_16k_stage[self.in_16k_fill] = low_48k;
                self.in_16k_fill += 1;
                if self.in_16k_fill == STEP_16K {
                    if use_async {
                        self.handle_step_async(wet, dry, air, strict_mode);
                    } else {
                        self.handle_step_sync(wet, dry, air, strict_mode);
                    }
                    self.in_16k_fill = 0;
                }
            }
            self.down_phase += 1;
            if self.down_phase == DECIM_FACTOR {
                self.down_phase = 0;
            }
        }

        for out in &mut output[..n] {
            if self.out_count > 0 {
                *out = self.out_48k_ring[self.out_read];
                self.out_read += 1;
                if self.out_read == OUT_RING_CAP {
                    self.out_read = 0;
                }
                self.out_count -= 1;
            } else {
                *out = 0.0;
            }
        }
    }

    fn handle_step_sync(&mut self, wet: f32, dry: f32, air: f32, strict_mode: bool) {
        Self::extract_aligned_48k(
            &self.air_delay_ring,
            self.air_delay_write,
            &mut self.sync_mix_buf,
            &mut self.sync_high_buf,
        );
        self.sync_proc.process_step(
            &self.in_16k_stage,
            &self.sync_mix_buf,
            &self.sync_high_buf,
            &self.enroll_state,
            true,
            wet > 0.005,
            &mut self.sync_res_buf,
        );
        let res = self.sync_res_buf.as_ref();
        let (effective_wet, effective_dry, air_gate) =
            Self::compute_mix_gains(&mut self.smoothed_presence, res, wet, dry, strict_mode);
        Self::emit_mixed(
            &mut self.out_48k_ring,
            &mut self.out_write,
            &mut self.out_count,
            res,
            wet,
            air,
            effective_wet,
            effective_dry,
            air_gate,
        );
    }

    fn handle_step_async(&mut self, wet: f32, dry: f32, air: f32, strict_mode: bool) {
        // Push newest step directly into ring buffer slot (avoids stack copy of AsyncJob).
        if let Ok(mut chunk) = self.async_job_tx.write_chunk_uninit(1) {
            let (s1, s2) = chunk.as_mut_slices();
            let slot = if !s1.is_empty() { &mut s1[0] } else { &mut s2[0] };
            unsafe {
                let p = slot.as_mut_ptr();
                std::ptr::addr_of_mut!((*p).samples_16k).write(self.in_16k_stage);
                Self::extract_aligned_48k(
                    &self.air_delay_ring,
                    self.air_delay_write,
                    &mut *std::ptr::addr_of_mut!((*p).mix_48k),
                    &mut *std::ptr::addr_of_mut!((*p).high_48k),
                );
                std::ptr::addr_of_mut!((*p).reset).write(false);
            }
            unsafe { chunk.commit_all() };
            self.async_in_flight += 1;
            let _ = self.async_wake_tx.try_send(());
        }

        // First step after reset fills the ASYNC_EXTRA_LATENCY_48K prefill budget;
        // do not pop or emit extra zeros yet so total latency equals BASE + ASYNC_EXTRA exactly.
        if !self.async_primed {
            self.async_primed = true;
            return;
        }

        // Read completed step by reference (avoids stack copy of StepResult).
        if let Ok(chunk) = self.async_res_rx.read_chunk(1) {
            let (s1, s2) = chunk.as_slices();
            let res = if !s1.is_empty() { &s1[0] } else { &s2[0] };
            self.async_in_flight = self.async_in_flight.saturating_sub(1);
            let (effective_wet, effective_dry, air_gate) =
                Self::compute_mix_gains(&mut self.smoothed_presence, res, wet, dry, strict_mode);
            Self::emit_mixed(
                &mut self.out_48k_ring,
                &mut self.out_write,
                &mut self.out_count,
                res,
                wet,
                air,
                effective_wet,
                effective_dry,
                air_gate,
            );
            chunk.commit_all();
        } else {
            // Worker still warming up on very first block: emit zeros matching step length
            for _ in 0..STEP_48K {
                self.push_out_sample(0.0);
            }
        }
    }

    #[inline]
    fn compute_mix_gains(
        smoothed_presence: &mut f32,
        res: &StepResult,
        wet: f32,
        dry: f32,
        strict_mode: bool,
    ) -> (f32, f32, f32) {
        if !res.valid_tse || wet <= 0.005 {
            *smoothed_presence = 1.0;
            (0.0, 1.0, 1.0)
        } else {
            *smoothed_presence = 0.55 * *smoothed_presence + 0.45 * res.raw_presence.min(1.0);
            if strict_mode {
                (wet, dry, *smoothed_presence * *smoothed_presence)
            } else {
                let relief = ((*smoothed_presence - 0.48) / 0.42).clamp(0.0, 1.0) * 0.14;
                let ew = (wet - relief * wet).clamp(0.0, 0.99);
                let ed = 1.0 - ew;
                let ag = (*smoothed_presence * 1.05).clamp(0.0, 1.0);
                (ew, ed, ag)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn emit_mixed(
        out_ring: &mut [f32; OUT_RING_CAP],
        out_write: &mut usize,
        out_count: &mut usize,
        res: &StepResult,
        wet: f32,
        air: f32,
        effective_wet: f32,
        effective_dry: f32,
        air_gate: f32,
    ) {
        let use_neural_air = res.valid_air_nn && res.valid_tse && wet > 0.005;
        let air_mix = air * (air_gate * effective_wet + effective_dry);

        for k in 0..STEP_48K {
            let low = res.tse_low_48k[k] * effective_wet + res.dry_low_48k[k] * effective_dry;
            let high = if use_neural_air {
                // Do NOT gate neural_air_48k by smoothed_presence so unvoiced /s/, /f/ survive.
                air * (res.neural_air_48k[k] * effective_wet + res.dry_high_48k[k] * effective_dry)
            } else {
                res.dry_high_48k[k] * air_mix
            };
            if *out_count < OUT_RING_CAP - 1 {
                out_ring[*out_write] = low + high;
                *out_write += 1;
                if *out_write == OUT_RING_CAP {
                    *out_write = 0;
                }
                *out_count += 1;
            }
        }
    }

    #[inline]
    fn push_out_sample(&mut self, s: f32) {
        if self.out_count < OUT_RING_CAP - 1 {
            self.out_48k_ring[self.out_write] = s;
            self.out_write += 1;
            if self.out_write == OUT_RING_CAP {
                self.out_write = 0;
            }
            self.out_count += 1;
        }
    }
}

impl Default for VoxLockEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for VoxLockEngine {
    fn drop(&mut self) {
        self.async_shutdown.store(true, Ordering::Relaxed);
        let _ = self.async_wake_tx.try_send(());
        if let Some(h) = self.async_thread.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_passthrough_impulse_aligns_with_reported_latency() {
        for impulse_at in [255usize, 256, 257] {
            let mut engine = VoxLockEngine::new();
            engine.reset_stream(false);

            let total_len = 8192;
            let mut input = vec![0.0f32; total_len];
            input[impulse_at] = 1.0;
            let mut output = vec![0.0f32; total_len];

            // Wet=0, Air=1 exercises the full linear-phase low-band decimate/STFT/interp + high-band delay path
            engine.process_48k(&input, &mut output, 0.0, 1.0, false, false);

            let (peak_idx, peak_val) = output
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
                .unwrap();
            let measured_delay = peak_idx - impulse_at;
            assert!(
                measured_delay.abs_diff(BASE_LATENCY_48K_SYNC) <= 2,
                "impulse_at={impulse_at}: expected delay ~{BASE_LATENCY_48K_SYNC}, got {measured_delay} (peak={peak_val})"
            );
            assert!(
                (*peak_val - 1.0).abs() < 0.02,
                "impulse_at={impulse_at}: peak should be ~1.0 when low+high are phase-aligned, got {peak_val} (delay={measured_delay})"
            );
        }
    }

    #[test]
    fn async_passthrough_impulse_aligns_with_reported_latency() {
        let expected_delay = BASE_LATENCY_48K_SYNC + ASYNC_EXTRA_LATENCY_48K;
        for impulse_at in [255usize, 256, 257] {
            let mut engine = VoxLockEngine::new();
            engine.reset_stream(true);

            let total_len = 16384;
            let mut input = vec![0.0f32; total_len];
            input[impulse_at] = 1.0;
            let mut output = vec![0.0f32; total_len];

            // Feed in step-sized blocks with brief yield so async worker completes each step cleanly
            for pos in (0..total_len).step_by(STEP_48K) {
                let end = (pos + STEP_48K).min(total_len);
                engine.process_48k(&input[pos..end], &mut output[pos..end], 0.0, 1.0, false, true);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }

            let (peak_idx, peak_val) = output
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
                .unwrap();
            let measured_delay = peak_idx - impulse_at;
            assert!(
                measured_delay.abs_diff(expected_delay) <= 2,
                "async impulse_at={impulse_at}: expected delay ~{expected_delay}, got {measured_delay} (peak={peak_val})"
            );
            assert!(
                (*peak_val - 1.0).abs() < 0.02,
                "async impulse_at={impulse_at}: peak should be ~1.0 when low+high are phase-aligned, got {peak_val} (delay={measured_delay})"
            );
        }
    }

    #[test]
    fn models_load_when_env_dir_is_set() {
        if std::env::var("VOXLOCK_MODELS_DIR").is_ok() {
            let eng = VoxLockEngine::new();
            assert!(eng.model_ready, "{}", eng.diagnostics);
        }
    }

    #[test]
    fn e2e_neural_air_runs_when_models_present() {
        if std::env::var("VOXLOCK_MODELS_DIR").is_err() {
            return;
        }
        let mut eng = VoxLockEngine::new();
        assert!(eng.model_ready, "TSE models not ready: {}", eng.diagnostics);
        assert!(eng.air_model_ready, "Air model not ready: {}", eng.diagnostics);

        let eval_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("train_air")
            .join("eval_out");
        let enroll_wav = eval_dir.join("enroll.wav");
        let mix_wav = eval_dir.join("mix.wav");

        let pcm16k = if enroll_wav.is_file() {
            crate::enrollment::decode_audio_file_to_16k(&enroll_wav).expect("decode enroll.wav")
        } else {
            (0..PHRASE_SAMPLES_16K)
                .map(|i| {
                    let t = i as f32 / 16_000.0;
                    0.2 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                        + 0.1 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                })
                .collect()
        };
        eng.enroll_from_16k(&pcm16k).expect("enroll_from_16k failed");

        let mix48k = if mix_wav.is_file() {
            let m16 = crate::enrollment::decode_audio_file_to_16k(&mix_wav).expect("decode mix.wav");
            let mut m48 = crate::resampler::resample_offline(&m16, 16_000, 48_000);
            // Add high-band sibilant-like energy above 7.35 kHz in case decode went via 16k
            for (i, s) in m48.iter_mut().enumerate() {
                let t = i as f64 / 48_000.0;
                *s += (0.05 * (2.0 * std::f64::consts::PI * 10_500.0 * t).sin()) as f32;
            }
            m48.truncate(HOST_SAMPLE_RATE * 2);
            m48
        } else {
            (0..HOST_SAMPLE_RATE * 2)
                .map(|i| {
                    let t = i as f64 / 48_000.0;
                    (0.2 * (2.0 * std::f64::consts::PI * 220.0 * t).sin()
                        + 0.1 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                        + 0.08 * (2.0 * std::f64::consts::PI * 10_500.0 * t).sin()) as f32
                })
                .collect()
        };

        let mut out_air0 = vec![0.0_f32; mix48k.len()];
        eng.reset_stream(false);
        eng.process_48k(&mix48k, &mut out_air0, 1.0, 0.0, false, false);

        let mut out_air1 = vec![0.0_f32; mix48k.len()];
        eng.reset_stream(false);
        eng.process_48k(&mix48k, &mut out_air1, 1.0, 1.0, false, false);

        assert!(out_air1.iter().all(|v| v.is_finite()), "non-finite output with air=1");
        assert!(out_air0.iter().all(|v| v.is_finite()), "non-finite output with air=0");

        let mut diff_sq = 0.0_f64;
        for (&a, &b) in out_air0.iter().zip(out_air1.iter()) {
            let d = (a - b) as f64;
            diff_sq += d * d;
        }
        let diff_rms = (diff_sq / mix48k.len() as f64).sqrt();
        assert!(diff_rms > 1e-5, "air=1 output did not differ from air=0 (diff_rms={diff_rms:.3e})");
    }
}

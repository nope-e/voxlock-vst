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
const OUT_RING_CAP: usize = HOST_SAMPLE_RATE; // 1 s

/// Algorithmic base latency @ 48 kHz in Sync mode (32 ms ring pre-seed + 16 ms STFT + 30 decimate + 30 interp).
pub const BASE_LATENCY_48K_SYNC: usize = STEP_48K + HOP_48K + FIR_HALF + FIR_HALF;
/// Extra 1-step buffer budget when Async worker thread is active.
pub const ASYNC_EXTRA_LATENCY_48K: usize = STEP_48K;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

#[derive(Clone, Debug)]
pub struct AssetPaths {
    pub ort_dll: Option<PathBuf>,
    pub enroll_onnx: Option<PathBuf>,
    pub chunk_onnx: Option<PathBuf>,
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

fn ensure_ort_env(dll_path: Option<&Path>) -> Result<&'static Environment, String> {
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

struct AsyncJob {
    samples: [f32; STEP_16K],
    reset: bool,
}

struct AsyncResult {
    out16k: [f32; STEP_16K],
    aligned_dry16k: [f32; STEP_16K],
    valid_tse: bool,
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
    fir_coeffs: [f32; FIR_TAPS],
    split: LinearPhaseSplit,
    down_phase: usize,
    up_hist: [f32; UP_HIST_LEN],

    // Strictly linear-phase delayed >7.35 kHz high-band ring buffer @ 48 kHz
    air_delay_ring: Box<[f32; AIR_DELAY_CAP]>,
    air_delay_write: usize,

    // Staging queues
    in_16k_stage: [f32; STEP_16K],
    in_16k_fill: usize,
    sync_dry_history: [f32; HOP_16K + STEP_16K],

    // Output 48 kHz FIFO
    out_48k_ring: Box<[f32; OUT_RING_CAP]>,
    out_read: usize,
    out_write: usize,
    out_count: usize,

    smoothed_presence: f32,

    // Models & enrollment
    enroll_state: Arc<Mutex<SharedEnrollState>>,
    sync_runner: Option<OrtChunkRunner>,
    enroll_session: Option<Arc<Mutex<Session>>>,
    supports_dynamic_phrases: bool,
    pub model_ready: bool,
    pub diagnostics: String,

    // Async worker thread + lock-free SPSC queues
    async_job_tx: Producer<AsyncJob>,
    async_res_rx: Consumer<AsyncResult>,
    async_wake_tx: Sender<()>,
    async_shutdown: Arc<AtomicBool>,
    async_thread: Option<JoinHandle<()>>,
    async_in_flight: usize,
    prev_async_mode: bool,
}

impl VoxLockEngine {
    pub fn new() -> Self {
        let fir_coeffs = build_lowpass_fir_coeffs();
        let split = LinearPhaseSplit::new(fir_coeffs);
        let enroll_state = Arc::new(Mutex::new(SharedEnrollState::default()));

        let assets = locate_assets();
        let mut sync_runner = None;
        let mut async_runner = None;
        let mut enroll_session = None;
        let mut supports_dynamic_phrases = false;
        let mut model_ready = false;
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
                                diagnostics = format!(
                                    "Ready · {}",
                                    if supports_dynamic_phrases { "multi-phrase" } else { "single-phrase" }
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

        let (async_job_tx, mut async_job_rx) = RingBuffer::<AsyncJob>::new(8);
        let (mut async_res_tx, async_res_rx) = RingBuffer::<AsyncResult>::new(8);
        let (async_wake_tx, wake_rx): (Sender<()>, Receiver<()>) = bounded(4);
        let async_shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_clone = async_shutdown.clone();
        let enroll_clone = enroll_state.clone();

        let async_thread = thread::Builder::new()
            .name("voxlock-ort-worker".to_string())
            .spawn(move || {
                let mut runner = async_runner;
                let mut dry_hist = [0.0f32; HOP_16K + STEP_16K];

                while !shutdown_clone.load(Ordering::Relaxed) {
                    let mut did_work = false;
                    while let Ok(job) = async_job_rx.pop() {
                        did_work = true;
                        if job.reset {
                            dry_hist.fill(0.0);
                            if let Some(r) = runner.as_mut() {
                                let guard = enroll_clone.lock();
                                r.reset_from_cached(&guard);
                            }
                            continue;
                        }

                        // Always shift dry history identically to STFT input history
                        dry_hist.copy_within(STEP_16K..HOP_16K + STEP_16K, 0);
                        dry_hist[HOP_16K..HOP_16K + STEP_16K].copy_from_slice(&job.samples);
                        let mut aligned_dry16k = [0.0f32; STEP_16K];
                        aligned_dry16k.copy_from_slice(&dry_hist[..STEP_16K]);

                        let mut out16k = aligned_dry16k;
                        let mut valid_tse = false;

                        if let Some(r) = runner.as_mut() {
                            let guard = enroll_clone.lock();
                            if guard.version != r.applied_version {
                                r.reset_from_cached(&guard);
                            }
                            if !guard.enroll_n_data.is_empty() {
                                if r.run_step_tensors(
                                    &job.samples,
                                    &guard.enroll_n_shape,
                                    &guard.enroll_n_data,
                                    &guard.k_shape,
                                    &guard.k_data,
                                    &guard.v_shape,
                                    &guard.v_data,
                                    &mut out16k,
                                )
                                .is_ok()
                                {
                                    valid_tse = true;
                                }
                            }
                        }

                        let _ = async_res_tx.push(AsyncResult {
                            out16k,
                            aligned_dry16k,
                            valid_tse,
                        });
                    }

                    if !did_work {
                        let _ = wake_rx.recv_timeout(std::time::Duration::from_millis(5));
                    }
                }
            })
            .ok();

        let mut engine = Self {
            fir_coeffs,
            split,
            down_phase: 0,
            up_hist: [0.0; UP_HIST_LEN],
            air_delay_ring: Box::new([0.0; AIR_DELAY_CAP]),
            air_delay_write: 0,
            in_16k_stage: [0.0; STEP_16K],
            in_16k_fill: 0,
            sync_dry_history: [0.0; HOP_16K + STEP_16K],
            out_48k_ring: Box::new([0.0; OUT_RING_CAP]),
            out_read: 0,
            out_write: STEP_48K,
            out_count: STEP_48K,
            smoothed_presence: 1.0,
            enroll_state,
            sync_runner,
            enroll_session,
            supports_dynamic_phrases,
            model_ready,
            diagnostics,
            async_job_tx,
            async_res_rx,
            async_wake_tx,
            async_shutdown,
            async_thread,
            async_in_flight: 0,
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
        self.up_hist.fill(0.0);
        self.air_delay_ring.fill(0.0);
        self.air_delay_write = 0;
        self.in_16k_stage.fill(0.0);
        self.in_16k_fill = 0;
        self.sync_dry_history.fill(0.0);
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

        // Drain stale async results
        while self.async_res_rx.pop().is_ok() {}

        if let Some(st) = self.enroll_state.try_lock() {
            if let Some(r) = self.sync_runner.as_mut() {
                r.reset_from_cached(&st);
            }
        }
        let _ = self.async_job_tx.push(AsyncJob {
            samples: [0.0; STEP_16K],
            reset: true,
        });
        let _ = self.async_wake_tx.try_send(());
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
            self.air_delay_ring[self.air_delay_write] = high_48k;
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
        self.sync_dry_history
            .copy_within(STEP_16K..HOP_16K + STEP_16K, 0);
        self.sync_dry_history[HOP_16K..HOP_16K + STEP_16K].copy_from_slice(&self.in_16k_stage);
        let mut aligned_dry16k = [0.0f32; STEP_16K];
        aligned_dry16k.copy_from_slice(&self.sync_dry_history[..STEP_16K]);

        let mut out16k = aligned_dry16k;
        let mut valid_tse = false;

        if wet > 0.005 {
            if let (Some(r), Some(st)) = (self.sync_runner.as_mut(), self.enroll_state.try_lock()) {
                if st.version != r.applied_version {
                    r.reset_from_cached(&st);
                }
                if !st.enroll_n_data.is_empty() {
                    if r.run_step_tensors(
                        &self.in_16k_stage,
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

        // Exact delay from air_delay_ring write cursor to match low_48k through STFT + upsampler.
        // At down_phase == 0 on sample 1533, air_delay_write == 1534 (offset -2 relative to STEP_48K=1536).
        let air_delay_samples = HOP_48K + FIR_HALF - 2;
        self.upsample_and_mix(
            &out16k,
            &aligned_dry16k,
            valid_tse,
            wet,
            dry,
            air,
            strict_mode,
            air_delay_samples,
        );
    }

    fn handle_step_async(&mut self, wet: f32, dry: f32, air: f32, strict_mode: bool) {
        // Push newest step to worker thread
        if self
            .async_job_tx
            .push(AsyncJob {
                samples: self.in_16k_stage,
                reset: false,
            })
            .is_ok()
        {
            self.async_in_flight += 1;
            let _ = self.async_wake_tx.try_send(());
        }

        // Pop completed step if ready (pre-filled with 1 extra STEP_48K so steady-state never misses)
        let air_delay_samples = STEP_48K + HOP_48K + FIR_HALF - 2;
        if let Ok(res) = self.async_res_rx.pop() {
            self.async_in_flight = self.async_in_flight.saturating_sub(1);
            self.upsample_and_mix(
                &res.out16k,
                &res.aligned_dry16k,
                res.valid_tse,
                wet,
                dry,
                air,
                strict_mode,
                air_delay_samples,
            );
        } else {
            // Worker still warming up on very first block: emit zeros matching step length
            for _ in 0..STEP_48K {
                self.push_out_sample(0.0);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn upsample_and_mix(
        &mut self,
        out16k: &[f32; STEP_16K],
        aligned_dry16k: &[f32; STEP_16K],
        valid_tse: bool,
        wet: f32,
        dry: f32,
        air: f32,
        strict_mode: bool,
        air_delay_samples: usize,
    ) {
        let (effective_wet, effective_dry, air_gate) = if !valid_tse || wet <= 0.005 {
            self.smoothed_presence = 1.0;
            (0.0, 1.0, 1.0)
        } else {
            let mut out_sq = 1e-9f32;
            let mut in_sq = 1e-9f32;
            for i in 0..STEP_16K {
                out_sq += out16k[i] * out16k[i];
                in_sq += aligned_dry16k[i] * aligned_dry16k[i];
            }
            let ratio = (out_sq / in_sq).sqrt().clamp(0.0, 1.2);
            self.smoothed_presence = 0.55 * self.smoothed_presence + 0.45 * ratio.min(1.0);

            if strict_mode {
                (wet, dry, self.smoothed_presence * self.smoothed_presence)
            } else {
                let relief = ((self.smoothed_presence - 0.48) / 0.42).clamp(0.0, 1.0) * 0.14;
                let ew = (wet - relief * wet).clamp(0.0, 0.99);
                let ed = 1.0 - ew;
                let ag = (self.smoothed_presence * 1.05).clamp(0.0, 1.0);
                (ew, ed, ag)
            }
        };

        let air_mix = air * (air_gate * effective_wet + effective_dry);

        for i in 0..STEP_16K {
            let blended = out16k[i] * effective_wet + aligned_dry16k[i] * effective_dry;
            self.up_hist.copy_within(0..UP_HIST_LEN - 1, 1);
            self.up_hist[0] = blended;

            for phase in 0..DECIM_FACTOR {
                let mut interp = 0.0f32;
                let mut tap_idx = phase;
                let mut hist_idx = 0;
                while tap_idx < FIR_TAPS {
                    interp += self.up_hist[hist_idx] * self.fir_coeffs[tap_idx];
                    tap_idx += DECIM_FACTOR;
                    hist_idx += 1;
                }
                let low_48k = interp * DECIM_FACTOR as f32;

                // Match exact integer sample index in the linear-phase delayed >7.35 kHz buffer
                let sample_offset_in_step = STEP_48K - (i * DECIM_FACTOR + phase);
                let delayed_idx = self
                    .air_delay_write
                    .wrapping_sub(air_delay_samples + sample_offset_in_step)
                    & AIR_DELAY_MASK;
                let high_air = self.air_delay_ring[delayed_idx] * air_mix;

                self.push_out_sample(low_48k + high_air);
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
    fn models_load_when_env_dir_is_set() {
        if std::env::var("VOXLOCK_MODELS_DIR").is_ok() {
            let eng = VoxLockEngine::new();
            assert!(eng.model_ready, "{}", eng.diagnostics);
        }
    }
}

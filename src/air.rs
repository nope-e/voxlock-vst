use std::f64::consts::PI;
use std::path::Path;
use std::sync::Arc;

use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

pub const AIR_FS: usize = 48_000;
pub const AIR_NFFT: usize = 1536;
pub const AIR_HOP: usize = 768; // 16 ms @ 48 kHz
pub const AIR_N_BINS: usize = AIR_NFFT / 2 + 1; // 769
pub const AIR_CUTOFF_HZ: f64 = 7350.0;
pub const AIR_N_LOW: usize = 24;
pub const AIR_N_HIGH: usize = 24;
pub const AIR_FEAT_DIM: usize = AIR_N_LOW * 3 + AIR_N_HIGH; // 96
pub const AIR_HIDDEN_DIM: usize = 128;
pub const AIR_NUM_LAYERS: usize = 2;
pub const AIR_STATE_LEN: usize = AIR_NUM_LAYERS * AIR_HIDDEN_DIM; // 2 * 1 * 128 = 256
pub const AIR_FRAMES_PER_STEP: usize = 2;
pub const AIR_STEP_48K: usize = AIR_HOP * AIR_FRAMES_PER_STEP; // 1536 (32 ms @ 48 kHz)
const HIST_LEN: usize = AIR_HOP + AIR_STEP_48K; // 2304

#[inline]
fn hz_to_erb(hz: f64) -> f64 {
    21.4 * (1.0 + 0.00437 * hz).log10()
}

#[inline]
fn erb_to_hz(erb: f64) -> f64 {
    (10.0_f64.powf(erb / 21.4) - 1.0) / 0.00437
}

fn build_triangular_filterbank<const N_BANDS: usize>(
    f_min: f64,
    f_max: f64,
    freqs_hz: &[f64; AIR_N_BINS],
    normalize_per_bin: bool,
) -> (Vec<[f32; AIR_N_BINS]>, Vec<(usize, usize)>) {
    let erb_min = hz_to_erb(f_min);
    let erb_max = hz_to_erb(f_max);
    let mut hz_edges = vec![0.0_f64; N_BANDS + 2];
    for (i, edge) in hz_edges.iter_mut().enumerate() {
        let t = i as f64 / (N_BANDS + 1) as f64;
        *edge = erb_to_hz(erb_min + (erb_max - erb_min) * t);
    }

    let mut weights = vec![[0.0_f32; AIR_N_BINS]; N_BANDS];
    for b in 0..N_BANDS {
        let lo = hz_edges[b];
        let center = hz_edges[b + 1];
        let hi = hz_edges[b + 2];
        let up_den = (center - lo).max(1e-6);
        let dn_den = (hi - center).max(1e-6);
        for (k, &f) in freqs_hz.iter().enumerate() {
            let up = (f - lo) / up_den;
            let down = (hi - f) / dn_den;
            weights[b][k] = up.min(down).clamp(0.0, 1.0) as f32;
        }
    }

    if normalize_per_bin {
        for (k, &f) in freqs_hz.iter().enumerate() {
            if f < f_min {
                for row in &mut weights {
                    row[k] = 0.0;
                }
                continue;
            }
            let mut col_sum = 0.0_f32;
            for row in &weights {
                col_sum += row[k];
            }
            if col_sum < 1e-8 {
                let mut best_b = 0usize;
                let mut best_dist = f64::MAX;
                for b in 0..N_BANDS {
                    let d = (hz_edges[b + 1] - f).abs();
                    if d < best_dist {
                        best_dist = d;
                        best_b = b;
                    }
                }
                weights[best_b][k] = 1.0;
                col_sum = 1.0;
            }
            let inv = 1.0 / col_sum.max(1e-8);
            for row in &mut weights {
                row[k] *= inv;
            }
        }
    } else {
        for b in 0..N_BANDS {
            let mut row_sum: f32 = weights[b].iter().sum();
            if row_sum < 1e-8 {
                let mut best_k = 0usize;
                let mut best_dist = f64::MAX;
                for (k, &f) in freqs_hz.iter().enumerate() {
                    let d = (f - hz_edges[b + 1]).abs();
                    if d < best_dist {
                        best_dist = d;
                        best_k = k;
                    }
                }
                weights[b][best_k] = 1.0;
                row_sum = 1.0;
            }
            let inv = 1.0 / row_sum.max(1e-8);
            for v in &mut weights[b] {
                *v *= inv;
            }
        }
    }

    let ranges = weights
        .iter()
        .map(|row| {
            let mut start = AIR_N_BINS;
            let mut end = 0usize;
            for (k, &v) in row.iter().enumerate() {
                if v > 0.0 {
                    if start == AIR_N_BINS {
                        start = k;
                    }
                    end = k + 1;
                }
            }
            if start >= end {
                (0, 0)
            } else {
                (start, end)
            }
        })
        .collect();

    (weights, ranges)
}

/// Deterministic 48 kHz ERB filterbank aligned with `train_air/erb.py`.
pub struct ErbFilterbank48k {
    pub w_low: Vec<[f32; AIR_N_BINS]>,
    pub w_low_ranges: Vec<(usize, usize)>,
    pub w_high_ana: Vec<[f32; AIR_N_BINS]>,
    pub w_high_ana_ranges: Vec<(usize, usize)>,
    pub w_high_synth: Vec<[f32; AIR_N_BINS]>,
    pub w_high_synth_ranges: Vec<(usize, usize)>,
    pub air_bin_start: usize,
    pub window: [f32; AIR_NFFT],
    pub win2: [f32; AIR_NFFT],
}

impl ErbFilterbank48k {
    pub fn new() -> Self {
        let mut freqs_hz = [0.0_f64; AIR_N_BINS];
        let step = (AIR_FS as f64 * 0.5) / (AIR_N_BINS - 1) as f64;
        for (k, f) in freqs_hz.iter_mut().enumerate() {
            *f = k as f64 * step;
        }

        let (w_low, w_low_ranges) =
            build_triangular_filterbank::<AIR_N_LOW>(60.0, AIR_CUTOFF_HZ, &freqs_hz, false);
        let (w_high_synth, w_high_synth_ranges) = build_triangular_filterbank::<AIR_N_HIGH>(
            AIR_CUTOFF_HZ,
            AIR_FS as f64 * 0.5,
            &freqs_hz,
            true,
        );
        let (w_high_ana, w_high_ana_ranges) = build_triangular_filterbank::<AIR_N_HIGH>(
            AIR_CUTOFF_HZ,
            AIR_FS as f64 * 0.5,
            &freqs_hz,
            false,
        );

        let air_bin_start = freqs_hz
            .iter()
            .position(|&f| f >= AIR_CUTOFF_HZ)
            .unwrap_or(AIR_N_BINS);

        // Symmetric Hann window matching `np.hanning(1536)`.
        let mut window = [0.0_f32; AIR_NFFT];
        let mut win2 = [0.0_f32; AIR_NFFT];
        let denom = (AIR_NFFT - 1) as f64;
        for n in 0..AIR_NFFT {
            let w = (0.5 - 0.5 * (2.0 * PI * n as f64 / denom).cos()) as f32;
            window[n] = w;
            win2[n] = w * w;
        }

        Self {
            w_low,
            w_low_ranges,
            w_high_ana,
            w_high_ana_ranges,
            w_high_synth,
            w_high_synth_ranges,
            air_bin_start,
            window,
            win2,
        }
    }

    #[inline]
    pub fn extract_frame_features(
        &self,
        mix_mag: &[f32; AIR_N_BINS],
        tse_mag: &[f32; AIR_N_BINS],
        out_feat: &mut [f32; AIR_FEAT_DIM],
    ) {
        for b in 0..AIR_N_LOW {
            let (s, e) = self.w_low_ranges[b];
            let row = &self.w_low[b];
            let mut mix_low = 0.0_f32;
            let mut tgt_low = 0.0_f32;
            for k in s..e {
                let w = row[k];
                mix_low += w * mix_mag[k];
                tgt_low += w * tse_mag[k];
            }
            let ratio = (tgt_low / (mix_low + 1e-5)).clamp(0.0, 1.5);
            out_feat[b] = (mix_low * 10.0).ln_1p();
            out_feat[AIR_N_LOW + b] = (tgt_low * 10.0).ln_1p();
            out_feat[AIR_N_LOW * 2 + b] = ratio;
        }

        for b in 0..AIR_N_HIGH {
            let (s, e) = self.w_high_ana_ranges[b];
            let row = &self.w_high_ana[b];
            let mut mix_high = 0.0_f32;
            for k in s..e {
                mix_high += row[k] * mix_mag[k];
            }
            out_feat[AIR_N_LOW * 3 + b] = (mix_high * 10.0).ln_1p();
        }
    }

    #[inline]
    pub fn project_band_mask(
        &self,
        mask_bands: &[f32; AIR_N_HIGH],
        out_bin_mask: &mut [f32; AIR_N_BINS],
    ) {
        // Smooth linear-phase crossover stitching in the FIR transition band (< 7.35 kHz).
        let transition_gain = mask_bands[0].clamp(0.0, 1.0);
        out_bin_mask[..self.air_bin_start].fill(transition_gain);
        out_bin_mask[self.air_bin_start..].fill(0.0);

        for b in 0..AIR_N_HIGH {
            let m = mask_bands[b];
            let (s, e) = self.w_high_synth_ranges[b];
            let row = &self.w_high_synth[b];
            for k in s..e {
                out_bin_mask[k] += row[k] * m;
            }
        }
    }
}

impl Default for ErbFilterbank48k {
    fn default() -> Self {
        Self::new()
    }
}

/// Pre-allocated streaming STFT/ISTFT processor for Air-band masking (zero allocations per step).
pub struct AirStftProcessor {
    fb: Arc<ErbFilterbank48k>,
    fft_fwd: Arc<dyn Fft<f32>>,
    fft_inv: Arc<dyn Fft<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    mix_hist: Vec<f32>,
    tse_hist: Vec<f32>,
    high_hist: Vec<f32>,
    ola_buf: Vec<f32>,
    env_buf: Vec<f32>,
    fft_work: Vec<Complex<f32>>,
    fft_high: Vec<Complex<f32>>, // AIR_FRAMES_PER_STEP * AIR_NFFT
    mix_mag: Box<[f32; AIR_N_BINS]>,
    tse_mag: Box<[f32; AIR_N_BINS]>,
    bin_mask: Box<[f32; AIR_N_BINS]>,
    feats: Box<[f32; AIR_FRAMES_PER_STEP * AIR_FEAT_DIM]>,
}

impl AirStftProcessor {
    pub fn new(fb: Arc<ErbFilterbank48k>) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft_fwd = planner.plan_fft_forward(AIR_NFFT);
        let fft_inv = planner.plan_fft_inverse(AIR_NFFT);
        let scratch_len = fft_fwd
            .get_inplace_scratch_len()
            .max(fft_inv.get_inplace_scratch_len());

        let mut proc = Self {
            fb,
            fft_fwd,
            fft_inv,
            fft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
            mix_hist: vec![0.0; HIST_LEN],
            tse_hist: vec![0.0; HIST_LEN],
            high_hist: vec![0.0; HIST_LEN],
            ola_buf: vec![0.0; HIST_LEN],
            env_buf: vec![0.0; HIST_LEN],
            fft_work: vec![Complex::new(0.0, 0.0); AIR_NFFT],
            fft_high: vec![Complex::new(0.0, 0.0); AIR_FRAMES_PER_STEP * AIR_NFFT],
            mix_mag: vec![0.0_f32; AIR_N_BINS].into_boxed_slice().try_into().unwrap(),
            tse_mag: vec![0.0_f32; AIR_N_BINS].into_boxed_slice().try_into().unwrap(),
            bin_mask: vec![0.0_f32; AIR_N_BINS].into_boxed_slice().try_into().unwrap(),
            feats: vec![0.0_f32; AIR_FRAMES_PER_STEP * AIR_FEAT_DIM]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
        };
        proc.reset();
        proc
    }

    pub fn reset(&mut self) {
        self.mix_hist.fill(0.0);
        self.tse_hist.fill(0.0);
        self.high_hist.fill(0.0);
        self.ola_buf.fill(0.0);
        self.env_buf.fill(0.0);
        self.env_buf[..AIR_HOP].copy_from_slice(&self.fb.win2[AIR_HOP..]);
    }

    fn analyze_frame(
        &mut self,
        mix_48k: &[f32; AIR_STEP_48K],
        tse_48k: &[f32; AIR_STEP_48K],
        high_48k: &[f32; AIR_STEP_48K],
    ) {
        self.mix_hist.copy_within(AIR_STEP_48K..HIST_LEN, 0);
        self.mix_hist[AIR_HOP..HIST_LEN].copy_from_slice(mix_48k);
        self.tse_hist.copy_within(AIR_STEP_48K..HIST_LEN, 0);
        self.tse_hist[AIR_HOP..HIST_LEN].copy_from_slice(tse_48k);
        self.high_hist.copy_within(AIR_STEP_48K..HIST_LEN, 0);
        self.high_hist[AIR_HOP..HIST_LEN].copy_from_slice(high_48k);

        for j in 0..AIR_FRAMES_PER_STEP {
            let off = j * AIR_HOP;

            // Mix FFT -> magnitude
            for n in 0..AIR_NFFT {
                self.fft_work[n] = Complex::new(self.mix_hist[off + n] * self.fb.window[n], 0.0);
            }
            self.fft_fwd
                .process_with_scratch(&mut self.fft_work, &mut self.fft_scratch);
            for k in 0..AIR_N_BINS {
                self.mix_mag[k] = self.fft_work[k].norm();
            }

            // TSE FFT -> magnitude
            for n in 0..AIR_NFFT {
                self.fft_work[n] = Complex::new(self.tse_hist[off + n] * self.fb.window[n], 0.0);
            }
            self.fft_fwd
                .process_with_scratch(&mut self.fft_work, &mut self.fft_scratch);
            for k in 0..AIR_N_BINS {
                self.tse_mag[k] = self.fft_work[k].norm();
            }

            // High-band FFT -> retained complex spectrum for masked synthesis
            let high_off = j * AIR_NFFT;
            let high_spec = &mut self.fft_high[high_off..high_off + AIR_NFFT];
            for n in 0..AIR_NFFT {
                high_spec[n] = Complex::new(self.high_hist[off + n] * self.fb.window[n], 0.0);
            }
            self.fft_fwd
                .process_with_scratch(high_spec, &mut self.fft_scratch);

            let feat_off = j * AIR_FEAT_DIM;
            let feat_slice: &mut [f32; AIR_FEAT_DIM] = (&mut self.feats
                [feat_off..feat_off + AIR_FEAT_DIM])
                .try_into()
                .unwrap();
            self.fb
                .extract_frame_features(&self.mix_mag, &self.tse_mag, feat_slice);
        }
    }

    fn synthesize_with_bin_masks(
        &mut self,
        bin_masks: &[[f32; AIR_N_BINS]; AIR_FRAMES_PER_STEP],
        out_air: &mut [f32; AIR_STEP_48K],
    ) {
        let inv_nfft = 1.0_f32 / AIR_NFFT as f32;
        for j in 0..AIR_FRAMES_PER_STEP {
            let mask = &bin_masks[j];
            let high_off = j * AIR_NFFT;
            let spec = &mut self.fft_high[high_off..high_off + AIR_NFFT];

            spec[0] = Complex::new(spec[0].re * mask[0], 0.0);
            spec[AIR_NFFT / 2] = Complex::new(spec[AIR_NFFT / 2].re * mask[AIR_N_BINS - 1], 0.0);
            for k in 1..(AIR_NFFT / 2) {
                let c = spec[k] * mask[k];
                spec[k] = c;
                spec[AIR_NFFT - k] = c.conj();
            }

            self.fft_inv
                .process_with_scratch(spec, &mut self.fft_scratch);

            let off = j * AIR_HOP;
            for n in 0..AIR_NFFT {
                self.ola_buf[off + n] += spec[n].re * inv_nfft * self.fb.window[n];
                self.env_buf[off + n] += self.fb.win2[n];
            }
        }

        for n in 0..AIR_STEP_48K {
            let denom = self.env_buf[n].max(1e-8);
            out_air[n] = self.ola_buf[n] / denom;
        }

        self.ola_buf.copy_within(AIR_STEP_48K..HIST_LEN, 0);
        self.ola_buf[AIR_HOP..HIST_LEN].fill(0.0);
        self.env_buf.copy_within(AIR_STEP_48K..HIST_LEN, 0);
        self.env_buf[AIR_HOP..HIST_LEN].fill(0.0);
    }

    /// Runs analysis -> mask -> synthesis using caller-supplied per-bin masks (used by reconstruction tests).
    pub fn stft_istft_with_mask(
        &mut self,
        high_48k: &[f32; AIR_STEP_48K],
        bin_masks: &[[f32; AIR_N_BINS]; AIR_FRAMES_PER_STEP],
        out_air: &mut [f32; AIR_STEP_48K],
    ) {
        self.analyze_frame(high_48k, high_48k, high_48k);
        self.synthesize_with_bin_masks(bin_masks, out_air);
    }
}

/// Streaming causal 2-layer GRU Air-band mask runner backed by `air_mask.onnx`.
pub struct AirMaskRunner {
    session: Session,
    stft: AirStftProcessor,
    h_state: [f32; AIR_STATE_LEN],
    frame_bin_masks: Box<[[f32; AIR_N_BINS]; AIR_FRAMES_PER_STEP]>,
}

impl AirMaskRunner {
    pub fn load(
        env: &Environment,
        model_path: &Path,
        fb: Arc<ErbFilterbank48k>,
    ) -> Result<Self, String> {
        let session = Session::builder(env)
            .map_err(|e| format!("Air session builder error: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| format!("Air opt level error: {e}"))?
            .with_intra_threads(1)
            .map_err(|e| format!("Air thread config error: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("Air inter-thread config error: {e}"))?
            .with_config_entry("session.intra_op.allow_spinning", "0")
            .map_err(|e| format!("Air spin config error: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("Load air_mask.onnx failed: {e}"))?;

        Ok(Self {
            session,
            stft: AirStftProcessor::new(fb),
            h_state: [0.0; AIR_STATE_LEN],
            frame_bin_masks: vec![[0.0_f32; AIR_N_BINS]; AIR_FRAMES_PER_STEP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
        })
    }

    pub fn reset(&mut self) {
        self.stft.reset();
        self.h_state.fill(0.0);
    }

    pub fn process_step(
        &mut self,
        mix_48k: &[f32; AIR_STEP_48K],
        tse_48k: &[f32; AIR_STEP_48K],
        high_48k: &[f32; AIR_STEP_48K],
        out_neural_air: &mut [f32; AIR_STEP_48K],
    ) -> Result<(), String> {
        self.stft.analyze_frame(mix_48k, tse_48k, high_48k);

        let feats_val = TensorRef::from_array_view((
            [1usize, AIR_FRAMES_PER_STEP, AIR_FEAT_DIM],
            self.stft.feats.as_slice(),
        ))
        .map_err(|e| e.to_string())?;
        let h_val = TensorRef::from_array_view((
            [AIR_NUM_LAYERS, 1usize, AIR_HIDDEN_DIM],
            self.h_state.as_slice(),
        ))
        .map_err(|e| e.to_string())?;

        let outputs = self
            .session
            .run(ort::inputs![
                "feats" => feats_val,
                "h_in" => h_val,
            ])
            .map_err(|e| format!("Air ORT run error: {e}"))?;

        let (_, mask_bands) = outputs["mask_bands"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let (_, h_out) = outputs["h_out"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;

        let expected_mask_len = AIR_FRAMES_PER_STEP * AIR_N_HIGH;
        if mask_bands.len() < expected_mask_len {
            return Err(format!(
                "Unexpected mask_bands len: {} < {}",
                mask_bands.len(),
                expected_mask_len
            ));
        }

        let h_copy = h_out.len().min(AIR_STATE_LEN);
        self.h_state[..h_copy].copy_from_slice(&h_out[..h_copy]);

        for j in 0..AIR_FRAMES_PER_STEP {
            let off = j * AIR_N_HIGH;
            let bands: &[f32; AIR_N_HIGH] =
                mask_bands[off..off + AIR_N_HIGH].try_into().unwrap();
            self.stft
                .fb
                .project_band_mask(bands, &mut self.stft.bin_mask);
            self.frame_bin_masks[j] = *self.stft.bin_mask;
        }

        self.stft
            .synthesize_with_bin_masks(&self.frame_bin_masks, out_neural_air);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn erb_filterbank_matches_python_json() {
        let json_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("train_air")
            .join("checkpoints")
            .join("erb_filterbank.json");
        if !json_path.is_file() {
            return;
        }

        let raw = std::fs::read_to_string(&json_path).expect("read erb_filterbank.json");
        let v: serde_json::Value = serde_json::from_str(&raw).expect("parse erb_filterbank.json");
        let fb = ErbFilterbank48k::new();

        assert_eq!(v["air_bin_start"].as_u64().unwrap() as usize, fb.air_bin_start);
        assert_eq!(fb.air_bin_start, 236);

        let check_mat = |name: &str, ours: &[[f32; AIR_N_BINS]]| {
            let rows = v[name].as_array().unwrap();
            assert_eq!(rows.len(), ours.len(), "{name} row count mismatch");
            let mut max_err = 0.0_f32;
            for (r, row_val) in rows.iter().enumerate() {
                let cols = row_val.as_array().unwrap();
                assert_eq!(cols.len(), AIR_N_BINS, "{name} col count mismatch");
                for (c, cell) in cols.iter().enumerate() {
                    let expected = cell.as_f64().unwrap() as f32;
                    let err = (ours[r][c] - expected).abs();
                    if err > max_err {
                        max_err = err;
                    }
                }
            }
            assert!(
                max_err < 1e-6,
                "{name} max_abs_err={max_err:.3e} exceeds 1e-6"
            );
        };

        check_mat("w_low", &fb.w_low);
        check_mat("w_high_ana", &fb.w_high_ana);
        check_mat("w_high_synth", &fb.w_high_synth);
    }

    #[test]
    fn air_stft_ola_unity_mask_perfect_reconstruction() {
        let fb = Arc::new(ErbFilterbank48k::new());
        let mut stft = AirStftProcessor::new(fb);
        let unity = [[1.0_f32; AIR_N_BINS]; AIR_FRAMES_PER_STEP];

        let total_steps = 6;
        let total_len = total_steps * AIR_STEP_48K;
        let mut inp = vec![0.0_f32; total_len];
        for (i, s) in inp.iter_mut().enumerate() {
            let t = i as f64 / AIR_FS as f64;
            *s = (0.3 * (2.0 * PI * 8500.0 * t).sin()
                + 0.25 * (2.0 * PI * 14200.0 * t).sin()
                + 0.15 * (2.0 * PI * 440.0 * t).sin()) as f32;
        }
        inp[AIR_STEP_48K + 512] += 0.5;
        inp[AIR_STEP_48K * 2 + 123] -= 0.4;

        let mut out = vec![0.0_f32; total_len];
        let mut step_in = [0.0_f32; AIR_STEP_48K];
        let mut step_out = [0.0_f32; AIR_STEP_48K];

        for s in 0..total_steps {
            let off = s * AIR_STEP_48K;
            step_in.copy_from_slice(&inp[off..off + AIR_STEP_48K]);
            stft.stft_istft_with_mask(&step_in, &unity, &mut step_out);
            out[off..off + AIR_STEP_48K].copy_from_slice(&step_out);
        }

        let mut max_err = 0.0_f32;
        for i in AIR_HOP..total_len {
            let err = (out[i] - inp[i - AIR_HOP]).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err < 1e-5,
            "STFT/ISTFT unity-mask reconstruction error too large: {max_err:.3e}"
        );
    }

    #[test]
    fn air_mask_onnx_streams_cleanly() {
        let Ok(models_dir) = std::env::var("VOXLOCK_MODELS_DIR") else {
            return;
        };
        let base = PathBuf::from(&models_dir);
        let air_path = [base.join("air_mask.onnx"), base.join("Models").join("air_mask.onnx")]
            .into_iter()
            .find(|p| p.is_file());
        let Some(air_path) = air_path else {
            return;
        };
        let dll_path = [base.join("onnxruntime.dll"), base.join("Models").join("onnxruntime.dll")]
            .into_iter()
            .find(|p| p.is_file());
        let env = crate::engine::ensure_ort_env(dll_path.as_deref()).expect("init ORT env");
        let fb = Arc::new(ErbFilterbank48k::new());
        let mut runner = AirMaskRunner::load(env, &air_path, fb).expect("load air_mask.onnx");

        let mut mix = [0.0_f32; AIR_STEP_48K];
        let mut tse = [0.0_f32; AIR_STEP_48K];
        let mut high = [0.0_f32; AIR_STEP_48K];
        let mut out = [0.0_f32; AIR_STEP_48K];

        for i in 0..AIR_STEP_48K {
            let t = i as f64 / AIR_FS as f64;
            let low = (0.25 * (2.0 * PI * 1200.0 * t).sin()) as f32;
            let hi = (0.15 * (2.0 * PI * 10500.0 * t).sin()) as f32;
            mix[i] = low + hi;
            tse[i] = low;
            high[i] = hi;
        }

        let start = std::time::Instant::now();
        let steps = 10;
        for _ in 0..steps {
            runner
                .process_step(&mix, &tse, &high, &mut out)
                .expect("air_mask.onnx step failed");
            assert!(out.iter().all(|v| v.is_finite()), "non-finite air output");
        }
        let avg_ms = start.elapsed().as_secs_f64() * 1000.0 / steps as f64;
        assert!(avg_ms < 25.0, "air_mask.onnx too slow: {avg_ms:.2} ms/step");
    }
}

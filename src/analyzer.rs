use std::sync::Arc;

use parking_lot::Mutex;
use rustfft::{num_complex::Complex, Fft, FftPlanner};

pub const FFT_SIZE: usize = 1024;
pub const SPEC_BINS: usize = 128; // Log-spaced display bins across 20 Hz .. 20 kHz
pub const ENV_HISTORY: usize = 200; // Scrolling envelope points (~3.5 s @ ~60 fps)

#[derive(Clone)]
pub struct AnalyzerSnapshot {
    pub in_spec_db: [f32; SPEC_BINS],
    pub out_spec_db: [f32; SPEC_BINS],
    pub in_env_db: [f32; ENV_HISTORY],
    pub out_env_db: [f32; ENV_HISTORY],
    pub presence_history: [f32; ENV_HISTORY],
    pub env_write: usize,
    pub presence_pct: f32,
    pub reduction_db: f32,
    pub in_db: f32,
    pub out_db: f32,
}

impl Default for AnalyzerSnapshot {
    fn default() -> Self {
        Self {
            in_spec_db: [-80.0; SPEC_BINS],
            out_spec_db: [-80.0; SPEC_BINS],
            in_env_db: [-80.0; ENV_HISTORY],
            out_env_db: [-80.0; ENV_HISTORY],
            presence_history: [0.0; ENV_HISTORY],
            env_write: 0,
            presence_pct: 0.0,
            reduction_db: 0.0,
            in_db: -80.0,
            out_db: -80.0,
        }
    }
}

fn sanitize_db(db: f32) -> f32 {
    if db.is_finite() {
        db.clamp(-80.0, 0.0)
    } else {
        -80.0
    }
}

/// Thread-safe visual telemetry state fed from the DSP engine / UI refresh loop.
pub struct AnalyzerState {
    in_ring: Mutex<Vec<f32>>,
    out_ring: Mutex<Vec<f32>>,
    ring_pos: Mutex<usize>,
    snapshot: Mutex<AnalyzerSnapshot>,
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    bin_ranges: Mutex<[(usize, usize); SPEC_BINS]>,
}

impl AnalyzerState {
    pub fn new(sample_rate: f32) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);
        let window: Vec<f32> = (0..FFT_SIZE)
            .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / FFT_SIZE as f32).cos())
            .collect();

        let bin_ranges = compute_log_bin_ranges(sample_rate.max(8000.0));

        Self {
            in_ring: Mutex::new(vec![0.0; FFT_SIZE]),
            out_ring: Mutex::new(vec![0.0; FFT_SIZE]),
            ring_pos: Mutex::new(0),
            snapshot: Mutex::new(AnalyzerSnapshot::default()),
            fft,
            window,
            bin_ranges: Mutex::new(bin_ranges),
        }
    }

    /// Updates frequency bins and clears buffers in place so existing UI `Arc` handles stay connected.
    pub fn set_sample_rate(&self, sample_rate: f32) {
        *self.bin_ranges.lock() = compute_log_bin_ranges(sample_rate.max(8000.0));
        self.in_ring.lock().fill(0.0);
        self.out_ring.lock().fill(0.0);
        *self.ring_pos.lock() = 0;
        *self.snapshot.lock() = AnalyzerSnapshot::default();
    }

    pub fn push_block(&self, input: &[f32], output: &[f32], presence_ratio: f32) {
        let n = input.len().min(output.len());
        if n == 0 {
            return;
        }

        let (mut in_sq, mut out_sq) = (0.0f32, 0.0f32);
        for i in 0..n {
            in_sq += input[i] * input[i];
            out_sq += output[i] * output[i];
        }
        let in_rms = (in_sq / n as f32).sqrt();
        let out_rms = (out_sq / n as f32).sqrt();
        let in_db = sanitize_db(20.0 * (in_rms + 1e-7).log10());
        let out_db = sanitize_db(20.0 * (out_rms + 1e-7).log10());

        if let (Some(mut in_r), Some(mut out_r), Some(mut pos)) = (
            self.in_ring.try_lock(),
            self.out_ring.try_lock(),
            self.ring_pos.try_lock(),
        ) {
            let mut p = *pos;
            for i in 0..n {
                in_r[p] = if input[i].is_finite() { input[i] } else { 0.0 };
                out_r[p] = if output[i].is_finite() { output[i] } else { 0.0 };
                p += 1;
                if p == FFT_SIZE {
                    p = 0;
                }
            }
            *pos = p;
        }

        if let Some(mut snap) = self.snapshot.try_lock() {
            snap.in_db = snap.in_db * 0.65 + in_db * 0.35;
            snap.out_db = snap.out_db * 0.65 + out_db * 0.35;
            let reduction = (in_db - out_db).max(0.0);
            snap.reduction_db = snap.reduction_db * 0.72 + reduction * 0.28;
            snap.presence_pct = snap.presence_pct * 0.65 + (presence_ratio.clamp(0.0, 1.0) * 100.0) * 0.35;

            let w = snap.env_write;
            snap.in_env_db[w] = in_db;
            snap.out_env_db[w] = out_db;
            snap.presence_history[w] = presence_ratio.clamp(0.0, 1.0);
            snap.env_write = (w + 1) % ENV_HISTORY;
        }
    }

    /// Computes smoothed FFT spectra on the UI thread (zero cost on audio thread).
    pub fn snapshot_with_fft(&self) -> AnalyzerSnapshot {
        let mut in_buf = [0.0f32; FFT_SIZE];
        let mut out_buf = [0.0f32; FFT_SIZE];
        {
            let in_r = self.in_ring.lock();
            let out_r = self.out_ring.lock();
            let pos = *self.ring_pos.lock();
            for i in 0..FFT_SIZE {
                let idx = (pos + i) % FFT_SIZE;
                in_buf[i] = in_r[idx] * self.window[i];
                out_buf[i] = out_r[idx] * self.window[i];
            }
        }

        let in_mag = self.compute_spectrum(&in_buf);
        let out_mag = self.compute_spectrum(&out_buf);

        let mut snap = self.snapshot.lock();
        for i in 0..SPEC_BINS {
            let target_in = in_mag[i];
            let target_out = out_mag[i];
            let ai = if target_in > snap.in_spec_db[i] { 0.45 } else { 0.14 };
            let ao = if target_out > snap.out_spec_db[i] { 0.45 } else { 0.14 };
            snap.in_spec_db[i] += (target_in - snap.in_spec_db[i]) * ai;
            snap.out_spec_db[i] += (target_out - snap.out_spec_db[i]) * ao;
        }
        snap.clone()
    }

    fn compute_spectrum(&self, windowed: &[f32; FFT_SIZE]) -> [f32; SPEC_BINS] {
        let mut buf: [Complex<f32>; FFT_SIZE] = std::array::from_fn(|i| Complex::new(windowed[i], 0.0));
        self.fft.process(&mut buf);

        let scale = 2.0 / (FFT_SIZE as f32 * 0.5);
        let bin_ranges = *self.bin_ranges.lock();
        let mut out = [-80.0f32; SPEC_BINS];
        for (i, &(start, end)) in bin_ranges.iter().enumerate() {
            let mut max_mag = 0.0f32;
            for c in &buf[start..=end] {
                let m = c.norm() * scale;
                if m > max_mag {
                    max_mag = m;
                }
            }
            out[i] = sanitize_db(20.0 * (max_mag + 1e-7).log10());
        }
        out
    }
}

fn compute_log_bin_ranges(sample_rate: f32) -> [(usize, usize); SPEC_BINS] {
    let min_hz = 20.0f32;
    let max_hz = (sample_rate * 0.48).min(20_000.0).max(min_hz + 100.0);
    let nyq_bins = FFT_SIZE / 2 - 1;
    let hz_per_bin = sample_rate / FFT_SIZE as f32;

    let mut ranges = [(1usize, 1usize); SPEC_BINS];
    for (i, slot) in ranges.iter_mut().enumerate() {
        let t0 = i as f32 / SPEC_BINS as f32;
        let t1 = (i + 1) as f32 / SPEC_BINS as f32;
        let f0 = min_hz * (max_hz / min_hz).powf(t0);
        let f1 = min_hz * (max_hz / min_hz).powf(t1);
        let b0 = ((f0 / hz_per_bin).floor() as usize).clamp(1, nyq_bins);
        let b1 = ((f1 / hz_per_bin).ceil() as usize).clamp(b0, nyq_bins);
        *slot = (b0, b1);
    }
    ranges
}

/// Maps frequency in Hz to normalized horizontal display coordinate [0..1] (log scale 20 Hz..20 kHz).
pub fn freq_to_norm_x(hz: f32, sample_rate: f32) -> f32 {
    let min_hz = 20.0f32;
    let max_hz = (sample_rate * 0.48).min(20_000.0).max(min_hz + 100.0);
    ((hz.clamp(min_hz, max_hz) / min_hz).ln() / (max_hz / min_hz).ln()).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyzer_updates_in_place_after_set_sample_rate() {
        let a = Arc::new(AnalyzerState::new(44_100.0));
        let ui_ref = a.clone();

        a.set_sample_rate(48_000.0);

        let sr = 48_000.0f32;
        let inp: Vec<f32> = (0..FFT_SIZE)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / sr).sin())
            .collect();
        let out: Vec<f32> = inp.iter().map(|s| s * 0.2).collect();
        for _ in 0..10 {
            a.push_block(&inp, &out, 0.75);
        }

        let mut snap = ui_ref.snapshot_with_fft();
        for _ in 0..8 {
            snap = ui_ref.snapshot_with_fft();
        }
        assert!(snap.in_db > -20.0, "in_db={}", snap.in_db);
        assert!(snap.reduction_db > 1.0, "reduction_db={}", snap.reduction_db);
        assert!(snap.presence_pct > 10.0, "presence_pct={}", snap.presence_pct);
        let peak_spec = snap
            .in_spec_db
            .iter()
            .copied()
            .fold(-80.0f32, f32::max);
        assert!(peak_spec > -30.0, "peak_spec={peak_spec}");
    }
}

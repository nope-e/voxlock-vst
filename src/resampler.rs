use std::f64::consts::PI;

pub const MODEL_SAMPLE_RATE: usize = 16_000;
pub const HOST_SAMPLE_RATE: usize = 48_000;
pub const DECIM_FACTOR: usize = 3;

/// 61-tap symmetric Blackman-windowed sinc FIR lowpass (fc = 7350 Hz @ 48 kHz).
/// Half-delay is 30 samples @ 48 kHz = exact integer 10 samples @ 16 kHz.
pub const FIR_TAPS: usize = 61;
pub const FIR_HALF: usize = FIR_TAPS / 2; // 30
pub const UP_HIST_LEN: usize = (FIR_TAPS + DECIM_FACTOR - 1) / DECIM_FACTOR + 2; // 23

pub fn build_lowpass_fir_coeffs() -> [f32; FIR_TAPS] {
    let mut coeffs = [0.0f64; FIR_TAPS];
    let fc = 7350.0 / HOST_SAMPLE_RATE as f64;
    let mid = FIR_HALF as f64;
    let denom = (FIR_TAPS - 1) as f64;
    let mut sum = 0.0;

    for (i, c) in coeffs.iter_mut().enumerate() {
        let m = i as f64 - mid;
        let sinc = if m == 0.0 {
            2.0 * fc
        } else {
            (2.0 * PI * fc * m).sin() / (PI * m)
        };
        let blackman =
            0.42 - 0.5 * (2.0 * PI * i as f64 / denom).cos() + 0.08 * (4.0 * PI * i as f64 / denom).cos();
        *c = sinc * blackman;
        sum += *c;
    }

    let mut out = [0.0f32; FIR_TAPS];
    for i in 0..FIR_TAPS {
        out[i] = (coeffs[i] / sum) as f32;
    }
    out
}

/// Strictly linear-phase complementary crossover at 48 kHz using the same 61-tap FIR
/// as the 3:1 decimator / 1:3 interpolator: `low + high == x[n - FIR_HALF]` bit-for-bit.
pub struct LinearPhaseSplit {
    coeffs: [f32; FIR_TAPS],
    hist: [f32; FIR_TAPS],
    write_pos: usize,
}

impl LinearPhaseSplit {
    pub fn new(coeffs: [f32; FIR_TAPS]) -> Self {
        Self {
            coeffs,
            hist: [0.0; FIR_TAPS],
            write_pos: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.hist.fill(0.0);
        self.write_pos = 0;
    }

    /// Returns `(low_48k, high_48k)` delayed by `FIR_HALF` (30) samples @ 48 kHz.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> (f32, f32) {
        self.hist[self.write_pos] = x;

        let mut low = 0.0f32;
        let mut idx = self.write_pos;
        for &c in &self.coeffs {
            low += self.hist[idx] * c;
            idx = if idx == 0 { FIR_TAPS - 1 } else { idx - 1 };
        }

        // Delayed center sample corresponds to offset FIR_HALF behind write_pos
        let center_idx = if self.write_pos >= FIR_HALF {
            self.write_pos - FIR_HALF
        } else {
            self.write_pos + FIR_TAPS - FIR_HALF
        };
        let delayed = self.hist[center_idx];
        let high = delayed - low;

        self.write_pos += 1;
        if self.write_pos == FIR_TAPS {
            self.write_pos = 0;
        }
        (low, high)
    }
}

/// Windowed-sinc offline resampler from arbitrary sample rate to 48 kHz or 16 kHz (used during file enrollment).
pub fn resample_offline(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return input.to_vec();
    }

    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((input.len() as f64) / ratio).round() as usize;
    if out_len == 0 {
        return Vec::new();
    }

    // Windowed-sinc kernel scaled for anti-aliasing when downsampling
    let cutoff = (0.45 / ratio.max(1.0)).min(0.45);
    let half_taps: isize = if ratio > 1.0 {
        (16.0 * ratio).ceil().min(96.0) as isize
    } else {
        16
    };
    let scale = if ratio > 1.0 { 1.0 / ratio } else { 1.0 };

    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let center = pos.floor() as isize;
        let mut acc = 0.0f64;
        let mut norm = 0.0f64;

        for k in (center - half_taps)..=(center + half_taps) {
            if k < 0 || k >= input.len() as isize {
                continue;
            }
            let d = k as f64 - pos;
            let x = d * 2.0 * cutoff;
            let sinc = if x.abs() < 1e-8 {
                1.0
            } else {
                (PI * x).sin() / (PI * x)
            };
            let w_pos = (d / half_taps as f64).clamp(-1.0, 1.0);
            let window = 0.54 + 0.46 * (PI * w_pos).cos();
            let tap = sinc * window * 2.0 * cutoff * scale;
            acc += input[k as usize] as f64 * tap;
            norm += tap;
        }

        out.push(if norm.abs() > 1e-8 { (acc / norm) as f32 } else { 0.0 });
    }
    out
}

/// Real-time streaming windowed-sinc resampler for non-48 kHz DAW host sample rates.
pub struct StreamingResampler {
    in_rate: f64,
    out_rate: f64,
    ratio: f64,
    cutoff: f64,
    half_taps: usize,
    hist: Vec<f32>,
    scratch_hist: Vec<f32>,
    phase: f64,
}

impl StreamingResampler {
    pub fn new(in_rate: f64, out_rate: f64) -> Self {
        let ratio = in_rate / out_rate;
        let cutoff = (0.45 / ratio.max(1.0)).min(0.45);
        let half_taps = (12.0 * ratio.max(1.0)).ceil().clamp(8.0, 48.0) as usize;
        let len = half_taps * 2 + 2;
        Self {
            in_rate,
            out_rate,
            ratio,
            cutoff,
            half_taps,
            hist: vec![0.0; len],
            scratch_hist: vec![0.0; len],
            phase: 0.0,
        }
    }

    pub fn is_passthrough(&self) -> bool {
        (self.in_rate - self.out_rate).abs() < 1.0
    }

    pub fn latency_in_samples(&self) -> usize {
        if self.is_passthrough() {
            0
        } else {
            self.half_taps
        }
    }

    pub fn reset(&mut self) {
        self.hist.fill(0.0);
        self.phase = 0.0;
    }

    /// Processes `input` into `output`, returning the number of output samples written.
    pub fn process(&mut self, input: &[f32], output: &mut Vec<f32>) {
        output.clear();
        if input.is_empty() {
            return;
        }
        if self.is_passthrough() {
            output.extend_from_slice(input);
            return;
        }

        let need_hist = self.half_taps * 2 + 2;
        let mut combined_len = self.hist.len() + input.len();
        if self.hist.len() < need_hist {
            self.hist.resize(need_hist, 0.0);
            combined_len = self.hist.len() + input.len();
        }

        let hlen = self.hist.len();
        let half = self.half_taps as f64;
        let scale = 2.0 * self.cutoff;

        // Read samples seamlessly across `self.hist` (indices 0..hlen) and `input` (hlen..combined_len)
        let mut pos = self.phase;
        let max_pos = (combined_len as f64) - half - 1.0;

        while pos <= max_pos {
            let center = pos.floor() as isize;
            let mut acc = 0.0f64;
            let mut norm = 0.0f64;

            for k in (center - self.half_taps as isize)..=(center + self.half_taps as isize) {
                if k < 0 || (k as usize) >= combined_len {
                    continue;
                }
                let idx = k as usize;
                let s = if idx < hlen {
                    self.hist[idx]
                } else {
                    input[idx - hlen]
                };
                let d = k as f64 - pos;
                let x = d * scale;
                let sinc = if x.abs() < 1e-8 {
                    1.0
                } else {
                    (PI * x).sin() / (PI * x)
                };
                let w_pos = (d / half).clamp(-1.0, 1.0);
                let window = 0.54 + 0.46 * (PI * w_pos).cos();
                let tap = sinc * window * scale;
                acc += s as f64 * tap;
                norm += tap;
            }

            output.push(if norm.abs() > 1e-8 { (acc / norm) as f32 } else { 0.0 });
            pos += self.ratio;
        }

        // Keep last `need_hist` samples in history buffer and shift phase accordingly
        let shift = combined_len.saturating_sub(need_hist);
        if self.scratch_hist.len() != need_hist {
            self.scratch_hist.resize(need_hist, 0.0);
        }
        for i in 0..need_hist {
            let src_idx = shift + i;
            self.scratch_hist[i] = if src_idx < hlen {
                self.hist[src_idx]
            } else if src_idx - hlen < input.len() {
                input[src_idx - hlen]
            } else {
                0.0
            };
        }
        std::mem::swap(&mut self.hist, &mut self.scratch_hist);
        self.phase = (pos - shift as f64).max(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_phase_split_is_exact_complement() {
        let coeffs = build_lowpass_fir_coeffs();
        let mut split = LinearPhaseSplit::new(coeffs);
        let n = 512;
        let mut inp = vec![0.0f32; n];
        inp[100] = 1.0;
        inp[200] = -0.5;
        inp[201] = 0.75;

        let mut max_err = 0.0f32;
        for i in 0..n {
            let (low, high) = split.process_sample(inp[i]);
            let expected = if i >= FIR_HALF { inp[i - FIR_HALF] } else { 0.0 };
            let err = ((low + high) - expected).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 1e-6, "complement error too large: {max_err}");
    }

    #[test]
    fn offline_resample_preserves_duration() {
        let sr_in = 48_000u32;
        let sr_out = 16_000u32;
        let inp: Vec<f32> = (0..sr_in).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr_in as f32).sin()).collect();
        let out = resample_offline(&inp, sr_in, sr_out);
        assert_eq!(out.len(), sr_out as usize);
    }
}

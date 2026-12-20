use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::resampler::{resample_offline, MODEL_SAMPLE_RATE};

pub const PHRASE_SAMPLES_16K: usize = 3 * MODEL_SAMPLE_RATE; // 48,000 samples = 3.0 s

/// Serializable neural voiceprint matching SoloVoice's `NeuralVoiceEnrollment` schema.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct NeuralVoiceEnrollment {
    #[serde(default)]
    pub is_enrolled: bool,
    #[serde(default)]
    pub enrolled_at: String,
    #[serde(default)]
    pub phrase_count: usize,

    #[serde(default)]
    pub enroll_n_shape: Vec<usize>,
    #[serde(default)]
    pub enroll_n_data: Vec<f32>,

    #[serde(default)]
    pub k_shape: Vec<usize>,
    #[serde(default)]
    pub k_data: Vec<f32>,

    #[serde(default)]
    pub v_shape: Vec<usize>,
    #[serde(default)]
    pub v_data: Vec<f32>,

    /// 2 seconds of enrolled 16 kHz audio used to warm-start the streaming BSRNN LSTM state.
    #[serde(default)]
    pub warmup_voice16k: Vec<f32>,
}

/// Wrapper for loading SoloVoice's `solovoice_tse_v2.json` directly.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "PascalCase")]
struct SavedAppDataCompat {
    enrollment: NeuralVoiceEnrollment,
}

impl NeuralVoiceEnrollment {
    pub fn is_valid(&self) -> bool {
        self.is_enrolled
            && !self.enroll_n_data.is_empty()
            && !self.k_data.is_empty()
            && !self.v_data.is_empty()
            && !self.enroll_n_shape.is_empty()
            && !self.k_shape.is_empty()
            && !self.v_shape.is_empty()
    }

    /// Loads either a standalone `NeuralVoiceEnrollment` JSON or SoloVoice's `solovoice_tse_v2.json`.
    pub fn load_from_json_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("Failed to read file: {e}"))?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        if let Ok(compat) = serde_json::from_str::<SavedAppDataCompat>(text) {
            if compat.enrollment.is_valid() {
                return Ok(compat.enrollment);
            }
        }
        let direct: NeuralVoiceEnrollment =
            serde_json::from_str(text).map_err(|e| format!("Invalid enrollment JSON: {e}"))?;
        if !direct.is_valid() {
            return Err("JSON file does not contain a valid voiceprint.".to_string());
        }
        Ok(direct)
    }

    pub fn save_to_json_file(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_string(self).map_err(|e| format!("Serialize error: {e}"))?;
        fs::write(path, json).map_err(|e| format!("Write error: {e}"))
    }

    /// Encodes compactly for storing inside VST3/CLAP preset state.
    pub fn to_state_string(&self) -> String {
        if !self.is_valid() {
            return String::new();
        }
        serde_json::to_string(self).unwrap_or_default()
    }

    pub fn from_state_string(s: &str) -> Option<Self> {
        if s.trim().is_empty() {
            return None;
        }
        Self::from_json_str(s).ok()
    }
}

/// Decodes a WAV / FLAC / MP3 audio file into mono f32 samples resampled to 16 kHz.
pub fn decode_audio_file_to_16k(path: &Path) -> Result<Vec<f32>, String> {
    let file = fs::File::open(path).map_err(|e| format!("Open audio failed: {e}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("Unsupported audio format: {e}"))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| "No audio track found in file.".to_string())?;
    let track_id = track.id;
    let src_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| "Missing sample rate metadata.".to_string())?;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("Decoder init failed: {e}"))?;

    let mut mono = Vec::<f32>::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(audio_buf) => {
                let spec = *audio_buf.spec();
                let frames = audio_buf.frames();
                let channels = spec.channels.count().max(1);
                let sb = sample_buf.get_or_insert_with(|| {
                    SampleBuffer::<f32>::new(frames.max(4096) as u64, spec)
                });
                if sb.capacity() < frames * channels {
                    *sb = SampleBuffer::<f32>::new(frames as u64, spec);
                }
                sb.copy_interleaved_ref(audio_buf);
                let interleaved = sb.samples();
                let inv_ch = 1.0 / channels as f32;
                for frame in interleaved.chunks_exact(channels) {
                    let sum: f32 = frame.iter().copied().sum();
                    mono.push(sum * inv_ch);
                }
            }
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(_) => break,
        }
    }

    if mono.is_empty() {
        return Err("Audio file decoded to 0 samples.".to_string());
    }

    Ok(resample_offline(&mono, src_rate, MODEL_SAMPLE_RATE as u32))
}

/// Extracts up to `max_phrases` highest-energy 3-second windows (exact match to SoloVoice C# logic).
pub fn extract_active_3sec_phrases(pcm16k: &[f32], max_phrases: usize) -> Vec<Vec<f32>> {
    let max_phrases = max_phrases.max(1);
    if pcm16k.len() <= PHRASE_SAMPLES_16K {
        let mut padded = vec![0.0f32; PHRASE_SAMPLES_16K];
        padded[..pcm16k.len()].copy_from_slice(pcm16k);
        return vec![padded];
    }

    let block_size = 1600; // 100 ms @ 16 kHz
    let num_blocks = pcm16k.len() / block_size;
    let win_blocks = PHRASE_SAMPLES_16K / block_size; // 30 blocks = 3.0 s
    if num_blocks < win_blocks {
        let mut padded = vec![0.0f32; PHRASE_SAMPLES_16K];
        let copy_len = pcm16k.len().min(PHRASE_SAMPLES_16K);
        padded[..copy_len].copy_from_slice(&pcm16k[..copy_len]);
        return vec![padded];
    }

    let mut block_energy = vec![0.0f32; num_blocks];
    for (b, energy) in block_energy.iter_mut().enumerate() {
        let offset = b * block_size;
        let e: f32 = pcm16k[offset..offset + block_size]
            .iter()
            .map(|s| s * s)
            .sum();
        *energy = e / block_size as f32;
    }

    let mut used = vec![false; num_blocks];
    let mut result = Vec::with_capacity(max_phrases);

    for _ in 0..max_phrases {
        let mut best_sum = -1.0f32;
        let mut best_start = 0usize;

        for start in 0..=(num_blocks - win_blocks) {
            let mut overlap = 0usize;
            let mut sum = 0.0f32;
            for w in 0..win_blocks {
                if used[start + w] {
                    overlap += 1;
                }
                sum += block_energy[start + w];
            }
            if overlap > win_blocks / 3 {
                continue;
            }
            if sum > best_sum {
                best_sum = sum;
                best_start = start;
            }
        }

        if best_sum <= 0.0 {
            break;
        }
        for w in 0..win_blocks {
            used[best_start + w] = true;
        }
        let s = best_start * block_size;
        result.push(pcm16k[s..s + PHRASE_SAMPLES_16K].to_vec());
    }

    if result.is_empty() {
        result.push(pcm16k[..PHRASE_SAMPLES_16K].to_vec());
    }
    result
}

/// Concatenates tensors along `axis` (used for multi-phrase cross-attention tensors).
pub fn concat_tensors_along_axis(
    items: &[(Vec<f32>, Vec<usize>)],
    axis: usize,
) -> (Vec<f32>, Vec<usize>) {
    if items.is_empty() {
        return (Vec::new(), Vec::new());
    }
    if items.len() == 1 {
        return (items[0].0.clone(), items[0].1.clone());
    }

    let rank = items[0].1.len();
    let mut out_shape = items[0].1.clone();
    out_shape[axis] = items.iter().map(|(_, sh)| sh[axis]).sum();

    let outer: usize = out_shape[..axis].iter().product();
    let inner: usize = if axis + 1 < rank {
        out_shape[axis + 1..].iter().product()
    } else {
        1
    };
    let total: usize = out_shape.iter().product();
    let mut out_data = vec![0.0f32; total];
    let out_axis_stride = out_shape[axis] * inner;

    for o in 0..outer {
        let mut dst = o * out_axis_stride;
        for (data, shape) in items {
            let len = shape[axis] * inner;
            let src = o * len;
            out_data[dst..dst + len].copy_from_slice(&data[src..src + len]);
            dst += len;
        }
    }

    (out_data, out_shape)
}

/// Checks basic signal quality before running `enroll.onnx`.
pub fn check_enrollment_signal(pcm16k: &[f32]) -> Result<(f32, f32), String> {
    if pcm16k.len() < PHRASE_SAMPLES_16K {
        return Err("Recording too short — need at least 3 seconds of speech.".to_string());
    }
    let mut peak = 0.0f32;
    let mut sum_sq = 0.0f64;
    for &s in pcm16k {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum_sq += (s as f64) * (s as f64);
    }
    let rms = (sum_sq / pcm16k.len() as f64).sqrt() as f32;
    let rms_db = 20.0 * (rms + 1e-7).log10();
    if rms_db < -50.0 || peak < 0.01 {
        return Err("Signal too quiet — speak closer to the mic or trim silence.".to_string());
    }
    Ok((rms_db, peak))
}

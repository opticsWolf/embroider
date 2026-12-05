//! Write German and English WAVs from a Supertonic 3 preset voice.
//!
//! ```text
//! cargo run --release --features tts --example supertonic -- [out_dir] [voice]
//! ```
//!
//! Defaults: `out_dir = target/supertonic`, `voice = M1`. Set
//! `EMBROIDER_E2E_TTS_DIR` to an HF-layout model copy to stay offline;
//! otherwise the pinned snapshot is downloaded into the HF cache (~398 MB,
//! once). `ORT_DYLIB_PATH` must point at an ONNX Runtime 1.27+ library.
//!
//! This is the only place in the crate that touches audio files — the
//! library itself returns samples and lets the caller decide. The output is
//! synthetic speech: disclose it when publishing (OpenRAIL-M requires it).

use embroider::{
    DeviceReq, Precision, SynthOptions, Supertonic, VoiceStyle, SUPERTONIC3_FALLBACK_MODEL,
    SUPERTONIC3_MODEL, SUPERTONIC3_REVISION,
};
use hound::{SampleFormat, WavSpec, WavWriter};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "target/supertonic".to_string()));
    let voice_name = args.next().unwrap_or_else(|| "M1".to_string());
    std::fs::create_dir_all(&out_dir).expect("create output directory");

    let tts = match std::env::var("EMBROIDER_E2E_TTS_DIR") {
        Ok(dir) => Supertonic::open_dir(Path::new(&dir), DeviceReq::Cpu),
        Err(_) => Supertonic::open(
            SUPERTONIC3_MODEL,
            None,
            None,
            DeviceReq::Cpu,
            Precision::Fp32,
        ),
    }
    .expect("open Supertonic 3");
    let weights = match std::env::var("EMBROIDER_E2E_TTS_DIR") {
        Ok(dir) => format!("local copy ({dir})"),
        Err(_) => format!(
            "{SUPERTONIC3_MODEL}@{SUPERTONIC3_REVISION} (fallback {SUPERTONIC3_FALLBACK_MODEL})"
        ),
    };
    eprintln!("Supertonic 3: {} Hz, voice {voice_name}, weights {weights}", tts.sample_rate());

    let voice: VoiceStyle = tts.voice(&voice_name).expect("preset voice");
    let opts = SynthOptions::default();
    let cases = [
        (
            "de",
            "Guten Morgen! Der Kaffee steht schon auf dem Tisch, und draußen scheint die Sonne.",
        ),
        (
            "en",
            "Good morning! The coffee is already on the table, and the sun is shining outside.",
        ),
    ];

    for (lang, text) in cases {
        let start = Instant::now();
        let audio = tts.synthesize(text, lang, &voice, &opts).expect("synthesize");
        let elapsed = start.elapsed().as_secs_f64();
        let dur = audio.duration_secs() as f64;
        let path = out_dir.join(format!("supertonic-{lang}-{voice_name}.wav"));
        write_wav(&path, &audio.samples, audio.sample_rate).expect("write WAV");
        println!(
            "{lang}: {:.2}s audio, {elapsed:.2}s wall, RTF {:.3} -> {}",
            dur,
            elapsed / dur.max(1e-9),
            path.display()
        );
    }
}

fn write_wav(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), hound::Error> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec)?;
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        writer.write_sample((clamped * i16::MAX as f32) as i16)?;
    }
    writer.finalize()
}

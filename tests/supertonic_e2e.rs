//! End-to-end Supertonic 3 synthesis: one German and one English sentence.
//!
//! There are no torch goldens to diff against — the contract is audible
//! output, so the gates are the boring ones: 44.1 kHz, finite samples in
//! `[-1, 1]`, non-silent (peak and RMS), and a duration inside a plausible
//! band for the sentence. RTF is printed for the record.
//!
//! Ignored by default: needs an ONNX Runtime dylib and ~398 MB of weights.
//! Run:
//!
//! ```text
//! EMBROIDER_E2E=1 cargo test --features tts --test supertonic_e2e -- --ignored --nocapture
//! ```
//!
//! with
//! - `ORT_DYLIB_PATH` → `onnxruntime.dll` (1.27+; 1.31.1 recommended),
//! - `EMBROIDER_E2E_TTS_DIR` → an HF-layout copy of the model (optional;
//!   unset means download the pinned snapshot into the HF cache),
//! - `EMBROIDER_E2E_CUDA=1` to run on CUDA (default CPU).

use embroider::{DeviceReq, Precision, SynthOptions, Supertonic, SUPERTONIC3_MODEL};
use std::path::Path;
use std::time::Instant;

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
}

fn open(device: DeviceReq) -> Supertonic {
    if let Some(dir) = env("EMBROIDER_E2E_TTS_DIR") {
        return Supertonic::open_dir(Path::new(&dir), device)
            .expect("open Supertonic 3 from EMBROIDER_E2E_TTS_DIR");
    }
    // Same registry path as every other model; EMBROIDER_E2E_TTS_INT8=1
    // exercises the community int8 bundle (explicit-only tier).
    let precision = if env("EMBROIDER_E2E_TTS_INT8").is_some() {
        Precision::Int8
    } else {
        Precision::Fp32
    };
    Supertonic::open(SUPERTONIC3_MODEL, None, None, device, precision)
        .expect("open Supertonic 3 from the registry")
}

#[test]
#[ignore = "needs ORT_DYLIB_PATH and ~398 MB of weights; set EMBROIDER_E2E=1"]
fn supertonic_e2e_synthesizes_german_and_english() {
    if env("EMBROIDER_E2E").as_deref() != Some("1") {
        eprintln!("supertonic e2e skipped: set EMBROIDER_E2E=1 and pass `-- --ignored`");
        return;
    }
    let device = if env("EMBROIDER_E2E_CUDA").as_deref() == Some("1") {
        DeviceReq::Cuda
    } else {
        DeviceReq::Cpu
    };

    let tts = open(device);
    assert_eq!(tts.sample_rate(), 44_100, "the shipped weights are 44.1 kHz");
    let voice = tts.voice("M1").expect("preset voice M1");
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

        assert_eq!(audio.sample_rate, 44_100, "{lang}");
        assert!(
            audio.samples.iter().all(|s| s.is_finite() && s.abs() <= 1.0),
            "{lang}: samples outside [-1, 1]"
        );
        let peak = audio.samples.iter().fold(0.0f32, |a, s| a.max(s.abs()));
        let energy = rms(&audio.samples);
        assert!(peak > 0.05, "{lang}: silence (peak {peak})");
        assert!(energy > 0.005, "{lang}: near-silence (rms {energy})");
        assert!(
            (1.0..20.0).contains(&dur),
            "{lang}: implausible duration {dur:.2}s for {} chars",
            text.chars().count()
        );
        eprintln!(
            "{lang}: {} samples, {dur:.2}s audio, {elapsed:.2}s wall, RTF {:.3}, peak {peak:.3}, rms {energy:.4}",
            audio.samples.len(),
            elapsed / dur
        );
    }
}

#[test]
#[ignore = "needs ORT_DYLIB_PATH and ~398 MB of weights; set EMBROIDER_E2E=1"]
fn supertonic_e2e_streaming_matches_one_shot() {
    if env("EMBROIDER_E2E").as_deref() != Some("1") {
        eprintln!("supertonic e2e skipped: set EMBROIDER_E2E=1 and pass `-- --ignored`");
        return;
    }
    let device = if env("EMBROIDER_E2E_CUDA").as_deref() == Some("1") {
        DeviceReq::Cuda
    } else {
        DeviceReq::Cpu
    };
    let tts = open(device);
    let voice = tts.voice("F1").expect("preset voice F1");
    // Two paragraphs, so the text chunks without a short limit.
    let text = "Der erste Satz steht hier.\n\nDer zweite folgt gleich darauf.";
    let opts = SynthOptions { seed: Some(2026), steps: 4, ..SynthOptions::default() };

    let one_shot = tts.synthesize(text, "de", &voice, &opts).expect("synthesize");
    let mut streamed: Vec<f32> = Vec::new();
    let mut chunks = 0usize;
    tts.synthesize_streaming(text, "de", &voice, &opts, &mut |audio| {
        chunks += 1;
        streamed.extend_from_slice(&audio.samples);
        true
    })
    .expect("synthesize_streaming");

    assert!(chunks >= 2, "expected the text to chunk, got {chunks}");
    assert_eq!(streamed.len(), one_shot.samples.len(), "streamed length differs");
    assert_eq!(streamed, one_shot.samples, "streamed samples differ from one-shot");

    // Cancellation: the callback's `false` stops after the first chunk.
    let mut delivered = 0usize;
    tts.synthesize_streaming(text, "de", &voice, &opts, &mut |_| {
        delivered += 1;
        false
    })
    .expect("synthesize_streaming with cancel");
    assert_eq!(delivered, 1, "a cancelled stream must not deliver more chunks");
}

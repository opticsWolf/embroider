//! Supertonic 3 text-to-speech: a four-graph ONNX runner.
//!
//! The pipeline is a duration predictor → text encoder → an 8-step flow
//! (vector estimator) → vocoder, all batch-1, all CPU-friendly. Raw text
//! goes in: there is no phonemizer, so German and English both work from
//! the same code path. [`preprocess_text`] normalises the text and wraps it
//! in the model's `<lang>…</lang>` tag; [`chunk_text`] cuts it into
//! model-sized pieces before anything touches a session.
//!
//! ```no_run
//! use embroider::{DeviceReq, Supertonic, SynthOptions, SUPERTONIC3_VOICES};
//! # fn demo() -> anyhow::Result<()> {
//! let tts = Supertonic::open(DeviceReq::Cpu, None)?;      // cached, pinned
//! let voice = tts.voice(SUPERTONIC3_VOICES[0])?;          // "M1"
//! let audio = tts.synthesize("Guten Morgen.", "de", &voice, &SynthOptions::default())?;
//! assert_eq!(audio.sample_rate, 44_100);
//! # Ok(()) }
//! ```
//!
//! ## Provenance and licences
//!
//! The text preparation, chunking and latent arithmetic are ported from the
//! MIT-licensed Supertonic reference port
//! ([`supertone-oss-archive/supertonic`](https://github.com/supertone-oss-archive/supertonic),
//! `rust/src/helper.rs`). The weights are **OpenRAIL-M**, not MIT: they may
//! not be used to impersonate a person without consent, and generated audio
//! must be disclosed as machine-generated. `embroider` never writes audio
//! files and never plays them — the caller owns that (and the disclosure).
//!
//! ## Why four sessions behind one mutex
//!
//! `ort::Session::run` needs `&mut self`, and the four graphs are always
//! driven in sequence for one chunk, so they share a single guard: one
//! synthesis at a time per [`Supertonic`], [`Supertonic`] itself is
//! `Send + Sync` (share it in an `Arc`).

mod style;
mod text;

pub use style::VoiceStyle;
pub use text::{chunk_text, preprocess_text};

use crate::error::{oe, Result};
use crate::policy::{resolve_provider_names, DeviceReq, SessionPolicy};
use crate::providers::apply_providers_with_arena;
use anyhow::{anyhow, bail, Context};
use ndarray::{Array1, Array2, Array3, Ix3};
use ort::session::Session;
use ort::value::Tensor;
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Primary weight source: a byte-identical mirror of the upstream repo,
/// served from the project's own namespace.
///
/// Upstream (`Supertone/supertonic-3`) was archived in September 2026 and
/// may disappear; [`SUPERTONIC3_FALLBACK_MODEL`] keeps that repo's last
/// good snapshot. Both carry the same `onnx/` and `voice_styles/` files —
/// verified by size and SHA-256 of every file — so `open()` can move
/// between them without changing a byte of audio.
pub const SUPERTONIC3_MODEL: &str = "opticsWolf/supertonic-3";
/// Pinned revision of [`SUPERTONIC3_MODEL`] — the commit `main` pointed at
/// when the mirror was verified (2026-12-04; 16 model/voice files, all
/// SHA-256-equal to upstream, 398 MB of weights).
pub const SUPERTONIC3_REVISION: &str = "32072b12460a2d6f85fbca4e0ca548668c0b4862";
/// Fallback source, used only when the mirror cannot be fetched: upstream's
/// own snapshot, same file layout and same bytes.
pub const SUPERTONIC3_FALLBACK_MODEL: &str = "Supertone/supertonic-3";
/// Pinned revision of [`SUPERTONIC3_FALLBACK_MODEL`].
pub const SUPERTONIC3_FALLBACK_REVISION: &str = "3cadd1ee6394adea1bd021217a0e650ede09a323";

/// Preset speakers shipped as `voice_styles/<name>.json`.
pub const SUPERTONIC3_VOICES: &[&str] = &[
    "M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5",
];

/// Language codes the model speaks, plus `na` (no language tag bias).
pub const SUPERTONIC3_LANGS: &[&str] = &[
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu",
    "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na",
];

/// The model's chunk ceiling for everything but Korean and Japanese, whose
/// scripts hit the duration predictor's limit sooner.
pub const SUPERTONIC3_MAX_CHARS: usize = 300;
const SUPERTONIC3_MAX_CHARS_CJK: usize = 120;

const ONNX_DIR: &str = "onnx";
const VOICE_DIR: &str = "voice_styles";

/// The four graphs, in the order the pipeline drives them.
const ONNX_FILES: &[&str] = &[
    "onnx/tts.json",
    "onnx/unicode_indexer.json",
    "onnx/duration_predictor.onnx",
    "onnx/text_encoder.onnx",
    "onnx/vector_estimator.onnx",
    "onnx/vocoder.onnx",
];

/// One synthesized clip: mono, `[-1, 1]`, at [`Audio::sample_rate`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl Audio {
    /// Length in seconds (`0.0` for an empty clip).
    pub fn duration_secs(&self) -> f32 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.samples.len() as f32 / self.sample_rate as f32
        }
    }
}

/// Synthesis knobs. [`Default`] is the vendor-recommended setting.
#[derive(Clone, Debug)]
pub struct SynthOptions {
    /// Flow-matching steps. Valid 2..=16; 5..=12 is the usable band, and
    /// more steps cost linearly for a small quality gain.
    pub steps: usize,
    /// Speech rate. Valid 0.7..=2.0 (duration is divided by this).
    pub speed: f32,
    /// Silence inserted *between* chunks, in seconds.
    pub silence_secs: f32,
    /// Seed for the latent noise. `None` draws a fresh entropy seed, so two
    /// calls differ; `Some` makes the same call reproducible on the same
    /// build, platform and runtime.
    pub seed: Option<u64>,
}

impl Default for SynthOptions {
    fn default() -> Self {
        Self { steps: 8, speed: 1.05, silence_secs: 0.3, seed: None }
    }
}

impl SynthOptions {
    fn validate(&self) -> Result<()> {
        if !(2..=16).contains(&self.steps) {
            bail!("steps must be within 2..=16 (5..=12 recommended), got {}", self.steps);
        }
        if !(0.7..=2.0).contains(&self.speed) {
            bail!("speed must be within 0.7..=2.0, got {}", self.speed);
        }
        if !self.silence_secs.is_finite() || self.silence_secs < 0.0 {
            bail!("silence_secs must be a finite, non-negative number, got {}", self.silence_secs);
        }
        Ok(())
    }
}

/// The model's own config (`onnx/tts.json`), reduced to what inference needs.
#[derive(Debug, Clone, Deserialize)]
struct Config {
    ae: AeConfig,
    ttl: TtlConfig,
}

#[derive(Debug, Clone, Deserialize)]
struct AeConfig {
    sample_rate: u32,
    base_chunk_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct TtlConfig {
    chunk_compress_factor: usize,
    latent_dim: usize,
}

struct Sessions {
    duration: Session,
    text_encoder: Session,
    vector_estimator: Session,
    vocoder: Session,
}

#[derive(Debug, Clone)]
enum Source {
    /// Files are resolved (and downloaded on first use) through the HF cache.
    Hub { repo: String, revision: Option<String> },
    /// Files laid out like the HF repo root on disk.
    Dir(PathBuf),
}

/// The Supertonic 3 runner. Construct once, share it (`Send + Sync`), and
/// synthesize chunk by chunk for playback.
pub struct Supertonic {
    sessions: Mutex<Sessions>,
    cfg: Config,
    indexer: Vec<i64>,
    source: Source,
    /// Preset voices are ~290 KB of JSON each; keep what has been loaded.
    voices: Mutex<HashMap<String, VoiceStyle>>,
}

impl Supertonic {
    /// Download (cached in the HF hub cache) and open the pinned snapshot.
    ///
    /// Tries [`SUPERTONIC3_MODEL`], then [`SUPERTONIC3_FALLBACK_MODEL`]; a
    /// warning names the repo actually used when the fallback fires. Both are
    /// pinned and byte-identical, so the audio does not depend on which one
    /// served. `revision` overrides the pin for the primary repo — a caller
    /// that pins a revision owns the source, so no fallback is attempted.
    /// Weights are ~398 MB; the download happens once.
    pub fn open(device: DeviceReq, revision: Option<&str>) -> Result<Self> {
        let sources: Vec<(&str, &str)> = match revision {
            Some(rev) => vec![(SUPERTONIC3_MODEL, rev)],
            None => vec![
                (SUPERTONIC3_MODEL, SUPERTONIC3_REVISION),
                (SUPERTONIC3_FALLBACK_MODEL, SUPERTONIC3_FALLBACK_REVISION),
            ],
        };
        let mut failures: Vec<String> = Vec::new();
        for (i, (repo, rev)) in sources.iter().enumerate() {
            match Self::fetch_snapshot(repo, rev, device) {
                Ok(tts) => return Ok(tts),
                Err(e) => {
                    failures.push(format!("{repo}@{rev}: {e:#}"));
                    if let Some((next, _)) = sources.get(i + 1) {
                        eprintln!(
                            "embroider: Supertonic weights unavailable from {repo} ({e:#}); \
                             falling back to {next}"
                        );
                    }
                }
            }
        }
        Err(anyhow!(
            "could not fetch the Supertonic 3 weights:\n  {}",
            failures.join("\n  ")
        ))
    }

    /// Fetch every model file from one repo/revision, then open the sessions.
    fn fetch_snapshot(repo: &str, revision: &str, device: DeviceReq) -> Result<Self> {
        let mut onnx_dir: Option<PathBuf> = None;
        for file in ONNX_FILES {
            let path = crate::acquire::fetch_repo_file(repo, file, Some(revision), None)?;
            if file.ends_with("tts.json") {
                onnx_dir = path.parent().map(Path::to_path_buf);
            }
        }
        let onnx_dir =
            onnx_dir.ok_or_else(|| anyhow!("{repo} did not resolve to a snapshot directory"))?;
        Self::load(
            onnx_dir,
            Source::Hub { repo: repo.to_string(), revision: Some(revision.to_string()) },
            device,
        )
    }

    /// Open a local copy laid out like the HF repo (offline, tests):
    /// `<dir>/onnx/*` and `<dir>/voice_styles/*.json`.
    pub fn open_dir(dir: &Path, device: DeviceReq) -> Result<Self> {
        for file in ONNX_FILES {
            let path = dir.join(file);
            if !path.is_file() {
                return Err(anyhow!(
                    "Supertonic model file not found: {} (expected the HF repo layout: \
                     onnx/{{tts.json,unicode_indexer.json,*.onnx}} + voice_styles/)",
                    path.display()
                ));
            }
        }
        Self::load(dir.join(ONNX_DIR), Source::Dir(dir.to_path_buf()), device)
    }

    fn load(onnx_dir: PathBuf, source: Source, device: DeviceReq) -> Result<Self> {
        let cfg_text = std::fs::read_to_string(onnx_dir.join("tts.json"))
            .context("reading onnx/tts.json")?;
        let cfg: Config = serde_json::from_str(&cfg_text).context("parsing onnx/tts.json")?;
        let indexer_text = std::fs::read_to_string(onnx_dir.join("unicode_indexer.json"))
            .context("reading onnx/unicode_indexer.json")?;
        let indexer: Vec<i64> =
            serde_json::from_str(&indexer_text).context("parsing onnx/unicode_indexer.json")?;

        let policy = SessionPolicy::tts();
        let sessions = Sessions {
            duration: open_session(&onnx_dir.join("duration_predictor.onnx"), device, &policy)?,
            text_encoder: open_session(&onnx_dir.join("text_encoder.onnx"), device, &policy)?,
            vector_estimator: open_session(
                &onnx_dir.join("vector_estimator.onnx"),
                device,
                &policy,
            )?,
            vocoder: open_session(&onnx_dir.join("vocoder.onnx"), device, &policy)?,
        };
        Ok(Self {
            sessions: Mutex::new(sessions),
            cfg,
            indexer,
            source,
            voices: Mutex::new(HashMap::new()),
        })
    }

    /// Output sample rate (44100 for the shipped weights, read from
    /// `onnx/tts.json` — never hardcoded).
    pub fn sample_rate(&self) -> u32 {
        self.cfg.ae.sample_rate
    }

    /// Preset voice by name (`M1`..`M5`, `F1`..`F5`), fetched and parsed on
    /// first use and cached afterwards.
    pub fn voice(&self, name: &str) -> Result<VoiceStyle> {
        if !SUPERTONIC3_VOICES.contains(&name) {
            return Err(anyhow!(
                "unknown voice '{name}' — Supertonic 3 ships {SUPERTONIC3_VOICES:?}"
            ));
        }
        if let Some(cached) = self
            .voices
            .lock()
            .map_err(|_| anyhow!("voice cache lock poisoned"))?
            .get(name)
        {
            return Ok(cached.clone());
        }
        let style = match &self.source {
            Source::Dir(root) => {
                let path = root.join(VOICE_DIR).join(format!("{name}.json"));
                if !path.is_file() {
                    return Err(anyhow!("voice style not found: {}", path.display()));
                }
                VoiceStyle::from_json_file(&path)?
            }
            Source::Hub { repo, revision } => {
                let path = crate::acquire::fetch_repo_file(
                    repo,
                    &format!("{VOICE_DIR}/{name}.json"),
                    revision.as_deref(),
                    None,
                )?;
                VoiceStyle::from_json_file(&path)?
            }
        };
        self.voices
            .lock()
            .map_err(|_| anyhow!("voice cache lock poisoned"))?
            .insert(name.to_string(), style.clone());
        Ok(style)
    }

    /// Whole text → one clip, chunks joined with [`SynthOptions::silence_secs`].
    ///
    /// Empty (or whitespace-only) text yields an empty clip at
    /// [`Supertonic::sample_rate`]; an unknown language is an error listing
    /// the valid codes.
    pub fn synthesize(
        &self,
        text: &str,
        lang: &str,
        voice: &VoiceStyle,
        opts: &SynthOptions,
    ) -> Result<Audio> {
        let empty = Audio { samples: Vec::new(), sample_rate: self.sample_rate() };
        opts.validate()?;
        text::validate_lang(lang)?;
        let chunks = chunk_text(text, max_chunk_chars(lang));
        if chunks.is_empty() {
            return Ok(empty);
        }

        let mut rng = seeded_rng(opts);
        let silence = silence_samples(opts.silence_secs, self.sample_rate());
        let mut samples: Vec<f32> = Vec::new();
        for (i, chunk) in chunks.iter().enumerate() {
            let audio = self.synthesize_chunk(chunk, lang, voice, opts, &mut rng)?;
            if i > 0 {
                samples.extend(std::iter::repeat_n(0.0, silence));
            }
            samples.extend_from_slice(&audio.samples);
        }
        Ok(Audio { samples, sample_rate: self.sample_rate() })
    }

    /// Chunk-by-chunk synthesis for playback: the callback gets each clip as
    /// soon as it is ready and returns `false` to stop (the call then
    /// returns `Ok(())`). Concatenating the delivered clips, silence
    /// included, produces exactly what [`Supertonic::synthesize`] returns.
    pub fn synthesize_streaming(
        &self,
        text: &str,
        lang: &str,
        voice: &VoiceStyle,
        opts: &SynthOptions,
        on_chunk: &mut dyn FnMut(Audio) -> bool,
    ) -> Result<()> {
        opts.validate()?;
        text::validate_lang(lang)?;
        let chunks = chunk_text(text, max_chunk_chars(lang));
        if chunks.is_empty() {
            return Ok(());
        }

        let mut rng = seeded_rng(opts);
        let silence = silence_samples(opts.silence_secs, self.sample_rate());
        for (i, chunk) in chunks.iter().enumerate() {
            let mut audio = self.synthesize_chunk(chunk, lang, voice, opts, &mut rng)?;
            if i > 0 && silence > 0 {
                let mut padded = Vec::with_capacity(silence + audio.samples.len());
                padded.extend(std::iter::repeat_n(0.0, silence));
                padded.extend_from_slice(&audio.samples);
                audio.samples = padded;
            }
            if !on_chunk(audio) {
                break;
            }
        }
        Ok(())
    }

    /// One chunk: text encoder + duration predictor, then `steps` vector
    /// estimator passes and the vocoder.
    fn synthesize_chunk(
        &self,
        chunk: &str,
        lang: &str,
        voice: &VoiceStyle,
        opts: &SynthOptions,
        rng: &mut StdRng,
    ) -> Result<Audio> {
        let prepared = preprocess_text(chunk, lang)?;
        let ids = text::text_ids(&prepared, &self.indexer);
        let frames = ids.len();
        if frames == 0 {
            return Ok(Audio { samples: Vec::new(), sample_rate: self.sample_rate() });
        }
        let text_ids = Array2::from_shape_vec((1, frames), ids)
            .map_err(|e| anyhow!("text_ids shape: {e}"))?;
        let text_mask = Array3::<f32>::from_elem((1, 1, frames), 1.0);

        let mut sessions = self.sessions.lock().map_err(|_| anyhow!("session lock poisoned"))?;

        let duration = {
            let outputs = oe(sessions.duration.run(ort::inputs! {
                "text_ids" => Tensor::from_array(text_ids.clone())?,
                "style_dp" => Tensor::from_array(voice.dp.clone())?,
                "text_mask" => Tensor::from_array(text_mask.clone())?,
            }))?;
            let view = oe(outputs["duration"].try_extract_array::<f32>())?;
            view.iter().next().copied().unwrap_or(0.0) / opts.speed
        };
        if !duration.is_finite() || duration <= 0.0 {
            bail!(
                "duration predictor returned {duration} s for a {frames}-character chunk \
                 (chunk: {chunk:?})"
            );
        }

        let text_emb: Array3<f32> = {
            let outputs = oe(sessions.text_encoder.run(ort::inputs! {
                "text_ids" => Tensor::from_array(text_ids)?,
                "style_ttl" => Tensor::from_array(voice.ttl.clone())?,
                "text_mask" => Tensor::from_array(text_mask.clone())?,
            }))?;
            oe(outputs["text_emb"].try_extract_array::<f32>())?
                .to_owned()
                .into_dimensionality::<Ix3>()
                .map_err(|e| anyhow!("text_emb is not [1, d, t]: {e}"))?
        };

        let (mut latent, latent_mask) = text::sample_noisy_latent(
            &[duration],
            self.cfg.ae.sample_rate,
            self.cfg.ae.base_chunk_size,
            self.cfg.ttl.chunk_compress_factor,
            self.cfg.ttl.latent_dim,
            rng,
        );

        let total_step = Array1::from_elem(1, opts.steps as f32);
        for step in 0..opts.steps {
            let current_step = Array1::from_elem(1, step as f32);
            let outputs = oe(sessions.vector_estimator.run(ort::inputs! {
                "noisy_latent" => Tensor::from_array(latent)?,
                "text_emb" => Tensor::from_array(text_emb.clone())?,
                "style_ttl" => Tensor::from_array(voice.ttl.clone())?,
                "latent_mask" => Tensor::from_array(latent_mask.clone())?,
                "text_mask" => Tensor::from_array(text_mask.clone())?,
                "current_step" => Tensor::from_array(current_step)?,
                "total_step" => Tensor::from_array(total_step.clone())?,
            }))?;
            latent = oe(outputs["denoised_latent"].try_extract_array::<f32>())?
                .to_owned()
                .into_dimensionality::<Ix3>()
                .map_err(|e| anyhow!("denoised_latent is not [1, d, t]: {e}"))?;
        }

        let wav = {
            let outputs = oe(sessions.vocoder.run(ort::inputs! {
                "latent" => Tensor::from_array(latent)?,
            }))?;
            oe(outputs["wav_tts"].try_extract_array::<f32>())?.iter().copied().collect::<Vec<f32>>()
        };

        // The vocoder emits whole latent frames; trim to the predicted
        // duration so chunk boundaries stay where the chunker put them.
        let wanted = (duration * self.cfg.ae.sample_rate as f32) as usize;
        let mut samples = wav;
        samples.truncate(wanted.min(samples.len()));
        Ok(Audio { samples, sample_rate: self.sample_rate() })
    }
}

fn max_chunk_chars(lang: &str) -> usize {
    if matches!(lang, "ko" | "ja") {
        SUPERTONIC3_MAX_CHARS_CJK
    } else {
        SUPERTONIC3_MAX_CHARS
    }
}

fn seeded_rng(opts: &SynthOptions) -> StdRng {
    StdRng::seed_from_u64(opts.seed.unwrap_or_else(rand::random))
}

fn silence_samples(secs: f32, sample_rate: u32) -> usize {
    (secs.max(0.0) * sample_rate as f32) as usize
}

fn open_session(path: &Path, device: DeviceReq, policy: &SessionPolicy) -> Result<Session> {
    let (providers, _used_cuda) = resolve_provider_names(device);
    let mut builder = oe(Session::builder())?;
    builder = policy.apply(builder)?;
    // CPU arena stays on: synth is hundreds of small runs over the same
    // shapes, the allocation pattern the arena was built for.
    builder = apply_providers_with_arena(builder, &providers, true);
    oe(builder.commit_from_file(path)).map_err(|e| anyhow!("loading {}: {e:#}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_options_are_the_vendor_recommendation() {
        let o = SynthOptions::default();
        assert_eq!(o.steps, 8);
        assert!((o.speed - 1.05).abs() < f32::EPSILON);
        assert!((o.silence_secs - 0.3).abs() < f32::EPSILON);
        assert_eq!(o.seed, None);
        o.validate().expect("defaults are valid");
    }

    #[test]
    fn options_outside_the_trained_range_fail_loudly() {
        let bad = |o: SynthOptions| o.validate().unwrap_err().to_string();
        assert!(bad(SynthOptions { steps: 1, ..Default::default() })
            .contains("steps must be within 2..=16"));
        assert!(bad(SynthOptions { steps: 17, ..Default::default() })
            .contains("steps must be within 2..=16"));
        assert!(bad(SynthOptions { speed: 0.5, ..Default::default() })
            .contains("speed must be within 0.7..=2.0"));
        assert!(bad(SynthOptions { speed: 3.0, ..Default::default() })
            .contains("speed must be within 0.7..=2.0"));
        assert!(bad(SynthOptions { silence_secs: -1.0, ..Default::default() })
            .contains("silence_secs must be a finite"));
    }

    #[test]
    fn languages_cover_the_documented_set() {
        assert_eq!(SUPERTONIC3_LANGS.len(), 32);
        for code in ["de", "en", "ko", "ja", "na"] {
            assert!(SUPERTONIC3_LANGS.contains(&code), "{code}");
        }
        assert_eq!(SUPERTONIC3_VOICES.len(), 10);
    }

    #[test]
    fn cjk_uses_the_shorter_chunk_limit() {
        assert_eq!(max_chunk_chars("de"), SUPERTONIC3_MAX_CHARS);
        assert_eq!(max_chunk_chars("ko"), SUPERTONIC3_MAX_CHARS_CJK);
        assert_eq!(max_chunk_chars("ja"), SUPERTONIC3_MAX_CHARS_CJK);
    }

    #[test]
    fn audio_duration_follows_the_sample_rate() {
        let a = Audio { samples: vec![0.0; 44_100], sample_rate: 44_100 };
        assert!((a.duration_secs() - 1.0).abs() < 1e-6);
        assert_eq!(Audio::default().duration_secs(), 0.0);
    }

    #[test]
    fn open_dir_rejects_an_incomplete_tree() {
        let e = Supertonic::open_dir(Path::new("/nonexistent/supertonic-3"), DeviceReq::Cpu)
            .err()
            .expect("open_dir must fail")
            .to_string();
        assert!(e.contains("Supertonic model file not found"), "{e}");
        assert!(e.contains("onnx/tts.json"), "{e}");
    }

    #[test]
    fn weight_sources_are_pinned_pairs() {
        for repo in [SUPERTONIC3_MODEL, SUPERTONIC3_FALLBACK_MODEL] {
            let (owner, name) = repo.split_once('/').expect("owner/name");
            assert!(!owner.is_empty() && name == "supertonic-3", "{repo}");
        }
        for rev in [SUPERTONIC3_REVISION, SUPERTONIC3_FALLBACK_REVISION] {
            assert_eq!(rev.len(), 40, "{rev}");
            assert!(rev.chars().all(|c| c.is_ascii_hexdigit()), "{rev}");
        }
        assert_ne!(SUPERTONIC3_MODEL, SUPERTONIC3_FALLBACK_MODEL);
    }

    #[test]
    fn runner_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Supertonic>();
        assert_send_sync::<Audio>();
        assert_send_sync::<SynthOptions>();
        assert_send_sync::<VoiceStyle>();
    }
}

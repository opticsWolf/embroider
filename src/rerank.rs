//! The cross-encoder rerank contract.
//!
//! Pair encoding → single logit. Verified artifacts (plan
//! `docs/rerank-typed-decision-plan.md` §A0, ORT 1.29-safe opset 14,
//! torch↔ONNX parity 2.9e-6 MiniLM-L-6 / 7.6e-6 mMARCO on the A0 set):
//!
//! - `cross-encoder/ms-marco-MiniLM-L-6-v2` (English, 22.7M, WordPiece,
//!   3-input graph incl. token_type_ids)
//! - `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (multilingual, 118M,
//!   SentencePiece-Unigram, 2-input graph — no token_type_ids)
//!
//! Session building reuses the shared [`crate::jina::build_session`]
//! contract discovery (feed token_type_ids only when the graph declares
//! it; read the `logits` output). Pair tokenization is the reranker half:
//! truncate-doc-side-first (`OnlySecond`) over `[query, doc]` pairs with
//! per-batch longest padding.

use crate::acquire::{
    artifact_for_task, fetch_tokenizer_file, hf_client, lookup_task, parse_owner_name, resolve_task,
    warn_if_unmeasured_task,
};
use crate::error::{oe, Result};
use crate::jina::{build_session, count_tokens_in, load_tokenizer};
use crate::policy::{resolve_provider_names, DeviceReq, Precision, SessionPolicy};
use anyhow::anyhow;
use ndarray::Array2;
use ort::session::Session;
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use tokenizers::{PaddingParams, PaddingStrategy, TruncationParams, TruncationStrategy};

/// Default pair cap: the cross-encoder standard. Both spike models are
/// 512-position; `open()` defaults to the registered ceiling, explicit
/// files default here.
pub const RERANK_DEFAULT_MAX: usize = 512;
/// Absolute cap for explicit files (largest ceiling on the roadmap —
/// Qwen3-seq-cls at 32K). Explicit files are caller-asserted; without a
/// registry entry there is no per-model ceiling to validate against.
pub const RERANK_ABSOLUTE_MAX: usize = 32768;

/// Validate an optional pair cap against one task model's positional
/// ceiling before any I/O: None selects the model's full context.
/// Returns the effective limit.
pub(crate) fn check_pair_limit_for(
    max_length: Option<usize>,
    ceiling: usize,
) -> Result<usize> {
    match max_length {
        None => Ok(ceiling),
        Some(n) if (1..=ceiling).contains(&n) => Ok(n),
        Some(n) => Err(anyhow!(
            "max_length must be within 1..={ceiling} (model position ceiling), got {n}"
        )),
    }
}

/// Load a pair tokenizer: truncate-doc-side-first (`OnlySecond` — the
/// query is never cut to fit the document) with per-batch longest padding
/// (`score_many` pads each batch to its own longest pair, never to the
/// cap). Pairs that still overflow after doc truncation (query alone
/// exceeds the cap) fail loudly at score time, not here.
pub(crate) fn load_pair_tokenizer(
    tok_path: &Path,
    max_length: usize,
) -> Result<tokenizers::Tokenizer> {
    let mut tokenizer = load_tokenizer(tok_path, None)?;
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length,
            strategy: TruncationStrategy::OnlySecond,
            ..Default::default()
        }))
        .map_err(|e| anyhow!("pair truncation setup failed: {e}"))?;
    // Infallible (no validation to fail) — unlike with_truncation above.
    tokenizer.with_padding(Some(PaddingParams {
        strategy: PaddingStrategy::BatchLongest,
        ..Default::default()
    }));
    Ok(tokenizer)
}

pub struct Reranker {
    session: RwLock<Session>,
    tokenizer: tokenizers::Tokenizer,
    /// Truncation-free handle: true token counts and raw id streams for
    /// chunking. The scoring handle above always truncates, so measuring
    /// through it would cap long documents at the pair limit.
    plain: tokenizers::Tokenizer,
    max_len: usize,
    model_id: String,
    used_cuda: bool,
    precision: Precision,
    feed_token_type_ids: bool,
    output_name: String,
}

/// Sliding-window spans over a `doc_len`-token id stream: `budget`-token
/// windows stepping by `stride`, with the tail always covered (the last
/// window ends exactly at `doc_len`, overlapping its predecessor when the
/// length isn't a multiple of the stride). Pure function — the
/// chunk-planning half of [`Reranker::score_long`], unit-tested without
/// weights.
pub(crate) fn plan_windows(
    doc_len: usize,
    budget: usize,
    stride: usize,
) -> Vec<(usize, usize)> {
    // Contract (enforced by `score_long` before calling): 1 <= stride <=
    // budget. A zero stride would loop forever; larger-than-budget
    // strides leave unscored gaps.
    debug_assert!(stride >= 1 && stride <= budget);
    if doc_len == 0 {
        return vec![(0, 0)];
    }
    if doc_len <= budget {
        return vec![(0, doc_len)];
    }
    let mut out = Vec::new();
    let mut start = 0;
    while start + budget < doc_len {
        out.push((start, start + budget));
        start += stride;
    }
    // Tail coverage: no text past the last full window goes unscored.
    let tail = doc_len - budget;
    if out.last().map(|&(s, _)| s) != Some(tail) {
        out.push((tail, doc_len));
    }
    out
}

impl Reranker {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        model_id: &str,
        revision: Option<&str>,
        cache_dir: Option<PathBuf>,
        device: DeviceReq,
        max_length: Option<usize>,
        precision: Precision,
        cpu_arena: bool,
    ) -> Result<Self> {
        // Per-model contract: registered ids validate against their own
        // ceiling; unknown ids fall back to the cross-encoder standard.
        let ceiling =
            resolve_task(model_id).map(|s| s.max_tokens).unwrap_or(RERANK_DEFAULT_MAX);
        let max_length = check_pair_limit_for(max_length, ceiling)?;

        parse_owner_name(&artifact_for_task(model_id, Precision::Fp32).repo)?;

        // Same device→precision ordering as JinaV5: precision follows the
        // device the session will actually land on.
        let (_, used_cuda) = resolve_provider_names(device)?;
        let precision = precision.resolve(used_cuda);
        if precision == Precision::Fp16 && !used_cuda
            && crate::acquire::task_artifact_precision(model_id, precision) == Precision::Fp16
        {
            eprintln!(
                "embroider: FP16 weights on CPU — this runs >40x slower than FP32-CPU \
                 (emulated half-precision kernels). Explicit request honoured; pass \
                 precision='fp32' (or 'auto') for CPU sessions."
            );
        }
        // Precision selects the acquisition artifact from the task registry.
        // Unknown ids take the legacy path (id = fp32 repo, default file).
        let artifact = artifact_for_task(model_id, precision);
        if let Some(spec) = resolve_task(model_id) {
            let missing = match precision {
                Precision::Fp16 => spec.fp16.is_none(),
                Precision::Int8 => spec.int8.is_none(),
                Precision::Q8 => spec.q8.is_none(),
                _ => false,
            };
            if missing {
                eprintln!(
                    "embroider: '{model_id}' ships no {} weights — precision '{}' falls back to the fp32 artifact",
                    precision.as_str(),
                    precision.as_str()
                );
            }
            warn_if_unmeasured_task(&spec, model_id, precision);
        }
        let precision = crate::acquire::task_artifact_precision(model_id, precision);

        // ---- model acquisition (per-artifact file layout) ----
        // No sidecar probe: both spike artifacts are A0-verified
        // single-file exports (ORT loads them standalone); a future
        // external-data export fails loudly at session load instead.
        // Caller revision wins; otherwise the tier pin.
        let (owner, name) = parse_owner_name(&artifact.repo)?;
        let client = hf_client(cache_dir.clone())?;
        let repo = client.model(owner, name);
        let rev = revision.map(str::to_string).or(artifact.revision.clone());
        let onnx_path = repo
            .download_file()
            .filename(artifact.file.clone())
            .maybe_revision(rev.clone())
            .send()
            .map_err(|e| anyhow!("{} missing for '{}': {e}", artifact.file, artifact.repo))?;
        // ---- pair tokenizer (truncation + batch padding configured) ----
        let tok_path = fetch_tokenizer_file(&artifact.repo, rev.as_deref(), cache_dir)?;
        let tokenizer = load_pair_tokenizer(&tok_path, max_length)?;
        let plain = load_tokenizer(&tok_path, None)?;

        let loaded =
            build_session(&onnx_path, device, &SessionPolicy::rerank_pair(), cpu_arena)?;

        Ok(Self {
            session: RwLock::new(loaded.session),
            tokenizer,
            plain,
            max_len: max_length,
            model_id: model_id.to_string(),
            used_cuda: loaded.used_cuda,
            precision,
            feed_token_type_ids: loaded.feed_token_type_ids,
            output_name: loaded.output_name,
        })
    }

    /// Load from explicit local files — no network access. An external-data
    /// sidecar must sit next to `onnx_path` (ORT resolves it relative to the
    /// model file). Missing files fail before any tokenizer or session work;
    /// precision reads `fp32` (the files are what they are).
    pub fn open_files(
        onnx_path: &Path,
        tokenizer_path: &Path,
        device: DeviceReq,
        max_length: Option<usize>,
        cpu_arena: bool,
    ) -> Result<Self> {
        let max_length = match max_length {
            None => RERANK_DEFAULT_MAX,
            Some(n) if (1..=RERANK_ABSOLUTE_MAX).contains(&n) => n,
            Some(n) => {
                return Err(anyhow!(
                    "max_length must be within 1..={RERANK_ABSOLUTE_MAX} for explicit files, got {n}"
                ))
            }
        };
        if !onnx_path.is_file() {
            return Err(anyhow!("onnx model not found: {}", onnx_path.display()));
        }
        if !tokenizer_path.is_file() {
            return Err(anyhow!(
                "tokenizer file not found: {}",
                tokenizer_path.display()
            ));
        }
        let tokenizer = load_pair_tokenizer(tokenizer_path, max_length)?;
        let plain = load_tokenizer(tokenizer_path, None)?;
        let loaded =
            build_session(onnx_path, device, &SessionPolicy::rerank_pair(), cpu_arena)?;
        Ok(Self {
            session: RwLock::new(loaded.session),
            tokenizer,
            plain,
            max_len: max_length,
            model_id: onnx_path.display().to_string(),
            used_cuda: loaded.used_cuda,
            precision: Precision::Fp32,
            feed_token_type_ids: loaded.feed_token_type_ids,
            output_name: loaded.output_name,
        })
    }

    /// Score one (query, document) pair: relevance logit, higher = more
    /// relevant. Thin wrapper over [`Reranker::score_many`].
    pub fn score_one(&self, query: &str, doc: &str) -> Result<f32> {
        Ok(self.score_many(&[(query, doc)])?[0])
    }

    /// Score pairs in one padded batch (per-batch longest padding — one
    /// session run per call). Order-preserving: output[i] scores pairs[i].
    pub fn score_many(&self, pairs: &[(&str, &str)]) -> Result<Vec<f32>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let inputs: Vec<(&str, &str)> =
            pairs.iter().map(|(q, d)| (*q, *d)).collect();
        let enc = self
            .tokenizer
            .encode_batch(inputs, true)
            .map_err(|e| anyhow!("pair tokenization failed: {e}"))?;
        // OnlySecond truncation caps the doc side; leftover overflow means
        // the query alone exceeds the cap — loud error, not silent garbage
        // (over-long ids would read past the positional embeddings).
        for (i, e) in enc.iter().enumerate() {
            if e.len() > self.max_len {
                return Err(anyhow!(
                    "pair {i} encodes to {} tokens, over the max_length={} cap \
                     (the query alone exceeds it — shorten the query or raise max_length)",
                    e.len(),
                    self.max_len
                ));
            }
            if e.len() == 0 {
                return Err(anyhow!("pair {i}: tokenizer returned zero tokens"));
            }
        }
        let n = enc.len();
        let t = enc.iter().map(|e| e.len()).max().unwrap_or(0);
        let mut ids = Vec::with_capacity(n * t);
        let mut mask = Vec::with_capacity(n * t);
        let mut type_ids = Vec::with_capacity(n * t);
        for e in &enc {
            ids.extend(e.get_ids().iter().map(|&x| x as i64));
            mask.extend(e.get_attention_mask().iter().map(|&x| x as i64));
            type_ids.extend(e.get_type_ids().iter().map(|&x| x as i64));
        }
        let ids =
            Array2::from_shape_vec((n, t), ids).map_err(|e| anyhow!("input shape: {e}"))?;
        let mask_arr =
            Array2::from_shape_vec((n, t), mask).map_err(|e| anyhow!("mask shape: {e}"))?;

        let logits = {
            let mut guard =
                self.session.write().map_err(|_| anyhow!("session lock poisoned"))?;
            let ids_t = oe(ort::value::TensorRef::from_array_view(&ids))?;
            let mask_t = oe(ort::value::TensorRef::from_array_view(&mask_arr))?;
            let outputs = if self.feed_token_type_ids {
                let tids = Array2::from_shape_vec((n, t), type_ids)
                    .map_err(|e| anyhow!("type-ids shape: {e}"))?;
                let tids_t = oe(ort::value::TensorRef::from_array_view(&tids))?;
                oe(guard.run(ort::inputs! {
                    "input_ids" => ids_t,
                    "attention_mask" => mask_t,
                    "token_type_ids" => tids_t
                }))?
            } else {
                oe(guard.run(ort::inputs! {
                    "input_ids" => ids_t,
                    "attention_mask" => mask_t
                }))?
            };
            oe(outputs[self.output_name.as_str()].try_extract_array::<f32>())?
                .to_owned()
                .into_dimensionality::<ndarray::Ix2>()
                .map_err(|e| anyhow!("expected [B,1] logits: {e}"))?
        };
        if logits.shape() != [n, 1] {
            return Err(anyhow!(
                "logits shape {:?} does not match {n} scored pairs",
                logits.shape()
            ));
        }
        Ok(logits.column(0).to_vec())
    }

    /// Token count without special tokens — the same helper JinaV5 uses
    /// (shared [`count_tokens_in`]), measured through the truncation-free
    /// handle so long documents report their true length. Pair overhead
    /// (the 3–4 template specials) is NOT included — size windows against
    /// `score_long`'s budget accounting, not this number alone.
    pub fn count_tokens(&self, text: &str) -> Result<usize> {
        count_tokens_in(&self.plain, text)
    }

    /// Score a document longer than the pair cap: slide a `window`-token
    /// pair budget over the document with `stride`-token steps, score each
    /// (query, chunk) pair through [`Reranker::score_many`], and return
    /// the best chunk score (MaxP aggregation — a document is relevant if
    /// any part of it answers the query).
    ///
    /// `window` caps the whole pair (query + template + chunk) and may not
    /// exceed [`Reranker::max_len`]; `stride` steps the window starts and
    /// must fit the document budget left after the query and template
    /// (larger strides leave unscored gaps, so they fail loudly instead).
    /// The query side is never truncated; a query that alone fills the
    /// window errors. Pass `None` for the session default (`max_len` room
    /// with 50%-overlap steps).
    pub fn score_long(
        &self,
        query: &str,
        doc: &str,
        window: Option<usize>,
        stride: Option<usize>,
    ) -> Result<f32> {
        let window = match window {
            None => self.max_len,
            Some(n) if (1..=self.max_len).contains(&n) => n,
            Some(n) => {
                return Err(anyhow!(
                    "window must be within 1..={} (the session pair cap), got {n}",
                    self.max_len
                ))
            }
        };
        if let Some(0) = stride {
            return Err(anyhow!("stride must be >= 1, got 0"));
        }
        // Measure through the truncation-free handle: template overhead is
        // exact per architecture (BERT 3 vs XLM-R 4 specials), derived by
        // diffing a pair encode against its bare query — never hardcoded.
        let q_ids = self
            .plain
            .encode(query, false)
            .map_err(|e| anyhow!("query tokenization failed: {e}"))?;
        let d_ids = self
            .plain
            .encode(doc, false)
            .map_err(|e| anyhow!("document tokenization failed: {e}"))?;
        let q_len = q_ids.get_ids().len();
        let d_len = d_ids.get_ids().len();
        let templated = self
            .plain
            .encode((query, ""), true)
            .map_err(|e| anyhow!("template probe failed: {e}"))?;
        let overhead = templated.get_ids().len().saturating_sub(q_len);
        let budget = window
            .checked_sub(q_len + overhead)
            .filter(|&b| b > 0)
            .ok_or_else(|| {
                anyhow!(
                    "query encodes to {q_len} tokens plus {overhead} template specials, \
                     filling the {window}-token window with no room for the document — \
                     shorten the query or raise window (max {})",
                    self.max_len
                )
            })?;
        // Default: 50% overlap.
        let stride = stride.unwrap_or(std::cmp::max(1, budget / 2));
        if stride > budget {
            return Err(anyhow!(
                "stride {stride} exceeds the {budget}-token document budget \
                 (window {window} minus query+template) and would leave unscored gaps — \
                 widen window or shrink stride"
            ));
        }
        let spans = plan_windows(d_len, budget, stride);
        // Decode–re-encode round-trips exactly for these tokenizers; each
        // chunk then flows through the standard pair seam (truncation +
        // batch padding), so over-long windows stay impossible by
        // construction and every chunk is scored identically to a direct
        // `score_one` on the same text.
        let doc_ids = d_ids.get_ids();
        let mut chunks: Vec<String> = Vec::with_capacity(spans.len());
        for (s, e) in &spans {
            chunks.push(
                self.plain
                    .decode(&doc_ids[*s..*e], true)
                    .map_err(|e| anyhow!("chunk decode failed: {e}"))?,
            );
        }
        let refs: Vec<(&str, &str)> =
            chunks.iter().map(|c| (query, c.as_str())).collect();
        let scores = self.score_many(&refs)?;
        scores
            .into_iter()
            .max_by(|a, b| a.total_cmp(b))
            .ok_or_else(|| anyhow!("score_long produced no chunk scores"))
    }

    /// Effective pair cap (truncation ceiling for scores).
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Model id — or the ONNX path when opened via `open_files`.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Whether the session actually runs on CUDA.
    pub fn used_cuda(&self) -> bool {
        self.used_cuda
    }

    /// Weight precision the session was opened with (`auto` already
    /// resolved against the landed device). Explicit files report `fp32`.
    pub fn precision(&self) -> Precision {
        self.precision
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_limit_defaults_to_ceiling() {
        use crate::acquire::RERANK_MINILM_MODEL;
        let spec = lookup_task(RERANK_MINILM_MODEL).unwrap();
        assert_eq!(check_pair_limit_for(None, spec.max_tokens).unwrap(), 512);
        assert_eq!(check_pair_limit_for(Some(128), spec.max_tokens).unwrap(), 128);
        assert!(check_pair_limit_for(Some(0), spec.max_tokens).is_err());
        assert!(check_pair_limit_for(Some(513), spec.max_tokens).is_err());
    }

    // ---- sliding-window planning (no weights needed) ------------------------

    #[test]
    fn plan_windows_single_short_doc() {
        assert_eq!(plan_windows(0, 400, 200), vec![(0, 0)]);
        assert_eq!(plan_windows(100, 400, 200), vec![(0, 100)]);
        assert_eq!(plan_windows(400, 400, 200), vec![(0, 400)]);
    }

    #[test]
    fn plan_windows_slides_with_tail_coverage() {
        // Overlapping stride with a ragged tail: the last window ends
        // exactly at the document end.
        assert_eq!(
            plan_windows(1000, 400, 350),
            vec![(0, 400), (350, 750), (600, 1000)]
        );
        // Exact multiple: no duplicate tail window.
        assert_eq!(plan_windows(800, 400, 400), vec![(0, 400), (400, 800)]);
        // Contiguous stride, ragged tail overlaps backward.
        assert_eq!(plan_windows(500, 400, 400), vec![(0, 400), (100, 500)]);
        // Full overlap still terminates with full coverage.
        assert_eq!(plan_windows(5, 3, 1), vec![(0, 3), (1, 4), (2, 5)]);
    }

    #[test]
    fn plan_windows_never_gaps_or_overruns() {
        for (len, budget, stride) in
            [(10, 3, 2), (99, 40, 17), (1000, 400, 350), (513, 512, 256)]
        {
            let w = plan_windows(len, budget, stride);
            assert_eq!(w.first().unwrap().0, 0);
            assert_eq!(w.last().unwrap().1, len);
            for (i, (s, e)) in w.iter().enumerate() {
                assert!(e - s <= budget, "window {i} over budget");
                if i > 0 {
                    assert!(w[i - 1].0 < *s, "window {i} does not advance");
                    assert!(w[i - 1].1 > *s, "window {i} leaves a gap");
                }
            }
        }
    }

    #[test]
    fn open_files_rejects_missing_model_before_anything() {
        let e = Reranker::open_files(
            Path::new("/nonexistent/model.onnx"),
            Path::new("/nonexistent/tokenizer.json"),
            DeviceReq::Cpu,
            None,
            false,
        )
        .err()
        .expect("open_files should fail")
        .to_string();
        assert!(e.contains("onnx model not found"), "{e}");
    }

    #[test]
    fn open_files_rejects_bad_pair_limit_before_io() {
        for bad in [Some(0usize), Some(RERANK_ABSOLUTE_MAX + 1)] {
            let e = Reranker::open_files(
                Path::new("/nonexistent/model.onnx"),
                Path::new("/nonexistent/tokenizer.json"),
                DeviceReq::Cpu,
                bad,
                false,
            )
            .err()
            .expect("open_files should fail")
            .to_string();
            assert!(e.contains("1..=32768"), "{bad:?}: {e}");
        }
    }

    #[test]
    fn open_rejects_out_of_range_limit_before_io() {
        use crate::acquire::RERANK_MMARCO_MODEL;
        let e = Reranker::open(
            RERANK_MMARCO_MODEL,
            None,
            None,
            DeviceReq::Cpu,
            Some(513),
            Precision::Auto,
            false,
        )
        .err()
        .expect("open should fail")
        .to_string();
        assert!(e.contains("1..=512"), "{e}");
    }

    #[test]
    fn open_rejects_unqualified_model_id_before_io() {
        let e = Reranker::open(
            "no-slash",
            None,
            None,
            DeviceReq::Cpu,
            None,
            Precision::Auto,
            false,
        )
        .err()
        .expect("open should fail")
        .to_string();
        assert!(e.contains("model_id must be 'owner/name'"), "{e}");
    }
}

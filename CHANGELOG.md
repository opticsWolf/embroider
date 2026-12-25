# Changelog

All notable changes to `embroider` are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com).

## [0.17.2] — 2026-12-25

### Fixed

- **An ONNX Runtime that is too old or missing is now a clear error, not a
  panic.** Every open checks the library first, before any download, and
  returns an error that names the file, its version, the oldest version
  that works (1.27) and what to do. Before, the CUDA probe hid the panic
  and the open failed with "`OrtGetApiBase` must be present in ONNX Runtime
  dylib": after a failed load, `ort` 2.0.0-rc.13 goes on to use a handle it
  never wrote. The library is now checked before `ort` sees it. The usual
  cause is Windows' own `System32\onnxruntime.dll`
  (1.17.1), found when nothing else is. Which library is chosen has not
  changed: `ORT_DYLIB_PATH`, then the pip install, then the system's.
- A failed load is no longer remembered: `configure_runtime` can point the
  same process at a working library afterwards.

### Added

- `runtime_info()` / `runtime_report()` have `ort_problem`: that same
  message, or `null` when the library can be used.

## [0.17.1] — 2026-12-19

### Fixed

- **`tokenizers` no longer builds a native archive (`esaxx-rs/cpp`), fixing
  a Windows MSVC CRT mismatch for downstream builds.** `tokenizers` is now
  declared with `default-features = false` and only `onig` +
  `progressbar`. Dropping the default `esaxx_fast` feature drops
  `esaxx-rs/cpp`, whose `build.rs` compiled a C++ archive with `/MT`;
  downstream Windows builds pulling `embroider` from crates.io failed with
  `LNK2038` (runtime-library mismatch) — okfgraph hit this. With
  `esaxx_fast` off, `esaxx-rs` stays in the tree without its `cc`
  dependency and its build script does nothing, using the pure-Rust
  `suffix_rs` path instead — that path is only used for Unigram *training*,
  which embroider never runs (it loads and runs existing tokenizers), so
  embedding inference is unaffected. `onig` stays because `tokenizers`
  refuses to compile without `onig` or `fancy-regex`; `progressbar` keeps
  the upstream default UI. No API, vector or model changes; `Cargo.lock`
  loses `esaxx-rs`'s `cc` edge.

## [0.17.0] — 2026-12-04

Supertonic 3 text-to-speech arrives as a first-class registry kind,
`tts` — the same `embroider.open`, the same Python factory, the same HTTP
host. Vectors are untouched: embeddings, rerank and decisions produce the
same numbers, so nothing needs re-indexing.

### Added

- **`SpeechSpec` and `ArtifactSet` — a speech registry.** A speech model is
  not one graph plus a sidecar: it is four graphs (duration predictor, text
  encoder, flow-matching vector estimator, vocoder), `onnx/tts.json`, the
  unicode indexer and `voice_styles/*.json`. `ArtifactSet` describes that
  bundle — every file naming its own repo, revision and in-repo path, plus
  the source that lazily fetched voices come from — and `SpeechSpec` pairs
  one fp32 set with an optional int8 set and the byte-identical mirror
  fallbacks. `builtin_speech`, `lookup_speech`, `resolve_speech` and
  `speech_artifact_precision` complete the seam, and `available_models()`
  lists the row with `kind: "tts"` and `max_chars: 300`.
- **`Supertonic::open(model_id, revision, cache_dir, device, precision)` —
  speech synthesis over the registry.** Four ONNX graphs over raw text: 31
  language codes plus `na` (German and English among them), ten preset
  voices (`SUPERTONIC3_VOICES`), CPU by default through the usual
  `DeviceReq`/provider fallback. Precision follows the crate's rules with a
  speech twist: `Auto`, `Fp16` and `Q8` all resolve to `Fp32` (there is no
  fp16 or q8 tier), while `Int8` takes the community int8 bundle when the
  spec lists one and otherwise falls back to fp32 with a stderr warning; a
  caller-pinned `revision` suppresses the fallback source. `model_id()`,
  `precision()`, `used_cuda()` and `sample_rate()` report what loaded, and
  `open_dir()` stays the offline seam (an assembled directory in the HF
  layout, which is also how an int8 tree is reproduced by hand).
  `synthesize` returns one [`Audio`] clip; `synthesize_streaming` hands each
  chunk to a callback and stops when it returns `false`, with the same
  samples as `synthesize` when concatenated. Preset styles are fetched once
  by `voice()` and cached.
- **The int8 tier, wired.** `Precision::Int8` / `precision="int8"` fetches
  the community export
  (`csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11` @ `cca5a0e6`):
  the vector estimator and vocoder only, because the export's duration
  predictor, text encoder and `tts.json` are byte-identical to fp32
  (verified by SHA-256), so the bundle takes them from the mirror.
  398.4 → 144.8 MB.
- **`embroider._native.Supertonic` — the PyO3 class.** Static
  `open(model_id="opticsWolf/supertonic-3", revision=None, cache_dir=None,
  device="auto", precision=None)` and `open_dir(dir, device="auto")`,
  `sample_rate()`, the `model_id` / `precision` / `used_cuda` properties
  (parity with every other loader) and `voices()`,
  `synthesize(...) -> (samples, sample_rate)` and
  `synthesize_streaming(...)` whose `on_chunk(samples, sample_rate)`
  returns truthy to continue. `embroider.KINDS` ends with `"tts"` and
  `OPEN_KWARGS["tts"]` takes `revision`, `cache_dir`, `device` and
  `precision`, so `embroider.open("tts", "opticsWolf/supertonic-3",
  precision="int8")` works and `open(None, id)` infers the kind from
  `available_models()`. `describe()` adds `max_chars` and no `space`:
  speech has no vector space.
- **`POST /v1/audio/speech`.** `python -m embroider.serve --kind tts`
  serves the new route (also `/audio/speech`): `{input, voice?, lang?,
  steps?, speed?, silence_secs?, seed?, response_format?}` in, one clip of
  `audio/wav` out — mono 16-bit PCM, 44.1 kHz for the shipped weights. A
  non-wav `response_format` is `400`, and `/tokenize` answers `501` for
  `tts`, which is not a text kind.
- **`preprocess_text` and `chunk_text`** — the model's text contract as
  public, pure functions: NFKD normalisation, emoji and symbol stripping,
  the `<lang>…</lang>` wrapper, and character-counted chunking
  (paragraphs → sentences → commas → words, abbreviation-aware). Chunk
  limits count characters, so German umlauts are not halved; the ceiling
  is `SUPERTONIC3_MAX_CHARS` (300, 120 for Korean and Japanese).
- **`SynthOptions`** — `steps` (8; valid 2..=16), `speed` (1.05; valid
  0.7..=2.0), `silence_secs` (0.3 between chunks) and an optional `seed`
  for reproducible noise; out-of-range values are refused, not clamped.
- **`SessionPolicy::tts()`** — full intra-op parallelism, `inter = 1`,
  sequential executor (the workload is repeated single-sample runs on
  large conv graphs).
- `tests/supertonic_e2e.rs` (EMBROIDER_E2E-gated, ignored by default) and
  `examples/supertonic.rs`, which writes German and English WAVs
  (`hound` dev-dependency; the library itself never writes audio).

### Notes

- The `tts` feature is **not** in `default` for Rust builds: it adds
  `regex`, `unicode-normalization`, `rand` and `rand_distr` to the
  dependency tree. The wheel's `extension-module` feature now includes
  `tts`, so `pip install embroider` ships speech; the 398 MB of weights
  stay lazy, fetched on first use.
- **The weights are OpenRAIL-M**, unlike the MIT/Apache-2.0 of the crate:
  no impersonation without consent, and generated audio must be disclosed
  as machine-generated. The text prep, chunking and latent arithmetic are
  ported from the MIT-licensed Supertonic reference port
  (`supertone-oss-archive/supertonic`, `rust/src/helper.rs`), attributed
  in `src/tts/mod.rs`.
- `ort` stays pinned at `=2.0.0-rc.13`.
- **int8 is explicit only, and its win is size, not speed.** Measured on a
  CPU box (3 reps, ORT 1.30): RTF 0.49/0.33/0.28 against fp32's
  0.45/0.33/0.26, with durations sample-exact, envelope correlation
  0.94–0.997 and log-mel correlation 0.97–0.98 at 4.1–4.6 dB MAE. No WER
  gate exists, so the quality call is the caller's. The weights stay
  OpenRAIL-M even though the export repo's `LICENSE` file is MIT —
  Supertone's code licence, which does not relicence derived weights.

## [0.16.1] — 2026-11-30

### Fixed

- **`ort` is pinned exactly (`=2.0.0-rc.13`).** 0.16.0 asked for
  `2.0.0-rc.13`, which cargo reads as `^2.0.0-rc.13`, so a fresh resolve
  in a downstream workspace took `2.0.0-rc.15` and the crate stopped
  compiling: rc.15 makes `Session::builder` take an `&Environment` and
  turns `ExecutionProvider::is_available` into an associated function.
  The ONNX Runtime you load is unchanged (API 27, 1.27 or newer; 1.31.1
  recommended). No code changes.

## [0.16.0] — 2026-11-29

The registry without the runtime, so a GUI can list models offline.

### Added

- **A `registry` feature.** `embroider = { default-features = false,
  features = ["registry"] }` gives the model and task registry
  (`builtin_models`, `lookup_model`, `ModelSpec`, `TaskSpec`, the
  `*_MODEL` constants, `resolve_*`, `artifact_for*`, the registry overlay
  and file round trip), `Precision` and `DeviceReq`, with no ONNX Runtime,
  tokenizers, hf-hub or ndarray in the tree.
- **A `runtime` feature, on by default**, with everything else: sessions,
  `SessionPolicy`, providers, the CUDA probe, diagnostics, HF downloads and
  cache lookups (`cache_info`, `cache_info_files`, `fetch_*`), and every
  model runner. `extension-module` implies it.

### Changed

- `ort`, `tokenizers`, `hf-hub` and `ndarray` are optional dependencies
  behind `runtime`. Default builds, and the Python wheel, are unchanged.
  The end-to-end tests declare `required-features = ["runtime"]`.

## [0.15.1] — 2026-11-16

The EmbeddingGemma 2 int8 release, with the fused vision identity and the
measured text/image gates.

### Added

- **EmbeddingGemma 2 text and vision int8 artifacts.** The registry
  serves the dynamic-int8 text graph and its vision twin from
  `opticsWolf/embeddinggemma-2-onnx-int8` (`52614d7`), with pinned
  revisions and sidecars. An explicit `precision="int8"` opens and
  encodes at 768d; `auto` never resolves to int8. The audio q8 graph is
  mirrored but has no slot or route yet.
- **Live int8 identity.** `describe()` reports the landed `int8`
  precision and the full space, so okfgraph can pin it like any other
  tier. The text tier passed the labelled scifact/nfcorpus gate at
  768/512 and the vision tier passed the COCO cross-modal gate
  (2026-11-16). A fused Gemma slot now also reports
  ``text_partner_space``; text and image precision must match.

### Docs

- `docs/compat.md` records the mirror and the measured status;
  `docs/quickref.md` names the self-hosted vision q8 graph, its passed
  cross-modal gate and the matching text/image precision rule;
  `docs/plan-eg2-rollout.md` is the execution reference.

## [0.15.0] — 2026-11-11

One way to load, serve and identify a model, for every consumer
(okfgraph, bobine, Silk).

### Added
- **Python package layer.** The wheel is now a package (`python/embroider`,
  maturin `python-source`) around the native module `embroider._native`.
  Every public name stays importable from `embroider`; the `JinaTokenizer`
  alias moved to the package's `__getattr__` (still warns).
- **One runtime locator, in Rust: `diag::locate_runtime`** (Python:
  `embroider.locate_runtime()`). Finds the pip-installed ONNX Runtime
  (`onnxruntime` / `onnxruntime-gpu`) in its package's `capi` folder on
  Windows, Linux and macOS, names the build and version from its
  dist-info, and sets `ORT_DYLIB_PATH` when unset (an explicit value
  always wins). Returns `{dylib, source, version}`. **It runs before
  ort's first touch** (the CUDA probe, which every open, CPU included,
  and every `runtime_info()` goes through): a CPU session or a runtime
  report no longer loads a stray `onnxruntime.dll` from PATH, and the
  FP16-on-CPU warning fires only when fp16 weights load. The Python wrapper passes
  the folder `find_spec` resolves (never importing the module), sets the
  env through `os.environ`, and runs once on `import embroider`. Replaces
  the Windows-only, CUDA-only `best_ort_dylib`, and is meant to replace
  okfgraph's `resolve_ort_dylib` and bobine's `_ensure_ort_dylib`.
  `ort_library_in_package(dir, os)` exposes the per-platform file rule.
- **`precision` on `LayaDecider` and `Decider2B`**, like every other
  model class.
- **`embroider.open(kind, model_id, **options)`** for every registry kind
  (`embed`, `vision`, `rerank`, `decide`, `decide-laya`, `decide-2b`;
  `kind=None` reads the registry). Returns a `Model`: the native model
  (every call falls through) plus `describe()`, `space` and `tokenize()`.
  Options the kind doesn't take are a `TypeError` (`OPEN_KWARGS`).
- **Identity: `Model.describe()` and `embroider.space_id(...)`.** Model,
  kind, engine version, wire contract, resolved snapshot sha, landed
  device and precision, width, ladder, max length, and for embed/vision
  `space`: equal `space`, identical vectors. `VECTOR_CONTRACT` (`v1`)
  changes only when vectors do.
- **`Tokenizer.encode(text)`**: the token ids, encoded as `count_tokens`
  counts them.
- **`embroider.prepare_image(data, model_id)`**: decode + bicubic resize
  to the vision slot's grid (moved from okfgraph's `prepare_vision_rgb`,
  same pixels). Pillow via the new `embroider[image]` extra.
- **`python -m embroider.serve`**: one model of any kind over HTTP, in the
  llama.cpp shapes (`/v1/embeddings` with `task`, `/v1/images/embeddings`,
  `/v1/rerank`, `/v1/systemone`, `/tokenize` with real ids, `/v1/models`
  with the identity). The host applies the model's prompts. See
  `docs/serve.md`.

### Changed
- **`precision` reports the weights that loaded.** A request for a tier
  the model doesn't ship (an fp16 Laya, an int8 decider-2b, any q8 embed)
  falls back to the fp32 artifact, and every model class now reads
  `fp32` there instead of echoing the request
  (`task_artifact_precision` / `model_artifact_precision`). For embed and
  vision models `space` follows, so it matches the space those vectors
  are really in.
- `available_models()` lists the vision slots (rows with a
  `text_partner`) as kind **`vision`** instead of `embed`, so text-embedder
  pickers can filter on `embed`.

### Verified
- A hosted model's vectors equal the in-process model's at `abs=0`
  (`tests/test_serve_live.py`: jina nano, CPU, 20 texts, query and
  document, separate processes).

## [0.14.1] — 2026-11-08

### Added
- General `Tokenizer` loader (`embroider.Tokenizer`, same `open` /
  `open_files` / `count_tokens` seam): the handle was never Jina-specific
  — it serves Gemma tokenizers too (verified byte-identical to the
  export's). `JinaTokenizer` still resolves, with a `DeprecationWarning`
  pointing at the new name; remove in a later minor once consumers
  migrate.

## [0.14.0] — 2026-11-07

### Fixed
- Flaky `prepare_cuda_dirs_prepends_nvidia_pip_bin_dirs`: the sibling
  venv-dylib test touched `PATH`/`ORT_DYLIB_PATH` without holding the
  shared env lock, so parallel test threads could clobber each other
  mid-flight. It now serializes like the other env-touching tests.

### Changed
- Docs reorganization: `README.md` thinned to an index (engines, install,
  failure policy), `docs/quickref.md` is now the complete user manual,
  `docs/ARCHITECTURE.md` the design record; the rerank/decide plans are
  combined into `docs/rerank-typed-decision-record.md` and the registry
  draft renamed to `docs/model-registry-record.md`. No behavior change.

### Added
- **EmbeddingGemma 2 vision slot (`GemmaVision`, Python `GemmaVision`).**
  New registry entry `google/embeddinggemma-2-vision` (Apache-2.0):
  the standalone SigLIP-style vision tower (`onnx/vision_encoder.onnx`
  + sidecar, upstream in-repo fp32 + fp16, pinned `daa72c5`) fused
  through the text tower at `text_partner` (`[bos, boi, image x K, eoi,
  eos]` ids + `image_features [K,512]`, native `sentence_embedding`
  head). Host math ports the transformers image processor exactly
  (aspect-preserving resize to multiples of 48, /255, patch 16,
  `[col,row]` positions, `[-1,-1]` pad). E2E parity cos = 1.00000 fp32
  CPU/CUDA and fp16 CUDA vs sentence-transformers goldens, with a
  cross-modal rank pin; fp16-on-CPU is refused (vision tower NaNs under
  emulated fp16 — fail fast like the Jina slot). Image vectors share the
  `google/embeddinggemma-2` text space. Python surface: `GemmaVision.open`
  (model id required — no loader carries a default id) /
  `GemmaVision.open_files(vision_onnx, text_onnx, tokenizer)` /
  `encode_image(rgb, h, w)` after `gemma_vision_target_size(h, w)` +
  Pillow bicubic resize; `truncate_dim` / `device` / `precision` /
  `gpu_mem_limit` like the Jina slot. Registry carries the entry with its
  fp32 + fp16 tiers and `text_partner`; `available_models()` lists it.
  Fixtures under `fixtures/gemmavision/`, ignored
  `tests/gemma_vision_e2e.rs`.

- **CUDA DLL self-service.** A freshly spawned process used to
  be at the mercy of ambient PATH when an embed session landed on CUDA:
  with ORT 1.31.1 the CUDA EP requires `cudnn64_9.dll` (and friends),
  which pip ships in the venv's `nvidia/cudnn`, `nvidia/cu13`, … dists
  and no standard PATH entry covers; ort's own search can likewise
  resolve a stray older `onnxruntime.dll` a sibling tool left on PATH
  (observed 1.17.1 in a model runner's bin) instead of the venv's own
  GPU wheel. `prepare_cuda_dirs()` (diag) now collects the loader dirs —
  the venv's `nvidia*` pip dists, the `onnxruntime*` `capi` dirs, the
  `ORT_DYLIB_PATH` sibling dir, plus the non-pip SDK layouts
  (`%CUDA_PATH%\bin[\x64]`, `%CUDNN_PATH%\bin`, the cuDNN developer-kit
  root `%ProgramFiles%\NVIDIA\CUDNN\v*\bin\*\x64`) — and one hook at
  `resolve_provider_names` (before the CUDA probe makes its first ort
  call) prepends every dir not already on PATH and delivers the venv's
  best onnxruntime dylib through `ORT_DYLIB_PATH` **when the env is
  unset** (an explicitly pinned path stays the documented contract).
  Idempotent, never-throwing, CPU-only requests skip it. Exposed as
  `embroider.prepare_cuda_runtime()` for parity/surface checks; the same
  dirs stay listed in `runtime_info()["load_dirs"]`.

## [0.13.0] — 2026-11-04

### Changed
- Pinned runtime is now ONNX Runtime 1.31.1 (CUDA 13 build): fp32 goldens
  re-recorded (`golden_rerank_minilm/mmarco`, `golden_decide_gliclass_small`;
  max fp32 drift 2.9e-6 vs 1.29.0, rank pins intact) and the mMARCO q8 bound
  raised 0.9 to 1.0 (measured 0.917 quant-kernel drift, order preserved).
  E2E headers now point `ORT_DYLIB_PATH` at 1.31.x. `docs/quickref.md`
  updated to `onnxruntime(-gpu)==1.31.1`.

### Added
- `google/embeddinggemma-2` builtin embed entry (Apache-2.0, text tower
  only): `768d / 8K ctx / MRL 128/256/512/768`, artifacts from
  `onnx-community/embeddinggemma-2-ONNX` (`onnx/model.onnx` + sidecar,
  pinned `daa72c5`). `JinaV5` selects mean pooling + Gemma prompts
  (`task: search result | query:` / `title: none | text:`) for this id;
  all other ids keep the frozen last-token + `Query:`/`Document:` contract.
  No ONNX ships upstream — the `google` repo is safetensors-only.
- FP16 mirror `opticsWolf/embeddinggemma-2-onnx-fp16` (upstream `model_fp16` bytes, `onnx/model_fp16.onnx` layout, `296b2a6`): parity 2.1e-4 CPU vs fp32, CUDA-only serving. Registry `fp16` tier wired; `auto` resolves CUDA to fp16, CPU to fp32.
- Multimodal-input fix: Gemma encodes feed empty `image/video/audio_features` ([0,512]) and read the native `sentence_embedding` head (mean + projection + L2 in-graph).

## [0.12.1] — 2026-11-02

### Fixed
- `LayaDecider.open("convaiinnovations/laya-multilingual")` failed with
  "tokenizer lacks required special token '[CLS]'": `open` never fetched
  `tokenizer_config.json`, which names that checkpoint's specials
  (`<bos>`/`<eos>`/`<mask>`/`<pad>`). It is now fetched when the repo has
  one. New env-gated e2e `laya_e2e_multilingual_opens_from_registry`.

### Changed
- `Reranker.open` warns when the resolved precision has no artifact for
  the model (e.g. `auto` → fp16 on CUDA for the cross-encoders) and the
  fp32 weights are loaded instead.

## [0.12.0] — 2026-10-31

### Added
- Model registry surface, layer 1 (`src/acquire.rs`, Python
  `register_task` / `register_model` / `load_registry_file` /
  `export_registry` / `unregister_*`): owned spec twins
  (`RegisteredTask` / `RegisteredModel` / `RegisteredArtifact` /
  `Provenance`, serde strict) over a `RwLock` overlay consulted by
  `resolve_task` / `resolve_model` after the frozen builtins. New
  models under existing kinds (`rerank`, `decide`, `decide-laya`,
  `decide-2b`, `embed`) with no source change; new input contracts
  stay Rust (layer-2 boundary, refused at parse with a pointer).
  Validated before any I/O (owner/name ids, kind ceilings, `.onnx`
  + sidecar layout, kind `extra_files` extend-never-shrink,
  decide-2b `.safetensors` requirement, embed ladder sanity);
  builtin ids and duplicates refused loudly. `artifact_for_*` now
  resolve to owned artifacts; every `open()` path (rerank, decide,
  laya, decider-2b, jina, vision) takes the resolved spec, so
  registered models flow through the same seams (ceilings,
  prompt_first, sidecars, safetensors). Caller-supplied non-fp32
  tiers run flagged-unmeasured (`available_models` shows `source` /
  `measured`; `open()` warns with the entry's `registered_from`
  attribution — `auto` never resolves to overlay non-fp32).
  `register_*` take `probe=True` for an offline `cache_info` echo;
  the JSON file form is `{"registry_version": 1, ...}` (v2 refused
  loudly). README `### Registering models`, quickref snippet.
- Revision pins on all 22 builtin artifacts (full SHAs, every
  (repo, file, SHA) verified present via the HF API): `open()` and
  `cache_info` default to the tier pin when the caller passes no
  revision (caller `Some` always wins). Structural test asserts
  every builtin tier carries `Some(revision)` — pins can no longer
  rot in comments.

## [0.11.0] — 2026-10-30

### Added
- Weight-only int8 (`q8`) registry tier: `Precision::Q8` (`precision="q8"`,
  explicit opt-in, device-independent — activations stay fp32 so unlike
  fp16 it runs anywhere; `auto` never resolves here, same rule as int8)
  + `TaskSpec.q8` artifact slot + `available_models` precisions. Six
  measured artifacts, all 0 flips on their reference sets: decider-2b
  (`model_q8.onnx`, 1.59 GB, worst 0.0020), v4-edge (860 MB, worst
  0.090), laya-td/base (409 MB, worst 0.023/0.022), laya-multi
  (827 MB, worst 0.097), MiniLM rerank (52 MB, ranks kept),
  mMARCO rerank (379 MB, nDCG within 0.016 on all 4 Nano benches).
  GLiClass-small stays fp32-only (its q8 flips 2 knife-edge travel
  cases — the gate holds). `Decider2B::open` fetches `model.safetensors`
  alongside the q8 sidecar (embeddings/head/norms still live there).
- q8 e2e legs (ignored, env-gated): rerank (MiniLM 0.2 / mMARCO 0.9 —
  rank pins stay exact), decide v4 (0.1), laya-td (0.03 + exact
  construction pin), decider-2b CPU + CUDA (0.005 — the CUDA leg gates
  the planner-bug class on the reshaped graph).

## [0.10.0] — 2026-10-29

### Added
- Decider-2B slot-layout serving: `Decider2B` (Rust `src/decider2b.rs`
  + Python `embroider.Decider2B`) for the `Mapika/decider-2b`
  checkpoint from the `opticsWolf/decider-2b-fp32-onnx` self-export
  (7.6MB weightless graph + 3.76GB vendored safetensors + tokenizer
  + `decision.json` + `calibration.json`, all from the artifact repo).
  One row per question (`Context:` + state, lettered options, the
  `Answer: (` slot scored over 255 label ids; isolated yes/no rows
  for score; `slot_pos` rows batched ort_rows-style, no attention
  mask), per-qtype temperatures from `calibration.json` clamped to
  the checkpoint's own `[0.05, 5.0]` range (the fitted noul temp IS
  0.05 — a Laya-style 0.5 floor would corrupt it). New `TaskKind::
  Decide2B` (`decide-2b` in `available_models`); `Decider::open` and
  `LayaDecider::open` refuse the id with a pointer, and vice versa.
  Laya's question triple is mirrored but noul carries BOTH criteria
  (`true`/`false` descriptions — every S1MB noul ships both, and the
  reference layout has no `option_order`, so neither does this port:
  callers permute the options vec themselves).
- CUDA runs the parallel executor (`SessionPolicy::decider2b`, default
  thread pools): the sequential memory planner aliases a shape buffer
  on this graph (ORT #4829 class — a chunk-scan Reshape reads a
  zeroed/garbage dim and the run fails on the first batch), while the
  C-level `enable_mem_reuse=false` that fixes it is not reachable
  from the C API and the `session.enable_mem_reuse` config key is not
  honored (all probed; gossamer-sourced). An explicit
  `inter_op_num_threads=1` re-triggers the corruption under the
  parallel executor, so the policy sets no thread counts. 8 unit
  tests; reference-built goldens (`fixtures/golden_decider2b.json`,
  8 cases incl. the 12-option wide path + a mixed multi-question
  batch) with exact-id construction pins; CPU + CUDA e2e at 5e-4
  (`tests/decider2b_e2e.rs`, the CUDA leg gates the executor switch).

## [0.9.0] — 2026-10-29

### Added
- Runtime inventory: `embroider.runtime_info()` (Python dict) +
  `save_runtime_info(path)` (pretty JSON) on top of a new
  `diag::runtime_report`. Reports the loaded dylib
  (`ORT_DYLIB_PATH` + existence), sibling provider DLLs, every
  `onnxruntime*` install in the active venv, the CUDA/cuDNN DLLs
  grouped by `nvidia/*` sub-library, and the CUDA-usability probe.
  Venv-spelling duplicates list once (canonicalized). Covers the
  harness need: save the exact machine layout next to bench numbers.
  Rust: `diag::{runtime_report, save_runtime_report}`, 2 unit tests.
- `embroider.configure_runtime(dylib_path, dll_dirs)` (Rust
  `diag::configure_runtime`): the write half of the inventory.
  Validated dylib setter (pre-first-`open()` contract — the probe
  counts as a first touch) + `PATH` prepend for the CUDA/cuDNN dirs
  (effective immediately; proven: fresh process, no ambient env,
  GLiClass-small on CUDA via `load_dirs`). `load_dirs` added to the
  report (dylib dir + every reported DLL's parent); venv scan falls
  back to the interpreter's own `sys.prefix`; 2 more unit tests.
- Laya structural tokens resolve from the sibling
  `tokenizer_config.json` (HF `cls_token_id` semantics) instead of
  hardcoded `[CLS]`/`[SEP]`/`[MASK]`/`[PAD]`: the multilingual
  checkpoint maps them onto `<bos>`/`<eos>`/`<mask>`/`<pad>` and
  previously refused to open. td/base goldens unchanged (same
  resolution); all three Laya checkpoints benched on CUDA.

## [0.8.0] — 2026-10-29

### Added
- `LayaDecider::predict_long` (long-document scan in the `score_long`
  vein): checkpoint-sized default window
  (`max(64, max_len - head_max_len - 8)`, so the 512-ctxt base scans
  narrower than the 1024-ctxt checkpoints), clamped to the tightest
  question's room with a warning, stride past the effective window
  refused loudly; one shared session run for all windows, per-type
  aggregation (noul: strongest P(true); choice/score: most-confident
  window), deciding span reported. Fast path for fitting states
  (identical to `decide`). Agent-scan golden (`long_cases`, 7 windows,
  mid-document selection) + span-identity gates at 1e-4; span loop
  and first-wins-ties selection unit-pinned.
- `BinningMap` overlay (`LayaDecider::load_binning_map`, Python too):
  bare map or laya calibration payload, shape-refused (bool/zero
  bins, length mismatch, out-of-range values) never clamped;
  remaps `answer_confidence` for fitted buckets, passes the rest
  through, entropy `confidence` untouched. No checkpoint ships one —
  the map is consumer-fitted. Mechanism e2e-pinned with a synthetic
  map.
- Noul `confidence` corrected to max(P(true), P(false)) (the agent's
  noul branch never reported entropy) — caught by the new scan golden.

## [0.7.0] — 2026-10-29

### Added
- Marker-layout typed decisions: `LayaDecider` (`src/laya.rs`, Python
  `embroider.LayaDecider`) serving the three registered
  `convaiinnovations/laya-*` checkpoints (typed-decisions, base
  English, multilingual — all Apache-2.0) from the
  `opticsWolf/laya-*-fp32-onnx` self-exports (graph + sidecar +
  tokenizer + `rl_agent_config.json`). 5-input collation with the
  `k_cols >= 2` topk(2) floor, 48-token option cap + head-budget cut,
  own `LayaQuestion` enum (described Choice + `option_order`, level
  Score with expected value, statement Noul) — Score is a distribution
  over levels, never the multi-label sigmoid, so `Decider` refuses
  Laya ids and `LayaDecider` refuses everything else. Fitted
  per-bucket temperatures clamped to [0.5, 5.0] (rejections
  queryable); float64 decode; `encode_row` inspection seam.
  `TaskKind::DecideLaya` (`decide-laya`) + config required in
  `cache_info`. Golden `fixtures/golden_laya_td.json` (agent-built
  rows, 7 cases) + `tests/laya_e2e.rs` (exact ids/markers, abs 1e-6
  on 1.29 CPU); billing temperature vector unit-pinned against §9b.
  fp32 only (fp16 measured but unwired — its own parity gate;
  int8 rejected on three arms per the quant-spike rule).

## [0.6.0] — 2026-10-29

### Added
- Labels-first decide layout + second registry entry
  (`knowledgator/gliclass-v4-edge`, 440M, Apache-2.0, fp32-only):
  `TaskSpec.prompt_first` records the input order per model
  (`open()` resolves it, `open_files` takes it caller-side with no
  silent default) and `decide_many` assembles
  `[CLS] + labels + [SEP] + prompt? + state + [SEP]` when set
  (truncate-state-side-first unchanged — the state keeps its head in
  both layouts). v4 brings instruction prompts, 2048-token ceiling,
  and an embedded held-out-fitted calibrator (multi-label is
  decision-ready: the small-v1.0 over-confidence finding does not
  reproduce). Golden `fixtures/golden_decide_gliclass_v4edge.json`
  (ORT 1.29.0 CPU, 6 cases incl. prompt + single-option relevance
  probes, abs 0.03, exact-match labels — torch Δ 0.028 on the
  calibrated branch at pinned revision `885af1af`) + v4 gates in
  `tests/decide_e2e.rs` (layout proof for the labels-first recipe).
  The in-repo `model_q8.onnx` was measured and rejected (Δ 5.5 on
  the logit scale — same rule as every other quant).

## [0.5.0] — 2026-10-29

### Added
- Typed-decision contract (`src/decide.rs`, Python `embroider.Decider`):
  `Decider::open` / `open_files` / `decide` / `decide_many`, mirroring
  the `Reranker` seams (device→precision ordering, registry ceilings,
  warn-and-honour fp16-on-CPU, `count_tokens` via the shared helper).
  `Question::Choice` (single-label stable softmax) vs `Question::Score`
  (multi-label native sigmoid, unthresholded — thresholds stay consumer
  policy); `Question::Noul` declared but loud-unsupported (no registered
  model serves none-of-the-above). Input construction is contract:
  `state + (<<LABEL>>option)* + <<SEP>> + instructions`
  (`prompt_first=false`), truncate-state-side-first with manual id
  concat; temperature is identity (the spike model ships no fitted
  temps). Batched rows with different option counts share one padded
  run (first-Cᵢ readout — B0-verified row-prefix-exact, tail slots
  unread). Registry `Decide` entry: `knowledgator/gliclass-small-v1.0`
  (144M, Apache-2.0, fp32 tier only until measured), `available_models()`
  kind `decide`. Golden `fixtures/golden_decide_gliclass_small.json`
  (ORT 1.29.0 CPU, abs 1e-6, exact-match labels, torch exact on 8 B0
  probes at pinned revision `21edefaf`) + ignored
  `tests/decide_e2e.rs` (incl. the layout proof and validation order).
  B0 finding, recorded: single-label 3/3 correct; multi-label raw
  sigmoids systematically over-confident — not decision-ready without
  calibration/thresholds (see `docs/rerank-typed-decision-record.md` §III.8).

## [0.4.1] — 2026-10-29

### Added
- Long-document reranking (`Reranker::score_long`, Python
  `r.score_long(query, doc, window=None, stride=None)`): sliding windows
  over the document with max-pool (MaxP) aggregation. Window caps the
  whole pair (default: session `max_len`); stride steps the windows
  (default: 50% overlap); larger-than-budget strides and
  query-fills-window fail loudly. Chunk planning is a pure,
  weight-free unit-tested function; template overhead is derived per
  architecture, never hardcoded.
- `Reranker::count_tokens` (Python `r.count_tokens`): true token counts
  without specials via a truncation-free handle — the same helper JinaV5
  uses, reused. Golden fixtures pin per-pair counts; the ignored e2e
  asserts single-window equivalence with `score_one`, multi-window
  MaxP sanity, and validation order.

## [0.4.0] — 2026-10-28

### Added
- Cross-encoder rerank contract (`src/rerank.rs`, Python
  `embroider.Reranker`): `open` / `open_files` / `score_one` /
  `score_batch`, mirroring the `JinaV5` seams (device→precision ordering,
  registry ceilings, warn-and-honour fp16-on-CPU). Pair encoding with
  truncate-doc-side-first and per-batch longest padding; `token_type_ids`
  fed only when the graph declares it. Session tuning via
  `SessionPolicy::rerank_pair()` (starts from the text-embedding tuning).
- Vendored goldens `fixtures/golden_rerank_{minilm,mmarco}.json` (MiniLM-L-6
  English + mMARCO-L12 multilingual, ORT 1.29.0 CPU, abs 1e-6) with torch
  parity measured at 2.9e-6 / 7.7e-6; ignored `tests/rerank_e2e.rs` asserts
  both goldens plus per-language relevant-beats-irrelevant ordering.
- Shared session builder now prefers the `logits` output when a graph
  declares it (embeddings still read `last_hidden_state`; no contract
  impact — each graph declares exactly one of the two).

## [0.3.4] — 2026-10-28

### Added
- Task registry (`acquire::{TaskSpec, TaskKind, builtin_tasks,
  lookup_task, artifact_for_task}`): non-embedding sibling of the
  `ModelSpec` registry for rerankers and typed-decision models (no
  `native_dim`/`ladder`). `cache_info` resolves task ids through the
  same offline delegation; `available_models()` gains a `kind` key
  (`embed`/`rerank`/`decide`) with all existing keys unchanged. No
  existing contract moves — purely additive, no consumer impact.
- First task entries: the rerank twin-spike (`cross-encoder` MiniLM-L-6
  English + mMARCO MiniLMv2-L12 multilingual, Apache-2.0, fp32 tier
  only until measured). Licence rows in `docs/compat.md` — these are
  the registry's first commercially-usable weights.

## [0.3.3] — 2026-10-06

### Added
- Generic offline cache inspection: `acquire::cache_info_files(repo,
  files, revision, cache_dir)` looks an arbitrary (repo, files) pair up
  in the hub cache — same offline-only mechanics and `CacheReport`
  contract as `cache_info`, for non-registry layouts (bobine's converter
  models). `files` pairs each repo-relative filename with
  required/optional; `cached` is true when all required files are
  present; `model_id` echoes the repo and `precision` is `None` (no tier
  here). Python surface: `embroider.cache_info_files(repo, files,
  revision=None, cache_dir=None)` (bare names read required,
  `(name, required)` pairs opt out); bad repos, empty lists, and
  malformed entries raise `ValueError`/`TypeError` before any I/O.
- `acquire::cache_info` now delegates to `cache_info_files` (one lookup
  implementation underneath; registry resolution + id/tier patching
  stays in `cache_info`) — behavior unchanged, pinned by a
  delegation-parity test.

### Changed
- `CacheReport.precision` is now `Option<Precision>` (`Some` from
  `cache_info`, `None` from `cache_info_files`). No consumer impact:
  the struct is only constructed inside `acquire`, and the Python dict
  keeps identical keys (`cache_info` still reports the tier string).

## [0.3.2] — 2026-10-05

### Added
- Offline cache inspection: `embroider.cache_info(model_id, revision=None,
  cache_dir=None, precision=None)` (Python), backed by
  `acquire::{cache_info, CacheReport}` (Rust). Resolves the artifact
  exactly like `open()` (`lookup_model` → `artifact_for`) and looks each
  required file up in the hub cache with `local_files_only` — never the
  network, never a session, no device probe (`precision=None` reads
  fp32; 'auto' and bare legacy ids raise `ValueError` before any I/O).
  Returns repo (the fp16 mirror for the default id at fp16), resolved
  precision, per-file paths, `cached` (sidecar optional, matching
  `open()`), snapshot dir, disk usage. Replaces okfgraph's
  `huggingface_hub`-based `model_info` workaround (missing dependency,
  and the wrong repo for fp16/multi-file layouts).

### Changed
- Homepage metadata now points at the project website
  (<https://opticswolf.github.io/embroider/>) in Cargo.toml and
  pyproject.toml ([project.urls]), and the webpage reflects 0.3.2
  (version stamps, test count, the new `cache_info` in the workflow and
  capability sections).

## [0.3.1] — 2026-10-03

### Changed
- Docs only: README restructure (TOC, Models section with registry +
  custom-model loading, consumer recipe for non-Jina sessions), new
  `docs/quickref.md`, `COMPAT.md` → `docs/compat.md`. No code change.

## [0.3.0] — 2026-10-03

### Added
- Vision contract (`vision::{JinaV5Vision, vision_target_size}`, Phase 6):
  dynamic-grid omni-nano image embeddings sharing the text-nano vector
  space. Exact Rust port of the spike's `grid.py` (pinned bit-identical by
  `fixtures/vision/`: 24 resize targets, 31 host-tensor grids, 3 pixel
  pipelines). Registry id `jina-v5-omni-nano-retrieval-vision`
  (`text_partner = jina-v5-text-nano-retrieval`, fp32/fp16 artifacts from
  `opticsWolf/jina-embeddings-v5-omni-nano-retrieval-onnx`, explicit
  sidecar layout, CC BY-NC 4.0). `Precision::Auto` → fp16 on CUDA / fp32
  on CPU; explicit fp16-on-CPU fails fast (the graph stalls on CPU, it
  doesn't just run slow). Vision-slot sessions: ORT defaults + CUDA
  `arena_extend_strategy=kSameAsRequested` + optional `gpu_mem_limit`;
  CPU arena off. Reverses the "no vision models" non-goal — minor bump
  with this note. End-to-end parity vs torch native (ignored test,
  `tests/vision_e2e.rs`): cos 1.00000/0.99998 fp32, ≥0.99991 fp16 on 5
  real figures.

## [0.2.1] — 2026-10-01

### Changed
- Compatibility refresh only (no vector change): `docs/compat.md` current
  (okfgraph 0.7.x / bobine 0.5.x+ / embroider 0.2.x / onnxruntime 1.29.0),
  floor pin `>=0.2,<0.3`, no-torch-chain note. Bobine moves to
  `embroider = "0.2"` on this release.

## [0.2.0] — 2026-09-15

### Added
- Model registry (`acquire::{ModelSpec, Artifact, builtin_models,
  lookup_model, artifact_for}`): the loader now resolves (model,
  precision) pairs against a static contract — id, native dim, token
  ceiling, Matryoshka ladder, per-precision artifacts — instead of one
  hardcoded repo. Builtins: text-small (fp32 + FP16 mirror) and
  text-nano (official in-repo fp32/fp16/dynamic-int8, measured in the
  nano probe: fp32/fp16 @0.99994, int8 rank-kept @0.99980, q4 killed).
  `JinaV5::open(model_id, ...)` needs no signature change: registered
  ids validate against their own ladder/ceiling (nano: 768 dim max,
  8192 ctx) and fetch their own file layout (sidecar derived per
  artifact stem); unknown ids keep the frozen legacy path. Default id
  unchanged — adding models never moves existing graphs.
- `Precision::Int8` (explicit opt-in only; `auto` never selects it).
  Unlisted (model, precision) pairs fall back to fp32, never to
  unvalidated weights.
- Python `embroider.available_models()` + `NANO_TEXT_MODEL` constant
  for UIs and config validation.

## [0.1.5] — 2026-09-14

### Added
- Weight precision selection: `JinaV5::open` (and the Python `precision`
  kwarg, default `None` = `auto`) accepts `fp32` / `fp16`. `auto` follows
  the *resolved* device (CUDA → FP16, CPU → FP32), so CUDA-requested-
  but-missing degrades to FP32 weights instead of stranding FP16 on CPU
  (FP16-on-CPU runs >40x slower than FP32-CPU — measured). `fp16` maps
  the default model id to the published FP16 mirror repo
  (`opticsWolf/jina-embeddings-v5-text-small-retrieval-onnx-fp16`);
  explicit model ids (omni tower, mirrors) always win untouched, and
  explicit files bypass selection (they report `fp32`). An explicit
  `fp16`-on-CPU warns loudly but is honoured. The session exposes its
  effective precision (`.precision` / `precision()`).
- CPU-arena control: `open` / `open_files` (and the Python `cpu_arena`
  kwarg, default `False`) disable the CPU arena allocator — measured 8x
  lower peak RSS (15.3 → 1.9 GB on FP32) for ~1.4x encode time.
  `apply_providers` keeps its exact historical behaviour (arena on);
  the new `apply_providers_with_arena` carries the flag, retrying
  CPU-only on accelerator failure so the flag survives fallback.

## [0.1.4] — 2026-09-13

### Added
- Configurable token limit: `JinaV5::open` / `open_files` (and the Python
  `max_length=None` kwarg) accept 1..=32768 (`MODEL_MAX_TOKENS`, the Qwen3
  position ceiling from the v5 config); `None` keeps the historical 8192
  default (`MAX_LENGTH`) so existing graphs keep bit-identical vectors.
  Out-of-range values fail before any I/O. The session exposes its
  effective limit (`max_len` / `.max_length`); the counting-only
  `TokenizerHandle` no longer truncates, so counts report true length.

### Notes
- Raising the limit changes vectors for inputs longer than the old
  truncation only; short inputs are bit-identical at any limit.
  A 32K-token forward is O(n^2) memory — size the limit to the machine.

## [0.1.3] — 2026-09-13

### Fixed
- `cuda_available()` is panic-free when no ORT dylib is resolvable: ort
  load-dynamic panics on first API use (`.expect`ed init); the probe now
  contains it and reports "no CUDA". Bobine's suite surfaced this — its
  table-slot test runs without a dylib.

## [0.1.2] — 2026-09-13

### Changed
- `apply_providers` is now infallible (returns the builder directly): every
  path already yielded a usable builder, so the `Result` forced needless
  error-mapping on consumers (bobine's seven slot call sites).
- `SessionPolicy::apply(builder)` added — policies are now publicly
  appliable to a builder; `build_session` uses it internally. Bobine adopts
  `ort_defaults().apply(...)` in Phase 2 of the spin-off.

## [0.1.1] — 2026-09-13

### Fixed
- PyPI wheel interpreter matrix: 0.1.0 shipped only the runners' default
  interpreters (cp312/cp314). The release workflow now builds the proven
  3-platform × Python 3.11/3.12/3.13 matrix (`--interpreter` per OKFgraph's
  okf-embed release job), and `requires-python` is pinned to `>=3.11` to
  match what wheels are actually built for.

## [0.1.0] — 2026-09-13

### Added
- Initial release — clean move from OKFgraph's `rust/okf-embed`
  (github.com/opticsWolf/OKFgraph). Jina v5 text-embedding contract
  (`JinaV5`: prefix → tokenize@8192 → last-token pooling → L2 → Matryoshka
  truncate → re-normalise; `JinaTokenizer` for session-free exact counts),
  lazy session lifecycle, air-gapped `open_files`, cross-provider ONNX
  Runtime plumbing (`providers`/`probe`/`policy`/`acquire`/`diag`),
  opt-in PyO3 `extension-module` for wheels, pure-Rust rlib for crates.io.
  21 pure unit tests.

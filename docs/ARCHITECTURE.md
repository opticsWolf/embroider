# embroider — Architecture

How embroider works, for contributors and consumers debugging the space.
The user manual lives in [quickref.md](quickref.md); this doc records
the design decisions and measurements behind it.

## Module layout

| Module | Role |
|---|---|
| `providers` | provider-name matrix (`cuda`/`rocm`/`directml`/`openvino`/`coreml` + implicit `cpu`) + clone-and-fallback application (`apply_providers` = arena on; `apply_providers_with_arena` carries the flag) |
| `probe` | library check and load (`load_runtime`: `OrtGetApiBase` version ≥ 1.27 before `ort` sees it, since 0.17.2) + corrected CUDA availability check (`OnceLock`-cached) |
| `policy` | `DeviceReq` (`auto`/`cpu`/`cuda`) + `Precision` (`auto`/`fp32`/`fp16`/`int8`/`q8`) + explicit `SessionPolicy` (`text_embed()`, `rerank_pair()`, `decide_pair()`, `laya()`, `decider2b()`, `tts()`, `ort_defaults()`) |
| `acquire` | validated `owner/name` parsing, HF client, tokenizer-only fetch, FP16-mirror selection for the default id, offline cache inspection (`cache_info`, generic `cache_info_files`), embedding registry (`ModelSpec`) + task registry (`TaskSpec`: rerank/decide) + speech registry (`SpeechSpec`, `ArtifactSet`), registration overlay |
| `error` | anyhow-based error plumbing (`ort` errors stringified at boundaries) |
| `diag` | runtime locator (`locate_runtime`, `ort_library_in_package`, since 0.15) and runtime inventory — `ORT_DYLIB_PATH` value, venv installs, CUDA DLLs, usability probe (`runtime_info`, `prepare_cuda_dirs`, `save_runtime_info`, `configure_runtime`) |
| `jina` | `JinaV5` + `TokenizerHandle` (Python `Tokenizer`, since 0.14.1) — the frozen embedding contract; the handle serves every tokenizer (Jina, Gemma — verified byte-identical), never just Jina |
| `vision` | `JinaV5Vision` — dynamic-grid vision into text-nano space |
| `gemma` | `GemmaVision` — vision tower + text-tower fusion into Gemma space |
| `rerank` | `Reranker` — cross-encoder scoring (pair seam + `score_long` windowing) |
| `decide` | `Decider` — typed decisions (`Choice`/`Score`, truncate-state-side-first, both label layouts) |
| `laya` | `LayaDecider` — marker-layout contract, fitted temperatures, `predict_long`, binning overlay |
| `decider2b` | `Decider2B` — slot-layout contract (Qwen3.5-2B decoder, parallel executor on CUDA) |
| `tts` | `Supertonic` — Supertonic 3 speech synthesis as registry kind `tts` (four graphs + config, indexer and voice styles, `tts` feature, OpenRAIL-M weights) |

The default (pure-Rust) build is Python-free — no `pyo3` in downstream
trees; the `extension-module` Cargo feature gates the PyO3 bindings and
is enabled only for wheel builds (maturin), the same pattern bobine uses.

`tokenizers` is pinned at `0.21` with `default-features = false` and only
`onig` + `progressbar` (0.17.1). `onig` is mandatory — tokenizers
`compile_error!`s without `onig` or `fancy-regex` — and dropping the
default `esaxx_fast` drops `esaxx-rs/cpp`: with `cpp` on, `esaxx-rs`'s
`build.rs` emits a C++ archive built with `/MT`, which is the `/MT` CRT
mismatch (`LNK2038`) downstream Windows builds hit (okfgraph). With it
off, `esaxx-rs` has no `cc` edge and its build script does nothing; the
pure-Rust `suffix_rs` path serves the only consumer, Unigram training.
Embroider only loads and runs existing tokenizers, so inference and
vectors are untouched.

Since 0.15 the wheel is a Python package (`python/embroider`, maturin
`python-source`) around the native module `embroider._native`. The
package layer holds what is cheaper or only possible in Python:

| Module | Role |
|---|---|
| `_runtime` | `locate_runtime()` wrapper: resolves the `onnxruntime` package folder with `find_spec` (never importing it), calls the Rust locator, sets `ORT_DYLIB_PATH` through `os.environ`; runs once on `import embroider` |
| `_models` | `open(kind, id, **options)` → `Model` (the native model, every call falls through, plus `describe()`, `space`, `tokenize()`); `space_id`, `resolved_revision` (the snapshot sha via `cache_info`), `OPEN_KWARGS` |
| `_image` | `prepare_image(data, model_id)` — decode + bicubic resize to the vision slot's grid (Pillow, `embroider[image]`) |
| `_systemone` | question validation and answer shaping for the `/v1/systemone` route |
| `serve` | `python -m embroider.serve` — one model of any kind over HTTP ([serve.md](serve.md)) |

Every public name stays importable from `embroider`.

## Using embroider without Jina

The policy layer is model-agnostic — bobine uses it for converter models
(RapidOCR, layout, tables, formulas) without ever touching `JinaV5`.
The recipe, in full (reference implementation: bobine's
`engine::session_builder`):

```rust
let builder = ort::session::Session::builder()?;
let tuned = embroider::SessionPolicy::ort_defaults().apply(builder)?;
let session = embroider::apply_providers(tuned, providers)?.commit_from_file(path)?;
```

plus `embroider::cuda_available()` for the auto-GPU decision and
`embroider::report()` for the which-binary-serves-what diagnostic.

The boundary is deliberate:

| embroider owns | Consumer owns |
|---|---|
| Session tuning (`SessionPolicy`), provider fallback (`apply_providers`), CUDA probe, dylib report, `owner/name` parsing | Model fetch (own HF client, own repo constants), preprocessing, IO wiring, decoding |

Generic fetch + session-build helpers (a model-agnostic "N files from
repo R" to complement the Jina-shaped acquisition) are a natural
future addition — additive, no contract risk. Inference itself stays
with the consumer by design.

## Runtime discovery

`ort` loads dynamically (`load-dynamic`, same pin as bobine:
`2.0.0-rc.13`). Resolution order: `ORT_DYLIB_PATH` first (user override
always wins), else the pip-installed `onnxruntime`/`onnxruntime-gpu`
build when unset, so bobine, embroider and okfgraph share **one** ORT
binary — no version/CUDA drift between ingest and import.

Since 0.15 one locator does this for every consumer:
`diag::locate_runtime` (Python `embroider.locate_runtime()`) finds the
pip build in its package's `capi` folder on Windows, Linux and macOS,
names the distribution and version from its dist-info, sets
`ORT_DYLIB_PATH` when unset, and returns `{dylib, source, version}`
(`source` = `env`, `pip:<dist>` or `os`). It runs before ort's first
touch — every open, CPU included, and every `runtime_info()` — so a CPU
session no longer picks up a stray `onnxruntime.dll` from `PATH`. It
replaces the Windows-only, CUDA-only `best_ort_dylib`, and okfgraph 0.13
delegates to it (`locate_ort_runtime()`); bobine can call the Rust
function directly.

Since 0.14.0 the loader path is self-servicing: before the first CUDA
session, `embroider` prepends the venv's NVIDIA wheel directories, the
`onnxruntime` capi dirs, and the system CUDA/cuDNN roots to `PATH`
when missing, and delivers the venv's best dylib via `ORT_DYLIB_PATH`
only when unset — a fresh process no longer depends on ambient `PATH`
for `cudnn64_9.dll`, and an explicit pin still wins. Exposed as
`embroider.prepare_cuda_runtime()` (idempotent, never throws) and
`embroider::prepare_cuda_dirs()` on the Rust side; the same dirs stay
listed in `runtime_info()["load_dirs"]`.

`ORT_DYLIB_PATH` is first-touch: the dylib binds on first `open()`
(the probe counts), so set it before anything opens a session — even
`runtime_info()`'s probe counts as a first touch. The venv scan follows
`VIRTUAL_ENV` with a `sys.prefix` fallback (unset = installs unknown, the
probe fields still report); duplicate spellings of one venv (`Lib/` vs
`lib/`) list once. Report keys are stable (`ort_dylib`,
`ort_dylib_exists`, `ort_problem`, `sibling_provider_dlls`, `cuda_usable`,
`ort_installs`, `cuda_runtime_dlls`, `load_dirs`, `virtual_env`).

**Pitfall: stale `onnxruntime.dll` on Windows.** Windows boxes can carry
a stale `C:\Windows\System32\onnxruntime.dll` (v1.17.1 in the wild). With
`ORT_DYLIB_PATH` unset and no pip install, it is the one that is found.
Every open checks the library in `probe::load_runtime` before `ort` sees
it (a failed load leaves `ort` in a broken state) and refuses it with an
error naming the file, its version and the oldest that
works; `runtime_info()["ort_problem"]` holds the same text, and a failed
check is not remembered, so `configure_runtime` can correct the path in
the same process. Point `ORT_DYLIB_PATH` at
a modern build — e.g. the venv's `onnxruntime/capi/onnxruntime.dll`.
Same pitfall bobine documents in its `docs/benchmarks.md`.

## Session and threading policy (measured)

Tuning is `Level3`, intra = physical-cores/2, inter = 1 — kept because
it measured fastest, not because it was inherited. Reference box:
Windows, 32 logical cores, CPU-only ORT 1.29, warm model cache, best-of-5
reps on 4 fixed docs (short → ~400 tokens):

| Config | Session cold open | `encode_batch` (4 docs) | Notes |
|---|---|---|---|
| Level3, intra=16, inter=1 (**current**) | 4.7 s | **375 ms** | kept |
| Level1, intra=16, inter=1 | 5.5 s | 433 ms (+15%) | slower *and* bit-different vectors |
| Level3, intra=32, inter=1 | 4.5 s | 411 ms (+10%) | full-logical loses to phys/2 (SMT contention) |
| 4× `encode_one` vs 1× `encode_batch` | — | 389 vs 375 ms | one boundary crossing saves ~3%; sequential stays |
| Tokenizer-only cold open | 0.5 s | — | 9× cheaper than session open; budgeted reads stay cold |

Consequences:

- **Do not mix tuning in one index.** Level1 vs Level3 fuse the graph
  differently — bits differ (hashes diverged at 1e-8 formatting). Same
  model + same build + same tuning, or re-embed.
- **Sequential batching stays.** Padded batching would waste attention
  on variable-length docs to save ~14 ms of boundary overhead — not
  worth the numerics risk.

`SessionPolicy::ort_defaults()` exists for consumers (bobine's
converter-model sessions) that never tuned — policy is data, never a
forced default. Re-measure on new hardware/ORT before changing policy.

The one exception is Decider-2B on CUDA: the sequential planner aliases
a shape buffer on that graph (ORT #4829 class — a chunk-scan Reshape
reads a zeroed dim and fails on the first batch), the C-level
`enable_mem_reuse=false` is unreachable from the C API, and an explicit
`inter_op_num_threads=1` re-triggers it — all probed. So
`SessionPolicy::decider2b` runs the parallel executor with default
thread pools, and the CUDA e2e leg gates that switch.

`SessionPolicy::tts()` is the mirror image, and equally deliberate: Level3,
intra = every logical core, inter = 1, sequential executor. Speech is
repeated single-sample runs over large conv graphs, where latency is the
whole metric; the vector estimator is re-entered once per flow-matching
step (eight by default) on one shape, so the parallel executor's per-run
scheduling change — the ORT #4829 workaround Decider-2B needs — buys
nothing and costs a re-planned graph per step. First-cut numbers, not a
benchmark table: retune here, not in callers, if RTF ever matters more.

## The frozen contract

One pipeline per model: task prefix → tokenize → ONNX forward →
pooling → L2 → Matryoshka truncate → re-normalise.

- **Pooling and prompts are per-model.** Jina ids use last-token
  pooling with `Query:`/`Document:` prefixes; `google/embeddinggemma-2`
  uses mean pooling with Gemma prompts (`task: search result | query:`
  / `title: none | text:`). Swapped prefixes silently fork the space.
- **Session IO is discovered at load.** `input_ids` + `attention_mask`
  (int64) required; `token_type_ids` fed only if declared (v5's export
  doesn't declare it — where generic runners fail). Embedding output
  prefers `last_hidden_state`; rerank reads `logits` (`[B,1]`).
- **Pooling takes the last attended token** (`mask_sum - 1`, clamped
  ≥ 0).
- **`truncate_dim`** validated 32–1024 with a warning off the
  Matryoshka ladder (nano tops at 768). **`max_length`** validated
  1..=32768 (`None` = 8192 compat default; `MAX_LENGTH` /
  `MODEL_MAX_TOKENS` are exposed for the caller's window guard).
  Same (text, `max_length`) → same vector; short inputs are bit-identical
  at any limit, while longer inputs change once the old truncation lifts.
  A 32K-token forward is O(n²) memory — size the limit to the machine.
- **Batch encoding is sequential by design** (padded batches waste
  attention compute on variable-length docs). The GIL is released
  during encode. A failed `open()` is cached and re-raised — config
  errors fail fast once. `count_tokens()` reports true length through a
  truncation-free handle (shared helper with JinaV5; Python `Tokenizer`
  since 0.14.1, formerly `JinaTokenizer` — the old name still resolves with a
  `DeprecationWarning`); internal tokenize
  matches `tokenizer.encode(t, add_special_tokens=False)` — no
  transformers anywhere in the runtime path.
- **Vision slots** run one image per call (`seq = patches/4 + 15`,
  ≤1295 tokens). Jina: dynamic-grid graph, six inputs
  (`input_ids`/`attention_mask` int64, `pixel_values` float32,
  `vision_pos_ids`/`interp_indices` int64, `interp_weights` float32),
  host-computed grid tensors bit-identical to transformers
  (fixture-pinned); output `sentence_embedding` float32 `[1,768]`, then
  the same L2 → truncate → re-normalise as text. Every encode re-checks
  `seq == image_tokens + 15`, so a wrong tokenizer fails loudly instead
  of shifting the space.
  Gemma: vision tower (`pixel_values` + `pixel_position_ids` in,
  `image_features` out) fused through the text tower with framing ids
  and the native `sentence_embedding` head; host math ports the
  transformers processor exactly (multiples of 48, /255, patch 16,
  `[col,row]` positions, `[-1,-1]` pad). Explicit fp16-on-CPU is an
  error in both slots — the Jina graph stalls, the Gemma tower NaNs.
- **Decide slots** truncate state-side-first in both label layouts
  (text-first small-v1.0, labels-first v4-edge); options are the
  question and are never cut. Concatenation is manual id stitching, not
  the pair-tokenizer `OnlySecond` pattern — which would cut the wrong
  side. Laya collates marker columns to `max(kmax, 2)` (the exported
  head takes `topk(2)`); decode is `logits/t → softmax → unpermute →
  per-type shape` in float64, cast at the boundary; fitted per-bucket
  temperatures clamp to [0.5, 5.0] with queryable rejections.
  `option_order` must be an exact permutation — a silent misindex would
  attach probabilities to the wrong options.

## Engine serving notes

- **Rerank.** `score_long` slides windows (default: session cap, 50%-
  overlap steps) with MaxP aggregation; chunk planning is pure and
  weight-free unit-tested, and single-window inputs score exactly like
  `score_one` (e2e-pinned ≤1e-6). CUDA is opportunistic (~1.5x at batch,
  worse at b1 — short forwards are overhead-bound).
- **Decide.** `Choice` is single-label softmax; `Score` is multi-label
  sigmoid, native and unthresholded. `Noul` is declared but
  loud-unsupported on GLiClass graphs. Temperature is identity — the
  calibration lives in the v4 graph, not the port.
- **Laya.** `predict_long` scans states past the cap: token windows
  (default `max(64, max_len - head_max_len - 8)` — the checkpoint's own
  state budget — clamped to the room the questions leave, 50%-overlap
  steps), one shared session run for all windows, per-type aggregation
  (noul: strongest P(true); choice/score: most-confident window). It
  returns the deciding window's decision plus its token span — that
  window's numbers, not calibrated document numbers. A `BinningMap`
  overlay remaps `answer_confidence` for fitted buckets; no checkpoint
  ships one.
- **Decider-2B.** Lettered choices (`(A) …`, one label token each past
  10 options) with a trailing `Answer: (` slot scored over the 255
  label ids; score questions become one yes/no row per level (isolated
  fit). Noul carries BOTH criteria (`yes:` / `no:`). CPU is slow-tier
  (~1.5–2 s/row); CUDA runs the parallel executor (see above).
- **Speech.** Four graphs in fixed order — duration predictor → text
  encoder → vector estimator → vocoder — over raw text: NFKD and symbol
  normalisation, `<lang>…</lang>` wrapping, then character-counted
  chunking (300 chars, 120 for Korean and Japanese), because the duration
  predictor's limit is character-based and scripts differ. Each chunk runs
  `steps` flow-matching updates (8 by default) and is joined with
  `silence_secs`. The sample rate is read from the model's own
  `onnx/tts.json` (44.1 kHz for the shipped weights), never a constant in
  code. `synthesize_streaming` emits each chunk instead of buffering, and
  the concatenation equals `synthesize` — unit-pinned rather than
  golden-pinned: there is no torch replica to diff against (the reference
  is the vendor's own port), so the e2e gates boring properties instead —
  44.1 kHz, finite samples in `[-1, 1]`, non-silent peak/RMS, plausible
  duration — and prints RTF for the record. No phonemizer, no
  `espeak-ng`, no GPL link: unicode characters are indexed directly
  (`onnx/unicode_indexer.json`), and speaker identity is two conditioning
  tensors (`style_ttl` `[1, 50, 256]`, `style_dp` `[1, 8, 16]`) read from
  a voice-style JSON — no separate speaker-embedding graph. The vendor
  graph can condition on several styles at once; this crate is
  single-speaker by contract and refuses a batch loudly rather than
  silently taking the first row.

## Registry and precision design

Builtins are frozen `&'static` specs (embedding `ModelSpec`, task
`TaskSpec`); callers register new models under known kinds without a
source change (`register_task` / `register_model`, or
`load_registry_file`). Rules: ids must be `owner/name`; builtin and
duplicate ids are refused loudly (mirrors take their own ids); unlisted
precision tiers fall back to fp32; `Auto` never resolves to a
caller-supplied non-fp32 tier — serving unmeasured weights takes two
explicit actions (register the tier, request it by name), and `open()`
warns with the entry's `registered_from` attribution. Every builtin
artifact pins its revision (commit SHA, verified by unit test); the
caller revision always wins. New *input contracts* stay code — a new
kind needs a Rust loader (see
[model-registry-record.md](model-registry-record.md) layer 2).

Precision policy: `auto` follows the landed device (CUDA→FP16,
CPU→FP32). Explicit fp16-on-CPU warns for text, errors for vision.
`q8` (weight-only int8, activations fp32) is an explicit deployment
choice wherever listed — decider-2b, v4-edge, all three Laya, both
rerankers; GLiClass-small failed the 0-flip gate and stays fp32-only.
Embeddings never take int8/int4 (quant shifts the vector space — needs
retrieval re-eval, not parity); fp16 mirrors ship for CUDA serving only,
parity-gated.

`precision` reports the weights that loaded, not the request (0.15). A
request for a tier the model doesn't ship (an fp16 Laya, an int8
decider-2b, any q8 embed) falls back to the fp32 artifact, and every
model class reads `fp32` there (`task_artifact_precision` /
`model_artifact_precision`).

Speech needed a second artifact shape. Every other model is one graph plus
its sidecar, which `Artifact` describes; a speech model is four graphs
(duration predictor, text encoder, vector estimator, vocoder),
`onnx/tts.json`, the unicode indexer and ten `voice_styles/*.json` — and
its int8 tier takes only two of those files from the quantized export and
the rest from the fp32 mirror, because the export's other copies are
byte-identical. `ArtifactSet` is that bundle: a pinned list of `SetFile`s,
each naming its own repo, revision and in-repo path, plus the source the
lazily fetched voices come from. `SpeechSpec` pairs one fp32 set with an
optional int8 set and the byte-identical mirror fallbacks, and
`resolve_speech` hands every set back at once so `open()` can mix them.
`speech_artifact_precision` is where the tier resolves: `Auto`, `Fp16`
and `Q8` all read as `Fp32` (speech has no fp16 or q8 tier, and no
device-dependent one either), while `Int8` survives only when the spec
lists an int8 bundle — otherwise the request reads as the fp32 that
loaded, with a stderr warning. An unknown id takes the legacy path: the
id *is* the repo, holding `onnx/` + `voice_styles/` at fp32, `measured`
false.

## Identity and serving (0.15)

`Model.describe()` names what actually runs: model id, kind, engine
version, wire contract, the resolved snapshot sha, the landed device and
precision, width, ladder and max length. For embed and vision models it
adds `space`:

```
embroider/<model>@<sha>:<precision>:<dim>:<max_length>:<tuning>:v1
```

Equal `space`, identical vectors — the rule consumers pin a vector
index on. The last field is `VECTOR_CONTRACT`, not the release: it
changes only when vectors do, so a release that leaves vectors alone
keeps every index valid. Because precision is the landed one, `space`
matches the vectors' real space even after a tier fallback.

Speech is the kind without a vector space: `describe()` carries the usual
identity plus `max_chars` (300) and no `space`, because there is nothing
to pin — an int8 build is a fidelity choice, not a different vector
algebra, so no consumer holds an index that could be invalidated. Its
route is `POST /v1/audio/speech`, one `audio/wav` clip per request;
`/tokenize` does not apply to it.

`python -m embroider.serve` puts one model of any kind behind HTTP in
the llama.cpp shapes (`/v1/embeddings` with `task`,
`/v1/images/embeddings`, `/v1/rerank`, `/v1/systemone`,
`/v1/audio/speech`, `/tokenize`, `/v1/models`). `GET /v1/models` returns the `describe()` identity, so a
client can tell an embroider host from any other OpenAI-shaped server
and pin the same `space` it would in process. The host applies the
model's own prompts; clients send `task`, never prefixes. Measured: a
hosted model's vectors equal the in-process model's at `abs=0` across
processes on CPU (`tests/test_serve_live.py`). Routes and payloads:
[serve.md](serve.md).

## Conformance and testing philosophy

Goldens are the contract proof. The fixture inventory:

- `fixtures/golden_jina_v5_text_small.json` — 12 vectors (4 texts ×
  Query/Document × dims 64/512) + exact token counts, generated with
  embroider 0.1.3 / onnxruntime 1.29.0 CPU, byte-identical green on
  1.31.1. Unchanged by 0.1.4 (`max_length`) and 0.1.5 (`precision`,
  `cpu_arena`) for short inputs at defaults. Assert live vectors at
  `abs=1e-6`.
- `fixtures/vision/` — `target_sizes.json`, `host_tensors.json`,
  `pixel_cases.json` (from the spike's verified `grid.py`); the Rust
  port asserts bitwise equality on all 31 grids and the pixel pipeline
  on 3 cases. `fixtures/vision/e2e/` (5 real figures + torch goldens)
  backs the ignored end-to-end parity test (cos ≥ 0.9999 fp32 /
  ≥ 0.999 fp16).
- `fixtures/golden_rerank_{minilm,mmarco}.json` — torch parity
  2.9e-6/7.7e-6 at pinned revisions; re-recorded from 1.29.0 at 0.13.0
  (max drift 2.9e-6). The ignored e2e asserts goldens plus
  per-language relevant-beats-irrelevant, single-window equivalence,
  MaxP sanity, and validation order.
- `fixtures/golden_decide_gliclass_{small,v4edge}.json` — small abs
  1e-6, v4 abs 0.03 (the embedded calibrator accumulates kernel-order
  drift); exact-match labels; B0 torch probes exact (small) / Δ 0.028
  (v4). The ignored e2e asserts goldens plus the layout proof per
  recipe.
- `fixtures/golden_laya_td.json` — agent-built rows + raw float64
  reference decode, 7 cases incl. permutation, solo, and relevance
  probes; ignored e2e asserts exact input-id + marker equality and 1e-6
  on every number.
- `fixtures/golden_decider2b.json` — 8 cases incl. the 12-option wide
  path and a mixed multi batch; exact input ids and 5e-4 answers on CPU
  *and* CUDA (the CUDA leg gates the executor switch).
- `fixtures/gemmavision/` — sentence-transformers references for 3
  figures; ignored e2e asserts cos = 1.0 fp32 CPU/CUDA and fp16 CUDA
  plus a cross-modal rank pin.

Regenerate only on an intentional contract change — which is a new minor version
plus a re-index-everything notice. ## Consumers

- **okfgraph** holds a lazy proxy: construction validates the wheel
  import and device string eagerly, but the session opens on the first
  real encode — PPR search, budgeted reads, diff, and doctor stay cold.
  It vendors the goldens and asserts live vectors (`test_parity.py`),
  reports cache state through `model_info()` (over `cache_info`), and
  routes local files through `OKFRouter(model_path=..., tokenizer_path=...)`
  (both or neither; missing files raise `FileNotFoundError`).
- **bobine** builds its own converter-model sessions from
  `SessionPolicy::ort_defaults()` + `apply_providers` + `cuda_available()`
  + `report()` — never touching the loaders — and reports cache state
  through `cache_info_files` (its `model_status()`). Sharing runtime
  policy never means sharing one inference session.

Releases are immutable: the tag must
equal both version files, and `embroider` publishes before consumers
move their pins.

Rust unit tests (111, pure — no network, no dylib, no tokenizer file)
cover device/precision parsing, precision-follows-device resolution,
FP16-mirror selection, model-id parsing, the provider matrix, task-prefix
idempotence, the L2 → truncate → re-normalise math, contract constants,
`open()`/`open_files()` validation firing before I/O (dims, `max_length`),
offline cache inspection (registry artifact resolution, fake-cache
hit/partial/full miss, `auto`/bad-id refusal; the Gemma entry incl.
contract, fp32/fp16 artifacts, mirror revision, prompt/mean-pool
selection; generic `cache_info_files` required/optional semantics, pinned
revision, delegation parity), the vision registry entry, the resize
contract (incl. banker's rounding and aspect rejection), host tensors
bit-identical on all 31 grids, the pixel pipeline bit-identical on 3
cases, and the vision fp16-on-CPU refusal. Python
parity lives with okfgraph (`tests/test_parity.py`, slow): Rust output
against a numpy/transformers replication at ≤ 1e-5.

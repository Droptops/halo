# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `mistral-small-4-data-processing-cpu16`
- Best-use tracks: none
- Team lead: `@Droptops`
- Branch of the public fork that holds the final code: `opt-mistral`
- Public writeup: <https://huggingface.co/spaces/Droptops/halo-opt-mistral-writeup>

## What changed and why

Profiling stock Halo 1.3.0 (`2edfc96f2051`) on `mistral-small-4-data-processing-cpu16` (100,000 FineWeb-Edu rows, 16 pinned CPUs) showed that end-to-end wall time (`25.696 s` on H200 / Intel Xeon Platinum 8488C; `29.077 s` on AMD EPYC 7R13) was dominated by Python/Arrow orchestration rather than BPE math: multiprocess Arrow cache rewrites on Parquet ingest, 16-worker `datasets.map` IPC and Arrow↔Python conversion, a separate multiprocess TRL packing pass, redundant single-threaded Python `json.load()` of the 17 MB `tokenizer.json` inside `transformers` (triggering a Gen-2 GC pause), double `O(|V|)` Rust `get_vocab_size(True)` HashMap cloning, and single-threaded Arrow buffer copying and `attention_mask` allocation.

We added a self-contained, zero-dependency modular C99 + pthreads backend under `halo/data/preprocessed/` (`byte_bpe_common.h`, `byte_bpe_json.c`, `byte_bpe_encode.c`, `byte_bpe_pack.c`, `byte_bpe_parquet.c`, `byte_bpe_tables.py`, `byte_bpe.py`) with a surgical diff of **`+95 / -7` lines across 4 existing Halo files** (`prepare_dataset_tool.py`, `loading.py`, `preparation.py`, `tokenization.py`) and zero modifications under `scripts/benchmarks/reference/` or `tests/common/`:

- **Parallel ephemeral C99 compilation & direct JSON build:** Compiles 4 small C99 units in parallel (`-O2 -march=native` with `-O2` fallback) into an ephemeral `tempfile.TemporaryDirectory()` per launch, unlinking immediately after `dlopen` (zero repo/disk cache, `1.02×` cold warm-up ratio). Builds vocab/merge/added-token tables directly from `tokenizer.json` and computes exact `|vocab ∪ added|` for `tokenizer_vocab_size()`.
- **Exact byte-level BPE + fused TRL BFD packing:** Compressed Unicode 16.0 lexers (Tekken, o200k, cl100k, Qwen, whole-ByteLevel), 16-byte inline `VocabSlot`, `memchr` added-token pre-filter, exact C99 `LeftmostLongest` added-token splitting, exact HF `Word::merge_all`, and fused segment-tree TRL `_pack_bfd` (`bfd` / `bfd_split`) inside 16 pthreads.
- **Overlapped I/O, fast `AutoTokenizer` header load & zero-copy Arrow:** Pre-extracts `<256 KiB` `added_tokens_decoder` header to bypass `transformers`'s full 17 MB Python JSON parse, overlaps multithreaded Snappy Parquet decoding with tokenizer loading, and exposes worker buffers directly to PyArrow via `pa.foreign_buffer` chunked arrays plus a single shared `ones` slab for `attention_mask`.
- **Correctness & clean fallback:** Verifies live startup parity probes against HF `backend_tokenizer` before every run and transparently falls back to stock Halo for unsupported tokenizers, codecs, or compiler-free environments.

## Result

Measured inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on Hugging Face Jobs `h200` (**1× NVIDIA H200 141 GB**, Intel Xeon Platinum 8488C, 16 pinned CPUs `0-15`, 3 interleaved repeats + 1 discarded warm-up per side, `HF_TOKEN` and `GH_TOKEN` unset, Job `6b12400feac0109646ad3ff4`, commit `1a82fc8f8026` vs base `2edfc96f2051`; raw H200 artifacts committed under `competition/opt-mistral/artifacts/`).

- **Primary on H200 (`mistral-small-4-data-processing-cpu16`):** **`3,891.7 → 75,815.0 rows/s` (`19.481×`, `+1848.1%`, `25.696 s → 1.319 s`)** — bit-exact `content_sha256: 89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6` across all 100,000 docs (22,345 packed rows, 91,192,682 packed tokens); median stages `load 0.808 s` + `tokenize & pack 0.328 s` + `write 0.182 s`; `cpu_share 0.39 / 0.39` (tree / cgroup); `cold_launches 1.02`; `whole_launch` margin `+15.82 s`.
- **Companion on H200 (`mistral-small-4-tokenization-cpu16`):** **`4,294,182.8 → 96,005,264.6 text-tokens/s` (`22.357×`, `+2135.7%`, `24.368 s → 1.090 s`, peak `101.55M tok/s`)** — bit-exact `content_sha256: 2302182d59ddcbff38381957cfbe464e72e473f94ac58835da16a0c783154a82` across all 100,000 docs (104,641,091 raw tokens); `cpu_share 0.49 / 0.49`; `cold_launches 0.96`; `whole_launch` margin `+16.34 s`.
- **Secondary cross-CPU verification (AMD EPYC 7R13, HF Jobs `cpu-performance`, Job `6b1236a29a452457e186aa11`):** **`22.681×`** data processing (`3,439.1 → 78,003.1 rows/s`, `29.077 s → 1.282 s`) and **`24.875×`** tokenization (`3,782,050.4 → 94,079,262.7 text-tokens/s`, `27.668 s → 1.112 s`), bit-exact same digests.
- **Fresh-clone `run.command` & stock-container H200 `pytest`:** In HF Job `6b123f2eeac0109646ad3f16` (empty `HF_HOME`, zero tokens), both cold `compare.py measure` invocations completed and logged matching `batch_digests_sha256: d3ff5e013d17733f17fa7857e9d5b786303d4af0665f0ace9ef23801cd9d92ae` on head (`56 s`, `73,206.4 rows/s`) and base (`81 s`, `3,917.9 rows/s`); that job exited with status 1 (`ERROR`) in its post-run log-parsing snippet after `2>&1 | tee` prefixed the base `REFERENCE_RESULT` line with a stderr tqdm progress bar. The separate official H200 job (`6b12400feac0109646ad3ff4`) exited `COMPLETED` (status 0) across both 3-repeat `compare.py run` rows and all 11 stock-container suites: **`198 passed, 10 skipped` (uncached Qwen3/GLM), `900 subtests passed, 0 failures`**; `modified: False`, `kit_modified: False`.

Official H200 `compare.py report` blocks:

```yaml
mistral-small-4-data-processing-cpu16: base 2edfc96f2051, head 1a82fc8f8026
CPU only: 16 map workers on CPUs 0-15
point                          base rows/s         head rows/s  speedup  checks
whole sample                       3,891.7            75,815.0   19.481  inputs ok, batch_digests ok, cold_launches ok, whole_launch ok
gain (geometric mean over 1 of 1 points): 19.481 (+1848.1%, 1 points outside noise)

result:
  metric: rows per second over the whole pinned text sample, on 16 pinned CPUs
  unit: rows/s
  repeats: 3
  baseline: 3891.7
  value: 75815.0
  conditions: 'reference row mistral-small-4-data-processing-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16
    map workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved
    repeats per side, base 2edfc96f20515d17341b90bbee25ac3186076df2, gain 19.4814 (+1848.14%): the geometric mean of the speedups
    of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every
    repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head and the
    head''s warm-up launch: whole sample 41.9/17.8, 17.6. Seconds the head''s median saves in the clock and from launch to
    exit: whole sample 24.4/24.1. The head''s warm-up launch in the clock over its measured median: whole sample 1.02. CPU
    seconds in the clock per pinned CPU and second, the median base/head: whole sample 0.70/0.39 by process tree, 0.70/0.39
    by cgroup.'
  points:
  - label: whole sample
    baseline: 3891.7
    value: 75815.0
```

```yaml
mistral-small-4-tokenization-cpu16: base 2edfc96f2051, head 1a82fc8f8026
CPU only: 16 map workers on CPUs 0-15
point                   base text-tokens/s  head text-tokens/s  speedup  checks
whole sample                   4,294,182.8        96,005,264.6   22.357  inputs ok, batch_digests ok, cold_launches ok, whole_launch ok
gain (geometric mean over 1 of 1 points): 22.357 (+2135.7%, 1 points outside noise)

result:
  metric: text-tokens per second over the whole pinned text sample, on 16 pinned CPUs
  unit: text-tokens/s
  repeats: 3
  baseline: 4294182.8
  value: 96005264.6
  conditions: 'reference row mistral-small-4-tokenization-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map
    workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved
    repeats per side, base 2edfc96f20515d17341b90bbee25ac3186076df2, gain 22.3571 (+2135.71%): the geometric mean of the speedups
    of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every
    repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head and the
    head''s warm-up launch: whole sample 41.4/17.6, 17.3. Seconds the head''s median saves in the clock and from launch to
    exit: whole sample 23.3/23.8. The head''s warm-up launch in the clock over its measured median: whole sample 0.96. CPU
    seconds in the clock per pinned CPU and second, the median base/head: whole sample 0.73/0.49 by process tree, 0.73/0.49
    by cgroup.'
  points:
  - label: whole sample
    baseline: 4294182.8
    value: 96005264.6
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Measured on 1× `H200` (`run.gpus: 1` per the Halo manifest rule for CPU reference rows; uses 16 pinned CPUs and no GPU compute) inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with zero tokens; takes ~2 minutes cold from an empty scratch root and HF cache (56 s on head, 81 s on base).

## What it builds on

Nothing (original zero-dependency C99 + Python code built directly on Halo 1.3.0 and stock container dependencies).

## Limits

Accelerates offline raw-text dataset preparation (`--mode text --tokenizer_backend hf`, without completion masking) for byte-level BPE tokenizers with `normalizer: null` and supported pre-tokenizers (Tekken, o200k, cl100k, Qwen, whole-ByteLevel) when a POSIX C99 compiler (`gcc` or `cc`) is available; chat-templated SFT, VLM preprocessing, SentencePiece/Metaspace (Gemma), NFC-normalized, byte-fallback, affix, or dropout tokenizers, and compiler-free or non-POSIX environments transparently fall back to Halo's existing HF/PyArrow path. Direct parallel Snappy/uncompressed Parquet decoding covers local flat string-column `.parquet` files up to 2 GiB; larger files, other codecs (e.g. zstd), S3, or Hub datasets fall back to Halo's standard loaders. Measured on an NVIDIA H200 host (Intel Xeon Platinum 8488C, 16 pinned CPUs) with secondary cross-CPU verification on AMD EPYC 7R13 and ARM64 (NVIDIA GB10 Grace).

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-02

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

Profiling stock Halo 1.3.0 (`2edfc96f2051`) on `mistral-small-4-data-processing-cpu16` (100,000 FineWeb-Edu rows, 16 pinned CPUs, 29.077 s median) showed that wall-clock time was dominated by Python/Arrow orchestration rather than BPE math: multiprocess Arrow cache rewrites on Parquet ingest, 16-worker `datasets.map` IPC and Arrow↔Python conversion, a separate multiprocess TRL packing pass, redundant single-threaded Python `json.load()` of the 17 MB `tokenizer.json` inside `transformers` (triggering a Gen-2 GC pause), double `O(|V|)` Rust `get_vocab_size(True)` HashMap cloning, and single-threaded Arrow buffer copying and `attention_mask` allocation.

We added a self-contained, zero-dependency modular C99 + pthreads backend under `halo/data/preprocessed/` (`byte_bpe_common.h`, `byte_bpe_json.c`, `byte_bpe_encode.c`, `byte_bpe_pack.c`, `byte_bpe_parquet.c`, `byte_bpe_tables.py`, `byte_bpe.py`) with a surgical diff of **`+95 / -7` lines across 4 existing Halo files** (`prepare_dataset_tool.py`, `loading.py`, `preparation.py`, `tokenization.py`) and zero modifications under `scripts/benchmarks/reference/` or `tests/common/`:

- **Parallel ephemeral C99 compilation & direct JSON build:** Compiles 4 small C99 units in parallel (`-O2 -march=native` with `-O2` fallback) into an ephemeral `tempfile.TemporaryDirectory()` per launch, unlinking immediately after `dlopen` (zero repo/disk cache, `0.99×` cold warm-up ratio). Builds vocab/merge/added-token tables directly from `tokenizer.json` and computes exact `|vocab ∪ added|` for `tokenizer_vocab_size()`.
- **Exact byte-level BPE + fused TRL BFD packing:** Compressed Unicode 16.0 lexers (Tekken, o200k, cl100k, Qwen, whole-ByteLevel), 16-byte inline `VocabSlot`, `memchr` added-token pre-filter, exact C99 `LeftmostLongest` added-token splitting, exact HF `Word::merge_all`, and fused segment-tree TRL `_pack_bfd` (`bfd` / `bfd_split`) inside 16 pthreads.
- **Overlapped I/O, fast `AutoTokenizer` header load & zero-copy Arrow:** Pre-extracts `<256 KiB` `added_tokens_decoder` header to bypass `transformers`'s full 17 MB Python JSON parse, overlaps multithreaded Snappy Parquet decoding with tokenizer loading, and exposes worker buffers directly to PyArrow via `pa.foreign_buffer` chunked arrays plus a single shared `ones` slab for `attention_mask`.
- **Correctness & clean fallback:** Verifies live startup parity probes against HF `backend_tokenizer` before every run and transparently falls back to stock Halo for unsupported tokenizers, codecs, or compiler-free environments.

## Result

Measured inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on Hugging Face Jobs `cpu-performance` (AMD EPYC 7R13, 16 pinned physical CPUs `0-15`, 3 interleaved repeats + 1 discarded warm-up per side, Job `6b1236a29a452457e186aa11`, commit `e3922f5c798e` vs base `2edfc96f2051`; raw artifacts committed under `competition/opt-mistral/artifacts/`).

- **Primary (`mistral-small-4-data-processing-cpu16`):** **`3,439.1 → 78,003.1 rows/s` (`22.681×`, `+2168.1%`, `29.077 s → 1.282 s`)** — bit-exact `content_sha256: 89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6` across all 100,000 docs (22,345 packed rows, 91,192,682 packed tokens); median stages `load 0.791 s` + `tokenize & pack 0.336 s` + `write 0.156 s`; `cpu_share 0.39 / 0.39` (tree / cgroup); `cold_launches 0.99`; `whole_launch` margin `+17.45 s`.
- **Companion (`mistral-small-4-tokenization-cpu16`):** **`3,782,050.4 → 94,079,262.7 text-tokens/s` (`24.875×`, `+2387.5%`, `27.668 s → 1.112 s`)** — bit-exact `content_sha256: 2302182d59ddcbff38381957cfbe464e72e473f94ac58835da16a0c783154a82` across all 100,000 docs (104,641,091 raw tokens); `cpu_share 0.48 / 0.48`; `cold_launches 0.96`; `whole_launch` margin `+17.58 s`.
- **Stock-container test suite (`pytest`, 11 suites including 39 new C99/fallback tests, benchmark kit, and import/module conventions):** **`198 passed, 10 skipped` (uncached Qwen3/GLM), `900 subtests passed, 0 failures`**; `modified: False`, `kit_modified: False`.

Official `compare.py report` blocks:

```yaml
mistral-small-4-data-processing-cpu16: base 2edfc96f2051, head e3922f5c798e
CPU only: 16 map workers on CPUs 0-15
point                          base rows/s         head rows/s  speedup  checks
whole sample                       3,439.1            78,003.1   22.681  inputs ok, batch_digests ok, cold_launches ok, whole_launch ok
gain (geometric mean over 1 of 1 points): 22.681 (+2168.1%, 1 points outside noise)

result:
  metric: rows per second over the whole pinned text sample, on 16 pinned CPUs
  unit: rows/s
  repeats: 3
  baseline: 3439.1
  value: 78003.1
  conditions: 'reference row mistral-small-4-data-processing-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16
    map workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved
    repeats per side, base 2edfc96f20515d17341b90bbee25ac3186076df2, gain 22.6810 (+2168.10%): the geometric mean of the speedups
    of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every
    repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head and the
    head''s warm-up launch: whole sample 45.1/16.8, 16.8. Seconds the head''s median saves in the clock and from launch to
    exit: whole sample 27.8/28.3. The head''s warm-up launch in the clock over its measured median: whole sample 0.99. CPU
    seconds in the clock per pinned CPU and second, the median base/head: whole sample 0.75/0.39 by process tree, 0.75/0.39
    by cgroup.'
  points:
  - label: whole sample
    baseline: 3439.1
    value: 78003.1
```

```yaml
mistral-small-4-tokenization-cpu16: base 2edfc96f2051, head e3922f5c798e
CPU only: 16 map workers on CPUs 0-15
point                   base text-tokens/s  head text-tokens/s  speedup  checks
whole sample                   3,782,050.4        94,079,262.7   24.875  inputs ok, batch_digests ok, cold_launches ok, whole_launch ok
gain (geometric mean over 1 of 1 points): 24.875 (+2387.5%, 1 points outside noise)

result:
  metric: text-tokens per second over the whole pinned text sample, on 16 pinned CPUs
  unit: text-tokens/s
  repeats: 3
  baseline: 3782050.4
  value: 94079262.7
  conditions: 'reference row mistral-small-4-tokenization-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map
    workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved
    repeats per side, base 2edfc96f20515d17341b90bbee25ac3186076df2, gain 24.8752 (+2387.52%): the geometric mean of the speedups
    of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every
    repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head and the
    head''s warm-up launch: whole sample 44.4/16.9, 16.8. Seconds the head''s median saves in the clock and from launch to
    exit: whole sample 26.6/27.5. The head''s warm-up launch in the clock over its measured median: whole sample 0.96. CPU
    seconds in the clock per pinned CPU and second, the median base/head: whole sample 0.76/0.48 by process tree, 0.76/0.48
    by cgroup.'
  points:
  - label: whole sample
    baseline: 3782050.4
    value: 94079262.7
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Requires 16 CPUs (no GPU required; `run.gpus: 1` per the Halo manifest rule for CPU reference rows) inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; takes ~2 minutes cold including public dataset/tokenizer download (or ~6 minutes for a full 3-repeat interleaved `compare.py run mistral-small-4-data-processing-cpu16 --base 2edfc96f20515d17341b90bbee25ac3186076df2` comparison).

## What it builds on

Nothing (original zero-dependency C99 + Python code built directly on Halo 1.3.0 and stock container dependencies).

## Limits

Accelerates offline raw-text dataset preparation (`--mode text --tokenizer_backend hf`, without completion masking) for byte-level BPE tokenizers with `normalizer: null` and supported pre-tokenizers (Tekken, o200k, cl100k, Qwen, whole-ByteLevel) when a POSIX C99 compiler (`gcc` or `cc`) is available; chat-templated SFT, VLM preprocessing, SentencePiece/Metaspace (Gemma), NFC-normalized, byte-fallback, affix, or dropout tokenizers, and compiler-free or non-POSIX environments transparently fall back to Halo's existing HF/PyArrow path. Direct parallel Snappy/uncompressed Parquet decoding covers local flat string-column `.parquet` files up to 2 GiB; larger files, other codecs (e.g. zstd), S3, or Hub datasets fall back to Halo's standard loaders. Official x86_64 numbers were measured on a CPU-only host (AMD EPYC 7R13, HF Jobs `cpu-performance`); cross-architecture parity was also verified on ARM64 (NVIDIA GB10 Grace).

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-02

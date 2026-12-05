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

Profiling stock Halo 1.3.0 (`2edfc96f2051`) on `mistral-small-4-data-processing-cpu16` (100,000 FineWeb-Edu rows, 16 pinned CPUs) showed that end-to-end processing time (`25.348 s` on H200 / Intel Xeon Platinum 8488C; `29.077 s` on AMD EPYC 7R13) was dominated by Python/Arrow orchestration rather than BPE math: multiprocess Arrow cache rewrites on Parquet ingest, 16-worker `datasets.map` IPC and Arrow↔Python conversion, a separate multiprocess TRL packing pass, redundant single-threaded Python `json.load()` of the 17 MB `tokenizer.json` inside `transformers` (triggering a Gen-2 GC pause), double `O(|V|)` Rust `get_vocab_size(True)` HashMap cloning, and single-threaded Arrow buffer copying and `attention_mask` allocation.

We added a self-contained, zero-dependency modular C99 + pthreads backend under `halo/data/preprocessed/` (`byte_bpe_common.h`, `byte_bpe_json.c`, `byte_bpe_encode.c`, `byte_bpe_pack.c`, `byte_bpe_parquet.c`, `byte_bpe_tables.py`, `byte_bpe.py`) with a surgical diff of **`+95 / -7` lines across 4 existing Halo files** (`prepare_dataset_tool.py`, `loading.py`, `preparation.py`, `tokenization.py`) and zero modifications under `scripts/benchmarks/reference/` or `tests/common/`:

- **Parallel ephemeral C99 compilation & direct JSON build:** Compiles 4 small C99 units in parallel (`-O2 -march=native` with `-O2` fallback) into an ephemeral `tempfile.TemporaryDirectory()` per launch, unlinking immediately after `dlopen` (zero repo/disk cache, `1.02×` cold warm-up ratio). Builds vocab/merge/added-token tables directly from `tokenizer.json` and computes exact `|vocab ∪ added|` for `tokenizer_vocab_size()` validated against live tokenizer state and file metadata.
- **Exact byte-level BPE + fused TRL BFD packing:** Compressed Unicode 16.0 lexers (Tekken, o200k, cl100k, Qwen, whole-ByteLevel), 16-byte inline `VocabSlot`, `memchr` added-token pre-filter, exact C99 `LeftmostLongest` added-token splitting, exact HF `Word::merge_all`, and fused segment-tree TRL `_pack_bfd` (`bfd` / `bfd_split`) inside 16 pthreads.
- **Overlapped I/O, fast `AutoTokenizer` header load & zero-copy Arrow:** Pre-extracts `<256 KiB` `added_tokens_decoder` header to bypass `transformers`'s full 17 MB Python JSON parse, overlaps multithreaded Snappy Parquet decoding (with RFC 3629 SWAR UTF-8 validation and checked bounds/Snappy/RLE parsing) with tokenizer loading, and exposes worker buffers directly to PyArrow via `pa.foreign_buffer` chunked arrays plus a single shared `ones` slab for `attention_mask`.
- **Hardened resource safety, cache-key isolation & clean fallback:** Checked `size_t`/integer overflow arithmetic and temp-pointer `realloc` wrappers across every C99 allocation, safe `pthread_create` failure handling (joining only created threads, never exposing partial output), explicit native status and pointer validation prior to Arrow foreign buffers, `blake2b-128` tokenizer content hashing in output cache fingerprints, live startup parity probes against HF `backend_tokenizer`, and transparent fallback to stock Halo for unsupported tokenizers, codecs, or compiler-free environments.

## Result

Measured inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on Hugging Face Jobs `h200` (**1× NVIDIA H200 141 GB**, Intel Xeon Platinum 8488C, **CPU-only reference rows on 16 pinned CPUs `0-15` — no GPU kernel acceleration**; 3 interleaved repeats + 1 discarded warm-up per side, zero secrets/tokens, Job `6b13c2b55f905d9800599c4c`, hardened commit `d2105c907ea2` vs base `2edfc96f2051`; raw H200 artifacts committed under `competition/opt-mistral/artifacts/`).

### Timed Processing Stage vs Whole-Launch Wall Time (H200 Host, 16 Pinned CPUs)

> The official Halo reference metric times the data-processing / tokenization stage (excluding fixed ~15.7 s Python/PyTorch/transformers process startup and teardown). Both timed-stage and whole-launch wall metrics are reported below so neither is conflated. Repeats are `n = 3` interleaved runs (substantial non-overlapping gains, not a large-sample population variance estimate).

| Reference Row & Scope | Base Median (`2edfc96f`) | Head Median (`d2105c90`) | Ratio | Repeats / Breakdown |
|---|---:|---:|---:|---|
| **Primary (`data-processing-cpu16`) — timed stage** | `3,945.1 rows/s` (`25.348 s`) | **`74,460.2 rows/s`** (`1.343 s`) | **`18.874×`** (`+1787.4%`) | Base `[3813.16, 3945.08, 3974.56]`, Head `[73206.44, 74460.16, 75187.97]`; stages: load `0.831 s` + tokenize & pack `0.330 s` + write `0.181 s` |
| **Primary (`data-processing-cpu16`) — whole-launch wall** | `41.3 s` | **`17.0 s`** | **`2.429×`** | `+24.3 s` saved (`whole_launch` margin `+16.30 s`; warm-up launch `17.0 s`, `cold_launches 1.02`) |
| **Companion (`tokenization-cpu16`) — timed stage** | `4,277,678.8 tok/s` (`24.462 s`) | **`91,160,579.2 tok/s`** (`1.148 s`) | **`21.311×`** (`+2031.1%`) | Base `[4.330M, 4.239M, 4.278M]`, Head `[92.513M, 91.161M, 90.545M]` |
| **Companion (`tokenization-cpu16`) — whole-launch wall** | `41.3 s` | **`17.5 s`** | **`2.360×`** | `+23.8 s` saved (`whole_launch` margin `+16.31 s`; warm-up launch `17.5 s`, `cold_launches 1.02`) |

- **Bit-exact reference digests:** Primary `content_sha256: 89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6` (22,345 packed rows, 91,192,682 packed tokens); companion `content_sha256: 2302182d59ddcbff38381957cfbe464e72e473f94ac58835da16a0c783154a82` (100,000 rows, 104,641,091 raw tokens); `verdict.pass: true`, `points_complete: true`, `kit_modified: false`, `head.modified: false`, `head_changed_during_run: false`.
- **Hardening delta vs prior `1a82fc8f` H200 run (`6b12400feac0109646ad3ff4`, archived in `competition/opt-mistral/artifacts/archive_1a82fc8f/`):** Prior unhardened `1a82fc8f` measured `19.481×` primary (`1.319 s` timed, `17.8 s` whole launch) and `22.357×` companion (`1.090 s` timed, `17.6 s` whole launch). Adding full RFC 3629 SWAR UTF-8 Parquet validation, checked C99 allocation/overflow/pthread safety, and `blake2b-128` tokenizer content hashing added only `+24 ms` to timed data processing (`+23 ms` load, `+2 ms` tokenize+pack) while whole-launch wall improved from `17.8 s` to `17.0 s` (`2.429×`) and reference digests stayed 100% identical.
- **Clean fresh-clone `compare.py measure` parity (`6b13c2b55f905d9800599c4c`, empty `HF_HOME`, zero tokens):** Executed via the hardened wrapper `competition/opt-mistral/scripts/run_fresh_measure.sh` (strict stdout/stderr separation and `set -euo pipefail`, superseding the earlier wrapper exit-1 incident in `6b123f2eeac0109646ad3f16`): head **exit 0** (`74,850.3 rows/s`, `16.9 s` launch), base **exit 0** (`3,934.5 rows/s`, `41.6 s` launch), parity check **exit 0** (`batch_digests_sha256: d3ff5e013d17733f17fa7857e9d5b786303d4af0665f0ace9ef23801cd9d92ae`). Raw stdout/stderr logs are committed under `competition/opt-mistral/artifacts/fresh_measure_6b13c2b5/`.
- **Secondary held-out generalization (non-FineWeb, same H200 job):** On a 20,000-row synthetic diverse corpus (`9,507,774` tokens: CJK, Cyrillic, Arabic, Devanagari, combining marks, emoji ZWJ, non-BMP, NUL, Python/SQL/JSON/Markdown, empty rows; Mistral Small 4 tokenizer, 16 pinned CPUs), native fast path matched stock Halo + TRL packing bit-for-bit (`exact_parity: true`) at **`22.918×`** unpacked (`5.3693 s → 0.2343 s`) and **`22.063×`** BFD-packed (`5.3233 s → 0.2413 s`).
- **Secondary cross-CPU verification (AMD EPYC 7R13, HF Jobs `cpu-performance`, Job `6b1236a29a452457e186aa11`, pre-hardening commit `e3922f5c`):** `22.681×` data processing (`3,439.1 → 78,003.1 rows/s`) and `24.875×` tokenization (`3,782,050.4 → 94,079,262.7 tok/s`), bit-exact same digests.
- **Sanitizer, fault-injection & stock-container pytest verification (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, gcc 13.3.0):**
  - `-std=c99 -O2 -Wall -Wextra -Wconversion -Werror` (BPE & Parquet): **exit 0** (0 warnings).
  - Standalone ASan + UBSan + LSan (`detect_leaks=1`) sweeping **367** fail-Nth allocations (`315` BPE + `52` Parquet) + all `pthread_create` failure indices + malformed JSON/Parquet/overflow tests: **exit 0 (0 leaks, 0 UB, 0 ASan errors)**.
  - Live `LD_PRELOAD=libasan.so:libubsan.so` pytest (`test_byte_bpe.py`, `test_byte_bpe_hardening.py`, `test_fresh_measure_runner.py`): **97 passed, 0 failed, 0 skipped**.
  - Full 13-suite stock-container production pytest (with public `Qwen/Qwen3-0.6B` and `zai-org/GLM-4.7-Flash` cached): **266 passed, 0 failed, 0 skipped, 900 subtests passed**; `scripts.docs.check_links` passed (**exit 0**). See `competition/opt-mistral/REMEDIATION_AUDIT.md` and `competition/opt-mistral/artifacts/SHA256SUMS.txt`.

Official H200 `compare.py report` blocks (Job `6b13c2b55f905d9800599c4c`, commit `d2105c907ea2`):

```yaml
mistral-small-4-data-processing-cpu16: base 2edfc96f2051, head d2105c907ea2
CPU only: 16 map workers on CPUs 0-15
point                          base rows/s         head rows/s  speedup  checks
whole sample                       3,945.1            74,460.2   18.874  inputs ok, batch_digests ok, cold_launches ok, whole_launch ok
gain (geometric mean over 1 of 1 points): 18.874 (+1787.4%, 1 points outside noise)

result:
  metric: rows per second over the whole pinned text sample, on 16 pinned CPUs
  unit: rows/s
  repeats: 3
  baseline: 3945.1
  value: 74460.2
  conditions: 'reference row mistral-small-4-data-processing-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16
    map workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved
    repeats per side, base 2edfc96f20515d17341b90bbee25ac3186076df2, gain 18.8742 (+1787.42%): the geometric mean of the speedups
    of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every
    repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head and the
    head''s warm-up launch: whole sample 41.3/17.0, 17.0. Seconds the head''s median saves in the clock and from launch to
    exit: whole sample 24.0/24.3. The head''s warm-up launch in the clock over its measured median: whole sample 1.02. CPU
    seconds in the clock per pinned CPU and second, the median base/head: whole sample 0.71/0.39 by process tree, 0.71/0.39
    by cgroup.'
  points:
  - label: whole sample
    baseline: 3945.1
    value: 74460.2
```

```yaml
mistral-small-4-tokenization-cpu16: base 2edfc96f2051, head d2105c907ea2
CPU only: 16 map workers on CPUs 0-15
point                   base text-tokens/s  head text-tokens/s  speedup  checks
whole sample                   4,277,678.8        91,160,579.2   21.311  inputs ok, batch_digests ok, cold_launches ok, whole_launch ok
gain (geometric mean over 1 of 1 points): 21.311 (+2031.1%, 1 points outside noise)

result:
  metric: text-tokens per second over the whole pinned text sample, on 16 pinned CPUs
  unit: text-tokens/s
  repeats: 3
  baseline: 4277678.8
  value: 91160579.2
  conditions: 'reference row mistral-small-4-tokenization-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map
    workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved
    repeats per side, base 2edfc96f20515d17341b90bbee25ac3186076df2, gain 21.3108 (+2031.08%): the geometric mean of the speedups
    of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every
    repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head and the
    head''s warm-up launch: whole sample 41.3/17.5, 17.5. Seconds the head''s median saves in the clock and from launch to
    exit: whole sample 23.3/23.8. The head''s warm-up launch in the clock over its measured median: whole sample 1.02. CPU
    seconds in the clock per pinned CPU and second, the median base/head: whole sample 0.72/0.48 by process tree, 0.72/0.48
    by cgroup.'
  points:
  - label: whole sample
    baseline: 4277678.8
    value: 91160579.2
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Manifest declares `run.hardware: ""` per the Dec 5 FAQ for CPU-only rows (`run.gpus: 1` per the manifest rule for CPU reference rows). Historically measured on an H200 host (`Intel Xeon Platinum 8488C`, 16 pinned CPUs `0-15`, zero GPU compute; judges may rerun on a default B200 node's CPUs, not necessarily identical silicon) inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with zero tokens; takes ~1–2 minutes cold from an empty scratch root and HF cache (`16.9 s` launch after sample fetch on head vs `41.6 s` on base). For automated strict stdout/stderr capture, see `competition/opt-mistral/scripts/run_fresh_measure.sh`.

## What it builds on

Nothing (original zero-dependency C99 + Python code built directly on Halo 1.3.0 and stock container dependencies).

## Limits

Accelerates offline raw-text dataset preparation (`--mode text --tokenizer_backend hf`, without completion masking) for byte-level BPE tokenizers with `normalizer: null` and supported pre-tokenizers (Tekken, o200k, cl100k, Qwen, whole-ByteLevel) when a POSIX C99 compiler (`gcc` or `cc`) is available; chat-templated SFT, VLM preprocessing, SentencePiece/Metaspace (Gemma), NFC-normalized, byte-fallback, affix, or dropout tokenizers, and compiler-free or non-POSIX environments transparently fall back to Halo's existing HF/PyArrow path. Direct parallel Snappy/uncompressed Parquet decoding covers local flat string-column `.parquet` files up to 2 GiB; larger files, other codecs (e.g. zstd), S3, or Hub datasets fall back to Halo's standard loaders. Measured on an NVIDIA H200 host (Intel Xeon Platinum 8488C, 16 pinned CPUs) with secondary cross-CPU verification on AMD EPYC 7R13 and ARM64 (NVIDIA GB10 Grace).

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-02
- Independent review: ChatGPT (OpenAI GPT-6.2): independent technical and artifact review, reproducibility cross-checks, and final editorial polish; not original implementation or GPU experimentation.

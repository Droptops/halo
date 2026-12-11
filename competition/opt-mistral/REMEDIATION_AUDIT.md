# opt-mistral Remediation Audit & Provenance Report

This document records the M1, M2, and M3 hardening, verification, artifact provenance, and official H200 benchmark rerun for the `opt-mistral` Halo Competition submission.

## 1. Commit Lineage

| Milestone | Commit SHA | Notes |
|---|---|---|
| Competition base | `2edfc96f20515d17341b90bbee25ac3186076df2` | Unmodified Halo 1.3.0 competition base |
| Prior benchmarked code head | `1a82fc8f8026d28daf7b3e59a373fd71f8cfe383` | Benchmarked in HF Job `6b12400feac0109646ad3ff4` (H200) |
| Audit pin | `f701baa6005e232d72a6a5e3e64355476d7c0ae7` | Docs/artifacts tip before remediation |
| Hardened code head | `d2105c907ea255e65d2c9b739f72b26f07f76788` | M1/M2/M3 C99 + Python hardening, tests, fixed measure wrapper; official H200 rerun `6b13c2b55f905d9800599c4c` (`head.modified: false`) |

Protected benchmark kit paths (`scripts/benchmarks/reference/*`, `tests/common/equivalence/revisions.py`, `tests/common/ports.py`, `tests/common/repo.py`, `competition/relaxed_repeats.py`) have **zero modifications** across `2edfc96f20515d17341b90bbee25ac3186076df2..HEAD`.

## 2. M1 — Native C99 Resource Safety, Overflow Guards & Clean Fallback

Confirmed static defects addressed across `halo/data/preprocessed/byte_bpe_common.h`, `byte_bpe_parquet.c`, `byte_bpe_json.c`, `byte_bpe_encode.c`, `byte_bpe_pack.c`, and `byte_bpe.py`:

- **Checked allocations & overflow guards (`byte_bpe_common.h`):** Added `checked_add_size`, `checked_mul_size`, `checked_add_u32`, `checked_add_i64`, and checked `halo_malloc`/`halo_calloc`/`halo_realloc`/`*_array` helpers (compile-time `#ifdef HALO_FAULT_INJECT` deterministic fail-Nth alloc and `pthread_create` injection hooks with zero overhead in production builds). Every `realloc` writes to a temporary pointer first so failed reallocations never leak the original buffer.
- **Safe thread lifecycle (`byte_bpe_parquet.c`, `byte_bpe_encode.c`, `byte_bpe_pack.c`):** Every `pthread_create` return value is checked. Workers track `created` counts, complete remaining work safely on the calling thread when thread creation fails, join **only** successfully created threads (`0..created-1`), propagate atomic worker failure status, and tear down cleanly without exposing partial outputs.
- **Parquet bounds, Snappy, RLE & UTF-8 validation (`byte_bpe_parquet.c`):** Fixed `start_off + total_comp_size` signed overflow via checked nonnegative range/subtraction (`S_ISREG` + 2 GiB file ceiling); pre-checks Snappy uncompressed header varints before allocation and guards `v == UINT32_MAX` literal-length wrap; bounds Thrift skipping and validates `fid`/`sfid`/counts/encodings; adds overflow-safe RLE & null-bitmap decoding; validates RFC 3629 UTF-8 (SWAR 8-byte ASCII fast path) on both PLAIN and dictionary strings before returning Arrow buffers.
- **JSON parser hardening (`byte_bpe_json.c`):** Checked every allocation/reallocation, bounded `j_skip_value` recursion (`depth <= 64`), added overflow-safe `j_parse_int64`, rejected unpaired UTF-16 surrogates, validated `st1`/`st2` table bounds, and unified cleanup under a single leak-free `fail:` path.
- **Python bridge status & pointer validation (`byte_bpe.py`):** Added `bpe_job_status()` and `int32_t` error return on `bpe_fill_chunk_fallbacks`; validates non-null job/chunk pointers and counts prior to constructing any `pa.foreign_buffer`; returns `None` cleanly on native failure or unsupported inputs so stock PyArrow/HF handles every supported file identically.

## 3. M2 — Exactness Beyond Pinned Sample, Cache-Key Fix & Sanitizer Verification

- **Output fingerprint aliasing fixed (`byte_bpe.py`):** Confirmed that `encode_text_dataset()` previously omitted tokenizer content identity (allowing distinct tokenizers sharing an EOS ID to alias `_fingerprint`/`_halo_cache_key` and collide in downstream `coordinated_pack`) and `truncate` (`not config.pack_sequences`). Fixed by incorporating a `blake2b-128` hash of raw `tokenizer.json` bytes (computed during prefetch) and `truncate` into the output fingerprint.
- **Prefetch & `tokenizer_vocab_size()` validation (`byte_bpe.py`):** Keyed `_vocab_counts_by_file` by `(abs_path, size, mtime_ns)` and verified both `base_vocab_size` and exact `added_tokens_decoder` signatures `(id, content, lstrip, rstrip, single_word, normalized)` against the live HF backend so same-count in-memory overrides or disk file rewrites immediately fall back.
- **Adversarial & property-based test suite (`tests/cpu/data/test_byte_bpe_hardening.py`):** Zero new external dependencies; covers cache-key collision, truncate aliasing, same-count override & disk invalidation, `split_special_tokens`, unsupported normalizers/dropout/affixes/`add_prefix_space`, 180-doc seeded property differential fuzzing across all 5 lexers (`tekken`, `o200k`, `cl100k`, `qwen`, `whole`) × `ignore_merges` × 4 `max_length` × 2 `append_eos`, TRL BFD/`bfd_split` parity at 999/1000/1001/2001 rows across 1/2/16 threads, shuffled `large_string` multi-chunk datasets with `lstrip`/`rstrip`/`single_word`, Arrow foreign-buffer GC/slice/take/save/reload lifetime, Parquet edge cases & V2/nested/empty/GZIP/ZSTD fallbacks, synthetic malformed Parquet/Snappy/UTF-8/overflow/JSON negative tests, fail-Nth allocator & `pthread_create` sweeps, and `prepare_dataset_tool` end-to-end local Parquet parity.
- **Strict compiler & ASan + UBSan + LSan verification (stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, gcc 13.3.0, Modal App `ap-VhQwE5ntQzDGRwYqcAeGP1`):**
  - `gcc -std=c99 -O2 -Wall -Wextra -Wconversion -Werror` (BPE + Parquet prod): **exit 0** (0 warnings).
  - `gcc -std=c99 -O1 -g -Wall -Wextra -Wconversion -Werror -DHALO_FAULT_INJECT -fsanitize=address,undefined`: **exit 0** (0 warnings).
  - Standalone C99 ASan+UBSan+LSan (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1:strict_string_checks=1`, `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`) sweeping **367** total fail-Nth allocations (**315** BPE + **52** Parquet) plus all `pthread_create` failure indices, malformed JSON, + all `pthread_create` failure indices + overflow checks: **exit 0 (0 leaks, 0 UB, 0 ASan errors)**.
  - Live `LD_PRELOAD=libasan.so:libubsan.so` pytest (`test_byte_bpe.py`, `test_byte_bpe_hardening.py`, `test_fresh_measure_runner.py`): **97 passed, 0 failed, 0 skipped**.
  - Full 13-suite stock-container production pytest (with public `Qwen/Qwen3-0.6B` and `zai-org/GLM-4.7-Flash` cached): **233 passed, 0 failed, 0 skipped, 900 subtests passed** + **33 passed** in `test_reference_preparation.py` (**266 total passed, 0 failed, 0 skipped**); `scripts.docs.check_links` passed (**exit 0**).

## 4. M3 — Artifact Provenance Diff, Fixed Fresh-Clone Wrapper & Official H200 Rerun

### 4.1 Exact `1a82fc8f..f701baa6` Result JSON Provenance Diff

Inspecting git history between `1a82fc8f8026d28daf7b3e59a373fd71f8cfe383` and `f701baa6005e232d72a6a5e3e64355476d7c0ae7` established that the 63-line diff in both committed result JSONs occurred solely in commit `2b49d562c51b800bc4de79495c0f34868f8486c8`, which replaced the preliminary **AMD EPYC `cpu-performance`** results (HF Job `6b1236a29a452457e186aa11`, measured at `e3922f5c798e5f1794fd15f73ecd9b7c0f8aed70`) with the unmodified **official H200** results (HF Job `6b12400feac0109646ad3ff4`, measured at `1a82fc8f8026d28daf7b3e59a373fd71f8cfe383`). Zero subsequent edits were made between `2b49d562` and `f701baa6`. Prior H200 blobs are preserved verbatim in `competition/opt-mistral/artifacts/archive_1a82fc8f/`; the preliminary AMD EPYC 7R13 cross-CPU run (`6b1236a2`) measured `22.681×` on `data-processing-cpu16` and `24.875×` on `tokenization-cpu16` with identical digests.

Canonical LF git-blob SHA256 lineage:

| Revision / Job | Hardware | Measured `head_commit` | Data-Processing Result JSON SHA256 (LF) | Tokenization Result JSON SHA256 (LF) |
|---|---|---|---|---|
| `1a82fc8f` / `6b1236a2` | AMD EPYC 7R13 | `e3922f5c798e` | `6afe42273d52260bd33dfd15067e51be37b3a0ba59cb778c21692412c2f1083e` (21,751 B) | `abc03cb0ac60a141081f48579fa3f6056930b8eb45b541b912a3e62490c88104` (21,712 B) |
| `2b49d562`–`f701baa6` / `6b12400f` (archived) | NVIDIA H200 + Xeon 8488C | `1a82fc8f8026` | `c583386607d62c9cf81205afe6889f92981c747f7539566018c10595b3bc0d75` (21,741 B) | `de7ad2d7671a10d578889dec1e935af8dd9dfacce24f00629ebcbe5e4a16775d` (21,705 B) |
| `d2105c90` / `6b13c2b5` (**current**) | NVIDIA H200 + Xeon 8488C | `d2105c907ea2` | `d8d609027b28d8a4734469d0bfb553e0a9b0680a8b36c50d5902891097e9adf2` (21,748 B) | `cef9cce063b4b02ea517d429887342b7684c9c0346a14d25b19b511e0241dc35` (21,708 B) |

### 4.2 Fixed Fresh-Clone Wrapper & Clean Exit-0 H200 Validation

Added `competition/opt-mistral/scripts/run_fresh_measure.sh` (`set -euo pipefail`, strict `1>stdout 2>stderr` separation) and `competition/opt-mistral/scripts/fresh_measure_runner.py` (strict `\n`-only raw-bytes parser requiring exactly one valid JSON `REFERENCE_RESULT ` object on stdout, exit-code propagation, digest parity checker) with unit fixture tests (`tests/cpu/data/test_fresh_measure_runner.py`, covering tqdm `\r` carriage returns and failing subprocesses).

Executed inside HF Job `6b13c2b55f905d9800599c4c` (stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, 1× NVIDIA H200 141 GB, Intel Xeon Platinum 8488C, **zero secrets / zero tokens**, empty `HF_HOME`):

- Head (`d2105c907ea2`): **exit 0**, `74,850.3 rows/s`, launch `16.9 s`, `batch_digests_sha256: d3ff5e013d17733f17fa7857e9d5b786303d4af0665f0ace9ef23801cd9d92ae` (raw logs saved under `competition/opt-mistral/artifacts/fresh_measure_6b13c2b5/`).
- Base (`2edfc96f2051`): **exit 0**, `3,934.5 rows/s`, launch `41.6 s`, identical `batch_digests_sha256`.
- Parity check: **exit 0**.

### 4.3 Official H200 Rerun Comparison (`1a82fc8f` vs Hardened `d2105c90`)

Both runs used identical stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on HF Jobs `h200` (`NVIDIA H200 141 GB`, `Intel Xeon Platinum 8488C`, 16 pinned CPUs `0-15`, 3 interleaved repeats + 1 discarded warm-up per side, base `2edfc96f20515d17341b90bbee25ac3186076df2`, zero tokens). Both rows are **CPU-only reference rows executed on an H200 host** (no GPU compute).

| Row & Metric | Prior `1a82fc8f` (`6b12400f`) | Hardened `d2105c90` (`6b13c2b5`) | Delta / Notes |
|---|---:|---:|---|
| **Primary (`data-processing-cpu16`) timed stage** | `3,891.7 → 75,815.0 rows/s` (**`19.481×`**) | `3,945.1 → 74,460.2 rows/s` (**`18.874×`**) | `-0.607×` (`1.319 s → 1.343 s`, `+24 ms`: `+23 ms` load UTF-8/hash, `+2 ms` tokenize+pack) |
| **Primary whole-launch wall (start → exit)** | `41.9 s → 17.8 s` (**`2.354×`**) | `41.3 s → 17.0 s` (**`2.429×`**) | Faster whole-launch wall (`-0.8 s`, `+24.3 s` saved, `whole_launch` margin `+16.30 s`) |
| **Companion (`tokenization-cpu16`) timed stage** | `4.294M → 96.005M tok/s` (**`22.357×`**) | `4.278M → 91.161M tok/s` (**`21.311×`**) | `-1.046×` (`1.090 s → 1.148 s`, `+58 ms`) |
| **Companion whole-launch wall (start → exit)** | `41.4 s → 17.6 s` (**`2.352×`**) | `41.3 s → 17.5 s` (**`2.360×`**) | `+23.8 s` saved, `whole_launch` margin `+16.31 s` |
| **Bit-exact reference digests** | `89efddbd...` / `2302182d...` | `89efddbd...` / `2302182d...` | **100% identical**; `verdict.pass: true`, `kit_modified: false`, `head.modified: false` |

### 4.4 Secondary Held-Out Generalization Check (Non-FineWeb)

In the same H200 job (`6b13c2b55f905d9800599c4c`), a newly generated 20,000-row held-out diverse corpus (`seed=20261205`, `9,507,774` tokens covering CJK, Cyrillic, Arabic, Devanagari, combining marks, emoji ZWJ, non-BMP, NUL bytes, Python/SQL/JSON/Markdown code, and empty rows; local Snappy Parquet, Mistral Small 4 tokenizer rev `a11f36be`, 16 pinned CPUs) achieved **bit-exact parity** (`exact_parity: true`) against stock Halo + TRL packing at **`22.918×`** unpacked (`5.3693 s → 0.2343 s`) and **`22.063×`** BFD-packed (`5.3233 s → 0.2413 s`). Raw JSON committed at `competition/opt-mistral/artifacts/heldout-generalization-result.json`.

## 5. External Public Writeup Sync Note

The external Hugging Face Space writeup (`https://huggingface.co/spaces/Droptops/halo-opt-mistral-writeup`) resides outside this local git worktree and should be updated during final release coordination to reflect the hardened `d2105c90` H200 numbers (`18.874×` timed / `2.429×` whole-launch primary; `21.311×` timed / `2.360×` whole-launch companion) and explicitly distinguish timed processing stage vs whole-launch wall latency.

## 6. Independent review credit

- ChatGPT (OpenAI GPT-6.2): independent technical and artifact review, reproducibility cross-checks, and final editorial polish; not original implementation or GPU experimentation.

# Submission

## Track

- Track: `opt-mistral` · Category: `data-processing` · Reference row: `mistral-small-4-data-processing-cpu16` · Best-use tracks: none
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Team lead: `@Droptops` · Public branch: `opt-mistral`
- Writeup: https://huggingface.co/spaces/Droptops/halo-opt-mistral-writeup · Post: https://x.com/mannyv_sol/status/2128716190352859209

## What changed and why

Profiling `mistral-small-4-data-processing-cpu16` on Halo 1.3.0 (`2edfc96f2051`) showed offline raw-text preparation was dominated by Python/Arrow orchestration, 16-worker IPC, a separate TRL packing pass, and redundant full-file Python JSON tokenizer parsing. We added a zero-dependency C99 + pthreads backend (`halo/data/preprocessed/byte_bpe*.{c,h,py}`) with `+95 / -7` lines across 4 existing Halo files (`prepare_dataset_tool.py`, `loading.py`, `preparation.py`, `tokenization.py`). It compiles ephemerally in `TMPDIR` per launch (`1.02` cold warm-up ratio), overlaps multithreaded Snappy/uncompressed Parquet decoding (with SWAR UTF-8 validation and checked allocation/overflow/pthread safety) with fast `AutoTokenizer` `added_tokens` header extraction, fuses byte-level BPE encoding with exact TRL Best-Fit Decreasing (`BFD`) packing across 16 pthreads, and builds PyArrow arrays zero-copy via `foreign_buffer` and a shared `ones` slab. Unsupported tokenizers, codecs, or compiler-free environments transparently fall back to stock Halo.

## Result

Measured inside stock `halo:hopper-1.3.0` on an H200 host (`Intel Xeon Platinum 8488C`, CPU-only on 16 pinned CPUs `0-15`, zero GPU compute; 100,000 pinned `HuggingFaceFW/fineweb-edu` `sample-10BT` rows, 3 interleaved repeats + 1 warm-up per side, seed `null`, base `2edfc96f2051` vs hardened `d2105c907ea2`, zero tokens):

| Reference row / scope | Base median | Head median | Ratio | Verification |
|---|---:|---:|---:|---|
| `data-processing-cpu16` (timed stage) | 3,945.1 rows/s (25.348 s) | **74,460.2 rows/s** (1.343 s) | **18.874×** | Bit-exact `content_sha256` (22,345 rows, 91,192,682 tok) |
| `data-processing-cpu16` (whole-launch wall) | 41.3 s | **17.0 s** | **2.429×** | `+24.3 s` saved; warm-up `17.0 s`, cold ratio `1.02` |
| Companion `tokenization-cpu16` (timed stage) | 4,277,678.8 tok/s (24.462 s) | **91,160,579.2 tok/s** (1.148 s) | **21.311×** | Wall `41.3 -> 17.5 s` (`2.360×`); bit-exact (100,000 rows) |

Fresh-clone `compare.py measure` parity (`74,850.3` vs `3,934.5 rows/s`), a 20,000-row diverse non-FineWeb corpus (`22.918×` unpacked / `22.063×` packed, exact parity), ASan+UBSan+LSan fault-injection (`367` fail-Nth allocs, `0` leaks/UB), `266` stock pytest tests (`900` subtests), and AMD EPYC 7R13 checks (`22.681×` / `24.875×`) are detailed in the [writeup](https://huggingface.co/spaces/Droptops/halo-opt-mistral-writeup), [manifest](submission.yaml), and [remediation audit](opt-mistral/REMEDIATION_AUDIT.md).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Allow about 2 minutes for a cold launch on 16 logical CPUs (0–15) pinned on an Intel Xeon Platinum 8488C host. The manifest uses `run.gpus: 1` and [leaves `run.hardware` empty for CPU-only work](https://discord.com/channels/1358799299605037277/1576294503965270056/1580748995851190433). The host H200 performed no computation.

## What it builds on

[Halo 1.3.0](https://github.com/whitecircle/halo/tree/2edfc96f20515d17341b90bbee25ac3186076df2), [PyArrow 24.0.0](https://pypi.org/project/pyarrow/24.0.0/), [tokenizers 0.23.1](https://pypi.org/project/tokenizers/0.23.1/), [TRL 1.14.2](https://pypi.org/project/trl/1.14.2/), [mistralai/Mistral-Small-4-119B-2603](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/tree/a11f36bebf709121056b1dbcc943d1c6afbe494d), [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9).

## Limits

Accelerates offline raw-text preparation (`--mode text --tokenizer_backend hf`, no completion masking) for byte-level BPE tokenizers with `normalizer: null` and supported pre-tokenizers (Tekken, o200k, cl100k, Qwen, whole-ByteLevel) when `gcc`/`cc` is present; chat-templated SFT, VLM, SentencePiece/Metaspace, NFC, byte-fallback, affix/dropout tokenizers, and compiler-free/non-POSIX hosts fall back to stock Halo. Direct Snappy/uncompressed Parquet decoding covers local flat string-column files up to 2 GiB (larger files, zstd/other codecs, S3, or Hub datasets fall back to standard loaders).

## Acknowledgment

Antigravity implemented the optimization. ChatGPT reviewed the technical work and Codex checked the submission documents and public writeup.

- Rules read and accepted by: @Droptops, 2026-12-02

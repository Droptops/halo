"""Native C99 byte-level BPE bulk text tokenization and fused BFD packing, verified against HF tokenizers."""

from __future__ import annotations

import atexit
import concurrent.futures
import ctypes
import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset
from transformers import PreTrainedTokenizerBase

from halo.data.pipeline.coordinated_map import resolve_map_num_proc, run_load_rank_first
from halo.data.pipeline.map_cache_key import rank_stable_dataset_id, stamp_cache_key
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.byte_bpe_tables import (
    decode_unicode_tables,
    resolve_lexer_id,
    unicode_canary_text,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy

logger = logging.getLogger(__name__)

_KERNEL_SOURCE_PATH = Path(__file__).with_name("byte_bpe_kernel.c")
# Matches TRL pack_dataset's 1000-row batch boundary so fused packing yields bit-exact rows.
_PACK_BATCH_ROWS = 1000
_INT32_OFFSET_CAP = 2_000_000_000
_PROBE_STRINGS = (
    "The quick brown fox jumps over the lazy dog. 1234567890!",
    "Don't stop! We've seen I'm, you're, they'll, he'd, it's, aren't.",
    "Ünïcodé — em—dashes… “quotes” 世T café\u0301 🚀🔥\r\n\t  \n  end",
    "def f(x):\n    return x / 2  # trailing spaces   \n\n",
)

_compile_lock = threading.Lock()
_compile_future: concurrent.futures.Future[ctypes.CDLL | None] | None = None
_compiled_library: ctypes.CDLL | None = None
_compile_attempted = False
_prefetch_future: concurrent.futures.Future[tuple[str, int, dict[str, Any]] | None] | None = None


class _TextChunkDesc(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("offs64", ctypes.c_void_p),
        ("offs32", ctypes.c_void_p),
        ("validity", ctypes.c_void_p),
        ("array_offset", ctypes.c_int64),
        ("row_start", ctypes.c_int64),
        ("row_end", ctypes.c_int64),
    ]


class _ParquetPageChunk(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("offs32", ctypes.c_void_p),
        ("offs64", ctypes.c_void_p),
        ("validity", ctypes.c_void_p),
        ("num_rows", ctypes.c_int64),
        ("total_bytes", ctypes.c_int64),
        ("null_count", ctypes.c_int64),
    ]


class _ParquetStringCol(ctypes.Structure):
    _fields_ = [
        ("chunks", ctypes.POINTER(_ParquetPageChunk)),
        ("num_chunks", ctypes.c_int32),
        ("use_64bit_offs", ctypes.c_int32),
    ]


class _OwnedParquetCol:
    """Releases a C-allocated ``ParquetStringCol`` once every Arrow foreign buffer referencing it is freed."""

    def __init__(self, lib: ctypes.CDLL, ptr: int):
        self._lib = lib
        self._ptr = ptr

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", 0)
        if ptr:
            self._ptr = 0
            self._lib.pq_free_string_col(ptr)


def _configure_library_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.bpe_create_from_json.restype = ctypes.c_void_p
    lib.bpe_create_from_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.bpe_destroy.argtypes = [ctypes.c_void_p]
    lib.bpe_set_config.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.bpe_encode_probe.restype = ctypes.c_int32
    lib.bpe_encode_probe.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32]
    lib.bpe_has_empty_or_null.restype = ctypes.c_int32
    lib.bpe_has_empty_or_null.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.bpe_run_mt.restype = ctypes.c_void_p
    lib.bpe_run_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int,
    ]
    lib.bpe_free_job.argtypes = [ctypes.c_void_p]
    lib.bpe_get_chunk_fallbacks.restype = ctypes.c_int32
    lib.bpe_get_chunk_fallbacks.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    lib.bpe_fill_chunk_fallbacks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int,
    ]
    lib.bpe_get_unpacked_totals.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.bpe_copy_unpacked32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.bpe_copy_unpacked64.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.bpe_get_packed_totals.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.bpe_copy_packed32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.bpe_copy_packed64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.bpe_pack_filtered_mt.restype = ctypes.c_void_p
    lib.bpe_pack_filtered_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int,
    ]
    lib.pq_read_string_col_mt.restype = ctypes.c_void_p
    lib.pq_read_string_col_mt.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.pq_free_string_col.argtypes = [ctypes.c_void_p]
    return lib


def _compile_kernel_sync() -> ctypes.CDLL | None:
    """Compile the C99 kernel into an ephemeral ``TMPDIR`` file, load it, and unlink immediately."""
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None or not _KERNEL_SOURCE_PATH.is_file():
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="halo-bpe-") as tmp_dir:
            so_path = os.path.join(tmp_dir, "byte_bpe_kernel.so")
            proc = subprocess.run(
                [compiler, "-O1", "-shared", "-fPIC", "-pthread", str(_KERNEL_SOURCE_PATH), "-o", so_path],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                logger.warning("Native byte-BPE kernel compilation failed (%s); falling back to HF map.", proc.stderr)
                return None
            return _configure_library_abi(ctypes.CDLL(so_path))
    except OSError as exc:
        logger.warning("Native byte-BPE kernel could not load (%s); falling back to HF map.", exc)
        return None


def _decode_header_field(header_text: str, field: str) -> Any:
    marker = f'"{field}":'
    pos = header_text.find(marker)
    if pos < 0:
        return None
    try:
        val, _ = json.JSONDecoder().raw_decode(header_text[pos + len(marker) :].lstrip())
        return val
    except json.JSONDecodeError:
        return None


def _prefetch_engine_for_file(tok_file: str) -> tuple[str, int, dict[str, Any]] | None:
    lib = _load_compiled_library()
    if lib is None or not os.path.isfile(tok_file):
        return None
    try:
        raw = Path(tok_file).read_bytes()
    except OSError:
        return None
    head_idx = raw.find(b'"vocab"')
    if head_idx <= 0:
        return None
    header_slice = raw[:head_idx]
    flags = _parse_model_header(header_slice)
    if not flags["model_bpe"] or flags["byte_fallback"] or flags["has_dropout"] or flags["has_affix"]:
        return None
    header_text = header_slice.decode("utf-8", errors="ignore")
    norm_state = _decode_header_field(header_text, "normalizer")
    if norm_state is not None:
        return None
    pre_state = _decode_header_field(header_text, "pre_tokenizer")
    lexer_id = resolve_lexer_id(pre_state)
    if lexer_id is None:
        return None
    if b'"normalized": true' in header_slice or b'"normalized":true' in header_slice:
        return None
    added_count = header_slice.count(b'"lstrip":')
    if added_count == 0 and b'"added_tokens": []' not in header_slice and b'"added_tokens":[]' not in header_slice:
        return None
    st1, st2 = decode_unicode_tables()
    engine = lib.bpe_create_from_json(
        raw,
        len(raw),
        st1.ctypes.data,
        st2.ctypes.data,
        len(st2),
        lexer_id,
        1 if flags["ignore_merges"] else 0,
        -1,
        1,
        4096,
        0,
    )
    if not engine:
        return None
    meta = {
        **flags,
        "normalizer": None,
        "pre_tokenizer": pre_state,
        "added_count": added_count,
        "has_normalized_added": False,
    }
    return os.path.abspath(tok_file), int(engine), meta


def _cleanup_unconsumed_prefetch() -> None:
    global _prefetch_future
    with _compile_lock:
        fut = _prefetch_future
        _prefetch_future = None
        lib = _compiled_library
    if fut is not None and fut.done() and lib is not None:
        try:
            res = fut.result()
        except Exception:
            res = None
        if res is not None:
            lib.bpe_destroy(res[1])


atexit.register(_cleanup_unconsumed_prefetch)


def start_kernel_compile(model_dir: str | None = None) -> None:
    """Kick off background C99 kernel compilation and optional BPE engine build to overlap with load stages."""
    global _compile_future, _prefetch_future
    tok_file = os.path.join(model_dir, "tokenizer.json") if model_dir else None
    has_tok = bool(tok_file and os.path.isfile(tok_file))
    with _compile_lock:
        if not _compile_attempted and _compile_future is None:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = pool.submit(_compile_kernel_sync)
            pool.shutdown(wait=False)
            _compile_future = future
        if has_tok and _prefetch_future is None:
            ppool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            _prefetch_future = ppool.submit(_prefetch_engine_for_file, tok_file)
            ppool.shutdown(wait=False)


def _load_compiled_library() -> ctypes.CDLL | None:
    global _compiled_library, _compile_attempted, _compile_future
    with _compile_lock:
        if _compile_attempted:
            return _compiled_library
        future = _compile_future
    lib = future.result() if future is not None else _compile_kernel_sync()
    with _compile_lock:
        if not _compile_attempted:
            _compiled_library = lib
            _compile_attempted = True
            _compile_future = None
        return _compiled_library


def _consume_prefetched_engine(lib: ctypes.CDLL, tokenizer: PreTrainedTokenizerBase, backend: Any) -> int | None:
    """Return a pre-built ``BpeEngine`` if it matches ``tokenizer``'s live state, else release it."""
    global _prefetch_future
    with _compile_lock:
        fut = _prefetch_future
        _prefetch_future = None
    if fut is None:
        return None
    res = fut.result()
    if res is None:
        return None
    prefetched_path, engine, meta = res
    tok_file = getattr(tokenizer, "init_kwargs", {}).get("tokenizer_file")
    if not tok_file and getattr(tokenizer, "name_or_path", None):
        candidate = os.path.join(str(tokenizer.name_or_path), "tokenizer.json")
        if os.path.isfile(candidate):
            tok_file = candidate
    if not tok_file or os.path.abspath(tok_file) != prefetched_path:
        lib.bpe_destroy(engine)
        return None
    if backend.normalizer is not None:
        lib.bpe_destroy(engine)
        return None
    pre_state = json.loads(backend.pre_tokenizer.__getstate__()) if backend.pre_tokenizer is not None else None
    if pre_state != meta["pre_tokenizer"]:
        lib.bpe_destroy(engine)
        return None
    added_decoder = backend.get_added_tokens_decoder()
    if len(added_decoder) != meta["added_count"] or any(tok.normalized for tok in added_decoder.values()):
        lib.bpe_destroy(engine)
        return None
    return engine


def read_parquet_fast(file_path: str, num_threads: int) -> pa.Table | None:
    """Decode flat Snappy/uncompressed Parquet string columns across ``num_threads`` pthreads with zero-copy Arrow."""
    try:
        pf = pq.ParquetFile(file_path)
    except (OSError, pa.ArrowException):
        return None
    metadata = pf.metadata
    if metadata.num_rows <= 0 or metadata.num_row_groups <= 0:
        return None
    schema = pf.schema_arrow
    pq_schema = pf.schema
    num_cols = len(schema)
    if num_cols == 0 or len(pq_schema) != num_cols:
        return None
    col_specs: list[tuple[bool, bool]] = []
    for ci in range(num_cols):
        arrow_t = schema.field(ci).type
        if pa.types.is_string(arrow_t):
            force64 = False
        elif pa.types.is_large_string(arrow_t):
            force64 = True
        else:
            return None
        pq_col = pq_schema.column(ci)
        if pq_col.physical_type != "BYTE_ARRAY" or pq_col.max_repetition_level != 0 or pq_col.max_definition_level > 1:
            return None
        col_specs.append((force64, pq_col.max_definition_level == 1))

    for rgi in range(metadata.num_row_groups):
        rg = metadata.row_group(rgi)
        for ci in range(num_cols):
            if rg.column(ci).compression not in ("SNAPPY", "UNCOMPRESSED"):
                return None

    lib = _load_compiled_library()
    if lib is None:
        return None

    encoded_path = os.fsencode(file_path)
    columns: list[pa.ChunkedArray] = []
    for ci in range(num_cols):
        force64, is_nullable = col_specs[ci]
        arrow_t = schema.field(ci).type
        chunks: list[pa.Array] = []
        for rgi in range(metadata.num_row_groups):
            rg = metadata.row_group(rgi)
            if rg.num_rows == 0:
                chunks.append(pa.array([], type=arrow_t))
                continue
            cc = rg.column(ci)
            start_off = cc.dictionary_page_offset if cc.has_dictionary_page else cc.data_page_offset
            is_snappy = 1 if cc.compression == "SNAPPY" else 0
            ptr = lib.pq_read_string_col_mt(
                encoded_path,
                start_off,
                cc.total_compressed_size,
                rg.num_rows,
                is_snappy,
                1 if is_nullable else 0,
                1 if force64 else 0,
                num_threads,
            )
            if not ptr:
                return None
            holder = _OwnedParquetCol(lib, int(ptr))
            cstruct = _ParquetStringCol.from_address(int(ptr))
            use64 = bool(cstruct.use_64bit_offs)
            for k in range(cstruct.num_chunks):
                ch = cstruct.chunks[k]
                n_rows = ch.num_rows
                n_bytes = ch.total_bytes
                n_nulls = ch.null_count
                val_buf = pa.foreign_buffer(ch.validity, (n_rows + 7) // 8, base=holder) if ch.validity else None
                offs_buf = (
                    pa.foreign_buffer(ch.offs64, (n_rows + 1) * 8, base=holder)
                    if use64
                    else pa.foreign_buffer(ch.offs32, (n_rows + 1) * 4, base=holder)
                )
                data_buf = pa.foreign_buffer(ch.data, n_bytes, base=holder)
                chunks.append(
                    pa.Array.from_buffers(arrow_t, n_rows, [val_buf, offs_buf, data_buf], null_count=n_nulls)
                )
        columns.append(pa.chunked_array(chunks, type=arrow_t))
    return pa.Table.from_arrays(columns, schema=schema)


def _parse_model_header(header_slice: bytes) -> dict[str, bool]:
    """Extract BPE model flags from the slice of ``tokenizer.json`` preceding ``"vocab"``."""
    has_affix = False
    for key in (b'"continuing_subword_prefix":', b'"end_of_word_suffix":'):
        pos = header_slice.find(key)
        if pos >= 0:
            after = header_slice[pos + len(key) :].lstrip()
            if not after.startswith((b"null", b'""')):
                has_affix = True
    return {
        "ignore_merges": b'"ignore_merges": true' in header_slice or b'"ignore_merges":true' in header_slice,
        "model_bpe": b'"type": "BPE"' in header_slice or b'"type":"BPE"' in header_slice,
        "byte_fallback": b'"byte_fallback": true' in header_slice or b'"byte_fallback":true' in header_slice,
        "has_dropout": b'"dropout": null' not in header_slice and b'"dropout":null' not in header_slice,
        "has_affix": has_affix,
    }


def _resolve_tokenizer_json_bytes(tokenizer: PreTrainedTokenizerBase, backend: Any) -> tuple[bytes, dict[str, Any]]:
    """Raw JSON bytes of ``backend`` plus its lightweight metadata (normalizer, pre_tokenizer, model header)."""
    # Reading the page-cached local tokenizer.json skips Rust's 95 ms JSON re-serialization when unmodified.
    tok_file = getattr(tokenizer, "init_kwargs", {}).get("tokenizer_file")
    if not tok_file and getattr(tokenizer, "name_or_path", None):
        candidate = os.path.join(str(tokenizer.name_or_path), "tokenizer.json")
        if os.path.isfile(candidate):
            tok_file = candidate

    norm_state = json.loads(backend.normalizer.__getstate__()) if backend.normalizer is not None else None
    pre_state = json.loads(backend.pre_tokenizer.__getstate__()) if backend.pre_tokenizer is not None else None
    added_decoder = backend.get_added_tokens_decoder()
    meta: dict[str, Any] = {
        "normalizer": norm_state,
        "pre_tokenizer": pre_state,
        "vocab_size_base": backend.get_vocab_size(with_added_tokens=False),
        "vocab_size_total": backend.get_vocab_size(with_added_tokens=True),
        "added_count": len(added_decoder),
        "has_normalized_added": any(tok.normalized for tok in added_decoder.values()),
    }

    if tok_file and os.path.isfile(tok_file):
        raw = Path(tok_file).read_bytes()
        # Inspect only the section before "vocab" (holding added_tokens and model header) to match live state.
        head_idx = raw.find(b'"vocab"')
        if head_idx > 0:
            header_slice = raw[:head_idx]
            added_matches = header_slice.count(b'"lstrip":') == meta["added_count"] and (
                meta["added_count"] > 0
                or b'"added_tokens": []' in header_slice
                or b'"added_tokens":[]' in header_slice
            )
            if added_matches:
                meta.update(_parse_model_header(header_slice))
                return raw, meta

    raw = backend.to_str().encode("utf-8")
    head_idx = raw.find(b'"vocab"')
    header_slice = raw[:head_idx] if head_idx > 0 else raw
    meta.update(_parse_model_header(header_slice))
    return raw, meta


def _verify_engine_probes(
    lib: ctypes.CDLL, engine: int, backend: Any, config: PreprocessingConfig, eos_id: int | None
) -> bool:
    """Confirm bit-exact parity against ``backend`` on diverse ASCII, contraction, and Unicode 16.0 probes."""
    add_eos = config.append_eos and eos_id is not None
    truncate = not config.pack_sequences
    cap = config.max_length - 1 if (truncate and add_eos) else config.max_length
    out_buf = np.empty(4096, dtype=np.int32)
    for text in (*_PROBE_STRINGS, unicode_canary_text()):
        encoded = text.encode("utf-8")
        got_len = lib.bpe_encode_probe(engine, encoded, len(encoded), out_buf.ctypes.data, len(out_buf))
        if got_len == -2:
            continue
        if got_len < 0:
            return False
        expected = backend.encode(text, add_special_tokens=False).ids
        if truncate and len(expected) > cap:
            expected = expected[:cap]
        if add_eos:
            expected = expected + [eos_id]
        if out_buf[:got_len].tolist() != expected:
            logger.debug("Native byte-BPE probe mismatch on %r; falling back to HF map.", text[:40])
            return False
    return True


def _build_chunk_descriptors(col: pa.ChunkedArray) -> tuple[Any, list[pa.Array], int]:
    """Pin Arrow chunk arrays and populate C descriptors for zero-copy UTF-8 access."""
    chunks = col.chunks
    descs = (_TextChunkDesc * len(chunks))()
    row_cursor = 0
    for idx, chunk in enumerate(chunks):
        bufs = chunk.buffers()
        val_ptr = bufs[0].address if (bufs[0] is not None and chunk.null_count > 0) else 0
        offs_ptr = bufs[1].address if len(bufs) > 1 and bufs[1] is not None else 0
        data_ptr = bufs[2].address if len(bufs) > 2 and bufs[2] is not None else 0
        is_large = pa.types.is_large_string(chunk.type)
        descs[idx].data = data_ptr
        descs[idx].offs64 = offs_ptr if is_large else 0
        descs[idx].offs32 = 0 if is_large else offs_ptr
        descs[idx].validity = val_ptr
        descs[idx].array_offset = chunk.offset
        descs[idx].row_start = row_cursor
        row_cursor += len(chunk)
        descs[idx].row_end = row_cursor
    return descs, chunks, row_cursor


def _encode_fallbacks_hf(
    lib: ctypes.CDLL,
    job: int,
    num_chunks: int,
    chunk_rows: int,
    col: pa.ChunkedArray,
    backend: Any,
    eos_id: int | None,
    append_eos: bool,
    max_length: int,
    truncate: bool,
    do_pack: bool,
    pack_split: bool,
) -> None:
    """Resolve the rare rows containing added tokens through HF's backend tokenizer for 100% parity."""
    add_eos = append_eos and eos_id is not None
    cap = max_length - 1 if (truncate and add_eos) else max_length
    idx_buf = np.empty(chunk_rows, dtype=np.int32)
    for cid in range(num_chunks):
        count = lib.bpe_get_chunk_fallbacks(job, cid, idx_buf.ctypes.data)
        if count <= 0:
            continue
        local_ids = idx_buf[:count].copy()
        base_row = cid * chunk_rows
        texts = [col[base_row + int(li)].as_py() for li in local_ids]
        encodings = backend.encode_batch_fast(texts, add_special_tokens=False)
        vals_parts: list[np.ndarray] = []
        offs = np.empty(count + 1, dtype=np.int32)
        offs[0] = 0
        pos = 0
        for i, enc in enumerate(encodings):
            ids = enc.ids
            if truncate and len(ids) > cap:
                ids = ids[:cap]
            if add_eos:
                ids.append(eos_id)
            arr = np.asarray(ids, dtype=np.int32)
            vals_parts.append(arr)
            pos += len(arr)
            offs[i + 1] = pos
        vals = np.concatenate(vals_parts) if vals_parts else np.empty(0, dtype=np.int32)
        lib.bpe_fill_chunk_fallbacks(
            job,
            cid,
            local_ids.ctypes.data,
            vals.ctypes.data,
            offs.ctypes.data,
            count,
            1 if do_pack else 0,
            max_length,
            1 if pack_split else 0,
        )


def _assemble_packed_table(lib: ctypes.CDLL, job: int) -> pa.Table:
    tot_rows, tot_toks, tot_seqs = ctypes.c_int64(), ctypes.c_int64(), ctypes.c_int64()
    lib.bpe_get_packed_totals(job, ctypes.byref(tot_rows), ctypes.byref(tot_toks), ctypes.byref(tot_seqs))
    n_rows, n_toks, n_seqs = tot_rows.value, tot_toks.value, tot_seqs.value
    dst_vals = np.empty(n_toks, dtype=np.int32)
    dst_sl_vals = np.empty(n_seqs, dtype=np.int32)
    if n_toks <= _INT32_OFFSET_CAP and n_seqs <= _INT32_OFFSET_CAP:
        dst_offs = np.empty(n_rows + 1, dtype=np.int32)
        dst_sl_offs = np.empty(n_rows + 1, dtype=np.int32)
        lib.bpe_copy_packed32(
            job, dst_vals.ctypes.data, dst_offs.ctypes.data, dst_sl_vals.ctypes.data, dst_sl_offs.ctypes.data
        )
        ids_arr = pa.ListArray.from_arrays(pa.array(dst_offs, type=pa.int32()), pa.array(dst_vals, type=pa.int32()))
        sl_arr = pa.ListArray.from_arrays(
            pa.array(dst_sl_offs, type=pa.int32()), pa.array(dst_sl_vals, type=pa.int32())
        )
    else:
        dst_offs = np.empty(n_rows + 1, dtype=np.int64)
        dst_sl_offs = np.empty(n_rows + 1, dtype=np.int64)
        lib.bpe_copy_packed64(
            job, dst_vals.ctypes.data, dst_offs.ctypes.data, dst_sl_vals.ctypes.data, dst_sl_offs.ctypes.data
        )
        ids_arr = pa.LargeListArray.from_arrays(
            pa.array(dst_offs, type=pa.int64()), pa.array(dst_vals, type=pa.int32())
        )
        sl_arr = pa.LargeListArray.from_arrays(
            pa.array(dst_sl_offs, type=pa.int64()), pa.array(dst_sl_vals, type=pa.int32())
        )
    return pa.table({"input_ids": ids_arr, "seq_lengths": sl_arr})


def _assemble_unpacked_table(lib: ctypes.CDLL, job: int, include_attention_mask: bool) -> tuple[pa.Table, int]:
    tot_rows, tot_toks = ctypes.c_int64(), ctypes.c_int64()
    lib.bpe_get_unpacked_totals(job, ctypes.byref(tot_rows), ctypes.byref(tot_toks))
    n_rows, n_toks = tot_rows.value, tot_toks.value
    dst_vals = np.empty(n_toks, dtype=np.int32)
    if n_toks <= _INT32_OFFSET_CAP:
        dst_offs = np.empty(n_rows + 1, dtype=np.int32)
        lib.bpe_copy_unpacked32(job, dst_vals.ctypes.data, dst_offs.ctypes.data)
        offs_pa = pa.array(dst_offs, type=pa.int32())
        ids_arr = pa.ListArray.from_arrays(offs_pa, pa.array(dst_vals, type=pa.int32()))
        columns: dict[str, pa.Array] = {"input_ids": ids_arr}
        if include_attention_mask:
            ones = np.ones(n_toks, dtype=np.int32)
            columns["attention_mask"] = pa.ListArray.from_arrays(offs_pa, pa.array(ones, type=pa.int32()))
    else:
        dst_offs = np.empty(n_rows + 1, dtype=np.int64)
        lib.bpe_copy_unpacked64(job, dst_vals.ctypes.data, dst_offs.ctypes.data)
        offs_pa = pa.array(dst_offs, type=pa.int64())
        ids_arr = pa.LargeListArray.from_arrays(offs_pa, pa.array(dst_vals, type=pa.int32()))
        columns = {"input_ids": ids_arr}
        if include_attention_mask:
            ones = np.ones(n_toks, dtype=np.int32)
            columns["attention_mask"] = pa.LargeListArray.from_arrays(offs_pa, pa.array(ones, type=pa.int32()))
    return pa.table(columns), n_rows


def encode_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    config: PreprocessingConfig,
    split_name: str,
    *,
    pack_strategy: str | None = None,
) -> Dataset | None:
    """Fast native byte-level BPE encoding (and optional fused BFD packing) for raw-text datasets.

    Returns ``None`` when the tokenizer, column type, or compiler environment is outside the verified fast path so the
    caller falls back to the standard HuggingFace ``datasets.map`` pipeline.
    """
    if (
        config.mode != "text"
        or config.tokenizer_backend != "hf"
        or config.train_on_completions_only
        or type(tokenizer) is GigatokenTokenizerProxy
        or len(dataset) == 0
    ):
        return None
    if pack_strategy is not None and pack_strategy not in ("bfd", "bfd_split"):
        return None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or config.text_field not in dataset.column_names:
        return None

    lib = _load_compiled_library()
    if lib is None:
        return None

    arrow_col = dataset.data.column(config.text_field)
    if not (pa.types.is_string(arrow_col.type) or pa.types.is_large_string(arrow_col.type)):
        return None
    if dataset._indices is not None:
        arrow_col = pc.take(arrow_col, dataset._indices.column(0))

    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else -1
    truncate = not config.pack_sequences
    engine = _consume_prefetched_engine(lib, tokenizer, backend)
    if engine is not None:
        lib.bpe_set_config(engine, eos_id, 1 if config.append_eos else 0, config.max_length, 1 if truncate else 0)
    else:
        json_bytes, meta = _resolve_tokenizer_json_bytes(tokenizer, backend)
        if (
            meta["normalizer"] is not None
            or not meta["model_bpe"]
            or meta["byte_fallback"]
            or meta["has_dropout"]
            or meta["has_affix"]
            or meta["has_normalized_added"]
        ):
            return None

        lexer_id = resolve_lexer_id(meta["pre_tokenizer"])
        if lexer_id is None:
            return None

        st1, st2 = decode_unicode_tables()
        engine = lib.bpe_create_from_json(
            json_bytes,
            len(json_bytes),
            st1.ctypes.data,
            st2.ctypes.data,
            len(st2),
            lexer_id,
            1 if meta["ignore_merges"] else 0,
            eos_id,
            1 if config.append_eos else 0,
            config.max_length,
            1 if truncate else 0,
        )
        if not engine:
            return None

    try:
        if not _verify_engine_probes(lib, engine, backend, config, tokenizer.eos_token_id):
            return None

        original_len = len(dataset)
        num_threads = resolve_map_num_proc(config.num_proc)
        op_name = (
            f"tokenizing and packing {split_name}"
            if pack_strategy is not None
            else f"map operation (tokenizing {split_name})"
        )

        def _execute() -> Dataset:
            descs, _pinned_chunks, total_rows = _build_chunk_descriptors(arrow_col)
            has_empty = bool(lib.bpe_has_empty_or_null(descs, len(descs)))
            pack_split = pack_strategy == "bfd_split"
            # Fuse BFD packing inside worker threads when no empty rows shift 1000-row batch boundaries.
            fuse_in_workers = pack_strategy is not None and not has_empty
            num_chunks = (total_rows + _PACK_BATCH_ROWS - 1) // _PACK_BATCH_ROWS
            job = lib.bpe_run_mt(
                engine,
                descs,
                len(descs),
                total_rows,
                _PACK_BATCH_ROWS,
                num_threads,
                1 if fuse_in_workers else 0,
                config.max_length,
                1 if pack_split else 0,
            )
            try:
                _encode_fallbacks_hf(
                    lib,
                    job,
                    num_chunks,
                    _PACK_BATCH_ROWS,
                    arrow_col,
                    backend,
                    tokenizer.eos_token_id,
                    config.append_eos,
                    config.max_length,
                    truncate,
                    fuse_in_workers,
                    pack_split,
                )
                if fuse_in_workers:
                    table = _assemble_packed_table(lib, job)
                    valid_rows = total_rows
                else:
                    unpacked_tbl, valid_rows = _assemble_unpacked_table(
                        lib, job, include_attention_mask=(pack_strategy is None)
                    )
                    if original_len > 0 and valid_rows == 0:
                        raise ValueError(
                            f"Every example in the '{split_name}' split was dropped during tokenization "
                            f"({original_len} → 0). The usual cause is a wrong field name "
                            f"(check conversation_field / text_field) or an assistant_message_template that does "
                            f"not match the rendered assistant turn, not max_length={config.max_length}. "
                            f"Inspect one raw example against the config."
                        )
                    if pack_strategy is not None:
                        ids_col = unpacked_tbl.column("input_ids").combine_chunks()
                        vals_np = ids_col.values.to_numpy(zero_copy_only=False)
                        offs_np = ids_col.offsets.to_numpy(zero_copy_only=False)
                        is_o64 = offs_np.dtype == np.int64
                        pack_job = lib.bpe_pack_filtered_mt(
                            vals_np.ctypes.data,
                            offs_np.ctypes.data if is_o64 else 0,
                            0 if is_o64 else offs_np.ctypes.data,
                            valid_rows,
                            _PACK_BATCH_ROWS,
                            num_threads,
                            config.max_length,
                            1 if pack_split else 0,
                        )
                        try:
                            table = _assemble_packed_table(lib, pack_job)
                        finally:
                            lib.bpe_free_job(pack_job)
                    else:
                        table = unpacked_tbl
            finally:
                lib.bpe_free_job(job)

            report_rejected_rows(
                original_len, valid_rows, f"tokenization of '{split_name}' (rows over max_length={config.max_length})"
            )
            fp_src = (
                f"{rank_stable_dataset_id(dataset)}|{config.text_field}|{config.max_length}|"
                f"{config.append_eos}|{eos_id}|{pack_strategy}|{split_name}"
            )
            fp = hashlib.md5(fp_src.encode()).hexdigest()[:16]
            result_ds = Dataset(table, fingerprint=fp)
            stamp_cache_key(result_ds, f"byte_bpe_{fp}")
            return result_ds

        return run_load_rank_first(_execute, op_name)
    finally:
        lib.bpe_destroy(engine)

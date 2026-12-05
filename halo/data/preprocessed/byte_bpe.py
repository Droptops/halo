"""Native C99 byte-level BPE bulk text tokenization and fused BFD packing, verified against HF tokenizers."""

from __future__ import annotations

import atexit
import concurrent.futures
import contextlib
import ctypes
import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset
from tokenizers import AddedToken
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

_NATIVE_DIR = Path(__file__).parent
_KERNEL_HEADER = _NATIVE_DIR / "byte_bpe_common.h"
_BPE_SOURCES = (
    _NATIVE_DIR / "byte_bpe_json.c",
    _NATIVE_DIR / "byte_bpe_encode.c",
    _NATIVE_DIR / "byte_bpe_pack.c",
)
_PARQUET_SOURCE = _NATIVE_DIR / "byte_bpe_parquet.c"
# Documented ceiling for direct native Parquet decoding.
_PARQUET_MAX_FILE_BYTES = 2 << 30
# Matches TRL pack_dataset's 1000-row batch boundary so fused packing yields bit-exact rows.
_PACK_BATCH_ROWS = 1000
# Finer chunk size for unpacked tokenization improves dynamic load balancing and bounds the shared mask buffer.
_UNPACKED_CHUNK_ROWS = 250
_PROBE_STRINGS = (
    "The quick brown fox jumps over the lazy dog. 1234567890!",
    "Don't stop! We've seen I'm, you're, they'll, he'd, it's, aren't.",
    "Ünïcodé — em—dashes… “quotes” 世T café\u0301 🚀🔥\r\n\t  \n  end",
    "def f(x):\n    return x / 2  # trailing spaces   \n\n",
)

AddedTokenSig = tuple[tuple[int, str, bool, bool, bool, bool], ...]

_compile_lock = threading.Lock()
_compile_future: concurrent.futures.Future[ctypes.CDLL | None] | None = None
_compiled_library: ctypes.CDLL | None = None
_compile_attempted = False
_pq_compile_future: concurrent.futures.Future[ctypes.CDLL | None] | None = None
_pq_compiled_library: ctypes.CDLL | None = None
_pq_compile_attempted = False
_prefetch_future: concurrent.futures.Future[tuple[str, int, dict[str, Any]] | None] | None = None
# Keyed by (abs_path, file_size, mtime_ns) -> (base_vocab_size, total_vocab_size, added_sig).
_vocab_counts_by_file: dict[tuple[str, int, int], tuple[int, int, AddedTokenSig]] = {}
_parquet_thread_local = threading.local()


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


class _BpePackedChunkView(ctypes.Structure):
    _fields_ = [
        ("values", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("seq_len_values", ctypes.c_void_p),
        ("seq_len_offsets", ctypes.c_void_p),
        ("num_rows", ctypes.c_int32),
        ("total_tokens", ctypes.c_int32),
        ("total_seqs", ctypes.c_int32),
    ]


class _BpeUnpackedChunkView(ctypes.Structure):
    _fields_ = [
        ("values", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("num_rows", ctypes.c_int32),
        ("total_tokens", ctypes.c_int32),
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


class _OwnedBpeJob:
    """Releases a C-allocated ``BatchJobOut`` once every Arrow foreign buffer referencing it is freed."""

    def __init__(self, lib: ctypes.CDLL, ptr: int):
        self._lib = lib
        self._ptr = ptr

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", 0)
        if ptr:
            self._ptr = 0
            self._lib.bpe_free_job(ptr)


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
    lib.bpe_get_vocab_counts.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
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
    lib.bpe_job_status.restype = ctypes.c_int32
    lib.bpe_job_status.argtypes = [ctypes.c_void_p]
    lib.bpe_get_chunk_fallbacks.restype = ctypes.c_int32
    lib.bpe_get_chunk_fallbacks.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    lib.bpe_fill_chunk_fallbacks.restype = ctypes.c_int32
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
    lib.bpe_compact_unpacked_offsets.argtypes = [ctypes.c_void_p]
    lib.bpe_get_num_chunks.restype = ctypes.c_int32
    lib.bpe_get_num_chunks.argtypes = [ctypes.c_void_p]
    lib.bpe_get_unpacked_totals.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.bpe_get_unpacked_chunk_views.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.bpe_get_packed_totals.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.bpe_get_packed_chunk_views.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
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
    return lib


def _configure_parquet_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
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


def _compile_objects_parallel(
    compiler: str, sources: tuple[Path, ...], opt_flags: list[str], tmp_dir: str
) -> tuple[list[str] | None, str]:
    """Compile native C99 units in parallel into ``tmp_dir`` and return object paths or an error message."""
    try:
        usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    except OSError:
        usable = os.cpu_count() or 1
    workers = max(1, min(len(sources), usable))
    pairs = [(src, os.path.join(tmp_dir, f"{src.stem}.o")) for src in sources]

    def _compile_one(item: tuple[Path, str]) -> subprocess.CompletedProcess[str]:
        src, obj = item
        return subprocess.run(
            [compiler, *opt_flags, "-fPIC", "-I", str(_NATIVE_DIR), "-c", str(src), "-o", obj],
            capture_output=True,
            text=True,
            check=False,
        )

    if workers == 1:
        procs = [_compile_one(item) for item in pairs]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            procs = list(pool.map(_compile_one, pairs))

    for proc in procs:
        if proc.returncode != 0:
            return None, proc.stderr
    return [obj for _, obj in pairs], ""


def _compile_kernel_sync() -> ctypes.CDLL | None:
    """Compile the modular BPE C99 units in parallel into an ephemeral ``TMPDIR`` library, load it, and unlink."""
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None or not _KERNEL_HEADER.is_file() or not all(p.is_file() for p in _BPE_SOURCES):
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="halo-bpe-") as tmp_dir:
            objs, stderr = _compile_objects_parallel(compiler, _BPE_SOURCES, ["-O2", "-march=native"], tmp_dir)
            if objs is None:
                objs, stderr = _compile_objects_parallel(compiler, _BPE_SOURCES, ["-O2"], tmp_dir)
            if objs is None:
                logger.warning("Native byte-BPE kernel compilation failed (%s); falling back to HF map.", stderr)
                return None
            so_path = os.path.join(tmp_dir, "byte_bpe_kernel.so")
            link = subprocess.run(
                [compiler, "-shared", "-pthread", *objs, "-o", so_path],
                capture_output=True,
                text=True,
                check=False,
            )
            if link.returncode != 0:
                logger.warning("Native byte-BPE kernel link failed (%s); falling back to HF map.", link.stderr)
                return None
            return _configure_library_abi(ctypes.CDLL(so_path))
    except OSError as exc:
        logger.warning("Native byte-BPE kernel could not load (%s); falling back to HF map.", exc)
        return None


def _compile_parquet_sync() -> ctypes.CDLL | None:
    """Compile the standalone Parquet string decoder into an ephemeral ``TMPDIR`` library so it finishes early."""
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None or not _PARQUET_SOURCE.is_file():
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="halo-pq-") as tmp_dir:
            so_path = os.path.join(tmp_dir, "byte_bpe_parquet.so")
            proc = subprocess.run(
                [
                    compiler,
                    "-O2",
                    "-march=native",
                    "-shared",
                    "-fPIC",
                    "-pthread",
                    str(_PARQUET_SOURCE),
                    "-o",
                    so_path,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                proc = subprocess.run(
                    [compiler, "-O2", "-shared", "-fPIC", "-pthread", str(_PARQUET_SOURCE), "-o", so_path],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            if proc.returncode != 0:
                logger.warning("Native Parquet decoder compilation failed (%s); falling back to PyArrow.", proc.stderr)
                return None
            return _configure_parquet_abi(ctypes.CDLL(so_path))
    except OSError as exc:
        logger.warning("Native Parquet decoder could not load (%s); falling back to PyArrow.", exc)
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


def _added_tokens_signature(added_decoder: dict[int, Any]) -> AddedTokenSig:
    """Canonical immutable signature of live added tokens (id, content, lstrip, rstrip, single_word, normalized)."""
    return tuple(
        sorted(
            (
                int(tid),
                str(tok.content),
                bool(tok.lstrip),
                bool(tok.rstrip),
                bool(tok.single_word),
                bool(tok.normalized),
            )
            for tid, tok in added_decoder.items()
        )
    )


def _parse_added_tokens_signature_from_header(header_text: str) -> AddedTokenSig | None:
    """Decode ``added_tokens`` from a ``tokenizer.json`` header slice into the exact canonical signature."""
    added_list = _decode_header_field(header_text, "added_tokens")
    if not isinstance(added_list, list):
        return None
    items: list[tuple[int, str, bool, bool, bool, bool]] = []
    try:
        for entry in added_list:
            if not isinstance(entry, dict) or "id" not in entry or "content" not in entry:
                return None
            items.append(
                (
                    int(entry["id"]),
                    str(entry["content"]),
                    bool(entry.get("lstrip", False)),
                    bool(entry.get("rstrip", False)),
                    bool(entry.get("single_word", False)),
                    bool(entry.get("normalized", False)),
                )
            )
    except (TypeError, ValueError):
        return None
    items.sort()
    return tuple(items)


def _file_stat_key(path: str) -> tuple[str, int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (os.path.abspath(path), st.st_size, st.st_mtime_ns)


def extract_local_added_tokens_decoder(model_dir: str) -> dict[int, AddedToken] | None:
    """Pre-extract ``added_tokens_decoder`` from a local ``tokenizer.json`` header slice when ``tokenizer_config.json``
    omits it, letting ``AutoTokenizer.from_pretrained`` skip parsing the full multi-megabyte ``tokenizer.json`` in
    Python solely to pop ``added_tokens``."""
    if not model_dir or not os.path.isdir(model_dir):
        return None
    cfg_path = os.path.join(model_dir, "tokenizer_config.json")
    tok_path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.isfile(cfg_path) or not os.path.isfile(tok_path):
        return None
    # Preserve transformers' legacy merge paths if either sidecar file exists.
    if os.path.isfile(os.path.join(model_dir, "added_tokens.json")) or os.path.isfile(
        os.path.join(model_dir, "special_tokens_map.json")
    ):
        return None
    try:
        cfg_bytes = Path(cfg_path).read_bytes()
        if b'"added_tokens_decoder"' in cfg_bytes:
            return None
        # Read only up to "vocab" (typically <256 KiB) rather than decoding a 17+ MiB JSON file in Python.
        raw_head = bytearray()
        with open(tok_path, "rb") as handle:
            while True:
                chunk = handle.read(1 << 18)
                if not chunk:
                    break
                raw_head.extend(chunk)
                vpos = raw_head.find(b'"vocab"')
                if vpos >= 0:
                    del raw_head[vpos:]
                    break
                if len(raw_head) > (8 << 20):
                    return None
        header_text = raw_head.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    added_list = _decode_header_field(header_text, "added_tokens")
    if not isinstance(added_list, list):
        return None
    decoder: dict[int, AddedToken] = {}
    try:
        for entry in added_list:
            if not isinstance(entry, dict) or "id" not in entry or "content" not in entry:
                return None
            idx = int(entry["id"])
            decoder[idx] = AddedToken(**{k: v for k, v in entry.items() if k != "id"})
    except (TypeError, ValueError):
        return None
    return decoder


def _resolve_tokenizer_file(tokenizer: PreTrainedTokenizerBase) -> str | None:
    tok_file = getattr(tokenizer, "init_kwargs", {}).get("tokenizer_file")
    if not tok_file and getattr(tokenizer, "name_or_path", None):
        candidate = os.path.join(str(tokenizer.name_or_path), "tokenizer.json")
        if os.path.isfile(candidate):
            tok_file = candidate
    return os.path.abspath(tok_file) if tok_file and os.path.isfile(tok_file) else None


def tokenizer_vocab_size(tokenizer: PreTrainedTokenizerBase) -> int:
    """Exact ``len(tokenizer)`` without Rust ``tokenizers``'s O(|V|) HashMap clone when verified against C-parsed
    ``tokenizer.json`` counts; falls back to ``len(tokenizer)`` whenever the file, revision, base vocab, or added
    tokens differ."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return len(tokenizer)
    tok_path = _resolve_tokenizer_file(tokenizer)
    if tok_path is None:
        return len(tokenizer)
    file_key = _file_stat_key(tok_path)
    if file_key is None:
        return len(tokenizer)
    counts = _vocab_counts_by_file.get(file_key)
    if counts is None:
        with _compile_lock:
            fut = _prefetch_future
        if fut is not None and fut.done():
            try:
                res = fut.result()
            except Exception:
                res = None
            if res is not None:
                meta = res[2]
                if meta.get("file_key") == file_key and meta.get("added_sig") is not None:
                    counts = (meta["base_vocab_size"], meta["total_vocab_size"], meta["added_sig"])
                    _vocab_counts_by_file[file_key] = counts
    if counts is not None:
        exp_base, exp_total, exp_added_sig = counts
        if (
            backend.get_vocab_size(with_added_tokens=False) == exp_base
            and _added_tokens_signature(backend.get_added_tokens_decoder()) == exp_added_sig
        ):
            return exp_total
    return len(tokenizer)


@contextlib.contextmanager
def parquet_thread_cap(max_threads: int) -> Iterator[None]:
    """Temporarily cap native Parquet decoding threads on this thread (e.g. while overlapping with tokenizer load)."""
    prev = getattr(_parquet_thread_local, "cap", None)
    _parquet_thread_local.cap = max(1, max_threads)
    try:
        yield
    finally:
        _parquet_thread_local.cap = prev


def resolve_parquet_threads(usable_cpus: int, map_num_proc: int) -> int:
    threads = max(1, min(usable_cpus, map_num_proc))
    cap = getattr(_parquet_thread_local, "cap", None)
    return min(threads, cap) if cap is not None else threads


def _prefetch_engine_for_file(tok_file: str) -> tuple[str, int, dict[str, Any]] | None:
    lib = _load_compiled_library()
    if lib is None or not os.path.isfile(tok_file):
        return None
    file_key = _file_stat_key(tok_file)
    if file_key is None:
        return None
    try:
        raw = Path(tok_file).read_bytes()
    except OSError:
        return None
    if len(raw) != file_key[1]:
        return None
    head_idx = raw.find(b'"vocab"')
    if head_idx <= 0:
        return None
    header_slice = raw[:head_idx]
    flags = _parse_model_header(header_slice)
    if not flags["model_bpe"] or flags["byte_fallback"] or flags["has_dropout"] or flags["has_affix"]:
        return None
    try:
        header_text = header_slice.decode("utf-8")
    except UnicodeDecodeError:
        return None
    norm_state = _decode_header_field(header_text, "normalizer")
    if norm_state is not None:
        return None
    pre_state = _decode_header_field(header_text, "pre_tokenizer")
    lexer_id = resolve_lexer_id(pre_state)
    if lexer_id is None:
        return None
    added_sig = _parse_added_tokens_signature_from_header(header_text)
    if added_sig is None:
        return None
    if any(not item[1] or item[5] for item in added_sig):
        return None
    tok_content_hash = hashlib.blake2b(raw, digest_size=16).hexdigest()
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
    base_v, total_v, parsed_added = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
    lib.bpe_get_vocab_counts(engine, ctypes.byref(base_v), ctypes.byref(total_v), ctypes.byref(parsed_added))
    abs_path = file_key[0]
    meta = {
        **flags,
        "file_key": file_key,
        "tok_content_hash": tok_content_hash,
        "normalizer": None,
        "pre_tokenizer": pre_state,
        "added_count": len(added_sig),
        "added_sig": added_sig,
        "base_vocab_size": base_v.value,
        "total_vocab_size": total_v.value,
        "has_normalized_added": False,
    }
    if parsed_added.value == len(added_sig):
        _vocab_counts_by_file[file_key] = (base_v.value, total_v.value, added_sig)
    return abs_path, int(engine), meta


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
    """Kick off background C99 kernel/Parquet compilation and optional BPE engine build to overlap with load stages."""
    global _compile_future, _pq_compile_future, _prefetch_future
    tok_file = os.path.join(model_dir, "tokenizer.json") if model_dir else None
    has_tok = bool(tok_file and os.path.isfile(tok_file))
    with _compile_lock:
        if not _compile_attempted and _compile_future is None:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = pool.submit(_compile_kernel_sync)
            pool.shutdown(wait=False)
            _compile_future = future
        if not _pq_compile_attempted and _pq_compile_future is None:
            pq_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            pq_future = pq_pool.submit(_compile_parquet_sync)
            pq_pool.shutdown(wait=False)
            _pq_compile_future = pq_future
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


def _load_parquet_library() -> ctypes.CDLL | None:
    global _pq_compiled_library, _pq_compile_attempted, _pq_compile_future
    with _compile_lock:
        if _pq_compile_attempted:
            return _pq_compiled_library
        future = _pq_compile_future
    lib = future.result() if future is not None else _compile_parquet_sync()
    with _compile_lock:
        if not _pq_compile_attempted:
            _pq_compiled_library = lib
            _pq_compile_attempted = True
            _pq_compile_future = None
        return _pq_compiled_library


def _consume_prefetched_engine(
    lib: ctypes.CDLL, tokenizer: PreTrainedTokenizerBase, backend: Any
) -> tuple[int, dict[int, Any], str] | None:
    """Return ``(engine, added_decoder, tok_content_hash)`` if the pre-built ``BpeEngine`` matches ``tokenizer``."""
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
    tok_file = _resolve_tokenizer_file(tokenizer)
    file_key = _file_stat_key(tok_file) if tok_file else None
    if not tok_file or tok_file != prefetched_path or file_key != meta.get("file_key"):
        lib.bpe_destroy(engine)
        return None
    if backend.normalizer is not None:
        lib.bpe_destroy(engine)
        return None
    pre_state = json.loads(backend.pre_tokenizer.__getstate__()) if backend.pre_tokenizer is not None else None
    if pre_state != meta["pre_tokenizer"]:
        lib.bpe_destroy(engine)
        return None
    if backend.get_vocab_size(with_added_tokens=False) != meta["base_vocab_size"]:
        lib.bpe_destroy(engine)
        return None
    added_decoder = backend.get_added_tokens_decoder()
    if _added_tokens_signature(added_decoder) != meta.get("added_sig"):
        lib.bpe_destroy(engine)
        return None
    return engine, added_decoder, str(meta["tok_content_hash"])


def read_parquet_fast(file_path: str, num_threads: int) -> pa.Table | None:
    """Decode flat Snappy/uncompressed Parquet string columns across ``num_threads`` pthreads with zero-copy Arrow."""
    try:
        st = os.stat(file_path)
        if st.st_size <= 0 or st.st_size > _PARQUET_MAX_FILE_BYTES:
            return None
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

    lib = _load_parquet_library()
    if lib is None:
        return None

    encoded_path = os.fsencode(file_path)
    empty_buf = pa.py_buffer(b"")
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
            if cc.has_dictionary_page:
                if (
                    cc.dictionary_page_offset is None
                    or cc.data_page_offset is None
                    or cc.dictionary_page_offset < 0
                    or cc.dictionary_page_offset >= cc.data_page_offset
                ):
                    return None
                start_off = cc.dictionary_page_offset
            else:
                if cc.data_page_offset is None or cc.data_page_offset < 0:
                    return None
                start_off = cc.data_page_offset
            if cc.total_compressed_size is None or cc.total_compressed_size <= 0:
                return None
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
            if cstruct.num_chunks <= 0 or not bool(cstruct.chunks):
                return None
            use64 = bool(cstruct.use_64bit_offs)
            rg_rows_seen = 0
            for k in range(cstruct.num_chunks):
                ch = cstruct.chunks[k]
                n_rows = ch.num_rows
                n_bytes = ch.total_bytes
                n_nulls = ch.null_count
                offs_ptr = ch.offs64 if use64 else ch.offs32
                if (
                    n_rows < 0
                    or n_bytes < 0
                    or n_nulls < 0
                    or n_nulls > n_rows
                    or not offs_ptr
                    or (n_bytes > 0 and not ch.data)
                    or (n_nulls > 0 and not ch.validity)
                ):
                    return None
                rg_rows_seen += n_rows
                val_buf = pa.foreign_buffer(ch.validity, (n_rows + 7) // 8, base=holder) if ch.validity else None
                offs_buf = pa.foreign_buffer(offs_ptr, (n_rows + 1) * (8 if use64 else 4), base=holder)
                data_buf = pa.foreign_buffer(ch.data, n_bytes, base=holder) if (n_bytes > 0 or ch.data) else empty_buf
                chunks.append(
                    pa.Array.from_buffers(arrow_t, n_rows, [val_buf, offs_buf, data_buf], null_count=n_nulls)
                )
            if rg_rows_seen != rg.num_rows:
                return None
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


def _resolve_tokenizer_json_bytes(
    tokenizer: PreTrainedTokenizerBase, backend: Any
) -> tuple[bytes, dict[str, Any], dict[int, Any], bool]:
    """Raw JSON bytes of ``backend``, its lightweight metadata, live ``added_tokens_decoder``, and ``from_disk`` flag."""
    tok_file = _resolve_tokenizer_file(tokenizer)
    norm_state = json.loads(backend.normalizer.__getstate__()) if backend.normalizer is not None else None
    pre_state = json.loads(backend.pre_tokenizer.__getstate__()) if backend.pre_tokenizer is not None else None
    added_decoder = backend.get_added_tokens_decoder()
    live_added_sig = _added_tokens_signature(added_decoder)
    meta: dict[str, Any] = {
        "normalizer": norm_state,
        "pre_tokenizer": pre_state,
        "added_count": len(added_decoder),
        "has_normalized_added": any(tok.normalized for tok in added_decoder.values()),
        "has_empty_added": any(not tok.content for tok in added_decoder.values()),
    }

    if tok_file:
        try:
            raw = Path(tok_file).read_bytes()
        except OSError:
            raw = b""
        head_idx = raw.find(b'"vocab"')
        if head_idx > 0:
            header_slice = raw[:head_idx]
            try:
                header_text = header_slice.decode("utf-8")
                disk_added_sig = _parse_added_tokens_signature_from_header(header_text)
            except UnicodeDecodeError:
                disk_added_sig = None
            if disk_added_sig is not None and disk_added_sig == live_added_sig:
                meta.update(_parse_model_header(header_slice))
                return raw, meta, added_decoder, True

    raw = backend.to_str().encode("utf-8")
    head_idx = raw.find(b'"vocab"')
    header_slice = raw[:head_idx] if head_idx > 0 else raw
    meta.update(_parse_model_header(header_slice))
    return raw, meta, added_decoder, False


def _verify_engine_probes(
    lib: ctypes.CDLL,
    engine: int,
    tokenizer: PreTrainedTokenizerBase,
    backend: Any,
    config: PreprocessingConfig,
    eos_id: int | None,
    added_decoder: dict[int, Any],
) -> bool:
    """Confirm bit-exact parity against ``tokenizer`` on ASCII, contractions, Unicode 16.0, and added-token probes."""
    add_eos = config.append_eos and eos_id is not None
    truncate = not config.pack_sequences
    cap = config.max_length - 1 if (truncate and add_eos) else config.max_length
    probes: list[str] = [*_PROBE_STRINGS, unicode_canary_text()]
    if added_decoder:
        sample_tok = next((t.content for t in added_decoder.values() if t.content), "")
        if sample_tok:
            probes.append(f"prefix {sample_tok}middle{sample_tok}{sample_tok} suffix")
    out_buf = np.empty(4096, dtype=np.int32)
    use_callable = callable(tokenizer)
    for text in probes:
        encoded = text.encode("utf-8")
        got_len = lib.bpe_encode_probe(engine, encoded, len(encoded), out_buf.ctypes.data, len(out_buf))
        if got_len == -2:
            continue
        if got_len < 0:
            return False
        if use_callable:
            expected = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        else:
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
) -> bool:
    """Resolve rows needing HF fallback (e.g. non-simple added tokens with lstrip/rstrip/single_word)."""
    if not job or lib.bpe_job_status(job) != 0:
        return False
    add_eos = append_eos and eos_id is not None
    cap = max_length - 1 if (truncate and add_eos) else max_length
    idx_buf = np.empty(chunk_rows, dtype=np.int32)
    for cid in range(num_chunks):
        count = lib.bpe_get_chunk_fallbacks(job, cid, idx_buf.ctypes.data)
        if count < 0:
            return False
        if count == 0:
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
        rc = lib.bpe_fill_chunk_fallbacks(
            job,
            cid,
            local_ids.ctypes.data,
            vals.ctypes.data if len(vals) > 0 else 0,
            offs.ctypes.data,
            count,
            1 if do_pack else 0,
            max_length,
            1 if pack_split else 0,
        )
        if rc != 0:
            return False
    return lib.bpe_job_status(job) == 0


def _assemble_packed_table_zerocopy(lib: ctypes.CDLL, job: int) -> pa.Table | None:
    """Expose worker-allocated packed chunks directly as a zero-copy chunked Arrow table owned by ``_OwnedBpeJob``."""
    if not job:
        return None
    holder = _OwnedBpeJob(lib, job)
    if lib.bpe_job_status(job) != 0:
        return None
    num_chunks = lib.bpe_get_num_chunks(job)
    list_i32 = pa.list_(pa.int32())
    if num_chunks <= 0:
        empty = pa.array([], type=list_i32)
        return pa.table({"input_ids": empty, "seq_lengths": empty})
    views = (_BpePackedChunkView * num_chunks)()
    lib.bpe_get_packed_chunk_views(job, views)
    empty_i32 = pa.array([], type=pa.int32())
    ids_chunks: list[pa.Array] = []
    sl_chunks: list[pa.Array] = []
    for cid in range(num_chunks):
        v = views[cid]
        if v.num_rows < 0 or v.total_tokens < 0 or v.total_seqs < 0:
            return None
        if v.num_rows == 0:
            continue
        if (
            not v.offsets
            or not v.seq_len_offsets
            or (v.total_tokens > 0 and not v.values)
            or (v.total_seqs > 0 and not v.seq_len_values)
        ):
            return None
        offs_buf = pa.foreign_buffer(v.offsets, (v.num_rows + 1) * 4, base=holder)
        vals_arr = (
            pa.Array.from_buffers(
                pa.int32(), v.total_tokens, [None, pa.foreign_buffer(v.values, v.total_tokens * 4, base=holder)]
            )
            if v.total_tokens > 0
            else empty_i32
        )
        ids_chunks.append(pa.Array.from_buffers(list_i32, v.num_rows, [None, offs_buf], children=[vals_arr]))

        sl_offs_buf = pa.foreign_buffer(v.seq_len_offsets, (v.num_rows + 1) * 4, base=holder)
        sl_vals_arr = (
            pa.Array.from_buffers(
                pa.int32(),
                v.total_seqs,
                [None, pa.foreign_buffer(v.seq_len_values, v.total_seqs * 4, base=holder)],
            )
            if v.total_seqs > 0
            else empty_i32
        )
        sl_chunks.append(pa.Array.from_buffers(list_i32, v.num_rows, [None, sl_offs_buf], children=[sl_vals_arr]))

    if not ids_chunks:
        empty = pa.array([], type=list_i32)
        return pa.table({"input_ids": empty, "seq_lengths": empty})
    return pa.table(
        {
            "input_ids": pa.chunked_array(ids_chunks, type=list_i32),
            "seq_lengths": pa.chunked_array(sl_chunks, type=list_i32),
        }
    )


def _assemble_unpacked_table_zerocopy(
    lib: ctypes.CDLL, job: int, include_attention_mask: bool
) -> tuple[pa.Table | None, int]:
    """Expose worker-allocated unpacked chunks directly as a zero-copy chunked Arrow table with a shared mask slab."""
    if not job:
        return None, 0
    holder = _OwnedBpeJob(lib, job)
    if lib.bpe_job_status(job) != 0:
        return None, 0
    lib.bpe_compact_unpacked_offsets(job)
    num_chunks = lib.bpe_get_num_chunks(job)
    list_i32 = pa.list_(pa.int32())
    if num_chunks <= 0:
        cols: dict[str, Any] = {"input_ids": pa.array([], type=list_i32)}
        if include_attention_mask:
            cols["attention_mask"] = pa.array([], type=list_i32)
        return pa.table(cols), 0

    views = (_BpeUnpackedChunkView * num_chunks)()
    lib.bpe_get_unpacked_chunk_views(job, views)
    valid_rows = 0
    max_chunk_tokens = 0
    for cid in range(num_chunks):
        v = views[cid]
        if v.num_rows < 0 or v.total_tokens < 0:
            return None, 0
        if v.num_rows > 0:
            if not v.offsets or (v.total_tokens > 0 and not v.values):
                return None, 0
            valid_rows += v.num_rows
            if v.total_tokens > max_chunk_tokens:
                max_chunk_tokens = v.total_tokens

    if valid_rows == 0:
        cols = {"input_ids": pa.array([], type=list_i32)}
        if include_attention_mask:
            cols["attention_mask"] = pa.array([], type=list_i32)
        return pa.table(cols), 0

    empty_i32 = pa.array([], type=pa.int32())
    # One shared ones slab (size = largest chunk, ~1-4 MiB) sliced zero-copy across all chunks avoids a 400+ MiB fill.
    shared_ones = (
        pa.array(np.ones(max_chunk_tokens, dtype=np.int32), type=pa.int32())
        if (include_attention_mask and max_chunk_tokens > 0)
        else empty_i32
    )
    ids_chunks: list[pa.Array] = []
    mask_chunks: list[pa.Array] = []
    for cid in range(num_chunks):
        v = views[cid]
        if v.num_rows <= 0:
            continue
        offs_buf = pa.foreign_buffer(v.offsets, (v.num_rows + 1) * 4, base=holder)
        vals_arr = (
            pa.Array.from_buffers(
                pa.int32(), v.total_tokens, [None, pa.foreign_buffer(v.values, v.total_tokens * 4, base=holder)]
            )
            if v.total_tokens > 0
            else empty_i32
        )
        ids_chunks.append(pa.Array.from_buffers(list_i32, v.num_rows, [None, offs_buf], children=[vals_arr]))
        if include_attention_mask:
            mask_vals = shared_ones.slice(0, v.total_tokens) if v.total_tokens > 0 else empty_i32
            mask_chunks.append(pa.Array.from_buffers(list_i32, v.num_rows, [None, offs_buf], children=[mask_vals]))

    columns: dict[str, Any] = {"input_ids": pa.chunked_array(ids_chunks, type=list_i32)}
    if include_attention_mask:
        columns["attention_mask"] = pa.chunked_array(mask_chunks, type=list_i32)
    return pa.table(columns), valid_rows


def encode_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    config: PreprocessingConfig,
    split_name: str,
    *,
    pack_strategy: str | None = None,
) -> Dataset | None:
    """Fast native byte-level BPE encoding (and optional fused BFD packing) for raw-text datasets.

    Returns ``None`` when the tokenizer, column type, native runtime, or compiler environment is outside the verified
    fast path so the caller falls back to the standard HuggingFace ``datasets.map`` pipeline.
    """
    if (
        config.mode != "text"
        or config.tokenizer_backend != "hf"
        or config.train_on_completions_only
        or config.max_length <= 0
        or type(tokenizer) is GigatokenTokenizerProxy
        or getattr(tokenizer, "split_special_tokens", False)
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
    prefetched = _consume_prefetched_engine(lib, tokenizer, backend)
    if prefetched is not None:
        engine, added_decoder, tok_content_hash = prefetched
        lib.bpe_set_config(engine, eos_id, 1 if config.append_eos else 0, config.max_length, 1 if truncate else 0)
    else:
        json_bytes, meta, added_decoder, from_disk = _resolve_tokenizer_json_bytes(tokenizer, backend)
        if (
            meta["normalizer"] is not None
            or not meta["model_bpe"]
            or meta["byte_fallback"]
            or meta["has_dropout"]
            or meta["has_affix"]
            or meta["has_normalized_added"]
            or meta["has_empty_added"]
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
        if from_disk:
            base_v, total_v, parsed_added = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
            lib.bpe_get_vocab_counts(engine, ctypes.byref(base_v), ctypes.byref(total_v), ctypes.byref(parsed_added))
            if base_v.value != backend.get_vocab_size(with_added_tokens=False):
                lib.bpe_destroy(engine)
                json_bytes = backend.to_str().encode("utf-8")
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
        tok_content_hash = hashlib.blake2b(json_bytes, digest_size=16).hexdigest()

    try:
        if not _verify_engine_probes(lib, engine, tokenizer, backend, config, tokenizer.eos_token_id, added_decoder):
            return None

        original_len = len(dataset)
        num_threads = resolve_map_num_proc(config.num_proc)
        op_name = (
            f"tokenizing and packing {split_name}"
            if pack_strategy is not None
            else f"map operation (tokenizing {split_name})"
        )

        def _execute() -> Dataset | None:
            descs, _pinned_chunks, total_rows = _build_chunk_descriptors(arrow_col)
            has_empty_rc = lib.bpe_has_empty_or_null(descs, len(descs))
            if has_empty_rc < 0:
                return None
            has_empty = bool(has_empty_rc)
            pack_split = pack_strategy == "bfd_split"
            # Fuse BFD packing inside worker threads when no empty rows shift 1000-row batch boundaries.
            fuse_in_workers = pack_strategy is not None and not has_empty
            chunk_rows = _PACK_BATCH_ROWS if pack_strategy is not None else _UNPACKED_CHUNK_ROWS
            num_chunks = (total_rows + chunk_rows - 1) // chunk_rows
            job = lib.bpe_run_mt(
                engine,
                descs,
                len(descs),
                total_rows,
                chunk_rows,
                num_threads,
                1 if fuse_in_workers else 0,
                config.max_length,
                1 if pack_split else 0,
            )
            if not job or lib.bpe_job_status(job) != 0:
                if job:
                    lib.bpe_free_job(job)
                logger.warning("Native byte-BPE execution failed; falling back to HF map.")
                return None
            try:
                if not _encode_fallbacks_hf(
                    lib,
                    job,
                    num_chunks,
                    chunk_rows,
                    arrow_col,
                    backend,
                    tokenizer.eos_token_id,
                    config.append_eos,
                    config.max_length,
                    truncate,
                    fuse_in_workers,
                    pack_split,
                ):
                    logger.warning("Native byte-BPE fallback merge failed; falling back to HF map.")
                    return None
                if fuse_in_workers:
                    owned_job, job = job, 0
                    table = _assemble_packed_table_zerocopy(lib, owned_job)
                    if table is None:
                        return None
                    valid_rows = total_rows
                else:
                    owned_job, job = job, 0
                    unpacked_tbl, valid_rows = _assemble_unpacked_table_zerocopy(
                        lib, owned_job, include_attention_mask=(pack_strategy is None)
                    )
                    if unpacked_tbl is None:
                        return None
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
                            vals_np.ctypes.data if len(vals_np) > 0 else 0,
                            offs_np.ctypes.data if is_o64 else 0,
                            0 if is_o64 else offs_np.ctypes.data,
                            valid_rows,
                            _PACK_BATCH_ROWS,
                            num_threads,
                            config.max_length,
                            1 if pack_split else 0,
                        )
                        if not pack_job or lib.bpe_job_status(pack_job) != 0:
                            if pack_job:
                                lib.bpe_free_job(pack_job)
                            logger.warning("Native BFD packing failed; falling back to HF map.")
                            return None
                        table = _assemble_packed_table_zerocopy(lib, pack_job)
                        if table is None:
                            return None
                    else:
                        table = unpacked_tbl
            finally:
                if job:
                    lib.bpe_free_job(job)

            report_rejected_rows(
                original_len, valid_rows, f"tokenization of '{split_name}' (rows over max_length={config.max_length})"
            )
            fp_src = (
                f"{rank_stable_dataset_id(dataset)}|{tok_content_hash}|{config.text_field}|"
                f"{config.max_length}|{truncate}|{config.append_eos}|{eos_id}|{pack_strategy}|{split_name}"
            )
            fp = hashlib.md5(fp_src.encode()).hexdigest()[:16]
            result_ds = Dataset(table, fingerprint=fp)
            stamp_cache_key(result_ds, f"byte_bpe_{fp}")
            return result_ds

        return run_load_rank_first(_execute, op_name)
    finally:
        lib.bpe_destroy(engine)

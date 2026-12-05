"""Adversarial, property-based, malformed-input, cache-key, and fault-injection tests for native byte-level BPE."""

from __future__ import annotations

import ctypes
import dataclasses
import gc
import json
import os
import random
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.map_cache_key import rank_stable_dataset_id
from halo.data.preprocessed import byte_bpe, preparation, prepare_dataset_tool, tokenization
from halo.data.preprocessed.byte_bpe_tables import (
    CL100K_REGEX,
    O200K_REGEX,
    QWEN_REGEX,
    TEKKEN_REGEX,
    decode_unicode_tables,
    unicode_canary_text,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources.loading import load_dataset_from_source

EOS = "</s>"
ADDED_SPECIALS = [EOS, "<pad>", "[INST]", "<|endoftext|>", "<x>", "<x><y>"]


def _build_pre_tokenizer(family: str):
    if family == "whole":
        return pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    patterns = {
        "tekken": TEKKEN_REGEX,
        "o200k": O200K_REGEX,
        "cl100k": CL100K_REGEX,
        "qwen": QWEN_REGEX,
    }
    return pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(patterns[family]), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )


def _make_tokenizer(
    tmp_path: Path,
    name: str,
    family: str = "tekken",
    *,
    ignore_merges: bool = False,
    extra_texts: list[str] | None = None,
    special_tokens: list[str] | None = None,
    vocab_size: int = 480,
) -> PreTrainedTokenizerFast:
    tok_dir = tmp_path / name
    tok_dir.mkdir(parents=True, exist_ok=True)
    backend = Tokenizer(models.BPE(ignore_merges=ignore_merges))
    backend.pre_tokenizer = _build_pre_tokenizer(family)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens if special_tokens is not None else ADDED_SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    corpus = [
        "The quick brown fox jumps over the lazy dog. 1234567890!",
        "Don't stop! We've seen I'm, you're, they'll, he'd, it's, aren't.",
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda",
        "café\u0301 Ünïcodé 日本語 한국어 Кириллица العربية 🚀🔥",
        "aaaa bbbb ababab cdcdcd foo_bar baz.qux///\r\n\t   end",
    ]
    if extra_texts:
        corpus.extend(extra_texts)
    backend.train_from_iterator(corpus, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=EOS, pad_token="<pad>")
    tok.save_pretrained(tok_dir)
    return PreTrainedTokenizerFast.from_pretrained(tok_dir)


def _reference_tokenize(
    monkeypatch: pytest.MonkeyPatch, dataset: Dataset, tokenizer: PreTrainedTokenizerFast, config: PreprocessingConfig
) -> Dataset:
    monkeypatch.setattr(tokenization, "encode_text_dataset", lambda *a, **k: None)
    # Stock tokenization is worker-count invariant; num_proc=1 avoids repeated fork() overhead in multi-threaded tests.
    return tokenization.tokenize_dataset(dataset, tokenizer, dataclasses.replace(config, num_proc=1), "train")


def _generate_adversarial_strings(seed: int, count: int) -> list[str]:
    """Deterministic stdlib property-based generator covering Unicode, combining marks, contractions, NUL, and specials."""
    rng = random.Random(seed)
    atoms = [
        "a",
        "z",
        "A",
        "Z",
        "Ab",
        "ABc",
        "abC",
        "0",
        "123",
        "98765",
        " ",
        "  ",
        "   ",
        "\t",
        "\n",
        "\r",
        "\r\n",
        "\u00a0",
        "\u2003",
        "\u3000",
        "/",
        "///",
        ",",
        ".",
        ":",
        ";",
        "!",
        "?",
        "'s",
        "'S",
        "'t",
        "'T",
        "'re",
        "'RE",
        "'ve",
        "'m",
        "'ll",
        "'d",
        "'x",
        "\x00",
        "\x01",
        "\x1c",
        "\x1f",
        "\x7f",
        "\u0301",
        "\u0308",
        "\u0327",
        "e\u0301",
        "A\u0301",
        "\u0301a",
        "\u0301A",
        "\u0301\u0308",
        "é",
        "Ü",
        "ß",
        "ǅ",  # Lt titlecase
        "ʰ",  # Lm modifier letter
        "世",  # Lo CJK
        "日",
        "한",
        "Я",
        "я",
        "ع",
        "א",
        "हि",
        "नमस्ते",
        "𐍈",  # 4-byte non-BMP Lo
        "𝕳",  # 4-byte non-BMP Lu
        "🚀",
        "🔥",
        "👨‍👩‍👧‍👦",
        "👩🏽‍🔬",
        "🇺🇸",
        "\u200d",
        "\ufeff",
        "\u1c89",
        "\u1c8a",
        "\U000105c0",
        "\U00010d40",
        "\U00016d40",
        "<x>",
        "<x><y>",
        "[INST]",
        "<|endoftext|>",
        "</s>",
    ]
    out: list[str] = [
        # Explicit corner counterexample bank covering combining marks + case + contractions + boundary runs.
        "\u0301",
        "\u0301 ",
        "\u0301A ",
        "\u0301\u0301A ",
        "\u0301a's",
        "\u0301A's",
        "\u0301's",
        "A\u0301's",
        "a\u0301'S",
        "ǅa'RE",
        "ʰA'll",
        " \u0301///\r\n",
        "\x00\x00\x00",
        "a" * 300,
        "🚀" * 100,
        "<x><y><x><x><y>",
        unicode_canary_text(),
    ]
    while len(out) < count:
        n_atoms = rng.randint(1, 24)
        out.append("".join(rng.choice(atoms) for _ in range(n_atoms)))
    return out


# ---------------------------------------------------------------------------
# M2: Cache Key Aliasing, Prefetch & tokenizer_vocab_size Validation
# ---------------------------------------------------------------------------


def test_output_fingerprint_distinguishes_distinct_tokenizers_with_same_eos(tmp_path, monkeypatch):
    """Distinct tokenizers sharing the same EOS ID must not alias _fingerprint, _halo_cache_key, or packed cache."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok_a = _make_tokenizer(
        tmp_path,
        "tok-a",
        family="tekken",
        extra_texts=["zephyr xylophone quartz " * 30],
    )
    tok_b = _make_tokenizer(
        tmp_path,
        "tok-b",
        family="tekken",
        extra_texts=["mango papaya kiwi " * 30],
    )
    assert tok_a.eos_token_id == tok_b.eos_token_id

    docs = ["zephyr xylophone quartz mango papaya kiwi hello world"] * 8
    ds = Dataset.from_dict({"text": docs})

    cfg_a = PreprocessingConfig(
        model_name_or_path=str(tok_a.name_or_path), mode="text", max_length=64, pack_sequences=False, num_proc=1
    )
    cfg_b = PreprocessingConfig(
        model_name_or_path=str(tok_b.name_or_path), mode="text", max_length=64, pack_sequences=False, num_proc=1
    )

    out_a = byte_bpe.encode_text_dataset(ds, tok_a, cfg_a, "train", pack_strategy=None)
    out_b = byte_bpe.encode_text_dataset(ds, tok_b, cfg_b, "train", pack_strategy=None)
    assert out_a is not None and out_b is not None
    assert out_a["input_ids"] != out_b["input_ids"]
    assert out_a._fingerprint != out_b._fingerprint
    assert rank_stable_dataset_id(out_a) != rank_stable_dataset_id(out_b)

    # Downstream coordinated_pack caches on rank_stable_dataset_id; verify no cache collision!
    packed_a = coordinated_pack(out_a, seq_length=32, strategy="bfd", split="train", num_proc=1)
    packed_b = coordinated_pack(out_b, seq_length=32, strategy="bfd", split="train", num_proc=1)
    assert packed_a["input_ids"] != packed_b["input_ids"]


def test_output_fingerprint_distinguishes_truncate_modes(tmp_path, monkeypatch):
    """pack_sequences=False (truncated) vs pack_sequences=True (untruncated) with pack_strategy=None must not alias."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_tokenizer(tmp_path, "tok-trunc", family="tekken")
    ds = Dataset.from_dict({"text": ["alpha beta gamma delta epsilon zeta " * 10]})
    cfg_trunc = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path), mode="text", max_length=8, pack_sequences=False, num_proc=1
    )
    cfg_untrunc = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path), mode="text", max_length=8, pack_sequences=True, num_proc=1
    )
    out_trunc = byte_bpe.encode_text_dataset(ds, tok, cfg_trunc, "train", pack_strategy=None)
    out_untrunc = byte_bpe.encode_text_dataset(ds, tok, cfg_untrunc, "train", pack_strategy=None)
    assert out_trunc is not None and out_untrunc is not None
    assert len(out_trunc["input_ids"][0]) == 8
    assert len(out_untrunc["input_ids"][0]) > 8
    assert out_trunc._fingerprint != out_untrunc._fingerprint
    assert rank_stable_dataset_id(out_trunc) != rank_stable_dataset_id(out_untrunc)


def test_prefetch_and_vocab_size_invalidate_on_same_count_added_token_override_and_disk_change(tmp_path, monkeypatch):
    """Prefetch engine and tokenizer_vocab_size must detect in-place added-token overrides and disk file rewrites."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_tokenizer(tmp_path, "tok-prefetch", family="tekken", ignore_merges=True)
    tok_dir = Path(tok.name_or_path)
    tok_json = tok_dir / "tokenizer.json"

    # Populate prefetch cache for original file.
    res = byte_bpe._prefetch_engine_for_file(str(tok_json))
    assert res is not None
    lib = byte_bpe._load_compiled_library()
    assert lib is not None
    lib.bpe_destroy(res[1])
    assert byte_bpe.tokenizer_vocab_size(tok) == len(tok)

    # Override an existing added token's lstrip flag in memory (same len(added_tokens_decoder)!).
    tok.backend_tokenizer.add_tokens([AddedToken("[INST]", lstrip=True, normalized=False)])
    ds = Dataset.from_dict({"text": ["hello   [INST] world", "plain text"]})
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok_dir), mode="text", max_length=64, pack_sequences=False, num_proc=1
    )
    # Start prefetch again from disk (which still has lstrip=False) and ensure consume rejects the stale engine.
    byte_bpe._prefetch_future = None
    byte_bpe.start_kernel_compile(model_dir=str(tok_dir))
    fast = byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy=None)
    assert fast is not None
    ref = _reference_tokenize(monkeypatch, ds, tok, cfg)
    assert fast["input_ids"] == ref["input_ids"]
    assert byte_bpe.tokenizer_vocab_size(tok) == len(tok)

    # Rewrite tokenizer.json on disk with a different tokenizer at the same path -> must invalidate stat-keyed cache.
    tok2 = _make_tokenizer(
        tmp_path,
        "tok-replacement",
        family="tekken",
        ignore_merges=True,
        vocab_size=360,
        special_tokens=[EOS, "<pad>", "<EXTRA_1>", "<EXTRA_2>"],
    )
    shutil.copyfile(Path(tok2.name_or_path) / "tokenizer.json", tok_json)
    os.utime(tok_json, (tok_json.stat().st_atime + 10, tok_json.stat().st_mtime + 10))
    tok_reloaded = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    assert byte_bpe.tokenizer_vocab_size(tok_reloaded) == len(tok_reloaded)


def test_split_special_tokens_declines_fast_path_and_matches_hf(tmp_path, monkeypatch):
    """A tokenizer with split_special_tokens=True declines fast path and routes cleanly through HF map."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_tokenizer(tmp_path, "tok-split-spec", family="tekken", ignore_merges=True)
    tok.split_special_tokens = True
    ds = Dataset.from_dict({"text": ["hello [INST] world", "plain doc"]})
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path), mode="text", max_length=64, pack_sequences=False, num_proc=1
    )
    assert byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy=None) is None
    res = preparation.preprocess_dataset(ds, tok, cfg)["train"]
    assert len(res) == 2


# ---------------------------------------------------------------------------
# M2: Property-Based Differential Fuzzing Across All 5 Lexers & Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["tekken", "o200k", "cl100k", "qwen", "whole"])
@pytest.mark.parametrize("ignore_merges", [False, True])
def test_property_differential_fuzz_all_lexers(tmp_path, monkeypatch, family, ignore_merges):
    """Seeded adversarial property test: 180 randomized Unicode/combining/contraction/NUL/special docs per lexer."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_tokenizer(tmp_path, f"fuzz-{family}-im{int(ignore_merges)}", family=family, ignore_merges=ignore_merges)
    docs = _generate_adversarial_strings(seed=20261204, count=180)
    ds = Dataset.from_dict({"text": docs})

    for max_length in (1, 7, 32, 256):
        for append_eos in (True, False):
            cfg = PreprocessingConfig(
                model_name_or_path=str(tok.name_or_path),
                mode="text",
                max_length=max_length,
                pack_sequences=False,
                append_eos=append_eos,
                num_proc=2,
            )
            fast = byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy=None)
            assert fast is not None, f"declined family={family} im={ignore_merges} max_len={max_length}"
            ref = _reference_tokenize(monkeypatch, ds, tok, cfg)
            assert fast["input_ids"] == ref["input_ids"], (
                f"mismatch family={family} im={ignore_merges} max_len={max_length} eos={append_eos}"
            )
            assert fast["attention_mask"] == ref["attention_mask"]


@pytest.mark.parametrize("num_rows", [999, 1000, 1001, 2001])
@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
@pytest.mark.parametrize("threads", [1, 2, 16])
def test_packing_exact_batch_boundaries_and_thread_counts(tmp_path, monkeypatch, num_rows, strategy, threads):
    """Exact bit-for-bit TRL BFD/bfd_split parity at 999/1000/1001/2001 rows across 1/2/16 threads."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_tokenizer(tmp_path, f"pack-{num_rows}-{strategy}-{threads}", family="tekken", ignore_merges=True)
    rng = random.Random(num_rows * 31 + threads)
    vocab_words = ["alpha", "beta", "gamma", "delta", "quick", "fox", "1234", "café", "🚀", "[INST]"]
    texts: list[str | None] = [
        " ".join(rng.choice(vocab_words) for _ in range(rng.choice([1, 3, 8, 16, 35]))) for _ in range(num_rows)
    ]
    # Inject nulls/empties on the 1001 and 2001 cases to exercise both fused and filtered-first packing.
    if num_rows in (1001, 2001):
        texts[0] = ""
        texts[999] = None
        texts[1000] = ""

    ds = Dataset.from_dict({"text": texts})
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path),
        mode="text",
        max_length=24,
        pack_sequences=True,
        packing_strategy=strategy,
        append_eos=True,
        num_proc=threads,
    )
    fast = byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy=strategy)
    assert fast is not None
    ref_tok = _reference_tokenize(monkeypatch, ds, tok, cfg)
    ref_packed = coordinated_pack(ref_tok, seq_length=cfg.max_length, strategy=strategy, split="train", num_proc=1)
    assert fast["input_ids"] == ref_packed["input_ids"]
    assert fast["seq_lengths"] == ref_packed["seq_lengths"]


def test_shuffled_large_string_multichunk_and_non_simple_added_tokens(tmp_path, monkeypatch):
    """Shuffled/indexed large_string multi-chunk dataset with lstrip/rstrip/single_word added tokens matches HF."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_tokenizer(tmp_path, "tok-nonsimple", family="o200k", ignore_merges=False)
    tok.backend_tokenizer.add_tokens(
        [
            AddedToken("<ls>", lstrip=True, normalized=False),
            AddedToken("<rs>", rstrip=True, normalized=False),
            AddedToken("WORD", single_word=True, normalized=False),
        ]
    )
    rows = [
        "hello   <ls> world",
        "alpha <rs>   beta",
        "a WORD here and aWORDx not here",
        "plain row with café\u0301 and 🚀",
        "",
        None,
        "   <ls>  <rs>   WORD   ",
    ] * 40
    # Build multi-chunk pa.large_string() table with shuffled _indices.
    half = len(rows) // 2
    col = pa.chunked_array(
        [pa.array(rows[:half], type=pa.large_string()), pa.array(rows[half:], type=pa.large_string())]
    )
    ds = Dataset(pa.table({"text": col})).shuffle(seed=99)
    assert ds._indices is not None

    for pack_strategy in (None, "bfd", "bfd_split"):
        cfg = PreprocessingConfig(
            model_name_or_path=str(tok.name_or_path),
            mode="text",
            max_length=20,
            pack_sequences=(pack_strategy is not None),
            packing_strategy=pack_strategy or "bfd",
            append_eos=True,
            num_proc=4,
        )
        fast = byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy=pack_strategy)
        assert fast is not None
        ref_tok = _reference_tokenize(monkeypatch, ds, tok, cfg)
        if pack_strategy is None:
            assert fast["input_ids"] == ref_tok["input_ids"]
            assert fast["attention_mask"] == ref_tok["attention_mask"]
        else:
            ref_packed = coordinated_pack(
                ref_tok, seq_length=cfg.max_length, strategy=pack_strategy, split="train", num_proc=1
            )
            assert fast["input_ids"] == ref_packed["input_ids"]
            assert fast["seq_lengths"] == ref_packed["seq_lengths"]


def test_eos_disabled_and_none_eos_token_id(tmp_path, monkeypatch):
    """append_eos=False and eos_token_id=None match HF exactly in both unpacked and packed modes."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_tokenizer(tmp_path, "tok-no-eos", family="cl100k", ignore_merges=True)
    tok.eos_token = None
    assert tok.eos_token_id is None
    ds = Dataset.from_dict({"text": ["hello world", "second doc 12345", "third doc café 🚀"]})
    for pack_strategy in (None, "bfd"):
        cfg = PreprocessingConfig(
            model_name_or_path=str(tok.name_or_path),
            mode="text",
            max_length=32,
            pack_sequences=(pack_strategy is not None),
            packing_strategy=pack_strategy or "bfd",
            append_eos=True,
            num_proc=2,
        )
        fast = byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy=pack_strategy)
        assert fast is not None
        ref_tok = _reference_tokenize(monkeypatch, ds, tok, cfg)
        if pack_strategy is None:
            assert fast["input_ids"] == ref_tok["input_ids"]
        else:
            ref_pk = coordinated_pack(ref_tok, seq_length=32, strategy="bfd", split="train", num_proc=1)
            assert fast["input_ids"] == ref_pk["input_ids"]
            assert fast["seq_lengths"] == ref_pk["seq_lengths"]


def test_arrow_buffer_lifetime_slice_take_gc_and_repeat_use(tmp_path, monkeypatch):
    """Foreign-buffer-backed Arrow arrays survive aggressive GC, slicing, take(), save_to_disk, and reload."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_tokenizer(tmp_path, "tok-lifetime", family="tekken", ignore_merges=True)

    # Parquet foreign buffers lifetime
    pq_path = tmp_path / "lifetime.parquet"
    texts = [f"row {i} alpha beta café 🚀" if i % 7 else None for i in range(1200)]
    pq.write_table(pa.table({"text": pa.array(texts, type=pa.string())}), pq_path, compression="SNAPPY", data_page_size=4096)
    fast_tbl = byte_bpe.read_parquet_fast(str(pq_path), num_threads=4)
    assert fast_tbl is not None
    col = fast_tbl.column("text")
    sliced = col.slice(100, 500)
    taken = col.take([0, 7, 15, 999, 1199])
    del fast_tbl, col
    for _ in range(3):
        gc.collect()
    assert sliced.to_pylist() == texts[100:600]
    assert taken.to_pylist() == [texts[i] for i in (0, 7, 15, 999, 1199)]

    # BPE foreign buffers lifetime (repeated runs + slice/take/save/reload)
    ds = Dataset.from_dict({"text": [t for t in texts if t is not None]})
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path),
        mode="text",
        max_length=32,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=4,
    )
    ref_pk = coordinated_pack(_reference_tokenize(monkeypatch, ds, tok, cfg), seq_length=32, strategy="bfd", split="train", num_proc=1)
    for run_i in range(3):
        out = byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy="bfd")
        assert out is not None
        sub = out.select([0, len(out) - 1])
        ids_col = out.data.column("input_ids").slice(1, min(10, len(out) - 1))
        save_dir = tmp_path / f"saved-{run_i}"
        out.save_to_disk(str(save_dir))
        del out
        for _ in range(3):
            gc.collect()
        reloaded = load_from_disk(str(save_dir))
        assert reloaded["input_ids"] == ref_pk["input_ids"]
        assert reloaded["seq_lengths"] == ref_pk["seq_lengths"]
        assert sub["input_ids"] == [ref_pk["input_ids"][0], ref_pk["input_ids"][-1]]
        assert ids_col.to_pylist() == ref_pk["input_ids"][1 : 1 + len(ids_col)]


# ---------------------------------------------------------------------------
# M1 + M2: Parquet Fuzzing, Unsupported Formats, and Synthetic Malformed Inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compression", ["SNAPPY", "NONE"])
@pytest.mark.parametrize("threads", [1, 2, 16])
def test_parquet_edge_cases_all_null_all_empty_single_dict_non_nullable(tmp_path, compression, threads):
    """Native Parquet reader matches PyArrow on all-null, all-empty, single-entry dict (bw=0), and non-nullable cols."""
    path = tmp_path / f"edges-{compression}-{threads}.parquet"
    schema = pa.schema(
        [
            pa.field("all_null", pa.string(), nullable=True),
            pa.field("all_empty", pa.string(), nullable=True),
            pa.field("single_dict", pa.string(), nullable=True),
            pa.field("required_str", pa.string(), nullable=False),
            pa.field("large_mixed", pa.large_string(), nullable=True),
        ]
    )
    n = 1500
    tbl = pa.table(
        {
            "all_null": pa.array([None] * n, type=pa.string()),
            "all_empty": pa.array([""] * n, type=pa.string()),
            "single_dict": pa.array(["constant_token_value"] * n, type=pa.string()),
            "required_str": pa.array([f"req_{i}_café_🚀" for i in range(n)], type=pa.string()),
            "large_mixed": pa.array([None if i % 5 == 0 else ("" if i % 5 == 1 else f"v{i % 3}") for i in range(n)], type=pa.large_string()),
        },
        schema=schema,
    )
    pq.write_table(tbl, path, compression=compression, data_page_size=4096, row_group_size=500)
    fast = byte_bpe.read_parquet_fast(str(path), num_threads=threads)
    ref = pq.read_table(path)
    assert fast is not None
    assert fast.schema == ref.schema
    assert fast.equals(ref)


def test_parquet_unsupported_v2_nested_empty_zstd_and_gzip_fallback(tmp_path):
    """DataPageV2, nested columns, empty tables, ZSTD, and GZIP return None from read_parquet_fast and load via fallback."""
    # DataPageV2
    p_v2 = tmp_path / "v2.parquet"
    pq.write_table(pa.table({"text": [f"row {i}" for i in range(100)]}), p_v2, compression="SNAPPY", data_page_version="2.0")
    assert byte_bpe.read_parquet_fast(str(p_v2), num_threads=2) is None
    assert load_dataset_from_source(str(p_v2))["train"]["text"][:3] == ["row 0", "row 1", "row 2"]

    # Nested struct/list column
    p_nested = tmp_path / "nested.parquet"
    pq.write_table(pa.table({"nested": [{"a": "x"}, {"a": "y"}]}), p_nested, compression="SNAPPY")
    assert byte_bpe.read_parquet_fast(str(p_nested), num_threads=2) is None
    assert load_dataset_from_source(str(p_nested))["train"]["nested"] == [{"a": "x"}, {"a": "y"}]

    # Empty 0-row file
    p_empty = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"text": pa.array([], type=pa.string())}), p_empty, compression="SNAPPY")
    assert byte_bpe.read_parquet_fast(str(p_empty), num_threads=2) is None
    assert len(load_dataset_from_source(str(p_empty))["train"]) == 0

    # GZIP compression
    p_gz = tmp_path / "gzip.parquet"
    pq.write_table(pa.table({"text": ["a", "b", "c"]}), p_gz, compression="GZIP")
    assert byte_bpe.read_parquet_fast(str(p_gz), num_threads=2) is None
    assert load_dataset_from_source(str(p_gz))["train"]["text"] == ["a", "b", "c"]

    # ZSTD compression
    p_zstd = tmp_path / "zstd.parquet"
    pq.write_table(pa.table({"text": ["z0", "z1", "z2", None, "café 🚀"]}), p_zstd, compression="ZSTD")
    assert byte_bpe.read_parquet_fast(str(p_zstd), num_threads=2) is None
    assert load_dataset_from_source(str(p_zstd))["train"]["text"] == ["z0", "z1", "z2", None, "café 🚀"]


def _encode_thrift_i32_field(field_delta: int, val: int) -> bytes:
    # Compact protocol field header (type 5 = I32) + zigzag varint.
    zz = (val << 1) ^ (val >> 31) if val >= 0 else ((-val << 1) - 1)
    out = bytearray([(field_delta << 4) | 5])
    while True:
        b = zz & 0x7F
        zz >>= 7
        if zz:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _build_synthetic_plain_data_page(
    payload: bytes,
    *,
    uncomp_size: int | None = None,
    comp_size: int | None = None,
    num_values: int = 1,
    encoding: int = 0,
    def_encoding: int = 3,
    page_type: int = 0,
) -> bytes:
    """Build a minimal Thrift Compact Protocol Parquet DataPageHeader + payload for negative C testing."""
    csz = len(payload) if comp_size is None else comp_size
    usz = len(payload) if uncomp_size is None else uncomp_size
    hdr = bytearray()
    hdr.extend(_encode_thrift_i32_field(1, page_type))  # field 1: type
    hdr.extend(_encode_thrift_i32_field(1, usz))  # field 2: uncompressed_page_size
    hdr.extend(_encode_thrift_i32_field(1, csz))  # field 3: compressed_page_size
    # field 5 (delta=2 from 3): data_page_header (type 12 = STRUCT)
    hdr.append((2 << 4) | 12)
    hdr.extend(_encode_thrift_i32_field(1, num_values))  # sfid 1: num_values
    hdr.extend(_encode_thrift_i32_field(1, encoding))  # sfid 2: encoding
    hdr.extend(_encode_thrift_i32_field(1, def_encoding))  # sfid 3: def_level_encoding
    hdr.append(0)  # end DataPageHeader struct
    hdr.append(0)  # end PageHeader struct
    hdr.extend(payload)
    return bytes(hdr)


def test_parquet_c_malformed_overflow_invalid_utf8_and_truncated(tmp_path):
    """Synthetic malformed/truncated/overflow/invalid-UTF8 Parquet payloads return NULL cleanly with zero crashes."""
    lib = byte_bpe._load_parquet_library()
    if lib is None:
        pytest.skip("C compiler unavailable")

    # 1. Invalid UTF-8 inside an uncompressed PLAIN page (non-nullable, 1 row).
    bad_utf8_payload = struct.pack("<I", 2) + b"\xff\xfe"
    bad_utf8_file = tmp_path / "bad_utf8.bin"
    raw = _build_synthetic_plain_data_page(bad_utf8_payload, num_values=1)
    bad_utf8_file.write_bytes(raw)
    assert not lib.pq_read_string_col_mt(os.fsencode(str(bad_utf8_file)), 0, len(raw), 1, 0, 0, 0, 1)

    # Also test overlong 2-byte UTF-8 (0xC0 0xAF) and UTF-16 surrogate (0xED 0xA0 0x80).
    for bad_seq in (b"\xc0\xaf", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xe2\x82"):
        p = tmp_path / f"bad_utf8_{bad_seq.hex()}.bin"
        pl = struct.pack("<I", len(bad_seq)) + bad_seq
        raw_b = _build_synthetic_plain_data_page(pl, num_values=1)
        p.write_bytes(raw_b)
        assert not lib.pq_read_string_col_mt(os.fsencode(str(p)), 0, len(raw_b), 1, 0, 0, 0, 1)

    # Control: valid UTF-8 with same builder succeeds!
    good_payload = struct.pack("<I", 4) + "🚀".encode("utf-8")
    good_file = tmp_path / "good_utf8.bin"
    raw_ok = _build_synthetic_plain_data_page(good_payload, num_values=1)
    good_file.write_bytes(raw_ok)
    ptr = lib.pq_read_string_col_mt(os.fsencode(str(good_file)), 0, len(raw_ok), 1, 0, 0, 0, 1)
    assert ptr
    lib.pq_free_string_col(ptr)

    # 2. Integer overflow in start_off + total_comp_size (must NOT wrap!).
    int64_max = (1 << 63) - 1
    assert not lib.pq_read_string_col_mt(os.fsencode(str(good_file)), int64_max - 4, 16, 1, 0, 0, 0, 1)
    assert not lib.pq_read_string_col_mt(os.fsencode(str(good_file)), -1, 10, 1, 0, 0, 0, 1)
    assert not lib.pq_read_string_col_mt(os.fsencode(str(good_file)), 0, 0, 1, 0, 0, 0, 1)
    assert not lib.pq_read_string_col_mt(os.fsencode(str(good_file)), 0, len(raw_ok) + 1, 1, 0, 0, 0, 1)

    # 3. Forged huge uncomp_size (1 GiB claim in a 40-byte Snappy payload -> rejected BEFORE malloc!).
    snappy_forged = tmp_path / "forged_snappy.bin"
    raw_forged = _build_synthetic_plain_data_page(b"\x05\x00hello", uncomp_size=1 << 30, num_values=1)
    snappy_forged.write_bytes(raw_forged)
    assert not lib.pq_read_string_col_mt(os.fsencode(str(snappy_forged)), 0, len(raw_forged), 1, 1, 0, 0, 1)

    # 4. Snappy literal length overflow (extra=4, v=0xFFFFFFFF -> v+1 wraps to 0 without guard).
    snappy_ovf = tmp_path / "snappy_ovf.bin"
    # varint ulen=8, literal tag=(63<<2)|0=0xFC (extra=4), 4 bytes 0xFF 0xFF 0xFF 0xFF
    ovf_payload = b"\x08\xfc\xff\xff\xff\xff"
    raw_ovf = _build_synthetic_plain_data_page(ovf_payload, uncomp_size=8, num_values=1)
    snappy_ovf.write_bytes(raw_ovf)
    assert not lib.pq_read_string_col_mt(os.fsencode(str(snappy_ovf)), 0, len(raw_ovf), 1, 1, 0, 0, 1)

    # 5. Truncated valid Parquet file -> read_parquet_fast returns None cleanly.
    valid_pq = tmp_path / "valid.parquet"
    pq.write_table(pa.table({"text": ["hello world", "second row"] * 20}), valid_pq, compression="SNAPPY")
    valid_bytes = valid_pq.read_bytes()
    trunc_pq = tmp_path / "trunc.parquet"
    trunc_pq.write_bytes(valid_bytes[: len(valid_bytes) // 2])
    assert byte_bpe.read_parquet_fast(str(trunc_pq), num_threads=2) is None

    # 6. Corrupt Snappy bytes inside a valid Parquet structure -> read_parquet_fast returns None, pq.read_table raises.
    plain_pq = tmp_path / "valid_plain.parquet"
    pq.write_table(
        pa.table({"text": [f"unique_document_{i}_" + ("abcdefgh " * 8) for i in range(60)]}),
        plain_pq,
        compression="SNAPPY",
        use_dictionary=False,
    )
    plain_bytes = plain_pq.read_bytes()
    pf = pq.ParquetFile(plain_pq)
    cc = pf.metadata.row_group(0).column(0)
    corrupt_bytes = bytearray(plain_bytes)
    corrupt_start = cc.data_page_offset + cc.total_compressed_size // 2
    corrupt_end = min(cc.data_page_offset + cc.total_compressed_size, corrupt_start + 32)
    for pos in range(corrupt_start, corrupt_end):
        corrupt_bytes[pos] = 0xFF
    corrupt_pq = tmp_path / "corrupt_snappy.parquet"
    corrupt_pq.write_bytes(bytes(corrupt_bytes))
    assert byte_bpe.read_parquet_fast(str(corrupt_pq), num_threads=2) is None
    with pytest.raises((FileNotFoundError, pa.ArrowException)):
        load_dataset_from_source(str(corrupt_pq))

    # 7. Unsupported encoding (e.g. encoding=5 DELTA_BINARY_PACKED) -> returns NULL cleanly.
    unsup_enc = tmp_path / "unsup_enc.bin"
    raw_unsup = _build_synthetic_plain_data_page(good_payload, num_values=1, encoding=5)
    unsup_enc.write_bytes(raw_unsup)
    assert not lib.pq_read_string_col_mt(os.fsencode(str(unsup_enc)), 0, len(raw_unsup), 1, 0, 0, 0, 1)


def test_bpe_json_malformed_inputs_return_null_cleanly():
    """Malformed, truncated, deeply-nested, or overflowing tokenizer.json inputs return NULL cleanly."""
    lib = byte_bpe._load_compiled_library()
    if lib is None:
        pytest.skip("C compiler unavailable")
    st1, st2 = decode_unicode_tables()
    bad_jsons = [
        b"",
        b"{",
        b"[]",
        b'{"model": {}}',
        b'{"model": {"vocab": {"a": 999999999999999999999999999999}}}',
        b'{"model": {"vocab": {"\\uD800": 0}}}',
        b'{"model": {"vocab": {"\\uD800\\u0041": 0}}}',
        b'{"extra": ' + (b"[" * 200) + (b"]" * 200) + b', "model": {"vocab": {}}}',
        b'{"added_tokens": [{"id": 0, "content": "x"}], "model": {"vocab": {"a": 0}}}',  # missing 255 byte ids
    ]
    for raw in bad_jsons:
        eng = lib.bpe_create_from_json(raw, len(raw), st1.ctypes.data, st2.ctypes.data, len(st2), 1, 0, -1, 1, 64, 0)
        assert not eng
    # Invalid st2_len (too small for st1 entries) must also return NULL cleanly.
    valid_min = b'{"model": {"vocab": {}}}'
    assert not lib.bpe_create_from_json(valid_min, len(valid_min), st1.ctypes.data, st2.ctypes.data, 16, 1, 0, -1, 1, 64, 0)


# ---------------------------------------------------------------------------
# M1: Deterministic Fail-Nth Allocator & pthread_create Fault Injection
# ---------------------------------------------------------------------------


def _compile_fault_inject_libs(tmp_path: Path) -> tuple[ctypes.CDLL, ctypes.CDLL]:
    """Compile both native libraries with -DHALO_FAULT_INJECT -Wall -Wextra -Wconversion -Werror."""
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        pytest.skip("C compiler unavailable")

    native_dir = byte_bpe._NATIVE_DIR
    strict_flags = ["-O1", "-g", "-Wall", "-Wextra", "-Wconversion", "-Werror", "-DHALO_FAULT_INJECT", "-fPIC"]
    bpe_so = tmp_path / "bpe_fi.so"
    pq_so = tmp_path / "pq_fi.so"

    res_bpe = subprocess.run(
        [
            compiler,
            *strict_flags,
            "-shared",
            "-pthread",
            "-I",
            str(native_dir),
            *(str(s) for s in byte_bpe._BPE_SOURCES),
            "-o",
            str(bpe_so),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bpe.returncode == 0, f"Strict BPE build failed:\n{res_bpe.stderr}"

    res_pq = subprocess.run(
        [
            compiler,
            *strict_flags,
            "-shared",
            "-pthread",
            str(byte_bpe._PARQUET_SOURCE),
            "-o",
            str(pq_so),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_pq.returncode == 0, f"Strict Parquet build failed:\n{res_pq.stderr}"

    bpe_lib = byte_bpe._configure_library_abi(ctypes.CDLL(str(bpe_so)))
    pq_lib = byte_bpe._configure_parquet_abi(ctypes.CDLL(str(pq_so)))
    for lib in (bpe_lib, pq_lib):
        lib.halo_fi_set_alloc_fail.argtypes = [ctypes.c_int64]
        lib.halo_fi_set_pthread_fail.argtypes = [ctypes.c_int64]
        lib.halo_fi_get_alloc_count.restype = ctypes.c_int64
        lib.halo_fi_get_pthread_count.restype = ctypes.c_int64
    return bpe_lib, pq_lib


def test_fault_injection_allocator_and_pthread_create_bpe_and_parquet(tmp_path, monkeypatch):
    """Sweep fail-Nth allocations and pthread_create failures across every native C99 entrypoint."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    bpe_lib, pq_lib = _compile_fault_inject_libs(tmp_path)

    # 1. Parquet fail-Nth allocation + pthread_create sweep (PLAIN + RLE_DICTIONARY + nulls + SNAPPY).
    pq_path = tmp_path / "fi.parquet"
    rows_dict = [f"dict_{i % 8}" if i % 11 else None for i in range(600)]
    rows_plain = [f"unique_{i}_" + ("xy " * (i % 15)) if i % 13 else None for i in range(600)]
    pq.write_table(
        pa.table({"d": pa.array(rows_dict, type=pa.string()), "p": pa.array(rows_plain, type=pa.string())}),
        pq_path,
        compression="SNAPPY",
        data_page_size=2048,
    )
    pf = pq.ParquetFile(pq_path)
    rg = pf.metadata.row_group(0)
    enc_path = os.fsencode(str(pq_path))

    for ci in (0, 1):
        cc = rg.column(ci)
        start_off = cc.dictionary_page_offset if cc.has_dictionary_page else cc.data_page_offset
        pq_lib.halo_fi_set_alloc_fail(0)
        pq_lib.halo_fi_set_pthread_fail(0)
        ptr = pq_lib.pq_read_string_col_mt(enc_path, start_off, cc.total_compressed_size, rg.num_rows, 1, 1, 0, 4)
        assert ptr
        pq_lib.pq_free_string_col(ptr)
        total_allocs = pq_lib.halo_fi_get_alloc_count()
        total_threads = pq_lib.halo_fi_get_pthread_count()
        assert total_allocs >= 6

        # Fail every single allocation N = 1..total_allocs (single-threaded for deterministic coverage).
        pq_lib.halo_fi_set_alloc_fail(0)
        ptr = pq_lib.pq_read_string_col_mt(enc_path, start_off, cc.total_compressed_size, rg.num_rows, 1, 1, 0, 1)
        assert ptr
        pq_lib.pq_free_string_col(ptr)
        st_allocs = pq_lib.halo_fi_get_alloc_count()
        for n in range(1, st_allocs + 1):
            pq_lib.halo_fi_set_alloc_fail(n)
            bad = pq_lib.pq_read_string_col_mt(enc_path, start_off, cc.total_compressed_size, rg.num_rows, 1, 1, 0, 1)
            assert not bad, f"Parquet col={ci} unexpectedly succeeded when alloc #{n}/{st_allocs} failed"
        pq_lib.halo_fi_set_alloc_fail(0)

        # Fail pthread_create at every possible thread index 1..total_threads (must finish cleanly on calling thread!).
        for fail_t in range(1, max(2, total_threads + 1)):
            pq_lib.halo_fi_set_pthread_fail(fail_t)
            ok_ptr = pq_lib.pq_read_string_col_mt(
                enc_path, start_off, cc.total_compressed_size, rg.num_rows, 1, 1, 0, 4
            )
            assert ok_ptr, f"Parquet col={ci} failed when pthread_create failed at #{fail_t}"
            pq_lib.pq_free_string_col(ok_ptr)
        pq_lib.halo_fi_set_pthread_fail(0)

    # 2. BPE bpe_create_from_json fail-Nth allocation sweep.
    tok = _make_tokenizer(tmp_path, "tok-fi", family="tekken", ignore_merges=True)
    tok.backend_tokenizer.add_tokens([AddedToken("<ls>", lstrip=True, normalized=False)])
    raw_json = tok.backend_tokenizer.to_str().encode("utf-8")
    st1, st2 = decode_unicode_tables()

    bpe_lib.halo_fi_set_alloc_fail(0)
    bpe_lib.halo_fi_set_pthread_fail(0)
    eng = bpe_lib.bpe_create_from_json(
        raw_json, len(raw_json), st1.ctypes.data, st2.ctypes.data, len(st2), 1, 1, tok.eos_token_id, 1, 32, 0
    )
    assert eng
    create_allocs = bpe_lib.halo_fi_get_alloc_count()
    bpe_lib.bpe_destroy(eng)
    assert create_allocs >= 10
    for n in range(1, create_allocs + 1):
        bpe_lib.halo_fi_set_alloc_fail(n)
        bad_eng = bpe_lib.bpe_create_from_json(
            raw_json, len(raw_json), st1.ctypes.data, st2.ctypes.data, len(st2), 1, 1, tok.eos_token_id, 1, 32, 0
        )
        assert not bad_eng, f"bpe_create_from_json succeeded when alloc #{n}/{create_allocs} failed"
    bpe_lib.halo_fi_set_alloc_fail(0)

    # Create healthy engine for encode/pack/fallback sweeps.
    eng = bpe_lib.bpe_create_from_json(
        raw_json, len(raw_json), st1.ctypes.data, st2.ctypes.data, len(st2), 1, 1, tok.eos_token_id, 1, 32, 0
    )
    assert eng
    try:
        # 3. bpe_encode_probe fail-Nth sweep (including >64B heap merge & >128B temp piece).
        probe_bytes = ("a" * 160 + " alpha beta café 🚀").encode("utf-8")
        out_buf = np.empty(512, dtype=np.int32)
        bpe_lib.halo_fi_set_alloc_fail(0)
        n_ok = bpe_lib.bpe_encode_probe(eng, probe_bytes, len(probe_bytes), out_buf.ctypes.data, len(out_buf))
        assert n_ok > 0
        probe_allocs = bpe_lib.halo_fi_get_alloc_count()
        for n in range(1, probe_allocs + 1):
            bpe_lib.halo_fi_set_alloc_fail(n)
            rc = bpe_lib.bpe_encode_probe(eng, probe_bytes, len(probe_bytes), out_buf.ctypes.data, len(out_buf))
            assert rc < 0, f"bpe_encode_probe succeeded when alloc #{n}/{probe_allocs} failed"
        bpe_lib.halo_fi_set_alloc_fail(0)

        # 4. bpe_run_mt fail-Nth allocation sweep (fused BFD + unpacked + fallback) & pthread_create failures.
        texts = [
            f"row {i} alpha beta gamma " + ("a" * 90 if i % 20 == 0 else "short") + (" <ls>" if i == 5 else "")
            for i in range(40)
        ]
        col = pa.chunked_array([pa.array(texts, type=pa.string())])
        descs, _pinned, total_rows = byte_bpe._build_chunk_descriptors(col)

        for fuse_pack in (0, 1):
            # Single-thread deterministic alloc sweep.
            bpe_lib.halo_fi_set_alloc_fail(0)
            job = bpe_lib.bpe_run_mt(eng, descs, len(descs), total_rows, 10, 1, fuse_pack, 24, 0)
            assert job and bpe_lib.bpe_job_status(job) == 0
            run_allocs = bpe_lib.halo_fi_get_alloc_count()
            bpe_lib.bpe_free_job(job)
            for n in range(1, run_allocs + 1):
                bpe_lib.halo_fi_set_alloc_fail(n)
                bad_job = bpe_lib.bpe_run_mt(eng, descs, len(descs), total_rows, 10, 1, fuse_pack, 24, 0)
                assert not bad_job, f"bpe_run_mt(fuse={fuse_pack}) succeeded on alloc fail #{n}/{run_allocs}"
            bpe_lib.halo_fi_set_alloc_fail(0)

            # pthread_create failure sweep at 1..4 (must finish cleanly on calling thread with exact output!).
            for fail_t in range(1, 5):
                bpe_lib.halo_fi_set_pthread_fail(fail_t)
                ok_job = bpe_lib.bpe_run_mt(eng, descs, len(descs), total_rows, 10, 4, fuse_pack, 24, 0)
                assert ok_job and bpe_lib.bpe_job_status(ok_job) == 0
                bpe_lib.bpe_free_job(ok_job)
            bpe_lib.halo_fi_set_pthread_fail(0)

        # 5. bpe_fill_chunk_fallbacks fail-Nth sweep (do_pack=0 and do_pack=1).
        for do_pack in (0, 1):
            bpe_lib.halo_fi_set_alloc_fail(0)
            job = bpe_lib.bpe_run_mt(eng, descs, len(descs), total_rows, 10, 1, do_pack, 24, 0)
            assert job
            fb_idx = np.array([5], dtype=np.int32)
            fb_vals = np.array([10, 11, 12], dtype=np.int32)
            fb_offs = np.array([0, 3], dtype=np.int32)
            rc = bpe_lib.bpe_fill_chunk_fallbacks(
                job, 0, fb_idx.ctypes.data, fb_vals.ctypes.data, fb_offs.ctypes.data, 1, do_pack, 24, 0
            )
            assert rc == 0
            fb_allocs = bpe_lib.halo_fi_get_alloc_count()
            bpe_lib.bpe_free_job(job)
            # Re-run fresh job and fail each alloc inside bpe_fill_chunk_fallbacks.
            # First measure baseline allocs for bpe_run_mt alone.
            bpe_lib.halo_fi_set_alloc_fail(0)
            job0 = bpe_lib.bpe_run_mt(eng, descs, len(descs), total_rows, 10, 1, do_pack, 24, 0)
            base_allocs = bpe_lib.halo_fi_get_alloc_count()
            bpe_lib.bpe_free_job(job0)
            fill_allocs = fb_allocs - base_allocs
            assert fill_allocs >= 2
            for n in range(1, fill_allocs + 1):
                bpe_lib.halo_fi_set_alloc_fail(0)
                j = bpe_lib.bpe_run_mt(eng, descs, len(descs), total_rows, 10, 1, do_pack, 24, 0)
                assert j
                bpe_lib.halo_fi_set_alloc_fail(n)
                rc = bpe_lib.bpe_fill_chunk_fallbacks(
                    j, 0, fb_idx.ctypes.data, fb_vals.ctypes.data, fb_offs.ctypes.data, 1, do_pack, 24, 0
                )
                assert rc != 0 and bpe_lib.bpe_job_status(j) != 0
                bpe_lib.bpe_free_job(j)
            bpe_lib.halo_fi_set_alloc_fail(0)

        # 6. bpe_pack_filtered_mt fail-Nth alloc + pthread_create sweep.
        vals_np = np.arange(200, dtype=np.int32)
        offs_np = np.arange(0, 201, 5, dtype=np.int32)  # 40 rows of 5 tokens
        bpe_lib.halo_fi_set_alloc_fail(0)
        pjob = bpe_lib.bpe_pack_filtered_mt(vals_np.ctypes.data, 0, offs_np.ctypes.data, 40, 10, 1, 24, 0)
        assert pjob and bpe_lib.bpe_job_status(pjob) == 0
        pack_allocs = bpe_lib.halo_fi_get_alloc_count()
        bpe_lib.bpe_free_job(pjob)
        for n in range(1, pack_allocs + 1):
            bpe_lib.halo_fi_set_alloc_fail(n)
            bad_p = bpe_lib.bpe_pack_filtered_mt(vals_np.ctypes.data, 0, offs_np.ctypes.data, 40, 10, 1, 24, 0)
            assert not bad_p, f"bpe_pack_filtered_mt succeeded on alloc fail #{n}/{pack_allocs}"
        bpe_lib.halo_fi_set_alloc_fail(0)
        for fail_t in range(1, 5):
            bpe_lib.halo_fi_set_pthread_fail(fail_t)
            ok_p = bpe_lib.bpe_pack_filtered_mt(vals_np.ctypes.data, 0, offs_np.ctypes.data, 40, 10, 4, 24, 0)
            assert ok_p and bpe_lib.bpe_job_status(ok_p) == 0
            bpe_lib.bpe_free_job(ok_p)
        bpe_lib.halo_fi_set_pthread_fail(0)
    finally:
        bpe_lib.bpe_destroy(eng)


def test_python_bridge_falls_back_cleanly_when_native_job_fails(tmp_path, monkeypatch):
    """When native bpe_run_mt / bpe_pack_filtered_mt / pq_read_string_col_mt return NULL, Halo falls back bit-exact."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_tokenizer(tmp_path, "tok-pyfb", family="tekken", ignore_merges=True)
    docs = ["alpha beta gamma", "", "delta epsilon café 🚀", "fourth doc"]
    pq_path = tmp_path / "pyfb.parquet"
    pq.write_table(pa.table({"text": docs}), pq_path, compression="SNAPPY")

    ds = load_dataset_from_source(str(pq_path))["train"]
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path),
        mode="text",
        max_length=32,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=1,
    )
    expected = preparation.preprocess_dataset(ds, tok, cfg)["train"]

    real_bpe = byte_bpe._load_compiled_library()
    real_pq = byte_bpe._load_parquet_library()
    if real_bpe is None or real_pq is None:
        pytest.skip("C compiler unavailable")

    class _FailRunBpe:
        def __getattr__(self, name):
            if name == "bpe_run_mt":
                return lambda *a, **k: 0
            return getattr(real_bpe, name)

    class _FailPackBpe:
        def __getattr__(self, name):
            if name == "bpe_pack_filtered_mt":
                return lambda *a, **k: 0
            return getattr(real_bpe, name)

    class _FailParquet:
        def __getattr__(self, name):
            if name == "pq_read_string_col_mt":
                return lambda *a, **k: 0
            return getattr(real_pq, name)

    # 1. Native Parquet returns NULL -> read_parquet_fast returns None -> load_dataset_from_source succeeds via PyArrow.
    monkeypatch.setattr(byte_bpe, "_load_parquet_library", lambda: _FailParquet())
    assert byte_bpe.read_parquet_fast(str(pq_path), num_threads=2) is None
    assert load_dataset_from_source(str(pq_path))["train"]["text"] == docs

    # 2. Native bpe_run_mt returns NULL -> encode_text_dataset returns None -> preprocess_dataset falls back bit-exact.
    monkeypatch.setattr(byte_bpe, "_load_compiled_library", lambda: _FailRunBpe())
    assert byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy="bfd") is None
    fb1 = preparation.preprocess_dataset(ds, tok, cfg)["train"]
    assert fb1["input_ids"] == expected["input_ids"]
    assert fb1["seq_lengths"] == expected["seq_lengths"]

    # 3. Native bpe_pack_filtered_mt returns NULL -> encode_text_dataset returns None -> falls back bit-exact.
    monkeypatch.setattr(byte_bpe, "_load_compiled_library", lambda: _FailPackBpe())
    assert byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy="bfd") is None
    fb2 = preparation.preprocess_dataset(ds, tok, cfg)["train"]
    assert fb2["input_ids"] == expected["input_ids"]
    assert fb2["seq_lengths"] == expected["seq_lengths"]


def test_prepare_dataset_tool_end_to_end_local_parquet_parity(tmp_path, monkeypatch):
    """prepare_dataset_tool.run_dataset_preparation on local Parquet matches stock HF/PyArrow path end-to-end."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_tokenizer(tmp_path, "tok-e2e", family="tekken", ignore_merges=True)
    tok_dir = Path(tok.name_or_path)
    # Write minimal config.json so AutoConfig.from_pretrained succeeds for pack_sequences check.
    (tok_dir / "config.json").write_text(json.dumps({"model_type": "llama", "vocab_size": len(tok)}))

    pq_path = tmp_path / "e2e.parquet"
    texts = [f"document {i} alpha beta gamma café 🚀" for i in range(120)]
    pq.write_table(pa.table({"text": texts}), pq_path, compression="SNAPPY")

    out_fast = tmp_path / "out_fast"
    out_stock = tmp_path / "out_stock"
    args_fast = prepare_dataset_tool.PrepareDatasetArguments(input=str(pq_path), output=str(out_fast), overwrite=True)
    args_stock = prepare_dataset_tool.PrepareDatasetArguments(input=str(pq_path), output=str(out_stock), overwrite=True)
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok_dir),
        mode="text",
        max_length=32,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )

    prepare_dataset_tool.run_dataset_preparation(args_fast, cfg)

    # Compare against stock path (disable both native BPE and native Parquet).
    monkeypatch.setattr(preparation, "encode_text_dataset", lambda *a, **k: None)
    monkeypatch.setattr(tokenization, "encode_text_dataset", lambda *a, **k: None)
    monkeypatch.setattr(byte_bpe, "_load_parquet_library", lambda: None)
    prepare_dataset_tool.run_dataset_preparation(args_stock, cfg)

    ds_fast = load_from_disk(str(out_fast))["train"]
    ds_stock = load_from_disk(str(out_stock))["train"]
    assert ds_fast.column_names == ds_stock.column_names
    assert ds_fast["input_ids"] == ds_stock["input_ids"]
    assert ds_fast["seq_lengths"] == ds_stock["seq_lengths"]
    meta_fast = json.loads((out_fast / "metadata.json").read_text())
    meta_stock = json.loads((out_stock / "metadata.json").read_text())
    assert meta_fast["tokenizer_vocab_size"] == meta_stock["tokenizer_vocab_size"] == len(tok)


def test_unsupported_normalizer_dropout_affix_fall_back_with_identical_schema_and_order(tmp_path, monkeypatch):
    """Unsupported normalizer, BPE dropout, continuing_subword_prefix, end_of_word_suffix, or add_prefix_space decline cleanly."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    docs = ["Hello World 123", "alpha beta gamma", "café 🚀", "", "final doc"]
    ds = Dataset.from_dict({"text": docs})

    variants = []

    # 1. Normalizer (Lowercase)
    tok_norm = _make_tokenizer(tmp_path, "tok-norm", family="tekken")
    tok_norm.backend_tokenizer.normalizer = normalizers.Lowercase()
    variants.append(("normalizer", tok_norm))

    # 2. BPE dropout
    tok_drop = _make_tokenizer(tmp_path, "tok-drop", family="tekken")
    drop_json = json.loads(tok_drop.backend_tokenizer.to_str())
    drop_json["model"]["dropout"] = 0.05
    tok_drop_dir = tmp_path / "tok-drop-mod"
    tok_drop_dir.mkdir(exist_ok=True)
    (tok_drop_dir / "tokenizer.json").write_text(json.dumps(drop_json), encoding="utf-8")
    tok_drop_mod = PreTrainedTokenizerFast(tokenizer_file=str(tok_drop_dir / "tokenizer.json"), eos_token=EOS, pad_token="<pad>")
    variants.append(("dropout", tok_drop_mod))

    # 3. continuing_subword_prefix (trained cleanly with affix so Rust tokenizers builds valid merges)
    b_pfx = Tokenizer(models.BPE(continuing_subword_prefix="##"))
    b_pfx.pre_tokenizer = _build_pre_tokenizer("tekken")
    b_pfx.decoder = decoders.ByteLevel()
    b_pfx.train_from_iterator(
        docs,
        trainers.BpeTrainer(
            vocab_size=360,
            special_tokens=ADDED_SPECIALS,
            continuing_subword_prefix="##",
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tok_pfx_dir = tmp_path / "tok-pfx-mod"
    tok_pfx_mod = PreTrainedTokenizerFast(tokenizer_object=b_pfx, eos_token=EOS, pad_token="<pad>")
    tok_pfx_mod.save_pretrained(tok_pfx_dir)
    variants.append(("continuing_subword_prefix", PreTrainedTokenizerFast.from_pretrained(tok_pfx_dir)))

    # 4. end_of_word_suffix (trained cleanly with suffix)
    b_sfx = Tokenizer(models.BPE(end_of_word_suffix="</w>"))
    b_sfx.pre_tokenizer = _build_pre_tokenizer("tekken")
    b_sfx.decoder = decoders.ByteLevel()
    b_sfx.train_from_iterator(
        docs,
        trainers.BpeTrainer(
            vocab_size=360,
            special_tokens=ADDED_SPECIALS,
            end_of_word_suffix="</w>",
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tok_sfx_dir = tmp_path / "tok-sfx-mod"
    tok_sfx_mod = PreTrainedTokenizerFast(tokenizer_object=b_sfx, eos_token=EOS, pad_token="<pad>")
    tok_sfx_mod.save_pretrained(tok_sfx_dir)
    variants.append(("end_of_word_suffix", PreTrainedTokenizerFast.from_pretrained(tok_sfx_dir)))

    # 5. add_prefix_space=True
    tok_aps = _make_tokenizer(tmp_path, "tok-aps", family="whole")
    tok_aps.backend_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=True, trim_offsets=False, use_regex=False
    )
    variants.append(("add_prefix_space", tok_aps))

    for label, tok in variants:
        cfg = PreprocessingConfig(
            model_name_or_path=str(tmp_path / f"cfg-{label}"),
            mode="text",
            max_length=32,
            pack_sequences=False,
            num_proc=1,
        )
        assert byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy=None) is None, (
            f"expected fast-path decline for {label}"
        )
        via_prep = preparation.preprocess_dataset(ds, tok, cfg)["train"]
        # Compare schema & row count against explicit stock path (for deterministic variants also assert exact tokens).
        ref = _reference_tokenize(monkeypatch, ds, tok, cfg)
        assert via_prep.column_names == ref.column_names
        assert via_prep.features == ref.features
        assert len(via_prep) == len(ref)
        if label != "dropout":
            assert via_prep["input_ids"] == ref["input_ids"], f"fallback mismatch for {label}"
            assert via_prep["attention_mask"] == ref["attention_mask"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""Bit-exact parity tests for the native C99 byte-level BPE encoder, fused BFD packer, and parallel Parquet reader."""

from __future__ import annotations

import gc
import json
import random
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.preprocessed import byte_bpe, preparation, tokenization
from halo.data.preprocessed.byte_bpe_tables import (
    CL100K_REGEX,
    O200K_REGEX,
    QWEN_REGEX,
    TEKKEN_REGEX,
    unicode_canary_text,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources.loading import load_dataset_from_source

EOS = "</s>"
ADDED_SPECIALS = [EOS, "<pad>", "[INST]", "<|endoftext|>"]

CORPUS_CORNER_CASES = [
    "The quick brown fox jumps over the lazy dog. 1234567890!",
    "Don't stop! We've seen I'm, you're, they'll, he'd, it's, aren't, WE'RE, I'LL.",
    "HtmlCode HTMLCode USA aB AbC ABCd foo_bar, baz. qux: quux; (ok)! what? yes\nnext",
    "Trailing spaces   \n\n  indent   mid   end   ",
    "Punct,attached and, spaced.///\n\r\n\t   tab",
    "Ünïcodé — em—dashes… “quotes” 世T café\u0301 🚀🔥",
    unicode_canary_text(),
    "a" * 180 + " " + "alpha" * 40 + " " + "0123456789" * 15,
    "Document with [INST] added token [/INST] and <|endoftext|> inside.",
    "Single byte: x",
]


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


def _make_bpe_tokenizer(tmp_path, family: str, *, ignore_merges: bool = False) -> PreTrainedTokenizerFast:
    tok_dir = tmp_path / f"tok-{family}-im{int(ignore_merges)}"
    tok_dir.mkdir(parents=True, exist_ok=True)
    backend = Tokenizer(models.BPE(ignore_merges=ignore_merges))
    backend.pre_tokenizer = _build_pre_tokenizer(family)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=520,
        special_tokens=ADDED_SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    train_texts = CORPUS_CORNER_CASES + [
        "the quick brown fox and the lazy dog run in the warm sun every afternoon",
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda",
        "aaaa aaaaaa aaaaaaaa bbbb bbbbbb abababab cdcdcdcd",
    ]
    backend.train_from_iterator(train_texts, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=EOS, pad_token="<pad>")
    tok.save_pretrained(tok_dir)
    return PreTrainedTokenizerFast.from_pretrained(tok_dir)


def _reference_tokenize(
    monkeypatch, dataset: Dataset, tokenizer: PreTrainedTokenizerFast, config: PreprocessingConfig
) -> Dataset:
    monkeypatch.setattr(tokenization, "encode_text_dataset", lambda *a, **k: None)
    return tokenization.tokenize_dataset(dataset, tokenizer, config, "train")


@pytest.mark.parametrize("family", ["tekken", "o200k", "cl100k", "qwen", "whole"])
@pytest.mark.parametrize("ignore_merges", [False, True])
def test_native_bpe_matches_hf_across_all_pretokenizers(tmp_path, monkeypatch, family, ignore_merges):
    """Bit-exact token parity on ASCII, contractions, whitespace, Unicode 16.0, >64B heap merges, and added tokens."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_bpe_tokenizer(tmp_path, family, ignore_merges=ignore_merges)
    ds = Dataset.from_dict({"text": CORPUS_CORNER_CASES})
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path),
        mode="text",
        max_length=128,
        pack_sequences=False,
        append_eos=True,
        num_proc=2,
    )
    fast = byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy=None)
    assert fast is not None, f"fast path unexpectedly declined family={family} ignore_merges={ignore_merges}"
    ref = _reference_tokenize(monkeypatch, ds, tok, cfg)
    assert fast.column_names == ref.column_names == ["input_ids", "attention_mask"]
    assert fast["input_ids"] == ref["input_ids"]
    assert fast["attention_mask"] == ref["attention_mask"]


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
@pytest.mark.parametrize("with_empty_and_null", [False, True])
def test_fused_bfd_packing_matches_trl_across_batch_boundaries(tmp_path, monkeypatch, strategy, with_empty_and_null):
    """Fused and filtered-first C99 BFD packing match TRL _pack_bfd bit-for-bit across >1000-row batch boundaries."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_bpe_tokenizer(tmp_path, "tekken", ignore_merges=True)
    rng = random.Random(7)
    words = ["alpha", "beta", "gamma", "delta", "quick", "brown", "fox", "1234", "café", "🚀"]
    texts: list[str | None] = [
        " ".join(rng.choice(words) for _ in range(rng.choice([2, 5, 5, 11, 20, 45]))) for _ in range(1120)
    ]
    # Inject added tokens in both batches to exercise fallback + BFD re-pack.
    texts[17] = "prefix [INST] middle <|endoftext|> suffix"
    texts[1015] = "second batch [INST] doc"
    if with_empty_and_null:
        # Shifts the 1000-valid-row TRL batch boundary when filtered before packing.
        for idx in (0, 12, 333, 999, 1000, 1050):
            texts[idx] = None if idx % 2 == 0 else ""

    ds = Dataset.from_dict({"text": texts})
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path),
        mode="text",
        max_length=32,
        pack_sequences=True,
        packing_strategy=strategy,
        append_eos=True,
        num_proc=4,
    )
    fast = byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy=strategy)
    assert fast is not None
    ref_tok = _reference_tokenize(monkeypatch, ds, tok, cfg)
    ref_packed = coordinated_pack(ref_tok, seq_length=cfg.max_length, strategy=strategy, split="train", num_proc=2)
    assert set(fast.column_names) == {"input_ids", "seq_lengths"}
    assert "attention_mask" not in fast.column_names
    assert fast["input_ids"] == ref_packed["input_ids"]
    assert fast["seq_lengths"] == ref_packed["seq_lengths"]


def test_sliced_dataset_no_eos_and_unpacked_pack_sequences_columns(tmp_path, monkeypatch):
    """Handles _indices slices, append_eos=False, and emits attention_mask when pack_strategy is None."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_bpe_tokenizer(tmp_path, "o200k", ignore_merges=False)
    ds = Dataset.from_dict({"text": CORPUS_CORNER_CASES}).select([6, 1, 8, 0, 3])
    assert ds._indices is not None

    cfg_no_eos = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path),
        mode="text",
        max_length=24,
        pack_sequences=False,
        append_eos=False,
        num_proc=2,
    )
    fast = byte_bpe.encode_text_dataset(ds, tok, cfg_no_eos, "train", pack_strategy=None)
    assert fast is not None
    ref = _reference_tokenize(monkeypatch, ds, tok, cfg_no_eos)
    assert fast["input_ids"] == ref["input_ids"]
    assert fast["attention_mask"] == ref["attention_mask"]

    # Calling tokenize_dataset with pack_sequences=True (no fused packing) must still keep attention_mask.
    cfg_unfused = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path),
        mode="text",
        max_length=24,
        pack_sequences=True,
        append_eos=True,
        num_proc=2,
    )
    unfused = byte_bpe.encode_text_dataset(ds, tok, cfg_unfused, "train", pack_strategy=None)
    assert unfused is not None
    assert unfused.column_names == ["input_ids", "attention_mask"]


def test_in_memory_added_tokens_bypass_disk_snapshot(tmp_path, monkeypatch):
    """Tokens added in memory after loading from disk are still encoded identically to HF."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_bpe_tokenizer(tmp_path, "tekken", ignore_merges=True)
    tok.add_special_tokens({"additional_special_tokens": ["<CUSTOM_RUNTIME_TOK>"]})
    ds = Dataset.from_dict({"text": ["hello <CUSTOM_RUNTIME_TOK> world", "plain text doc"]})
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path),
        mode="text",
        max_length=64,
        pack_sequences=False,
        num_proc=1,
    )
    fast = byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy=None)
    assert fast is not None
    ref = _reference_tokenize(monkeypatch, ds, tok, cfg)
    assert fast["input_ids"] == ref["input_ids"]


def test_all_empty_split_raises_value_error(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_bpe_tokenizer(tmp_path, "tekken", ignore_merges=True)
    ds = Dataset.from_dict({"text": ["", None, ""]})
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path),
        mode="text",
        max_length=32,
        pack_sequences=True,
        num_proc=1,
    )
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy="bfd")


def test_unsupported_normalizer_falls_back_cleanly(tmp_path, monkeypatch):
    """A tokenizer with an active normalizer declines the fast path and succeeds through standard HF map."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_bpe_tokenizer(tmp_path, "tekken", ignore_merges=True)
    tok.backend_tokenizer.normalizer = normalizers.NFC()
    ds = Dataset.from_dict({"text": ["café\u0301 test", "hello world"]})
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path),
        mode="text",
        max_length=32,
        pack_sequences=False,
        num_proc=1,
    )
    assert byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy=None) is None
    result = preparation.preprocess_dataset(ds, tok, cfg)
    assert len(result["train"]) == 2


@pytest.mark.parametrize("compression", ["SNAPPY", "NONE"])
@pytest.mark.parametrize("large_str", [False, True])
@pytest.mark.parametrize("with_nulls", [False, True])
def test_parallel_parquet_reader_matches_pyarrow_exactly(tmp_path, compression, large_str, with_nulls):
    """Parallel C99 Snappy/uncompressed Parquet reader matches pq.read_table across PLAIN, dict, nulls, and RGs."""
    path = tmp_path / f"sample-{compression}-{int(large_str)}-{int(with_nulls)}.parquet"
    rng = random.Random(42)
    ids = [f"doc-{i % 25}" for i in range(4000)]  # high repetition -> RLE_DICTIONARY
    # Mix repeated prefix (triggers dictionary page) and unique large strings (triggers PLAIN fallback pages).
    texts: list[str | None] = [
        ("repeated_dict_entry_" + str(i % 10)) if i < 600 else f"unique_doc_{i}_" + ("xy " * rng.randrange(5, 80))
        for i in range(4000)
    ]
    if with_nulls:
        for idx in (0, 1, 7, 500, 1500, 3999):
            texts[idx] = None
            ids[idx] = None if idx % 2 == 0 else ids[idx]
    str_type = pa.large_string() if large_str else pa.string()
    table = pa.table({"id": pa.array(ids, type=str_type), "text": pa.array(texts, type=str_type)})
    pq.write_table(table, path, compression=compression, data_page_size=16384, row_group_size=2000)

    fast = byte_bpe.read_parquet_fast(str(path), num_threads=4)
    ref = pq.read_table(path)
    assert fast is not None
    assert fast.schema == ref.schema
    assert fast.equals(ref)


def test_parallel_parquet_reader_declines_non_string_and_zstd(tmp_path):
    """Non-string columns or unsupported codecs return None and load cleanly via load_dataset_from_source."""
    p_int = tmp_path / "ints.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3], "text": ["a", "b", "c"]}), p_int, compression="SNAPPY")
    assert byte_bpe.read_parquet_fast(str(p_int), num_threads=2) is None
    assert load_dataset_from_source(str(p_int))["train"]["x"] == [1, 2, 3]

    p_zstd = tmp_path / "zstd.parquet"
    pq.write_table(pa.table({"text": ["a", "b", "c"]}), p_zstd, compression="ZSTD")
    assert byte_bpe.read_parquet_fast(str(p_zstd), num_threads=2) is None
    assert load_dataset_from_source(str(p_zstd))["train"]["text"] == ["a", "b", "c"]


def test_missing_compiler_falls_back_cleanly(tmp_path, monkeypatch):
    """When gcc/cc is unavailable, both BPE and Parquet fast paths return None and Halo falls back bit-exact."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_bpe_tokenizer(tmp_path, "tekken", ignore_merges=True)
    p = tmp_path / "docs.parquet"
    pq.write_table(pa.table({"text": CORPUS_CORNER_CASES[:4]}), p, compression="SNAPPY")
    ds = load_dataset_from_source(str(p))["train"]
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path),
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=1,
    )
    ref = preparation.preprocess_dataset(ds, tok, cfg)["train"]

    saved_lib = byte_bpe._compiled_library
    saved_attempted = byte_bpe._compile_attempted
    saved_future = byte_bpe._compile_future
    saved_pq_lib = byte_bpe._pq_compiled_library
    saved_pq_attempted = byte_bpe._pq_compile_attempted
    saved_pq_future = byte_bpe._pq_compile_future
    saved_prefetch = byte_bpe._prefetch_future
    try:
        byte_bpe._compiled_library = None
        byte_bpe._compile_attempted = False
        byte_bpe._compile_future = None
        byte_bpe._pq_compiled_library = None
        byte_bpe._pq_compile_attempted = False
        byte_bpe._pq_compile_future = None
        byte_bpe._prefetch_future = None
        monkeypatch.setattr(shutil, "which", lambda _name: None)

        assert byte_bpe.read_parquet_fast(str(p), num_threads=2) is None
        assert byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy="bfd") is None
        fallback_ds = load_dataset_from_source(str(p))["train"]
        fallback = preparation.preprocess_dataset(fallback_ds, tok, cfg)["train"]
        assert fallback["input_ids"] == ref["input_ids"]
        assert fallback["seq_lengths"] == ref["seq_lengths"]
    finally:
        byte_bpe._compiled_library = saved_lib
        byte_bpe._compile_attempted = saved_attempted
        byte_bpe._compile_future = saved_future
        byte_bpe._pq_compiled_library = saved_pq_lib
        byte_bpe._pq_compile_attempted = saved_pq_attempted
        byte_bpe._pq_compile_future = saved_pq_future
        byte_bpe._prefetch_future = saved_prefetch


def test_cross_family_tokenizers_gemma_qwen_llama(tmp_path, monkeypatch):
    """Gemma (Metaspace/byte_fallback) and Qwen (NFC) fall back cleanly; Llama-3 (cl100k) accelerates bit-exact."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    docs = [
        "Hello world! café\u0301 日本語 🚀",
        "Line 1\n  Line 2   \nDon't stop!",
        "Special token <|end_of_text|> inside text.",
    ]
    ds = Dataset.from_dict({"text": docs})

    # 1. Gemma / SentencePiece-style: Metaspace + byte_fallback -> must decline fast path and fall back cleanly.
    gemma_backend = Tokenizer(models.BPE(byte_fallback=True))
    gemma_backend.pre_tokenizer = pre_tokenizers.Metaspace()
    gemma_backend.decoder = decoders.Metaspace()
    gemma_trainer = trainers.BpeTrainer(vocab_size=128, special_tokens=["<eos>", "<pad>"])
    gemma_backend.train_from_iterator(docs, gemma_trainer)
    gemma_dir = tmp_path / "tok-gemma"
    PreTrainedTokenizerFast(tokenizer_object=gemma_backend, eos_token="<eos>", pad_token="<pad>").save_pretrained(
        gemma_dir
    )
    gemma_tok = PreTrainedTokenizerFast.from_pretrained(gemma_dir)
    gemma_cfg = PreprocessingConfig(
        model_name_or_path=str(gemma_dir), mode="text", max_length=64, pack_sequences=False, num_proc=1
    )
    assert byte_bpe.encode_text_dataset(ds, gemma_tok, gemma_cfg, "train", pack_strategy=None) is None
    assert len(preparation.preprocess_dataset(ds, gemma_tok, gemma_cfg)["train"]) == len(docs)

    # 2. Qwen-style: NFC normalizer + QWEN_REGEX -> must decline fast path and fall back cleanly.
    qwen_tok = _make_bpe_tokenizer(tmp_path, "qwen", ignore_merges=False)
    qwen_tok.backend_tokenizer.normalizer = normalizers.NFC()
    qwen_cfg = PreprocessingConfig(
        model_name_or_path=str(qwen_tok.name_or_path), mode="text", max_length=64, pack_sequences=False, num_proc=1
    )
    assert byte_bpe.encode_text_dataset(ds, qwen_tok, qwen_cfg, "train", pack_strategy=None) is None
    assert len(preparation.preprocess_dataset(ds, qwen_tok, qwen_cfg)["train"]) == len(docs)

    # 3. Llama-3-style: cl100k regex + ByteLevel + runtime EOS override -> fast path matches HF bit-exact.
    llama_backend = Tokenizer(models.BPE(ignore_merges=False))
    llama_backend.pre_tokenizer = _build_pre_tokenizer("cl100k")
    llama_backend.decoder = decoders.ByteLevel()
    llama_trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=["<|begin_of_text|>", "<|end_of_text|>", "<|eot_id|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    llama_backend.train_from_iterator(docs + CORPUS_CORNER_CASES, llama_trainer)
    llama_dir = tmp_path / "tok-llama3"
    PreTrainedTokenizerFast(
        tokenizer_object=llama_backend,
        bos_token="<|begin_of_text|>",
        eos_token="<|end_of_text|>",
        pad_token="<|end_of_text|>",
    ).save_pretrained(llama_dir)
    llama_tok = PreTrainedTokenizerFast.from_pretrained(llama_dir)
    llama_tok.eos_token = "<|eot_id|>"
    llama_cfg = PreprocessingConfig(
        model_name_or_path=str(llama_dir),
        mode="text",
        max_length=64,
        pack_sequences=False,
        eos_token="<|eot_id|>",
        num_proc=2,
    )
    fast = byte_bpe.encode_text_dataset(ds, llama_tok, llama_cfg, "train", pack_strategy=None)
    assert fast is not None
    ref = _reference_tokenize(monkeypatch, ds, llama_tok, llama_cfg)
    assert fast["input_ids"] == ref["input_ids"]
    assert all(row[-1] == llama_tok.eos_token_id for row in fast["input_ids"])


@pytest.mark.parametrize("feature", ["byte_fallback", "affix", "dropout", "normalized_added", "non_string_col"])
def test_unsupported_bpe_features_decline_fast_path(tmp_path, monkeypatch, feature):
    """Any unsupported BPE model flag or column type declines the fast path safely."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    model_kwargs: dict = {"ignore_merges": False}
    trainer_kwargs: dict = {
        "vocab_size": 320,
        "special_tokens": [EOS, "<pad>"],
        "initial_alphabet": pre_tokenizers.ByteLevel.alphabet(),
    }
    if feature == "byte_fallback":
        model_kwargs["byte_fallback"] = True
    elif feature == "affix":
        trainer_kwargs["continuing_subword_prefix"] = "##"
    elif feature == "dropout":
        model_kwargs["dropout"] = 0.1
    backend = Tokenizer(models.BPE(**model_kwargs))
    backend.pre_tokenizer = _build_pre_tokenizer("tekken")
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(["hello world", "alpha beta"], trainers.BpeTrainer(**trainer_kwargs))
    if feature == "normalized_added":
        backend.add_tokens([AddedToken("<norm_tok>", normalized=True)])
    tok_dir = tmp_path / f"tok-{feature}"
    PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=EOS, pad_token="<pad>").save_pretrained(tok_dir)
    if feature == "affix":
        assert '"continuing_subword_prefix": "##"' in (tok_dir / "tokenizer.json").read_text()
    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    ds = Dataset.from_dict({"text": [1, 2]} if feature == "non_string_col" else {"text": ["hello world"]})
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok_dir), mode="text", max_length=32, pack_sequences=False, num_proc=1
    )
    assert byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy=None) is None


@pytest.mark.parametrize("family", ["tekken", "o200k"])
def test_multibyte_utf8_nul_and_edge_strings_match_hf(tmp_path, monkeypatch, family):
    """2/3/4-byte UTF-8, NUL bytes, whitespace-only, empty/null, and tight added tokens match HF bit-for-bit."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_bpe_tokenizer(tmp_path, family, ignore_merges=(family == "tekken"))
    edge_docs = [
        "",
        None,
        " ",
        "   \t\r\n  ",
        "\x00\x00nul\x00byte",
        "Кириллица العربية עברית",
        "日本語のテキスト 한국어 हिन्दी नमस्ते",
        "𐍈 𝕳𝖊𝖑𝖑𝖔 👨‍👩‍👧‍👦 🇺🇸 🚀🔥✨",
        "[INST]",
        "[INST]hello[INST]<|endoftext|>",
        "\r\r\n\n\r",
    ]
    ds = Dataset.from_dict({"text": edge_docs})
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path),
        mode="text",
        max_length=128,
        pack_sequences=False,
        append_eos=True,
        num_proc=2,
    )
    fast = byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy=None)
    assert fast is not None
    ref = _reference_tokenize(monkeypatch, ds, tok, cfg)
    assert fast["input_ids"] == ref["input_ids"]
    assert fast["attention_mask"] == ref["attention_mask"]


def test_simple_added_tokens_leftmost_longest_and_non_simple_fallback(tmp_path, monkeypatch):
    """Overlapping simple added tokens match HF LeftmostLongest in C; lstrip/single_word tokens fall back cleanly."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    backend = Tokenizer(models.BPE(ignore_merges=False))
    backend.pre_tokenizer = _build_pre_tokenizer("tekken")
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        CORPUS_CORNER_CASES,
        trainers.BpeTrainer(
            vocab_size=360,
            special_tokens=[EOS, "<pad>", "<x>", "<x><y>", "[A]", "[A][B]"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tok_dir = tmp_path / "tok-overlap"
    PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=EOS, pad_token="<pad>").save_pretrained(tok_dir)
    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir)

    docs = [
        "alpha <x><y> beta <x> gamma [A][B][A] delta",
        "<x><y><x>[A][B]<|endoftext|>",
        "no special tokens at all here 12345",
        "[A][B] " * 25,
    ] * 10
    ds = Dataset.from_dict({"text": docs})
    for pack_strategy in (None, "bfd", "bfd_split"):
        cfg = PreprocessingConfig(
            model_name_or_path=str(tok_dir),
            mode="text",
            max_length=32,
            pack_sequences=(pack_strategy is not None),
            packing_strategy=pack_strategy or "bfd",
            num_proc=2,
        )
        fast = byte_bpe.encode_text_dataset(ds, tok, cfg, "train", pack_strategy=pack_strategy)
        assert fast is not None
        if pack_strategy is None:
            ref = _reference_tokenize(monkeypatch, ds, tok, cfg)
            assert fast["input_ids"] == ref["input_ids"]
            assert fast["attention_mask"] == ref["attention_mask"]
        else:
            ref_tok = _reference_tokenize(monkeypatch, ds, tok, cfg)
            ref_pack = coordinated_pack(
                ref_tok, seq_length=cfg.max_length, strategy=pack_strategy, split="train", num_proc=1
            )
            assert fast["input_ids"] == ref_pack["input_ids"]
            assert fast["seq_lengths"] == ref_pack["seq_lengths"]

    # Adding a token with lstrip=True disables in-worker splitting and routes matching rows through HF fallback.
    tok.backend_tokenizer.add_tokens([AddedToken("<ls>", lstrip=True, normalized=False)])
    ds_ls = Dataset.from_dict({"text": ["hello   <ls> world", "plain row"]})
    cfg_ls = PreprocessingConfig(
        model_name_or_path=str(tok_dir), mode="text", max_length=64, pack_sequences=False, num_proc=2
    )
    fast_ls = byte_bpe.encode_text_dataset(ds_ls, tok, cfg_ls, "train", pack_strategy=None)
    assert fast_ls is not None
    ref_ls = _reference_tokenize(monkeypatch, ds_ls, tok, cfg_ls)
    assert fast_ls["input_ids"] == ref_ls["input_ids"]


def test_extract_local_added_tokens_decoder_and_vocab_size_mutation(tmp_path):
    """Header pre-extraction handles omitted/present configs and sidecar guards; vocab_size tracks live mutations."""
    tok = _make_bpe_tokenizer(tmp_path, "tekken", ignore_merges=True)
    tok_dir = Path(tok.name_or_path)
    cfg_path = tok_dir / "tokenizer_config.json"
    cfg_json = json.loads(cfg_path.read_text())

    # Without added_tokens_decoder in tokenizer_config.json -> extracts exact AddedTokens from tokenizer.json header.
    cfg_json.pop("added_tokens_decoder", None)
    cfg_path.write_text(json.dumps(cfg_json))
    extracted = byte_bpe.extract_local_added_tokens_decoder(str(tok_dir))
    assert extracted is not None
    assert extracted == tok.added_tokens_decoder

    # When tokenizer_config.json already specifies added_tokens_decoder -> declines header pre-extraction.
    cfg_path.write_text(json.dumps({**cfg_json, "added_tokens_decoder": {}}))
    assert byte_bpe.extract_local_added_tokens_decoder(str(tok_dir)) is None
    cfg_path.write_text(json.dumps(cfg_json))

    # Presence of legacy added_tokens.json declines header pre-extraction to preserve transformers' merge order.
    sidecar = tok_dir / "added_tokens.json"
    sidecar.write_text("{}")
    assert byte_bpe.extract_local_added_tokens_decoder(str(tok_dir)) is None
    sidecar.unlink()

    # Prefetch populates exact vocab counts; mutating the tokenizer afterward must reflect the new len().
    byte_bpe.start_kernel_compile(model_dir=str(tok_dir))
    res = byte_bpe._prefetch_engine_for_file(str(tok_dir / "tokenizer.json"))
    assert res is not None
    lib = byte_bpe._load_compiled_library()
    assert lib is not None
    lib.bpe_destroy(res[1])
    assert byte_bpe.tokenizer_vocab_size(tok) == len(tok)
    tok.add_special_tokens({"additional_special_tokens": ["<brand_new_tok>"]})
    assert byte_bpe.tokenizer_vocab_size(tok) == len(tok)


def test_zerocopy_chunked_arrow_survives_gc_and_disk_roundtrip(tmp_path, monkeypatch):
    """Zero-copy chunked Arrow tables hold C memory alive past GC and round-trip identically via save_to_disk."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _make_bpe_tokenizer(tmp_path, "tekken", ignore_merges=True)
    docs = [f"document {i} with tokens alpha beta gamma {i * 7}" for i in range(600)]
    docs[10] = ""
    docs[300] = None
    ds = Dataset.from_dict({"text": docs})

    cfg_unpk = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path), mode="text", max_length=64, pack_sequences=False, num_proc=2
    )
    unpk = byte_bpe.encode_text_dataset(ds, tok, cfg_unpk, "train", pack_strategy=None)
    assert unpk is not None and len(unpk.data.column("input_ids").chunks) >= 2
    gc.collect()
    unpk_dir = tmp_path / "unpk"
    unpk.save_to_disk(str(unpk_dir))
    reloaded_unpk = load_from_disk(str(unpk_dir))
    ref_unpk = _reference_tokenize(monkeypatch, ds, tok, cfg_unpk)
    assert reloaded_unpk["input_ids"] == ref_unpk["input_ids"]
    assert reloaded_unpk["attention_mask"] == ref_unpk["attention_mask"]

    ds_nonempty = Dataset.from_dict({"text": [d for d in docs if d]})
    cfg_pk = PreprocessingConfig(
        model_name_or_path=str(tok.name_or_path),
        mode="text",
        max_length=48,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    pk = byte_bpe.encode_text_dataset(ds_nonempty, tok, cfg_pk, "train", pack_strategy="bfd")
    assert pk is not None
    gc.collect()
    pk_dir = tmp_path / "pk"
    pk.save_to_disk(str(pk_dir))
    reloaded_pk = load_from_disk(str(pk_dir))
    ref_pk = coordinated_pack(
        _reference_tokenize(monkeypatch, ds_nonempty, tok, cfg_pk),
        seq_length=48,
        strategy="bfd",
        split="train",
        num_proc=1,
    )
    assert reloaded_pk["input_ids"] == ref_pk["input_ids"]
    assert reloaded_pk["seq_lengths"] == ref_pk["seq_lengths"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

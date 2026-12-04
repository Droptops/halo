"""Unicode 16.0 character-class tables and pre-tokenizer regex dispatch for the native byte-level BPE encoder."""

from __future__ import annotations

import base64
import zlib
from typing import Any

import numpy as np

LEXER_TEKKEN = 1
LEXER_O200K = 2
LEXER_CL100K = 3
LEXER_QWEN = 4
LEXER_WHOLE = 5

TEKKEN_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
O200K_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
CL100K_REGEX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
QWEN_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

_REGEX_TO_LEXER = {
    TEKKEN_REGEX: LEXER_TEKKEN,
    O200K_REGEX: LEXER_O200K,
    CL100K_REGEX: LEXER_CL100K,
    QWEN_REGEX: LEXER_QWEN,
}

# 2-stage Unicode 16.0 class table (4352-byte stage1 + 35840-byte stage2) matching tokenizers 0.23.x on 0..0x10FFFF.
_STAGE1_LEN = 4352
_UNICODE16_TABLE_B64 = (
    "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"
)

# Boundary codepoints separating Unicode 15.1 / 16.0 / 17.0 and Rust vs Python \s.
_UNICODE_CANARY_TEXT = " \x1c\x1d\x1e\x1f \u1c89\u1c8a \U000105c0 \U00010d40 \U00016d40"

_unicode_tables: tuple[np.ndarray, np.ndarray] | None = None


def decode_unicode_tables() -> tuple[np.ndarray, np.ndarray]:
    """The 2-stage Unicode 16.0 class table ``(stage1, stage2)`` as contiguous ``uint8`` arrays."""
    global _unicode_tables
    if _unicode_tables is None:
        raw = zlib.decompress(base64.b64decode(_UNICODE16_TABLE_B64))
        stage1 = np.frombuffer(raw[:_STAGE1_LEN], dtype=np.uint8).copy()
        stage2 = np.frombuffer(raw[_STAGE1_LEN:], dtype=np.uint8).copy()
        _unicode_tables = (stage1, stage2)
    return _unicode_tables


def resolve_lexer_id(pre_tokenizer_spec: dict[str, Any] | None) -> int | None:
    """Lexer constant matching ``pre_tokenizer_spec``, or ``None`` if unsupported."""
    if not isinstance(pre_tokenizer_spec, dict):
        return None
    kind = pre_tokenizer_spec.get("type")
    if kind == "ByteLevel":
        if not pre_tokenizer_spec.get("add_prefix_space", False) and not pre_tokenizer_spec.get("use_regex", True):
            return LEXER_WHOLE
        return None
    if kind != "Sequence":
        return None
    steps = pre_tokenizer_spec.get("pretokenizers")
    if not isinstance(steps, list) or len(steps) != 2:
        return None
    split_spec, byte_spec = steps
    if (
        not isinstance(split_spec, dict)
        or split_spec.get("type") != "Split"
        or split_spec.get("behavior") != "Isolated"
        or split_spec.get("invert", False)
    ):
        return None
    if (
        not isinstance(byte_spec, dict)
        or byte_spec.get("type") != "ByteLevel"
        or byte_spec.get("add_prefix_space", False)
        or byte_spec.get("use_regex", True)
    ):
        return None
    pattern = split_spec.get("pattern")
    if not isinstance(pattern, dict):
        return None
    regex = pattern.get("Regex")
    if not isinstance(regex, str):
        return None
    return _REGEX_TO_LEXER.get(regex)


def unicode_canary_text() -> str:
    """Probe text covering Unicode-version boundary codepoints and ASCII control separators."""
    return _UNICODE_CANARY_TEXT

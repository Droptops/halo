#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/*
 * Fast C99 byte-level BPE bulk encoder and exact TRL BFD packer.
 * Zero third-party dependencies; matches HuggingFace tokenizers Word::merge_all
 * and TRL _pack_bfd bit-for-bit across Tekken, o200k, cl100k, Qwen, and whole-ByteLevel tokenizers.
 */

#define LEXER_TEKKEN 1
#define LEXER_O200K  2
#define LEXER_CL100K 3
#define LEXER_QWEN   4
#define LEXER_WHOLE  5

#define CLS_RN    0
#define CLS_SPACE 1
#define CLS_WS    2
#define CLS_SLASH 3
#define CLS_LL    4
#define CLS_LU_LT 5
#define CLS_LM_LO 6
#define CLS_M     7
#define CLS_N     8
#define CLS_OTHER 9

static inline int is_ws(uint8_t c)     { return c <= 2; }
static inline int is_letter(uint8_t c) { return c >= 4 && c <= 6; }
static inline int is_P(uint8_t c)      { return c != CLS_RN && !(c >= 4 && c <= 6) && c != CLS_N; }
static inline int is_U(uint8_t c)      { return c >= 5 && c <= 7; }
static inline int is_L(uint8_t c)      { return c == CLS_LL || c == CLS_LM_LO || c == CLS_M; }
static inline int is_punct(uint8_t c)  { return c == CLS_SLASH || c == CLS_M || c == CLS_OTHER; }

static inline uint32_t decode_utf8(const uint8_t *s, uint32_t pos, uint32_t len, uint32_t *next_pos) {
    uint8_t b0 = s[pos];
    if (b0 < 0x80) {
        *next_pos = pos + 1;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < len) {
        *next_pos = pos + 2;
        return ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(s[pos + 1] & 0x3F);
    }
    if ((b0 & 0xF0) == 0xE0 && pos + 2 < len) {
        *next_pos = pos + 3;
        return ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(s[pos + 1] & 0x3F) << 6) |
               (uint32_t)(s[pos + 2] & 0x3F);
    }
    if ((b0 & 0xF8) == 0xF0 && pos + 3 < len) {
        *next_pos = pos + 4;
        return ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(s[pos + 1] & 0x3F) << 12) |
               ((uint32_t)(s[pos + 2] & 0x3F) << 6) | (uint32_t)(s[pos + 3] & 0x3F);
    }
    *next_pos = pos + 1;
    return 0xFFFD;
}

static inline uint8_t cp_class(uint32_t cp, const uint8_t *st1, const uint8_t *st2) {
    if (cp < 0x110000) {
        return st2[((uint32_t)st1[cp >> 8] << 8) | (cp & 0xFF)];
    }
    return CLS_OTHER;
}

static inline uint8_t next_char_cls(const uint8_t *s, uint32_t pos, uint32_t len,
                                    const uint8_t *ascii_cls, const uint8_t *st1, const uint8_t *st2,
                                    uint32_t *next_pos) {
    uint8_t b0 = s[pos];
    if (b0 < 0x80) {
        *next_pos = pos + 1;
        return ascii_cls[b0];
    }
    uint32_t cp = decode_utf8(s, pos, len, next_pos);
    return cp_class(cp, st1, st2);
}

static inline uint32_t match_contraction(const uint8_t *s, uint32_t pos, uint32_t len) {
    if (pos + 1 >= len || s[pos] != '\'') return 0;
    uint8_t c1 = s[pos + 1] | 0x20;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < len) {
        uint8_t c2 = s[pos + 2] | 0x20;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

static inline int64_t match_Ustar_Lplus(const uint8_t *s, uint32_t q, uint32_t len,
                                        const uint8_t *ascii_cls, const uint8_t *st1, const uint8_t *st2) {
    uint32_t i = q;
    int64_t last_L_end = -1;
    while (i < len) {
        uint32_t np;
        uint8_t c = next_char_cls(s, i, len, ascii_cls, st1, st2, &np);
        if (is_U(c)) {
            if (is_L(c)) last_L_end = (int64_t)np;
            i = np;
        } else if (is_L(c)) {
            i = np;
            while (i < len) {
                uint8_t b = s[i];
                if (b >= 'a' && b <= 'z') { i++; continue; }
                if (b < 0x80) break;
                uint32_t np2;
                uint8_t c2 = next_char_cls(s, i, len, ascii_cls, st1, st2, &np2);
                if (!is_L(c2)) break;
                i = np2;
            }
            return (int64_t)i;
        } else {
            break;
        }
    }
    return last_L_end;
}

static inline int64_t match_Uplus_Lstar(const uint8_t *s, uint32_t q, uint32_t len,
                                        const uint8_t *ascii_cls, const uint8_t *st1, const uint8_t *st2) {
    uint32_t i = q;
    while (i < len) {
        uint32_t np;
        uint8_t c = next_char_cls(s, i, len, ascii_cls, st1, st2, &np);
        if (!is_U(c)) break;
        i = np;
    }
    if (i == q) return -1;
    while (i < len) {
        uint32_t np;
        uint8_t c = next_char_cls(s, i, len, ascii_cls, st1, st2, &np);
        if (!is_L(c)) break;
        i = np;
    }
    return (int64_t)i;
}

static inline uint32_t lex_tekken_or_o200k(const uint8_t *s, uint32_t pos, uint32_t len,
                                           const uint8_t *ascii_cls, const uint8_t *st1, const uint8_t *st2,
                                           int is_o200k) {
    /* Fast paths for high-frequency ASCII words, digits, punctuation, and newlines (~90% of English pieces). */
    uint8_t b0 = s[pos];
    if (b0 == ' ' && pos + 1 < len) {
        uint8_t b1 = s[pos + 1];
        if (b1 >= 'a' && b1 <= 'z') {
            uint32_t i = pos + 2;
            while (i < len && s[i] >= 'a' && s[i] <= 'z') i++;
            if (i == len || s[i] < 0x80) {
                if (is_o200k) i += match_contraction(s, i, len);
                return i;
            }
        } else if (b1 >= 'A' && b1 <= 'Z') {
            uint32_t i = pos + 2;
            while (i < len && s[i] >= 'A' && s[i] <= 'Z') i++;
            while (i < len && s[i] >= 'a' && s[i] <= 'z') i++;
            if (i == len || s[i] < 0x80) {
                if (is_o200k) i += match_contraction(s, i, len);
                return i;
            }
        }
    } else if (b0 >= 'a' && b0 <= 'z') {
        uint32_t i = pos + 1;
        while (i < len && s[i] >= 'a' && s[i] <= 'z') i++;
        if (i == len || s[i] < 0x80) {
            if (is_o200k) i += match_contraction(s, i, len);
            return i;
        }
    } else if (b0 >= 'A' && b0 <= 'Z') {
        uint32_t i = pos + 1;
        while (i < len && s[i] >= 'A' && s[i] <= 'Z') i++;
        while (i < len && s[i] >= 'a' && s[i] <= 'z') i++;
        if (i == len || s[i] < 0x80) {
            if (is_o200k) i += match_contraction(s, i, len);
            return i;
        }
    } else if (!is_o200k && b0 >= '0' && b0 <= '9') {
        return pos + 1;
    } else if ((b0 == ',' || b0 == '.' || b0 == ':' || b0 == ';' || b0 == ')' || b0 == '!' || b0 == '?') &&
               pos + 1 < len && s[pos + 1] == ' ') {
        return pos + 1;
    } else if (b0 == '\n' && pos + 1 < len && s[pos + 1] > ' ' && s[pos + 1] < 0x80) {
        return pos + 1;
    }

    uint32_t p1;
    uint8_t c0 = next_char_cls(s, pos, len, ascii_cls, st1, st2, &p1);
    int c0_is_P = is_P(c0);

    /* Branch 1: P? U* L+ (contraction? for o200k) */
    if (c0_is_P) {
        int64_t m = match_Ustar_Lplus(s, p1, len, ascii_cls, st1, st2);
        if (m >= 0) {
            uint32_t end = (uint32_t)m;
            if (is_o200k) end += match_contraction(s, end, len);
            return end;
        }
        if (c0 == CLS_M) {
            int64_t m0 = match_Ustar_Lplus(s, pos, len, ascii_cls, st1, st2);
            if (m0 >= 0) {
                uint32_t end = (uint32_t)m0;
                if (is_o200k) end += match_contraction(s, end, len);
                return end;
            }
        }
    } else {
        int64_t m0 = match_Ustar_Lplus(s, pos, len, ascii_cls, st1, st2);
        if (m0 >= 0) {
            uint32_t end = (uint32_t)m0;
            if (is_o200k) end += match_contraction(s, end, len);
            return end;
        }
    }

    /* Branch 2: P? U+ L* (contraction? for o200k) */
    if (c0_is_P) {
        int64_t m = match_Uplus_Lstar(s, p1, len, ascii_cls, st1, st2);
        if (m >= 0) {
            uint32_t end = (uint32_t)m;
            if (is_o200k) end += match_contraction(s, end, len);
            return end;
        }
        if (c0 == CLS_M) {
            int64_t m0 = match_Uplus_Lstar(s, pos, len, ascii_cls, st1, st2);
            if (m0 >= 0) {
                uint32_t end = (uint32_t)m0;
                if (is_o200k) end += match_contraction(s, end, len);
                return end;
            }
        }
    } else {
        int64_t m0 = match_Uplus_Lstar(s, pos, len, ascii_cls, st1, st2);
        if (m0 >= 0) {
            uint32_t end = (uint32_t)m0;
            if (is_o200k) end += match_contraction(s, end, len);
            return end;
        }
    }

    /* Branch 3: \p{N} (Tekken) or \p{N}{1,3} (o200k) */
    if (c0 == CLS_N) {
        uint32_t end = p1;
        if (is_o200k) {
            for (int k = 1; k < 3 && end < len; k++) {
                uint32_t np;
                uint8_t cn = next_char_cls(s, end, len, ascii_cls, st1, st2, &np);
                if (cn != CLS_N) break;
                end = np;
            }
        }
        return end;
    }

    /* Branch 4: ' '?[^\s\p{L}\p{N}]+[\r\n/]* */
    if (c0 == CLS_SPACE && p1 < len) {
        uint32_t p2;
        uint8_t c1 = next_char_cls(s, p1, len, ascii_cls, st1, st2, &p2);
        if (is_punct(c1)) {
            uint32_t i = p2;
            while (i < len) {
                uint32_t np;
                uint8_t ci = next_char_cls(s, i, len, ascii_cls, st1, st2, &np);
                if (!is_punct(ci)) break;
                i = np;
            }
            while (i < len && (s[i] == '\r' || s[i] == '\n' || s[i] == '/')) i++;
            return i;
        }
    } else if (is_punct(c0)) {
        uint32_t i = p1;
        while (i < len) {
            uint32_t np;
            uint8_t ci = next_char_cls(s, i, len, ascii_cls, st1, st2, &np);
            if (!is_punct(ci)) break;
            i = np;
        }
        while (i < len && (s[i] == '\r' || s[i] == '\n' || s[i] == '/')) i++;
        return i;
    }

    /* Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+ */
    if (is_ws(c0)) {
        uint32_t i = p1;
        uint32_t last_rn = (c0 == CLS_RN) ? p1 : 0;
        uint32_t prev_ws = pos;
        while (i < len) {
            uint32_t np;
            uint8_t ci = next_char_cls(s, i, len, ascii_cls, st1, st2, &np);
            if (!is_ws(ci)) break;
            if (ci == CLS_RN) last_rn = np;
            prev_ws = i;
            i = np;
        }
        if (last_rn > 0) return last_rn;
        if (i == len) return i;
        if (prev_ws > pos) return prev_ws;
        return p1;
    }

    return p1;
}

static inline uint32_t lex_cl100k_or_qwen(const uint8_t *s, uint32_t pos, uint32_t len,
                                          const uint8_t *ascii_cls, const uint8_t *st1, const uint8_t *st2,
                                          int max_digits) {
    uint32_t clen = match_contraction(s, pos, len);
    if (clen > 0) return pos + clen;

    uint32_t p1;
    uint8_t c0 = next_char_cls(s, pos, len, ascii_cls, st1, st2, &p1);

    /* Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+ */
    if (is_letter(c0)) {
        uint32_t i = p1;
        while (i < len) {
            uint32_t np;
            uint8_t ci = next_char_cls(s, i, len, ascii_cls, st1, st2, &np);
            if (!is_letter(ci)) break;
            i = np;
        }
        return i;
    }
    if (is_P(c0) && p1 < len) {
        uint32_t p2;
        uint8_t c1 = next_char_cls(s, p1, len, ascii_cls, st1, st2, &p2);
        if (is_letter(c1)) {
            uint32_t i = p2;
            while (i < len) {
                uint32_t np;
                uint8_t ci = next_char_cls(s, i, len, ascii_cls, st1, st2, &np);
                if (!is_letter(ci)) break;
                i = np;
            }
            return i;
        }
    }

    /* Branch 3: \p{N}{1,max_digits} */
    if (c0 == CLS_N) {
        uint32_t end = p1;
        for (int k = 1; k < max_digits && end < len; k++) {
            uint32_t np;
            uint8_t cn = next_char_cls(s, end, len, ascii_cls, st1, st2, &np);
            if (cn != CLS_N) break;
            end = np;
        }
        return end;
    }

    /* Branch 4: ' '?[^\s\p{L}\p{N}]+[\r\n]* */
    if (c0 == CLS_SPACE && p1 < len) {
        uint32_t p2;
        uint8_t c1 = next_char_cls(s, p1, len, ascii_cls, st1, st2, &p2);
        if (is_punct(c1)) {
            uint32_t i = p2;
            while (i < len) {
                uint32_t np;
                uint8_t ci = next_char_cls(s, i, len, ascii_cls, st1, st2, &np);
                if (!is_punct(ci)) break;
                i = np;
            }
            while (i < len && (s[i] == '\r' || s[i] == '\n')) i++;
            return i;
        }
    } else if (is_punct(c0)) {
        uint32_t i = p1;
        while (i < len) {
            uint32_t np;
            uint8_t ci = next_char_cls(s, i, len, ascii_cls, st1, st2, &np);
            if (!is_punct(ci)) break;
            i = np;
        }
        while (i < len && (s[i] == '\r' || s[i] == '\n')) i++;
        return i;
    }

    /* Branches 5, 6, 7 */
    if (is_ws(c0)) {
        uint32_t i = p1;
        uint32_t last_rn = (c0 == CLS_RN) ? p1 : 0;
        uint32_t prev_ws = pos;
        while (i < len) {
            uint32_t np;
            uint8_t ci = next_char_cls(s, i, len, ascii_cls, st1, st2, &np);
            if (!is_ws(ci)) break;
            if (ci == CLS_RN) last_rn = np;
            prev_ws = i;
            i = np;
        }
        if (last_rn > 0) return last_rn;
        if (i == len) return i;
        if (prev_ws > pos) return prev_ws;
        return p1;
    }

    return p1;
}

static inline uint32_t lex_next(int lexer_id, const uint8_t *s, uint32_t pos, uint32_t len,
                                const uint8_t *ascii_cls, const uint8_t *st1, const uint8_t *st2) {
    switch (lexer_id) {
        case LEXER_TEKKEN: return lex_tekken_or_o200k(s, pos, len, ascii_cls, st1, st2, 0);
        case LEXER_O200K:  return lex_tekken_or_o200k(s, pos, len, ascii_cls, st1, st2, 1);
        case LEXER_CL100K: return lex_cl100k_or_qwen(s, pos, len, ascii_cls, st1, st2, 3);
        case LEXER_QWEN:   return lex_cl100k_or_qwen(s, pos, len, ascii_cls, st1, st2, 1);
        case LEXER_WHOLE:  return len;
        default:           return pos + 1;
    }
}

/* ---------------- Fast 64-bit Hashing ---------------- */

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static inline uint64_t hash_bytes(const uint8_t *p, uint32_t n) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)n * 0xbf58476d1ce4e5b9ULL);
    uint32_t i = 0;
    while (i + 8 <= n) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        h = (h ^ v) * 0x94d049bb133111ebULL;
        h ^= h >> 31;
        i += 8;
    }
    if (i + 4 <= n) {
        uint32_t v;
        memcpy(&v, p + i, 4);
        h = (h ^ (uint64_t)v) * 0x94d049bb133111ebULL;
        i += 4;
    }
    while (i < n) {
        h = (h ^ p[i++]) * 0x100000001b3ULL;
    }
    h = mix64(h);
    return h ? h : 1;
}

static inline uint64_t pack_short_key(const uint8_t *p, uint32_t n) {
    switch (n) {
        case 8: { uint64_t v; memcpy(&v, p, 8); return v; }
        case 7: { uint32_t lo; uint16_t m; memcpy(&lo, p, 4); memcpy(&m, p + 4, 2); return (uint64_t)lo | ((uint64_t)m << 32) | ((uint64_t)p[6] << 48); }
        case 6: { uint32_t lo; uint16_t m; memcpy(&lo, p, 4); memcpy(&m, p + 4, 2); return (uint64_t)lo | ((uint64_t)m << 32); }
        case 5: { uint32_t lo; memcpy(&lo, p, 4); return (uint64_t)lo | ((uint64_t)p[4] << 32); }
        case 4: { uint32_t lo; memcpy(&lo, p, 4); return (uint64_t)lo; }
        case 3: { uint16_t lo; memcpy(&lo, p, 2); return (uint64_t)lo | ((uint64_t)p[2] << 16); }
        case 2: { uint16_t lo; memcpy(&lo, p, 2); return (uint64_t)lo; }
        default: return p[0];
    }
}

static inline uint64_t hash_short_key(uint64_t k, uint32_t n) {
    uint64_t h = mix64(k ^ ((uint64_t)n * 0x9e3779b97f4a7c15ULL));
    return h ? h : 1;
}

/* 16-byte slot (4 per cache line): pieces <= 8 bytes store their exact bytes inline with zero arena dereference. */
typedef struct {
    uint64_t key_or_hash;
    uint32_t off;
    uint32_t id_len; /* ((uint32_t)id << 8) | len; 0 marks an empty slot */
} VocabSlot;

typedef struct {
    uint64_t pair;
    uint32_t rank;
    int32_t  merged_id;
} MergeSlot;

typedef struct {
    uint8_t *arena;
    uint32_t arena_len;
    VocabSlot *vocab;
    uint32_t vocab_mask;
    MergeSlot *merges;
    uint32_t merge_mask;
    int32_t byte_id[256];
    uint8_t ascii_cls[128];
    uint8_t st1[4352];
    uint8_t *st2;
    uint8_t added_b1[32];
    uint8_t added_b2[8192];
    uint8_t added_first[256];
    uint8_t added_fbytes[4];
    uint32_t num_added_fbytes;
    uint8_t *added_arena;
    uint32_t *added_offs;
    uint32_t *added_lens;
    uint32_t num_added;
    uint32_t min_added_len;
    int lexer_id;
    int ignore_merges;
    int eos_id;
    int append_eos;
    int max_length;
    int truncate;
} BpeEngine;

static inline int32_t vocab_lookup_short(const BpeEngine *e, uint64_t k, uint32_t n, uint64_t h) {
    uint32_t idx = (uint32_t)h & e->vocab_mask;
    for (;;) {
        const VocabSlot *s = &e->vocab[idx];
        uint32_t il = s->id_len;
        if (il == 0) return -1;
        if ((il & 0xFFu) == n && s->key_or_hash == k) {
            return (int32_t)(il >> 8);
        }
        idx = (idx + 1) & e->vocab_mask;
    }
}

static inline int32_t vocab_lookup_long(const BpeEngine *e, const uint8_t *p, uint32_t n, uint64_t h) {
    uint32_t idx = (uint32_t)h & e->vocab_mask;
    for (;;) {
        const VocabSlot *s = &e->vocab[idx];
        uint32_t il = s->id_len;
        if (il == 0) return -1;
        if ((il & 0xFFu) == n && s->key_or_hash == h && memcmp(e->arena + s->off, p, n) == 0) {
            return (int32_t)(il >> 8);
        }
        idx = (idx + 1) & e->vocab_mask;
    }
}

static inline int32_t vocab_lookup_any(const BpeEngine *e, const uint8_t *p, uint32_t n) {
    if (n == 1) return e->byte_id[p[0]];
    if (n == 0 || n > 255) return -1;
    if (n <= 8) {
        uint64_t k = pack_short_key(p, n);
        return vocab_lookup_short(e, k, n, hash_short_key(k, n));
    }
    return vocab_lookup_long(e, p, n, hash_bytes(p, n));
}

static inline int merge_lookup(const BpeEngine *e, int32_t a, int32_t b, uint32_t *rank_out, int32_t *id_out) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t idx = (uint32_t)mix64(key) & e->merge_mask;
    for (;;) {
        const MergeSlot *s = &e->merges[idx];
        if (s->pair == UINT64_MAX) return 0;
        if (s->pair == key) {
            *rank_out = s->rank;
            *id_out = s->merged_id;
            return 1;
        }
        idx = (idx + 1) & e->merge_mask;
    }
}

static int has_added_token(const BpeEngine *e, const uint8_t *s, uint32_t len) {
    if (e->num_added == 0 || len < e->min_added_len) return 0;
    const uint8_t *b2 = e->added_b2;
    /* SIMD memchr fast path when all added tokens share <= 2 first bytes (e.g. '<' and '[' for Mistral/Qwen/o200k). */
    if (e->min_added_len >= 2 && e->num_added_fbytes <= 2) {
        const uint8_t *end = s + len - 1;
        for (uint32_t f = 0; f < e->num_added_fbytes; f++) {
            uint8_t fb = e->added_fbytes[f];
            const uint8_t *cur = s;
            while (cur < end) {
                const uint8_t *hit = (const uint8_t *)memchr(cur, fb, (size_t)(end - cur));
                if (!hit) break;
                uint32_t pair = ((uint32_t)hit[0] << 8) | hit[1];
                if (b2[pair >> 3] & (1u << (pair & 7))) {
                    uint32_t i = (uint32_t)(hit - s);
                    for (uint32_t k = 0; k < e->num_added; k++) {
                        uint32_t al = e->added_lens[k];
                        if (al >= 2 && i + al <= len && memcmp(hit, e->added_arena + e->added_offs[k], al) == 0) {
                            return 1;
                        }
                    }
                }
                cur = hit + 1;
            }
        }
        return 0;
    }
    const uint8_t *b1 = e->added_b1;
    if (e->min_added_len == 1) {
        for (uint32_t i = 0; i < len; i++) {
            if (b1[s[i] >> 3] & (1u << (s[i] & 7))) return 1;
        }
    }
    if (len < 2) return 0;
    uint32_t lim = len - 1;
    const uint8_t *af = e->added_first;
    for (uint32_t i = 0; i < lim; i++) {
        if (!af[s[i]]) continue;
        uint32_t pair = ((uint32_t)s[i] << 8) | s[i + 1];
        if (b2[pair >> 3] & (1u << (pair & 7))) {
            for (uint32_t k = 0; k < e->num_added; k++) {
                uint32_t al = e->added_lens[k];
                if (al >= 2 && i + al <= len && memcmp(s + i, e->added_arena + e->added_offs[k], al) == 0) {
                    return 1;
                }
            }
        }
    }
    return 0;
}

/* ---------------- Direct C99 tokenizer.json Loader ---------------- */

static void init_bytelevel_u2b(int16_t u2b[512]) {
    for (int i = 0; i < 512; i++) u2b[i] = -1;
    uint8_t present[256];
    memset(present, 0, sizeof(present));
    for (int b = '!'; b <= '~'; b++) { present[b] = 1; u2b[b] = (int16_t)b; }
    for (int b = 0xA1; b <= 0xAC; b++) { present[b] = 1; u2b[b] = (int16_t)b; }
    for (int b = 0xAE; b <= 0xFF; b++) { present[b] = 1; u2b[b] = (int16_t)b; }
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (!present[b]) {
            u2b[256 + n] = (int16_t)b;
            n++;
        }
    }
}

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} JsonCur;

static inline void j_skip_ws(JsonCur *c) {
    while (c->p < c->end) {
        uint8_t ch = *c->p;
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') c->p++;
        else break;
    }
}

static inline int hex_val(uint8_t ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return 10 + (ch - 'a');
    if (ch >= 'A' && ch <= 'F') return 10 + (ch - 'A');
    return -1;
}

static int j_parse_hex4(JsonCur *c, uint32_t *out) {
    if (c->p + 4 > c->end) return 0;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hex_val(c->p[i]);
        if (h < 0) return 0;
        v = (v << 4) | (uint32_t)h;
    }
    c->p += 4;
    *out = v;
    return 1;
}

static inline void append_utf8_cp(uint8_t **buf, uint32_t *len, uint32_t *cap, uint32_t cp) {
    if (*len + 4 > *cap) {
        *cap = (*cap ? *cap * 2 : 64);
        *buf = (uint8_t *)realloc(*buf, *cap);
    }
    uint8_t *d = *buf + *len;
    if (cp < 0x80) {
        d[0] = (uint8_t)cp;
        *len += 1;
    } else if (cp < 0x800) {
        d[0] = (uint8_t)(0xC0 | (cp >> 6));
        d[1] = (uint8_t)(0x80 | (cp & 0x3F));
        *len += 2;
    } else if (cp < 0x10000) {
        d[0] = (uint8_t)(0xE0 | (cp >> 12));
        d[1] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        d[2] = (uint8_t)(0x80 | (cp & 0x3F));
        *len += 3;
    } else {
        d[0] = (uint8_t)(0xF0 | (cp >> 18));
        d[1] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F));
        d[2] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        d[3] = (uint8_t)(0x80 | (cp & 0x3F));
        *len += 4;
    }
}

/* Parse a JSON string into raw UTF-8 bytes in a caller-reused buffer. */
static int j_parse_string(JsonCur *c, uint8_t **buf, uint32_t *out_len, uint32_t *cap) {
    j_skip_ws(c);
    if (c->p >= c->end || *c->p != '"') return 0;
    c->p++;
    uint32_t len = 0;
    while (c->p < c->end) {
        uint8_t ch = *c->p++;
        if (ch == '"') {
            *out_len = len;
            return 1;
        }
        if (ch != '\\') {
            if (len + 1 > *cap) {
                *cap = (*cap ? *cap * 2 : 64);
                *buf = (uint8_t *)realloc(*buf, *cap);
            }
            (*buf)[len++] = ch;
            continue;
        }
        if (c->p >= c->end) return 0;
        uint8_t esc = *c->p++;
        uint32_t cp;
        switch (esc) {
            case '"':  cp = '"';  break;
            case '\\': cp = '\\'; break;
            case '/':  cp = '/';  break;
            case 'b':  cp = '\b'; break;
            case 'f':  cp = '\f'; break;
            case 'n':  cp = '\n'; break;
            case 'r':  cp = '\r'; break;
            case 't':  cp = '\t'; break;
            case 'u': {
                if (!j_parse_hex4(c, &cp)) return 0;
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    if (c->p + 2 <= c->end && c->p[0] == '\\' && c->p[1] == 'u') {
                        c->p += 2;
                        uint32_t lo;
                        if (!j_parse_hex4(c, &lo)) return 0;
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                    }
                }
                break;
            }
            default: return 0;
        }
        append_utf8_cp(buf, &len, cap, cp);
    }
    return 0;
}

static int j_parse_int64(JsonCur *c, int64_t *out) {
    j_skip_ws(c);
    if (c->p >= c->end) return 0;
    int neg = 0;
    if (*c->p == '-') { neg = 1; c->p++; }
    if (c->p >= c->end || *c->p < '0' || *c->p > '9') return 0;
    int64_t v = 0;
    while (c->p < c->end && *c->p >= '0' && *c->p <= '9') {
        v = v * 10 + (*c->p - '0');
        c->p++;
    }
    *out = neg ? -v : v;
    return 1;
}

static int j_skip_value(JsonCur *c) {
    j_skip_ws(c);
    if (c->p >= c->end) return 0;
    uint8_t ch = *c->p;
    if (ch == '"') {
        c->p++;
        while (c->p < c->end) {
            uint8_t b = *c->p++;
            if (b == '"') return 1;
            if (b == '\\') {
                if (c->p >= c->end) return 0;
                c->p++;
            }
        }
        return 0;
    }
    if (ch == '{' || ch == '[') {
        uint8_t close_ch = (ch == '{') ? '}' : ']';
        c->p++;
        j_skip_ws(c);
        if (c->p < c->end && *c->p == close_ch) { c->p++; return 1; }
        for (;;) {
            if (ch == '{') {
                if (!j_skip_value(c)) return 0; /* key */
                j_skip_ws(c);
                if (c->p >= c->end || *c->p != ':') return 0;
                c->p++;
            }
            if (!j_skip_value(c)) return 0;
            j_skip_ws(c);
            if (c->p >= c->end) return 0;
            if (*c->p == ',') { c->p++; continue; }
            if (*c->p == close_ch) { c->p++; return 1; }
            return 0;
        }
    }
    /* literal (true, false, null, number) */
    while (c->p < c->end) {
        uint8_t b = *c->p;
        if (b == ',' || b == '}' || b == ']' || b == ' ' || b == '\t' || b == '\r' || b == '\n') break;
        c->p++;
    }
    return 1;
}

/* Decode UTF-8 ByteLevel string into raw bytes. Returns byte count, or -1 if any char is outside ByteLevel. */
static int32_t decode_bytelevel(const uint8_t *utf8, uint32_t utf8_len, const int16_t u2b[512],
                                uint8_t **out_buf, uint32_t *out_cap) {
    if (utf8_len > *out_cap) {
        *out_cap = utf8_len * 2 + 32;
        *out_buf = (uint8_t *)realloc(*out_buf, *out_cap);
    }
    uint32_t pos = 0;
    int32_t n = 0;
    while (pos < utf8_len) {
        uint32_t np;
        uint32_t cp = decode_utf8(utf8, pos, utf8_len, &np);
        pos = np;
        if (cp >= 512 || u2b[cp] < 0) return -1;
        (*out_buf)[n++] = (uint8_t)u2b[cp];
    }
    return n;
}

typedef struct {
    uint8_t *data;
    uint32_t len;
    uint32_t cap;
} ByteArena;

static inline uint32_t arena_push(ByteArena *a, const uint8_t *src, uint32_t n) {
    if (a->len + n > a->cap) {
        while (a->len + n > a->cap) a->cap = (a->cap ? a->cap * 2 : 65536);
        a->data = (uint8_t *)realloc(a->data, a->cap);
    }
    uint32_t off = a->len;
    if (n > 0) memcpy(a->data + off, src, n);
    a->len += n;
    return off;
}

BpeEngine *bpe_create_from_json(
    const uint8_t *json_buf, size_t json_len,
    const uint8_t *st1, const uint8_t *st2, int32_t st2_len,
    int lexer_id, int ignore_merges, int eos_id, int append_eos, int max_length, int truncate
) {
    int16_t u2b[512];
    init_bytelevel_u2b(u2b);

    BpeEngine *e = (BpeEngine *)calloc(1, sizeof(BpeEngine));
    memcpy(e->st1, st1, 4352);
    e->st2 = (uint8_t *)malloc((size_t)st2_len);
    memcpy(e->st2, st2, (size_t)st2_len);
    for (int b = 0; b < 128; b++) e->ascii_cls[b] = st2[((uint32_t)st1[0] << 8) | (uint32_t)b];
    e->lexer_id = lexer_id;
    e->ignore_merges = ignore_merges;
    e->eos_id = eos_id;
    e->append_eos = append_eos;
    e->max_length = max_length;
    e->truncate = truncate;
    for (int i = 0; i < 256; i++) e->byte_id[i] = -1;

    JsonCur cur = {json_buf, json_buf + json_len};
    j_skip_ws(&cur);
    if (cur.p >= cur.end || *cur.p != '{') { free(e->st2); free(e); return NULL; }
    cur.p++;

    uint8_t *sbuf = NULL; uint32_t scap = 0, slen = 0;
    uint8_t *sbuf2 = NULL; uint32_t scap2 = 0, slen2 = 0;
    uint8_t *blbuf = NULL; uint32_t blcap = 0;
    uint8_t *blbuf2 = NULL; uint32_t blcap2 = 0;
    uint8_t *joinbuf = NULL; uint32_t joincap = 0;

    /* Pass 1: locate added_tokens slice and model.{vocab, merges} slices */
    JsonCur added_cur = {NULL, NULL};
    JsonCur vocab_cur = {NULL, NULL};
    JsonCur merges_cur = {NULL, NULL};

    j_skip_ws(&cur);
    if (cur.p < cur.end && *cur.p != '}') {
        for (;;) {
            if (!j_parse_string(&cur, &sbuf, &slen, &scap)) goto fail;
            j_skip_ws(&cur);
            if (cur.p >= cur.end || *cur.p != ':') goto fail;
            cur.p++;
            j_skip_ws(&cur);
            if (slen == 12 && memcmp(sbuf, "added_tokens", 12) == 0) {
                added_cur.p = cur.p;
                if (!j_skip_value(&cur)) goto fail;
                added_cur.end = cur.p;
            } else if (slen == 5 && memcmp(sbuf, "model", 5) == 0) {
                if (cur.p >= cur.end || *cur.p != '{') goto fail;
                cur.p++;
                j_skip_ws(&cur);
                if (cur.p < cur.end && *cur.p != '}') {
                    for (;;) {
                        if (!j_parse_string(&cur, &sbuf, &slen, &scap)) goto fail;
                        j_skip_ws(&cur);
                        if (cur.p >= cur.end || *cur.p != ':') goto fail;
                        cur.p++;
                        j_skip_ws(&cur);
                        if (slen == 5 && memcmp(sbuf, "vocab", 5) == 0) {
                            vocab_cur.p = cur.p;
                            if (!j_skip_value(&cur)) goto fail;
                            vocab_cur.end = cur.p;
                        } else if (slen == 6 && memcmp(sbuf, "merges", 6) == 0) {
                            merges_cur.p = cur.p;
                            if (!j_skip_value(&cur)) goto fail;
                            merges_cur.end = cur.p;
                        } else {
                            if (!j_skip_value(&cur)) goto fail;
                        }
                        j_skip_ws(&cur);
                        if (cur.p >= cur.end) goto fail;
                        if (*cur.p == ',') { cur.p++; continue; }
                        if (*cur.p == '}') { cur.p++; break; }
                        goto fail;
                    }
                } else if (cur.p < cur.end) {
                    cur.p++;
                }
            } else {
                if (!j_skip_value(&cur)) goto fail;
            }
            j_skip_ws(&cur);
            if (cur.p >= cur.end) goto fail;
            if (*cur.p == ',') { cur.p++; continue; }
            if (*cur.p == '}') { cur.p++; break; }
            goto fail;
        }
    }
    if (!vocab_cur.p) goto fail;

    /* 1. Parse added_tokens */
    ByteArena added_arena = {NULL, 0, 0};
    uint32_t *added_offs = NULL, *added_lens = NULL;
    int32_t *added_ids = NULL;
    uint32_t num_added = 0, added_cap = 0;
    int32_t max_added_id = -1;
    e->min_added_len = UINT32_MAX;

    if (added_cur.p && *added_cur.p == '[') {
        added_cur.p++;
        j_skip_ws(&added_cur);
        if (added_cur.p < added_cur.end && *added_cur.p != ']') {
            for (;;) {
                j_skip_ws(&added_cur);
                if (added_cur.p >= added_cur.end || *added_cur.p != '{') goto fail_added;
                added_cur.p++;
                int64_t tid = -1;
                uint32_t clen = 0;
                int has_content = 0;
                j_skip_ws(&added_cur);
                if (added_cur.p < added_cur.end && *added_cur.p != '}') {
                    for (;;) {
                        if (!j_parse_string(&added_cur, &sbuf, &slen, &scap)) goto fail_added;
                        j_skip_ws(&added_cur);
                        if (added_cur.p >= added_cur.end || *added_cur.p != ':') goto fail_added;
                        added_cur.p++;
                        if (slen == 2 && memcmp(sbuf, "id", 2) == 0) {
                            if (!j_parse_int64(&added_cur, &tid)) goto fail_added;
                        } else if (slen == 7 && memcmp(sbuf, "content", 7) == 0) {
                            if (!j_parse_string(&added_cur, &sbuf2, &clen, &scap2)) goto fail_added;
                            has_content = 1;
                        } else {
                            if (!j_skip_value(&added_cur)) goto fail_added;
                        }
                        j_skip_ws(&added_cur);
                        if (added_cur.p >= added_cur.end) goto fail_added;
                        if (*added_cur.p == ',') { added_cur.p++; continue; }
                        if (*added_cur.p == '}') { added_cur.p++; break; }
                        goto fail_added;
                    }
                } else if (added_cur.p < added_cur.end) {
                    added_cur.p++;
                }
                if (has_content && clen > 0) {
                    if (num_added == added_cap) {
                        added_cap = (added_cap ? added_cap * 2 : 128);
                        added_offs = (uint32_t *)realloc(added_offs, added_cap * sizeof(uint32_t));
                        added_lens = (uint32_t *)realloc(added_lens, added_cap * sizeof(uint32_t));
                        added_ids = (int32_t *)realloc(added_ids, added_cap * sizeof(int32_t));
                    }
                    uint32_t off = arena_push(&added_arena, sbuf2, clen);
                    added_offs[num_added] = off;
                    added_lens[num_added] = clen;
                    added_ids[num_added] = (int32_t)tid;
                    if ((int32_t)tid > max_added_id) max_added_id = (int32_t)tid;
                    if (clen < e->min_added_len) e->min_added_len = clen;
                    if (clen == 1) {
                        uint8_t b = sbuf2[0];
                        e->added_b1[b >> 3] |= (uint8_t)(1u << (b & 7));
                    } else {
                        uint8_t fb = sbuf2[0];
                        if (!e->added_first[fb]) {
                            e->added_first[fb] = 1;
                            if (e->num_added_fbytes < 4) e->added_fbytes[e->num_added_fbytes] = fb;
                            e->num_added_fbytes++;
                        }
                        uint32_t pair = ((uint32_t)fb << 8) | sbuf2[1];
                        e->added_b2[pair >> 3] |= (uint8_t)(1u << (pair & 7));
                    }
                    num_added++;
                }
                j_skip_ws(&added_cur);
                if (added_cur.p >= added_cur.end) goto fail_added;
                if (*added_cur.p == ',') { added_cur.p++; continue; }
                if (*added_cur.p == ']') { added_cur.p++; break; }
                goto fail_added;
            }
        }
    }
    e->added_arena = added_arena.data;
    e->added_offs = added_offs;
    e->added_lens = added_lens;
    e->num_added = num_added;

    uint8_t *added_id_bits = NULL;
    uint32_t added_id_lim = (max_added_id >= 0) ? (uint32_t)(max_added_id + 1) : 0;
    if (added_id_lim > 0 && added_id_lim <= 4000000u) {
        added_id_bits = (uint8_t *)calloc((added_id_lim + 7u) >> 3, 1);
        for (uint32_t i = 0; i < num_added; i++) {
            int32_t id = added_ids[i];
            if (id >= 0 && (uint32_t)id < added_id_lim) {
                added_id_bits[(uint32_t)id >> 3] |= (uint8_t)(1u << ((uint32_t)id & 7));
            }
        }
    }
    free(added_ids);
    added_ids = NULL;

    /* 2. Parse model.vocab */
    ByteArena vocab_arena = {NULL, 0, 1u << 20};
    vocab_arena.data = (uint8_t *)malloc(vocab_arena.cap);
    uint32_t vcap = 131072, nv = 0;
    uint32_t *v_offs = (uint32_t *)malloc(vcap * sizeof(uint32_t));
    uint32_t *v_lens = (uint32_t *)malloc(vcap * sizeof(uint32_t));
    int32_t  *v_ids  = (int32_t *)malloc(vcap * sizeof(int32_t));

    if (*vocab_cur.p != '{') goto fail_vocab;
    vocab_cur.p++;
    j_skip_ws(&vocab_cur);
    if (vocab_cur.p < vocab_cur.end && *vocab_cur.p != '}') {
        for (;;) {
            if (!j_parse_string(&vocab_cur, &sbuf, &slen, &scap)) goto fail_vocab;
            j_skip_ws(&vocab_cur);
            if (vocab_cur.p >= vocab_cur.end || *vocab_cur.p != ':') goto fail_vocab;
            vocab_cur.p++;
            int64_t vid;
            if (!j_parse_int64(&vocab_cur, &vid)) goto fail_vocab;

            int is_added = (added_id_bits && vid >= 0 && (uint32_t)vid < added_id_lim &&
                            (added_id_bits[(uint32_t)vid >> 3] & (1u << ((uint32_t)vid & 7))));
            int32_t blen = decode_bytelevel(sbuf, slen, u2b, &blbuf, &blcap);
            if (blen > 0) {
                if (blen > 255 || vid < 0 || vid >= (1LL << 24)) goto fail_vocab;
                if (nv == vcap) {
                    vcap *= 2;
                    v_offs = (uint32_t *)realloc(v_offs, vcap * sizeof(uint32_t));
                    v_lens = (uint32_t *)realloc(v_lens, vcap * sizeof(uint32_t));
                    v_ids  = (int32_t *)realloc(v_ids, vcap * sizeof(int32_t));
                }
                uint32_t off = arena_push(&vocab_arena, blbuf, (uint32_t)blen);
                v_offs[nv] = off;
                v_lens[nv] = (uint32_t)blen;
                v_ids[nv] = (int32_t)vid;
                if (blen == 1 && (!is_added || e->byte_id[blbuf[0]] < 0)) e->byte_id[blbuf[0]] = (int32_t)vid;
                nv++;
            }
            j_skip_ws(&vocab_cur);
            if (vocab_cur.p >= vocab_cur.end) goto fail_vocab;
            if (*vocab_cur.p == ',') { vocab_cur.p++; continue; }
            if (*vocab_cur.p == '}') { vocab_cur.p++; break; }
            goto fail_vocab;
        }
    }
    free(added_id_bits);
    added_id_bits = NULL;

    /* Ensure all 256 single-byte tokens exist in vocab */
    for (int i = 0; i < 256; i++) {
        if (e->byte_id[i] < 0) goto fail_vocab;
    }

    e->arena = vocab_arena.data;
    e->arena_len = vocab_arena.len;
    vocab_arena.data = NULL;
    uint32_t vsize = 1;
    while (vsize < (nv > 0 ? nv : 1u) * 2u) vsize <<= 1;
    e->vocab_mask = vsize - 1;
    e->vocab = (VocabSlot *)calloc(vsize, sizeof(VocabSlot));
    for (uint32_t i = 0; i < nv; i++) {
        uint32_t vl = v_lens[i];
        const uint8_t *vp = e->arena + v_offs[i];
        uint64_t kh, h;
        if (vl <= 8) {
            kh = pack_short_key(vp, vl);
            h = hash_short_key(kh, vl);
        } else {
            h = hash_bytes(vp, vl);
            kh = h;
        }
        uint32_t idx = (uint32_t)h & e->vocab_mask;
        while (e->vocab[idx].id_len != 0) idx = (idx + 1) & e->vocab_mask;
        e->vocab[idx].key_or_hash = kh;
        e->vocab[idx].off = v_offs[i];
        e->vocab[idx].id_len = ((uint32_t)v_ids[i] << 8) | vl;
    }
    free(v_offs); free(v_lens); free(v_ids);
    v_offs = NULL; v_lens = NULL; v_ids = NULL;

    /* 3. Parse model.merges (supports both ["a", "b"] and "a b" formats) */
    uint32_t mcap = 262144, nm = 0;
    uint64_t *m_pairs = (uint64_t *)malloc(mcap * sizeof(uint64_t));
    int32_t  *m_outs  = (int32_t *)malloc(mcap * sizeof(int32_t));

    if (merges_cur.p && *merges_cur.p == '[') {
        merges_cur.p++;
        j_skip_ws(&merges_cur);
        if (merges_cur.p < merges_cur.end && *merges_cur.p != ']') {
            for (;;) {
                j_skip_ws(&merges_cur);
                if (merges_cur.p >= merges_cur.end) goto fail_merges;
                if (*merges_cur.p == '[') {
                    merges_cur.p++;
                    if (!j_parse_string(&merges_cur, &sbuf, &slen, &scap)) goto fail_merges;
                    j_skip_ws(&merges_cur);
                    if (merges_cur.p >= merges_cur.end || *merges_cur.p != ',') goto fail_merges;
                    merges_cur.p++;
                    if (!j_parse_string(&merges_cur, &sbuf2, &slen2, &scap2)) goto fail_merges;
                    j_skip_ws(&merges_cur);
                    if (merges_cur.p >= merges_cur.end || *merges_cur.p != ']') goto fail_merges;
                    merges_cur.p++;
                } else if (*merges_cur.p == '"') {
                    if (!j_parse_string(&merges_cur, &sbuf, &slen, &scap)) goto fail_merges;
                    const uint8_t *sp = (const uint8_t *)memchr(sbuf, ' ', slen);
                    if (!sp) goto fail_merges;
                    uint32_t l1 = (uint32_t)(sp - sbuf);
                    uint32_t l2 = slen - l1 - 1;
                    if (l2 > scap2) { scap2 = l2 + 32; sbuf2 = (uint8_t *)realloc(sbuf2, scap2); }
                    memcpy(sbuf2, sp + 1, l2);
                    slen = l1;
                    slen2 = l2;
                } else {
                    goto fail_merges;
                }
                int32_t la = decode_bytelevel(sbuf, slen, u2b, &blbuf, &blcap);
                int32_t lb = decode_bytelevel(sbuf2, slen2, u2b, &blbuf2, &blcap2);
                if (la < 0 || lb < 0) goto fail_merges;
                uint32_t lab = (uint32_t)(la + lb);
                if (lab > joincap) { joincap = lab * 2 + 32; joinbuf = (uint8_t *)realloc(joinbuf, joincap); }
                memcpy(joinbuf, blbuf, (size_t)la);
                memcpy(joinbuf + la, blbuf2, (size_t)lb);
                int32_t ida = vocab_lookup_any(e, blbuf, (uint32_t)la);
                int32_t idb = vocab_lookup_any(e, blbuf2, (uint32_t)lb);
                int32_t idm = vocab_lookup_any(e, joinbuf, lab);
                if (ida < 0 || idb < 0 || idm < 0) goto fail_merges;
                if (nm == mcap) {
                    mcap *= 2;
                    m_pairs = (uint64_t *)realloc(m_pairs, mcap * sizeof(uint64_t));
                    m_outs  = (int32_t *)realloc(m_outs, mcap * sizeof(int32_t));
                }
                m_pairs[nm] = ((uint64_t)(uint32_t)ida << 32) | (uint32_t)idb;
                m_outs[nm] = idm;
                nm++;

                j_skip_ws(&merges_cur);
                if (merges_cur.p >= merges_cur.end) goto fail_merges;
                if (*merges_cur.p == ',') { merges_cur.p++; continue; }
                if (*merges_cur.p == ']') { merges_cur.p++; break; }
                goto fail_merges;
            }
        }
    }

    uint32_t msize = 1;
    while (msize < (nm > 0 ? nm : 1u) * 2u) msize <<= 1;
    e->merge_mask = msize - 1;
    e->merges = (MergeSlot *)malloc(msize * sizeof(MergeSlot));
    for (uint32_t i = 0; i < msize; i++) e->merges[i].pair = UINT64_MAX;
    for (uint32_t i = 0; i < nm; i++) {
        uint64_t key = m_pairs[i];
        uint32_t idx = (uint32_t)mix64(key) & e->merge_mask;
        while (e->merges[idx].pair != UINT64_MAX && e->merges[idx].pair != key) {
            idx = (idx + 1) & e->merge_mask;
        }
        /* Keep first (lowest-rank) merge if duplicates appear */
        if (e->merges[idx].pair == UINT64_MAX) {
            e->merges[idx].pair = key;
            e->merges[idx].rank = i;
            e->merges[idx].merged_id = m_outs[i];
        }
    }
    free(m_pairs); free(m_outs);
    free(sbuf); free(sbuf2); free(blbuf); free(blbuf2); free(joinbuf);
    return e;

fail_merges:
    free(m_pairs); free(m_outs);
fail_vocab:
    free(added_id_bits);
    free(vocab_arena.data);
    free(v_offs); free(v_lens); free(v_ids);
fail_added:
    free(added_ids);
    free(e->added_arena); free(e->added_offs); free(e->added_lens);
fail:
    free(sbuf); free(sbuf2); free(blbuf); free(blbuf2); free(joinbuf);
    free(e->arena); free(e->vocab); free(e->merges); free(e->st2);
    free(e);
    return NULL;
}

void bpe_destroy(BpeEngine *e) {
    if (!e) return;
    free(e->arena); free(e->vocab); free(e->merges); free(e->st2);
    free(e->added_arena); free(e->added_offs); free(e->added_lens);
    free(e);
}

void bpe_set_config(BpeEngine *e, int eos_id, int append_eos, int max_length, int truncate) {
    if (!e) return;
    e->eos_id = eos_id;
    e->append_eos = append_eos;
    e->max_length = max_length;
    e->truncate = truncate;
}

/* ---------------- Thread-local Piece Cache & BPE Merge ---------------- */

#define PCACHE_BITS 14
#define PCACHE_SIZE (1u << PCACHE_BITS)
#define PCACHE_MASK (PCACHE_SIZE - 1u)

typedef struct {
    uint64_t hash;
    uint32_t key_off;
    uint32_t key_len;
    uint32_t val_off;
    uint32_t val_len;
} PCacheEntry;

typedef struct {
    PCacheEntry slots[PCACHE_SIZE];
    uint8_t *key_arena;
    uint32_t key_used, key_cap;
    int32_t *val_arena;
    uint32_t val_used, val_cap;
    int32_t *sym;
    int32_t *prev;
    int32_t *next;
    uint32_t *prank;
    int32_t *pmerged;
    uint32_t cap;
} ThreadScratch;

static void scratch_init(ThreadScratch *ts) {
    memset(ts, 0, sizeof(*ts));
    ts->key_cap = 1u << 20;
    ts->key_arena = (uint8_t *)malloc(ts->key_cap);
    ts->val_cap = 1u << 18;
    ts->val_arena = (int32_t *)malloc(ts->val_cap * sizeof(int32_t));
    ts->cap = 256;
    ts->sym = (int32_t *)malloc(ts->cap * sizeof(int32_t));
    ts->prev = (int32_t *)malloc(ts->cap * sizeof(int32_t));
    ts->next = (int32_t *)malloc(ts->cap * sizeof(int32_t));
    ts->prank = (uint32_t *)malloc(ts->cap * sizeof(uint32_t));
    ts->pmerged = (int32_t *)malloc(ts->cap * sizeof(int32_t));
}

static void scratch_free(ThreadScratch *ts) {
    free(ts->key_arena);
    free(ts->val_arena);
    free(ts->sym);
    free(ts->prev);
    free(ts->next);
    free(ts->prank);
    free(ts->pmerged);
}

static void scratch_ensure(ThreadScratch *ts, uint32_t n) {
    if (n <= ts->cap) return;
    while (ts->cap < n) ts->cap *= 2;
    ts->sym = (int32_t *)realloc(ts->sym, ts->cap * sizeof(int32_t));
    ts->prev = (int32_t *)realloc(ts->prev, ts->cap * sizeof(int32_t));
    ts->next = (int32_t *)realloc(ts->next, ts->cap * sizeof(int32_t));
    ts->prank = (uint32_t *)realloc(ts->prank, ts->cap * sizeof(uint32_t));
    ts->pmerged = (int32_t *)realloc(ts->pmerged, ts->cap * sizeof(int32_t));
}

typedef struct { uint32_t rank; int32_t pos; int32_t merged_id; } HeapItem;

static inline int heap_less(HeapItem a, HeapItem b) {
    return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos);
}

static void heap_push(HeapItem **h, uint32_t *sz, uint32_t *cap, HeapItem item) {
    if (*sz == *cap) {
        *cap = (*cap ? *cap * 2 : 128);
        *h = (HeapItem *)realloc(*h, *cap * sizeof(HeapItem));
    }
    uint32_t i = (*sz)++;
    HeapItem *arr = *h;
    while (i > 0) {
        uint32_t p = (i - 1) >> 1;
        if (!heap_less(item, arr[p])) break;
        arr[i] = arr[p];
        i = p;
    }
    arr[i] = item;
}

static HeapItem heap_pop(HeapItem *arr, uint32_t *sz) {
    HeapItem top = arr[0];
    uint32_t n = --(*sz);
    HeapItem last = arr[n];
    uint32_t i = 0;
    for (;;) {
        uint32_t l = (i << 1) + 1;
        if (l >= n) break;
        uint32_t r = l + 1;
        uint32_t best = (r < n && heap_less(arr[r], arr[l])) ? r : l;
        if (!heap_less(arr[best], last)) break;
        arr[i] = arr[best];
        i = best;
    }
    if (n > 0) arr[i] = last;
    return top;
}

static uint32_t bpe_merge_piece(const BpeEngine *e, ThreadScratch *ts,
                                const uint8_t *p, uint32_t len, int32_t *out_ids) {
    if (len == 1) {
        out_ids[0] = e->byte_id[p[0]];
        return 1;
    }
    scratch_ensure(ts, len);
    int32_t *sym = ts->sym;
    int32_t *prev = ts->prev;
    int32_t *next = ts->next;

    for (uint32_t i = 0; i < len; i++) {
        sym[i] = e->byte_id[p[i]];
        prev[i] = (int32_t)i - 1;
        next[i] = (i + 1 < len) ? (int32_t)(i + 1) : -1;
    }

    if (len <= 64) {
        uint32_t *prank = ts->prank;
        int32_t *pmerged = ts->pmerged;
        for (uint32_t i = 0; i + 1 < len; i++) {
            uint32_t r; int32_t mid;
            if (merge_lookup(e, sym[i], sym[i + 1], &r, &mid)) {
                prank[i] = r; pmerged[i] = mid;
            } else {
                prank[i] = UINT32_MAX;
            }
        }
        prank[len - 1] = UINT32_MAX;
        for (;;) {
            uint32_t best_r = UINT32_MAX;
            int32_t best_i = -1;
            for (int32_t i = 0; i >= 0; i = next[i]) {
                if (prank[i] < best_r) {
                    best_r = prank[i];
                    best_i = i;
                }
            }
            if (best_i < 0) break;
            int32_t j = next[best_i];
            int32_t k = next[j];
            int32_t pr = prev[best_i];
            sym[best_i] = pmerged[best_i];
            next[best_i] = k;
            if (k >= 0) prev[k] = best_i;
            sym[j] = -1;
            if (k >= 0) {
                uint32_t r; int32_t mid;
                if (merge_lookup(e, sym[best_i], sym[k], &r, &mid)) {
                    prank[best_i] = r; pmerged[best_i] = mid;
                } else {
                    prank[best_i] = UINT32_MAX;
                }
            } else {
                prank[best_i] = UINT32_MAX;
            }
            if (pr >= 0) {
                uint32_t r; int32_t mid;
                if (merge_lookup(e, sym[pr], sym[best_i], &r, &mid)) {
                    prank[pr] = r; pmerged[pr] = mid;
                } else {
                    prank[pr] = UINT32_MAX;
                }
            }
        }
    } else {
        HeapItem *heap = NULL;
        uint32_t hsz = 0, hcap = 0;
        for (uint32_t i = 0; i + 1 < len; i++) {
            uint32_t r; int32_t mid;
            if (merge_lookup(e, sym[i], sym[i + 1], &r, &mid)) {
                HeapItem it = {r, (int32_t)i, mid};
                heap_push(&heap, &hsz, &hcap, it);
            }
        }
        while (hsz > 0) {
            HeapItem top = heap_pop(heap, &hsz);
            int32_t i = top.pos;
            if (sym[i] < 0) continue;
            int32_t j = next[i];
            if (j < 0 || sym[j] < 0) continue;
            uint32_t r_chk; int32_t mid_chk;
            if (!merge_lookup(e, sym[i], sym[j], &r_chk, &mid_chk) || r_chk != top.rank) continue;
            int32_t k = next[j];
            int32_t pr = prev[i];
            sym[i] = top.merged_id;
            next[i] = k;
            if (k >= 0) prev[k] = i;
            sym[j] = -1;
            if (pr >= 0 && sym[pr] >= 0) {
                uint32_t r; int32_t mid;
                if (merge_lookup(e, sym[pr], sym[i], &r, &mid)) {
                    HeapItem it = {r, pr, mid};
                    heap_push(&heap, &hsz, &hcap, it);
                }
            }
            if (k >= 0 && sym[k] >= 0) {
                uint32_t r; int32_t mid;
                if (merge_lookup(e, sym[i], sym[k], &r, &mid)) {
                    HeapItem it = {r, i, mid};
                    heap_push(&heap, &hsz, &hcap, it);
                }
            }
        }
        free(heap);
    }

    uint32_t out_n = 0;
    for (int32_t i = 0; i >= 0; i = next[i]) {
        out_ids[out_n++] = sym[i];
    }
    return out_n;
}

static inline void append_tokens(int32_t **buf, uint32_t *len, uint32_t *cap, const int32_t *src, uint32_t n) {
    if (*len + n > *cap) {
        while (*len + n > *cap) *cap = (*cap ? *cap * 2 : 4096);
        *buf = (int32_t *)realloc(*buf, (*cap) * sizeof(int32_t));
    }
    memcpy(*buf + *len, src, n * sizeof(int32_t));
    *len += n;
}

static void encode_one_doc(const BpeEngine *e, ThreadScratch *ts,
                           const uint8_t *s, uint32_t slen, uint32_t early_stop_len,
                           int32_t **out_buf, uint32_t *out_len, uint32_t *out_cap) {
    uint32_t start_out = *out_len;
    uint32_t pos = 0;
    int32_t stack_ids[128];
    int add_eos = (e->append_eos && e->eos_id >= 0);
    /* When truncating directly, cap before EOS so EOS still fits at max_length - 1. */
    uint32_t stop_cap = 0;
    if (e->truncate) {
        stop_cap = (uint32_t)(add_eos ? (e->max_length > 0 ? e->max_length - 1 : 0) : e->max_length);
    } else if (early_stop_len > 0) {
        stop_cap = early_stop_len;
    }

    int hit_early_bfd_cap = 0;
    while (pos < slen) {
        uint32_t end = lex_next(e->lexer_id, s, pos, slen, e->ascii_cls, e->st1, e->st2);
        const uint8_t *p = s + pos;
        uint32_t plen = end - pos;
        pos = end;

        if (plen == 1) {
            if (*out_len + 1 > *out_cap) {
                *out_cap = (*out_cap ? *out_cap * 2 : 4096);
                *out_buf = (int32_t *)realloc(*out_buf, (*out_cap) * sizeof(int32_t));
            }
            (*out_buf)[(*out_len)++] = e->byte_id[p[0]];
            if (stop_cap > 0 && (*out_len - start_out) >= stop_cap) {
                if (!e->truncate) hit_early_bfd_cap = 1;
                break;
            }
            continue;
        }
        uint64_t h;
        if (plen <= 8) {
            uint64_t k = pack_short_key(p, plen);
            h = hash_short_key(k, plen);
            if (e->ignore_merges) {
                int32_t vid = vocab_lookup_short(e, k, plen, h);
                if (vid >= 0) {
                    if (*out_len + 1 > *out_cap) {
                        *out_cap = (*out_cap ? *out_cap * 2 : 4096);
                        *out_buf = (int32_t *)realloc(*out_buf, (*out_cap) * sizeof(int32_t));
                    }
                    (*out_buf)[(*out_len)++] = vid;
                    if (stop_cap > 0 && (*out_len - start_out) >= stop_cap) {
                        if (!e->truncate) hit_early_bfd_cap = 1;
                        break;
                    }
                    continue;
                }
            }
        } else {
            h = hash_bytes(p, plen);
            if (e->ignore_merges && plen <= 255) {
                int32_t vid = vocab_lookup_long(e, p, plen, h);
                if (vid >= 0) {
                    if (*out_len + 1 > *out_cap) {
                        *out_cap = (*out_cap ? *out_cap * 2 : 4096);
                        *out_buf = (int32_t *)realloc(*out_buf, (*out_cap) * sizeof(int32_t));
                    }
                    (*out_buf)[(*out_len)++] = vid;
                    if (stop_cap > 0 && (*out_len - start_out) >= stop_cap) {
                        if (!e->truncate) hit_early_bfd_cap = 1;
                        break;
                    }
                    continue;
                }
            }
        }
        PCacheEntry *ce = &ts->slots[h & PCACHE_MASK];
        if (ce->hash == h && ce->key_len == plen &&
            memcmp(ts->key_arena + ce->key_off, p, plen) == 0) {
            append_tokens(out_buf, out_len, out_cap, ts->val_arena + ce->val_off, ce->val_len);
            if (stop_cap > 0 && (*out_len - start_out) >= stop_cap) {
                if (!e->truncate) hit_early_bfd_cap = 1;
                break;
            }
            continue;
        }
        int32_t *tmp = (plen <= 128) ? stack_ids : (int32_t *)malloc(plen * sizeof(int32_t));
        uint32_t ntok = bpe_merge_piece(e, ts, p, plen, tmp);
        append_tokens(out_buf, out_len, out_cap, tmp, ntok);
        if (plen <= 64 && ts->key_used + plen <= ts->key_cap && ts->val_used + ntok <= ts->val_cap) {
            ce->hash = h;
            ce->key_off = ts->key_used;
            ce->key_len = plen;
            memcpy(ts->key_arena + ts->key_used, p, plen);
            ts->key_used += plen;
            ce->val_off = ts->val_used;
            ce->val_len = ntok;
            memcpy(ts->val_arena + ts->val_used, tmp, ntok * sizeof(int32_t));
            ts->val_used += ntok;
        }
        if (plen > 128) free(tmp);
        if (stop_cap > 0 && (*out_len - start_out) >= stop_cap) {
            if (!e->truncate) hit_early_bfd_cap = 1;
            break;
        }
    }

    uint32_t doc_toks = *out_len - start_out;
    if (e->truncate) {
        if (doc_toks > stop_cap) *out_len = start_out + stop_cap;
        if (add_eos) {
            int32_t eos = e->eos_id;
            append_tokens(out_buf, out_len, out_cap, &eos, 1);
        }
    } else if (hit_early_bfd_cap) {
        /* Fused BFD truncate: already >= early_stop_len tokens, so EOS would be sliced off. */
        if (doc_toks > early_stop_len) *out_len = start_out + early_stop_len;
    } else {
        if (add_eos) {
            int32_t eos = e->eos_id;
            append_tokens(out_buf, out_len, out_cap, &eos, 1);
        }
    }
}

/* Single-string probe helper for runtime parity verification. */
int32_t bpe_encode_probe(const BpeEngine *e, const uint8_t *s, int32_t slen, int32_t *out_ids, int32_t out_cap) {
    if (has_added_token(e, s, (uint32_t)slen)) return -2;
    ThreadScratch ts;
    scratch_init(&ts);
    int32_t *buf = NULL;
    uint32_t len = 0, cap = 0;
    encode_one_doc(e, &ts, s, (uint32_t)slen, 0, &buf, &len, &cap);
    scratch_free(&ts);
    if ((int32_t)len > out_cap) {
        free(buf);
        return -1;
    }
    if (len > 0) memcpy(out_ids, buf, len * sizeof(int32_t));
    free(buf);
    return (int32_t)len;
}

/* ---------------- Exact TRL BFD Packing ---------------- */

typedef struct {
    int32_t *values;
    int32_t *offsets;
    int32_t *seq_len_values;
    int32_t *seq_len_offsets;
    int32_t num_packed_rows;
    int32_t total_tokens;
    int32_t total_seqs;
} PackedBatch;

static void pack_bfd_one_batch(const int32_t *in_vals, const int32_t *in_offs, int32_t num_rows,
                               int32_t seq_length, int split_overflow, PackedBatch *out) {
    int32_t max_frags = num_rows;
    if (split_overflow) {
        int32_t tot_f = 0;
        for (int32_t i = 0; i < num_rows; i++) {
            int32_t l = in_offs[i + 1] - in_offs[i];
            if (l > 0) tot_f += (l + seq_length - 1) / seq_length;
        }
        max_frags = tot_f;
    }
    if (max_frags == 0) {
        memset(out, 0, sizeof(*out));
        out->offsets = (int32_t *)calloc(1, sizeof(int32_t));
        out->seq_len_offsets = (int32_t *)calloc(1, sizeof(int32_t));
        return;
    }
    int32_t *frag_off = (int32_t *)malloc((size_t)max_frags * sizeof(int32_t));
    int32_t *frag_len = (int32_t *)malloc((size_t)max_frags * sizeof(int32_t));
    int32_t nfrags = 0;
    for (int32_t i = 0; i < num_rows; i++) {
        int32_t s = in_offs[i];
        int32_t l = in_offs[i + 1] - s;
        if (l <= 0) continue;
        if (!split_overflow) {
            if (l > seq_length) l = seq_length;
            frag_off[nfrags] = s;
            frag_len[nfrags] = l;
            nfrags++;
        } else {
            while (l > 0) {
                int32_t take = (l > seq_length) ? seq_length : l;
                frag_off[nfrags] = s;
                frag_len[nfrags] = take;
                nfrags++;
                s += take;
                l -= take;
            }
        }
    }
    if (nfrags <= 0) {
        free(frag_off); free(frag_len);
        memset(out, 0, sizeof(*out));
        out->offsets = (int32_t *)calloc(1, sizeof(int32_t));
        out->seq_len_offsets = (int32_t *)calloc(1, sizeof(int32_t));
        return;
    }

    int32_t *counts = (int32_t *)calloc((size_t)(seq_length + 2), sizeof(int32_t));
    for (int32_t i = 0; i < nfrags; i++) counts[frag_len[i]]++;
    int32_t acc = 0;
    for (int32_t l = seq_length; l >= 1; l--) {
        int32_t c = counts[l];
        counts[l] = acc;
        acc += c;
    }
    int32_t *order = (int32_t *)malloc((size_t)nfrags * sizeof(int32_t));
    for (int32_t i = 0; i < nfrags; i++) {
        order[counts[frag_len[i]]++] = i;
    }
    free(counts);

    int32_t tree_size = 1;
    while (tree_size < seq_length) tree_size <<= 1;
    int32_t *tree = (int32_t *)calloc((size_t)(2 * tree_size), sizeof(int32_t));
    {
        int32_t idx = tree_size + seq_length - 1;
        tree[idx] = seq_length;
        while (idx > 1) {
            idx >>= 1;
            int32_t l = tree[idx << 1], r = tree[(idx << 1) + 1];
            tree[idx] = l >= r ? l : r;
        }
    }

    int32_t *q_head = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t *q_tail = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    for (int32_t s = 0; s <= seq_length; s++) { q_head[s] = -1; q_tail[s] = -1; }
    int32_t *bin_qnext = (int32_t *)malloc((size_t)nfrags * sizeof(int32_t));

    int32_t *bin_fhead = (int32_t *)malloc((size_t)nfrags * sizeof(int32_t));
    int32_t *bin_ftail = (int32_t *)malloc((size_t)nfrags * sizeof(int32_t));
    int32_t *bin_len   = (int32_t *)malloc((size_t)nfrags * sizeof(int32_t));
    int32_t *frag_next = (int32_t *)malloc((size_t)nfrags * sizeof(int32_t));
    int32_t nbins = 0;

    for (int32_t oi = 0; oi < nfrags; oi++) {
        int32_t fid = order[oi];
        int32_t flen = frag_len[fid];
        int32_t ti = 1;
        while (ti < tree_size) {
            if (tree[ti << 1] >= flen) ti = ti << 1;
            else ti = (ti << 1) + 1;
        }
        int32_t space = tree[ti];
        int32_t bid;
        if (space < seq_length) {
            bid = q_head[space];
            q_head[space] = bin_qnext[bid];
            if (q_head[space] < 0) {
                q_tail[space] = -1;
                int32_t ri = tree_size + space - 1;
                tree[ri] = 0;
                while (ri > 1) {
                    ri >>= 1;
                    int32_t l = tree[ri << 1], r = tree[(ri << 1) + 1];
                    tree[ri] = l >= r ? l : r;
                }
            }
        } else {
            bid = nbins++;
            bin_fhead[bid] = -1;
            bin_ftail[bid] = -1;
            bin_len[bid] = 0;
        }
        frag_next[fid] = -1;
        if (bin_fhead[bid] < 0) bin_fhead[bid] = fid;
        else frag_next[bin_ftail[bid]] = fid;
        bin_ftail[bid] = fid;
        bin_len[bid] += flen;

        int32_t new_space = space - flen;
        bin_qnext[bid] = -1;
        if (q_head[new_space] < 0) {
            q_head[new_space] = bid;
            q_tail[new_space] = bid;
            if (new_space > 0) {
                int32_t ai = tree_size + new_space - 1;
                tree[ai] = new_space;
                while (ai > 1) {
                    ai >>= 1;
                    int32_t l = tree[ai << 1], r = tree[(ai << 1) + 1];
                    tree[ai] = l >= r ? l : r;
                }
            }
        } else {
            bin_qnext[q_tail[new_space]] = bid;
            q_tail[new_space] = bid;
        }
    }

    int32_t total_toks = 0;
    for (int32_t b = 0; b < nbins; b++) total_toks += bin_len[b];
    out->num_packed_rows = nbins;
    out->total_tokens = total_toks;
    out->total_seqs = nfrags;
    out->values = (int32_t *)malloc((size_t)(total_toks > 0 ? total_toks : 1) * sizeof(int32_t));
    out->offsets = (int32_t *)malloc((size_t)(nbins + 1) * sizeof(int32_t));
    out->seq_len_values = (int32_t *)malloc((size_t)(nfrags > 0 ? nfrags : 1) * sizeof(int32_t));
    out->seq_len_offsets = (int32_t *)malloc((size_t)(nbins + 1) * sizeof(int32_t));

    int32_t vpos = 0, spos = 0;
    out->offsets[0] = 0;
    out->seq_len_offsets[0] = 0;
    for (int32_t b = 0; b < nbins; b++) {
        for (int32_t f = bin_fhead[b]; f >= 0; f = frag_next[f]) {
            int32_t fl = frag_len[f];
            memcpy(out->values + vpos, in_vals + frag_off[f], (size_t)fl * sizeof(int32_t));
            vpos += fl;
            out->seq_len_values[spos++] = fl;
        }
        out->offsets[b + 1] = vpos;
        out->seq_len_offsets[b + 1] = spos;
    }

    free(frag_off); free(frag_len); free(order); free(tree);
    free(q_head); free(q_tail); free(bin_qnext);
    free(bin_fhead); free(bin_ftail); free(bin_len); free(frag_next);
}

/* ---------------- Zero-Copy ChunkedArray Input + Multithreaded Execution ---------------- */

typedef struct {
    const uint8_t *data;
    const int64_t *offs64;
    const int32_t *offs32;
    const uint8_t *validity;
    int64_t array_offset;
    int64_t row_start;
    int64_t row_end;
} TextChunkDesc;

static inline int fetch_row(const TextChunkDesc *chunks, int32_t num_chunks, int32_t *hint,
                            int64_t row_idx, const uint8_t **ptr_out, uint32_t *len_out) {
    int32_t c = *hint;
    if (c >= num_chunks || row_idx < chunks[c].row_start || row_idx >= chunks[c].row_end) {
        int32_t lo = 0, hi = num_chunks - 1;
        while (lo <= hi) {
            int32_t mid = (lo + hi) >> 1;
            if (row_idx < chunks[mid].row_start) hi = mid - 1;
            else if (row_idx >= chunks[mid].row_end) lo = mid + 1;
            else { c = mid; break; }
        }
        *hint = c;
    }
    const TextChunkDesc *d = &chunks[c];
    int64_t gidx = d->array_offset + (row_idx - d->row_start);
    if (d->validity && !(d->validity[gidx >> 3] & (1u << (gidx & 7)))) return 0;
    int64_t s0 = d->offs64 ? d->offs64[gidx] : (int64_t)d->offs32[gidx];
    int64_t s1 = d->offs64 ? d->offs64[gidx + 1] : (int64_t)d->offs32[gidx + 1];
    if (s1 <= s0) return 0;
    *ptr_out = d->data + s0;
    *len_out = (uint32_t)(s1 - s0);
    return 1;
}

/* Fast check whether any row across all input chunks is null or empty (""). */
int32_t bpe_has_empty_or_null(const TextChunkDesc *chunks, int32_t num_chunks) {
    for (int32_t c = 0; c < num_chunks; c++) {
        const TextChunkDesc *d = &chunks[c];
        int64_t n = d->row_end - d->row_start;
        for (int64_t i = 0; i < n; i++) {
            int64_t gidx = d->array_offset + i;
            if (d->validity && !(d->validity[gidx >> 3] & (1u << (gidx & 7)))) return 1;
            int64_t s0 = d->offs64 ? d->offs64[gidx] : (int64_t)d->offs32[gidx];
            int64_t s1 = d->offs64 ? d->offs64[gidx + 1] : (int64_t)d->offs32[gidx + 1];
            if (s1 <= s0) return 1;
        }
    }
    return 0;
}

typedef struct {
    int32_t *values;
    int32_t *offsets;
    uint8_t *status; /* 0=ok, 1=empty/null(rejected), 2=added_token_fallback */
    int32_t num_rows;
    int32_t total_tokens;
    int32_t valid_rows;
    int32_t fallback_rows;
    PackedBatch packed;
    int is_packed;
} ChunkResult;

typedef struct {
    const BpeEngine *eng;
    const TextChunkDesc *chunks;
    int32_t num_in_chunks;
    int64_t total_rows;
    int32_t chunk_rows;
    int32_t num_chunks;
    int fuse_pack;
    int32_t pack_seq_len;
    int pack_split;
    volatile int32_t next_chunk;
    ChunkResult *results;
} JobCtx;

static void *worker_main(void *arg) {
    JobCtx *ctx = (JobCtx *)arg;
    ThreadScratch ts;
    scratch_init(&ts);
    int32_t chunk_hint = 0;
    uint32_t early_stop = (ctx->fuse_pack && !ctx->pack_split) ? (uint32_t)ctx->pack_seq_len : 0;

    for (;;) {
        int32_t cid = __sync_fetch_and_add(&ctx->next_chunk, 1);
        if (cid >= ctx->num_chunks) break;
        int64_t r0 = (int64_t)cid * ctx->chunk_rows;
        int64_t r1 = r0 + ctx->chunk_rows;
        if (r1 > ctx->total_rows) r1 = ctx->total_rows;
        int32_t nr = (int32_t)(r1 - r0);

        ChunkResult *cr = &ctx->results[cid];
        cr->num_rows = nr;
        cr->offsets = (int32_t *)malloc((size_t)(nr + 1) * sizeof(int32_t));
        cr->status = (uint8_t *)calloc((size_t)nr, 1);
        uint32_t cap = (uint32_t)nr * 128u;
        uint32_t len = 0;
        int32_t *vals = (int32_t *)malloc((cap > 0 ? cap : 16u) * sizeof(int32_t));
        cr->offsets[0] = 0;
        int32_t valid = 0, fbs = 0;

        for (int32_t i = 0; i < nr; i++) {
            const uint8_t *str;
            uint32_t slen;
            if (!fetch_row(ctx->chunks, ctx->num_in_chunks, &chunk_hint, r0 + i, &str, &slen)) {
                cr->status[i] = 1;
                cr->offsets[i + 1] = (int32_t)len;
                continue;
            }
            if (has_added_token(ctx->eng, str, slen)) {
                cr->status[i] = 2;
                fbs++;
                valid++;
                cr->offsets[i + 1] = (int32_t)len;
                continue;
            }
            encode_one_doc(ctx->eng, &ts, str, slen, early_stop, &vals, &len, &cap);
            valid++;
            cr->offsets[i + 1] = (int32_t)len;
        }
        cr->values = vals;
        cr->total_tokens = (int32_t)len;
        cr->valid_rows = valid;
        cr->fallback_rows = fbs;

        if (ctx->fuse_pack && fbs == 0) {
            pack_bfd_one_batch(cr->values, cr->offsets, nr, ctx->pack_seq_len, ctx->pack_split, &cr->packed);
            cr->is_packed = 1;
            free(cr->values); cr->values = NULL;
            free(cr->offsets); cr->offsets = NULL;
        }
    }
    scratch_free(&ts);
    return NULL;
}

typedef struct {
    ChunkResult *results;
    int32_t num_chunks;
    int32_t chunk_rows;
} BatchJobOut;

BatchJobOut *bpe_run_mt(
    const BpeEngine *eng,
    const TextChunkDesc *chunks, int32_t num_in_chunks, int64_t total_rows,
    int32_t chunk_rows, int num_threads, int fuse_pack, int32_t pack_seq_len, int pack_split
) {
    int32_t num_chunks = (int32_t)((total_rows + chunk_rows - 1) / chunk_rows);
    if (num_threads < 1) num_threads = 1;
    if (num_threads > num_chunks && num_chunks > 0) num_threads = num_chunks;

    JobCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.eng = eng;
    ctx.chunks = chunks;
    ctx.num_in_chunks = num_in_chunks;
    ctx.total_rows = total_rows;
    ctx.chunk_rows = chunk_rows;
    ctx.num_chunks = num_chunks;
    ctx.fuse_pack = fuse_pack;
    ctx.pack_seq_len = pack_seq_len;
    ctx.pack_split = pack_split;
    ctx.results = (ChunkResult *)calloc((size_t)(num_chunks > 0 ? num_chunks : 1), sizeof(ChunkResult));

    if (num_threads == 1 || num_chunks <= 1) {
        worker_main(&ctx);
    } else {
        pthread_t *threads = (pthread_t *)malloc((size_t)num_threads * sizeof(pthread_t));
        for (int t = 0; t < num_threads; t++) pthread_create(&threads[t], NULL, worker_main, &ctx);
        for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);
        free(threads);
    }

    BatchJobOut *out = (BatchJobOut *)malloc(sizeof(BatchJobOut));
    out->results = ctx.results;
    out->num_chunks = num_chunks;
    out->chunk_rows = chunk_rows;
    return out;
}

void bpe_free_job(BatchJobOut *job) {
    if (!job) return;
    for (int32_t i = 0; i < job->num_chunks; i++) {
        ChunkResult *cr = &job->results[i];
        free(cr->values); free(cr->offsets); free(cr->status);
        if (cr->is_packed) {
            free(cr->packed.values); free(cr->packed.offsets);
            free(cr->packed.seq_len_values); free(cr->packed.seq_len_offsets);
        }
    }
    free(job->results);
    free(job);
}

int32_t bpe_get_chunk_fallbacks(const BatchJobOut *job, int32_t cid, int32_t *out_local_indices) {
    const ChunkResult *cr = &job->results[cid];
    if (cr->fallback_rows == 0) return 0;
    int32_t cnt = 0;
    for (int32_t i = 0; i < cr->num_rows; i++) {
        if (cr->status[i] == 2) out_local_indices[cnt++] = i;
    }
    return cnt;
}

void bpe_fill_chunk_fallbacks(BatchJobOut *job, int32_t cid,
                              const int32_t *fb_local_idx, const int32_t *fb_vals, const int32_t *fb_offs,
                              int32_t n_fb, int do_pack, int32_t seq_length, int split_overflow) {
    ChunkResult *cr = &job->results[cid];
    int32_t nr = cr->num_rows;
    int32_t extra = (n_fb > 0) ? fb_offs[n_fb] : 0;
    int32_t *merged_vals = (int32_t *)malloc((size_t)(cr->total_tokens + extra + 1) * sizeof(int32_t));
    int32_t *merged_offs = (int32_t *)malloc((size_t)(nr + 1) * sizeof(int32_t));
    int32_t pos = 0, fi = 0;
    merged_offs[0] = 0;
    for (int32_t i = 0; i < nr; i++) {
        if (cr->status[i] == 2 && fi < n_fb && fb_local_idx[fi] == i) {
            int32_t s = fb_offs[fi], l = fb_offs[fi + 1] - s;
            if (l > 0) memcpy(merged_vals + pos, fb_vals + s, (size_t)l * sizeof(int32_t));
            pos += l;
            cr->status[i] = 0;
            fi++;
        } else if (cr->status[i] == 0) {
            int32_t s = cr->offsets[i], l = cr->offsets[i + 1] - s;
            if (l > 0) memcpy(merged_vals + pos, cr->values + s, (size_t)l * sizeof(int32_t));
            pos += l;
        }
        merged_offs[i + 1] = pos;
    }
    cr->fallback_rows = 0;
    free(cr->values); free(cr->offsets);
    if (do_pack) {
        pack_bfd_one_batch(merged_vals, merged_offs, nr, seq_length, split_overflow, &cr->packed);
        cr->is_packed = 1;
        cr->values = NULL; cr->offsets = NULL; cr->total_tokens = 0;
        free(merged_vals); free(merged_offs);
    } else {
        cr->values = merged_vals;
        cr->offsets = merged_offs;
        cr->total_tokens = pos;
    }
}

void bpe_get_unpacked_totals(const BatchJobOut *job, int64_t *tot_valid_rows, int64_t *tot_tokens) {
    int64_t r = 0, t = 0;
    for (int32_t c = 0; c < job->num_chunks; c++) {
        r += job->results[c].valid_rows;
        t += job->results[c].total_tokens;
    }
    *tot_valid_rows = r;
    *tot_tokens = t;
}

void bpe_copy_unpacked32(const BatchJobOut *job, int32_t *dst_vals, int32_t *dst_offs) {
    int32_t vpos = 0, rpos = 0;
    dst_offs[0] = 0;
    for (int32_t c = 0; c < job->num_chunks; c++) {
        const ChunkResult *cr = &job->results[c];
        for (int32_t i = 0; i < cr->num_rows; i++) {
            if (cr->status[i] != 0) continue;
            int32_t s = cr->offsets[i], l = cr->offsets[i + 1] - s;
            if (l > 0) memcpy(dst_vals + vpos, cr->values + s, (size_t)l * sizeof(int32_t));
            vpos += l;
            dst_offs[++rpos] = vpos;
        }
    }
}

void bpe_copy_unpacked64(const BatchJobOut *job, int32_t *dst_vals, int64_t *dst_offs) {
    int64_t vpos = 0, rpos = 0;
    dst_offs[0] = 0;
    for (int32_t c = 0; c < job->num_chunks; c++) {
        const ChunkResult *cr = &job->results[c];
        for (int32_t i = 0; i < cr->num_rows; i++) {
            if (cr->status[i] != 0) continue;
            int32_t s = cr->offsets[i], l = cr->offsets[i + 1] - s;
            if (l > 0) memcpy(dst_vals + vpos, cr->values + s, (size_t)l * sizeof(int32_t));
            vpos += l;
            dst_offs[++rpos] = vpos;
        }
    }
}

void bpe_get_packed_totals(const BatchJobOut *job, int64_t *tot_rows, int64_t *tot_toks, int64_t *tot_seqs) {
    int64_t r = 0, t = 0, s = 0;
    for (int32_t c = 0; c < job->num_chunks; c++) {
        r += job->results[c].packed.num_packed_rows;
        t += job->results[c].packed.total_tokens;
        s += job->results[c].packed.total_seqs;
    }
    *tot_rows = r;
    *tot_toks = t;
    *tot_seqs = s;
}

void bpe_copy_packed32(const BatchJobOut *job, int32_t *dst_vals, int32_t *dst_offs,
                       int32_t *dst_sl_vals, int32_t *dst_sl_offs) {
    int32_t vpos = 0, rpos = 0, spos = 0;
    dst_offs[0] = 0;
    dst_sl_offs[0] = 0;
    for (int32_t c = 0; c < job->num_chunks; c++) {
        const PackedBatch *pb = &job->results[c].packed;
        if (pb->total_tokens > 0) memcpy(dst_vals + vpos, pb->values, (size_t)pb->total_tokens * sizeof(int32_t));
        if (pb->total_seqs > 0) memcpy(dst_sl_vals + spos, pb->seq_len_values, (size_t)pb->total_seqs * sizeof(int32_t));
        for (int32_t i = 1; i <= pb->num_packed_rows; i++) {
            dst_offs[rpos + i] = vpos + pb->offsets[i];
            dst_sl_offs[rpos + i] = spos + pb->seq_len_offsets[i];
        }
        vpos += pb->total_tokens;
        spos += pb->total_seqs;
        rpos += pb->num_packed_rows;
    }
}

void bpe_copy_packed64(const BatchJobOut *job, int32_t *dst_vals, int64_t *dst_offs,
                       int32_t *dst_sl_vals, int64_t *dst_sl_offs) {
    int64_t vpos = 0, rpos = 0, spos = 0;
    dst_offs[0] = 0;
    dst_sl_offs[0] = 0;
    for (int32_t c = 0; c < job->num_chunks; c++) {
        const PackedBatch *pb = &job->results[c].packed;
        if (pb->total_tokens > 0) memcpy(dst_vals + vpos, pb->values, (size_t)pb->total_tokens * sizeof(int32_t));
        if (pb->total_seqs > 0) memcpy(dst_sl_vals + spos, pb->seq_len_values, (size_t)pb->total_seqs * sizeof(int32_t));
        for (int32_t i = 1; i <= pb->num_packed_rows; i++) {
            dst_offs[rpos + i] = vpos + pb->offsets[i];
            dst_sl_offs[rpos + i] = spos + pb->seq_len_offsets[i];
        }
        vpos += pb->total_tokens;
        spos += pb->total_seqs;
        rpos += pb->num_packed_rows;
    }
}

/* Standalone multithreaded BFD pack over flat filtered rows (used when input had empty/null rows). */
typedef struct {
    const int32_t *in_vals;
    const int64_t *in_offs64;
    const int32_t *in_offs32;
    int32_t total_rows;
    int32_t batch_rows;
    int32_t num_batches;
    int32_t seq_length;
    int split_overflow;
    volatile int32_t next_batch;
    PackedBatch *batches;
} PackJobCtx;

static void *pack_worker_main(void *arg) {
    PackJobCtx *ctx = (PackJobCtx *)arg;
    for (;;) {
        int32_t bid = __sync_fetch_and_add(&ctx->next_batch, 1);
        if (bid >= ctx->num_batches) break;
        int32_t r0 = bid * ctx->batch_rows;
        int32_t r1 = r0 + ctx->batch_rows;
        if (r1 > ctx->total_rows) r1 = ctx->total_rows;
        int32_t nr = r1 - r0;
        int64_t base_v = ctx->in_offs64 ? ctx->in_offs64[r0] : (int64_t)ctx->in_offs32[r0];
        int32_t *rel_offs = (int32_t *)malloc((size_t)(nr + 1) * sizeof(int32_t));
        for (int32_t i = 0; i <= nr; i++) {
            int64_t ov = ctx->in_offs64 ? ctx->in_offs64[r0 + i] : (int64_t)ctx->in_offs32[r0 + i];
            rel_offs[i] = (int32_t)(ov - base_v);
        }
        pack_bfd_one_batch(ctx->in_vals + base_v, rel_offs, nr, ctx->seq_length, ctx->split_overflow, &ctx->batches[bid]);
        free(rel_offs);
    }
    return NULL;
}

BatchJobOut *bpe_pack_filtered_mt(
    const int32_t *in_vals, const int64_t *in_offs64, const int32_t *in_offs32,
    int32_t total_rows, int32_t batch_rows, int num_threads, int32_t seq_length, int split_overflow
) {
    int32_t num_batches = (total_rows + batch_rows - 1) / batch_rows;
    if (num_threads < 1) num_threads = 1;
    if (num_threads > num_batches && num_batches > 0) num_threads = num_batches;

    PackedBatch *batches = (PackedBatch *)calloc((size_t)(num_batches > 0 ? num_batches : 1), sizeof(PackedBatch));
    PackJobCtx ctx = {
        in_vals, in_offs64, in_offs32, total_rows, batch_rows, num_batches, seq_length, split_overflow, 0, batches
    };
    if (num_threads == 1 || num_batches <= 1) {
        pack_worker_main(&ctx);
    } else {
        pthread_t *threads = (pthread_t *)malloc((size_t)num_threads * sizeof(pthread_t));
        for (int t = 0; t < num_threads; t++) pthread_create(&threads[t], NULL, pack_worker_main, &ctx);
        for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);
        free(threads);
    }

    BatchJobOut *out = (BatchJobOut *)malloc(sizeof(BatchJobOut));
    out->num_chunks = num_batches;
    out->chunk_rows = batch_rows;
    out->results = (ChunkResult *)calloc((size_t)(num_batches > 0 ? num_batches : 1), sizeof(ChunkResult));
    for (int32_t b = 0; b < num_batches; b++) {
        out->results[b].packed = batches[b];
        out->results[b].is_packed = 1;
    }
    free(batches);
    return out;
}

/* ---------------- Parallel Snappy Parquet String-Column Decoder ---------------- */

typedef struct {
    uint8_t *data;
    int32_t *offs32;
    int64_t *offs64;
    uint8_t *validity;
    int64_t num_rows;
    int64_t total_bytes;
    int64_t null_count;
} ParquetPageChunk;

typedef struct {
    ParquetPageChunk *chunks;
    int32_t num_chunks;
    int32_t use_64bit_offs;
} ParquetStringCol;

static inline uint16_t read_le16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline uint32_t read_le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static int read_varint64(const uint8_t **pp, const uint8_t *end, uint64_t *out) {
    const uint8_t *p = *pp;
    uint64_t val = 0;
    unsigned shift = 0;
    while (p < end && shift < 64) {
        uint8_t b = *p++;
        val |= (uint64_t)(b & 0x7Fu) << shift;
        if (!(b & 0x80u)) {
            *pp = p;
            *out = val;
            return 1;
        }
        shift += 7;
    }
    return 0;
}

static inline int64_t zigzag_decode(uint64_t n) {
    return (int64_t)((n >> 1) ^ -(int64_t)(n & 1u));
}

static int snappy_uncompress(const uint8_t *src, size_t slen, uint8_t *dst, size_t dlen) {
    const uint8_t *ip = src;
    const uint8_t *iend = src + slen;
    uint64_t ulen = 0;
    if (!read_varint64(&ip, iend, &ulen) || ulen != dlen) return -1;

    uint8_t *op = dst;
    uint8_t *oend = dst + dlen;
    while (ip < iend) {
        uint8_t tag = *ip++;
        uint32_t type = tag & 3u;
        if (type == 0) {
            uint32_t len = (uint32_t)(tag >> 2) + 1u;
            if (len > 60u) {
                uint32_t extra = len - 60u;
                if (extra > 4u || (size_t)(iend - ip) < extra) return -1;
                uint32_t v = 0;
                for (uint32_t i = 0; i < extra; i++) v |= (uint32_t)ip[i] << (8u * i);
                ip += extra;
                len = v + 1u;
            }
            if ((size_t)(iend - ip) < len || (size_t)(oend - op) < len) return -1;
            memcpy(op, ip, len);
            ip += len;
            op += len;
        } else {
            uint32_t len, off;
            if (type == 1) {
                if (ip >= iend) return -1;
                len = ((uint32_t)(tag >> 2) & 7u) + 4u;
                off = (((uint32_t)tag & 0xE0u) << 3) | (uint32_t)(*ip++);
            } else if (type == 2) {
                if ((size_t)(iend - ip) < 2u) return -1;
                len = (uint32_t)(tag >> 2) + 1u;
                off = (uint32_t)read_le16(ip);
                ip += 2;
            } else {
                if ((size_t)(iend - ip) < 4u) return -1;
                len = (uint32_t)(tag >> 2) + 1u;
                off = read_le32(ip);
                ip += 4;
            }
            if (off == 0 || (size_t)off > (size_t)(op - dst) || (size_t)len > (size_t)(oend - op)) return -1;
            const uint8_t *ref = op - off;
            if (off >= len) {
                memcpy(op, ref, len);
                op += len;
            } else if (off >= 8) {
                while (len >= 8) {
                    memcpy(op, ref, 8);
                    op += 8;
                    ref += 8;
                    len -= 8;
                }
                while (len--) *op++ = *ref++;
            } else {
                while (len--) *op++ = *ref++;
            }
        }
    }
    return (op == oend) ? 0 : -1;
}

static int thrift_skip(const uint8_t **pp, const uint8_t *end, uint8_t ft, int depth) {
    if (depth > 16) return 0;
    uint64_t v;
    switch (ft) {
        case 1:
        case 2:
            return 1;
        case 3:
            if (*pp >= end) return 0;
            (*pp)++;
            return 1;
        case 4:
        case 5:
        case 6:
            return read_varint64(pp, end, &v);
        case 7:
            if ((size_t)(end - *pp) < 8u) return 0;
            *pp += 8;
            return 1;
        case 8:
            if (!read_varint64(pp, end, &v) || v > (uint64_t)(end - *pp)) return 0;
            *pp += v;
            return 1;
        case 9:
        case 10: {
            if (*pp >= end) return 0;
            uint8_t b = *(*pp)++;
            uint64_t sz = (uint64_t)(b >> 4);
            uint8_t et = b & 0x0Fu;
            if (sz == 15u && !read_varint64(pp, end, &sz)) return 0;
            for (uint64_t i = 0; i < sz; i++) {
                if (!thrift_skip(pp, end, et, depth + 1)) return 0;
            }
            return 1;
        }
        case 11: {
            uint64_t sz;
            if (!read_varint64(pp, end, &sz)) return 0;
            if (sz > 0) {
                if (*pp >= end) return 0;
                uint8_t kv = *(*pp)++;
                uint8_t kt = kv >> 4, vt = kv & 0x0Fu;
                for (uint64_t i = 0; i < sz; i++) {
                    if (!thrift_skip(pp, end, kt, depth + 1) || !thrift_skip(pp, end, vt, depth + 1)) return 0;
                }
            }
            return 1;
        }
        case 12: {
            for (;;) {
                if (*pp >= end) return 0;
                uint8_t b = *(*pp)++;
                if (b == 0) return 1;
                uint8_t d = b >> 4, sft = b & 0x0Fu;
                if (d == 0 && !read_varint64(pp, end, &v)) return 0;
                if (!thrift_skip(pp, end, sft, depth + 1)) return 0;
            }
        }
        default:
            return 0;
    }
}

typedef struct {
    int32_t page_type;
    int32_t uncomp_size;
    int32_t comp_size;
    int32_t num_values;
    int32_t encoding;
    int32_t def_encoding;
    const uint8_t *payload;
} PqPageMeta;

static int parse_pq_page_header(const uint8_t **pp, const uint8_t *end, PqPageMeta *out) {
    memset(out, 0, sizeof(*out));
    out->page_type = -1;
    out->encoding = -1;
    out->def_encoding = -1;
    int32_t fid = 0;
    for (;;) {
        if (*pp >= end) return 0;
        uint8_t b = *(*pp)++;
        if (b == 0) break;
        uint8_t d = b >> 4, ft = b & 0x0Fu;
        uint64_t v;
        if (d) fid += d;
        else {
            if (!read_varint64(pp, end, &v)) return 0;
            fid = (int32_t)zigzag_decode(v);
        }
        if (fid == 1 && ft == 5) {
            if (!read_varint64(pp, end, &v)) return 0;
            out->page_type = (int32_t)zigzag_decode(v);
        } else if (fid == 2 && ft == 5) {
            if (!read_varint64(pp, end, &v)) return 0;
            out->uncomp_size = (int32_t)zigzag_decode(v);
        } else if (fid == 3 && ft == 5) {
            if (!read_varint64(pp, end, &v)) return 0;
            out->comp_size = (int32_t)zigzag_decode(v);
        } else if ((fid == 5 || fid == 7) && ft == 12) {
            int32_t sfid = 0;
            for (;;) {
                if (*pp >= end) return 0;
                uint8_t sb = *(*pp)++;
                if (sb == 0) break;
                uint8_t sd = sb >> 4, sft = sb & 0x0Fu;
                if (sd) sfid += sd;
                else {
                    if (!read_varint64(pp, end, &v)) return 0;
                    sfid = (int32_t)zigzag_decode(v);
                }
                if (sfid == 1 && sft == 5) {
                    if (!read_varint64(pp, end, &v)) return 0;
                    out->num_values = (int32_t)zigzag_decode(v);
                } else if (sfid == 2 && sft == 5) {
                    if (!read_varint64(pp, end, &v)) return 0;
                    out->encoding = (int32_t)zigzag_decode(v);
                } else if (fid == 5 && sfid == 3 && sft == 5) {
                    if (!read_varint64(pp, end, &v)) return 0;
                    out->def_encoding = (int32_t)zigzag_decode(v);
                } else {
                    if (!thrift_skip(pp, end, sft, 1)) return 0;
                }
            }
        } else {
            if (!thrift_skip(pp, end, ft, 1)) return 0;
        }
    }
    if (out->uncomp_size < 0 || out->comp_size < 0 || out->num_values < 0) return 0;
    if ((size_t)(end - *pp) < (size_t)out->comp_size) return 0;
    out->payload = *pp;
    *pp += out->comp_size;
    return 1;
}

static int decode_rle_u32(const uint8_t *src, size_t slen, uint32_t bit_width, uint32_t *out, uint32_t count) {
    if (count == 0) return 1;
    if (bit_width == 0) {
        memset(out, 0, count * sizeof(uint32_t));
        return 1;
    }
    if (bit_width > 32u) return 0;
    const uint8_t *p = src;
    const uint8_t *end = src + slen;
    uint32_t written = 0;
    uint32_t mask = (bit_width == 32u) ? UINT32_MAX : ((1u << bit_width) - 1u);
    uint32_t byte_w = (bit_width + 7u) >> 3;
    while (written < count) {
        uint64_t hdr = 0;
        if (!read_varint64(&p, end, &hdr)) return 0;
        if ((hdr & 1u) == 0) {
            uint64_t run = hdr >> 1;
            if ((size_t)(end - p) < byte_w) return 0;
            uint32_t val = 0;
            for (uint32_t i = 0; i < byte_w; i++) val |= (uint32_t)p[i] << (8u * i);
            p += byte_w;
            uint32_t take = (run > (uint64_t)(count - written)) ? (count - written) : (uint32_t)run;
            for (uint32_t i = 0; i < take; i++) out[written++] = val;
        } else {
            uint64_t groups = hdr >> 1;
            uint64_t nbytes = groups * (uint64_t)bit_width;
            if (nbytes > (uint64_t)(end - p)) return 0;
            const uint8_t *bp = p;
            const uint8_t *bend = p + nbytes;
            p = bend;
            uint64_t nvals = groups * 8u;
            uint32_t take = (nvals > (uint64_t)(count - written)) ? (count - written) : (uint32_t)nvals;
            uint64_t acc = 0;
            uint32_t bits = 0;
            for (uint32_t i = 0; i < take; i++) {
                while (bits < bit_width) {
                    acc |= (uint64_t)(*bp++) << bits;
                    bits += 8u;
                }
                out[written++] = (uint32_t)(acc & mask);
                acc >>= bit_width;
                bits -= bit_width;
            }
        }
    }
    return 1;
}

static int decode_def_levels_1bit(const uint8_t *src, size_t slen, uint32_t count,
                                  uint8_t **valid_out, uint32_t *nulls_out) {
    *valid_out = NULL;
    *nulls_out = 0;
    if (count == 0) return 1;
    /* Fast path: a single all-ones RLE run (the standard non-null page encoding). */
    const uint8_t *p = src;
    const uint8_t *end = src + slen;
    uint64_t hdr = 0;
    if (read_varint64(&p, end, &hdr) && (hdr & 1u) == 0 && (hdr >> 1) >= (uint64_t)count && p < end && *p == 1u) {
        return 1;
    }
    uint32_t *tmp = (uint32_t *)malloc(count * sizeof(uint32_t));
    if (!decode_rle_u32(src, slen, 1u, tmp, count)) {
        free(tmp);
        return 0;
    }
    uint32_t nulls = 0;
    uint8_t *vf = (uint8_t *)malloc(count);
    for (uint32_t i = 0; i < count; i++) {
        uint8_t v = (tmp[i] != 0) ? 1u : 0u;
        vf[i] = v;
        if (!v) nulls++;
    }
    free(tmp);
    if (nulls == 0) {
        free(vf);
    } else {
        *valid_out = vf;
        *nulls_out = nulls;
    }
    return 1;
}

typedef struct {
    const PqPageMeta *pages;
    int32_t num_pages;
    int is_snappy;
    int is_nullable;
    int use_64bit_offs;
    const uint8_t **dict_ptrs;
    const uint32_t *dict_lens;
    uint32_t dict_count;
    ParquetPageChunk *chunks;
    volatile int32_t next_page;
    volatile int32_t failed;
} PqDecodeCtx;

static uint8_t *pack_validity_bitmap(const uint8_t *valid_flags, uint32_t nvals) {
    size_t vbytes = (size_t)((nvals + 7u) >> 3);
    uint8_t *vb = (uint8_t *)malloc(vbytes > 0 ? vbytes : 1);
    memset(vb, 0xFF, vbytes);
    for (uint32_t r = 0; r < nvals; r++) {
        if (!valid_flags[r]) vb[r >> 3] &= (uint8_t)~(1u << (r & 7));
    }
    return vb;
}

static void *pq_decode_worker(void *arg) {
    PqDecodeCtx *ctx = (PqDecodeCtx *)arg;
    for (;;) {
        if (ctx->failed) break;
        int32_t pid = __sync_fetch_and_add(&ctx->next_page, 1);
        if (pid >= ctx->num_pages) break;
        const PqPageMeta *pm = &ctx->pages[pid];
        ParquetPageChunk *pc = &ctx->chunks[pid];
        uint32_t nvals = (uint32_t)pm->num_values;

        uint8_t *ubuf = (uint8_t *)malloc((size_t)(pm->uncomp_size > 0 ? pm->uncomp_size : 1));
        if (!ubuf) { __sync_lock_test_and_set(&ctx->failed, 1); break; }
        if (ctx->is_snappy) {
            if (snappy_uncompress(pm->payload, (size_t)pm->comp_size, ubuf, (size_t)pm->uncomp_size) != 0) {
                free(ubuf);
                __sync_lock_test_and_set(&ctx->failed, 1);
                break;
            }
        } else {
            if (pm->comp_size != pm->uncomp_size) {
                free(ubuf);
                __sync_lock_test_and_set(&ctx->failed, 1);
                break;
            }
            if (pm->uncomp_size > 0) memcpy(ubuf, pm->payload, (size_t)pm->uncomp_size);
        }

        const uint8_t *cur = ubuf;
        const uint8_t *uend = ubuf + pm->uncomp_size;
        uint8_t *valid_flags = NULL;
        uint32_t null_count = 0;
        if (ctx->is_nullable) {
            if ((size_t)(uend - cur) < 4u) {
                free(ubuf);
                __sync_lock_test_and_set(&ctx->failed, 1);
                break;
            }
            uint32_t def_len = read_le32(cur);
            cur += 4;
            if ((size_t)(uend - cur) < def_len ||
                !decode_def_levels_1bit(cur, def_len, nvals, &valid_flags, &null_count)) {
                free(ubuf);
                __sync_lock_test_and_set(&ctx->failed, 1);
                break;
            }
            cur += def_len;
        }
        uint32_t n_valid = nvals - null_count;
        int32_t *offs32 = ctx->use_64bit_offs ? NULL : (int32_t *)malloc((size_t)(nvals + 1) * sizeof(int32_t));
        int64_t *offs64 = ctx->use_64bit_offs ? (int64_t *)malloc((size_t)(nvals + 1) * sizeof(int64_t)) : NULL;

        if (pm->encoding == 0) { /* PLAIN: compact strings in-place inside ubuf with zero second copy. */
            uint8_t *w = ubuf;
            int64_t bpos = 0;
            int ok = 1;
            for (uint32_t r = 0; r < nvals; r++) {
                if (offs32) offs32[r] = (int32_t)bpos;
                else offs64[r] = bpos;
                if (valid_flags && !valid_flags[r]) continue;
                if ((size_t)(uend - cur) < 4u) { ok = 0; break; }
                uint32_t slen = read_le32(cur);
                cur += 4;
                if ((size_t)(uend - cur) < slen) { ok = 0; break; }
                if (slen > 0) {
                    memmove(w, cur, slen);
                    w += slen;
                    bpos += (int64_t)slen;
                }
                cur += slen;
            }
            if (!ok || (!ctx->use_64bit_offs && bpos > 2000000000LL)) {
                free(ubuf); free(offs32); free(offs64); free(valid_flags);
                __sync_lock_test_and_set(&ctx->failed, 1);
                break;
            }
            if (offs32) offs32[nvals] = (int32_t)bpos;
            else offs64[nvals] = bpos;
            pc->data = ubuf;
            pc->offs32 = offs32;
            pc->offs64 = offs64;
            pc->validity = valid_flags ? pack_validity_bitmap(valid_flags, nvals) : NULL;
            free(valid_flags);
            pc->num_rows = (int64_t)nvals;
            pc->total_bytes = bpos;
            pc->null_count = (int64_t)null_count;
        } else if (pm->encoding == 8 || pm->encoding == 2) { /* RLE_DICTIONARY / PLAIN_DICTIONARY */
            if (n_valid == 0) {
                free(ubuf);
                if (offs32) memset(offs32, 0, (size_t)(nvals + 1) * sizeof(int32_t));
                else memset(offs64, 0, (size_t)(nvals + 1) * sizeof(int64_t));
                pc->data = (uint8_t *)malloc(1);
                pc->offs32 = offs32;
                pc->offs64 = offs64;
                pc->validity = valid_flags ? pack_validity_bitmap(valid_flags, nvals) : NULL;
                free(valid_flags);
                pc->num_rows = (int64_t)nvals;
                pc->total_bytes = 0;
                pc->null_count = (int64_t)null_count;
            } else {
                if (!ctx->dict_ptrs || cur >= uend) {
                    free(ubuf); free(offs32); free(offs64); free(valid_flags);
                    __sync_lock_test_and_set(&ctx->failed, 1);
                    break;
                }
                uint32_t bw = *cur++;
                uint32_t *dids = (uint32_t *)malloc(n_valid * sizeof(uint32_t));
                if (!decode_rle_u32(cur, (size_t)(uend - cur), bw, dids, n_valid)) {
                    free(dids); free(ubuf); free(offs32); free(offs64); free(valid_flags);
                    __sync_lock_test_and_set(&ctx->failed, 1);
                    break;
                }
                int64_t tb = 0;
                int ok = 1;
                for (uint32_t k = 0; k < n_valid; k++) {
                    if (dids[k] >= ctx->dict_count) { ok = 0; break; }
                    tb += (int64_t)ctx->dict_lens[dids[k]];
                }
                if (!ok || (!ctx->use_64bit_offs && tb > 2000000000LL)) {
                    free(dids); free(ubuf); free(offs32); free(offs64); free(valid_flags);
                    __sync_lock_test_and_set(&ctx->failed, 1);
                    break;
                }
                uint8_t *outb = (uint8_t *)malloc((size_t)(tb > 0 ? tb : 1));
                uint8_t *w = outb;
                int64_t bpos = 0;
                uint32_t vi = 0;
                for (uint32_t r = 0; r < nvals; r++) {
                    if (offs32) offs32[r] = (int32_t)bpos;
                    else offs64[r] = bpos;
                    if (valid_flags && !valid_flags[r]) continue;
                    uint32_t idx = dids[vi++];
                    uint32_t dl = ctx->dict_lens[idx];
                    if (dl > 0) {
                        memcpy(w, ctx->dict_ptrs[idx], dl);
                        w += dl;
                        bpos += (int64_t)dl;
                    }
                }
                if (offs32) offs32[nvals] = (int32_t)bpos;
                else offs64[nvals] = bpos;
                free(dids);
                free(ubuf);
                pc->data = outb;
                pc->offs32 = offs32;
                pc->offs64 = offs64;
                pc->validity = valid_flags ? pack_validity_bitmap(valid_flags, nvals) : NULL;
                free(valid_flags);
                pc->num_rows = (int64_t)nvals;
                pc->total_bytes = tb;
                pc->null_count = (int64_t)null_count;
            }
        } else {
            free(ubuf); free(offs32); free(offs64); free(valid_flags);
            __sync_lock_test_and_set(&ctx->failed, 1);
            break;
        }
    }
    return NULL;
}

ParquetStringCol *pq_read_string_col_mt(
    const char *file_path,
    int64_t start_off,
    int64_t total_comp_size,
    int64_t num_rows,
    int is_snappy,
    int is_nullable,
    int force_64bit_offs,
    int num_threads
) {
    if (start_off < 0 || total_comp_size <= 0 || num_rows <= 0) return NULL;
    int fd = open(file_path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || start_off + total_comp_size > st.st_size) {
        close(fd);
        return NULL;
    }
    const uint8_t *mapped = (const uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return NULL;

    const uint8_t *p = mapped + start_off;
    const uint8_t *end = p + total_comp_size;

    PqPageMeta dict_meta;
    memset(&dict_meta, 0, sizeof(dict_meta));
    int has_dict = 0;
    uint32_t page_cap = 128;
    int32_t num_pages = 0;
    PqPageMeta *pages = (PqPageMeta *)malloc(page_cap * sizeof(PqPageMeta));
    int64_t seen_rows = 0;
    int hdr_ok = 1;

    while (p < end) {
        PqPageMeta pm;
        if (!parse_pq_page_header(&p, end, &pm)) { hdr_ok = 0; break; }
        if (pm.page_type == 2) {
            if (has_dict || (pm.encoding != 0 && pm.encoding != 2)) { hdr_ok = 0; break; }
            dict_meta = pm;
            has_dict = 1;
        } else if (pm.page_type == 0) {
            if (pm.encoding != 0 && pm.encoding != 2 && pm.encoding != 8) { hdr_ok = 0; break; }
            if (is_nullable && pm.def_encoding != 3) { hdr_ok = 0; break; }
            if ((uint32_t)num_pages == page_cap) {
                page_cap *= 2;
                pages = (PqPageMeta *)realloc(pages, page_cap * sizeof(PqPageMeta));
            }
            pages[num_pages++] = pm;
            seen_rows += pm.num_values;
        } else {
            hdr_ok = 0;
            break;
        }
    }
    if (!hdr_ok || num_pages == 0 || seen_rows != num_rows) {
        free(pages);
        munmap((void *)mapped, (size_t)st.st_size);
        return NULL;
    }

    uint8_t *dict_buf = NULL;
    const uint8_t **dict_ptrs = NULL;
    uint32_t *dict_lens = NULL;
    uint32_t dict_count = 0;
    if (has_dict) {
        dict_count = (uint32_t)dict_meta.num_values;
        dict_buf = (uint8_t *)malloc((size_t)(dict_meta.uncomp_size > 0 ? dict_meta.uncomp_size : 1));
        int dok = 1;
        if (is_snappy) {
            if (snappy_uncompress(dict_meta.payload, (size_t)dict_meta.comp_size,
                                  dict_buf, (size_t)dict_meta.uncomp_size) != 0) dok = 0;
        } else {
            if (dict_meta.comp_size != dict_meta.uncomp_size) dok = 0;
            else if (dict_meta.uncomp_size > 0) memcpy(dict_buf, dict_meta.payload, (size_t)dict_meta.uncomp_size);
        }
        if (dok) {
            dict_ptrs = (const uint8_t **)malloc((size_t)(dict_count > 0 ? dict_count : 1) * sizeof(uint8_t *));
            dict_lens = (uint32_t *)malloc((size_t)(dict_count > 0 ? dict_count : 1) * sizeof(uint32_t));
            const uint8_t *dc = dict_buf;
            const uint8_t *dend = dict_buf + dict_meta.uncomp_size;
            for (uint32_t i = 0; i < dict_count; i++) {
                if ((size_t)(dend - dc) < 4u) { dok = 0; break; }
                uint32_t sl = read_le32(dc);
                dc += 4;
                if ((size_t)(dend - dc) < sl) { dok = 0; break; }
                dict_ptrs[i] = dc;
                dict_lens[i] = sl;
                dc += sl;
            }
        }
        if (!dok) {
            free(dict_buf); free(dict_ptrs); free(dict_lens); free(pages);
            munmap((void *)mapped, (size_t)st.st_size);
            return NULL;
        }
    }

    ParquetPageChunk *chunks = (ParquetPageChunk *)calloc((size_t)num_pages, sizeof(ParquetPageChunk));
    PqDecodeCtx dctx = {
        pages, num_pages, is_snappy, is_nullable, force_64bit_offs,
        dict_ptrs, dict_lens, dict_count, chunks, 0, 0
    };
    if (num_threads < 1) num_threads = 1;
    int nt = (num_threads > num_pages) ? num_pages : num_threads;
    if (nt <= 1) {
        pq_decode_worker(&dctx);
    } else {
        pthread_t *threads = (pthread_t *)malloc((size_t)nt * sizeof(pthread_t));
        for (int t = 0; t < nt; t++) pthread_create(&threads[t], NULL, pq_decode_worker, &dctx);
        for (int t = 0; t < nt; t++) pthread_join(threads[t], NULL);
        free(threads);
    }

    free(dict_buf); free(dict_ptrs); free(dict_lens); free(pages);
    munmap((void *)mapped, (size_t)st.st_size);

    if (dctx.failed) {
        for (int32_t i = 0; i < num_pages; i++) {
            free(chunks[i].data); free(chunks[i].offs32); free(chunks[i].offs64); free(chunks[i].validity);
        }
        free(chunks);
        return NULL;
    }

    ParquetStringCol *col = (ParquetStringCol *)malloc(sizeof(ParquetStringCol));
    col->chunks = chunks;
    col->num_chunks = num_pages;
    col->use_64bit_offs = force_64bit_offs ? 1 : 0;
    return col;
}

void pq_free_string_col(ParquetStringCol *col) {
    if (!col) return;
    for (int32_t i = 0; i < col->num_chunks; i++) {
        free(col->chunks[i].data);
        free(col->chunks[i].offs32);
        free(col->chunks[i].offs64);
        free(col->chunks[i].validity);
    }
    free(col->chunks);
    free(col);
}

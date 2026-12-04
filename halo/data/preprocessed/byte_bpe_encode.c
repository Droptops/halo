#include "byte_bpe_common.h"

#include <pthread.h>

/*
 * Unicode 16.0 pre-tokenizer lexers, exact HF Word::merge_all byte-level BPE,
 * exact LeftmostLongest handling for simple added tokens, and multithreaded bulk execution.
 */

static inline int is_ws(uint8_t c)     { return c <= 2; }
static inline int is_letter(uint8_t c) { return c >= 4 && c <= 6; }
static inline int is_P(uint8_t c)      { return c != CLS_RN && !(c >= 4 && c <= 6) && c != CLS_N; }
static inline int is_U(uint8_t c)      { return c >= 5 && c <= 7; }
static inline int is_L(uint8_t c)      { return c == CLS_LL || c == CLS_LM_LO || c == CLS_M; }
static inline int is_punct(uint8_t c)  { return c == CLS_SLASH || c == CLS_M || c == CLS_OTHER; }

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

static inline int encode_segment(const BpeEngine *e, ThreadScratch *ts,
                                 const uint8_t *s, uint32_t slen, uint32_t start_out, uint32_t stop_cap,
                                 int *hit_early_bfd_cap, int32_t **out_buf, uint32_t *out_len, uint32_t *out_cap) {
    uint32_t pos = 0;
    int32_t stack_ids[128];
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
                if (!e->truncate) *hit_early_bfd_cap = 1;
                return 1;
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
                        if (!e->truncate) *hit_early_bfd_cap = 1;
                        return 1;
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
                        if (!e->truncate) *hit_early_bfd_cap = 1;
                        return 1;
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
                if (!e->truncate) *hit_early_bfd_cap = 1;
                return 1;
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
            if (!e->truncate) *hit_early_bfd_cap = 1;
            return 1;
        }
    }
    return 0;
}

static inline void finalize_doc_tokens(const BpeEngine *e, uint32_t start_out, uint32_t stop_cap,
                                       uint32_t early_stop_len, int hit_early_bfd_cap,
                                       int32_t **out_buf, uint32_t *out_len, uint32_t *out_cap) {
    int add_eos = (e->append_eos && e->eos_id >= 0);
    uint32_t doc_toks = *out_len - start_out;
    if (e->truncate) {
        if (doc_toks > stop_cap) *out_len = start_out + stop_cap;
        if (add_eos) {
            int32_t eos = e->eos_id;
            append_tokens(out_buf, out_len, out_cap, &eos, 1);
        }
    } else if (hit_early_bfd_cap) {
        if (doc_toks > early_stop_len) *out_len = start_out + early_stop_len;
    } else {
        if (add_eos) {
            int32_t eos = e->eos_id;
            append_tokens(out_buf, out_len, out_cap, &eos, 1);
        }
    }
}

static void encode_one_doc(const BpeEngine *e, ThreadScratch *ts,
                           const uint8_t *s, uint32_t slen, uint32_t early_stop_len,
                           int32_t **out_buf, uint32_t *out_len, uint32_t *out_cap) {
    uint32_t start_out = *out_len;
    int add_eos = (e->append_eos && e->eos_id >= 0);
    uint32_t stop_cap = 0;
    if (e->truncate) {
        stop_cap = (uint32_t)(add_eos ? (e->max_length > 0 ? e->max_length - 1 : 0) : e->max_length);
    } else if (early_stop_len > 0) {
        stop_cap = early_stop_len;
    }
    int hit_early_bfd_cap = 0;
    encode_segment(e, ts, s, slen, start_out, stop_cap, &hit_early_bfd_cap, out_buf, out_len, out_cap);
    finalize_doc_tokens(e, start_out, stop_cap, early_stop_len, hit_early_bfd_cap, out_buf, out_len, out_cap);
}

/* Exact LeftmostLongest split for simple added tokens (lstrip=rstrip=single_word=normalized=0). */
static void encode_doc_with_simple_added(const BpeEngine *e, ThreadScratch *ts,
                                         const uint8_t *s, uint32_t slen, uint32_t early_stop_len,
                                         int32_t **out_buf, uint32_t *out_len, uint32_t *out_cap) {
    uint32_t start_out = *out_len;
    int add_eos = (e->append_eos && e->eos_id >= 0);
    uint32_t stop_cap = 0;
    if (e->truncate) {
        stop_cap = (uint32_t)(add_eos ? (e->max_length > 0 ? e->max_length - 1 : 0) : e->max_length);
    } else if (early_stop_len > 0) {
        stop_cap = early_stop_len;
    }

    int hit_early_bfd_cap = 0;
    int stopped = 0;
    uint32_t pos = 0;
    const uint8_t *af = e->added_first;
    const uint8_t *b1 = e->added_b1;
    const uint8_t *b2 = e->added_b2;

    while (pos < slen && !stopped) {
        uint32_t match_pos = slen;
        uint32_t best_len = 0;
        int32_t best_id = -1;
        for (uint32_t i = pos; i + e->min_added_len <= slen; i++) {
            uint8_t c0 = s[i];
            if (!af[c0]) continue;
            int may_len1 = (e->min_added_len == 1) && (b1[c0 >> 3] & (1u << (c0 & 7)));
            int may_len2 = (i + 1 < slen) && (b2[(((uint32_t)c0 << 8) | s[i + 1]) >> 3] &
                                              (1u << ((((uint32_t)c0 << 8) | s[i + 1]) & 7)));
            if (!may_len1 && !may_len2) continue;
            for (uint32_t k = 0; k < e->num_added; k++) {
                uint32_t al = e->added_lens[k];
                if (al <= best_len || i + al > slen) continue;
                if (memcmp(s + i, e->added_arena + e->added_offs[k], al) == 0) {
                    best_len = al;
                    best_id = e->added_ids[k];
                }
            }
            if (best_len > 0) {
                match_pos = i;
                break;
            }
        }
        if (best_len == 0) {
            stopped = encode_segment(e, ts, s + pos, slen - pos, start_out, stop_cap,
                                     &hit_early_bfd_cap, out_buf, out_len, out_cap);
            break;
        }
        if (match_pos > pos) {
            stopped = encode_segment(e, ts, s + pos, match_pos - pos, start_out, stop_cap,
                                     &hit_early_bfd_cap, out_buf, out_len, out_cap);
            if (stopped) break;
        }
        append_tokens(out_buf, out_len, out_cap, &best_id, 1);
        if (stop_cap > 0 && (*out_len - start_out) >= stop_cap) {
            if (!e->truncate) hit_early_bfd_cap = 1;
            break;
        }
        pos = match_pos + best_len;
    }

    finalize_doc_tokens(e, start_out, stop_cap, early_stop_len, hit_early_bfd_cap, out_buf, out_len, out_cap);
}

/* Single-string probe helper for runtime parity verification (covers simple added tokens too). */
int32_t bpe_encode_probe(const BpeEngine *e, const uint8_t *s, int32_t slen, int32_t *out_ids, int32_t out_cap) {
    int has_added = has_added_token(e, s, (uint32_t)slen);
    if (has_added && !e->all_added_simple) return -2;
    ThreadScratch ts;
    scratch_init(&ts);
    int32_t *buf = NULL;
    uint32_t len = 0, cap = 0;
    if (has_added) {
        encode_doc_with_simple_added(e, &ts, s, (uint32_t)slen, 0, &buf, &len, &cap);
    } else {
        encode_one_doc(e, &ts, s, (uint32_t)slen, 0, &buf, &len, &cap);
    }
    scratch_free(&ts);
    if ((int32_t)len > out_cap) {
        free(buf);
        return -1;
    }
    if (len > 0) memcpy(out_ids, buf, len * sizeof(int32_t));
    free(buf);
    return (int32_t)len;
}

/* ---------------- Zero-Copy ChunkedArray Input + Multithreaded Execution ---------------- */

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

        /* Pre-size output buffer from input UTF-8 byte count to avoid repeated reallocs and over-allocation. */
        uint64_t chunk_bytes = 0;
        int32_t est_hint = chunk_hint;
        for (int32_t i = 0; i < nr; i++) {
            const uint8_t *sp;
            uint32_t sl;
            if (fetch_row(ctx->chunks, ctx->num_in_chunks, &est_hint, r0 + i, &sp, &sl)) {
                chunk_bytes += sl;
            }
        }
        uint64_t est = chunk_bytes / 3u + (uint64_t)nr * 2u + 256u;
        if (ctx->eng->truncate && ctx->eng->max_length > 0) {
            uint64_t trunc_cap = (uint64_t)nr * (uint64_t)(ctx->eng->max_length + 1);
            if (est > trunc_cap) est = trunc_cap;
        }
        if (est > (1u << 28)) est = (1u << 28);
        uint32_t cap = (uint32_t)est;

        ChunkResult *cr = &ctx->results[cid];
        cr->num_rows = nr;
        cr->offsets = (int32_t *)malloc((size_t)(nr + 1) * sizeof(int32_t));
        cr->status = (uint8_t *)calloc((size_t)nr, 1);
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
                if (ctx->eng->all_added_simple) {
                    encode_doc_with_simple_added(ctx->eng, &ts, str, slen, early_stop, &vals, &len, &cap);
                    valid++;
                    cr->offsets[i + 1] = (int32_t)len;
                    continue;
                }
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

void bpe_compact_unpacked_offsets(BatchJobOut *job) {
    for (int32_t c = 0; c < job->num_chunks; c++) {
        ChunkResult *cr = &job->results[c];
        if (cr->valid_rows == cr->num_rows || !cr->offsets) continue;
        int32_t w = 0;
        cr->offsets[0] = 0;
        for (int32_t i = 0; i < cr->num_rows; i++) {
            if (cr->status[i] == 0) {
                cr->offsets[++w] = cr->offsets[i + 1];
            }
        }
    }
}

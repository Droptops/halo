#include "byte_bpe_common.h"

#include <pthread.h>

/*
 * Unicode 16.0 pre-tokenizer lexers, exact HF Word::merge_all byte-level BPE,
 * exact LeftmostLongest handling for simple added tokens, and multithreaded bulk execution.
 * All allocations, reallocations, offsets, and thread spawns are checked with clean teardown on error.
 */

#ifdef HALO_FAULT_INJECT
static volatile int64_t g_bpe_alloc_fail_at = 0;
static volatile int64_t g_bpe_alloc_count = 0;
static volatile int64_t g_bpe_pthread_fail_at = 0;
static volatile int64_t g_bpe_pthread_count = 0;

void halo_fi_set_alloc_fail(int64_t fail_at) {
    __atomic_store_n(&g_bpe_alloc_count, 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&g_bpe_alloc_fail_at, fail_at, __ATOMIC_SEQ_CST);
}

void halo_fi_set_pthread_fail(int64_t fail_at) {
    __atomic_store_n(&g_bpe_pthread_count, 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&g_bpe_pthread_fail_at, fail_at, __ATOMIC_SEQ_CST);
}

int64_t halo_fi_get_alloc_count(void) {
    return __atomic_load_n(&g_bpe_alloc_count, __ATOMIC_SEQ_CST);
}

int64_t halo_fi_get_pthread_count(void) {
    return __atomic_load_n(&g_bpe_pthread_count, __ATOMIC_SEQ_CST);
}

int halo_fi_should_fail_alloc(void) {
    int64_t n = __atomic_add_fetch(&g_bpe_alloc_count, 1, __ATOMIC_SEQ_CST);
    int64_t target = __atomic_load_n(&g_bpe_alloc_fail_at, __ATOMIC_SEQ_CST);
    return (target > 0 && n == target);
}

int halo_fi_should_fail_pthread(void) {
    int64_t n = __atomic_add_fetch(&g_bpe_pthread_count, 1, __ATOMIC_SEQ_CST);
    int64_t target = __atomic_load_n(&g_bpe_pthread_fail_at, __ATOMIC_SEQ_CST);
    return (target > 0 && n >= target);
}

static inline int halo_pthread_create_enc(pthread_t *thread, const pthread_attr_t *attr,
                                          void *(*start_routine)(void *), void *arg) {
    if (halo_fi_should_fail_pthread()) return EAGAIN;
    return pthread_create(thread, attr, start_routine, arg);
}
#else
static inline int halo_pthread_create_enc(pthread_t *thread, const pthread_attr_t *attr,
                                          void *(*start_routine)(void *), void *arg) {
    return pthread_create(thread, attr, start_routine, arg);
}
#endif

static inline int is_ws(uint8_t c)     { return c <= 2u; }
static inline int is_letter(uint8_t c) { return c >= 4u && c <= 6u; }
static inline int is_P(uint8_t c)      { return c != CLS_RN && !(c >= 4u && c <= 6u) && c != CLS_N; }
static inline int is_U(uint8_t c)      { return c >= 5u && c <= 7u; }
static inline int is_L(uint8_t c)      { return c == CLS_LL || c == CLS_LM_LO || c == CLS_M; }
static inline int is_punct(uint8_t c)  { return c == CLS_SLASH || c == CLS_M || c == CLS_OTHER; }

static inline uint8_t cp_class(uint32_t cp, const uint8_t *st1, const uint8_t *st2) {
    if (cp < 0x110000u) {
        return st2[((uint32_t)st1[cp >> 8] << 8) | (cp & 0xFFu)];
    }
    return CLS_OTHER;
}

static inline uint8_t next_char_cls(const uint8_t *s, uint32_t pos, uint32_t len,
                                    const uint8_t *ascii_cls, const uint8_t *st1, const uint8_t *st2,
                                    uint32_t *next_pos) {
    uint8_t b0 = s[pos];
    if (b0 < 0x80u) {
        *next_pos = pos + 1u;
        return ascii_cls[b0];
    }
    uint32_t cp = decode_utf8(s, pos, len, next_pos);
    return cp_class(cp, st1, st2);
}

static inline uint32_t match_contraction(const uint8_t *s, uint32_t pos, uint32_t len) {
    if (len - pos < 2u || s[pos] != '\'') return 0u;
    uint8_t c1 = (uint8_t)(s[pos + 1u] | 0x20u);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2u;
    if (len - pos >= 3u) {
        uint8_t c2 = (uint8_t)(s[pos + 2u] | 0x20u);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3u;
    }
    return 0u;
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
                if (b < 0x80u) break;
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
    if (b0 == ' ' && len - pos >= 2u) {
        uint8_t b1 = s[pos + 1u];
        if (b1 >= 'a' && b1 <= 'z') {
            uint32_t i = pos + 2u;
            while (i < len && s[i] >= 'a' && s[i] <= 'z') i++;
            if (i == len || s[i] < 0x80u) {
                if (is_o200k) i += match_contraction(s, i, len);
                return i;
            }
        } else if (b1 >= 'A' && b1 <= 'Z') {
            uint32_t i = pos + 2u;
            while (i < len && s[i] >= 'A' && s[i] <= 'Z') i++;
            while (i < len && s[i] >= 'a' && s[i] <= 'z') i++;
            if (i == len || s[i] < 0x80u) {
                if (is_o200k) i += match_contraction(s, i, len);
                return i;
            }
        }
    } else if (b0 >= 'a' && b0 <= 'z') {
        uint32_t i = pos + 1u;
        while (i < len && s[i] >= 'a' && s[i] <= 'z') i++;
        if (i == len || s[i] < 0x80u) {
            if (is_o200k) i += match_contraction(s, i, len);
            return i;
        }
    } else if (b0 >= 'A' && b0 <= 'Z') {
        uint32_t i = pos + 1u;
        while (i < len && s[i] >= 'A' && s[i] <= 'Z') i++;
        while (i < len && s[i] >= 'a' && s[i] <= 'z') i++;
        if (i == len || s[i] < 0x80u) {
            if (is_o200k) i += match_contraction(s, i, len);
            return i;
        }
    } else if (!is_o200k && b0 >= '0' && b0 <= '9') {
        return pos + 1u;
    } else if ((b0 == ',' || b0 == '.' || b0 == ':' || b0 == ';' || b0 == ')' || b0 == '!' || b0 == '?') &&
               len - pos >= 2u && s[pos + 1u] == ' ') {
        return pos + 1u;
    } else if (b0 == '\n' && len - pos >= 2u && s[pos + 1u] > ' ' && s[pos + 1u] < 0x80u) {
        return pos + 1u;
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
        uint32_t last_rn = (c0 == CLS_RN) ? p1 : 0u;
        uint32_t prev_ws = pos;
        while (i < len) {
            uint32_t np;
            uint8_t ci = next_char_cls(s, i, len, ascii_cls, st1, st2, &np);
            if (!is_ws(ci)) break;
            if (ci == CLS_RN) last_rn = np;
            prev_ws = i;
            i = np;
        }
        if (last_rn > 0u) return last_rn;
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
    if (clen > 0u) return pos + clen;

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
        uint32_t last_rn = (c0 == CLS_RN) ? p1 : 0u;
        uint32_t prev_ws = pos;
        while (i < len) {
            uint32_t np;
            uint8_t ci = next_char_cls(s, i, len, ascii_cls, st1, st2, &np);
            if (!is_ws(ci)) break;
            if (ci == CLS_RN) last_rn = np;
            prev_ws = i;
            i = np;
        }
        if (last_rn > 0u) return last_rn;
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
        default:           return pos + 1u;
    }
}

static int has_added_token(const BpeEngine *e, const uint8_t *s, uint32_t len) {
    if (e->num_added == 0u || len < e->min_added_len) return 0;
    const uint8_t *b2 = e->added_b2;
    /* SIMD memchr fast path when all added tokens share <= 2 first bytes (e.g. '<' and '[' for Mistral/Qwen/o200k). */
    if (e->min_added_len >= 2u && e->num_added_fbytes <= 2u) {
        const uint8_t *end = s + len - 1;
        for (uint32_t f = 0; f < e->num_added_fbytes; f++) {
            uint8_t fb = e->added_fbytes[f];
            const uint8_t *cur = s;
            while (cur < end) {
                const uint8_t *hit = (const uint8_t *)memchr(cur, (int)fb, (size_t)(end - cur));
                if (!hit) break;
                uint32_t pair = ((uint32_t)hit[0] << 8) | (uint32_t)hit[1];
                if (b2[pair >> 3] & (1u << (pair & 7u))) {
                    uint32_t i = (uint32_t)(hit - s);
                    uint32_t rem = len - i;
                    for (uint32_t k = 0; k < e->num_added; k++) {
                        uint32_t al = e->added_lens[k];
                        if (al >= 2u && al <= rem && memcmp(hit, e->added_arena + e->added_offs[k], (size_t)al) == 0) {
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
    if (e->min_added_len == 1u) {
        for (uint32_t i = 0; i < len; i++) {
            if (b1[s[i] >> 3] & (1u << (s[i] & 7u))) return 1;
        }
    }
    if (len < 2u) return 0;
    uint32_t lim = len - 1u;
    const uint8_t *af = e->added_first;
    for (uint32_t i = 0; i < lim; i++) {
        if (!af[s[i]]) continue;
        uint32_t pair = ((uint32_t)s[i] << 8) | (uint32_t)s[i + 1u];
        if (b2[pair >> 3] & (1u << (pair & 7u))) {
            uint32_t rem = len - i;
            for (uint32_t k = 0; k < e->num_added; k++) {
                uint32_t al = e->added_lens[k];
                if (al >= 2u && al <= rem && memcmp(s + i, e->added_arena + e->added_offs[k], (size_t)al) == 0) {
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

static void scratch_free(ThreadScratch *ts) {
    free(ts->key_arena);
    free(ts->val_arena);
    free(ts->sym);
    free(ts->prev);
    free(ts->next);
    free(ts->prank);
    free(ts->pmerged);
    memset(ts, 0, sizeof(*ts));
}

static int scratch_init(ThreadScratch *ts) {
    memset(ts, 0, sizeof(*ts));
    ts->key_cap = 1u << 20;
    ts->key_arena = (uint8_t *)halo_malloc((size_t)ts->key_cap);
    ts->val_cap = 1u << 18;
    ts->val_arena = (int32_t *)halo_malloc_array((size_t)ts->val_cap, sizeof(int32_t));
    ts->cap = 256u;
    ts->sym = (int32_t *)halo_malloc_array((size_t)ts->cap, sizeof(int32_t));
    ts->prev = (int32_t *)halo_malloc_array((size_t)ts->cap, sizeof(int32_t));
    ts->next = (int32_t *)halo_malloc_array((size_t)ts->cap, sizeof(int32_t));
    ts->prank = (uint32_t *)halo_malloc_array((size_t)ts->cap, sizeof(uint32_t));
    ts->pmerged = (int32_t *)halo_malloc_array((size_t)ts->cap, sizeof(int32_t));
    if (!ts->key_arena || !ts->val_arena || !ts->sym || !ts->prev || !ts->next || !ts->prank || !ts->pmerged) {
        scratch_free(ts);
        return 0;
    }
    return 1;
}

static int scratch_ensure(ThreadScratch *ts, uint32_t n) {
    if (n <= ts->cap) return 1;
    if (n > (1u << 29)) return 0;
    uint32_t new_cap = ts->cap ? ts->cap : 256u;
    while (new_cap < n) {
        if (new_cap > (1u << 29) / 2u) {
            new_cap = n;
            break;
        }
        new_cap *= 2u;
    }
    int32_t *new_sym = (int32_t *)halo_realloc_array(ts->sym, (size_t)new_cap, sizeof(int32_t));
    if (!new_sym) return 0;
    ts->sym = new_sym;
    int32_t *new_prev = (int32_t *)halo_realloc_array(ts->prev, (size_t)new_cap, sizeof(int32_t));
    if (!new_prev) return 0;
    ts->prev = new_prev;
    int32_t *new_next = (int32_t *)halo_realloc_array(ts->next, (size_t)new_cap, sizeof(int32_t));
    if (!new_next) return 0;
    ts->next = new_next;
    uint32_t *new_prank = (uint32_t *)halo_realloc_array(ts->prank, (size_t)new_cap, sizeof(uint32_t));
    if (!new_prank) return 0;
    ts->prank = new_prank;
    int32_t *new_pmerged = (int32_t *)halo_realloc_array(ts->pmerged, (size_t)new_cap, sizeof(int32_t));
    if (!new_pmerged) return 0;
    ts->pmerged = new_pmerged;
    ts->cap = new_cap;
    return 1;
}

typedef struct { uint32_t rank; int32_t pos; int32_t merged_id; } HeapItem;

static inline int heap_less(HeapItem a, HeapItem b) {
    return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos);
}

static int heap_push(HeapItem **h, uint32_t *sz, uint32_t *cap, HeapItem item) {
    if (*sz == *cap) {
        if (*cap > UINT32_MAX / 2u) return 0;
        uint32_t new_cap = *cap ? *cap * 2u : 128u;
        HeapItem *tmp = (HeapItem *)halo_realloc_array(*h, (size_t)new_cap, sizeof(HeapItem));
        if (!tmp) return 0;
        *h = tmp;
        *cap = new_cap;
    }
    uint32_t i = (*sz)++;
    HeapItem *arr = *h;
    while (i > 0u) {
        uint32_t p = (i - 1u) >> 1;
        if (!heap_less(item, arr[p])) break;
        arr[i] = arr[p];
        i = p;
    }
    arr[i] = item;
    return 1;
}

static HeapItem heap_pop(HeapItem *arr, uint32_t *sz) {
    HeapItem top = arr[0];
    uint32_t n = --(*sz);
    HeapItem last = arr[n];
    uint32_t i = 0;
    for (;;) {
        uint32_t l = (i << 1) + 1u;
        if (l >= n) break;
        uint32_t r = l + 1u;
        uint32_t best = (r < n && heap_less(arr[r], arr[l])) ? r : l;
        if (!heap_less(arr[best], last)) break;
        arr[i] = arr[best];
        i = best;
    }
    if (n > 0u) arr[i] = last;
    return top;
}

static int bpe_merge_piece(const BpeEngine *e, ThreadScratch *ts,
                           const uint8_t *p, uint32_t len, int32_t *out_ids, uint32_t *out_n_ptr) {
    if (len == 1u) {
        out_ids[0] = e->byte_id[p[0]];
        *out_n_ptr = 1u;
        return 1;
    }
    if (len == 0u || len > (uint32_t)INT32_MAX) return 0;
    if (!scratch_ensure(ts, len)) return 0;
    int32_t *sym = ts->sym;
    int32_t *prev = ts->prev;
    int32_t *next = ts->next;

    for (uint32_t i = 0; i < len; i++) {
        sym[i] = e->byte_id[p[i]];
        prev[i] = (int32_t)i - 1;
        next[i] = (i + 1u < len) ? (int32_t)(i + 1u) : -1;
    }

    if (len <= 64u) {
        uint32_t *prank = ts->prank;
        int32_t *pmerged = ts->pmerged;
        for (uint32_t i = 0; i + 1u < len; i++) {
            uint32_t r; int32_t mid;
            if (merge_lookup(e, sym[i], sym[i + 1u], &r, &mid)) {
                prank[i] = r; pmerged[i] = mid;
            } else {
                prank[i] = UINT32_MAX;
            }
        }
        prank[len - 1u] = UINT32_MAX;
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
        for (uint32_t i = 0; i + 1u < len; i++) {
            uint32_t r; int32_t mid;
            if (merge_lookup(e, sym[i], sym[i + 1u], &r, &mid)) {
                HeapItem it = {r, (int32_t)i, mid};
                if (!heap_push(&heap, &hsz, &hcap, it)) {
                    free(heap);
                    return 0;
                }
            }
        }
        while (hsz > 0u) {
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
                    if (!heap_push(&heap, &hsz, &hcap, it)) {
                        free(heap);
                        return 0;
                    }
                }
            }
            if (k >= 0 && sym[k] >= 0) {
                uint32_t r; int32_t mid;
                if (merge_lookup(e, sym[i], sym[k], &r, &mid)) {
                    HeapItem it = {r, i, mid};
                    if (!heap_push(&heap, &hsz, &hcap, it)) {
                        free(heap);
                        return 0;
                    }
                }
            }
        }
        free(heap);
    }

    uint32_t out_n = 0;
    for (int32_t i = 0; i >= 0; i = next[i]) {
        out_ids[out_n++] = sym[i];
    }
    *out_n_ptr = out_n;
    return 1;
}

static inline int grow_token_buf(int32_t **buf, uint32_t *cap, uint32_t needed) {
    if (needed > (uint32_t)INT32_MAX) return 0;
    uint32_t new_cap = *cap ? *cap : 4096u;
    while (new_cap < needed) {
        if (new_cap > (uint32_t)INT32_MAX / 2u) {
            new_cap = needed;
            break;
        }
        new_cap *= 2u;
    }
    int32_t *tmp = (int32_t *)halo_realloc_array(*buf, (size_t)new_cap, sizeof(int32_t));
    if (!tmp) return 0;
    *buf = tmp;
    *cap = new_cap;
    return 1;
}

static inline int append_one_token(int32_t **buf, uint32_t *len, uint32_t *cap, int32_t tok) {
    if (*len >= (uint32_t)INT32_MAX) return 0;
    if (*len >= *cap) {
        if (!grow_token_buf(buf, cap, *len + 1u)) return 0;
    }
    (*buf)[(*len)++] = tok;
    return 1;
}

static inline int append_tokens(int32_t **buf, uint32_t *len, uint32_t *cap, const int32_t *src, uint32_t n) {
    if (n == 0u) return 1;
    if (n > (uint32_t)INT32_MAX - *len) return 0;
    uint32_t need = *len + n;
    if (need > *cap) {
        if (!grow_token_buf(buf, cap, need)) return 0;
    }
    memcpy(*buf + *len, src, (size_t)n * sizeof(int32_t));
    *len = need;
    return 1;
}

/* Returns 0=completed segment, 1=stopped early at stop_cap, -1=allocation/overflow error. */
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

        if (plen == 1u) {
            if (!append_one_token(out_buf, out_len, out_cap, e->byte_id[p[0]])) return -1;
            if (stop_cap > 0u && (*out_len - start_out) >= stop_cap) {
                if (!e->truncate) *hit_early_bfd_cap = 1;
                return 1;
            }
            continue;
        }
        uint64_t h;
        if (plen <= 8u) {
            uint64_t k = pack_short_key(p, plen);
            h = hash_short_key(k, plen);
            if (e->ignore_merges) {
                int32_t vid = vocab_lookup_short(e, k, plen, h);
                if (vid >= 0) {
                    if (!append_one_token(out_buf, out_len, out_cap, vid)) return -1;
                    if (stop_cap > 0u && (*out_len - start_out) >= stop_cap) {
                        if (!e->truncate) *hit_early_bfd_cap = 1;
                        return 1;
                    }
                    continue;
                }
            }
        } else {
            h = hash_bytes(p, plen);
            if (e->ignore_merges && plen <= 255u) {
                int32_t vid = vocab_lookup_long(e, p, plen, h);
                if (vid >= 0) {
                    if (!append_one_token(out_buf, out_len, out_cap, vid)) return -1;
                    if (stop_cap > 0u && (*out_len - start_out) >= stop_cap) {
                        if (!e->truncate) *hit_early_bfd_cap = 1;
                        return 1;
                    }
                    continue;
                }
            }
        }
        PCacheEntry *ce = &ts->slots[h & PCACHE_MASK];
        if (ce->hash == h && ce->key_len == plen &&
            memcmp(ts->key_arena + ce->key_off, p, (size_t)plen) == 0) {
            if (!append_tokens(out_buf, out_len, out_cap, ts->val_arena + ce->val_off, ce->val_len)) return -1;
            if (stop_cap > 0u && (*out_len - start_out) >= stop_cap) {
                if (!e->truncate) *hit_early_bfd_cap = 1;
                return 1;
            }
            continue;
        }
        int32_t *tmp = (plen <= 128u) ? stack_ids : (int32_t *)halo_malloc_array((size_t)plen, sizeof(int32_t));
        if (!tmp) return -1;
        uint32_t ntok = 0;
        if (!bpe_merge_piece(e, ts, p, plen, tmp, &ntok)) {
            if (plen > 128u) free(tmp);
            return -1;
        }
        if (!append_tokens(out_buf, out_len, out_cap, tmp, ntok)) {
            if (plen > 128u) free(tmp);
            return -1;
        }
        if (plen <= 64u && plen <= ts->key_cap - ts->key_used && ntok <= ts->val_cap - ts->val_used) {
            ce->hash = h;
            ce->key_off = ts->key_used;
            ce->key_len = plen;
            memcpy(ts->key_arena + ts->key_used, p, (size_t)plen);
            ts->key_used += plen;
            ce->val_off = ts->val_used;
            ce->val_len = ntok;
            memcpy(ts->val_arena + ts->val_used, tmp, (size_t)ntok * sizeof(int32_t));
            ts->val_used += ntok;
        }
        if (plen > 128u) free(tmp);
        if (stop_cap > 0u && (*out_len - start_out) >= stop_cap) {
            if (!e->truncate) *hit_early_bfd_cap = 1;
            return 1;
        }
    }
    return 0;
}

static inline int finalize_doc_tokens(const BpeEngine *e, uint32_t start_out, uint32_t stop_cap,
                                      uint32_t early_stop_len, int hit_early_bfd_cap,
                                      int32_t **out_buf, uint32_t *out_len, uint32_t *out_cap) {
    int add_eos = (e->append_eos && e->eos_id >= 0);
    uint32_t doc_toks = *out_len - start_out;
    if (e->truncate) {
        if (doc_toks > stop_cap) *out_len = start_out + stop_cap;
        if (add_eos) {
            if (!append_one_token(out_buf, out_len, out_cap, (int32_t)e->eos_id)) return 0;
        }
    } else if (hit_early_bfd_cap) {
        if (doc_toks > early_stop_len) *out_len = start_out + early_stop_len;
    } else {
        if (add_eos) {
            if (!append_one_token(out_buf, out_len, out_cap, (int32_t)e->eos_id)) return 0;
        }
    }
    return 1;
}

static int encode_one_doc(const BpeEngine *e, ThreadScratch *ts,
                          const uint8_t *s, uint32_t slen, uint32_t early_stop_len,
                          int32_t **out_buf, uint32_t *out_len, uint32_t *out_cap) {
    uint32_t start_out = *out_len;
    int add_eos = (e->append_eos && e->eos_id >= 0);
    uint32_t stop_cap = 0;
    if (e->truncate) {
        stop_cap = (uint32_t)(add_eos ? (e->max_length > 0 ? e->max_length - 1 : 0) : (e->max_length > 0 ? e->max_length : 0));
    } else if (early_stop_len > 0u) {
        stop_cap = early_stop_len;
    }
    int hit_early_bfd_cap = 0;
    if (!(e->truncate && stop_cap == 0u)) {
        int rc = encode_segment(e, ts, s, slen, start_out, stop_cap, &hit_early_bfd_cap, out_buf, out_len, out_cap);
        if (rc < 0) return 0;
    }
    return finalize_doc_tokens(e, start_out, stop_cap, early_stop_len, hit_early_bfd_cap, out_buf, out_len, out_cap);
}

/* Exact LeftmostLongest split for simple added tokens (lstrip=rstrip=single_word=normalized=0). */
static int encode_doc_with_simple_added(const BpeEngine *e, ThreadScratch *ts,
                                        const uint8_t *s, uint32_t slen, uint32_t early_stop_len,
                                        int32_t **out_buf, uint32_t *out_len, uint32_t *out_cap) {
    uint32_t start_out = *out_len;
    int add_eos = (e->append_eos && e->eos_id >= 0);
    uint32_t stop_cap = 0;
    if (e->truncate) {
        stop_cap = (uint32_t)(add_eos ? (e->max_length > 0 ? e->max_length - 1 : 0) : (e->max_length > 0 ? e->max_length : 0));
    } else if (early_stop_len > 0u) {
        stop_cap = early_stop_len;
    }

    int hit_early_bfd_cap = 0;
    int stopped = 0;
    uint32_t pos = 0;
    const uint8_t *af = e->added_first;
    const uint8_t *b1 = e->added_b1;
    const uint8_t *b2 = e->added_b2;

    if (!(e->truncate && stop_cap == 0u)) {
        while (pos < slen && !stopped) {
            uint32_t match_pos = slen;
            uint32_t best_len = 0;
            int32_t best_id = -1;
            if (e->num_added > 0u && slen >= e->min_added_len) {
                uint32_t lim = slen - e->min_added_len;
                for (uint32_t i = pos; i <= lim; i++) {
                    uint8_t c0 = s[i];
                    if (!af[c0]) continue;
                    int may_len1 = (e->min_added_len == 1u) && (b1[c0 >> 3] & (1u << (c0 & 7u)));
                    int may_len2 = (slen - i >= 2u) && (b2[(((uint32_t)c0 << 8) | (uint32_t)s[i + 1u]) >> 3] &
                                                        (1u << ((((uint32_t)c0 << 8) | (uint32_t)s[i + 1u]) & 7u)));
                    if (!may_len1 && !may_len2) continue;
                    uint32_t rem = slen - i;
                    for (uint32_t k = 0; k < e->num_added; k++) {
                        uint32_t al = e->added_lens[k];
                        if (al <= best_len || al > rem) continue;
                        if (memcmp(s + i, e->added_arena + e->added_offs[k], (size_t)al) == 0) {
                            best_len = al;
                            best_id = e->added_ids[k];
                        }
                    }
                    if (best_len > 0u) {
                        match_pos = i;
                        break;
                    }
                }
            }
            if (best_len == 0u) {
                int rc = encode_segment(e, ts, s + pos, slen - pos, start_out, stop_cap,
                                        &hit_early_bfd_cap, out_buf, out_len, out_cap);
                if (rc < 0) return 0;
                break;
            }
            if (match_pos > pos) {
                int rc = encode_segment(e, ts, s + pos, match_pos - pos, start_out, stop_cap,
                                        &hit_early_bfd_cap, out_buf, out_len, out_cap);
                if (rc < 0) return 0;
                if (rc > 0) break;
            }
            if (!append_one_token(out_buf, out_len, out_cap, best_id)) return 0;
            if (stop_cap > 0u && (*out_len - start_out) >= stop_cap) {
                if (!e->truncate) hit_early_bfd_cap = 1;
                break;
            }
            pos = match_pos + best_len;
        }
    }

    return finalize_doc_tokens(e, start_out, stop_cap, early_stop_len, hit_early_bfd_cap, out_buf, out_len, out_cap);
}

/* Single-string probe helper for runtime parity verification (covers simple added tokens too). */
int32_t bpe_encode_probe(const BpeEngine *e, const uint8_t *s, int32_t slen, int32_t *out_ids, int32_t out_cap) {
    if (!e || slen < 0 || (slen > 0 && !s) || out_cap < 0 || (out_cap > 0 && !out_ids)) return -1;
    int has_added = has_added_token(e, s, (uint32_t)slen);
    if (has_added && !e->all_added_simple) return -2;
    ThreadScratch ts;
    if (!scratch_init(&ts)) return -1;
    int32_t *buf = NULL;
    uint32_t len = 0, cap = 0;
    int ok = has_added
        ? encode_doc_with_simple_added(e, &ts, s, (uint32_t)slen, 0u, &buf, &len, &cap)
        : encode_one_doc(e, &ts, s, (uint32_t)slen, 0u, &buf, &len, &cap);
    scratch_free(&ts);
    if (!ok || len > (uint32_t)out_cap) {
        free(buf);
        return -1;
    }
    if (len > 0u) memcpy(out_ids, buf, (size_t)len * sizeof(int32_t));
    free(buf);
    return (int32_t)len;
}

/* ---------------- Zero-Copy ChunkedArray Input + Multithreaded Execution ---------------- */

/* Returns 1=valid non-empty string, 0=null/empty string, -1=invalid chunk/overflow (>4GiB single string). */
static inline int fetch_row(const TextChunkDesc *chunks, int32_t num_chunks, int32_t *hint,
                            int64_t row_idx, const uint8_t **ptr_out, uint32_t *len_out) {
    if (num_chunks <= 0) return -1;
    int32_t c = *hint;
    if (c < 0 || c >= num_chunks || row_idx < chunks[c].row_start || row_idx >= chunks[c].row_end) {
        int32_t lo = 0, hi = num_chunks - 1;
        int found = 0;
        while (lo <= hi) {
            int32_t mid = lo + ((hi - lo) >> 1);
            if (row_idx < chunks[mid].row_start) hi = mid - 1;
            else if (row_idx >= chunks[mid].row_end) lo = mid + 1;
            else { c = mid; found = 1; break; }
        }
        if (!found) return -1;
        *hint = c;
    }
    const TextChunkDesc *d = &chunks[c];
    int64_t gidx = d->array_offset + (row_idx - d->row_start);
    if (gidx < 0) return -1;
    if (d->validity && !(d->validity[gidx >> 3] & (1u << (gidx & 7)))) return 0;
    if (!d->offs64 && !d->offs32) return -1;
    int64_t s0 = d->offs64 ? d->offs64[gidx] : (int64_t)d->offs32[gidx];
    int64_t s1 = d->offs64 ? d->offs64[gidx + 1] : (int64_t)d->offs32[gidx + 1];
    if (s1 < s0) return -1;
    if (s1 == s0) return 0;
    if (s1 - s0 > (int64_t)INT32_MAX || !d->data) return -1;
    *ptr_out = d->data + s0;
    *len_out = (uint32_t)(s1 - s0);
    return 1;
}

/* Fast check whether any row across all input chunks is null or empty (""). Returns -1 on invalid descriptor. */
int32_t bpe_has_empty_or_null(const TextChunkDesc *chunks, int32_t num_chunks) {
    if (num_chunks < 0 || (num_chunks > 0 && !chunks)) return -1;
    for (int32_t c = 0; c < num_chunks; c++) {
        const TextChunkDesc *d = &chunks[c];
        int64_t n = d->row_end - d->row_start;
        if (n < 0) return -1;
        if (n > 0 && !d->offs64 && !d->offs32) return -1;
        for (int64_t i = 0; i < n; i++) {
            int64_t gidx = d->array_offset + i;
            if (gidx < 0) return -1;
            if (d->validity && !(d->validity[gidx >> 3] & (1u << (gidx & 7)))) return 1;
            int64_t s0 = d->offs64 ? d->offs64[gidx] : (int64_t)d->offs32[gidx];
            int64_t s1 = d->offs64 ? d->offs64[gidx + 1] : (int64_t)d->offs32[gidx + 1];
            if (s1 < s0) return -1;
            if (s1 == s0) return 1;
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
    volatile int32_t failed;
    ChunkResult *results;
} JobCtx;

static void free_chunk_result(ChunkResult *cr) {
    if (!cr) return;
    free(cr->values);
    free(cr->offsets);
    free(cr->status);
    if (cr->is_packed) {
        free(cr->packed.values);
        free(cr->packed.offsets);
        free(cr->packed.seq_len_values);
        free(cr->packed.seq_len_offsets);
    }
    memset(cr, 0, sizeof(*cr));
}

static void *worker_main(void *arg) {
    JobCtx *ctx = (JobCtx *)arg;
    ThreadScratch ts;
    if (!scratch_init(&ts)) {
        __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
        return NULL;
    }
    int32_t chunk_hint = 0;
    uint32_t early_stop = (ctx->fuse_pack && !ctx->pack_split) ? (uint32_t)ctx->pack_seq_len : 0u;

    for (;;) {
        if (__atomic_load_n(&ctx->failed, __ATOMIC_ACQUIRE)) break;
        int32_t cid = __atomic_fetch_add(&ctx->next_chunk, 1, __ATOMIC_RELAXED);
        if (cid >= ctx->num_chunks) break;
        int64_t r0 = (int64_t)cid * (int64_t)ctx->chunk_rows;
        int64_t r1 = r0 + (int64_t)ctx->chunk_rows;
        if (r1 > ctx->total_rows) r1 = ctx->total_rows;
        int32_t nr = (int32_t)(r1 - r0);

        /* Pre-size output buffer from input UTF-8 byte count to avoid repeated reallocs and over-allocation. */
        uint64_t chunk_bytes = 0;
        int32_t est_hint = chunk_hint;
        int est_err = 0;
        for (int32_t i = 0; i < nr; i++) {
            const uint8_t *sp;
            uint32_t sl;
            int fr = fetch_row(ctx->chunks, ctx->num_in_chunks, &est_hint, r0 + i, &sp, &sl);
            if (fr < 0) { est_err = 1; break; }
            if (fr > 0) chunk_bytes += (uint64_t)sl;
        }
        if (est_err) {
            __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
            break;
        }
        uint64_t est = chunk_bytes / 3u + (uint64_t)nr * 2u + 256u;
        if (ctx->eng->truncate && ctx->eng->max_length > 0) {
            uint64_t trunc_cap = (uint64_t)nr * (uint64_t)((int64_t)ctx->eng->max_length + 1);
            if (est > trunc_cap) est = trunc_cap;
        }
        if (est > (1u << 28)) est = (1u << 28);
        uint32_t cap = (est > 0u) ? (uint32_t)est : 16u;

        ChunkResult *cr = &ctx->results[cid];
        int32_t *offsets = (int32_t *)halo_malloc_array((size_t)nr + 1u, sizeof(int32_t));
        uint8_t *status = (uint8_t *)halo_calloc_array(nr > 0 ? (size_t)nr : 1u, 1u);
        int32_t *vals = (int32_t *)halo_malloc_array((size_t)cap, sizeof(int32_t));
        if (!offsets || !status || !vals) {
            free(offsets); free(status); free(vals);
            __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
            break;
        }

        uint32_t len = 0;
        offsets[0] = 0;
        int32_t valid = 0, fbs = 0;
        int row_ok = 1;

        for (int32_t i = 0; i < nr; i++) {
            const uint8_t *str;
            uint32_t slen;
            int fr = fetch_row(ctx->chunks, ctx->num_in_chunks, &chunk_hint, r0 + i, &str, &slen);
            if (fr < 0) { row_ok = 0; break; }
            if (fr == 0) {
                status[i] = 1u;
                offsets[i + 1] = (int32_t)len;
                continue;
            }
            if (has_added_token(ctx->eng, str, slen)) {
                if (ctx->eng->all_added_simple) {
                    if (!encode_doc_with_simple_added(ctx->eng, &ts, str, slen, early_stop, &vals, &len, &cap)) {
                        row_ok = 0;
                        break;
                    }
                    valid++;
                    offsets[i + 1] = (int32_t)len;
                    continue;
                }
                status[i] = 2u;
                fbs++;
                valid++;
                offsets[i + 1] = (int32_t)len;
                continue;
            }
            if (!encode_one_doc(ctx->eng, &ts, str, slen, early_stop, &vals, &len, &cap)) {
                row_ok = 0;
                break;
            }
            valid++;
            offsets[i + 1] = (int32_t)len;
        }
        if (!row_ok) {
            free(vals); free(offsets); free(status);
            __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
            break;
        }

        if (ctx->fuse_pack && fbs == 0) {
            PackedBatch pb;
            if (!pack_bfd_one_batch(vals, offsets, nr, ctx->pack_seq_len, ctx->pack_split, &pb)) {
                free(vals); free(offsets); free(status);
                __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
                break;
            }
            free(vals);
            free(offsets);
            cr->num_rows = nr;
            cr->status = status;
            cr->values = NULL;
            cr->offsets = NULL;
            cr->total_tokens = 0;
            cr->valid_rows = valid;
            cr->fallback_rows = 0;
            cr->packed = pb;
            cr->is_packed = 1;
        } else {
            cr->num_rows = nr;
            cr->status = status;
            cr->values = vals;
            cr->offsets = offsets;
            cr->total_tokens = (int32_t)len;
            cr->valid_rows = valid;
            cr->fallback_rows = fbs;
            cr->is_packed = 0;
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
    if (!eng || total_rows < 0 || chunk_rows <= 0) return NULL;
    if (total_rows > 0 && (!chunks || num_in_chunks <= 0)) return NULL;
    if (fuse_pack && (pack_seq_len <= 0 || pack_seq_len > (1 << 29))) return NULL;
    int64_t nc64 = (total_rows == 0) ? 0 : ((total_rows + (int64_t)chunk_rows - 1) / (int64_t)chunk_rows);
    if (nc64 > INT32_MAX) return NULL;
    int32_t num_chunks = (int32_t)nc64;
    if (num_threads < 1) num_threads = 1;
    if (num_chunks > 0 && num_threads > num_chunks) num_threads = num_chunks;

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
    ctx.results = (ChunkResult *)halo_calloc_array(num_chunks > 0 ? (size_t)num_chunks : 1u, sizeof(ChunkResult));
    if (!ctx.results) return NULL;

    if (num_chunks > 0) {
        if (num_threads == 1 || num_chunks == 1) {
            worker_main(&ctx);
        } else {
            pthread_t *threads = (pthread_t *)halo_malloc_array((size_t)num_threads, sizeof(pthread_t));
            if (!threads) {
                worker_main(&ctx);
            } else {
                int created = 0;
                for (int t = 0; t < num_threads; t++) {
                    if (halo_pthread_create_enc(&threads[created], NULL, worker_main, &ctx) == 0) {
                        created++;
                    } else {
                        break;
                    }
                }
                if (created < num_threads) {
                    worker_main(&ctx);
                }
                for (int t = 0; t < created; t++) {
                    pthread_join(threads[t], NULL);
                }
                free(threads);
            }
        }
    }

    if (__atomic_load_n(&ctx.failed, __ATOMIC_ACQUIRE)) {
        for (int32_t i = 0; i < num_chunks; i++) free_chunk_result(&ctx.results[i]);
        free(ctx.results);
        return NULL;
    }

    BatchJobOut *out = (BatchJobOut *)halo_malloc(sizeof(BatchJobOut));
    if (!out) {
        for (int32_t i = 0; i < num_chunks; i++) free_chunk_result(&ctx.results[i]);
        free(ctx.results);
        return NULL;
    }
    out->results = ctx.results;
    out->num_chunks = num_chunks;
    out->chunk_rows = chunk_rows;
    out->status = 0;
    return out;
}

void bpe_free_job(BatchJobOut *job) {
    if (!job) return;
    for (int32_t i = 0; i < job->num_chunks; i++) {
        free_chunk_result(&job->results[i]);
    }
    free(job->results);
    free(job);
}

int32_t bpe_get_chunk_fallbacks(const BatchJobOut *job, int32_t cid, int32_t *out_local_indices) {
    if (!job || cid < 0 || cid >= job->num_chunks || !out_local_indices) return -1;
    const ChunkResult *cr = &job->results[cid];
    if (cr->fallback_rows == 0) return 0;
    int32_t cnt = 0;
    for (int32_t i = 0; i < cr->num_rows; i++) {
        if (cr->status[i] == 2u) out_local_indices[cnt++] = i;
    }
    return cnt;
}

int32_t bpe_fill_chunk_fallbacks(BatchJobOut *job, int32_t cid,
                                 const int32_t *fb_local_idx, const int32_t *fb_vals, const int32_t *fb_offs,
                                 int32_t n_fb, int do_pack, int32_t seq_length, int split_overflow) {
    if (!job || cid < 0 || cid >= job->num_chunks || n_fb < 0) return -1;
    if (n_fb > 0 && (!fb_local_idx || !fb_offs)) { job->status = -1; return -1; }
    ChunkResult *cr = &job->results[cid];
    if (!cr->offsets || !cr->status) { job->status = -1; return -1; }
    int32_t nr = cr->num_rows;
    int32_t extra = (n_fb > 0) ? fb_offs[n_fb] : 0;
    if (extra < 0 || (extra > 0 && !fb_vals)) { job->status = -1; return -1; }
    int64_t total_need = (int64_t)cr->total_tokens + (int64_t)extra + 1;
    if (total_need > INT32_MAX || nr == INT32_MAX) { job->status = -1; return -1; }

    int32_t *merged_vals = (int32_t *)halo_malloc_array((size_t)total_need, sizeof(int32_t));
    int32_t *merged_offs = (int32_t *)halo_malloc_array((size_t)nr + 1u, sizeof(int32_t));
    if (!merged_vals || !merged_offs) {
        free(merged_vals);
        free(merged_offs);
        job->status = -1;
        return -1;
    }

    int32_t pos = 0, fi = 0;
    merged_offs[0] = 0;
    for (int32_t i = 0; i < nr; i++) {
        if (cr->status[i] == 2u && fi < n_fb && fb_local_idx[fi] == i) {
            int32_t s = fb_offs[fi], l = fb_offs[fi + 1] - s;
            if (l < 0 || (int64_t)pos + (int64_t)l >= total_need) {
                free(merged_vals); free(merged_offs);
                job->status = -1;
                return -1;
            }
            if (l > 0) memcpy(merged_vals + pos, fb_vals + s, (size_t)l * sizeof(int32_t));
            pos += l;
            fi++;
        } else if (cr->status[i] == 0u) {
            int32_t s = cr->offsets[i], l = cr->offsets[i + 1] - s;
            if (l < 0 || (int64_t)pos + (int64_t)l >= total_need) {
                free(merged_vals); free(merged_offs);
                job->status = -1;
                return -1;
            }
            if (l > 0) memcpy(merged_vals + pos, cr->values + s, (size_t)l * sizeof(int32_t));
            pos += l;
        }
        merged_offs[i + 1] = pos;
    }

    if (do_pack) {
        PackedBatch pb;
        if (!pack_bfd_one_batch(merged_vals, merged_offs, nr, seq_length, split_overflow, &pb)) {
            free(merged_vals);
            free(merged_offs);
            job->status = -1;
            return -1;
        }
        for (int32_t i = 0; i < nr; i++) {
            if (cr->status[i] == 2u) cr->status[i] = 0u;
        }
        cr->fallback_rows = 0;
        free(cr->values); free(cr->offsets);
        cr->values = NULL; cr->offsets = NULL; cr->total_tokens = 0;
        cr->packed = pb;
        cr->is_packed = 1;
        free(merged_vals); free(merged_offs);
    } else {
        for (int32_t i = 0; i < nr; i++) {
            if (cr->status[i] == 2u) cr->status[i] = 0u;
        }
        cr->fallback_rows = 0;
        free(cr->values); free(cr->offsets);
        cr->values = merged_vals;
        cr->offsets = merged_offs;
        cr->total_tokens = pos;
    }
    return 0;
}

void bpe_compact_unpacked_offsets(BatchJobOut *job) {
    if (!job) return;
    for (int32_t c = 0; c < job->num_chunks; c++) {
        ChunkResult *cr = &job->results[c];
        if (cr->valid_rows == cr->num_rows || !cr->offsets) continue;
        int32_t w = 0;
        cr->offsets[0] = 0;
        for (int32_t i = 0; i < cr->num_rows; i++) {
            if (cr->status[i] == 0u) {
                cr->offsets[++w] = cr->offsets[i + 1];
            }
        }
    }
}

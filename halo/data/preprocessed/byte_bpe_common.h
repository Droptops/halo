#ifndef HALO_BYTE_BPE_COMMON_H
#define HALO_BYTE_BPE_COMMON_H

#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * Shared internal types, checked arithmetic/allocation primitives, and inline hash/lookup helpers
 * for Halo's modular C99 byte-level BPE encoder, exact TRL BFD packer, and parallel Snappy Parquet decoder.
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

static inline int checked_add_size(size_t a, size_t b, size_t *out) {
    if (a > SIZE_MAX - b) return 0;
    *out = a + b;
    return 1;
}

static inline int checked_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static inline int checked_add_u32(uint32_t a, uint32_t b, uint32_t *out) {
    if (a > UINT32_MAX - b) return 0;
    *out = a + b;
    return 1;
}

static inline int checked_add_i64(int64_t a, int64_t b, int64_t *out) {
    if (b > 0 && a > INT64_MAX - b) return 0;
    if (b < 0 && a < INT64_MIN - b) return 0;
    *out = a + b;
    return 1;
}

#ifdef HALO_FAULT_INJECT
int halo_fi_should_fail_alloc(void);
int halo_fi_should_fail_pthread(void);
void halo_fi_set_alloc_fail(int64_t fail_at);
void halo_fi_set_pthread_fail(int64_t fail_at);
int64_t halo_fi_get_alloc_count(void);
int64_t halo_fi_get_pthread_count(void);

static inline void *halo_malloc(size_t n) {
    if (halo_fi_should_fail_alloc()) return NULL;
    return malloc(n);
}

static inline void *halo_calloc(size_t nmemb, size_t sz) {
    if (halo_fi_should_fail_alloc()) return NULL;
    return calloc(nmemb, sz);
}

static inline void *halo_realloc(void *ptr, size_t n) {
    if (halo_fi_should_fail_alloc()) return NULL;
    return realloc(ptr, n);
}
#else
static inline void *halo_malloc(size_t n) { return malloc(n); }
static inline void *halo_calloc(size_t nmemb, size_t sz) { return calloc(nmemb, sz); }
static inline void *halo_realloc(void *ptr, size_t n) { return realloc(ptr, n); }
#endif

static inline void *halo_malloc_array(size_t count, size_t elem_size) {
    size_t bytes = 0;
    if (!checked_mul_size(count, elem_size, &bytes)) return NULL;
    return halo_malloc(bytes > 0u ? bytes : 1u);
}

static inline void *halo_calloc_array(size_t count, size_t elem_size) {
    size_t bytes = 0;
    if (!checked_mul_size(count, elem_size, &bytes)) return NULL;
    if (bytes == 0u) return halo_calloc(1u, 1u);
    return halo_calloc(count, elem_size);
}

static inline void *halo_realloc_array(void *ptr, size_t count, size_t elem_size) {
    size_t bytes = 0;
    if (!checked_mul_size(count, elem_size, &bytes)) return NULL;
    return halo_realloc(ptr, bytes > 0u ? bytes : 1u);
}

static inline uint32_t decode_utf8(const uint8_t *s, uint32_t pos, uint32_t len, uint32_t *next_pos) {
    uint8_t b0 = s[pos];
    if (b0 < 0x80u) {
        *next_pos = pos + 1u;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && len - pos >= 2u) {
        *next_pos = pos + 2u;
        return ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(s[pos + 1u] & 0x3Fu);
    }
    if ((b0 & 0xF0u) == 0xE0u && len - pos >= 3u) {
        *next_pos = pos + 3u;
        return ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(s[pos + 1u] & 0x3Fu) << 6) |
               (uint32_t)(s[pos + 2u] & 0x3Fu);
    }
    if ((b0 & 0xF8u) == 0xF0u && len - pos >= 4u) {
        *next_pos = pos + 4u;
        return ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(s[pos + 1u] & 0x3Fu) << 12) |
               ((uint32_t)(s[pos + 2u] & 0x3Fu) << 6) | (uint32_t)(s[pos + 3u] & 0x3Fu);
    }
    *next_pos = pos + 1u;
    return 0xFFFDu;
}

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
    while (n - i >= 8u) {
        uint64_t v;
        memcpy(&v, p + i, 8u);
        h = (h ^ v) * 0x94d049bb133111ebULL;
        h ^= h >> 31;
        i += 8u;
    }
    if (n - i >= 4u) {
        uint32_t v;
        memcpy(&v, p + i, 4u);
        h = (h ^ (uint64_t)v) * 0x94d049bb133111ebULL;
        i += 4u;
    }
    while (i < n) {
        h = (h ^ p[i++]) * 0x100000001b3ULL;
    }
    h = mix64(h);
    return h ? h : 1ULL;
}

static inline uint64_t pack_short_key(const uint8_t *p, uint32_t n) {
    switch (n) {
        case 8: { uint64_t v; memcpy(&v, p, 8u); return v; }
        case 7: { uint32_t lo; uint16_t m; memcpy(&lo, p, 4u); memcpy(&m, p + 4, 2u); return (uint64_t)lo | ((uint64_t)m << 32) | ((uint64_t)p[6] << 48); }
        case 6: { uint32_t lo; uint16_t m; memcpy(&lo, p, 4u); memcpy(&m, p + 4, 2u); return (uint64_t)lo | ((uint64_t)m << 32); }
        case 5: { uint32_t lo; memcpy(&lo, p, 4u); return (uint64_t)lo | ((uint64_t)p[4] << 32); }
        case 4: { uint32_t lo; memcpy(&lo, p, 4u); return (uint64_t)lo; }
        case 3: { uint16_t lo; memcpy(&lo, p, 2u); return (uint64_t)lo | ((uint64_t)p[2] << 16); }
        case 2: { uint16_t lo; memcpy(&lo, p, 2u); return (uint64_t)lo; }
        default: return p[0];
    }
}

static inline uint64_t hash_short_key(uint64_t k, uint32_t n) {
    uint64_t h = mix64(k ^ ((uint64_t)n * 0x9e3779b97f4a7c15ULL));
    return h ? h : 1ULL;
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
    int32_t *added_ids;
    uint32_t num_added;
    uint32_t min_added_len;
    int all_added_simple; /* 1 when every added token has lstrip=rstrip=single_word=normalized=0 and len>0 */
    int32_t base_vocab_size;
    int32_t total_vocab_size;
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
        if (il == 0u) return -1;
        if ((il & 0xFFu) == n && s->key_or_hash == k) {
            return (int32_t)(il >> 8);
        }
        idx = (idx + 1u) & e->vocab_mask;
    }
}

static inline int32_t vocab_lookup_long(const BpeEngine *e, const uint8_t *p, uint32_t n, uint64_t h) {
    uint32_t idx = (uint32_t)h & e->vocab_mask;
    for (;;) {
        const VocabSlot *s = &e->vocab[idx];
        uint32_t il = s->id_len;
        if (il == 0u) return -1;
        if ((il & 0xFFu) == n && s->key_or_hash == h && memcmp(e->arena + s->off, p, n) == 0) {
            return (int32_t)(il >> 8);
        }
        idx = (idx + 1u) & e->vocab_mask;
    }
}

static inline int32_t vocab_lookup_any(const BpeEngine *e, const uint8_t *p, uint32_t n) {
    if (n == 1u) return e->byte_id[p[0]];
    if (n == 0u || n > 255u) return -1;
    if (n <= 8u) {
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
        idx = (idx + 1u) & e->merge_mask;
    }
}

typedef struct {
    int32_t *values;
    int32_t *offsets;
    int32_t *seq_len_values;
    int32_t *seq_len_offsets;
    int32_t num_packed_rows;
    int32_t total_tokens;
    int32_t total_seqs;
} PackedBatch;

typedef struct {
    const uint8_t *data;
    const int64_t *offs64;
    const int32_t *offs32;
    const uint8_t *validity;
    int64_t array_offset;
    int64_t row_start;
    int64_t row_end;
} TextChunkDesc;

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
    ChunkResult *results;
    int32_t num_chunks;
    int32_t chunk_rows;
    int32_t status; /* 0=ok, non-zero=error */
} BatchJobOut;

typedef struct {
    const int32_t *values;
    const int32_t *offsets;
    const int32_t *seq_len_values;
    const int32_t *seq_len_offsets;
    int32_t num_rows;
    int32_t total_tokens;
    int32_t total_seqs;
} BpePackedChunkView;

typedef struct {
    const int32_t *values;
    const int32_t *offsets;
    int32_t num_rows;
    int32_t total_tokens;
} BpeUnpackedChunkView;

int pack_bfd_one_batch(const int32_t *in_vals, const int32_t *in_offs, int32_t num_rows,
                       int32_t seq_length, int split_overflow, PackedBatch *out);

#endif /* HALO_BYTE_BPE_COMMON_H */

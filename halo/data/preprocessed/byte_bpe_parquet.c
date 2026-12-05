#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/*
 * Zero-copy multithreaded Snappy/uncompressed Parquet flat string-column decoder.
 * Decodes data pages independently across pthreads directly into Arrow-compatible buffers,
 * with checked arithmetic/allocations, UTF-8 validation, and safe thread-failure fallback.
 */

#define PQ_MAX_FILE_BYTES        (2LL << 30)
#define PQ_MAX_PAGE_UNCOMP_BYTES (2LL << 30)
#define PQ_MAX_32BIT_BYTES       2000000000LL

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

static inline int pq_checked_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static inline int pq_checked_add_i64(int64_t a, int64_t b, int64_t *out) {
    if (b > 0 && a > INT64_MAX - b) return 0;
    if (b < 0 && a < INT64_MIN - b) return 0;
    *out = a + b;
    return 1;
}

#ifdef HALO_FAULT_INJECT
static volatile int64_t g_pq_alloc_fail_at = 0;
static volatile int64_t g_pq_alloc_count = 0;
static volatile int64_t g_pq_pthread_fail_at = 0;
static volatile int64_t g_pq_pthread_count = 0;

void halo_fi_set_alloc_fail(int64_t fail_at) {
    __atomic_store_n(&g_pq_alloc_count, 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&g_pq_alloc_fail_at, fail_at, __ATOMIC_SEQ_CST);
}

void halo_fi_set_pthread_fail(int64_t fail_at) {
    __atomic_store_n(&g_pq_pthread_count, 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&g_pq_pthread_fail_at, fail_at, __ATOMIC_SEQ_CST);
}

int64_t halo_fi_get_alloc_count(void) {
    return __atomic_load_n(&g_pq_alloc_count, __ATOMIC_SEQ_CST);
}

int64_t halo_fi_get_pthread_count(void) {
    return __atomic_load_n(&g_pq_pthread_count, __ATOMIC_SEQ_CST);
}

static inline int pq_fi_should_fail_alloc(void) {
    int64_t n = __atomic_add_fetch(&g_pq_alloc_count, 1, __ATOMIC_SEQ_CST);
    int64_t target = __atomic_load_n(&g_pq_alloc_fail_at, __ATOMIC_SEQ_CST);
    return (target > 0 && n == target);
}

static inline int pq_fi_should_fail_pthread(void) {
    int64_t n = __atomic_add_fetch(&g_pq_pthread_count, 1, __ATOMIC_SEQ_CST);
    int64_t target = __atomic_load_n(&g_pq_pthread_fail_at, __ATOMIC_SEQ_CST);
    return (target > 0 && n >= target);
}

static inline void *pq_malloc(size_t n) {
    if (pq_fi_should_fail_alloc()) return NULL;
    return malloc(n);
}

static inline void *pq_calloc(size_t nmemb, size_t sz) {
    if (pq_fi_should_fail_alloc()) return NULL;
    return calloc(nmemb, sz);
}

static inline void *pq_realloc(void *ptr, size_t n) {
    if (pq_fi_should_fail_alloc()) return NULL;
    return realloc(ptr, n);
}

static inline int pq_pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                                    void *(*start_routine)(void *), void *arg) {
    if (pq_fi_should_fail_pthread()) return EAGAIN;
    return pthread_create(thread, attr, start_routine, arg);
}
#else
static inline void *pq_malloc(size_t n) { return malloc(n); }
static inline void *pq_calloc(size_t nmemb, size_t sz) { return calloc(nmemb, sz); }
static inline void *pq_realloc(void *ptr, size_t n) { return realloc(ptr, n); }
static inline int pq_pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                                    void *(*start_routine)(void *), void *arg) {
    return pthread_create(thread, attr, start_routine, arg);
}
#endif

static inline void *pq_malloc_array(size_t count, size_t elem_size) {
    size_t bytes = 0;
    if (!pq_checked_mul_size(count, elem_size, &bytes)) return NULL;
    return pq_malloc(bytes > 0u ? bytes : 1u);
}

static inline void *pq_calloc_array(size_t count, size_t elem_size) {
    size_t bytes = 0;
    if (!pq_checked_mul_size(count, elem_size, &bytes)) return NULL;
    if (bytes == 0u) return pq_calloc(1u, 1u);
    return pq_calloc(count, elem_size);
}

static inline uint16_t read_le16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2u);
    return v;
}

static inline uint32_t read_le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4u);
    return v;
}

/* Fast RFC 3629 UTF-8 validator with 8-byte SWAR ASCII fast path. */
static inline int is_valid_utf8(const uint8_t *s, size_t n) {
    size_t i = 0;
    while (i + 8u <= n) {
        uint64_t w;
        memcpy(&w, s + i, 8u);
        if ((w & 0x8080808080808080ULL) == 0ULL) {
            i += 8u;
            continue;
        }
        break;
    }
    while (i < n) {
        uint8_t b0 = s[i];
        if (b0 < 0x80u) {
            i++;
            /* Resume SWAR fast path on long ASCII runs after non-ASCII characters. */
            while (i + 8u <= n) {
                uint64_t w;
                memcpy(&w, s + i, 8u);
                if ((w & 0x8080808080808080ULL) == 0ULL) {
                    i += 8u;
                } else {
                    break;
                }
            }
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (n - i < 2u) return 0;
            uint8_t b1 = s[i + 1u];
            if ((b1 & 0xC0u) != 0x80u) return 0;
            i += 2u;
        } else if (b0 == 0xE0u) {
            if (n - i < 3u) return 0;
            uint8_t b1 = s[i + 1u], b2 = s[i + 2u];
            if (b1 < 0xA0u || b1 > 0xBFu || (b2 & 0xC0u) != 0x80u) return 0;
            i += 3u;
        } else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) {
            if (n - i < 3u) return 0;
            uint8_t b1 = s[i + 1u], b2 = s[i + 2u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return 0;
            i += 3u;
        } else if (b0 == 0xEDu) {
            if (n - i < 3u) return 0;
            uint8_t b1 = s[i + 1u], b2 = s[i + 2u];
            if (b1 < 0x80u || b1 > 0x9Fu || (b2 & 0xC0u) != 0x80u) return 0;
            i += 3u;
        } else if (b0 == 0xF0u) {
            if (n - i < 4u) return 0;
            uint8_t b1 = s[i + 1u], b2 = s[i + 2u], b3 = s[i + 3u];
            if (b1 < 0x90u || b1 > 0xBFu || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
            i += 4u;
        } else if (b0 >= 0xF1u && b0 <= 0xF3u) {
            if (n - i < 4u) return 0;
            uint8_t b1 = s[i + 1u], b2 = s[i + 2u], b3 = s[i + 3u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
            i += 4u;
        } else if (b0 == 0xF4u) {
            if (n - i < 4u) return 0;
            uint8_t b1 = s[i + 1u], b2 = s[i + 2u], b3 = s[i + 3u];
            if (b1 < 0x80u || b1 > 0x8Fu || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
            i += 4u;
        } else {
            return 0;
        }
    }
    return 1;
}

static int read_varint64(const uint8_t **pp, const uint8_t *end, uint64_t *out) {
    const uint8_t *p = *pp;
    uint64_t val = 0;
    unsigned shift = 0;
    while (p < end && shift < 64u) {
        uint8_t b = *p++;
        if (shift == 63u && b > 1u) return 0;
        val |= (uint64_t)(b & 0x7Fu) << shift;
        if (!(b & 0x80u)) {
            *pp = p;
            *out = val;
            return 1;
        }
        shift += 7u;
    }
    return 0;
}

static inline int64_t zigzag_decode(uint64_t n) {
    uint64_t mask = (uint64_t)0 - (n & 1u);
    return (int64_t)((n >> 1) ^ mask);
}

static int read_thrift_i32(const uint8_t **pp, const uint8_t *end, int32_t *out) {
    uint64_t v = 0;
    if (!read_varint64(pp, end, &v)) return 0;
    int64_t sv = zigzag_decode(v);
    if (sv < INT32_MIN || sv > INT32_MAX) return 0;
    *out = (int32_t)sv;
    return 1;
}

static int snappy_peek_uncomp_len(const uint8_t *src, size_t slen, uint64_t *out_len) {
    const uint8_t *ip = src;
    const uint8_t *iend = src + slen;
    return read_varint64(&ip, iend, out_len);
}

static int snappy_uncompress(const uint8_t *src, size_t slen, uint8_t *dst, size_t dlen) {
    const uint8_t *ip = src;
    const uint8_t *iend = src + slen;
    uint64_t ulen = 0;
    if (!read_varint64(&ip, iend, &ulen) || ulen != (uint64_t)dlen) return -1;

    uint8_t *op = dst;
    uint8_t *oend = dst + dlen;
    while (ip < iend) {
        uint8_t tag = *ip++;
        uint32_t type = tag & 3u;
        if (type == 0u) {
            size_t len = (size_t)(tag >> 2) + 1u;
            if (len > 60u) {
                uint32_t extra = (uint32_t)(len - 60u);
                if (extra > 4u || (size_t)(iend - ip) < (size_t)extra) return -1;
                uint32_t v = 0;
                for (uint32_t i = 0; i < extra; i++) v |= (uint32_t)ip[i] << (8u * i);
                ip += extra;
                if (v == UINT32_MAX) return -1;
                len = (size_t)v + 1u;
            }
            if ((size_t)(iend - ip) < len || (size_t)(oend - op) < len) return -1;
            memcpy(op, ip, len);
            ip += len;
            op += len;
        } else {
            size_t len;
            uint32_t off;
            if (type == 1u) {
                if (ip >= iend) return -1;
                len = (size_t)((tag >> 2) & 7u) + 4u;
                off = (((uint32_t)tag & 0xE0u) << 3) | (uint32_t)(*ip++);
            } else if (type == 2u) {
                if ((size_t)(iend - ip) < 2u) return -1;
                len = (size_t)(tag >> 2) + 1u;
                off = (uint32_t)read_le16(ip);
                ip += 2;
            } else {
                if ((size_t)(iend - ip) < 4u) return -1;
                len = (size_t)(tag >> 2) + 1u;
                off = read_le32(ip);
                ip += 4;
            }
            if (off == 0u || (size_t)off > (size_t)(op - dst) || len > (size_t)(oend - op)) return -1;
            const uint8_t *ref = op - off;
            if ((size_t)off >= len) {
                memcpy(op, ref, len);
                op += len;
            } else if (off >= 8u) {
                while (len >= 8u) {
                    memcpy(op, ref, 8u);
                    op += 8;
                    ref += 8;
                    len -= 8u;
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
            *pp += (size_t)v;
            return 1;
        case 9:
        case 10: {
            if (*pp >= end) return 0;
            uint8_t b = *(*pp)++;
            uint64_t sz = (uint64_t)(b >> 4);
            uint8_t et = b & 0x0Fu;
            if (sz == 15u && !read_varint64(pp, end, &sz)) return 0;
            /* Every Thrift compact list/set element consumes at least 1 byte (BOOL=2 is 1 byte in collections). */
            if (sz > (uint64_t)(end - *pp)) return 0;
            if (et == 1u || et == 2u) {
                *pp += (size_t)sz;
                return 1;
            }
            for (uint64_t i = 0; i < sz; i++) {
                if (!thrift_skip(pp, end, et, depth + 1)) return 0;
            }
            return 1;
        }
        case 11: {
            uint64_t sz;
            if (!read_varint64(pp, end, &sz)) return 0;
            if (sz > 0u) {
                if (*pp >= end) return 0;
                uint8_t kv = *(*pp)++;
                uint8_t kt = kv >> 4, vt = kv & 0x0Fu;
                if (sz > (uint64_t)(end - *pp)) return 0;
                uint8_t kskip = (kt == 1u || kt == 2u) ? 3u : kt;
                uint8_t vskip = (vt == 1u || vt == 2u) ? 3u : vt;
                for (uint64_t i = 0; i < sz; i++) {
                    if (!thrift_skip(pp, end, kskip, depth + 1) || !thrift_skip(pp, end, vskip, depth + 1)) return 0;
                }
            }
            return 1;
        }
        case 12: {
            for (;;) {
                if (*pp >= end) return 0;
                uint8_t b = *(*pp)++;
                if (b == 0u) return 1;
                uint8_t d = b >> 4, sft = b & 0x0Fu;
                if (d == 0u && !read_varint64(pp, end, &v)) return 0;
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
    out->uncomp_size = -1;
    out->comp_size = -1;
    out->num_values = -1;
    out->encoding = -1;
    out->def_encoding = -1;
    int has_data_hdr = 0;
    int has_dict_hdr = 0;
    int32_t fid = 0;
    for (;;) {
        if (*pp >= end) return 0;
        uint8_t b = *(*pp)++;
        if (b == 0u) break;
        uint8_t d = b >> 4, ft = b & 0x0Fu;
        if (d) {
            if (fid > INT32_MAX - (int32_t)d) return 0;
            fid += (int32_t)d;
        } else {
            if (!read_thrift_i32(pp, end, &fid)) return 0;
        }
        if (fid == 1 && ft == 5u) {
            if (!read_thrift_i32(pp, end, &out->page_type)) return 0;
        } else if (fid == 2 && ft == 5u) {
            if (!read_thrift_i32(pp, end, &out->uncomp_size)) return 0;
        } else if (fid == 3 && ft == 5u) {
            if (!read_thrift_i32(pp, end, &out->comp_size)) return 0;
        } else if ((fid == 5 || fid == 7) && ft == 12u) {
            if (fid == 5) has_data_hdr = 1;
            else has_dict_hdr = 1;
            int32_t sfid = 0;
            for (;;) {
                if (*pp >= end) return 0;
                uint8_t sb = *(*pp)++;
                if (sb == 0u) break;
                uint8_t sd = sb >> 4, sft = sb & 0x0Fu;
                if (sd) {
                    if (sfid > INT32_MAX - (int32_t)sd) return 0;
                    sfid += (int32_t)sd;
                } else {
                    if (!read_thrift_i32(pp, end, &sfid)) return 0;
                }
                if (sfid == 1 && sft == 5u) {
                    if (!read_thrift_i32(pp, end, &out->num_values)) return 0;
                } else if (sfid == 2 && sft == 5u) {
                    if (!read_thrift_i32(pp, end, &out->encoding)) return 0;
                } else if (fid == 5 && sfid == 3 && sft == 5u) {
                    if (!read_thrift_i32(pp, end, &out->def_encoding)) return 0;
                } else {
                    if (!thrift_skip(pp, end, sft, 1)) return 0;
                }
            }
        } else {
            if (!thrift_skip(pp, end, ft, 1)) return 0;
        }
    }
    if (out->page_type == 0 && !has_data_hdr) return 0;
    if (out->page_type == 2 && !has_dict_hdr) return 0;
    if (out->uncomp_size < 0 || out->comp_size < 0 || out->num_values < 0) return 0;
    if ((size_t)(end - *pp) < (size_t)out->comp_size) return 0;
    out->payload = *pp;
    *pp += (size_t)out->comp_size;
    return 1;
}

static int decode_rle_u32(const uint8_t *src, size_t slen, uint32_t bit_width, uint32_t *out, uint32_t count) {
    if (count == 0u) return 1;
    if (bit_width == 0u) {
        memset(out, 0, (size_t)count * sizeof(uint32_t));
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
        if ((hdr & 1u) == 0u) {
            uint64_t run = hdr >> 1;
            if ((size_t)(end - p) < (size_t)byte_w) return 0;
            uint32_t val = 0;
            for (uint32_t i = 0; i < byte_w; i++) val |= (uint32_t)p[i] << (8u * i);
            p += byte_w;
            if (run == 0u) continue;
            uint32_t rem = count - written;
            uint32_t take = (run > (uint64_t)rem) ? rem : (uint32_t)run;
            for (uint32_t i = 0; i < take; i++) out[written++] = val;
        } else {
            uint64_t groups = hdr >> 1;
            if (groups == 0u) continue;
            uint64_t avail = (uint64_t)(end - p);
            if (groups > avail / (uint64_t)bit_width) return 0;
            size_t nbytes = (size_t)(groups * (uint64_t)bit_width);
            const uint8_t *bp = p;
            const uint8_t *bend = p + nbytes;
            p = bend;
            if (groups > UINT64_MAX / 8u) return 0;
            uint64_t nvals = groups * 8u;
            uint32_t rem = count - written;
            uint32_t take = (nvals > (uint64_t)rem) ? rem : (uint32_t)nvals;
            uint64_t acc = 0;
            uint32_t bits = 0;
            for (uint32_t i = 0; i < take; i++) {
                while (bits < bit_width) {
                    if (bp >= bend) return 0;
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
    if (count == 0u) return 1;
    const uint8_t *p = src;
    const uint8_t *end = src + slen;
    uint64_t hdr = 0;
    if (read_varint64(&p, end, &hdr) && (hdr & 1u) == 0u && (hdr >> 1) >= (uint64_t)count && p < end && *p == 1u) {
        return 1;
    }
    uint32_t *tmp = (uint32_t *)pq_malloc_array((size_t)count, sizeof(uint32_t));
    if (!tmp) return 0;
    if (!decode_rle_u32(src, slen, 1u, tmp, count)) {
        free(tmp);
        return 0;
    }
    uint8_t *vf = (uint8_t *)pq_malloc((size_t)count);
    if (!vf) {
        free(tmp);
        return 0;
    }
    uint32_t nulls = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (tmp[i] > 1u) {
            free(vf);
            free(tmp);
            return 0;
        }
        uint8_t v = (uint8_t)tmp[i];
        vf[i] = v;
        if (!v) nulls++;
    }
    free(tmp);
    if (nulls == 0u) {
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
    size_t vbytes = ((size_t)nvals + 7u) >> 3;
    uint8_t *vb = (uint8_t *)pq_malloc(vbytes > 0u ? vbytes : 1u);
    if (!vb) return NULL;
    if (vbytes > 0u) memset(vb, 0xFF, vbytes);
    for (uint32_t r = 0; r < nvals; r++) {
        if (!valid_flags[r]) vb[r >> 3] &= (uint8_t)~(1u << (r & 7u));
    }
    return vb;
}

static void *pq_decode_worker(void *arg) {
    PqDecodeCtx *ctx = (PqDecodeCtx *)arg;
    for (;;) {
        if (__atomic_load_n(&ctx->failed, __ATOMIC_ACQUIRE)) break;
        int32_t pid = __atomic_fetch_add(&ctx->next_page, 1, __ATOMIC_RELAXED);
        if (pid >= ctx->num_pages) break;
        const PqPageMeta *pm = &ctx->pages[pid];
        ParquetPageChunk *pc = &ctx->chunks[pid];
        uint32_t nvals = (uint32_t)pm->num_values;

        /* Validate page uncompressed length before allocating to reject forged headers early. */
        if (ctx->is_snappy) {
            uint64_t peek_ulen = 0;
            if (!snappy_peek_uncomp_len(pm->payload, (size_t)pm->comp_size, &peek_ulen) ||
                peek_ulen != (uint64_t)pm->uncomp_size) {
                __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
                break;
            }
        } else if (pm->comp_size != pm->uncomp_size) {
            __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
            break;
        }

        uint8_t *ubuf = (uint8_t *)pq_malloc(pm->uncomp_size > 0 ? (size_t)pm->uncomp_size : 1u);
        if (!ubuf) {
            __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
            break;
        }
        if (ctx->is_snappy) {
            if (snappy_uncompress(pm->payload, (size_t)pm->comp_size, ubuf, (size_t)pm->uncomp_size) != 0) {
                free(ubuf);
                __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
                break;
            }
        } else if (pm->uncomp_size > 0) {
            memcpy(ubuf, pm->payload, (size_t)pm->uncomp_size);
        }

        const uint8_t *cur = ubuf;
        const uint8_t *uend = ubuf + pm->uncomp_size;
        uint8_t *valid_flags = NULL;
        uint32_t null_count = 0;
        if (ctx->is_nullable) {
            if ((size_t)(uend - cur) < 4u) {
                free(ubuf);
                __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
                break;
            }
            uint32_t def_len = read_le32(cur);
            cur += 4;
            if ((size_t)(uend - cur) < (size_t)def_len ||
                !decode_def_levels_1bit(cur, (size_t)def_len, nvals, &valid_flags, &null_count)) {
                free(valid_flags);
                free(ubuf);
                __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
                break;
            }
            cur += def_len;
        }
        if (null_count > nvals) {
            free(valid_flags);
            free(ubuf);
            __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
            break;
        }
        uint32_t n_valid = nvals - null_count;
        size_t offs_count = (size_t)nvals + 1u;
        int32_t *offs32 = ctx->use_64bit_offs ? NULL : (int32_t *)pq_malloc_array(offs_count, sizeof(int32_t));
        int64_t *offs64 = ctx->use_64bit_offs ? (int64_t *)pq_malloc_array(offs_count, sizeof(int64_t)) : NULL;
        if ((ctx->use_64bit_offs && !offs64) || (!ctx->use_64bit_offs && !offs32)) {
            free(offs32); free(offs64); free(valid_flags); free(ubuf);
            __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
            break;
        }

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
                if ((size_t)(uend - cur) < (size_t)slen) { ok = 0; break; }
                if (slen > 0u) {
                    if (!is_valid_utf8(cur, (size_t)slen)) { ok = 0; break; }
                    if (!pq_checked_add_i64(bpos, (int64_t)slen, &bpos)) { ok = 0; break; }
                    memmove(w, cur, (size_t)slen);
                    w += slen;
                }
                cur += slen;
            }
            if (!ok || bpos > PQ_MAX_PAGE_UNCOMP_BYTES || (!ctx->use_64bit_offs && bpos > PQ_MAX_32BIT_BYTES)) {
                free(ubuf); free(offs32); free(offs64); free(valid_flags);
                __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
                break;
            }
            uint8_t *vb = NULL;
            if (valid_flags) {
                vb = pack_validity_bitmap(valid_flags, nvals);
                if (!vb) {
                    free(ubuf); free(offs32); free(offs64); free(valid_flags);
                    __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
                    break;
                }
            }
            free(valid_flags);
            if (offs32) offs32[nvals] = (int32_t)bpos;
            else offs64[nvals] = bpos;
            pc->data = ubuf;
            pc->offs32 = offs32;
            pc->offs64 = offs64;
            pc->validity = vb;
            pc->num_rows = (int64_t)nvals;
            pc->total_bytes = bpos;
            pc->null_count = (int64_t)null_count;
        } else if (pm->encoding == 8 || pm->encoding == 2) { /* RLE_DICTIONARY / PLAIN_DICTIONARY */
            if (n_valid == 0u) {
                free(ubuf);
                uint8_t *empty_data = (uint8_t *)pq_malloc(1u);
                uint8_t *vb = valid_flags ? pack_validity_bitmap(valid_flags, nvals) : NULL;
                if (!empty_data || (valid_flags && !vb)) {
                    free(empty_data); free(vb); free(offs32); free(offs64); free(valid_flags);
                    __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
                    break;
                }
                free(valid_flags);
                if (offs32) memset(offs32, 0, offs_count * sizeof(int32_t));
                else memset(offs64, 0, offs_count * sizeof(int64_t));
                pc->data = empty_data;
                pc->offs32 = offs32;
                pc->offs64 = offs64;
                pc->validity = vb;
                pc->num_rows = (int64_t)nvals;
                pc->total_bytes = 0;
                pc->null_count = (int64_t)null_count;
            } else {
                if (!ctx->dict_ptrs || cur >= uend) {
                    free(ubuf); free(offs32); free(offs64); free(valid_flags);
                    __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
                    break;
                }
                uint32_t bw = *cur++;
                uint32_t *dids = (uint32_t *)pq_malloc_array((size_t)n_valid, sizeof(uint32_t));
                if (!dids) {
                    free(ubuf); free(offs32); free(offs64); free(valid_flags);
                    __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
                    break;
                }
                if (!decode_rle_u32(cur, (size_t)(uend - cur), bw, dids, n_valid)) {
                    free(dids); free(ubuf); free(offs32); free(offs64); free(valid_flags);
                    __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
                    break;
                }
                int64_t tb = 0;
                int ok = 1;
                for (uint32_t k = 0; k < n_valid; k++) {
                    if (dids[k] >= ctx->dict_count) { ok = 0; break; }
                    if (!pq_checked_add_i64(tb, (int64_t)ctx->dict_lens[dids[k]], &tb)) { ok = 0; break; }
                    if (tb > PQ_MAX_PAGE_UNCOMP_BYTES) { ok = 0; break; }
                }
                if (!ok || (!ctx->use_64bit_offs && tb > PQ_MAX_32BIT_BYTES)) {
                    free(dids); free(ubuf); free(offs32); free(offs64); free(valid_flags);
                    __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
                    break;
                }
                uint8_t *outb = (uint8_t *)pq_malloc(tb > 0 ? (size_t)tb : 1u);
                uint8_t *vb = valid_flags ? pack_validity_bitmap(valid_flags, nvals) : NULL;
                if (!outb || (valid_flags && !vb)) {
                    free(outb); free(vb); free(dids); free(ubuf); free(offs32); free(offs64); free(valid_flags);
                    __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
                    break;
                }
                uint8_t *w = outb;
                int64_t bpos = 0;
                uint32_t vi = 0;
                for (uint32_t r = 0; r < nvals; r++) {
                    if (offs32) offs32[r] = (int32_t)bpos;
                    else offs64[r] = bpos;
                    if (valid_flags && !valid_flags[r]) continue;
                    uint32_t idx = dids[vi++];
                    uint32_t dl = ctx->dict_lens[idx];
                    if (dl > 0u) {
                        memcpy(w, ctx->dict_ptrs[idx], (size_t)dl);
                        w += dl;
                        bpos += (int64_t)dl;
                    }
                }
                if (offs32) offs32[nvals] = (int32_t)bpos;
                else offs64[nvals] = bpos;
                free(dids);
                free(ubuf);
                free(valid_flags);
                pc->data = outb;
                pc->offs32 = offs32;
                pc->offs64 = offs64;
                pc->validity = vb;
                pc->num_rows = (int64_t)nvals;
                pc->total_bytes = tb;
                pc->null_count = (int64_t)null_count;
            }
        } else {
            free(ubuf); free(offs32); free(offs64); free(valid_flags);
            __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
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
    if (!file_path || start_off < 0 || total_comp_size <= 0 || num_rows <= 0) return NULL;
    int fd = open(file_path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        (int64_t)st.st_size > PQ_MAX_FILE_BYTES ||
        start_off > (int64_t)st.st_size ||
        total_comp_size > (int64_t)st.st_size - start_off) {
        close(fd);
        return NULL;
    }
    size_t map_len = (size_t)st.st_size;
    const uint8_t *mapped = (const uint8_t *)mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return NULL;

    const uint8_t *p = mapped + (size_t)start_off;
    const uint8_t *end = p + (size_t)total_comp_size;

    PqPageMeta dict_meta;
    memset(&dict_meta, 0, sizeof(dict_meta));
    int has_dict = 0;
    uint32_t page_cap = 128u;
    int32_t num_pages = 0;
    PqPageMeta *pages = (PqPageMeta *)pq_malloc_array((size_t)page_cap, sizeof(PqPageMeta));
    if (!pages) {
        munmap((void *)mapped, map_len);
        return NULL;
    }
    int64_t seen_rows = 0;
    int hdr_ok = 1;

    while (p < end) {
        PqPageMeta pm;
        if (!parse_pq_page_header(&p, end, &pm)) { hdr_ok = 0; break; }
        if (pm.page_type == 2) {
            if (has_dict || num_pages > 0 || (pm.encoding != 0 && pm.encoding != 2)) { hdr_ok = 0; break; }
            dict_meta = pm;
            has_dict = 1;
        } else if (pm.page_type == 0) {
            if (pm.encoding != 0 && pm.encoding != 2 && pm.encoding != 8) { hdr_ok = 0; break; }
            if (is_nullable && pm.def_encoding != 3) { hdr_ok = 0; break; }
            if (num_pages == INT32_MAX) { hdr_ok = 0; break; }
            if ((uint32_t)num_pages == page_cap) {
                if (page_cap > UINT32_MAX / 2u) { hdr_ok = 0; break; }
                uint32_t new_cap = page_cap * 2u;
                size_t new_bytes = 0;
                if (!pq_checked_mul_size((size_t)new_cap, sizeof(PqPageMeta), &new_bytes)) { hdr_ok = 0; break; }
                PqPageMeta *tmp = (PqPageMeta *)pq_realloc(pages, new_bytes);
                if (!tmp) { hdr_ok = 0; break; }
                pages = tmp;
                page_cap = new_cap;
            }
            pages[num_pages++] = pm;
            if (!pq_checked_add_i64(seen_rows, (int64_t)pm.num_values, &seen_rows) || seen_rows > num_rows) {
                hdr_ok = 0;
                break;
            }
        } else {
            hdr_ok = 0;
            break;
        }
    }
    if (!hdr_ok || num_pages == 0 || seen_rows != num_rows) {
        free(pages);
        munmap((void *)mapped, map_len);
        return NULL;
    }

    uint8_t *dict_buf = NULL;
    const uint8_t **dict_ptrs = NULL;
    uint32_t *dict_lens = NULL;
    uint32_t dict_count = 0;
    if (has_dict) {
        dict_count = (uint32_t)dict_meta.num_values;
        int dok = 1;
        /* Each PLAIN BYTE_ARRAY dictionary entry starts with a 4-byte length prefix. */
        if ((uint64_t)dict_count * 4u > (uint64_t)dict_meta.uncomp_size) {
            dok = 0;
        } else if (is_snappy) {
            uint64_t peek_ulen = 0;
            if (!snappy_peek_uncomp_len(dict_meta.payload, (size_t)dict_meta.comp_size, &peek_ulen) ||
                peek_ulen != (uint64_t)dict_meta.uncomp_size) {
                dok = 0;
            }
        } else if (dict_meta.comp_size != dict_meta.uncomp_size) {
            dok = 0;
        }

        if (dok) {
            dict_buf = (uint8_t *)pq_malloc(dict_meta.uncomp_size > 0 ? (size_t)dict_meta.uncomp_size : 1u);
            if (!dict_buf) dok = 0;
        }
        if (dok) {
            if (is_snappy) {
                if (snappy_uncompress(dict_meta.payload, (size_t)dict_meta.comp_size,
                                      dict_buf, (size_t)dict_meta.uncomp_size) != 0) {
                    dok = 0;
                }
            } else if (dict_meta.uncomp_size > 0) {
                memcpy(dict_buf, dict_meta.payload, (size_t)dict_meta.uncomp_size);
            }
        }
        if (dok) {
            size_t dslots = dict_count > 0u ? (size_t)dict_count : 1u;
            dict_ptrs = (const uint8_t **)pq_malloc_array(dslots, sizeof(const uint8_t *));
            dict_lens = (uint32_t *)pq_malloc_array(dslots, sizeof(uint32_t));
            if (!dict_ptrs || !dict_lens) dok = 0;
        }
        if (dok) {
            const uint8_t *dc = dict_buf;
            const uint8_t *dend = dict_buf + dict_meta.uncomp_size;
            for (uint32_t i = 0; i < dict_count; i++) {
                if ((size_t)(dend - dc) < 4u) { dok = 0; break; }
                uint32_t sl = read_le32(dc);
                dc += 4;
                if ((size_t)(dend - dc) < (size_t)sl) { dok = 0; break; }
                if (sl > 0u && !is_valid_utf8(dc, (size_t)sl)) { dok = 0; break; }
                dict_ptrs[i] = dc;
                dict_lens[i] = sl;
                dc += sl;
            }
        }
        if (!dok) {
            free(dict_buf); free(dict_ptrs); free(dict_lens); free(pages);
            munmap((void *)mapped, map_len);
            return NULL;
        }
    }

    ParquetPageChunk *chunks = (ParquetPageChunk *)pq_calloc_array((size_t)num_pages, sizeof(ParquetPageChunk));
    if (!chunks) {
        free(dict_buf); free(dict_ptrs); free(dict_lens); free(pages);
        munmap((void *)mapped, map_len);
        return NULL;
    }

    PqDecodeCtx dctx = {
        pages, num_pages, is_snappy, is_nullable, force_64bit_offs,
        dict_ptrs, dict_lens, dict_count, chunks, 0, 0
    };
    if (num_threads < 1) num_threads = 1;
    int nt = (num_threads > num_pages) ? num_pages : num_threads;
    if (nt <= 1) {
        pq_decode_worker(&dctx);
    } else {
        pthread_t *threads = (pthread_t *)pq_malloc_array((size_t)nt, sizeof(pthread_t));
        if (!threads) {
            pq_decode_worker(&dctx);
        } else {
            int created = 0;
            for (int t = 0; t < nt; t++) {
                if (pq_pthread_create(&threads[created], NULL, pq_decode_worker, &dctx) == 0) {
                    created++;
                } else {
                    break;
                }
            }
            if (created < nt) {
                pq_decode_worker(&dctx);
            }
            for (int t = 0; t < created; t++) {
                pthread_join(threads[t], NULL);
            }
            free(threads);
        }
    }

    free(dict_buf); free(dict_ptrs); free(dict_lens); free(pages);
    munmap((void *)mapped, map_len);

    int ok = !__atomic_load_n(&dctx.failed, __ATOMIC_ACQUIRE);
    if (ok) {
        for (int32_t i = 0; i < num_pages; i++) {
            const ParquetPageChunk *pc = &chunks[i];
            if (!pc->data || (force_64bit_offs ? !pc->offs64 : !pc->offs32) ||
                (pc->null_count > 0 && !pc->validity)) {
                ok = 0;
                break;
            }
        }
    }
    if (!ok) {
        for (int32_t i = 0; i < num_pages; i++) {
            free(chunks[i].data); free(chunks[i].offs32); free(chunks[i].offs64); free(chunks[i].validity);
        }
        free(chunks);
        return NULL;
    }

    ParquetStringCol *col = (ParquetStringCol *)pq_malloc(sizeof(ParquetStringCol));
    if (!col) {
        for (int32_t i = 0; i < num_pages; i++) {
            free(chunks[i].data); free(chunks[i].offs32); free(chunks[i].offs64); free(chunks[i].validity);
        }
        free(chunks);
        return NULL;
    }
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

#include <fcntl.h>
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
 * Decodes data pages independently across pthreads directly into Arrow-compatible buffers.
 */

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

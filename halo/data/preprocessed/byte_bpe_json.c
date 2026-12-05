#include "byte_bpe_common.h"

/*
 * Direct C99 tokenizer.json loader: parses added_tokens, model.vocab, and model.merges
 * without Python/JSON intermediate objects, and computes exact base/total vocab counts.
 * All allocations, reallocations, and integer arithmetic are overflow- and failure-checked.
 */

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
    if (ch >= '0' && ch <= '9') return (int)(ch - '0');
    if (ch >= 'a' && ch <= 'f') return 10 + (int)(ch - 'a');
    if (ch >= 'A' && ch <= 'F') return 10 + (int)(ch - 'A');
    return -1;
}

static int j_parse_hex4(JsonCur *c, uint32_t *out) {
    if ((size_t)(c->end - c->p) < 4u) return 0;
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

static inline int ensure_u8_cap(uint8_t **buf, uint32_t *cap, uint32_t needed) {
    if (needed <= *cap) return 1;
    uint32_t new_cap = *cap ? *cap : 64u;
    while (new_cap < needed) {
        if (new_cap > UINT32_MAX / 2u) {
            new_cap = needed;
            break;
        }
        new_cap *= 2u;
    }
    uint8_t *tmp = (uint8_t *)halo_realloc(*buf, (size_t)new_cap);
    if (!tmp) return 0;
    *buf = tmp;
    *cap = new_cap;
    return 1;
}

static inline int append_utf8_cp(uint8_t **buf, uint32_t *len, uint32_t *cap, uint32_t cp) {
    if (cp > 0x10FFFFu) return 0;
    uint32_t need = 0;
    if (!checked_add_u32(*len, 4u, &need) || !ensure_u8_cap(buf, cap, need)) return 0;
    uint8_t *d = *buf + *len;
    if (cp < 0x80u) {
        d[0] = (uint8_t)cp;
        *len += 1u;
    } else if (cp < 0x800u) {
        d[0] = (uint8_t)(0xC0u | (cp >> 6));
        d[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        *len += 2u;
    } else if (cp < 0x10000u) {
        d[0] = (uint8_t)(0xE0u | (cp >> 12));
        d[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        d[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        *len += 3u;
    } else {
        d[0] = (uint8_t)(0xF0u | (cp >> 18));
        d[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
        d[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        d[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
        *len += 4u;
    }
    return 1;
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
            uint32_t need = 0;
            if (!checked_add_u32(len, 1u, &need) || !ensure_u8_cap(buf, cap, need)) return 0;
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
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if ((size_t)(c->end - c->p) < 2u || c->p[0] != '\\' || c->p[1] != 'u') return 0;
                    c->p += 2;
                    uint32_t lo;
                    if (!j_parse_hex4(c, &lo)) return 0;
                    if (lo < 0xDC00u || lo > 0xDFFFu) return 0;
                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    return 0;
                }
                break;
            }
            default: return 0;
        }
        if (!append_utf8_cp(buf, &len, cap, cp)) return 0;
    }
    return 0;
}

static int j_parse_int64(JsonCur *c, int64_t *out) {
    j_skip_ws(c);
    if (c->p >= c->end) return 0;
    int neg = 0;
    if (*c->p == '-') { neg = 1; c->p++; }
    if (c->p >= c->end || *c->p < '0' || *c->p > '9') return 0;
    uint64_t limit = neg ? ((uint64_t)INT64_MAX + 1ULL) : (uint64_t)INT64_MAX;
    uint64_t u = 0;
    while (c->p < c->end && *c->p >= '0' && *c->p <= '9') {
        uint64_t d = (uint64_t)(*c->p - '0');
        if (u > (limit - d) / 10ULL) return 0;
        u = u * 10ULL + d;
        c->p++;
    }
    if (neg) {
        *out = (u == (uint64_t)INT64_MAX + 1ULL) ? INT64_MIN : -(int64_t)u;
    } else {
        *out = (int64_t)u;
    }
    return 1;
}

static int j_parse_bool(JsonCur *c, int *out) {
    j_skip_ws(c);
    if ((size_t)(c->end - c->p) >= 4u && memcmp(c->p, "true", 4u) == 0) {
        c->p += 4;
        *out = 1;
        return 1;
    }
    if ((size_t)(c->end - c->p) >= 5u && memcmp(c->p, "false", 5u) == 0) {
        c->p += 5;
        *out = 0;
        return 1;
    }
    return 0;
}

static int j_skip_value(JsonCur *c, int depth) {
    if (depth > 64) return 0;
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
            j_skip_ws(c);
            if (ch == '{') {
                if (c->p >= c->end || *c->p != '"') return 0;
                if (!j_skip_value(c, depth + 1)) return 0;
                j_skip_ws(c);
                if (c->p >= c->end || *c->p != ':') return 0;
                c->p++;
            }
            if (!j_skip_value(c, depth + 1)) return 0;
            j_skip_ws(c);
            if (c->p >= c->end) return 0;
            if (*c->p == ',') { c->p++; continue; }
            if (*c->p == close_ch) { c->p++; return 1; }
            return 0;
        }
    }
    const uint8_t *start = c->p;
    while (c->p < c->end) {
        uint8_t b = *c->p;
        if (b == ',' || b == '}' || b == ']' || b == ' ' || b == '\t' || b == '\r' || b == '\n') break;
        c->p++;
    }
    return c->p > start;
}

/* Decode UTF-8 ByteLevel string into raw bytes. Returns byte count (>=0), -1 if outside ByteLevel, -2 on OOM. */
static int32_t decode_bytelevel(const uint8_t *utf8, uint32_t utf8_len, const int16_t u2b[512],
                                uint8_t **out_buf, uint32_t *out_cap) {
    if (utf8_len > (uint32_t)INT32_MAX) return -2;
    if (utf8_len > *out_cap) {
        if (!ensure_u8_cap(out_buf, out_cap, utf8_len)) return -2;
    }
    uint32_t pos = 0;
    int32_t n = 0;
    while (pos < utf8_len) {
        uint32_t np;
        uint32_t cp = decode_utf8(utf8, pos, utf8_len, &np);
        pos = np;
        if (cp >= 512u || u2b[cp] < 0) return -1;
        (*out_buf)[n++] = (uint8_t)u2b[cp];
    }
    return n;
}

typedef struct {
    uint8_t *data;
    uint32_t len;
    uint32_t cap;
} ByteArena;

static inline int arena_push(ByteArena *a, const uint8_t *src, uint32_t n, uint32_t *off_out) {
    uint32_t need = 0;
    if (!checked_add_u32(a->len, n, &need)) return 0;
    if (need > a->cap) {
        uint32_t new_cap = a->cap ? a->cap : 65536u;
        while (new_cap < need) {
            if (new_cap > UINT32_MAX / 2u) {
                new_cap = need;
                break;
            }
            new_cap *= 2u;
        }
        uint8_t *tmp = (uint8_t *)halo_realloc(a->data, (size_t)new_cap);
        if (!tmp) return 0;
        a->data = tmp;
        a->cap = new_cap;
    }
    uint32_t off = a->len;
    if (n > 0u) memcpy(a->data + off, src, (size_t)n);
    a->len = need;
    *off_out = off;
    return 1;
}

typedef struct {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint8_t occupied;
    uint8_t seen_in_vocab;
} AddedSetSlot;

BpeEngine *bpe_create_from_json(
    const uint8_t *json_buf, size_t json_len,
    const uint8_t *st1, const uint8_t *st2, int32_t st2_len,
    int lexer_id, int ignore_merges, int eos_id, int append_eos, int max_length, int truncate
) {
    if (!json_buf || json_len == 0u || !st1 || !st2 || st2_len < 256) return NULL;
    for (int i = 0; i < 4352; i++) {
        if ((((uint32_t)st1[i] << 8) + 256u) > (uint32_t)st2_len) return NULL;
    }

    int16_t u2b[512];
    init_bytelevel_u2b(u2b);

    BpeEngine *e = (BpeEngine *)halo_calloc(1u, sizeof(BpeEngine));
    if (!e) return NULL;
    memcpy(e->st1, st1, 4352u);
    e->st2 = (uint8_t *)halo_malloc((size_t)st2_len);
    if (!e->st2) {
        free(e);
        return NULL;
    }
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

    ByteArena added_arena = {NULL, 0, 0};
    uint32_t *added_offs = NULL, *added_lens = NULL;
    int32_t *added_ids = NULL;
    AddedSetSlot *added_set = NULL;
    uint8_t *added_id_bits = NULL;

    ByteArena vocab_arena = {NULL, 0, 0};
    uint32_t *v_offs = NULL, *v_lens = NULL;
    int32_t *v_ids = NULL;

    uint64_t *m_pairs = NULL;
    int32_t *m_outs = NULL;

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
            if (slen == 12u && memcmp(sbuf, "added_tokens", 12u) == 0) {
                added_cur.p = cur.p;
                if (!j_skip_value(&cur, 0)) goto fail;
                added_cur.end = cur.p;
            } else if (slen == 5u && memcmp(sbuf, "model", 5u) == 0) {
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
                        if (slen == 5u && memcmp(sbuf, "vocab", 5u) == 0) {
                            vocab_cur.p = cur.p;
                            if (!j_skip_value(&cur, 0)) goto fail;
                            vocab_cur.end = cur.p;
                        } else if (slen == 6u && memcmp(sbuf, "merges", 6u) == 0) {
                            merges_cur.p = cur.p;
                            if (!j_skip_value(&cur, 0)) goto fail;
                            merges_cur.end = cur.p;
                        } else {
                            if (!j_skip_value(&cur, 0)) goto fail;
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
                if (!j_skip_value(&cur, 0)) goto fail;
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
    uint32_t num_added = 0, added_cap = 0;
    int32_t max_added_id = -1;
    int all_added_simple = 1;
    e->min_added_len = UINT32_MAX;

    if (added_cur.p && *added_cur.p == '[') {
        added_cur.p++;
        j_skip_ws(&added_cur);
        if (added_cur.p < added_cur.end && *added_cur.p != ']') {
            for (;;) {
                j_skip_ws(&added_cur);
                if (added_cur.p >= added_cur.end || *added_cur.p != '{') goto fail;
                added_cur.p++;
                int64_t tid = -1;
                uint32_t clen = 0;
                int has_content = 0;
                int f_lstrip = 0, f_rstrip = 0, f_single = 0, f_norm = 0;
                j_skip_ws(&added_cur);
                if (added_cur.p < added_cur.end && *added_cur.p != '}') {
                    for (;;) {
                        if (!j_parse_string(&added_cur, &sbuf, &slen, &scap)) goto fail;
                        j_skip_ws(&added_cur);
                        if (added_cur.p >= added_cur.end || *added_cur.p != ':') goto fail;
                        added_cur.p++;
                        if (slen == 2u && memcmp(sbuf, "id", 2u) == 0) {
                            if (!j_parse_int64(&added_cur, &tid)) goto fail;
                        } else if (slen == 7u && memcmp(sbuf, "content", 7u) == 0) {
                            if (!j_parse_string(&added_cur, &sbuf2, &clen, &scap2)) goto fail;
                            has_content = 1;
                        } else if (slen == 6u && memcmp(sbuf, "lstrip", 6u) == 0) {
                            if (!j_parse_bool(&added_cur, &f_lstrip)) goto fail;
                        } else if (slen == 6u && memcmp(sbuf, "rstrip", 6u) == 0) {
                            if (!j_parse_bool(&added_cur, &f_rstrip)) goto fail;
                        } else if (slen == 11u && memcmp(sbuf, "single_word", 11u) == 0) {
                            if (!j_parse_bool(&added_cur, &f_single)) goto fail;
                        } else if (slen == 10u && memcmp(sbuf, "normalized", 10u) == 0) {
                            if (!j_parse_bool(&added_cur, &f_norm)) goto fail;
                        } else {
                            if (!j_skip_value(&added_cur, 0)) goto fail;
                        }
                        j_skip_ws(&added_cur);
                        if (added_cur.p >= added_cur.end) goto fail;
                        if (*added_cur.p == ',') { added_cur.p++; continue; }
                        if (*added_cur.p == '}') { added_cur.p++; break; }
                        goto fail;
                    }
                } else if (added_cur.p < added_cur.end) {
                    added_cur.p++;
                }
                if (tid > INT32_MAX) goto fail;
                if (f_lstrip || f_rstrip || f_single || f_norm || !has_content || clen == 0u || tid < 0) {
                    all_added_simple = 0;
                }
                if (has_content && clen > 0u) {
                    if (num_added == (uint32_t)INT32_MAX) goto fail;
                    if (num_added == added_cap) {
                        if (added_cap > UINT32_MAX / 2u) goto fail;
                        uint32_t new_cap = added_cap ? added_cap * 2u : 128u;
                        uint32_t *new_offs = (uint32_t *)halo_realloc_array(added_offs, (size_t)new_cap, sizeof(uint32_t));
                        if (!new_offs) goto fail;
                        added_offs = new_offs;
                        uint32_t *new_lens = (uint32_t *)halo_realloc_array(added_lens, (size_t)new_cap, sizeof(uint32_t));
                        if (!new_lens) goto fail;
                        added_lens = new_lens;
                        int32_t *new_ids = (int32_t *)halo_realloc_array(added_ids, (size_t)new_cap, sizeof(int32_t));
                        if (!new_ids) goto fail;
                        added_ids = new_ids;
                        added_cap = new_cap;
                    }
                    uint32_t off = 0;
                    if (!arena_push(&added_arena, sbuf2, clen, &off)) goto fail;
                    added_offs[num_added] = off;
                    added_lens[num_added] = clen;
                    added_ids[num_added] = (int32_t)tid;
                    if (tid >= 0 && (int32_t)tid > max_added_id) max_added_id = (int32_t)tid;
                    if (clen < e->min_added_len) e->min_added_len = clen;
                    uint8_t fb = sbuf2[0];
                    if (!e->added_first[fb]) {
                        e->added_first[fb] = 1u;
                        if (e->num_added_fbytes < 4u) e->added_fbytes[e->num_added_fbytes] = fb;
                        e->num_added_fbytes++;
                    }
                    if (clen == 1u) {
                        e->added_b1[fb >> 3] |= (uint8_t)(1u << (fb & 7u));
                    } else {
                        uint32_t pair = ((uint32_t)fb << 8) | (uint32_t)sbuf2[1];
                        e->added_b2[pair >> 3] |= (uint8_t)(1u << (pair & 7u));
                    }
                    num_added++;
                }
                j_skip_ws(&added_cur);
                if (added_cur.p >= added_cur.end) goto fail;
                if (*added_cur.p == ',') { added_cur.p++; continue; }
                if (*added_cur.p == ']') { added_cur.p++; break; }
                goto fail;
            }
        }
    }
    /* Transfer ownership of added_* arrays to engine e (null locals so fail: never double-frees). */
    e->added_arena = added_arena.data; added_arena.data = NULL;
    e->added_offs = added_offs; added_offs = NULL;
    e->added_lens = added_lens; added_lens = NULL;
    e->added_ids = added_ids; added_ids = NULL;
    e->num_added = num_added;

    /* Build a hash set of added token strings to detect duplicates and compute exact union vocab size. */
    uint32_t added_set_mask = 0;
    int32_t distinct_added = 0;
    if (num_added > 0u) {
        if (num_added > (1u << 29)) goto fail;
        uint32_t asize = 1u;
        while (asize < num_added * 2u) asize <<= 1;
        added_set_mask = asize - 1u;
        added_set = (AddedSetSlot *)halo_calloc_array((size_t)asize, sizeof(AddedSetSlot));
        if (!added_set) goto fail;
        for (uint32_t i = 0; i < num_added; i++) {
            const uint8_t *ap = e->added_arena + e->added_offs[i];
            uint32_t al = e->added_lens[i];
            uint64_t ah = hash_bytes(ap, al);
            uint32_t idx = (uint32_t)ah & added_set_mask;
            int dup = 0;
            while (added_set[idx].occupied) {
                if (added_set[idx].hash == ah && added_set[idx].len == al &&
                    memcmp(e->added_arena + added_set[idx].off, ap, (size_t)al) == 0) {
                    dup = 1;
                    break;
                }
                idx = (idx + 1u) & added_set_mask;
            }
            if (dup) {
                all_added_simple = 0;
            } else {
                added_set[idx].hash = ah;
                added_set[idx].off = e->added_offs[i];
                added_set[idx].len = al;
                added_set[idx].occupied = 1u;
                added_set[idx].seen_in_vocab = 0u;
                distinct_added++;
            }
        }
    }
    e->all_added_simple = all_added_simple;

    uint32_t added_id_lim = (max_added_id >= 0) ? ((uint32_t)max_added_id + 1u) : 0u;
    if (added_id_lim > 0u && added_id_lim <= 4000000u) {
        size_t bit_bytes = ((size_t)added_id_lim + 7u) >> 3;
        added_id_bits = (uint8_t *)halo_calloc(bit_bytes, 1u);
        if (!added_id_bits) goto fail;
        for (uint32_t i = 0; i < num_added; i++) {
            int32_t id = e->added_ids[i];
            if (id >= 0 && (uint32_t)id < added_id_lim) {
                added_id_bits[(uint32_t)id >> 3] |= (uint8_t)(1u << ((uint32_t)id & 7u));
            }
        }
    }

    /* 2. Parse model.vocab */
    vocab_arena.cap = 1u << 20;
    vocab_arena.data = (uint8_t *)halo_malloc((size_t)vocab_arena.cap);
    uint32_t vcap = 131072u, nv = 0;
    int32_t base_vocab_entries = 0, added_in_vocab = 0;
    v_offs = (uint32_t *)halo_malloc_array((size_t)vcap, sizeof(uint32_t));
    v_lens = (uint32_t *)halo_malloc_array((size_t)vcap, sizeof(uint32_t));
    v_ids  = (int32_t *)halo_malloc_array((size_t)vcap, sizeof(int32_t));
    if (!vocab_arena.data || !v_offs || !v_lens || !v_ids) goto fail;

    if (*vocab_cur.p != '{') goto fail;
    vocab_cur.p++;
    j_skip_ws(&vocab_cur);
    if (vocab_cur.p < vocab_cur.end && *vocab_cur.p != '}') {
        for (;;) {
            if (!j_parse_string(&vocab_cur, &sbuf, &slen, &scap)) goto fail;
            j_skip_ws(&vocab_cur);
            if (vocab_cur.p >= vocab_cur.end || *vocab_cur.p != ':') goto fail;
            vocab_cur.p++;
            int64_t vid;
            if (!j_parse_int64(&vocab_cur, &vid)) goto fail;

            if (base_vocab_entries == INT32_MAX) goto fail;
            base_vocab_entries++;
            if (added_set && slen > 0u && slen >= e->min_added_len && e->added_first[sbuf[0]]) {
                uint64_t ah = hash_bytes(sbuf, slen);
                uint32_t idx = (uint32_t)ah & added_set_mask;
                while (added_set[idx].occupied) {
                    if (added_set[idx].hash == ah && added_set[idx].len == slen &&
                        memcmp(e->added_arena + added_set[idx].off, sbuf, (size_t)slen) == 0) {
                        if (!added_set[idx].seen_in_vocab) {
                            added_set[idx].seen_in_vocab = 1u;
                            added_in_vocab++;
                        }
                        break;
                    }
                    idx = (idx + 1u) & added_set_mask;
                }
            }

            int is_added = (added_id_bits && vid >= 0 && (uint64_t)vid < (uint64_t)added_id_lim &&
                            (added_id_bits[(uint32_t)vid >> 3] & (1u << ((uint32_t)vid & 7u))));
            int32_t blen = decode_bytelevel(sbuf, slen, u2b, &blbuf, &blcap);
            if (blen == -2) goto fail;
            if (blen > 0) {
                if (blen > 255 || vid < 0 || vid >= (1LL << 24)) goto fail;
                if (nv == (1u << 29)) goto fail;
                if (nv == vcap) {
                    if (vcap > UINT32_MAX / 2u) goto fail;
                    uint32_t new_vcap = vcap * 2u;
                    uint32_t *new_offs = (uint32_t *)halo_realloc_array(v_offs, (size_t)new_vcap, sizeof(uint32_t));
                    if (!new_offs) goto fail;
                    v_offs = new_offs;
                    uint32_t *new_lens = (uint32_t *)halo_realloc_array(v_lens, (size_t)new_vcap, sizeof(uint32_t));
                    if (!new_lens) goto fail;
                    v_lens = new_lens;
                    int32_t *new_ids = (int32_t *)halo_realloc_array(v_ids, (size_t)new_vcap, sizeof(int32_t));
                    if (!new_ids) goto fail;
                    v_ids = new_ids;
                    vcap = new_vcap;
                }
                uint32_t off = 0;
                if (!arena_push(&vocab_arena, blbuf, (uint32_t)blen, &off)) goto fail;
                v_offs[nv] = off;
                v_lens[nv] = (uint32_t)blen;
                v_ids[nv] = (int32_t)vid;
                if (blen == 1 && (!is_added || e->byte_id[blbuf[0]] < 0)) e->byte_id[blbuf[0]] = (int32_t)vid;
                nv++;
            }
            j_skip_ws(&vocab_cur);
            if (vocab_cur.p >= vocab_cur.end) goto fail;
            if (*vocab_cur.p == ',') { vocab_cur.p++; continue; }
            if (*vocab_cur.p == '}') { vocab_cur.p++; break; }
            goto fail;
        }
    }
    free(added_id_bits); added_id_bits = NULL;
    free(added_set); added_set = NULL;

    e->base_vocab_size = base_vocab_entries;
    e->total_vocab_size = base_vocab_entries + (distinct_added - added_in_vocab);

    /* Ensure all 256 single-byte tokens exist in vocab */
    for (int i = 0; i < 256; i++) {
        if (e->byte_id[i] < 0) goto fail;
    }

    e->arena = vocab_arena.data;
    e->arena_len = vocab_arena.len;
    vocab_arena.data = NULL;

    uint32_t vsize = 1u;
    uint32_t vtarget = (nv > 0u ? nv : 1u) * 2u;
    while (vsize < vtarget) vsize <<= 1;
    e->vocab_mask = vsize - 1u;
    e->vocab = (VocabSlot *)halo_calloc_array((size_t)vsize, sizeof(VocabSlot));
    if (!e->vocab) goto fail;
    for (uint32_t i = 0; i < nv; i++) {
        uint32_t vl = v_lens[i];
        const uint8_t *vp = e->arena + v_offs[i];
        uint64_t kh, h;
        if (vl <= 8u) {
            kh = pack_short_key(vp, vl);
            h = hash_short_key(kh, vl);
        } else {
            h = hash_bytes(vp, vl);
            kh = h;
        }
        uint32_t idx = (uint32_t)h & e->vocab_mask;
        while (e->vocab[idx].id_len != 0u) idx = (idx + 1u) & e->vocab_mask;
        e->vocab[idx].key_or_hash = kh;
        e->vocab[idx].off = v_offs[i];
        e->vocab[idx].id_len = ((uint32_t)v_ids[i] << 8) | vl;
    }
    free(v_offs); free(v_lens); free(v_ids);
    v_offs = NULL; v_lens = NULL; v_ids = NULL;

    /* 3. Parse model.merges (supports both ["a", "b"] and "a b" formats) */
    uint32_t mcap = 262144u, nm = 0;
    m_pairs = (uint64_t *)halo_malloc_array((size_t)mcap, sizeof(uint64_t));
    m_outs  = (int32_t *)halo_malloc_array((size_t)mcap, sizeof(int32_t));
    if (!m_pairs || !m_outs) goto fail;

    if (merges_cur.p && *merges_cur.p == '[') {
        merges_cur.p++;
        j_skip_ws(&merges_cur);
        if (merges_cur.p < merges_cur.end && *merges_cur.p != ']') {
            for (;;) {
                j_skip_ws(&merges_cur);
                if (merges_cur.p >= merges_cur.end) goto fail;
                if (*merges_cur.p == '[') {
                    merges_cur.p++;
                    if (!j_parse_string(&merges_cur, &sbuf, &slen, &scap)) goto fail;
                    j_skip_ws(&merges_cur);
                    if (merges_cur.p >= merges_cur.end || *merges_cur.p != ',') goto fail;
                    merges_cur.p++;
                    if (!j_parse_string(&merges_cur, &sbuf2, &slen2, &scap2)) goto fail;
                    j_skip_ws(&merges_cur);
                    if (merges_cur.p >= merges_cur.end || *merges_cur.p != ']') goto fail;
                    merges_cur.p++;
                } else if (*merges_cur.p == '"') {
                    if (!j_parse_string(&merges_cur, &sbuf, &slen, &scap)) goto fail;
                    const uint8_t *sp = (const uint8_t *)memchr(sbuf, ' ', (size_t)slen);
                    if (!sp) goto fail;
                    uint32_t l1 = (uint32_t)(sp - sbuf);
                    uint32_t l2 = slen - l1 - 1u;
                    if (!ensure_u8_cap(&sbuf2, &scap2, l2)) goto fail;
                    if (l2 > 0u) memcpy(sbuf2, sp + 1, (size_t)l2);
                    slen = l1;
                    slen2 = l2;
                } else {
                    goto fail;
                }
                int32_t la = decode_bytelevel(sbuf, slen, u2b, &blbuf, &blcap);
                int32_t lb = decode_bytelevel(sbuf2, slen2, u2b, &blbuf2, &blcap2);
                if (la < 0 || lb < 0) goto fail;
                uint32_t lab = 0;
                if (!checked_add_u32((uint32_t)la, (uint32_t)lb, &lab)) goto fail;
                if (!ensure_u8_cap(&joinbuf, &joincap, lab)) goto fail;
                if (la > 0) memcpy(joinbuf, blbuf, (size_t)la);
                if (lb > 0) memcpy(joinbuf + la, blbuf2, (size_t)lb);
                int32_t ida = vocab_lookup_any(e, blbuf, (uint32_t)la);
                int32_t idb = vocab_lookup_any(e, blbuf2, (uint32_t)lb);
                int32_t idm = vocab_lookup_any(e, joinbuf, lab);
                if (ida < 0 || idb < 0 || idm < 0) goto fail;
                if (nm == (1u << 29)) goto fail;
                if (nm == mcap) {
                    if (mcap > UINT32_MAX / 2u) goto fail;
                    uint32_t new_mcap = mcap * 2u;
                    uint64_t *new_pairs = (uint64_t *)halo_realloc_array(m_pairs, (size_t)new_mcap, sizeof(uint64_t));
                    if (!new_pairs) goto fail;
                    m_pairs = new_pairs;
                    int32_t *new_outs = (int32_t *)halo_realloc_array(m_outs, (size_t)new_mcap, sizeof(int32_t));
                    if (!new_outs) goto fail;
                    m_outs = new_outs;
                    mcap = new_mcap;
                }
                m_pairs[nm] = ((uint64_t)(uint32_t)ida << 32) | (uint32_t)idb;
                m_outs[nm] = idm;
                nm++;

                j_skip_ws(&merges_cur);
                if (merges_cur.p >= merges_cur.end) goto fail;
                if (*merges_cur.p == ',') { merges_cur.p++; continue; }
                if (*merges_cur.p == ']') { merges_cur.p++; break; }
                goto fail;
            }
        }
    }

    uint32_t msize = 1u;
    uint32_t mtarget = (nm > 0u ? nm : 1u) * 2u;
    while (msize < mtarget) msize <<= 1;
    e->merge_mask = msize - 1u;
    e->merges = (MergeSlot *)halo_malloc_array((size_t)msize, sizeof(MergeSlot));
    if (!e->merges) goto fail;
    for (uint32_t i = 0; i < msize; i++) e->merges[i].pair = UINT64_MAX;
    for (uint32_t i = 0; i < nm; i++) {
        uint64_t key = m_pairs[i];
        uint32_t idx = (uint32_t)mix64(key) & e->merge_mask;
        while (e->merges[idx].pair != UINT64_MAX && e->merges[idx].pair != key) {
            idx = (idx + 1u) & e->merge_mask;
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

fail:
    free(m_pairs); free(m_outs);
    free(added_id_bits);
    free(added_set);
    free(vocab_arena.data);
    free(v_offs); free(v_lens); free(v_ids);
    free(added_arena.data); free(added_offs); free(added_lens); free(added_ids);
    free(sbuf); free(sbuf2); free(blbuf); free(blbuf2); free(joinbuf);
    free(e->added_arena); free(e->added_offs); free(e->added_lens); free(e->added_ids);
    free(e->arena); free(e->vocab); free(e->merges); free(e->st2);
    free(e);
    return NULL;
}

void bpe_destroy(BpeEngine *e) {
    if (!e) return;
    free(e->arena); free(e->vocab); free(e->merges); free(e->st2);
    free(e->added_arena); free(e->added_offs); free(e->added_lens); free(e->added_ids);
    free(e);
}

void bpe_set_config(BpeEngine *e, int eos_id, int append_eos, int max_length, int truncate) {
    if (!e) return;
    e->eos_id = eos_id;
    e->append_eos = append_eos;
    e->max_length = max_length;
    e->truncate = truncate;
}

void bpe_get_vocab_counts(const BpeEngine *e, int32_t *base_out, int32_t *total_out, int32_t *added_out) {
    if (!e) {
        if (base_out) *base_out = 0;
        if (total_out) *total_out = 0;
        if (added_out) *added_out = 0;
        return;
    }
    if (base_out) *base_out = e->base_vocab_size;
    if (total_out) *total_out = e->total_vocab_size;
    if (added_out) *added_out = (int32_t)e->num_added;
}

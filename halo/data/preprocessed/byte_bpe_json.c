#include "byte_bpe_common.h"

/*
 * Direct C99 tokenizer.json loader: parses added_tokens, model.vocab, and model.merges
 * without Python/JSON intermediate objects, and computes exact base/total vocab counts.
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

static int j_parse_bool(JsonCur *c, int *out) {
    j_skip_ws(c);
    if (c->p + 4 <= c->end && memcmp(c->p, "true", 4) == 0) {
        c->p += 4;
        *out = 1;
        return 1;
    }
    if (c->p + 5 <= c->end && memcmp(c->p, "false", 5) == 0) {
        c->p += 5;
        *out = 0;
        return 1;
    }
    return 0;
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
                if (!j_skip_value(c)) return 0;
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
    int all_added_simple = 1;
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
                int f_lstrip = 0, f_rstrip = 0, f_single = 0, f_norm = 0;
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
                        } else if (slen == 6 && memcmp(sbuf, "lstrip", 6) == 0) {
                            if (!j_parse_bool(&added_cur, &f_lstrip)) goto fail_added;
                        } else if (slen == 6 && memcmp(sbuf, "rstrip", 6) == 0) {
                            if (!j_parse_bool(&added_cur, &f_rstrip)) goto fail_added;
                        } else if (slen == 11 && memcmp(sbuf, "single_word", 11) == 0) {
                            if (!j_parse_bool(&added_cur, &f_single)) goto fail_added;
                        } else if (slen == 10 && memcmp(sbuf, "normalized", 10) == 0) {
                            if (!j_parse_bool(&added_cur, &f_norm)) goto fail_added;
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
                if (f_lstrip || f_rstrip || f_single || f_norm || !has_content || clen == 0 || tid < 0) {
                    all_added_simple = 0;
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
                    uint8_t fb = sbuf2[0];
                    if (!e->added_first[fb]) {
                        e->added_first[fb] = 1;
                        if (e->num_added_fbytes < 4) e->added_fbytes[e->num_added_fbytes] = fb;
                        e->num_added_fbytes++;
                    }
                    if (clen == 1) {
                        e->added_b1[fb >> 3] |= (uint8_t)(1u << (fb & 7));
                    } else {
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
    e->added_ids = added_ids;
    e->num_added = num_added;

    /* Build a hash set of added token strings to detect duplicates and compute exact union vocab size. */
    AddedSetSlot *added_set = NULL;
    uint32_t added_set_mask = 0;
    int32_t distinct_added = 0;
    if (num_added > 0) {
        uint32_t asize = 1;
        while (asize < num_added * 2u) asize <<= 1;
        added_set_mask = asize - 1u;
        added_set = (AddedSetSlot *)calloc(asize, sizeof(AddedSetSlot));
        for (uint32_t i = 0; i < num_added; i++) {
            const uint8_t *ap = e->added_arena + added_offs[i];
            uint32_t al = added_lens[i];
            uint64_t ah = hash_bytes(ap, al);
            uint32_t idx = (uint32_t)ah & added_set_mask;
            int dup = 0;
            while (added_set[idx].occupied) {
                if (added_set[idx].hash == ah && added_set[idx].len == al &&
                    memcmp(e->added_arena + added_set[idx].off, ap, al) == 0) {
                    dup = 1;
                    break;
                }
                idx = (idx + 1u) & added_set_mask;
            }
            if (dup) {
                all_added_simple = 0;
            } else {
                added_set[idx].hash = ah;
                added_set[idx].off = added_offs[i];
                added_set[idx].len = al;
                added_set[idx].occupied = 1;
                added_set[idx].seen_in_vocab = 0;
                distinct_added++;
            }
        }
    }
    e->all_added_simple = all_added_simple;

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

    /* 2. Parse model.vocab */
    ByteArena vocab_arena = {NULL, 0, 1u << 20};
    vocab_arena.data = (uint8_t *)malloc(vocab_arena.cap);
    uint32_t vcap = 131072, nv = 0;
    int32_t base_vocab_entries = 0, added_in_vocab = 0;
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

            base_vocab_entries++;
            if (added_set && slen >= e->min_added_len && e->added_first[sbuf[0]]) {
                uint64_t ah = hash_bytes(sbuf, slen);
                uint32_t idx = (uint32_t)ah & added_set_mask;
                while (added_set[idx].occupied) {
                    if (added_set[idx].hash == ah && added_set[idx].len == slen &&
                        memcmp(e->added_arena + added_set[idx].off, sbuf, slen) == 0) {
                        if (!added_set[idx].seen_in_vocab) {
                            added_set[idx].seen_in_vocab = 1;
                            added_in_vocab++;
                        }
                        break;
                    }
                    idx = (idx + 1u) & added_set_mask;
                }
            }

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
    free(added_id_bits); added_id_bits = NULL;
    free(added_set); added_set = NULL;

    e->base_vocab_size = base_vocab_entries;
    e->total_vocab_size = base_vocab_entries + (distinct_added - added_in_vocab);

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
    free(added_set);
    free(vocab_arena.data);
    free(v_offs); free(v_lens); free(v_ids);
fail_added:
    free(e->added_arena); free(e->added_offs); free(e->added_lens); free(e->added_ids);
fail:
    free(sbuf); free(sbuf2); free(blbuf); free(blbuf2); free(joinbuf);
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
        *base_out = 0;
        *total_out = 0;
        *added_out = 0;
        return;
    }
    *base_out = e->base_vocab_size;
    *total_out = e->total_vocab_size;
    *added_out = (int32_t)e->num_added;
}

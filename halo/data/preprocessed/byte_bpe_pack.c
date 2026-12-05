#include "byte_bpe_common.h"

#include <pthread.h>

/*
 * Exact TRL Best-Fit Decreasing (BFD / bfd_split) sequence packing and zero-copy Arrow chunk view export.
 * All allocations, arithmetic, and thread spawns are checked with clean teardown on failure.
 */

#ifdef HALO_FAULT_INJECT
static inline int halo_pthread_create_pack(pthread_t *thread, const pthread_attr_t *attr,
                                           void *(*start_routine)(void *), void *arg) {
    if (halo_fi_should_fail_pthread()) return EAGAIN;
    return pthread_create(thread, attr, start_routine, arg);
}
#else
static inline int halo_pthread_create_pack(pthread_t *thread, const pthread_attr_t *attr,
                                           void *(*start_routine)(void *), void *arg) {
    return pthread_create(thread, attr, start_routine, arg);
}
#endif

static void free_packed_batch(PackedBatch *pb) {
    if (!pb) return;
    free(pb->values);
    free(pb->offsets);
    free(pb->seq_len_values);
    free(pb->seq_len_offsets);
    memset(pb, 0, sizeof(*pb));
}

int pack_bfd_one_batch(const int32_t *in_vals, const int32_t *in_offs, int32_t num_rows,
                       int32_t seq_length, int split_overflow, PackedBatch *out) {
    if (!out || !in_offs || num_rows < 0 || seq_length <= 0 || seq_length > (1 << 29)) return 0;
    memset(out, 0, sizeof(*out));

    int64_t max_frags64 = (int64_t)num_rows;
    if (split_overflow) {
        int64_t tot_f = 0;
        for (int32_t i = 0; i < num_rows; i++) {
            int64_t l = (int64_t)in_offs[i + 1] - (int64_t)in_offs[i];
            if (l < 0) return 0;
            if (l > 0) {
                int64_t parts = (l + (int64_t)seq_length - 1) / (int64_t)seq_length;
                if (tot_f > (int64_t)INT32_MAX - parts) return 0;
                tot_f += parts;
            }
        }
        max_frags64 = tot_f;
    } else {
        for (int32_t i = 0; i < num_rows; i++) {
            if (in_offs[i + 1] < in_offs[i]) return 0;
        }
    }
    if (max_frags64 == 0) {
        out->offsets = (int32_t *)halo_calloc(1u, sizeof(int32_t));
        out->seq_len_offsets = (int32_t *)halo_calloc(1u, sizeof(int32_t));
        if (!out->offsets || !out->seq_len_offsets) {
            free_packed_batch(out);
            return 0;
        }
        return 1;
    }

    int32_t max_frags = (int32_t)max_frags64;
    int32_t *frag_off = (int32_t *)halo_malloc_array((size_t)max_frags, sizeof(int32_t));
    int32_t *frag_len = (int32_t *)halo_malloc_array((size_t)max_frags, sizeof(int32_t));
    if (!frag_off || !frag_len) {
        free(frag_off);
        free(frag_len);
        return 0;
    }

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
        free(frag_off);
        free(frag_len);
        out->offsets = (int32_t *)halo_calloc(1u, sizeof(int32_t));
        out->seq_len_offsets = (int32_t *)halo_calloc(1u, sizeof(int32_t));
        if (!out->offsets || !out->seq_len_offsets) {
            free_packed_batch(out);
            return 0;
        }
        return 1;
    }
    if (!in_vals) {
        free(frag_off);
        free(frag_len);
        return 0;
    }

    int32_t *counts = NULL;
    int32_t *order = NULL;
    int32_t *tree = NULL;
    int32_t *q_head = NULL;
    int32_t *q_tail = NULL;
    int32_t *bin_qnext = NULL;
    int32_t *bin_fhead = NULL;
    int32_t *bin_ftail = NULL;
    int32_t *bin_len = NULL;
    int32_t *frag_next = NULL;

    counts = (int32_t *)halo_calloc_array((size_t)seq_length + 2u, sizeof(int32_t));
    order = (int32_t *)halo_malloc_array((size_t)nfrags, sizeof(int32_t));
    if (!counts || !order) goto fail;

    for (int32_t i = 0; i < nfrags; i++) counts[frag_len[i]]++;
    int32_t acc = 0;
    for (int32_t l = seq_length; l >= 1; l--) {
        int32_t c = counts[l];
        counts[l] = acc;
        acc += c;
    }
    for (int32_t i = 0; i < nfrags; i++) {
        order[counts[frag_len[i]]++] = i;
    }
    free(counts);
    counts = NULL;

    int32_t tree_size = 1;
    while (tree_size < seq_length) tree_size <<= 1;
    tree = (int32_t *)halo_calloc_array((size_t)tree_size * 2u, sizeof(int32_t));
    q_head = (int32_t *)halo_malloc_array((size_t)seq_length + 1u, sizeof(int32_t));
    q_tail = (int32_t *)halo_malloc_array((size_t)seq_length + 1u, sizeof(int32_t));
    bin_qnext = (int32_t *)halo_malloc_array((size_t)nfrags, sizeof(int32_t));
    bin_fhead = (int32_t *)halo_malloc_array((size_t)nfrags, sizeof(int32_t));
    bin_ftail = (int32_t *)halo_malloc_array((size_t)nfrags, sizeof(int32_t));
    bin_len = (int32_t *)halo_malloc_array((size_t)nfrags, sizeof(int32_t));
    frag_next = (int32_t *)halo_malloc_array((size_t)nfrags, sizeof(int32_t));
    if (!tree || !q_head || !q_tail || !bin_qnext || !bin_fhead || !bin_ftail || !bin_len || !frag_next) {
        goto fail;
    }

    {
        int32_t idx = tree_size + seq_length - 1;
        tree[idx] = seq_length;
        while (idx > 1) {
            idx >>= 1;
            int32_t l = tree[idx << 1], r = tree[(idx << 1) + 1];
            tree[idx] = l >= r ? l : r;
        }
    }

    for (int32_t s = 0; s <= seq_length; s++) { q_head[s] = -1; q_tail[s] = -1; }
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

    int64_t total_toks64 = 0;
    for (int32_t b = 0; b < nbins; b++) {
        total_toks64 += (int64_t)bin_len[b];
        if (total_toks64 > INT32_MAX) goto fail;
    }
    int32_t total_toks = (int32_t)total_toks64;
    if (nbins == INT32_MAX) goto fail;

    out->values = (int32_t *)halo_malloc_array(total_toks > 0 ? (size_t)total_toks : 1u, sizeof(int32_t));
    out->offsets = (int32_t *)halo_malloc_array((size_t)nbins + 1u, sizeof(int32_t));
    out->seq_len_values = (int32_t *)halo_malloc_array(nfrags > 0 ? (size_t)nfrags : 1u, sizeof(int32_t));
    out->seq_len_offsets = (int32_t *)halo_malloc_array((size_t)nbins + 1u, sizeof(int32_t));
    if (!out->values || !out->offsets || !out->seq_len_values || !out->seq_len_offsets) goto fail;

    out->num_packed_rows = nbins;
    out->total_tokens = total_toks;
    out->total_seqs = nfrags;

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
    return 1;

fail:
    free_packed_batch(out);
    free(counts); free(frag_off); free(frag_len); free(order); free(tree);
    free(q_head); free(q_tail); free(bin_qnext);
    free(bin_fhead); free(bin_ftail); free(bin_len); free(frag_next);
    return 0;
}

/* Zero-copy chunk view and totals export */

int32_t bpe_job_status(const BatchJobOut *job) {
    return job ? job->status : -1;
}

int32_t bpe_get_num_chunks(const BatchJobOut *job) {
    return job ? job->num_chunks : 0;
}

void bpe_get_unpacked_totals(const BatchJobOut *job, int64_t *tot_valid_rows, int64_t *tot_tokens) {
    if (!job || !tot_valid_rows || !tot_tokens) return;
    int64_t r = 0, t = 0;
    for (int32_t c = 0; c < job->num_chunks; c++) {
        r += job->results[c].valid_rows;
        t += job->results[c].total_tokens;
    }
    *tot_valid_rows = r;
    *tot_tokens = t;
}

void bpe_get_unpacked_chunk_views(const BatchJobOut *job, BpeUnpackedChunkView *out) {
    if (!job || !out) return;
    for (int32_t c = 0; c < job->num_chunks; c++) {
        const ChunkResult *cr = &job->results[c];
        out[c].values = cr->values;
        out[c].offsets = cr->offsets;
        out[c].num_rows = cr->valid_rows;
        out[c].total_tokens = cr->total_tokens;
    }
}

void bpe_get_packed_totals(const BatchJobOut *job, int64_t *tot_rows, int64_t *tot_toks, int64_t *tot_seqs) {
    if (!job || !tot_rows || !tot_toks || !tot_seqs) return;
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

void bpe_get_packed_chunk_views(const BatchJobOut *job, BpePackedChunkView *out) {
    if (!job || !out) return;
    for (int32_t c = 0; c < job->num_chunks; c++) {
        const PackedBatch *pb = &job->results[c].packed;
        out[c].values = pb->values;
        out[c].offsets = pb->offsets;
        out[c].seq_len_values = pb->seq_len_values;
        out[c].seq_len_offsets = pb->seq_len_offsets;
        out[c].num_rows = pb->num_packed_rows;
        out[c].total_tokens = pb->total_tokens;
        out[c].total_seqs = pb->total_seqs;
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
    volatile int32_t failed;
    PackedBatch *batches;
} PackJobCtx;

static void *pack_worker_main(void *arg) {
    PackJobCtx *ctx = (PackJobCtx *)arg;
    for (;;) {
        if (__atomic_load_n(&ctx->failed, __ATOMIC_ACQUIRE)) break;
        int32_t bid = __atomic_fetch_add(&ctx->next_batch, 1, __ATOMIC_RELAXED);
        if (bid >= ctx->num_batches) break;
        int64_t r0_64 = (int64_t)bid * (int64_t)ctx->batch_rows;
        int64_t r1_64 = r0_64 + (int64_t)ctx->batch_rows;
        if (r1_64 > (int64_t)ctx->total_rows) r1_64 = (int64_t)ctx->total_rows;
        int32_t r0 = (int32_t)r0_64;
        int32_t nr = (int32_t)(r1_64 - r0_64);
        int64_t base_v = ctx->in_offs64 ? ctx->in_offs64[r0] : (int64_t)ctx->in_offs32[r0];
        if (base_v < 0) {
            __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
            break;
        }
        int32_t *rel_offs = (int32_t *)halo_malloc_array((size_t)nr + 1u, sizeof(int32_t));
        if (!rel_offs) {
            __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
            break;
        }
        int ok = 1;
        for (int32_t i = 0; i <= nr; i++) {
            int64_t ov = ctx->in_offs64 ? ctx->in_offs64[r0 + i] : (int64_t)ctx->in_offs32[r0 + i];
            if (ov < base_v || ov - base_v > INT32_MAX) {
                ok = 0;
                break;
            }
            rel_offs[i] = (int32_t)(ov - base_v);
        }
        if (!ok || !pack_bfd_one_batch(ctx->in_vals ? (ctx->in_vals + base_v) : NULL, rel_offs, nr,
                                       ctx->seq_length, ctx->split_overflow, &ctx->batches[bid])) {
            free(rel_offs);
            __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);
            break;
        }
        free(rel_offs);
    }
    return NULL;
}

BatchJobOut *bpe_pack_filtered_mt(
    const int32_t *in_vals, const int64_t *in_offs64, const int32_t *in_offs32,
    int32_t total_rows, int32_t batch_rows, int num_threads, int32_t seq_length, int split_overflow
) {
    if (total_rows < 0 || batch_rows <= 0 || seq_length <= 0 || seq_length > (1 << 29)) return NULL;
    if (total_rows > 0 && !in_offs64 && !in_offs32) return NULL;
    int64_t nb64 = (total_rows == 0) ? 0 : (((int64_t)total_rows + (int64_t)batch_rows - 1) / (int64_t)batch_rows);
    if (nb64 > INT32_MAX) return NULL;
    int32_t num_batches = (int32_t)nb64;
    if (num_threads < 1) num_threads = 1;
    if (num_batches > 0 && num_threads > num_batches) num_threads = num_batches;

    PackedBatch *batches = (PackedBatch *)halo_calloc_array(num_batches > 0 ? (size_t)num_batches : 1u,
                                                            sizeof(PackedBatch));
    if (!batches) return NULL;

    PackJobCtx ctx = {
        in_vals, in_offs64, in_offs32, total_rows, batch_rows, num_batches, seq_length, split_overflow, 0, 0, batches
    };
    if (num_batches > 0) {
        if (num_threads == 1 || num_batches == 1) {
            pack_worker_main(&ctx);
        } else {
            pthread_t *threads = (pthread_t *)halo_malloc_array((size_t)num_threads, sizeof(pthread_t));
            if (!threads) {
                pack_worker_main(&ctx);
            } else {
                int created = 0;
                for (int t = 0; t < num_threads; t++) {
                    if (halo_pthread_create_pack(&threads[created], NULL, pack_worker_main, &ctx) == 0) {
                        created++;
                    } else {
                        break;
                    }
                }
                if (created < num_threads) {
                    pack_worker_main(&ctx);
                }
                for (int t = 0; t < created; t++) {
                    pthread_join(threads[t], NULL);
                }
                free(threads);
            }
        }
    }

    if (__atomic_load_n(&ctx.failed, __ATOMIC_ACQUIRE)) {
        for (int32_t b = 0; b < num_batches; b++) free_packed_batch(&batches[b]);
        free(batches);
        return NULL;
    }

    BatchJobOut *out = (BatchJobOut *)halo_malloc(sizeof(BatchJobOut));
    ChunkResult *results = (ChunkResult *)halo_calloc_array(num_batches > 0 ? (size_t)num_batches : 1u,
                                                            sizeof(ChunkResult));
    if (!out || !results) {
        free(out);
        free(results);
        for (int32_t b = 0; b < num_batches; b++) free_packed_batch(&batches[b]);
        free(batches);
        return NULL;
    }
    out->num_chunks = num_batches;
    out->chunk_rows = batch_rows;
    out->status = 0;
    out->results = results;
    for (int32_t b = 0; b < num_batches; b++) {
        out->results[b].packed = batches[b];
        out->results[b].is_packed = 1;
    }
    free(batches);
    return out;
}

#include "byte_bpe_common.h"

#include <pthread.h>

/*
 * Exact TRL Best-Fit Decreasing (BFD / bfd_split) sequence packing and zero-copy Arrow chunk view export.
 */

void pack_bfd_one_batch(const int32_t *in_vals, const int32_t *in_offs, int32_t num_rows,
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

/* Zero-copy chunk view and totals export */

int32_t bpe_get_num_chunks(const BatchJobOut *job) {
    return job ? job->num_chunks : 0;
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

void bpe_get_unpacked_chunk_views(const BatchJobOut *job, BpeUnpackedChunkView *out) {
    for (int32_t c = 0; c < job->num_chunks; c++) {
        const ChunkResult *cr = &job->results[c];
        out[c].values = cr->values;
        out[c].offsets = cr->offsets;
        out[c].num_rows = cr->valid_rows;
        out[c].total_tokens = cr->total_tokens;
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

void bpe_get_packed_chunk_views(const BatchJobOut *job, BpePackedChunkView *out) {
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

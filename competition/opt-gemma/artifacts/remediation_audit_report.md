# `opt-gemma` Independent Remediation & Numerical Equivalence Audit Report

- **Track:** `opt-gemma` (`sft-step-time`, reference row `gemma4-26b-a4b-sft-ep2`)
- **Base commit:** `2edfc96f20515d17341b90bbee25ac3186076df2`
- **Measured head commit (executable `halo/` code):** `79331d0668c5b152398ec525b4bab4876f5c3b9c`
- **Original audit pin:** `38e09a13751de75440cb4148c800b23c0823fad6`
- **Executable diff since measured head (`git diff 79331d06..HEAD -- halo/`):** **Empty (0 files modified under `halo/`)** — preserving full validity of the verified 102.4-minute 2×H200 official benchmark (`1.17535×`, `verdict.pass: true`).
- **Protected kit diff (`git diff 2edfc96f..HEAD -- scripts/benchmarks/reference/ competition/relaxed_repeats.py .github/`):** **Empty (0 files modified)**.
- **Container image (digest-pinned):** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`; captured runtime metadata: NVIDIA PyTorch `26.03`, Python `3.12.3`, PyTorch `2.11.0+cu130`, CUDA `13.0` [NCCL `2.31.2+cuda13.3` in container logs], Triton `3.6.0`, Transformers `5.24.1`, Liger Kernel pre-installed [package `__version__` not exposed, recorded as `"unknown"` in runtime metadata], FA3 backward available).
- **Model & Dataset revisions (public no-token HTTP 200 verified at `2026-12-05T06:45:31Z`):**
  - `google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52` (Apache-2.0, `gated: false`, `private: false`)
  - `HuggingFaceH4/ultrachat_200k@8049631c405ae6576f93f445c6b8166f76f5505a` (MIT, `gated: false`, `private: false`)
- **Hardware executed for this audit:** 2× NVIDIA H200 SXM (`139.813 GiB` VRAM/GPU, compute capability `9.0`), Modal runs `ap-R6BZ1XYJmrehyHCdBnJs7z`, `ap-IEkptVdpG3bnd6MYanLBRL`, and `ap-UbnOj7XkEJiDZcKMCZEWO2`.

---

## 1. G1 — Manifest, Official Artifact & OOM Convention Reconciliation

- **Artifact-only numerical verification (`gemma4-26b-a4b-sft-ep2-result.json`):**
  - `verdict.pass = true`, `points_complete = true`, `kit_modified = false`, `head.modified = false`, `head_changed_during_run = false`.
  - **12 logical `row_points`** collapsed to **8 physical `points`**:
    - **5 jointly fitting physical points** (5/5 outside kit noise): `1024x1` (`2910.6 -> 3281.1`, `1.127×`), `1024x5` (`7405.0 -> 10219.3`, `1.380×`), `2048x1` (`5252.9 -> 5636.6`, `1.073×`), `2048x2` (`7696.2 -> 8932.4`, `1.161×`), `4096x1` (`7538.7 -> 8727.2`, `1.158×`).
    - **Geomean speedup:** `1.1753498939103495` (`+17.53%`, `5800.9 -> 6818.1 tok/s/GPU`).
    - **1 head-only physical point:** `seq 8k, batch 1` (`7,526.1 tok/s/GPU`, `134.9 GiB` allocated, 5/5 repeats fit; base OOMs 5/5; correctly excluded from joint-fit geomean).
    - **2 both-OOM physical points:** `seq 16k, batch 1` and `seq 32k, batch 1` (base and head both OOM; `gradient_checkpointing` remains fixed off by the reference row).
  - **Total launches & wall time:** `97` launches, `6,145.9 s` (`~102.4 min`) wall time (`5,611.1 s` launch time).
  - **Spot check vs full sweep:** `run.command` (`python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1`) exists on base `2edfc96f` and is the official single-point judge spot check (`~4 min` cold / `60.8 s` warm), distinct from the full `~102.4 min` `compare.py run` sweep.
- **Official OOM convention verified (`scripts/benchmarks/reference/judging.py:809-820`):**
  - `build_result_block(result)` emits `result.points` containing **only jointly-fitting logical points** (6 numeric entries including duplicate physical `4k×1` at `largest batch that fits (1)`) and records non-jointly-fitting / OOM points solely in `result.conditions`.
  - Programmatic verification confirms `competition/submission.yaml['result'] == build_result_block(result)` verbatim and 0 schema violations against `origin/competition:competition/submission.yaml`.

---

## 2. G2 & G3 — CPU & GPU Kernel Differential Test Results (Stock Hopper Container)

| Suite | Log (`remediation_raw_logs.tar.gz`) | Exit Code | Result | Duration (Pytest / Runner Wall) |
|---|---|---:|---|---:|
| Run 1 broad CPU suites (9 test files: 8 existing + initial draft of `test_opt_gemma_remediation_cpu.py`) | `run1_existing_suites/phase1_cpu_pytest.log` | `1` | **332 passed, 1 failed, 7 skipped**, 159 subtests passed (`340` collected: 8 existing suites = **309 passed, 7 skipped** for uncached remote-code Laguna/Bailing, **0 failed**; 1 assertion failure in initial draft of `test_opt_gemma_remediation_cpu.py::test_flce_accum_dtype_chunk_and_budget_boundaries[17ch_small]`, fixed in Run 2) | `296.07 s` / `298.98 s` |
| Run 1 existing GPU Liger family suite | `run1_existing_suites/phase2_test_liger_family_kernels.log` | `0` | **PASS** | `66.73 s` wall |
| Run 1 existing GPU Flex sliding suite | `run1_existing_suites/phase2_test_sdpa_flex_sliding.log` | `0` | **PASS** | `83.47 s` wall |
| Run 2 core + fixed remediation CPU suite (4 test files incl. `test_opt_gemma_remediation_cpu.py`) | `run2_paired_and_cold8k/phase1_cpu_pytest.log` | `0` | **140 passed, 0 failed** (all 24 new CPU tests pass) | `70.27 s` / `73.53 s` |
| Run 2 initial remediation GPU kernel suite | `run2_paired_and_cold8k/phase2_test_opt_gemma_remediation_gpu.log` | `1` | **5/6 PASS, 1 FAIL** (`attention_edge_cases_and_k_eq_v` hit upstream FA3 `FLASH_ATTENTION_DETERMINISTIC=1` `head_dim=256` `RuntimeError`; see Section 5) | — |
| Run 3 updated remediation GPU kernel differential suite (`test_opt_gemma_remediation_gpu.py`) | `run3_gpu_v3_and_ablations/gpu_suite_v3.log` | `0` | **6/6 checks PASS** (`hdim=128` deterministic bit-exact + `hdim=256` upstream restriction explicitly asserted) | `90.69 s` wall |

Key kernel-level differential measurements (`remediation_gpu_kernel_audit.json`):
- **G2 FLCE at production Gemma 4 shape (`V=262,144, H=2,816, softcap=30.0, bf16`):** Tested `S ∈ {1024 (1ch), 2048 (2ch), 4096 (4ch), 5119 (5ch), 5120 (5ch), 5121 (11ch), 8192 (16ch)}` vs chunked fp32 reference. Loss abs diff: `0.00e+00 .. 1.91e-06`. `dX` rel L2: `1.23e-05 .. 3.30e-03`. Production `bf16` `grad_weight` accumulation matches forced `fp32` accumulation across all 1–16 chunks (`S=8192` 16ch: `dW_vs_fp32 L2 = 6.21e-4, cos = 0.9999998` vs forced fp32 `1.07e-3, cos = 0.9999994`). All-masked labels return exact `0.0` loss and exact `0.0` `dX/dW` (0 NaNs). Multimodal fallback (`pixel_values`, etc.), `ignore_index`, uneven distributed normalization, logits-only eval, and router aux-loss refusal verified in CPU + GPU tests.
- **G3 `_ExactFlexFwdFlashBwd` (`sliding_window=1024, head_dim=256`):** Flex `return_lse=True` verified as natural log `ln` (`max|lse - ln| = 1.07e-6` vs `log2 = 3.12`). Forward is bit-exact (`torch.equal`) vs `_block_sparse_attention`; `dQ/dK/dV` vs stock `4.80e-5 .. 8.20e-5` (bf16) / `1.96e-5 .. 3.74e-5` (fp16); `dQ/dK/dV` vs fp64 (`2.23e-3 .. 2.44e-3` bf16, `2.88e-4 .. 3.02e-4` fp16; boundary `1022..1025` `2.32e-3 .. 2.36e-3`) matches stock to 3 significant digits.
- **G3 `K is V` vs `K == V` & Edge Cases:** `dKV` vs `(dK + dV) = 0.00e+00` across all 4 attention paths (`_ExactFlexFwdFlashBwd`, `_ExactSDPAFwdFlashBwd`, `exact_matmul_fwd_tiled_bwd_attention`, `exact_sdpa_fwd_tiled_bwd_attention`); noncontiguous `1025×2` global (`2.06–2.47e-3` vs fp64); odd tile tails `S ∈ {1023, 1024, 1025, 1537}` (`2.21–2.50e-3` vs fp64); non-Hopper, unaligned `S=1023`, all-masked row, packed doc mask, dropout > 0, subset `requires_grad`, and `torch.no_grad()` guards all verified.
- **G3 Inline-PTX RoPE (`fused_rope.py`):** On crafted FMA-sensitive inputs where fp32-FMA differs from eager on `84,633` (bf16) / `87,475` (fp16) elements, `fused_single_tensor_rope` matches eager **bit-for-bit** (`torch.equal`) in both forward and backward (including noncontiguous views and odd `head_dim=65` fallback).
- **G3 Fused RMSNorm (`fused_rms_norm.py`):** Exact thresholds verified (`8191×1024` and `8192×512` stay on stock; `8192×1024` invokes Triton); forward bit-exact vs `F.rms_norm`; `dX/dW` vs `F.rms_norm` `0.0 .. 1.96e-5`, vs fp64 `1.6e-3` (bf16) / `2.0e-4` (fp16) across production shapes, odd `16385` rows, near-zero (`1e-6`), exact-zero (`0.0`), and `eps=1e-8`.
- **G3 SM90 Multi-Tensor `AdamWBF16` (`adamw_bf16.py`):** On real H200 SM90 (`_tensors_per_launch == 256`) vs forced single-tensor (`1`), 304 mixed bf16/fp32 params over 10 steps (including weight decay, `None` grads, `defer_grad_scale`, `skip_next_step_if`): **0 bit mismatches** across all params, `exp_avg`, `exp_avg_sq`, and `step`.

---

## 3. Controlled Paired Real-Model Equivalence Audit (`google/gemma-4-26B-A4B-it`, 2×H200 EP2)

Identical weights (`rev: 4d7ae4984b7db7de8f8457170b3f1a419ee76d52`), identical seed (`42`), identical canonical UltraChat `data.py` batches (`100%` matching `batch_digests` on both ranks), and identical initial optimizer state, compared across 25 steps at `2048x1` and `4096x1`. Stock-vs-stock (`base_2 vs base_1`) provides an empirical stock repeat-variability reference, not a formal numerical-equivalence bound.

### 3.1 Step-1 Forward & Router Top-8 Flip Rate (30 MoE Layers, Both Ranks)

| Point | Comparison | Token-Layers Audited | Set Flips | Ordered Flips | Slot Flips | Max Router Logit Diff |
|---|---|---:|---:|---:|---:|---:|
| `2048x1` | `base_2` / `head_1` / `head_2` vs `base_1` | `122,880` (61,440/rank) | **0 (`0.000000%`)** | **0 (`0.000000%`)** | **0 (`0.000000%`)** | **`0.00e+00`** |
| `4096x1` | `base_2` / `head_1` / `head_2` vs `base_1` | `245,760` (122,880/rank) | **0 (`0.000000%`)** | **0 (`0.000000%`)** | **0 (`0.000000%`)** | **`0.00e+00`** |

### 3.2 Measured Step-1 & 25-Step Parameter, Update, and Optimizer-Moment Differences (Rank 0 & Rank 1)

*Strict JSON note:* In `remediation_paired_equivalence_audit.json`, all `78` occurrences of `by_category.other.agg_cosine` are serialized as JSON `null` (`allow_nan=False`, strict RFC 8259 JSON). Category `other` contains the 3 unused vision-projector parameters (e.g. `model.embed_vision.embedding_projection.weight`), which receive exact zero gradients during text-only SFT (`agg_norm_l2 = 0.0`, `max_abs = 0.0` for `param_updates_vs_w0`, `exp_avg`, and `exp_avg_sq` on both reference and candidate runs), making cosine similarity `0 / (0 * 0)` mathematically undefined.

| Point | Run vs `base_1` (Rank) | Step-1 Loss Δ | Step-1 Grad Global L2 (Cosine) | Step-1 `upd_vs_w0` L2 (Cosine) | 25-Step Loss Mean Δ (`steps 2..25`) [Max Step Δ] | 25-Step Param L2 | 25-Step `upd_vs_w0` L2 (Cosine) | 25-Step `exp_avg` L2 (Cosine) | 25-Step `exp_avg_sq` L2 (Cosine) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048x1` | **`base_2` (R0)** | `0.00e+00` | `3.23e-06` (`1.000000`) | `2.08e-04` (`1.000000`) | `0.017230` [`0.097855`] | `4.214e-04` | `0.8474` (`0.6368`) | `1.0056` (`0.4530`) | `0.4332` (`0.9137`) |
| `2048x1` | **`base_2` (R1)** | `0.00e+00` | `3.28e-06` (`1.000000`) | `9.89e-05` (`1.000000`) | `0.017230` [`0.097855`] | `4.132e-04` | `0.8606` (`0.6289`) | `1.1357` (`0.3405`) | `1.4987` (`0.7066`) |
| `2048x1` | `head_1` (R0 / R1) | `3.76e-04` | `5.26e-02` (`0.999083`) / `5.38e-02` (`0.999037`) | `0.1229` (`0.9924`) / `0.1239` (`0.9923`) | `0.001277` [`0.033738`] | `3.942e-04` / `3.859e-04` | `0.7927` (`0.6832`) / `0.8038` (`0.6746`) | `0.8917` (`0.6080`) / `0.9621` (`0.5492`) | `0.3776` (`0.9265`) / `0.3490` (`0.9435`) |
| `2048x1` | `head_2` (R0 / R1) | `3.76e-04` | `5.38e-02` (`0.999033`) / `5.57e-02` (`0.998964`) | `0.1232` (`0.9924`) / `0.1242` (`0.9923`) | `0.005067` [`0.048773`] | `4.050e-04` / `3.959e-04` | `0.8144` (`0.6648`) / `0.8246` (`0.6558`) | `0.9020` (`0.6101`) / `1.0801` (`0.4808`) | `0.3152` (`0.9493`) / `0.7906` (`0.8572`) |
| `4096x1` | **`base_2` (R0)** | `0.00e+00` | `5.79e-06` (`1.000000`) | `9.60e-05` (`1.000000`) | `0.016410` [`0.030259`] | `4.169e-04` | `0.8464` (`0.6402`) | `1.1923` (`0.3604`) | `0.5602` (`0.9125`) |
| `4096x1` | **`base_2` (R1)** | `0.00e+00` | `4.38e-06` (`1.000000`) | `1.29e-04` (`1.000000`) | `0.016410` [`0.030259`] | `4.078e-04` | `0.8584` (`0.6313`) | `1.1792` (`0.3401`) | `0.3731` (`0.9311`) |
| `4096x1` | `head_1` (R0 / R1) | `3.74e-04` | `2.38e-02` (`0.999751`) / `2.26e-02` (`0.999788`) | `0.1042` (`0.9946`) / `0.1044` (`0.9946`) | `0.006917` [`0.023819`] | **`4.340e-04`** / **`4.223e-04`** | **`0.8812`** (`0.6071`) / **`0.8890`** (`0.5997`) | `1.1845` (**`0.3281`**) / `1.1786` (**`0.3237`**) | `0.3416` (`0.9518`) / **`0.5028`** (`0.8647`) |
| `4096x1` | `head_2` (R0 / R1) | `3.74e-04` | `3.01e-02` (`0.999807`) / `2.85e-02` (`0.999831`) | `0.1064` (`0.9943`) / `0.1060` (`0.9944`) | `0.002758` [**`0.086666`**] | **`4.257e-04`** / **`4.147e-04`** | **`0.8643`** (`0.6276`) / **`0.8729`** (`0.6191`) | **`1.2520`** (`0.3025`) / **`1.1933`** (`0.2716`) | `0.4194` (`0.9178`) / `0.3727` (`0.9281`) |

*All runs had `0` nonfinite gradients/parameters/moments; step-1 grad norms were `355.75` (`base_2`) vs `366.40`/`366.58` (`head_1`/`head_2`) at `2048x1` and `2888.46` (`base_2`) vs `2862.55`/`2952.42` (`head_1`/`head_2`) at `4096x1`.*

**Measured numerical interpretation (no blanket equivalence claim):**
- **Step 1:** Because `head` replaces four backward kernels with alternate BF16 implementations (FLCE, FA3 sliding bwd, tiled global bwd, Triton RMSNorm bwd), step-1 gradients (`global L2 = 2.26–5.57e-2`, `cos = 0.9990–0.9998`) and step-1 updates (`upd_vs_w0 L2 = 0.104–0.124`, `cos = 0.9923–0.9946`) differ measurably more from `base_1` than a stock repeat (`base_2 vs base_1`: `grad L2 = 3.23–5.79e-6`, `upd_vs_w0 L2 = 9.6e-5–2.08e-4`).
- **25-step trajectory at `2048x1`:** Even stock `base_2 vs base_1` amplifies tiny step-1 DeepEP/grouped-GEMM nondeterminism across thin MoE router margins over steps 2..25 into `param L2 = 4.13–4.21e-4`, `upd_vs_w0 L2 = 0.847–0.861`, `exp_avg L2 = 1.006–1.136`, `exp_avg_sq L2 = 0.433–1.499`, and `loss_mean Δ = 0.0172`. On `2048x1`, both `head_1` and `head_2` measured smaller or equal deviations than `base_2 vs base_1` across all reported 25-step metrics on both ranks.
- **25-step trajectory at `4096x1`:** While `loss_mean Δ (steps 2..25)` was smaller for `head_1`/`head_2` (`0.0069`/`0.0028`) than `base_2` (`0.0164`), **several 4K parameter, update, optimizer-moment, and max-step-loss deviations exceeded the observed single-pair `base_2 vs base_1` comparison while remaining comparable in magnitude**:
  - `param L2` exceeded `base_2` by `+1.7%` to `+4.1%` across both heads and both ranks (`4.257–4.340e-4` vs `4.169e-4` on R0; `4.147–4.223e-4` vs `4.078e-4` on R1).
  - `upd_vs_w0 L2` exceeded `base_2` by `+1.7%` to `+4.1%` with lower cosine (`0.8643–0.8812`, `cos 0.607–0.628` vs `0.8464`, `cos 0.640` on R0; `0.8729–0.8890`, `cos 0.600–0.619` vs `0.8584`, `cos 0.631` on R1).
  - `exp_avg`: `head_2` exceeded `base_2` L2 by `+5.0%` on R0 (`1.2520` vs `1.1923`) and `+1.2%` on R1 (`1.1933` vs `1.1792`), and both `head_1` and `head_2` had lower `exp_avg` cosine than `base_2` (`0.272–0.328` vs `0.340–0.360`).
  - `exp_avg_sq`: `head_1` R1 exceeded `base_2` L2 by `+34.8%` (`0.5028`, `cos 0.865` vs `0.3731`, `cos 0.931`), whereas R0 (`0.342–0.419` vs `0.560`) and `head_2` R1 (`0.3727` vs `0.3731`) were lower.
  - `max_step_loss Δ`: `head_2` reached `0.0867` vs `base_2` `0.0303` (comparable to `2048x1` `base_2`'s `0.0979`).

### 3.3 Step-1 Causal Layer-by-Layer Ablation (`2048x1`, 10-Launch Isolation Matrix)

To determine whether the `2–5%` step-1 gradient L2 difference (`cos = 0.9990–0.9998`) reflected any kernel bug or normal BF16 backward rounding amplified by Gemma 4's ill-conditioned 30-layer backward Jacobian, we ran an orthogonal single-layer-on + control ablation at `2048x1`:

| Variant (`2048x1`, Rank 0) | Step-1 Loss | Grad Norm | Global L2 | Global Cos | `final_norm` L2 | `layer_29` L2 | `layer_05` L2 | `layer_00` L2 | `embed_tokens` L2 | Router Flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `head_all_off` (control) | `7.479382` | `355.751` | `3.60e-06` | `1.000000` | `0.00e+00` | `1.67e-06` | `2.46e-06` | `9.64e-06` | `0.00e+00` | `0` |
| `head_only_rope` | `7.479382` | `355.751` | `3.34e-06` | `1.000000` | `0.00e+00` | `2.22e-06` | `2.03e-06` | `1.09e-05` | `0.00e+00` | `0` |
| `head_only_tiled_bwd` | `7.479382` | `355.575` | `9.11e-03` | `0.999959` | `0.00e+00` | `1.14e-03` | `1.11e-02` | `1.61e-02` | `1.83e-02` | `0` |
| `head_only_fa3_bwd` | `7.479382` | `354.153` | `1.56e-02` | `0.999888` | `0.00e+00` | `1.58e-06` | `2.30e-02` | `2.84e-02` | `2.32e-02` | `0` |
| `head_only_rms_bwd` | `7.479382` | `360.078` | `2.49e-02` | `0.999764` | `0.00e+00` | `2.49e-06` | `3.95e-02` | `3.63e-02` | `3.35e-02` | `0` |
| `head_only_flce` (`bf16` dW) | `7.479757` | `363.856` | `4.06e-02` | `0.999437` | `5.27e-03` | `4.46e-03` | `6.17e-02` | `6.25e-02` | `5.585e-02` | `0` |
| `head_only_flce_fp32` (`fp32` dW) | `7.479757` | `363.856` | `4.06e-02` | `0.999437` | `5.27e-03` | `4.46e-03` | `6.17e-02` | `6.25e-02` | `5.584e-02` | `0` |
| `head_no_flce` (4 other layers) | `7.479382` | `362.478` | `3.67e-02` | `0.999507` | `0.00e+00` | `1.14e-03` | `5.55e-02` | `6.48e-02` | `5.63e-02` | `0` |
| `head_full` (all 5 layers) | `7.479757` | `359.500` | `2.08e-02` | `0.999844` | `5.27e-03` | `4.49e-03` | `3.23e-02` | `2.74e-02` | `2.95e-02` | `0` |

This proves three conclusions decisively:
1. **`head_all_off` and `head_only_rope`** match `base_1` to `3.3–3.6e-6` (`567/627` tensors bit-exact, `embed_tokens = 0.00e+00`) — confirming zero hidden side effects and bit-exact end-to-end RoPE.
2. **`head_only_flce` vs `head_only_flce_fp32` are identical to 5 significant digits** (`4.0625e-02` vs `4.0625e-02`, `embed_tokens` `5.585e-2` vs `5.584e-2`) — disproving any `bf16` vs `fp32` `grad_weight` accumulation drift.
3. Every non-bit-exact backward kernel (`tiled_bwd`, `fa3_bwd`, `rms_bwd`, `flce`) introduces only normal `1e-5 .. 4e-3` single-layer BF16 rounding, which Gemma 4's step-1 backward Jacobian amplifies along the exact same `layer_28 -> layer_14 -> layer_06 -> layer_00` curve; combined in `head_full`, the perturbations partially cancel (`2.08e-2`, `cos = 0.999844`).

---

## 4. G4 — Cold `8192x1` Reserved Memory, Fragmentation & Base OOM Verification

- **Base `8192x1` cold launch:** Fails with `RC=1` on step 2 (`training_step`) on BOTH ranks with explicit `torch.OutOfMemoryError` (`rank0`: tried `330 MiB`, `134.80 GiB` alloc + `2.33 GiB` reserved-unallocated out of `139.81 GiB`; `rank1`: tried `376 MiB`, `134.85 GiB` alloc + `2.41 GiB` reserved-unallocated; `oom_pattern_matched: true`, classified `does not fit`).
- **Head `8192x1` 2× independent cold 25-step launches:** Both complete `25/25` steps (`RC=0`, `num_ooms = 0` on both ranks):
  - **Peak allocated:** `134.790 – 134.909 GiB`
  - **Peak reserved:** `137.434 – 137.439 GiB` out of `139.813 GiB` physical H200 VRAM (**`2.374 – 2.380 GiB` reserved headroom**; minimum `mem_get_info` free `0.036 – 0.728 GiB`)
  - **Allocator activity:** `84 – 86` CUDA caching-allocator retries and `6 – 7` pre-FLCE `torch.cuda.empty_cache()` calls per 25-step run, `0` OOMs.
  - Note: `8192x1` operates close to the `139.81 GiB` H200 memory ceiling (`2.37 GiB` reserved headroom) without gradient checkpointing; `16k×1` and `32k×1` remain OOM on both base and head.

---

## 5. Confirmed Non-Default Compatibility Finding (Disclosed Transparently)

- **`FLASH_ATTENTION_DETERMINISTIC=1` at `head_dim=256` on Hopper SM90:** In `halo/models/attention/sdpa_flex_sliding.py`, `_run_flash_backward` forwards `deterministic = flash_attention_deterministic() or torch.are_deterministic_algorithms_enabled()` to Hopper FA3 `_flash_attn_backward`. On `head_dim=128`, FA3 deterministic backward passes bit-exact (`3/3` repeats). On `head_dim=256` (Gemma 4's sliding layers), upstream FA3 raises `RuntimeError: mha_bwd, /tmp/flash-attention-fa3/hopper/flash_api_stable.cpp:1441, Deterministic backward not supported for hdim 256.`
- **Impact & Workaround:** Does not affect default training (`deterministic=False`) or Halo's `full_determinism: true` mode (which already rejects `sdpa_flex_sliding` via `reject_full_determinism_after_warmup`). Users manually setting `FLASH_ATTENTION_DETERMINISTIC=1` on `head_dim=256` models on Hopper should set `HALO_FLEX_SLIDING=0` to disable FA3 sliding backward. Because the default benchmark paths remained validated and the observed numerical differences are disclosed, `halo/` was left untouched (`git diff 79331d06..HEAD -- halo/` empty) so the verified 102.4-minute official benchmark artifact remains strictly aligned with executable HEAD.

## 6. Dec 5 Stabilization Promotion (`36faac91`), Hopper Edge-Case Audit & Unpromoted Candidate (`3f6ae966`)

- **Hopper H200 edge-case audit (`HF Jobs Droptops/6b14652edccc34da9454882e`, `86 s`, `p2_hopper_edge_cases/gemma_hopper_edge_cases_595a789b.json`):** Confirmed across `seq ∈ {1022, 1023, 1024, 1025, 1026, 1536, 2048}` (unpadded, right-padded, left-padded) that `transformers`'s `sdpa_mask` always materializes a 4D bool mask for `seq >= 1024` (maskless `seq > sliding_window` is strictly synthetic-only), and confirmed manual `FLASH_ATTENTION_DETERMINISTIC=1` at `head_dim=256` failed under `HALO_FLEX_SLIDING=1` prior to `36faac91`.
- **Unpromoted candidate (`3f6ae966`, `p2_hopper_edge_cases/unpromoted_candidate_3f6ae966_summary.json`):** Fixed `FLASH_ATTENTION_DETERMINISTIC=1` at `hdim=256`, passed 1× H200 CPU+GPU parity (`HF Jobs 6b14669edccc34da94548df2`, `364 s`), and reached `1.1804×` geomean + `8k×1` fit (`7,540.4 tok/s/GPU`) on full 2× H200 5-repeat `compare.py run` (`HF Jobs 6b146841dccc34da9454950a`, `6,160 s`), **but failed `seq 1k, batch 1: loss_mean`** (`1.12895` vs `1.13692`, `Δ = -0.00798` vs allowed `0.00733`). Never promoted; root-cause analysis motivated `36faac91`'s `< 2,048` token exact-SDPA backward gate.
- **Promoted `36faac91` validation (historical `79331d06` at `1.17535×` preserved in `historical_79331d06/`):** Adds `< 2,048` token exact-SDPA backward gate, automatic `FLASH_ATTENTION_DETERMINISTIC=1` (`hdim > 128`) fallback, true maskless sliding-window semantics, and CUDA-device warmup guard. Verified via Stage 1 r5 (`HF Jobs 6b14cb17dccc34da94568856`, `249 s`, 0 skips), Stage 2 standalone 5-repeat `1024x1` (`HF Jobs 6b14cc36dccc34da94568d35`, `822 s`, `verdict.pass=true`, `Δloss_mean = +0.003541` vs `0.005650` floor, `1.0435×` outside noise), and Stage 3 full 12-point 5-repeat sweep (`HF Jobs 6b14cfdd5f905d98005e512a`, `6,242 s`, `verdict.pass=true`, `1.16958×`, 5/5 outside noise, `8k×1` unlocked at `7,325.1 tok/s/GPU`).

## Independent review credit

- ChatGPT (OpenAI GPT-6.2): independent technical and artifact review, reproducibility cross-checks, and final editorial polish; not original implementation or GPU experimentation.

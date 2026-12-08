# `opt-gemma` Design Brief — Entry #3

**Track:** `opt-gemma` *(only 12 commits total / 1 today across 449 participants as of Dec 3!)*  
**Target Model:** `google/gemma-4-26B-A4B-it` (`rev: 4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, public, ungated)  
**Category:** `sft-step-time` (primary) — benchmarked on `1× H200` (`$6.48/hr`, Brev `gpu-h200-sxm.1gpu-16vcpu-200gb`), designed to also accelerate Halo's official `gemma4-26b-a4b-sft-ep2` and `gemma4-26b-a4b-sft-ep8` reference rows automatically when judges rerun.  
**Worktree / Branch:** `[REDACTED_HOME]\.gemini\antigravity\scratch\halo-opt-gemma` (`opt-gemma`, branched cleanly from `halo/competition` `2edfc96f20515d17341b90bbee25ac3186076df2`).  
**Team Lead:** `@Droptops` | **Agent:** `Antigravity / Gemini 4 Neon`

---

## 1. Prime Optimization Targets Discovered in Halo 1.3.0

Read `agent-docs/models/gemma4.md`, `agent-docs/optimization/liger-kernels.md`, `agent-docs/optimization/flash-attention.md`, `halo/model_loading/liger/family_specs.py`, `halo/distributed/expert_parallel/families/gemma4.py`, and `halo/models/attention/`.

### Target 1 (Highest-Leverage Win): Softcapped Liger Fused Linear Cross-Entropy (`FLCE`) on `Gemma4ForConditionalGeneration`
- **Root Bottleneck:** `gemma4.md:17` explicitly documents that Liger fused loss is **forced OFF** for `Gemma4ForConditionalGeneration` because its multimodal wrapper head runs instead of `Gemma4ForCausalLM`.
- **Why It Hurts So Much:** Gemma 4's vocabulary is **262,144 tokens**. At `seq = 16,384, batch = 1`, materializing `[B*S, 262144]` in fp32 for cross-entropy + backward gradient allocates **~34.4 GB of VRAM** and saturates HBM bandwidth on every step (even worse at `seq = 32k` or higher batch sizes!).
- **Clean Modular Fix:** On text-only SFT batches (when `pixel_values is None` and `labels is not None` and `use_liger_kernel=true` + fused loss active), route the language model's last hidden state directly into `LigerFusedLinearCrossEntropyLoss` passing `softcap=config.text_config.final_logit_softcapping` (`30.0`), `ignore_index=-100`, and exact loss scaling (respecting `num_items_in_batch` / `average_tokens_across_devices` and `train_on_completions_only`).
- **Verification:** Must pass strict numerical loss parity against the unfused fp32 reference on CPU/GPU unit tests AND on Halo's base-vs-head benchmark (step losses match within bf16 tolerance, zero semantic drift!).

### Target 2 (Profile-Driven Stacked Wins on 1× H200):
Profile `google/gemma-4-26B-A4B-it` across `seq 1k, 2k, 4k, 8k, 16k, 32k` (`torch.profiler` + `scripts/benchmarks/gemma4_sft/analysis/gemma4_stage_breakdown.py`) before guessing, and inspect:
1. **`EPGemma4MoELayer` (`halo/distributed/expert_parallel/families/gemma4.py`)**: Host-device syncs, `torch.bincount` / token permutation / `grouped_mm` overhead, per-expert scalar scaling fusion, or redundant contiguous copies on `ep_size=1` and `ep_size>=2`.
2. **`Gemma4TextRouter`**: Fused RMSNorm + projection + top-k softmax without extra intermediate casts/syncs.
3. **`sdpa_flex_sliding` & Global `head_dim=512` Attention (`halo/models/attention/`)**: Check `use_gqa_in_sdpa` (manual `repeat_kv` overhead on 256-dim sliding vs 512-dim global layers), dense mask allocation on packed rows (`gemma4.md:100`), or `KV-shared` layers.
4. **Activation / Memory Pressure (`sft-step-time` largest batch size!):** Remember `sft-step-time` scores BOTH `batch 1` AND **largest batch that fits** at `1k, 2k, 4k, 8k, 16k, 32k` — cutting 17–34 GB via FLCE unlocks dramatically higher max batch sizes and throughput at `4k–32k`!

---

## 2. Measurement & Judging Rules (`competition/submission.yaml` + `README.md`)

- **Required `sft-step-time` points:** `seq 1k, 2k, 4k, 8k, 16k, 32k`, each at `batch 1` AND at the largest batch that fits (`>= 3` repeats per side, same seed, same data, base commit `2edfc96f` vs head in the same job!).
- **Compatibility with `base_commit`:** `run.command` must run identically on `base_commit` (`2edfc96f`) and on head! Never add new YAML config keys to `run.command` (Halo refuses unknown keys on `base_commit`) — make optimizations the safe default or gate them with a `HALO_*` env var read via `halo/env.py` (base ignores env vars it doesn't read).
- **Modularity:** Judges explicitly score how small, clean, and modular the diff is. Add thorough CPU/GPU parity unit tests under `tests/`.
- **Compute Budget:** ~`$15–$25` max on Brev `1× H200` (`halo-nemotron-h200`, `gpu-h200-sxm.1gpu-16vcpu-200gb`, `$6.48/hr`, shared ~$41 remaining credit with `opt-mistral`). **ALWAYS `brev stop` when idle!**

---

## 3. Hard Guardrails (NEVER Violate)
1. **NEVER** touch `[REDACTED_HOME]\.gemini\antigravity\scratch\halo-private` (`work` / `ft-inkling`), `[REDACTED_HOME]\.gemini\antigravity\scratch\halo-nemotron` (`ft-nemotron`), or `[REDACTED_HOME]\.gemini\antigravity\scratch\halo-opt-mistral` (`opt-mistral`).
2. **NEVER** push to `public`, publish a writeup, or set `final_review: true` without explicit user go-ahead. Push WIP commits ONLY to private `origin/opt-gemma`.
3. **NEVER** fabricate, estimate, or alter benchmark timings/losses; every number must come from committed base-vs-head JSON artifacts.
4. **NEVER** echo or commit secrets (`BREV_API_KEY`, `HF_TOKEN`, etc.).

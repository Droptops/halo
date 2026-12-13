# Qwen3-4B offline GRPO

Team lead: @Droptops

Track and public judging branch: [`opt-hf`](https://github.com/Droptops/halo/tree/opt-hf) · Category: `other` · Partner tracks: none

Model: `Qwen/Qwen3-4B-Instruct-2507` · Reference row: `qwen3-4b-offline-grpo-1gpu`

Qwen3 offline GRPO packs variable-length completions with FlashAttention-3, computes logits only for scored tokens, fuses QK normalization with rotary embeddings, and skips decoder recomputation when memory permits.

## Measured result

The kit reported a 2.0901× geometric mean gain, from 7.25 to 15.1 samples/s/GPU. At 6,144 tokens, batch 1 rose from 4.59 to 6.66 and batch 8 from 11.4 to 34.5. Batch-8 peak allocated memory rose from 31.6 to 45.9 GiB. The submitted benchmark used one H200 SXM, Halo Hopper 1.3.0, seed 42, 100 steps per launch and five interleaved repeats per side. All reference-kit checks passed. [Benchmark record](https://github.com/Droptops/halo/blob/opt-hf/competition/opt-hf/artifacts/qwen3-4b-offline-grpo-1gpu-result.json)

## Reproduce

From the checked-out branch inside the Halo Hopper 1.3.0 image, run the manifest's single-point command:

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

The manifest estimates 2 minutes on one H200 SXM. The [writeup](https://huggingface.co/spaces/Droptops/halo-opt-hf-writeup) gives the exact measured checkout, full comparison command and environment. The measurements cover single-GPU offline GRPO on H200. Batch-8 speed uses additional activation memory.

## Third-party materials

[Halo 1.3.0 competition baseline](https://github.com/whitecircle/halo/tree/71fadc48426797d70e9f69a90944587dd86d839a), [Dao-AILab FlashAttention-3](https://github.com/Dao-AILab/flash-attention/tree/c46b8144f2d5039d3d3de05da1b668325130bb35/hopper), [Triton 3.6.0](https://pypi.org/project/triton/3.6.0/), [PyTorch 2.11.0](https://github.com/pytorch/pytorch/releases/tag/v2.11.0), [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554), [openbmb/UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback/tree/40b436560ca83a8dba36114c22ab3c66e43f6d5e).

## Acknowledgment

The [agent archive](opt-hf/artifacts/trajectories.tar.gz) contains 107 redacted Antigravity tool calls for this entry. The original session spans multiple projects, so the export is partial. Codex reviewed the submission documents.

Rules read and accepted by: @Droptops, 2026-12-01. [Participant acknowledgment](https://github.com/Droptops/halo/blob/d269e4beb173b5d370008d7d4b6485730cafea23/competition/SUBMISSION.md#acknowledgment)

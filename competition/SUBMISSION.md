# Nemotron-3.5-Lightning SMPO

Team lead: @Droptops

Track and public judging branch: [`opt-nemotron`](https://github.com/Droptops/halo/tree/opt-nemotron) · Category: `other` · Partner tracks: none

Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` · Reference row: `nemotron-3.5-lightning-smpo-ep8`

Nemotron SMPO uses a fused Mamba-2 chunk scan with a Hopper-compatible backward pass, packs preference pairs with FlashAttention-3, and computes log-probabilities only for scored completion tokens.

## Measured result

At 4,096 tokens and batch 4, throughput rose from 1,463.1 to 6,014.3 tokens/s/GPU (4.1106×). Peak allocated memory fell from 75.3 to 38.2 GiB/GPU. This was the single point in the SMPO reference row. The submitted benchmark used eight H200 SXM GPUs with EP8 on one node, Halo Hopper 1.3.0, seed 42, 100 steps per launch and five interleaved repeats per side. All reference-kit checks passed. [Benchmark record](https://github.com/Droptops/halo/blob/opt-nemotron/competition/opt-nemotron/artifacts/nemotron-3.5-lightning-smpo-ep8-result.json)

## Reproduce

From the checked-out branch inside the Halo Hopper 1.3.0 image, run the manifest's single-point command:

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-smpo-ep8 --point 4096x4
```

The manifest estimates 3 minutes on eight H200 SXM GPUs with EP8 on one node. A single un-warmed `measure` launch in a fresh container reads about 5,146 tokens/s/GPU due to one-time Triton JIT compilation; the reported value follows the kit's paired protocol, which discards a warm-up launch per side. The [writeup](https://huggingface.co/spaces/Droptops/halo-opt-nemotron-writeup) gives the exact measured checkout, full comparison command and environment. The measurement covers SMPO on Hopper EP8. The reference kit checks batch identity, ordering, finite loss and chosen/rejected log-probability signals. It does not establish identical optimizer updates or transfer the speedup to other methods.

## Third-party materials

[Halo 1.3.0 competition baseline](https://github.com/whitecircle/halo/tree/71fadc48426797d70e9f69a90944587dd86d839a), [Dao-AILab FlashAttention-3](https://github.com/Dao-AILab/flash-attention/tree/c46b8144f2d5039d3d3de05da1b668325130bb35/hopper), [Triton 3.6.0](https://pypi.org/project/triton/3.6.0/), [PyTorch 2.11.0](https://github.com/pytorch/pytorch/releases/tag/v2.11.0), [FLA chunk scan kernels, flash-linear-attention 0.6.0](https://pypi.org/project/flash-linear-attention/0.6.0/), [nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9), [allenai/llama-3.1-tulu-3-8b-preference-mixture](https://huggingface.co/datasets/allenai/llama-3.1-tulu-3-8b-preference-mixture/tree/78a6f00785946cd24276c5dd075f83a143a3b1e6).

## Acknowledgment

The [agent archive](opt-nemotron/artifacts/trajectories.tar.gz) contains 83 redacted Antigravity tool calls for this entry. The original session spans multiple projects, so the export is partial. Codex reviewed the submission documents.

Rules read and accepted by: @Droptops, 2026-12-01. [Participant acknowledgment](https://github.com/Droptops/halo/blob/d269e4beb173b5d370008d7d4b6485730cafea23/competition/SUBMISSION.md#acknowledgment)

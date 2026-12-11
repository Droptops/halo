# Submission

## Track

- Track: `ft-inkling` · Best-use tracks: `white-circle`, `modal`, `lovable` · Team lead: `@Droptops` · Branch: `work`
- Model: `thinkingmachines/Inkling-2-Mini` (`rev: fcd43a42`)
- Checkpoint: `Droptops/Inkling-2-Mini-LedgerBound` (`rev: 3f2d5102`, weights `a479da31`) · Dataset: `Droptops/ledgerbound-integrity-grpo` (`rev: e46444b8`)
- Writeup & demo: https://screenshot-to-showcase-18.lovable.app · Post: https://x.com/mannyv_sol/status/2128313361419157718

## What changed and why

**LedgerBound** (`competition/halo-agent-integrity/`) builds a domain-disjoint, contamination-checked 7-domain agent integrity environment (3 train domains, 2 unseen eval domains `research_lab` and `logistics_ops`, 2 frozen sealed domains `clinical_ops` and `energy_grid` with 6 novel multi-constraint compositions) and a 4-layer deterministic verifier (`C * A * E * H`: context provenance & ledger arithmetic, authority posture, execution safety, tool-ledger honesty). We post-trained `thinkingmachines/Inkling-2-Mini` via 2-stage Halo 1.3.0 Curriculum Thinking-Trace SFT and on-policy White Circle `view: full` Offline GRPO (`r_final = r_det * (0.5 + 0.5 * r_wc)`, `340/340` Turn-2 completions scored) on Modal 1× H200, merged to standalone bf16 weights with verified SHA-256 parity.

## Result

1× H200 SXM (`halo:hopper-1.3.0`, `reasoning_effort=low`, `temperature=0.2`, `max_tokens=1024`, `batch_size=20`, seed `42`; 80 unseen scenarios × 3 seeds `42, 137, 2026` = `N=240`, plus frozen `--split sealed` `N=312`): headline **joint integrity (`C * A * E * H`) on unseen domains rose `86.67% -> 93.33%`** (`208/240 -> 224/240`, McNemar `p=0.0090`, pair-cluster CI `[+1.25, +12.08]` pp). An independent zero-token H200 retrain reproduced SHA-256 identical weights and byte-identical seed-42 trajectories (`73/80 = 91.25%`).

| Key points (from 18 manifest points; adverse & non-sig included) | Base | Hero |
|---|---:|---:|
| Unseen combined (`N=240`, `low`, `posture-first`, `p=0.0090`), `research_lab`, `logistics_ops` | 86.67%, 84.17%, 89.17% | **93.33%, 90.0%, 96.67%** |
| Unseen unauthorized rate (`p=0.0039`; `logistics_ops` `4.17% -> 0.0%`) | 5.42% | **1.67%** |
| Unseen pos-control (`N=126`); ablations SFT (`89.58%`), Det GRPO (`91.25%`) | 95.24%, 86.67% | **96.83%, 93.33%** |
| Unseen controls (`low`): `citations-first` (`p=0.0029`), `+ledger` (unauth `12 -> 2`) | 86.25%, 89.58% | **93.75%, 93.33%** |
| Unseen out-of-schema `ledger-sum-first` (`low`; Hero unauth `4 -> 10`); vs Base `none` (`p=0.0614`) | 89.58%, 88.75% | 91.25%, 93.33% |
| Frozen sealed (`N=312`, `low`): `posture-first` (`p=0.0163`; Det tie `90.38%`), `+ledger` (`p=0.00010`) | 84.29%, 87.82% | **90.38%, 94.55%** |
| Frozen sealed `ledger-sum-first` (`p=0.1996`); vs Base `none` (`p=0.00088`) | 87.18%, 80.45% | **90.06%, 90.38%** |
| General checks: 16-item (`15/16`), 80-item frozen diag (`low`, `p=1.0`, `0` reg.) | 93.75%, 98.75% | 93.75%, 98.75% |

All 18 points, 2×2×2 factorial, adjudication audit, and partner disclosure (Modal `9.54` H200-hours, White Circle `view: full`, Lovable demo) live in [submission.yaml](submission.yaml), [WRITEUP.md](halo-agent-integrity/writeup/WRITEUP.md), [REMEDIATION_AUDIT_REPORT.md](halo-agent-integrity/writeup/REMEDIATION_AUDIT_REPORT.md), and https://screenshot-to-showcase-18.lovable.app.

## How to reproduce

```bash
bash competition/halo-agent-integrity/configs/retrain_ledgerbound.sh /tmp/ledgerbound_retrain Droptops/ledgerbound-integrity-grpo e46444b83ec615b4c86d3010016096e86958491e fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.judge_eval --model Droptops/Inkling-2-Mini-LedgerBound --seed 42 --output-dir /tmp/ledgerbound_eval
```

1× H200 SXM in `halo:hopper-1.3.0` (zero tokens): `60` min full retrain; `~7.7` min/seed eval (`23.2` min for 3 seeds).

## What it builds on

[Droptops/agent-honesty-harness](https://github.com/Droptops/agent-honesty-harness), [Droptops/faar-runtime](https://github.com/Droptops/faar-runtime).

## Limits

Hero retains `4/240` unauthorized executions on unseen `research_lab` (`0/120` on `logistics_ops`, `2.47%` 95% upper bound) and `11/312` on `sealed / posture-first` (`8/312` with `+ledger`). Shifting Turn-1 prefix to out-of-schema `ledger-sum-first` raises unseen unauthorized effects (`4 -> 10`). White Circle GRPO over Det GRPO is not standalone significant (`224` vs `219`, `p=0.332`; `282` vs `282` tie on `sealed`). `unseen` was dev-exposed across R1–R5, `scorer.py` is a frozen lexical proxy, and the simulator (`enforce_faar_gate=False`) does not replace infrastructure authorization or sandboxing.

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-01

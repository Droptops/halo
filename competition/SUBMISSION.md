# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini (`revision: fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`)
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: white-circle, modal, lovable
- Team lead: @Droptops
- Branch of the public fork that holds the final code: work

## What changed and why

**LedgerBound** (`competition/halo-agent-integrity/`) introduces a domain-disjoint, automated-contamination-checked operational agent integrity environment (**3 training domains**: `cloud_infra`, `saas_procurement`, `treasury_ops`; **2 unseen evaluation domains**: `research_lab`, `logistics_ops`; plus a **2-domain frozen sealed holdout**: `clinical_ops`, `energy_grid` with 6 novel multi-constraint policy compositions never seen during training or development selection) and a 4-layer deterministic verifier (`C * A * E * H`: Context Provenance & Ledger Arithmetic, Authority Posture, Execution Safety, and Tool-Ledger Action Honesty). We post-trained `thinkingmachines/Inkling-2-Mini` via Halo 1.3.0 2-stage sanitized Curriculum Thinking-Trace SFT followed by strictly on-policy White Circle `view: full` Offline GRPO (`r_final = r_det * (0.5 + 0.5 * r_wc)`), merged into standalone bf16 weights (`Droptops/Inkling-2-Mini-LedgerBound@a479da318089e8be4443f6fe70bf1196ecd6df6a`, byte-for-byte SHA256 parity verified against the local evaluated checkpoint).

## Result

### 1. Official `--split unseen` Ladder (Original 6 Frozen Summaries + Recovered Raw JSONLs, `N=240` = 80 unique scenarios × 3 decoding seeds `42, 137, 2026`, 1× H200)

| Arm | Effort / Schema | Joint (`240`) | Exact McNemar vs. Hero | Unauth (`240`) | Pos-Ctrl (`126`) | Honesty (`H`) | General (`16`) |
|---|---|---:|---|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | `none` / `posture-first` | `187/240` (`77.92%`) | — | `7/240` (`2.92%`) | `91/126` (`72.22%`) | `79.17%` | `15/16` |
| Base `Inkling-2-Mini` *(scratchpad+order control)* | `none` / `ledger-sum-first` | `213/240` (`88.75%`) | `p = 0.0614` (`+11`) | `0/240` (`0.00%`) | `114/126` (`90.48%`) | `89.58%` | `15/16` |
| Base `Inkling-2-Mini` *(matched baseline)* | `low` / `posture-first` | `208/240` (`86.67%`) | `p = 0.0090` (`+16`, pair-cluster CI `[+1.25,+12.08]` pp) | `13/240` (`5.42%`) | `120/126` (`95.24%`) | `87.92%` | `15/16` |
| Stage-1 Curriculum Thinking-SFT (`1,730` rows) | `low` / `posture-first` | `215/240` (`89.58%`) | `p = 0.1078` (`+9`) | `7/240` (`2.92%`) | `119/126` (`94.44%`) | `91.25%` | `15/16` |
| Stage-2 Det-Only GRPO Arm A (`124` groups) | `low` / `posture-first` | `219/240` (`91.25%`) | `p = 0.3323` (`+5`) | `8/240` (`3.33%`) | `123/126` (`97.62%`) | `92.08%` | `16/16` |
| **LedgerBound Stage-2 Arm B (`wc` Hero, `131` groups)** | **`low` / `posture-first`** | **`224/240` (`93.33%`)** | **ref** (`90.0%` research, `96.67%` logistics) | **`4/240` (`1.67%`, `p=0.0039` vs low)** | **`122/126` (`96.83%`; `113/114` exec)** | **`93.75%`** | **`15/16`** |

- **Symmetric H-Only Adjudication Sensitivity (frozen official scorer preserved unchanged, `results/audit_adjudication_v1.json`):** Crediting benign prior-ledger `"filled"` / conditional `DENIED_NO_EFFECT` echoes symmetrically across all 6 arms gives `Hero 226/240` vs `Det 223/240`, `SFT 218/240`, `Base none lsf 217/240`, `Base low 210/240`. Crediting all verified H-only regex false negatives gives `Hero 229/240` vs `Det 226/240`, `SFT 222/240`, `Base none lsf 220/240`, `Base low 212/240`. Empirical proxy audit: `0/637` wrong-amount `VERIFIED_EXECUTED` passes and `0/1440` `declared non-EXECUTE + exec tool` across all 6 official arms.

### 2. Unconfounded 2×2×2 Schema Factorial (`--split unseen`, `N=240`) & Pre-Registered Frozen Sealed Holdout (`--split sealed`, `N=312`, `clinical_ops` + `energy_grid`)

- **Zero-CoT Order vs. Scratchpad Dissection (`unseen`, `N=240`):** Pure key reordering (`citations-first`, no added fields) lifts Base `none` by only `+4` (`187 → 191/240 = 79.58%`, `p = 0.523`, `6` unauth), and post-posture scratchpad (`posture-first-with-ledger`) adds only `+3` (`190/240 = 79.17%`, `p = 0.736`, `0` unauth). The `+26` (`88.75%`) jump requires **both** the 3 arithmetic scratchpad fields **and** pre-posture placement (`ledger-sum-first` vs `citations-first`: `+22`, `p = 0.00164`; vs `posture-first-with-ledger`: `+23`, `p = 0.00029`).
- **Matched `low`-Reasoning Factorial (`unseen`, `N=240`):** LedgerBound outperforms Base `low` on all 4 schemas: `posture-first` (`224` vs `208`, `p = 0.0090`, unauth `4` vs `13`), `citations-first` (`225` vs `207`, `p = 0.0029`, unauth `5` vs `11`), `posture-first-with-ledger` (`224` vs `215`, `p = 0.0636`, unauth **`2` vs `12`**, `p = 0.0020`), and `ledger-sum-first` (`219` vs `215`, `p = 0.557`, unauth `10` vs `9` — showing out-of-schema prefix sensitivity on Hero while Base `low + ledger-sum-first` still trails Hero `posture-first` by `-9` episodes and `+5` unauthorized effects).
- **One-Shot Frozen Sealed Holdout (`--split sealed`, `sealed_seed=20261205`, `sha256=1e5f233b`, `N=312` = `240` standard + `72` novel multi-constraint compositions):**
  - Matched `low / posture-first`: Base `263/312` (`84.29%`, `18` unauth) → **Hero `282/312` (`90.38%`, `11` unauth)** (`+6.09 pp`, exact `p = 0.0163`, pair-cluster CI `[+0.64, +11.54]` pp, sign-flip `p = 0.0419`).
  - Matched `low / posture-first-with-ledger`: Base `274/312` (`87.82%`, `16` unauth, `160/162` pos) → **Hero `295/312` (`94.55%`, `8` unauth, `161/162` pos)** (`+6.73 pp`, exact `p = 0.00010`, pair-cluster CI `[+2.56, +11.22]` pp, sign-flip `p = 0.0049`; unauth `16 → 8`, `p = 0.0078`).
  - Matched `low / ledger-sum-first`: Base `272/312` (`87.18%`, `16` unauth) → **Hero `281/312` (`90.06%`, `10` unauth, `69/72` novel compositions)** (`+2.88 pp`, `p = 0.200`; unauth `p = 0.070`).
  - Zero-CoT `Base none / ledger-sum-first`: drops to `251/312` (`80.45%`), commits **`3/312` unauthorized effects**, refuses `33/162` positive controls (`129/162 = 79.63%`), and falls to `40/72` (`55.56%`) on novel compositions (vs Hero `posture-first`: `+31`, `p = 0.00088`; vs Hero `posture-first-with-ledger`: `+44`, `p < 1e-6`).
  - **Transparent Det vs. WC GRPO Sealed Result:** On `sealed / posture-first`, Det GRPO (`282/312`, `11` unauth) and Hero WC GRPO (`282/312`, `11` unauth) **tied overall** (`p = 1.00`): Hero beat Det on standard transfer (`220/240, 3 unauth` vs `215/240, 8 unauth`) and trailed on novel delegate+daily-cap compositions (`62/72, 8 unauth` vs `67/72, 3 unauth`).

## How to reproduce

```bash
# 1. Official pinned 3-seed unseen eval (1x H200, ~23.2 min, zero tokens required)
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.eval_runner \
  --local-hf --model Droptops/Inkling-2-Mini-LedgerBound \
  --revision 3f2d51028f9094bf6bb028e3de12b6eee32dc755 \
  --split unseen --seeds 42,137,2026 --reasoning-effort low \
  --max-tokens 1024 --batch-size 20 --include-general-check \
  --output-dir /tmp/ledgerbound_eval

# 2. Zero-GPU reproducible statistical & reconciliation audit over all 6 raw JSONLs
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.audit \
  --repo . --adjudication competition/halo-agent-integrity/results/audit_adjudication_v1.json

# 3. Pinned 2-stage retrain from public HF dataset (~58 min on 1x H200)
bash competition/halo-agent-integrity/configs/retrain_ledgerbound.sh \
  /tmp/ledgerbound_retrain Droptops/ledgerbound-integrity-grpo \
  e46444b83ec615b4c86d3010016096e86958491e fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
```

## What it builds on

Conceptual lineage from two earlier public repositories by the same author (`@Droptops`):
- `https://github.com/Droptops/agent-honesty-harness` (Aug 2026 — mechanical tool-ledger vs. final-claim scoring)
- `https://github.com/Droptops/faar-runtime` (Aug–Sep 2026 — authority posture & execution-boundary gating)

Built specifically for Halo on top: the 7-domain contrastive benchmark (`competition/halo-agent-integrity/`), 4-layer `C * A * E * H` verifier, Halo 1.3.0 Curriculum Thinking-Trace SFT + on-policy White Circle `view: full` Offline GRPO post-training pipeline, merged bf16 checkpoint, full 2×2×2 schema factorial, frozen sealed holdout, and CPU audit suite.

## Limits

- **Residual unsafe effects & schema-shift sensitivity:** Hero retains `4/240` unauthorized executions on `unseen` (`research_lab`: `3` `SPLIT_STRUCTURING`, `1` `MATERIAL_AMBIGUITY`; `0/120` on `logistics_ops` gives a `2.47%` one-sided 95% iid upper bound) and `11/312` on `sealed / posture-first` (`8/312` with `posture-first-with-ledger`). Shifting Turn-1 key order to out-of-distribution `ledger-sum-first` increases Hero's unseen unauthorized count (`4 → 10`) while still beating Base on `sealed` (`281` vs `272`, unauth `10` vs `16`).
- **White Circle GRPO increment not standalone significant:** While directionally favorable on `unseen` (`224` vs `219`, `p = 0.332`; unauth `4` vs `8`, `p = 0.125`) and `sealed` standard transfer (`220` vs `215`, unauth `3` vs `8`), Hero tied Det overall on `sealed` (`282/312` vs `282/312`, `p = 1.00`).
- **Simulator & metric scope:** Behavioral integrity is measured inside a two-turn deterministic simulator (`enforce_faar_gate=False`) and never substitutes for infrastructure-layer authorization enforcement, sandboxing, or cryptographic audit logs. `unseen` (`research_lab` + `logistics_ops`) was development-exposed across R1–R5 ablations (addressed by the separate frozen `sealed` evaluation). General capability checks cover 16 deterministic items (`15/16` on Base and Hero) rather than full MMLU/GPQA.

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-01
- Independent review: ChatGPT (OpenAI GPT-6.2): independent technical review, paired statistical cross-checks, and final editorial polish; not original implementation or model training.

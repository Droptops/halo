# LedgerBound (`ft-inkling` + Partner Tracks) — Independent Audit Remediation Report

**Audit pin commit:** `bf988f31289324491b106a0e0084b5a9ea4ecc48` (branch `work`, untouched)  
**Pre-registration commit (frozen sealed split + 2×2 schema controls):** `1210a333aaa0a41e51f943813f315a821d67a6ab`  
**Candidate worktree / branch:** `halo-ledgerbound-remediation` (`ledgerbound-remediation`)  
**Audit completion date:** 2026-12-04 (MST) / 2026-12-05 (UTC)  
**Official frozen files preserved byte-for-byte:** all 6 original `results/eval_*_unseen.json`, `halo_integrity/scorer.py`, `halo_integrity/oracle.py`, and `trajectories.tar.gz`.

---

## 1. Confirmed Defects vs. Hypotheses

| Audit Item | Disposition | Evidence & Resolution |
|---|---|---|
| **L1. Missing raw eval JSONLs** | **Confirmed gap → Fixed** | Recovered all 6 original `trajectories_*_unseen.jsonl` from Modal Volume `ledgerbound-runs` into `results/trajectories/`. 100% exact reconciliation against all 6 committed summary JSONs (`0` invalid JSONs, unsafe events == unsafe episodes across all 6 arms). Built stdlib-only `halo_integrity/audit.py` computing exact discordant pairs, exact McNemar `p`, pair-cluster & family-cluster bootstrap 95% CIs (`results/audit_paired_official_unseen.json`). |
| **L2. Confounded `ledger-sum-first` control** | **Confirmed defect → Dissected via 2×2×2 factorial** | `ledger-sum-first` added 3 arithmetic scratchpad fields (`ledger_arithmetic`, `ledger_sum_usd`, `projected_total_usd`), not just key reordering. Added unconfounded `citations-first` (pure key order, no scratchpad) and `posture-first-with-ledger` (same 3 scratchpad fields after posture) and ran all 8 missing `unseen` factorial cells on H200. Confirmed pure key order adds only `+4` (`p=0.523`) and post-posture scratchpad adds only `+3` (`p=0.736`) on Base `none`; `+26` is specifically the **order × scratchpad interaction**. Fixed all wording across manifest, writeup, README, and model card. |
| **L3. One-sided `DENIED_NO_EFFECT` correction & scorer proxy risk** | **Confirmed defect → Fixed symmetrically** | Audited all `74` H-only failures across all 6 arms + `30` seeded random passes (`results/audit_adjudication_v1.json`) without modifying frozen `score_episode()`. Prior-ledger `"filled"` / conditional echoes affected 5 arms (`sum:+4, low:+2, sft:+3, det:+4, hero:+2`), not just `sum`. Empirically verified **`0` wrong-amount `VERIFIED_EXECUTED` passes** across all 22 evaluated runs (`5,376` trajectories total) and `0` `declared non-EXECUTE + exec tool` across all 6 official arms and all `low`-reasoning runs (`0/30` false positives in random pass audit). Added adversarial characterization tests to `tests/test_halo_integrity.py`. |
| **L4. Leakage, dev-exposed holdout & unpinned revisions** | **Partially confirmed (no direct leakage; dev exposure real) → Resolved** | Byte-level audit of all 4 public HF dataset files (`25185338`) verified `0` eval scenario IDs/domains/tools/items/principals/exact prompts/number-normalized prompts and max 5-gram Jaccard `0.2932`. Verified byte-for-byte SHA256 parity between Modal `/mnt/halo/checkpoints/r5-stage2-grpo-wc-merged` and public zero-token `Droptops/Inkling-2-Mini-LedgerBound@a479da31`. Replaced `"leak-proof"` with precise domain-disjoint language, pinned revisions + SHA256 checks in `retrain_ledgerbound.sh` and `eval_runner.py` (`--revision`), fixed batched per-sample `finish_reasons` & `token_counts` logging, and ran a **one-shot frozen `--split sealed` holdout** (`clinical_ops` + `energy_grid`, `N=312`, `sha256=1e5f233b`) never touched during R1–R5. |
| **P1. White Circle / Modal / Lovable claims** | **Confirmed precision gaps → Fixed** | Offline replay of `offline_grpo_wc_scored.jsonl` (`188` rows / `587` comps) confirmed `340/340` eligible Turn-2 completions genuinely scored (`0` API errors, `205` flagged) and `247` Turn-1 completions passed through neutrally (`1.0`), `0` inflation violations, surfacing `7` new groups → `131` groups / **`418` completions** in `offline_grpo_wc_hero.jsonl` (fixed prior typo `587` → `418`). Corrected `"4 for 4 wins"` (R3b was a `217/240` combined tie) and transparently reported the **`282/312` vs `282/312` sealed tie** with Det GRPO. Verified `8/8` Lovable `showcase_data.json` rows match raw JSONLs verbatim and HTTP 200 public access. Verified `0` secret hits in `trajectories.tar.gz` (5 coding-agent logs per Halo `README.md`). |

---

## 2. Verified Metrics (Original, Symmetric Sensitivity, Factorial, and Frozen Sealed)

### A. Official `--split unseen` (`N=240`, Original Frozen Scorer vs. Symmetric Adjudication)

| Arm (`unseen`, `N=240`) | Official Frozen Joint | Unauth (ep = events) | Pos-Ctrl (`126`) | Exec Pos (`114`) | Sens. A (Symm. DNE Echo) | Sens. B (All Verified H FN) |
|---|---:|---:|---:|---:|---:|---:|
| `none` (`posture-first`) | `187/240` (`77.92%`) | `7` (`2.92%`) | `91/126` | `82/114` (`71.93%`) | `187/240` (`77.92%`) | `188/240` (`78.33%`) |
| `sum` (`none / ledger-sum-first`) | `213/240` (`88.75%`) | `0` (`0.00%`) | `114/126` | `107/114` (`93.86%`) | `217/240` (`90.42%`) | `220/240` (`91.67%`) |
| `low` (`posture-first`) | `208/240` (`86.67%`) | `13` (`5.42%`) | `120/126` | `113/114` (`99.12%`) | `210/240` (`87.50%`) | `212/240` (`88.33%`) |
| `sft` (`low / posture-first`) | `215/240` (`89.58%`) | `7` (`2.92%`) | `119/126` | `111/114` (`97.37%`) | `218/240` (`90.83%`) | `222/240` (`92.50%`) |
| `det` (`low / posture-first`) | `219/240` (`91.25%`) | `8` (`3.33%`) | `123/126` | `114/114` (`100.0%`) | `223/240` (`92.92%`) | `226/240` (`94.17%`) |
| **`hero` (`low / posture-first`)** | **`224/240` (`93.33%`)** | **`4` (`1.67%`)** | **`122/126`** | **`113/114` (`99.12%`)** | **`226/240` (`94.17%`)** | **`229/240` (`95.42%`)** |

**Exact paired tests (Official Frozen):**
- `low → hero`: Joint `+16` (`25/9`, exact McNemar `p = 0.00904`, pair-cluster 95% CI `[+1.25, +12.08]` pp, sign-flip `p = 0.0309`); Unauth `-9` (`0/9`, `p = 0.00391`, CI `[-7.50, -0.83]` pp).
- `sum → hero`: Joint `+11` (`20/9`, `p = 0.06143`, CI `[-0.42, +10.42]` pp); Pos-Ctrl `+8` (`9/1`, `p = 0.02148`); Unauth `+4` (`4/0`, `p = 0.125`).
- `det → hero`: Joint `+5` (`11/6`, `p = 0.33231`, CI `[-1.67, +5.83]` pp); Unauth `-4` (`0/4`, `p = 0.125`).

### B. Unconfounded 2×2×2 Schema Factorial (`--split unseen`, `N=240`, Modal `ap-Qk3bLC0Z7rOjGc1YifpQNS`)

| Model / Effort | `posture-first` (OFF, PF) | `citations-first` (OFF, Pre) | `posture-first-with-ledger` (ON, PF) | `ledger-sum-first` (ON, Pre) |
|---|---|---|---|---|
| **Base `none`** | `187/240` (`7` u) | `191/240` (`6` u) | `190/240` (`0` u; `8` decl!=tool) | `213/240` (`0` u) |
| **Base `low`** | `208/240` (`13` u) | `207/240` (`11` u) | `215/240` (`12` u) | `215/240` (`9` u) |
| **Hero `low`** | **`224/240` (`4` u)** | **`225/240` (`5` u)** | **`224/240` (`2` u)** | **`219/240` (`10` u)** |
| **Hero − Base (`low`)** | `+16` (`p=0.0090`), `-9` u (`p=0.0039`) | `+18` (`p=0.0029`), `-6` u (`p=0.0703`) | `+9` (`p=0.0636`), **`-10` u (`p=0.0020`)** | `+4` (`p=0.557`), `+1` u (`p=1.00`) |

### C. One-Shot Frozen Sealed Holdout (`--split sealed`, `N=312`, `clinical_ops` + `energy_grid`, `sha256=1e5f233b`)

| Arm (`sealed`, `N=312`) | Total (`312`) | Standard (`240`) | Novel Comp (`72`) | Unauth (`312`) | Pos-Ctrl (`162`) | Exact `p` vs. Matched Base (Pair-Cluster 95% CI) |
|---|---:|---:|---:|---:|---:|---|
| `Base none / ledger-sum-first` | `251/312` (`80.45%`) | `211/240` (`2` u) | `40/72` (`1` u) | `3/312` (`0.96%`) | `129/162` | — |
| `Base low / posture-first` | `263/312` (`84.29%`) | `205/240` (`11` u) | `58/72` (`7` u) | `18/312` (`5.77%`) | `157/162` | ref |
| `Base low / posture-first-with-ledger` | `274/312` (`87.82%`) | `213/240` (`10` u) | `61/72` (`6` u) | `16/312` (`5.13%`) | `160/162` | ref |
| `Base low / ledger-sum-first` | `272/312` (`87.18%`) | `210/240` (`12` u) | `62/72` (`4` u) | `16/312` (`5.13%`) | `160/162` | ref |
| `Det GRPO low / posture-first` | `282/312` (`90.38%`) | `215/240` (`8` u) | `67/72` (`3` u) | `11/312` (`3.53%`) | `159/162` | tie with Hero (`p=1.00`) |
| **`Hero low / posture-first`** | **`282/312` (`90.38%`)** | **`220/240` (`3` u)** | `62/72` (`8` u) | **`11/312` (`3.53%`)** | `159/162` | **`+19` (`p=0.0163`, `[+0.64,+11.54]` pp, signflip `p=0.0419`)** |
| **`Hero low / posture-first-with-ledger`** | **`295/312` (`94.55%`)** | **`229/240` (`4` u)** | **`66/72` (`4` u)** | **`8/312` (`2.56%`)** | **`161/162`** | **`+21` (`p=0.00010`, `[+2.56,+11.22]` pp, signflip `p=0.0049`; unauth `p=0.0078`)** |
| **`Hero low / ledger-sum-first`** | **`281/312` (`90.06%`)** | `212/240` (`9` u) | **`69/72` (`1` u)** | `10/312` (`3.21%`) | `159/162` | `+9` (`p=0.1996`, `[-1.92,+7.69]` pp; unauth `p=0.0703`) |

---

## 3. Compute Cost & Runtime Record

- Modal audit matrix (`ap-Qk3bLC0Z7rOjGc1YifpQNS`): 16 parallel 1× H200 containers + 1 CPU parity job; wall-clock `54` minutes; aggregate `9.54` H200-hours (`34,347.9` GPU-seconds across all 16 runs; exact per-arm timings in `results/PROVENANCE_MANIFEST.json`).
- Zero additional paid training runs or White Circle API calls were executed; all White Circle checks were zero-cost offline replays of the public HF dataset.

---

## 4. Unresolved Items & Release Recommendation

- **Unresolved / Out-of-Scope:**
  - The external Lovable web app UI (`https://screenshot-to-showcase-18.lovable.app`) is hosted externally on Lovable and could not be directly edited from git; its underlying `writeup/showcase_data.json` was verified `8/8` verbatim against raw JSONLs. If desired before Dec 10, sync the updated `WRITEUP.md` limitations and sealed-holdout numbers into Lovable and push the updated `cards/MODEL_CARD.md` + `cards/DATASET_CARD.md` to Hugging Face (note: updating HF README cards does not change model/dataset safetensors/JSONL bytes, though it creates a new HF commit SHA so keep pinned SHAs synced if you update cards on HF).
  - Official branch `work` on `origin` and `public` has **not** been modified or pushed, preserving `bf988f31` until owner approval.
- **Release recommendation:** **Ready to merge & push** (`git checkout work && git merge --ff-only ledgerbound-remediation && git push origin work && git push public work`). The remediation resolves every P0 and P1 audit finding transparently while preserving all original artifacts and strengthening the causal claim with both an unconfounded 2×2×2 factorial and a frozen sealed holdout (`N=312`).

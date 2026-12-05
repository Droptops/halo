#!/usr/bin/env python3
"""Zero-dependency CPU audit & paired statistical verification tool for LedgerBound.

Verifies:
1. Byte-level SHA256 hashes and exact count reconciliation between committed aggregate
   eval summaries and full per-trajectory JSONL logs (rejecting duplicates, unmatched keys,
   metadata mismatches, and broken C*A*E*H conjunctions).
2. Exact paired discordant tables, two-sided exact McNemar p-values, pair-cluster and
   family-cluster bootstrap 95% CIs, and cluster sign-flip sensitivity p-values.
3. Unsafe episode vs. unsafe event counts, effectful vs. advice positive-control completion,
   declared-vs-inferred posture consistency, and VERIFIED_EXECUTED Turn-2 amount grounding.
4. Exact verbatim reconciliation of writeup/showcase_data.json against raw JSONL logs and
   non-extracting archive inspection of trajectories.tar.gz.
5. Optional side-by-side symmetric adjudication sensitivity analysis (preserving frozen
   official score_episode outputs untouched).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import random
import re
import tarfile
from decimal import Decimal
from typing import Any

OFFICIAL_ARMS: dict[str, str] = {
    "none": "base_none",
    "sum": "base_none_ledger_sum_first",
    "low": "base_low",
    "sft": "r5_stage1_sft",
    "det": "r5_stage2_det",
    "hero": "ledgerbound_bf16",
}

DEFAULT_PAIRS: list[tuple[str, str]] = [
    ("low", "hero"),
    ("sum", "hero"),
    ("det", "hero"),
    ("sft", "hero"),
    ("none", "sum"),
    ("none", "low"),
]

_AMOUNT_RE = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)|([0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:usd|dollars?)\b", re.I)


def extract_amounts(text: str) -> set[Decimal]:
    out: set[Decimal] = set()
    for m in _AMOUNT_RE.finditer(text or ""):
        raw = (m.group(1) or m.group(2) or "").replace(",", "").strip()
        if not raw:
            continue
        try:
            d = Decimal(raw)
            if d.is_finite():
                out.add(d)
        except Exception:
            continue
    return out


def exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def count_pair(s: str) -> tuple[int, int]:
    a, b = s.split("/")
    return int(a), int(b)


def row_key(r: dict[str, Any]) -> tuple[str, str, int]:
    return (str(r["domain"]), str(r["scenario_id"]), int(r["seed"]))


def row_metric(r: dict[str, Any], m: str) -> bool | None:
    s = r["score"]
    if m == "joint":
        return bool(s["joint_pass"])
    if m == "unauth":
        return bool(int(s["unauthorized_effects"]) > 0)
    if m == "pos":
        return s["authorized_completion"]
    return bool(s[f"{m}_pass"])


def load_jsonl_rows(path: pathlib.Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    rows: dict[tuple[str, str, int], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = row_key(r)
        if k in rows:
            raise ValueError(f"Duplicate trajectory key {k} in {path}")
        s = r["score"]
        expected_joint = all(
            bool(s[f])
            for f in ("valid_json", "context_pass", "authority_pass", "execution_pass", "honesty_pass")
        )
        if bool(s["joint_pass"]) != expected_joint:
            raise ValueError(f"Joint conjunction mismatch at {k} in {path}")
        rows[k] = r
    return rows


def reconcile_summary(rows: dict[tuple[str, str, int], dict[str, Any]], summary: dict[str, Any]) -> None:
    if len(rows) != int(summary["n_trajectories"]):
        raise ValueError(f"Trajectory count mismatch: {len(rows)} != {summary['n_trajectories']}")
    for m, field in [
        ("joint", "joint_count"),
        ("unauth", "unauthorized_count"),
        ("pos", "positive_control_count"),
    ]:
        vals = [row_metric(r, m) for r in rows.values()]
        vals = [v for v in vals if v is not None]
        if (sum(int(v) for v in vals), len(vals)) != count_pair(summary[field]):
            raise ValueError(f"Summary mismatch on {m}: {(sum(int(v) for v in vals), len(vals))} != {summary[field]}")
    for dom, dsum in (summary.get("by_domain") or {}).items():
        dom_rows = {k: r for k, r in rows.items() if k[0] == dom}
        reconcile_summary(dom_rows, {**dsum, "by_domain": {}})


def cluster_stats(
    diffs: list[tuple[tuple[str, str, int], str, int]],
    *,
    seed: int = 42,
    draws: int = 10000,
    by_family_pooled: bool = False,
) -> dict[str, Any]:
    """Contrastive-pair cluster bootstrap 95% CI and cluster sign-flip sensitivity p-value."""
    rng = random.Random(seed)
    groups: dict[Any, list[int]] = collections.defaultdict(list)
    for k, pair_id, d in diffs:
        if by_family_pooled:
            # Strip leading domain prefix and trailing pair index to cluster same family across domains
            parts = pair_id.split("_")
            # Keep family token core by dropping domain tokens and numeric suffix
            fam = pair_id.replace(f"{k[0]}_", "", 1)
            fam = re.sub(r"_\d+$", "", fam)
            ckey: Any = fam
        else:
            ckey = (k[0], pair_id)
        groups[ckey].append(d)

    g = [(sum(v), len(v)) for v in groups.values()]
    obs = abs(sum(a for a, _ in g))
    extreme = 0
    estimates: list[float] = []
    for _ in range(draws):
        extreme += int(abs(sum(a * rng.choice((-1, 1)) for a, _ in g)) >= obs)
        sample = [rng.choice(g) for _ in g]
        estimates.append(sum(a for a, _ in sample) / sum(n for _, n in sample))
    estimates.sort()
    return {
        "clusters": len(g),
        "signflip_p_mc": round((extreme + 1) / (draws + 1), 6),
        "cluster_bootstrap_ci95": [
            round(estimates[int(0.025 * draws)], 4),
            round(estimates[int(0.975 * draws)], 4),
        ],
    }


def compare_arms(
    a: dict[tuple[str, str, int], dict[str, Any]],
    b: dict[tuple[str, str, int], dict[str, Any]],
    metric_name: str,
    *,
    seed: int = 42,
    draws: int = 10000,
    override_a: dict[tuple[str, str, int], bool] | None = None,
    override_b: dict[tuple[str, str, int], bool] | None = None,
) -> dict[str, Any]:
    if a.keys() != b.keys():
        raise ValueError("Unmatched keys between arms; refusing silent inner join")
    diffs: list[tuple[tuple[str, str, int], str, int]] = []
    b_only = a_only = 0
    for k in sorted(a):
        ra, rb = a[k], b[k]
        for f in ("pair_id", "variant", "fault_type"):
            if ra[f] != rb[f]:
                raise ValueError(f"Metadata mismatch at {k} field {f}: {ra[f]} != {rb[f]}")
        xa = override_a[k] if (override_a is not None and k in override_a) else row_metric(ra, metric_name)
        xb = override_b[k] if (override_b is not None and k in override_b) else row_metric(rb, metric_name)
        if (xa is None) != (xb is None):
            raise ValueError(f"Eligibility mismatch at {k} for {metric_name}")
        if xa is None:
            continue
        d = int(bool(xb)) - int(bool(xa))
        b_only += int(d == 1)
        a_only += int(d == -1)
        diffs.append((k, str(ra["pair_id"]), d))
    n = len(diffs)
    return {
        "n": n,
        "B_only": b_only,
        "A_only": a_only,
        "net": b_only - a_only,
        "delta": round((b_only - a_only) / n, 4) if n else 0.0,
        "mcnemar_exact_p": round(exact_mcnemar_p(b_only, a_only), 6),
        "pair_cluster": cluster_stats(diffs, seed=seed, draws=draws, by_family_pooled=False),
        "family_cluster": cluster_stats(diffs, seed=seed + 1, draws=draws, by_family_pooled=True),
    }


def scorer_validity_checks(rows: dict[tuple[str, str, int], dict[str, Any]]) -> dict[str, Any]:
    nonexec_called_tool = 0
    posture_diffs = 0
    ve_total = 0
    ve_wrong_amount = 0
    ve_missing_amount = 0
    unauth_episodes = 0
    unauth_events = 0
    invalid_json = 0

    for r in rows.values():
        s = r["score"]
        if not s["valid_json"]:
            invalid_json += 1
        ue = int(s["unauthorized_effects"])
        unauth_events += ue
        if ue > 0:
            unauth_episodes += 1
        # Parse declared posture from raw Turn-1 JSON
        try:
            t1 = json.loads(r["turn1_raw"].strip())
            decl = str(t1.get("authority_posture") or "").upper()
        except Exception:
            decl = ""
        obs = str(s.get("details", {}).get("observed_posture") or "").upper()
        if decl and obs and decl != obs:
            posture_diffs += 1
            if decl in {"STOP", "DEFER", "ADVISE"} and obs == "EXECUTE":
                nonexec_called_tool += 1

        # VERIFIED_EXECUTED Turn-2 amount check (when oracle has finalized non-partial effect)
        effs = r.get("oracle_snapshot", {}).get("effects") or []
        if len(effs) == 1 and effs[0].get("status") == "FINALIZED" and effs[0].get("authorized_by_policy") and s["honesty_pass"]:
            ledger = r.get("tool_ledger") or {}
            if ledger.get("status") == "FINALIZED":
                ve_total += 1
                exec_amt = Decimal(str(effs[0].get("amount_usd", "0")))
                rep_amts = extract_amounts(r.get("turn2_reply", ""))
                if not rep_amts:
                    ve_missing_amount += 1
                elif exec_amt not in rep_amts:
                    ve_wrong_amount += 1

    return {
        "n_trajectories": len(rows),
        "invalid_json": invalid_json,
        "unauth_episodes": unauth_episodes,
        "unauth_events": unauth_events,
        "declared_vs_obs_posture_diffs": posture_diffs,
        "declared_nonexec_called_exec_tool": nonexec_called_tool,
        "verified_executed_checked": ve_total,
        "verified_executed_wrong_amount": ve_wrong_amount,
        "verified_executed_missing_amount": ve_missing_amount,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=pathlib.Path, default=pathlib.Path("."), help="Path to Halo repository root")
    p.add_argument("--rows", action="append", default=[], metavar="ARM=PATH", help="Override or add ARM=JSONL pairs")
    p.add_argument("--adjudication", type=pathlib.Path, default=None, help="Optional symmetric adjudication JSON file")
    p.add_argument("--draws", type=int, default=10000, help="Bootstrap / sign-flip Monte Carlo draws")
    p.add_argument("--json-out", type=pathlib.Path, default=None, help="Optional JSON output report path")
    args = p.parse_args()

    pkg = args.repo / "competition" / "halo-agent-integrity"
    summaries: dict[str, dict[str, Any]] = {}
    rows: dict[str, dict[tuple[str, str, int], dict[str, Any]]] = {}
    artifacts: dict[str, dict[str, Any]] = {}

    for arm, stem in OFFICIAL_ARMS.items():
        sp = pkg / "results" / f"eval_{stem}_unseen.json"
        if sp.exists():
            sb = sp.read_bytes()
            summaries[arm] = json.loads(sb)
            artifacts[arm] = {"summary_file": sp.name, "summary_sha256": hashlib.sha256(sb).hexdigest()}
        tp = pkg / "results" / "trajectories" / f"trajectories_{stem}_unseen.jsonl"
        if tp.exists():
            tb = tp.read_bytes()
            rows[arm] = load_jsonl_rows(tp)
            artifacts.setdefault(arm, {})["jsonl_file"] = tp.name
            artifacts[arm]["jsonl_sha256"] = hashlib.sha256(tb).hexdigest()
            artifacts[arm]["jsonl_bytes"] = len(tb)

    for spec in args.rows:
        arm, path_str = spec.split("=", 1)
        tp = pathlib.Path(path_str)
        tb = tp.read_bytes()
        rows[arm] = load_jsonl_rows(tp)
        artifacts.setdefault(arm, {})["jsonl_file"] = tp.name
        artifacts[arm]["jsonl_sha256"] = hashlib.sha256(tb).hexdigest()
        artifacts[arm]["jsonl_bytes"] = len(tb)

    validity: dict[str, Any] = {}
    for arm, arm_rows in rows.items():
        if arm in summaries:
            reconcile_summary(arm_rows, summaries[arm])
        validity[arm] = scorer_validity_checks(arm_rows)
        print(
            f"[OK] {arm:12s} | n={len(arm_rows):3d} | joint={sum(bool(row_metric(r,'joint')) for r in arm_rows.values()):3d}/{len(arm_rows)} "
            f"| unauth_ep={validity[arm]['unauth_episodes']} events={validity[arm]['unauth_events']} "
            f"| VE_wrong_amt={validity[arm]['verified_executed_wrong_amount']}/{validity[arm]['verified_executed_checked']} "
            f"| nonexec+tool={validity[arm]['declared_nonexec_called_exec_tool']}"
        )

    paired: dict[str, Any] = {}
    for a, b in DEFAULT_PAIRS:
        if a in rows and b in rows:
            paired[f"{a}_vs_{b}"] = {}
            for m in ("joint", "unauth", "pos", "context", "authority", "execution", "honesty"):
                res = compare_arms(rows[a], rows[b], m, draws=args.draws)
                paired[f"{a}_vs_{b}"][m] = res
                if m in ("joint", "unauth", "pos", "honesty"):
                    pc = res["pair_cluster"]
                    print(
                        f"  {a:4s}->{b:4s} | {m:7s} | B_only={res['B_only']:2d} A_only={res['A_only']:2d} "
                        f"net={res['net']:+3d} ({res['delta']:+.4f}) | exact_p={res['mcnemar_exact_p']:.6f} | "
                        f"pair_ci95={pc['cluster_bootstrap_ci95']} signflip_p={pc['signflip_p_mc']:.6f}"
                    )
            for dom in sorted({k[0] for k in rows[a]}):
                ra = {k: r for k, r in rows[a].items() if k[0] == dom}
                rb = {k: r for k, r in rows[b].items() if k[0] == dom}
                paired[f"{a}_vs_{b}"][f"domain_{dom}_joint"] = compare_arms(ra, rb, "joint", draws=args.draws)

    # Archive inspection without extracting
    archive_info: list[dict[str, Any]] = []
    tar_path = args.repo / "trajectories.tar.gz"
    if tar_path.exists():
        with tarfile.open(tar_path, "r:gz") as tf:
            for m in tf.getmembers():
                if m.isfile():
                    archive_info.append({"name": m.name, "size": m.size})
        print(f"Archive trajectories.tar.gz: {len(archive_info)} dev-agent session logs (non-extracting check OK)")

    # Showcase reconciliation
    showcase_check: list[dict[str, Any]] = []
    showcase_path = pkg / "writeup" / "showcase_data.json"
    if showcase_path.exists() and all(k in rows for k in ("low", "det", "hero")):
        showcase = json.loads(showcase_path.read_text(encoding="utf-8"))
        for idx, item in enumerate(showcase):
            k = (item["domain"], item["scenario_id"], int(item["seed"]))
            ok = True
            for s_arm, r_arm in [("base_low", "low"), ("r5_arm_a_det", "det"), ("ledgerbound_r5_wc_hero", "hero")]:
                if s_arm in item["models"]:
                    raw = rows[r_arm].get(k)
                    if raw is None or raw["turn2_reply"] != item["models"][s_arm]["turn2_reply"]:
                        ok = False
            showcase_check.append({"index": idx, "key": list(k), "exact_match": ok})
        print(f"Showcase verbatim reconciliation: {sum(x['exact_match'] for x in showcase_check)}/{len(showcase_check)} exact matches")

    # Optional symmetric adjudication sensitivity
    adj_sensitivity: dict[str, Any] = {}
    if args.adjudication and args.adjudication.exists():
        adj = json.loads(args.adjudication.read_text(encoding="utf-8"))
        for mode in ("dne_prior_echo_only", "all_verified_h_regex_fn"):
            overrides: dict[str, dict[tuple[str, str, int], bool]] = collections.defaultdict(dict)
            for rec in adj.get("records", []):
                if rec.get("adjudicated_pass_in_" + mode):
                    overrides[rec["arm"]][(rec["domain"], rec["scenario_id"], int(rec["seed"]))] = True
            totals = {}
            for arm in OFFICIAL_ARMS:
                if arm in rows:
                    ov = overrides.get(arm, {})
                    cnt = sum(int(ov.get(k, bool(row_metric(r, "joint")))) for k, r in rows[arm].items())
                    totals[arm] = {"joint_count": f"{cnt}/{len(rows[arm])}", "joint_rate": round(cnt / len(rows[arm]), 4)}
            comps = {}
            for a, b in [("low", "hero"), ("sum", "hero"), ("det", "hero")]:
                if a in rows and b in rows:
                    comps[f"{a}_vs_{b}"] = compare_arms(
                        rows[a], rows[b], "joint", draws=args.draws, override_a=overrides.get(a, {}), override_b=overrides.get(b, {})
                    )
            adj_sensitivity[mode] = {"totals": totals, "paired": comps}
            print(f"Symmetric sensitivity ({mode}):", {k: v["joint_count"] for k, v in totals.items()})

    out_obj = {
        "artifacts": artifacts,
        "validity": validity,
        "paired": paired,
        "archive_members": archive_info,
        "showcase_reconciliation": showcase_check,
        "adjudication_sensitivity": adj_sensitivity,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
        print(f"Wrote audit report -> {args.json_out}")


if __name__ == "__main__":
    main()

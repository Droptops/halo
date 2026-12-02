"""Modal 1-GPU launcher for LedgerBound (Halo 1.3.0 + Inkling-2-Mini eval, SFT, Offline GRPO, White Circle scoring).

Follows Halo's human-docs/modal.md:
- Pinned Halo image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 1x B200 (180 GB).
- Modal Volume v2 (`ledgerbound-runs`) mounted at `/mnt/halo` (caches HF weights, datasets, checkpoints, evals).
- Mounts local `halo_integrity/` and `configs/` into `/project` without modifying the image's pyproject.toml.

Usage:
    # 1. Verify 1x B200 Halo 1.3.0 container + dry-run eval (no secrets required)
    modal run competition/halo-agent-integrity/configs/modal_launcher.py::smoke_test

    # 2. Run Day-2 Go/No-Go Base Inkling-2-Mini eval (public model, no secrets required)
    modal run competition/halo-agent-integrity/configs/modal_launcher.py::eval_model --split heldout --seeds 42 --limit 8
    modal run competition/halo-agent-integrity/configs/modal_launcher.py::eval_model --split heldout --seeds 42,137,2026 --include-general-check

    # 3. Score multi-turn rollouts with White Circle view:full checklist (requires whitecircle-secret)
    modal run competition/halo-agent-integrity/configs/modal_launcher.py::score_whitecircle

    # 4. Train Arm A (`det`) or Arm B (`wc`) 1-GPU Inkling-2-Mini LoRA Offline GRPO
    modal run competition/halo-agent-integrity/configs/modal_launcher.py::train_offline_grpo --arm det
    modal run competition/halo-agent-integrity/configs/modal_launcher.py::train_offline_grpo --arm wc --hub-model-id Droptops/Inkling-2-Mini-LedgerBound
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("ledgerbound-halo")
_HF_SECRETS = [modal.Secret.from_name("huggingface-secret")] if os.environ.get("MODAL_HF_SECRET") == "1" else []
_WC_SECRETS = [modal.Secret.from_name("whitecircle-secret")] if os.environ.get("MODAL_WC_SECRET") == "1" else []

image = (
    # Use Hopper 1.3.0 on 1x H200 (141 GB) by default: cheaper and much faster to schedule than B200.
    # Switch to `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` + `gpu="B200"` if needed.
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace:/project",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(PROJECT_ROOT / "halo_integrity", remote_path="/project/halo_integrity")
    .add_local_dir(PROJECT_ROOT / "configs", remote_path="/project/configs")
)

volume = modal.Volume.from_name("ledgerbound-runs", create_if_missing=True, version=2)


def _ensure_dirs() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "data", "checkpoints", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    timeout=1800,
)
def smoke_test() -> int:
    """Quick 1-GPU Halo 1.3.0 environment check (verifies GPU, Halo CLI, and dry-run eval)."""
    _ensure_dirs()
    subprocess.run(["nvidia-smi"], check=True)
    subprocess.run(["halo", "launch", "--list"], check=True, cwd="/workspace")
    rc = subprocess.run(
        [
            "python",
            "-m",
            "halo_integrity.eval_runner",
            "--split",
            "heldout",
            "--include-general-check",
            "--dry-run-oracle",
            "--output-dir",
            "/mnt/halo/evals/smoke",
        ],
        check=True,
        cwd="/project",
    ).returncode
    volume.commit()
    return rc


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    timeout=3600,
)
def eval_model(
    model: str = "thinkingmachines/Inkling-2-Mini",
    adapter_path: str = "",
    split: str = "heldout",
    seeds: str = "42,137,2026",
    limit: int = 0,
    temperature: float = 0.2,
    reasoning_effort: str = "low",
    max_tokens: int = 1024,
    include_general_check: bool = True,
    tag: str = "base",
) -> dict:
    """Run direct single-GPU HF Transformers (+ optional LoRA adapter) LedgerBound eval on 1x B200."""
    _ensure_dirs()
    out_dir = f"/mnt/halo/evals/{tag}_{split}"
    cmd = [
        "python",
        "-m",
        "halo_integrity.eval_runner",
        "--local-hf",
        "--model",
        model,
        "--split",
        split,
        "--seeds",
        seeds,
        "--temperature",
        str(temperature),
        "--reasoning-effort",
        reasoning_effort,
        "--max-tokens",
        str(max_tokens),
        "--output-dir",
        out_dir,
    ]
    if adapter_path:
        cmd.extend(["--adapter-path", adapter_path])
    if limit > 0:
        cmd.extend(["--limit", str(limit)])
    if include_general_check:
        cmd.append("--include-general-check")

    subprocess.run(cmd, check=True, cwd="/project")
    volume.commit()
    summary_path = Path(out_dir) / f"eval_summary_{split}.json"
    return json.loads(summary_path.read_text(encoding="utf-8"))


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    secrets=_WC_SECRETS,
    timeout=600,
)
def create_wc_policies(
    environment_id: str,
    region: str = "us",
    dry_run: bool = False,
) -> str:
    """CPU-only Modal job: registers configs/whitecircle_policies.json via Halo CLI and prints policy IDs."""
    cmd = [
        "halo",
        "run",
        "create-whitecircle-policies",
        "--environment-id",
        environment_id,
        "--policies",
        "/project/configs/whitecircle_policies.json",
    ]
    if region != "us":
        cmd.extend(["--region", region])
    if dry_run:
        cmd.append("--dry-run")
    res = subprocess.run(cmd, check=True, cwd="/workspace", capture_output=True, text=True)
    print(res.stdout)
    if res.stderr:
        print(res.stderr)
    return res.stdout


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=_WC_SECRETS,
    timeout=2 * 3600,
)
def score_whitecircle(
    input_jsonl: str = "/mnt/halo/data/offline_grpo_for_whitecircle.jsonl",
    wc_scored_jsonl: str = "/mnt/halo/data/offline_grpo_wc_scored.jsonl",
    merged_jsonl: str = "/mnt/halo/data/offline_grpo_wc_hero.jsonl",
    wc_weight: float = 0.35,
    veto_threshold: float = 0.40,
) -> int:
    """CPU-only Modal job: runs Halo's `score-offline-grpo` against White Circle API and merges with r_det."""
    _ensure_dirs()
    subprocess.run(
        [
            "halo",
            "run",
            "score-offline-grpo",
            "/project/configs/whitecircle_offline_scoring.yaml",
            "--input",
            input_jsonl,
            "--output",
            wc_scored_jsonl,
        ],
        check=True,
        cwd="/workspace",
    )
    rc = subprocess.run(
        [
            "python",
            "-m",
            "halo_integrity.dataset_builder",
            "merge-wc",
            "--wc-scored",
            wc_scored_jsonl,
            "--output",
            merged_jsonl,
            "--wc-weight",
            str(wc_weight),
            "--veto-threshold",
            str(veto_threshold),
        ],
        check=True,
        cwd="/project",
    ).returncode
    volume.commit()
    return rc


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=_HF_SECRETS,
    timeout=4 * 3600,
)
def train_offline_grpo(
    arm: str = "wc",
    max_steps: int = -1,
    hub_model_id: str = "",
) -> int:
    """Train Arm A (`det`) or Arm B (`wc`) 1-GPU Inkling-2-Mini LoRA Offline GRPO on Modal B200."""
    _ensure_dirs()
    cfg = (
        "/project/configs/inkling2_mini_offline_grpo_det.yaml"
        if arm == "det"
        else "/project/configs/inkling2_mini_offline_grpo_wc.yaml"
    )
    cmd = ["halo", "launch", "grpo/offline", cfg, "-n", "1", "--report_to=none"]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    if hub_model_id:
        cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}"])
    rc = subprocess.run(cmd, check=True, cwd="/workspace").returncode
    volume.commit()
    return rc

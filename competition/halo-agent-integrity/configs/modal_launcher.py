"""Modal 1-GPU launcher for Halo 1.3.0 (Inkling-2-Mini SFT, Offline GRPO, and White Circle scoring).

Follows Halo's human-docs/modal.md:
- Pinned Halo image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 1x B200 (180 GB)
  (or switch to `hopper-1.3.0` + `gpu="H200"`).
- Modal Volume v2 (`halo-integrity-runs`) mounted at `/mnt/halo`.
- Mounts local `configs/` and `halo_integrity/` read-only so your scripts and configs run
  cleanly inside Halo 1.3.0 without modifying the image's pyproject.toml.

Prerequisites (run once locally):
    pip install -U modal
    modal setup
    modal secret create huggingface-secret HF_TOKEN=hf_...
    modal secret create whitecircle-secret WHITECIRCLE_API_KEY=wcus-...

Usage:
    modal run configs/modal_launcher.py::smoke_test
    modal run configs/modal_launcher.py::score_whitecircle --env-id <WC_ENV_ID>
    modal run configs/modal_launcher.py::train_offline_grpo --arm det --hub-model-id Droptops/inkling2-mini-integrity-det
    modal run configs/modal_launcher.py::train_offline_grpo --arm wc  --hub-model-id Droptops/inkling2-mini-integrity-wc
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("halo-agent-integrity")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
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

volume = modal.Volume.from_name("halo-integrity-runs", create_if_missing=True, version=2)


def _ensure_dirs() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "data", "checkpoints", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def smoke_test() -> int:
    """Quick 1-GPU Halo 1.3.0 + Inkling-2-Mini environment check (verifies GPU, Halo CLI, and dry-run eval)."""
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
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
    ],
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
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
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

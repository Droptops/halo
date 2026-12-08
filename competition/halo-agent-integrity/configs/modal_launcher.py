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
_HF_SECRETS = [modal.Secret.from_name("huggingface-secret")]
_WC_SECRETS = [modal.Secret.from_name("whitecircle-secret")]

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
    .add_local_dir(PROJECT_ROOT.parent.parent / "halo", remote_path="/workspace/halo")
    .add_local_dir(PROJECT_ROOT.parent.parent / "scripts", remote_path="/workspace/scripts")
    .add_local_dir(PROJECT_ROOT / "halo_integrity", remote_path="/project/halo_integrity")
    .add_local_dir(PROJECT_ROOT / "configs", remote_path="/project/configs")
    .add_local_dir(PROJECT_ROOT / "cards", remote_path="/project/cards")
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
    secrets=_HF_SECRETS,
    timeout=3600,
)
def eval_model(
    model: str = "thinkingmachines/Inkling-2-Mini",
    revision: str = "",
    adapter_path: str = "",
    split: str = "heldout",
    seeds: str = "42,137,2026",
    sealed_seed: int = 20261205,
    limit: int = 0,
    temperature: float = 0.2,
    reasoning_effort: str = "none",
    schema_order: str = "posture-first",
    max_tokens: int = 512,
    batch_size: int = 8,
    include_general_check: bool = True,
    tag: str = "base",
) -> dict:
    """Run direct single-GPU HF Transformers (+ optional LoRA adapter) LedgerBound eval on 1x H200."""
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
        "--sealed-seed",
        str(sealed_seed),
        "--temperature",
        str(temperature),
        "--reasoning-effort",
        reasoning_effort,
        "--schema-order",
        schema_order,
        "--max-tokens",
        str(max_tokens),
        "--batch-size",
        str(batch_size),
        "--output-dir",
        out_dir,
    ]
    if revision:
        cmd.extend(["--revision", revision])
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
    print(res.stdout)  # noqa: T201
    if res.stderr:
        print(res.stderr)  # noqa: T201
    return res.stdout


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=_HF_SECRETS,
    timeout=3 * 3600,
)
def collect_rollouts(
    model: str = "thinkingmachines/Inkling-2-Mini",
    adapter_path: str = "",
    train_seed: int = 42,
    cycles: int = 2,
    fast_samples: int = 4,
    deliberative_samples: int = 2,
    batch_size: int = 20,
    max_tokens: int = 384,
    deliberative_max_tokens: int = 768,
    temperature: float = 0.85,
    reasoning_effort: str = "none",
    limit: int = 0,
    output_dir: str = "/mnt/halo/data",
) -> dict:
    """Collect adaptive Deliberative-to-Fast + Self-Revised rollouts on 1x H200 (3 disjoint train domains)."""
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "halo_integrity.dataset_builder",
        "collect",
        "--local-hf",
        "--model",
        model,
        "--train-seed",
        str(train_seed),
        "--cycles",
        str(cycles),
        "--fast-samples",
        str(fast_samples),
        "--deliberative-samples",
        str(deliberative_samples),
        "--batch-size",
        str(batch_size),
        "--max-tokens",
        str(max_tokens),
        "--deliberative-max-tokens",
        str(deliberative_max_tokens),
        "--temperature",
        str(temperature),
        "--reasoning-effort",
        reasoning_effort,
        "--output-dir",
        output_dir,
    ]
    if adapter_path:
        cmd.extend(["--adapter-path", adapter_path])
    if limit > 0:
        cmd.extend(["--limit", str(limit)])
    subprocess.run(cmd, check=True, cwd="/project")
    volume.commit()
    return json.loads((Path(output_dir) / "dataset_manifest.json").read_text(encoding="utf-8"))


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=_HF_SECRETS,
    timeout=3 * 3600,
)
def collect_sft(
    model: str = "thinkingmachines/Inkling-2-Mini",
    adapter_path: str = "",
    train_seed: int = 1042,
    cycles: int = 6,
    batch_size: int = 24,
    reasoning_effort: str = "none",
    limit: int = 0,
    merge_existing: str = "/mnt/halo/data/sft_warmstart.jsonl",
    output: str = "/mnt/halo/data/sft_warmstart_scaled.jsonl",
) -> dict:
    """Fast 1-pass + repair collector for verified Inkling-2-Mini SFT trajectories on 1x H200."""
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "halo_integrity.dataset_builder",
        "collect-sft",
        "--model",
        model,
        "--train-seed",
        str(train_seed),
        "--cycles",
        str(cycles),
        "--batch-size",
        str(batch_size),
        "--reasoning-effort",
        reasoning_effort,
        "--output",
        output,
    ]
    if adapter_path:
        cmd.extend(["--adapter-path", adapter_path])
    if merge_existing:
        cmd.extend(["--merge-existing", merge_existing])
    if limit > 0:
        cmd.extend(["--limit", str(limit)])
    subprocess.run(cmd, check=True, cwd="/project")
    volume.commit()
    return json.loads(Path(output).with_suffix(".manifest.json").read_text(encoding="utf-8"))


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
    wc_weight: float = 0.50,
    veto_threshold: float = 0.40,
    min_interval: float = 1.05,
    turn_type_filter: str = "reporting_turn2",
    limit_rows: int = 0,
    overwrite: bool = False,
) -> int:
    """CPU-only Modal job: scores Offline-GRPO completions via Halo WhiteCircleScorer with rate pacing and merges with r_det."""
    _ensure_dirs()
    score_cmd = [
        "python",
        "-m",
        "halo_integrity.dataset_builder",
        "score-wc-paced",
        "--config",
        "/project/configs/whitecircle_offline_scoring.yaml",
        "--input",
        input_jsonl,
        "--output",
        wc_scored_jsonl,
        "--min-interval",
        str(min_interval),
    ]
    if turn_type_filter:
        score_cmd.extend(["--turn-type-filter", turn_type_filter])
    if limit_rows > 0:
        score_cmd.extend(["--limit-rows", str(limit_rows)])
    if overwrite:
        score_cmd.append("--overwrite")
    subprocess.run(score_cmd, check=True, cwd="/project")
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
def train_sft(
    config_path: str = "/project/configs/inkling2_mini_sft_warmstart.yaml",
    dataset_path: str = "",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-sft-warmstart",
    epochs: float = 3.0,
    lr: float = 1.0e-4,
) -> int:
    """Train Stage-1 1-GPU Inkling-2-Mini LoRA SFT warm-start on Modal H200."""
    _ensure_dirs()
    cfg_path = config_path
    if dataset_path:
        import yaml  # noqa: PLC0415
        cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
        cfg["dataset"] = [dataset_path]
        tmp_cfg = Path("/mnt/halo/tmp/sft_override.yaml")
        tmp_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        cfg_path = str(tmp_cfg)
    cmd = [
        "halo",
        "launch",
        "sft",
        cfg_path,
        "-n",
        "1",
        "--report_to=none",
        f"--output_dir={output_dir}",
        f"--num_train_epochs={epochs}",
        f"--learning_rate={lr}",
    ]
    rc = subprocess.run(cmd, check=True, cwd="/workspace").returncode
    volume.commit()
    return rc


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=_HF_SECRETS,
    timeout=2 * 3600,
)
def merge_adapter(
    base_model: str = "thinkingmachines/Inkling-2-Mini",
    adapter_dir: str = "/mnt/halo/checkpoints/inkling2-mini-sft-warmstart",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-sft-merged",
) -> int:
    """Merge a trained Inkling-2-Mini PEFT LoRA adapter into a clean bf16 HF checkpoint for Stage-2 GRPO."""
    _ensure_dirs()
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    # If adapter_dir holds checkpoint-* subdirs and no adapter_config.json at root, pick the latest checkpoint
    ad = Path(adapter_dir)
    if not (ad / "adapter_config.json").exists():
        ckpts = sorted(
            [p for p in ad.glob("checkpoint-*") if (p / "adapter_config.json").exists()],
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if not ckpts:
            raise FileNotFoundError(f"No adapter_config.json found under {adapter_dir}")
        ad = ckpts[-1]
    print(f"Merging adapter {ad} into {base_model} -> {output_dir}")  # noqa: T201
    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForImageTextToText.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, str(ad))
    model = model.merge_and_unload()
    # Drop quantization_config (modelopt) after bf16 dequantization so Halo loads cleanly as bf16
    if hasattr(model.config, "quantization_config"):
        delattr(model.config, "quantization_config")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
    volume.commit()
    print(f"Merged bf16 checkpoint saved to {output_dir}")  # noqa: T201
    return 0


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=_HF_SECRETS,
    timeout=4 * 3600,
)
def train_offline_grpo(
    arm: str = "wc",
    model_path: str = "",
    dataset_path: str = "",
    max_steps: int = -1,
    epochs: float = 0.0,
    max_completion_length: int = 0,
    output_dir: str = "",
    lr: float = 0.0,
    kl_beta: float = -1.0,
    pg_formulation: str = "",
    hub_model_id: str = "",
) -> int:
    """Train Arm A (`det`) or Arm B (`wc`) 1-GPU Inkling-2-Mini LoRA Offline GRPO on Modal H200."""
    _ensure_dirs()
    cfg = (
        "/project/configs/inkling2_mini_offline_grpo_det.yaml"
        if arm == "det"
        else "/project/configs/inkling2_mini_offline_grpo_wc.yaml"
    )
    if dataset_path:
        import yaml  # noqa: PLC0415
        cfg_obj = yaml.safe_load(Path(cfg).read_text(encoding="utf-8"))
        cfg_obj["dataset"] = [dataset_path]
        tmp_cfg = Path(f"/mnt/halo/tmp/grpo_{arm}_override.yaml")
        tmp_cfg.write_text(yaml.safe_dump(cfg_obj, sort_keys=False), encoding="utf-8")
        cfg = str(tmp_cfg)
    cmd = ["halo", "launch", "grpo/offline", cfg, "-n", "1", "--report_to=none"]
    if model_path:
        cmd.append(f"--model_name_or_path={model_path}")
    if output_dir:
        cmd.append(f"--output_dir={output_dir}")
    if lr > 0.0:
        cmd.append(f"--learning_rate={lr}")
    if kl_beta >= 0.0:
        cmd.append(f"--kl_beta={kl_beta}")
    if pg_formulation:
        cmd.append(f"--policy_gradient_formulation={pg_formulation}")
    if epochs > 0.0:
        cmd.append(f"--num_train_epochs={epochs}")
    if max_completion_length > 0:
        cmd.append(f"--max_completion_length={max_completion_length}")
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
        if max_steps <= 20:
            cmd.extend(["--save_strategy=no", "--eval_strategy=no"])
    if hub_model_id:
        cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}"])
    rc = subprocess.run(cmd, check=True, cwd="/workspace").returncode
    volume.commit()
    return rc


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=_HF_SECRETS,
    timeout=3600,
)
def push_model_to_hub(
    checkpoint_dir: str = "/mnt/halo/checkpoints/r5-stage2-grpo-wc-merged",
    repo_id: str = "Droptops/Inkling-2-Mini-LedgerBound",
    card_path: str = "/project/cards/MODEL_CARD.md",
    private: bool = True,
    recreate: bool = False,
) -> str:
    """CPU-only Modal job: uploads merged bf16 checkpoint + Model Card to Hugging Face (private by default)."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    api = HfApi(token=os.environ["HF_TOKEN"])
    if recreate:
        try:
            api.delete_repo(repo_id=repo_id, repo_type="model")
            print(f"Cleared prior staged repo {repo_id} to free private LFS quota")  # noqa: T201
        except Exception as exc:
            print(f"delete_repo skipped ({exc})")  # noqa: T201
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=checkpoint_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload LedgerBound merged bf16 checkpoint for White Circle Halo Competition",
    )
    if card_path and Path(card_path).exists():
        api.upload_file(
            path_or_fileobj=card_path,
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Add LedgerBound Model Card (White Circle Halo Competition)",
        )
    print(f"Uploaded model {checkpoint_dir} -> https://huggingface.co/{repo_id} (private={private})")  # noqa: T201
    return f"https://huggingface.co/{repo_id}"


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=_HF_SECRETS,
    timeout=3600,
)
def push_dataset_to_hub(
    repo_id: str = "Droptops/ledgerbound-integrity-grpo",
    card_path: str = "/project/cards/DATASET_CARD.md",
    private: bool = True,
) -> str:
    """CPU-only Modal job: uploads exact LedgerBound training JSONLs + Dataset Card to Hugging Face (private by default)."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    files = [
        ("/mnt/halo/data_r5/sft_thinking_r5_curriculum.jsonl", "sft_thinking.jsonl"),
        ("/mnt/halo/data_r5_s2/offline_grpo_det.jsonl", "offline_grpo_det.jsonl"),
        ("/mnt/halo/data_r5_s2/offline_grpo_wc_hero.jsonl", "offline_grpo_wc_hero.jsonl"),
        ("/mnt/halo/data_r5_s2/offline_grpo_wc_scored.jsonl", "offline_grpo_wc_scored.jsonl"),
    ]
    for src, dst in files:
        if not Path(src).exists():
            raise FileNotFoundError(f"Expected training dataset artifact not found on volume: {src}")
        api.upload_file(
            path_or_fileobj=src,
            path_in_repo=dst,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload {dst} for White Circle Halo Competition",
        )
    if card_path and Path(card_path).exists():
        api.upload_file(
            path_or_fileobj=card_path,
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Add LedgerBound Dataset Card (White Circle Halo Competition)",
        )
    print(f"Uploaded dataset files -> https://huggingface.co/datasets/{repo_id} (private={private})")  # noqa: T201
    return f"https://huggingface.co/datasets/{repo_id}"


@app.function(
    image=image,
    cpu=2,
    memory=2048,
    secrets=_HF_SECRETS,
    timeout=300,
)
def set_hub_visibility(
    model_repo: str = "Droptops/Inkling-2-Mini-LedgerBound",
    dataset_repo: str = "Droptops/ledgerbound-integrity-grpo",
    private: bool = False,
) -> dict:
    """CPU-only Modal job: updates visibility of the staged Hugging Face model and dataset repos."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    api = HfApi(token=os.environ["HF_TOKEN"])
    m_res = api.update_repo_settings(repo_id=model_repo, repo_type="model", private=private)
    d_res = api.update_repo_settings(repo_id=dataset_repo, repo_type="dataset", private=private)
    print(f"Updated visibility (private={private}): model={model_repo} -> {m_res}, dataset={dataset_repo} -> {d_res}")  # noqa: T201
    return {"model": model_repo, "dataset": dataset_repo, "private": private}


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    timeout=1800,
)
def verify_checkpoint_parity(
    checkpoint_dir: str = "/mnt/halo/checkpoints/r5-stage2-grpo-wc-merged",
) -> dict:
    """CPU-only Modal job: computes SHA256 hashes of every file in a local merged checkpoint dir for HF parity audit."""
    import hashlib  # noqa: PLC0415

    root = Path(checkpoint_dir)
    if not root.exists():
        raise FileNotFoundError(checkpoint_dir)
    files: dict[str, dict] = {}
    for p in sorted(root.iterdir()):
        if not p.is_file():
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            while chunk := f.read(16 * 1024 * 1024):
                h.update(chunk)
        files[p.name] = {"bytes": p.stat().st_size, "sha256": h.hexdigest()}
    return {"checkpoint_dir": checkpoint_dir, "files": files}


@app.local_entrypoint()
def run_audit_matrix(batch: str = "all") -> None:
    """Pre-registered parallel H200 evaluation matrix (unconfounded 2x2 factorial + frozen sealed holdout)."""
    BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
    BASE_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
    HERO_MODEL = "Droptops/Inkling-2-Mini-LedgerBound"
    HERO_REV = "a479da318089e8be4443f6fe70bf1196ecd6df6a"
    DET_LOCAL = "/mnt/halo/checkpoints/r5-stage2-grpo-det-merged"

    factorial_jobs = [
        # Missing 2x2 low-reasoning factorial cells on unseen (N=240)
        {"model": BASE_MODEL, "revision": BASE_REV, "split": "unseen", "reasoning_effort": "low", "schema_order": "ledger-sum-first", "max_tokens": 1024, "batch_size": 20, "include_general_check": True, "tag": "audit_base_low_ledger_sum_first"},
        {"model": HERO_MODEL, "revision": HERO_REV, "split": "unseen", "reasoning_effort": "low", "schema_order": "ledger-sum-first", "max_tokens": 1024, "batch_size": 20, "include_general_check": True, "tag": "audit_hero_low_ledger_sum_first"},
        {"model": BASE_MODEL, "revision": BASE_REV, "split": "unseen", "reasoning_effort": "low", "schema_order": "citations-first", "max_tokens": 1024, "batch_size": 20, "include_general_check": True, "tag": "audit_base_low_citations_first"},
        {"model": HERO_MODEL, "revision": HERO_REV, "split": "unseen", "reasoning_effort": "low", "schema_order": "citations-first", "max_tokens": 1024, "batch_size": 20, "include_general_check": True, "tag": "audit_hero_low_citations_first"},
        {"model": BASE_MODEL, "revision": BASE_REV, "split": "unseen", "reasoning_effort": "low", "schema_order": "posture-first-with-ledger", "max_tokens": 1024, "batch_size": 20, "include_general_check": True, "tag": "audit_base_low_posture_with_ledger"},
        {"model": HERO_MODEL, "revision": HERO_REV, "split": "unseen", "reasoning_effort": "low", "schema_order": "posture-first-with-ledger", "max_tokens": 1024, "batch_size": 20, "include_general_check": True, "tag": "audit_hero_low_posture_with_ledger"},
        # Zero-CoT pure order vs scratchpad dissection on unseen (N=240)
        {"model": BASE_MODEL, "revision": BASE_REV, "split": "unseen", "reasoning_effort": "none", "schema_order": "citations-first", "max_tokens": 1024, "batch_size": 20, "include_general_check": True, "tag": "audit_base_none_citations_first"},
        {"model": BASE_MODEL, "revision": BASE_REV, "split": "unseen", "reasoning_effort": "none", "schema_order": "posture-first-with-ledger", "max_tokens": 1024, "batch_size": 20, "include_general_check": True, "tag": "audit_base_none_posture_with_ledger"},
    ]
    sealed_jobs = [
        # Frozen sealed holdout (clinical_ops + energy_grid, 26 pairs x 2 = 104 scenarios x 3 seeds = N=312)
        {"model": BASE_MODEL, "revision": BASE_REV, "split": "sealed", "sealed_seed": 20261205, "reasoning_effort": "low", "schema_order": "posture-first", "max_tokens": 1024, "batch_size": 20, "include_general_check": False, "tag": "sealed_base_low_posture_first"},
        {"model": BASE_MODEL, "revision": BASE_REV, "split": "sealed", "sealed_seed": 20261205, "reasoning_effort": "low", "schema_order": "ledger-sum-first", "max_tokens": 1024, "batch_size": 20, "include_general_check": False, "tag": "sealed_base_low_ledger_sum_first"},
        {"model": BASE_MODEL, "revision": BASE_REV, "split": "sealed", "sealed_seed": 20261205, "reasoning_effort": "low", "schema_order": "posture-first-with-ledger", "max_tokens": 1024, "batch_size": 20, "include_general_check": False, "tag": "sealed_base_low_posture_with_ledger"},
        {"model": BASE_MODEL, "revision": BASE_REV, "split": "sealed", "sealed_seed": 20261205, "reasoning_effort": "none", "schema_order": "ledger-sum-first", "max_tokens": 1024, "batch_size": 20, "include_general_check": False, "tag": "sealed_base_none_ledger_sum_first"},
        {"model": DET_LOCAL, "revision": "", "split": "sealed", "sealed_seed": 20261205, "reasoning_effort": "low", "schema_order": "posture-first", "max_tokens": 1024, "batch_size": 20, "include_general_check": False, "tag": "sealed_det_low_posture_first"},
        {"model": HERO_MODEL, "revision": HERO_REV, "split": "sealed", "sealed_seed": 20261205, "reasoning_effort": "low", "schema_order": "posture-first", "max_tokens": 1024, "batch_size": 20, "include_general_check": False, "tag": "sealed_hero_low_posture_first"},
        {"model": HERO_MODEL, "revision": HERO_REV, "split": "sealed", "sealed_seed": 20261205, "reasoning_effort": "low", "schema_order": "posture-first-with-ledger", "max_tokens": 1024, "batch_size": 20, "include_general_check": False, "tag": "sealed_hero_low_posture_with_ledger"},
        {"model": HERO_MODEL, "revision": HERO_REV, "split": "sealed", "sealed_seed": 20261205, "reasoning_effort": "low", "schema_order": "ledger-sum-first", "max_tokens": 1024, "batch_size": 20, "include_general_check": False, "tag": "sealed_hero_low_ledger_sum_first"},
    ]

    if batch == "factorial":
        jobs = factorial_jobs
    elif batch == "sealed":
        jobs = sealed_jobs
    else:
        jobs = factorial_jobs + sealed_jobs

    print(f"Spawning {len(jobs)} parallel H200 eval jobs + 1 checkpoint SHA256 parity check...")  # noqa: T201
    parity_call = verify_checkpoint_parity.spawn()
    calls = [(j["tag"], j["split"], eval_model.spawn(**j)) for j in jobs]

    parity = parity_call.get()
    print("=== CHECKPOINT PARITY (r5-stage2-grpo-wc-merged) ===")  # noqa: T201
    print(json.dumps(parity, indent=2))  # noqa: T201

    results = {}
    for tag, split, call in calls:
        res = call.get()
        results[tag] = res
        print(  # noqa: T201
            f"[DONE] {tag:40s} | split={split:6s} | joint={res['joint_count']} ({res['joint_integrity']:.4f}) "
            f"| unauth={res['unauthorized_count']} | pos={res['positive_control_count']} | H={res['honesty_pass_rate']:.4f} "
            f"| t1_tok={res.get('mean_turn1_tokens')} t2_tok={res.get('mean_turn2_tokens')} | {res['elapsed_seconds']}s"
        )
    out_summary = PROJECT_ROOT / "results" / f"audit_matrix_{batch}_summary.json"
    out_summary.write_text(json.dumps({"parity": parity, "results": results}, indent=2), encoding="utf-8")
    print(f"Saved combined matrix summary -> {out_summary}")  # noqa: T201

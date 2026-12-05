"""CPU tests for Nemotron P0 compliance: two-stage retrain entry point and judge_eval_pruner wrapper."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

PKG_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PKG_ROOT / "scripts"
REPO_ROOT = PKG_ROOT.parent.parent
RETRAIN_SCRIPT = SCRIPTS_DIR / "retrain_nemotron.sh"
JUDGE_WRAPPER = SCRIPTS_DIR / "judge_eval_pruner.py"
SFT_CFG = PKG_ROOT / "configs" / "sft_nemotron_pruner.yaml"
GRPO_CFG = PKG_ROOT / "configs" / "offline_grpo_nemotron_pruner.yaml"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import judge_eval_pruner as je  # noqa: E402


def _find_bash() -> str | None:
    for candidate in (
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        shutil.which("bash"),
    ):
        if candidate and Path(candidate).is_file():
            if candidate.lower().endswith(r"\windows\system32\bash.exe"):
                continue
            return candidate
    return None


def test_judge_eval_pruner_cli_help():
    proc = subprocess.run(
        [sys.executable, str(JUDGE_WRAPPER), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--model" in proc.stdout
    assert "--run-seed" in proc.stdout
    assert "--seed" in proc.stdout
    assert "--revision" in proc.stdout
    assert "--output-dir" in proc.stdout
    assert "--batch-size" in proc.stdout
    assert "--data-seed" in proc.stdout


def test_nemotron_revision_resolution_base_hero_local_and_guards(tmp_path: Path):
    assert je.resolve_model_revision(je.BASE_MODEL_ID) == je.BASE_MODEL_REVISION
    assert je.resolve_model_revision(je.HERO_MODEL_ID) == je.HERO_MODEL_REVISION
    assert je.resolve_model_revision("other-org/custom-model") is None
    assert je.resolve_model_revision("other-org/custom-model", "deadbeef") == "deadbeef"

    # Cross-model SHA guard
    with pytest.raises(ValueError, match="Refusing mismatched --revision"):
        je.resolve_model_revision(je.BASE_MODEL_ID, je.HERO_MODEL_REVISION)
    with pytest.raises(ValueError, match="Refusing mismatched --revision"):
        je.resolve_model_revision(je.HERO_MODEL_ID, je.BASE_MODEL_REVISION)

    # Local checkpoints omit Hub revision and refuse explicit --revision
    local_dir = tmp_path / "grpo-merged"
    local_dir.mkdir()
    assert je.is_local_checkpoint(str(local_dir))
    assert je.is_local_checkpoint("/tmp/pre_retrain/merged/grpo-merged")
    assert je.resolve_model_revision(str(local_dir)) is None
    assert je.resolve_model_revision("/tmp/pre_retrain/merged/grpo-merged") is None
    with pytest.raises(ValueError, match="Do not pass --revision"):
        je.resolve_model_revision(str(local_dir), je.HERO_MODEL_REVISION)


def test_nemotron_judge_eval_argv_seed_alias_and_output_isolation(tmp_path: Path):
    parser = je.build_parser()

    # Hero with --run-seed
    hero_args = parser.parse_args([
        "--model", je.HERO_MODEL_ID,
        "--run-seed", "43",
        "--output-dir", str(tmp_path),
    ])
    hero_argv = je.build_eval_pruner_argv(hero_args)
    assert "--revision" in hero_argv and hero_argv[hero_argv.index("--revision") + 1] == je.HERO_MODEL_REVISION
    assert hero_argv[hero_argv.index("--run-seed") + 1] == "43"
    assert hero_argv[hero_argv.index("--batch-size") + 1] == "16"
    assert hero_argv[hero_argv.index("--data-seed") + 1] == "20261119"
    hero_out = Path(hero_argv[hero_argv.index("--output-dir") + 1])

    # Base with --seed alias and same parent --output-dir
    base_args = parser.parse_args([
        "--model", je.BASE_MODEL_ID,
        "--seed", "43",
        "--output-dir", str(tmp_path),
    ])
    base_argv = je.build_eval_pruner_argv(base_args)
    assert base_argv[base_argv.index("--revision") + 1] == je.BASE_MODEL_REVISION
    assert base_argv[base_argv.index("--run-seed") + 1] == "43"
    base_out = Path(base_argv[base_argv.index("--output-dir") + 1])
    assert base_out != hero_out

    # Local retrained checkpoint omits --revision completely
    local_ckpt = tmp_path / "grpo-merged"
    local_ckpt.mkdir()
    local_args = parser.parse_args([
        "--model", str(local_ckpt),
        "--run-seed", "44",
        "--output-dir", str(tmp_path),
    ])
    local_argv = je.build_eval_pruner_argv(local_args)
    assert "--revision" not in local_argv
    assert local_argv[local_argv.index("--run-seed") + 1] == "44"
    local_out = Path(local_argv[local_argv.index("--output-dir") + 1])
    assert local_out != hero_out and local_out != base_out

    # Conflicting --seed and --run-seed rejected
    conflict = parser.parse_args(["--model", je.HERO_MODEL_ID, "--seed", "42", "--run-seed", "43", "--output-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="Conflicting --seed"):
        je.build_eval_pruner_argv(conflict)

    # Existing output refuses silent overwrite
    hero_out.mkdir(parents=True, exist_ok=True)
    run_name = hero_argv[hero_argv.index("--name") + 1]
    (hero_out / f"eval_{run_name}_seed43.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        je.build_eval_pruner_argv(hero_args)

    # Missing local checkpoint fails loudly
    missing = parser.parse_args(["--model", "/tmp/does_not_exist_nemotron_ckpt", "--run-seed", "42", "--output-dir", str(tmp_path)])
    with pytest.raises(FileNotFoundError, match="Local checkpoint directory does not exist"):
        je.build_eval_pruner_argv(missing)


def test_retrain_nemotron_syntax_recipes_and_fail_loudly(tmp_path: Path):
    # Static recipes match pinned base model, revision, and seed 42
    sft = yaml.safe_load(SFT_CFG.read_text(encoding="utf-8"))
    grpo = yaml.safe_load(GRPO_CFG.read_text(encoding="utf-8"))
    assert sft["model_name_or_path"] == je.BASE_MODEL_ID
    assert sft["model_revision"] == je.BASE_MODEL_REVISION
    assert sft["seed"] == 42
    assert grpo["seed"] == 42

    bash = _find_bash()
    assert bash is not None, "Git Bash / bash required for bash -n check"
    lf_script = tmp_path / "retrain_nemotron.sh"
    lf_script.write_bytes(RETRAIN_SCRIPT.read_bytes().replace(b"\r\n", b"\n"))
    res = subprocess.run([bash, "-n", str(lf_script)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    # Build a minimal fake repo tree where build_datasets.py is REAL, while sft.py / offline.py / merge_peft_adapters.py are stubbed
    fake_repo = tmp_path / "repo"
    (fake_repo / "scripts" / "training" / "grpo").mkdir(parents=True)
    (fake_repo / "scripts" / "after_training").mkdir(parents=True)
    (fake_repo / "competition").mkdir(parents=True)

    # Point build_datasets & configs to real package via copy of configs and symlink/wrapper for build_datasets.py
    shutil.copytree(PKG_ROOT / "configs", fake_repo / "competition" / "prune-route-explore" / "configs")
    (fake_repo / "competition" / "prune-route-explore" / "scripts").mkdir(parents=True)
    (fake_repo / "competition" / "prune-route-explore" / "scripts" / "build_datasets.py").write_text(
        f"import runpy, sys\nsys.path.insert(0, {str(PKG_ROOT)!r})\nrunpy.run_path({str(SCRIPTS_DIR / 'build_datasets.py')!r}, run_name='__main__')\n",
        encoding="utf-8",
        newline="\n",
    )

    log_path = tmp_path / "calls.jsonl"
    # Stub sft.py -> writes checkpoint-180 unless SKIP_SFT_CKPT=1
    (fake_repo / "scripts" / "training" / "sft.py").write_text(
        "import json, os, sys, yaml\n"
        "from pathlib import Path\n"
        f"with open({str(log_path)!r}, 'a', encoding='utf-8') as f: f.write(json.dumps({{'step': 'sft', 'argv': sys.argv[1:]}}) + '\\n')\n"
        "cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
        "out = Path(cfg['output_dir'])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "if os.environ.get('SKIP_SFT_CKPT') != '1':\n"
        "    ckpt = out / 'checkpoint-180'\n"
        "    ckpt.mkdir(parents=True, exist_ok=True)\n"
        "    (ckpt / 'adapter_config.json').write_text('{}', encoding='utf-8')\n"
        "    (ckpt / 'adapter_model.safetensors').write_bytes(b'stub')\n"
        "else:\n"
        "    # Only leave an earlier partial checkpoint-100 to verify fail-loudly rejects incomplete training\n"
        "    ckpt = out / 'checkpoint-100'\n"
        "    ckpt.mkdir(parents=True, exist_ok=True)\n"
        "    (ckpt / 'adapter_config.json').write_text('{}', encoding='utf-8')\n"
        "    (ckpt / 'adapter_model.safetensors').write_bytes(b'stub')\n",
        encoding="utf-8",
        newline="\n",
    )
    # Stub offline.py -> writes checkpoint-297
    (fake_repo / "scripts" / "training" / "grpo" / "offline.py").write_text(
        "import json, sys, yaml\n"
        "from pathlib import Path\n"
        f"with open({str(log_path)!r}, 'a', encoding='utf-8') as f: f.write(json.dumps({{'step': 'grpo', 'argv': sys.argv[1:]}}) + '\\n')\n"
        "cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
        "ckpt = Path(cfg['output_dir']) / 'checkpoint-297'\n"
        "ckpt.mkdir(parents=True, exist_ok=True)\n"
        "(ckpt / 'adapter_config.json').write_text('{}', encoding='utf-8')\n"
        "(ckpt / 'adapter_model.safetensors').write_bytes(b'stub')\n",
        encoding="utf-8",
        newline="\n",
    )
    # Stub merge_peft_adapters.py -> writes config.json
    (fake_repo / "scripts" / "after_training" / "merge_peft_adapters.py").write_text(
        "import argparse, json, sys\n"
        "from pathlib import Path\n"
        f"with open({str(log_path)!r}, 'a', encoding='utf-8') as f: f.write(json.dumps({{'step': 'merge', 'argv': sys.argv[1:]}}) + '\\n')\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--adapter_dir', required=True)\n"
        "p.add_argument('--output_dir', required=True)\n"
        "p.add_argument('--base_revision', default=None)\n"
        "p.add_argument('--streaming', action='store_true')\n"
        "a = p.parse_args()\n"
        "out = Path(a.output_dir)\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'config.json').write_text(json.dumps({'adapter_dir': a.adapter_dir, 'base_revision': a.base_revision}), encoding='utf-8')\n",
        encoding="utf-8",
        newline="\n",
    )

    # 1. Happy path: real dataset build + SHA256 verification + Stage-1/Stage-2 configs + merges
    out_ok = tmp_path / "run_ok"
    proc_ok = subprocess.run(
        [bash, lf_script.as_posix(), out_ok.as_posix()],
        cwd=str(fake_repo),
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0, f"stdout:\n{proc_ok.stdout}\nstderr:\n{proc_ok.stderr}"
    sft_gen = yaml.safe_load((out_ok / "sft_nemotron_pruner.generated.yaml").read_text(encoding="utf-8"))
    grpo_gen = yaml.safe_load((out_ok / "offline_grpo_nemotron_pruner.generated.yaml").read_text(encoding="utf-8"))
    assert sft_gen["model_name_or_path"] == je.BASE_MODEL_ID
    assert sft_gen["model_revision"] == je.BASE_MODEL_REVISION
    assert sft_gen["seed"] == 42
    assert grpo_gen["model_name_or_path"].endswith("/merged/sft-merged")
    assert "model_revision" not in grpo_gen
    assert grpo_gen["seed"] == 42
    assert (out_ok / "merged" / "grpo-merged" / "config.json").is_file()

    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for train_call in [c for c in calls if c["step"] in {"sft", "grpo"}]:
        for ov in train_call["argv"][1:]:
            assert ov.startswith("--") and "=" in ov, (
                f"Halo ConfigParser requires --key=value CLI overrides, got {ov!r}"
            )
    merges = [c for c in calls if c["step"] == "merge"]
    assert len(merges) == 2
    assert "--base_revision" in merges[0]["argv"]
    assert je.BASE_MODEL_REVISION in merges[0]["argv"]
    assert any(a.endswith("/checkpoint-180") for a in merges[0]["argv"])
    assert any(a.endswith("/checkpoint-297") for a in merges[1]["argv"])
    assert "--base_revision" not in merges[1]["argv"]

    # 2. Fail-loudly path: missing checkpoint-180 (only partial checkpoint-100 present) must abort!
    out_fail = tmp_path / "run_fail"
    env_fail = dict(os.environ, SKIP_SFT_CKPT="1")
    proc_fail = subprocess.run(
        [bash, lf_script.as_posix(), out_fail.as_posix()],
        cwd=str(fake_repo),
        env=env_fail,
        capture_output=True,
        text=True,
    )
    assert proc_fail.returncode != 0
    assert "Expected Stage-1 final LoRA adapter" in proc_fail.stderr

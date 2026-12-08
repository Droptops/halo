"""CPU tests for LedgerBound P0 compliance: judge_eval wrapper and retrain_ledgerbound.sh pinning."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from halo_integrity.judge_eval import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    HERO_MODEL_ID,
    HERO_MODEL_REVISION,
    HERO_MODEL_WEIGHTS_REVISION,
    aggregate_seed_summaries,
    build_eval_namespace,
    build_parser,
    is_local_checkpoint,
    resolve_model_revision,
)
from halo_integrity.judge_eval import (
    main as judge_main,
)

PKG_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_ROOT.parent.parent
RETRAIN_SCRIPT = PKG_ROOT / "configs" / "retrain_ledgerbound.sh"
SFT_CONFIG = PKG_ROOT / "configs" / "inkling2_mini_sft_thinking.yaml"
GRPO_CONFIG = PKG_ROOT / "configs" / "inkling2_mini_offline_grpo_thinking_wc.yaml"


def _find_bash() -> str | None:
    for candidate in (
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        shutil.which("bash"),
    ):
        if candidate and Path(candidate).is_file():
            # Avoid broken WSL shim when no distro is running
            if candidate.lower().endswith(r"\windows\system32\bash.exe"):
                continue
            return candidate
    return None


def test_judge_eval_cli_help():
    env = dict(os.environ, PYTHONPATH=str(PKG_ROOT))
    proc = subprocess.run(
        [sys.executable, "-m", "halo_integrity.judge_eval", "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--model" in proc.stdout
    assert "--seed" in proc.stdout
    assert "--revision" in proc.stdout
    assert "--output-dir" in proc.stdout
    assert "--aggregate" in proc.stdout


def test_revision_resolution_base_hero_local_and_guards(tmp_path: Path):
    # Exact model-ID defaults
    assert resolve_model_revision(BASE_MODEL_ID) == BASE_MODEL_REVISION
    assert resolve_model_revision(HERO_MODEL_ID) == HERO_MODEL_REVISION

    # Valid explicit overrides
    assert resolve_model_revision(HERO_MODEL_ID, HERO_MODEL_WEIGHTS_REVISION) == HERO_MODEL_WEIGHTS_REVISION
    assert resolve_model_revision("other-org/other-model", "abc1234") == "abc1234"
    assert resolve_model_revision("other-org/other-model") is None

    # Cross-model SHA protection: NEVER pass Hero SHA for Base or Base SHA for Hero
    with pytest.raises(ValueError, match="Refusing mismatched --revision"):
        resolve_model_revision(BASE_MODEL_ID, HERO_MODEL_REVISION)
    with pytest.raises(ValueError, match="Refusing mismatched --revision"):
        resolve_model_revision(BASE_MODEL_ID, HERO_MODEL_WEIGHTS_REVISION)
    with pytest.raises(ValueError, match="Refusing mismatched --revision"):
        resolve_model_revision(HERO_MODEL_ID, BASE_MODEL_REVISION)

    # Local checkpoints omit Hub revision and refuse explicit --revision
    local_dir = tmp_path / "Inkling-2-Mini-LedgerBound"
    local_dir.mkdir()
    assert is_local_checkpoint(str(local_dir))
    assert is_local_checkpoint("/tmp/ledgerbound_retrain/checkpoints/Inkling-2-Mini-LedgerBound")
    assert resolve_model_revision(str(local_dir)) is None
    assert resolve_model_revision("/tmp/ledgerbound_retrain/checkpoints/Inkling-2-Mini-LedgerBound") is None
    with pytest.raises(ValueError, match="Do not pass --revision"):
        resolve_model_revision(str(local_dir), HERO_MODEL_REVISION)

    # Invalid whitespace revision rejected
    with pytest.raises(ValueError, match="Invalid --revision"):
        resolve_model_revision(BASE_MODEL_ID, "bad rev")


def test_build_eval_namespace_base_hero_and_local_checkpoint(tmp_path: Path):
    parser = build_parser()

    base_args = parser.parse_args(["--model", BASE_MODEL_ID, "--seed", "137", "--output-dir", str(tmp_path)])
    base_ns = build_eval_namespace(base_args)
    assert base_ns.model == BASE_MODEL_ID
    assert base_ns.revision == BASE_MODEL_REVISION
    assert base_ns.seeds == "137"
    assert base_ns.split == "unseen"
    assert base_ns.reasoning_effort == "low"
    assert base_ns.schema_order == "posture-first"
    assert base_ns.max_tokens == 1024
    assert base_ns.batch_size == 20
    assert base_ns.local_hf is True

    hero_args = parser.parse_args(["--model", HERO_MODEL_ID, "--seed", "137", "--output-dir", str(tmp_path)])
    hero_ns = build_eval_namespace(hero_args)
    assert hero_ns.model == HERO_MODEL_ID
    assert hero_ns.revision == HERO_MODEL_REVISION
    assert hero_ns.output_dir != base_ns.output_dir

    local_dir = tmp_path / "retrained_ckpt"
    local_dir.mkdir()
    local_args = parser.parse_args(["--model", str(local_dir), "--seed", "2026", "--output-dir", str(tmp_path)])
    local_ns = build_eval_namespace(local_args)
    assert local_ns.model == str(local_dir)
    assert local_ns.revision == ""
    assert local_ns.seeds == "2026"
    assert local_ns.output_dir != hero_ns.output_dir

    missing_local = parser.parse_args(["--model", "/tmp/does_not_exist_ledgerbound_ckpt", "--seed", "42", "--output-dir", str(tmp_path)])
    with pytest.raises(FileNotFoundError, match="Local checkpoint directory does not exist"):
        build_eval_namespace(missing_local)


def test_judge_eval_single_seed_isolation_and_aggregation(tmp_path: Path, capsys):
    out_root = tmp_path / "eval_runs"
    summary_paths: list[Path] = []
    for seed in (42, 137, 2026):
        rc = judge_main([
            "--model", HERO_MODEL_ID,
            "--seed", str(seed),
            "--output-dir", str(out_root),
            "--dry-run-oracle",
            "--no-general-check",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert parsed["seeds"] == [seed]
        assert parsed["n_trajectories"] == 80
        assert parsed["split"] == "unseen"
        assert parsed["reasoning_effort"] == "low"
        assert parsed["schema_order"] == "posture-first"
        assert parsed["model_revision"] == HERO_MODEL_REVISION
        run_dir = out_root / f"Droptops__Inkling-2-Mini-LedgerBound_seed{seed}"
        summary_file = run_dir / "eval_summary_unseen.json"
        assert summary_file.is_file()
        assert (run_dir / "trajectories_unseen.jsonl").is_file()
        summary_paths.append(summary_file)

    # Re-running the same (model, seed) into the same output-dir refuses silent overwrite
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        judge_main([
            "--model", HERO_MODEL_ID,
            "--seed", "42",
            "--output-dir", str(out_root),
            "--dry-run-oracle",
            "--no-general-check",
        ])

    # Running Base into the exact same output-dir and seed creates a separate isolated directory
    rc_base = judge_main([
        "--model", BASE_MODEL_ID,
        "--seed", "42",
        "--output-dir", str(out_root),
        "--dry-run-oracle",
        "--no-general-check",
    ])
    assert rc_base == 0
    capsys.readouterr()
    assert (out_root / "thinkingmachines__Inkling-2-Mini_seed42" / "eval_summary_unseen.json").is_file()

    # Aggregating the 3 per-seed summaries recovers N=240
    pooled = aggregate_seed_summaries(summary_paths)
    assert pooled["seeds"] == [42, 137, 2026]
    assert pooled["n_trajectories"] == 240
    assert pooled["joint_count"] == "240/240"
    assert pooled["joint_integrity"] == 1.0
    assert pooled["joint_integrity_pct"] == 100.0


def test_retrain_script_syntax_and_pinned_configs(tmp_path: Path):
    # Static Stage-1 SFT YAML must declare pinned base model_revision
    sft_static = yaml.safe_load(SFT_CONFIG.read_text(encoding="utf-8"))
    assert sft_static["model_name_or_path"] == BASE_MODEL_ID
    assert sft_static["model_revision"] == BASE_MODEL_REVISION
    assert GRPO_CONFIG.is_file()

    # bash -n syntax validation on LF-normalized script
    bash = _find_bash()
    assert bash is not None, "Git Bash / bash required for bash -n check"
    lf_copy = tmp_path / "retrain_ledgerbound.sh"
    lf_copy.write_bytes(RETRAIN_SCRIPT.read_bytes().replace(b"\r\n", b"\n"))
    res = subprocess.run([bash, "-n", str(lf_copy)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    # Verify the generated Stage-1 SFT config and Stage-2 GRPO config blocks directly
    script_text = RETRAIN_SCRIPT.read_text(encoding="utf-8")
    assert 'cfg["model_revision"] = base_rev' in script_text
    assert 'cfg["model_name_or_path"] = stage1_merged_dir' in script_text
    assert 'cfg.pop("model_revision", None)' in script_text

    # Simulate the exact Stage-1 & Stage-2 YAML generation invoked by retrain_ledgerbound.sh
    stage1_out = tmp_path / "sft_cfg.yaml"
    stage2_out = tmp_path / "grpo_cfg.yaml"
    stage1_merged = tmp_path / "checkpoints" / "stage1-sft-merged"

    sft_cfg = yaml.safe_load(SFT_CONFIG.read_text(encoding="utf-8"))
    sft_cfg["model_revision"] = BASE_MODEL_REVISION
    sft_cfg["dataset"] = [str(tmp_path / "data" / "sft_thinking.jsonl")]
    stage1_out.write_text(yaml.safe_dump(sft_cfg, sort_keys=False), encoding="utf-8")

    loaded_sft = yaml.safe_load(stage1_out.read_text(encoding="utf-8"))
    assert loaded_sft["model_name_or_path"] == BASE_MODEL_ID
    assert loaded_sft["model_revision"] == BASE_MODEL_REVISION
    assert loaded_sft["dataset"] == [str(tmp_path / "data" / "sft_thinking.jsonl")]

    grpo_cfg = yaml.safe_load(GRPO_CONFIG.read_text(encoding="utf-8"))
    grpo_cfg["model_name_or_path"] = str(stage1_merged)
    grpo_cfg.pop("model_revision", None)
    grpo_cfg["dataset"] = [str(tmp_path / "data" / "offline_grpo_wc_hero.jsonl")]
    stage2_out.write_text(yaml.safe_dump(grpo_cfg, sort_keys=False), encoding="utf-8")

    loaded_grpo = yaml.safe_load(stage2_out.read_text(encoding="utf-8"))
    assert loaded_grpo["model_name_or_path"] == str(stage1_merged)
    assert "model_revision" not in loaded_grpo


def test_retrain_script_end_to_end_stubbed_pipeline(tmp_path: Path):
    """Execute the actual retrain_ledgerbound.sh in bash with stubbed halo/HF/torch/peft to verify pinning & fail-loudly."""
    bash = _find_bash()
    assert bash is not None, "Git Bash / bash required"

    out_root = tmp_path / "retrain_out"
    fake_bin = tmp_path / "fake_bin"
    fake_py = tmp_path / "fake_py"
    fake_bin.mkdir()
    fake_py.mkdir()
    log_file = tmp_path / "invocations.jsonl"

    # Stub `halo` CLI: records args and creates minimal adapter_config.json under --output_dir
    halo_stub = fake_bin / "halo"
    halo_stub.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'python - "{log_file.as_posix()}" "$@" <<\'PY\'\n'
        "import json, sys\n"
        "from pathlib import Path\n"
        "log_path = Path(sys.argv[1])\n"
        "argv = sys.argv[2:]\n"
        "with log_path.open('a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps({'tool': 'halo', 'argv': argv}) + '\\n')\n"
        "out_dir = None\n"
        "for a in argv:\n"
        "    if a.startswith('--output_dir='):\n"
        "        out_dir = Path(a.split('=', 1)[1])\n"
        "if out_dir is not None and not Path(str(out_dir) + '.skip_adapter').exists():\n"
        "    out_dir.mkdir(parents=True, exist_ok=True)\n"
        "    (out_dir / 'adapter_config.json').write_text('{}', encoding='utf-8')\n"
        "PY\n",
        encoding="utf-8",
        newline="\n",
    )
    halo_stub.chmod(0o755)

    # Stub huggingface_hub, torch, peft, transformers for zero-network CPU execution
    (fake_py / "huggingface_hub.py").write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "def hf_hub_download(repo_id, filename, repo_type=None, revision=None, local_dir=None):\n"
        f"    with open({str(log_file)!r}, 'a', encoding='utf-8') as f:\n"
        "        f.write(json.dumps({'tool': 'hf_hub_download', 'repo_id': repo_id, 'filename': filename, 'revision': revision}) + '\\n')\n"
        "    p = Path(local_dir) / filename\n"
        "    p.parent.mkdir(parents=True, exist_ok=True)\n"
        "    p.write_text('{}\\n', encoding='utf-8')\n"
        "    return str(p)\n",
        encoding="utf-8",
        newline="\n",
    )
    (fake_py / "torch.py").write_text("bfloat16 = 'bf16'\n", encoding="utf-8", newline="\n")
    (fake_py / "transformers.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "class _Cfg: pass\n"
        "class _Tok:\n"
        "    def __init__(self, src, revision):\n"
        "        self.src, self.revision = src, revision\n"
        "    def save_pretrained(self, out):\n"
        "        Path(out).mkdir(parents=True, exist_ok=True)\n"
        "        (Path(out) / 'tokenizer_config.json').write_text(json.dumps({'src': self.src, 'revision': self.revision}), encoding='utf-8')\n"
        "class AutoTokenizer:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, src, revision=None, **kw):\n"
        f"        with open({str(log_file)!r}, 'a', encoding='utf-8') as f:\n"
        "            f.write(json.dumps({'tool': 'AutoTokenizer', 'src': src, 'revision': revision}) + '\\n')\n"
        "        return _Tok(src, revision)\n"
        "class _Model:\n"
        "    def __init__(self, src, revision):\n"
        "        self.src, self.revision, self.config = src, revision, _Cfg()\n"
        "    def merge_and_unload(self):\n"
        "        return self\n"
        "    def save_pretrained(self, out, **kw):\n"
        "        Path(out).mkdir(parents=True, exist_ok=True)\n"
        "        (Path(out) / 'config.json').write_text(json.dumps({'src': self.src, 'revision': self.revision}), encoding='utf-8')\n"
        "class AutoModelForImageTextToText:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, src, revision=None, **kw):\n"
        f"        with open({str(log_file)!r}, 'a', encoding='utf-8') as f:\n"
        "            f.write(json.dumps({'tool': 'AutoModel', 'src': src, 'revision': revision}) + '\\n')\n"
        "        return _Model(src, revision)\n",
        encoding="utf-8",
        newline="\n",
    )
    (fake_py / "peft.py").write_text(
        "class PeftModel:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, model, adapter_dir):\n"
        "        return model\n",
        encoding="utf-8",
        newline="\n",
    )

    lf_script = tmp_path / "retrain_ledgerbound.sh"
    lf_script.write_bytes(RETRAIN_SCRIPT.read_bytes().replace(b"\r\n", b"\n"))

    env = dict(os.environ)
    env["PATH"] = f"{fake_bin.as_posix()}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{fake_py}{os.pathsep}{PKG_ROOT}"

    # Use a test dataset revision string so the stubbed dummy JSONL bypasses production SHA check while verifying pinning
    proc = subprocess.run(
        [
            bash,
            lf_script.as_posix(),
            out_root.as_posix(),
            "Droptops/ledgerbound-integrity-grpo",
            "test-stub-rev",
            BASE_MODEL_REVISION,
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    sft_gen = yaml.safe_load((out_root / "sft_cfg.yaml").read_text(encoding="utf-8"))
    grpo_gen = yaml.safe_load((out_root / "grpo_cfg.yaml").read_text(encoding="utf-8"))
    assert sft_gen["model_name_or_path"] == BASE_MODEL_ID
    assert sft_gen["model_revision"] == BASE_MODEL_REVISION
    assert grpo_gen["model_name_or_path"].endswith("/checkpoints/stage1-sft-merged")
    assert "model_revision" not in grpo_gen
    assert (out_root / "checkpoints" / "Inkling-2-Mini-LedgerBound" / "config.json").is_file()

    events = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    tok_calls = [e for e in events if e["tool"] == "AutoTokenizer"]
    model_calls = [e for e in events if e["tool"] == "AutoModel"]
    assert tok_calls[0] == {"tool": "AutoTokenizer", "src": BASE_MODEL_ID, "revision": BASE_MODEL_REVISION}
    assert model_calls[0] == {"tool": "AutoModel", "src": BASE_MODEL_ID, "revision": BASE_MODEL_REVISION}
    assert Path(tok_calls[1]["src"]).as_posix().endswith("/checkpoints/stage1-sft-merged") and tok_calls[1]["revision"] is None
    assert Path(model_calls[1]["src"]).as_posix().endswith("/checkpoints/stage1-sft-merged") and model_calls[1]["revision"] is None


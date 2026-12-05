"""Unit tests for the fresh-clone measure wrapper and strict stdout REFERENCE_RESULT parser."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT_DIR = _REPO_ROOT / "competition" / "opt-mistral" / "scripts"
_RUNNER_PATH = _SCRIPT_DIR / "fresh_measure_runner.py"
_SH_WRAPPER_PATH = _SCRIPT_DIR / "run_fresh_measure.sh"


def _load_runner():
    spec = importlib.util.spec_from_file_location("fresh_measure_runner", _RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_stdout_strict_valid_and_rejects_tqdm_merged_prefix():
    runner = _load_runner()
    payload = {"row": "mistral-small-4-data-processing-cpu16", "batch_digests_sha256": "abc123", "rate": 75000.0}

    # Clean stdout with surrounding log lines parses cleanly.
    clean_stdout = f"[compare] scratch root /tmp/ref\nREFERENCE_RESULT {json.dumps(payload)}\n"
    assert runner.parse_reference_result_stdout(clean_stdout) == payload

    # Reproduces the exact 6b123f2e merged stderr+stdout tqdm prefix bug -> must fail cleanly.
    corrupted = (
        "Downloading: 100%|##########| 100/100 [00:01<00:00]\r"
        f"REFERENCE_RESULT {json.dumps(payload)}\n"
    )
    with pytest.raises(runner.MeasureParseError, match="Expected exactly 1"):
        runner.parse_reference_result_stdout(corrupted)

    # Zero REFERENCE_RESULT lines -> fail.
    with pytest.raises(runner.MeasureParseError, match="found 0"):
        runner.parse_reference_result_stdout("just normal log output\n")

    # Duplicate REFERENCE_RESULT lines -> fail (requires exactly one per invocation).
    dup = f"REFERENCE_RESULT {json.dumps(payload)}\nREFERENCE_RESULT {json.dumps(payload)}\n"
    with pytest.raises(runner.MeasureParseError, match="found 2"):
        runner.parse_reference_result_stdout(dup)

    # Invalid JSON -> fail.
    with pytest.raises(runner.MeasureParseError, match="Invalid JSON"):
        runner.parse_reference_result_stdout("REFERENCE_RESULT {not valid json\n")

    # Non-dict JSON -> fail.
    with pytest.raises(runner.MeasureParseError, match="Expected JSON object"):
        runner.parse_reference_result_stdout("REFERENCE_RESULT [1, 2, 3]\n")


def test_runner_separates_tqdm_stderr_carriage_returns_from_stdout(tmp_path):
    """Fixture emitting tqdm \\r progress bars to stderr and REFERENCE_RESULT to stdout succeeds cleanly."""
    runner = _load_runner()
    fixture = tmp_path / "emit_tqdm_fixture.py"
    expected = {
        "row": "mistral-small-4-data-processing-cpu16",
        "batch_digests_sha256": "d3ff5e013d17733f17fa7857e9d5b786303d4af0665f0ace9ef23801cd9d92ae",
        "content_sha256": "89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6",
        "rate": 74123.4,
    }
    fixture.write_text(
        "import json, sys\n"
        "for pct in (0, 25, 50, 75, 100):\n"
        "    sys.stderr.write(f'Tokenizing: {pct:3d}%|####| {pct}/100\\r')\n"
        "    sys.stderr.flush()\n"
        "sys.stdout.write('[compare] running cold measure\\n')\n"
        f"sys.stdout.write('REFERENCE_RESULT ' + json.dumps({expected!r}) + '\\n')\n"
        "sys.stderr.write('100%|##########| done\\r')\n",
        encoding="utf-8",
    )

    out_log = tmp_path / "stdout.log"
    err_log = tmp_path / "stderr.log"
    rc, parsed, wall_s = runner.run_measure_invocation(
        [sys.executable, str(fixture)], stdout_path=out_log, stderr_path=err_log
    )
    assert rc == 0
    assert wall_s >= 0.0
    assert parsed == expected
    assert b"\r" in err_log.read_bytes()
    assert b"\r" not in out_log.read_bytes().replace(b"\r\n", b"\n")


def test_runner_preserves_failing_subprocess_exit_code_even_with_result_line(tmp_path):
    """A failing subprocess must never be masked as a pass even if stdout emitted a REFERENCE_RESULT line."""
    runner = _load_runner()
    failing_fixture = tmp_path / "failing_fixture.py"
    failing_fixture.write_text(
        "import sys\n"
        "sys.stderr.write('progress 50%\\rFATAL: boom\\n')\n"
        "sys.stdout.write('REFERENCE_RESULT {\"batch_digests_sha256\": \"abc\"}\\n')\n"
        "raise SystemExit(17)\n",
        encoding="utf-8",
    )
    out_log = tmp_path / "fail_stdout.log"
    err_log = tmp_path / "fail_stderr.log"
    with pytest.raises(runner.MeasureInvocationError) as exc_info:
        runner.run_measure_invocation(
            [sys.executable, str(failing_fixture)], stdout_path=out_log, stderr_path=err_log
        )
    assert exc_info.value.returncode == 17

    # Also test CLI mode propagates exit status 17 and writes no json-out.
    json_out = tmp_path / "should_not_exist.json"
    cli = subprocess.run(
        [
            sys.executable,
            str(_RUNNER_PATH),
            "run",
            "--stdout",
            str(out_log),
            "--stderr",
            str(err_log),
            "--json-out",
            str(json_out),
            "--",
            sys.executable,
            str(failing_fixture),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli.returncode == 17
    assert not json_out.exists()


def test_shell_wrapper_pipefail_and_tqdm_separation(tmp_path):
    """Verify run_fresh_measure.sh under bash separates tqdm stderr, parses stdout, and propagates failure codes."""
    bash = shutil.which("bash")
    if bash is None or sys.platform == "win32":
        pytest.skip("POSIX bash required for shell wrapper test")

    good_fixture = tmp_path / "good.py"
    good_fixture.write_text(
        "import sys\n"
        "sys.stderr.write('tqdm 100%|###|\\r')\n"
        "sys.stdout.write('REFERENCE_RESULT {\"batch_digests_sha256\": \"deadbeef\", \"ok\": true}\\n')\n",
        encoding="utf-8",
    )
    stdout_log = tmp_path / "sh_out.log"
    stderr_log = tmp_path / "sh_err.log"
    json_out = tmp_path / "sh_out.json"
    ok_proc = subprocess.run(
        [
            bash,
            str(_SH_WRAPPER_PATH),
            str(stdout_log),
            str(stderr_log),
            str(json_out),
            "--",
            sys.executable,
            str(good_fixture),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert json.loads(json_out.read_text(encoding="utf-8")) == {"batch_digests_sha256": "deadbeef", "ok": True}

    bad_fixture = tmp_path / "bad.py"
    bad_fixture.write_text(
        "import sys\n"
        "sys.stdout.write('REFERENCE_RESULT {\"batch_digests_sha256\": \"deadbeef\"}\\n')\n"
        "raise SystemExit(9)\n",
        encoding="utf-8",
    )
    bad_json = tmp_path / "bad_out.json"
    bad_proc = subprocess.run(
        [
            bash,
            str(_SH_WRAPPER_PATH),
            str(tmp_path / "bad_out.log"),
            str(tmp_path / "bad_err.log"),
            str(bad_json),
            "--",
            sys.executable,
            str(bad_fixture),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 9
    assert not bad_json.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

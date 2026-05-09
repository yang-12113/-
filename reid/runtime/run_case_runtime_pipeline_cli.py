from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "reid" / "runtime"

RUNNER = RUNTIME / "run_case_runtime_cli.py"
VERIFY = RUNTIME / "verify_case_runtime_cli.py"
EXPORT = RUNTIME / "export_case_latest_target_state_cli.py"

def run_cmd(name, cmd):
    print(f"== {name} ==")
    print("cmd =", cmd)
    proc = subprocess.run(cmd, cwd=str(RUNTIME), timeout=300)
    print(f"{name}_exit_code =", proc.returncode)
    return int(proc.returncode)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--runtime-config", default=None)
    parser.add_argument("--verify-if-expected-exists", action="store_true")
    args = parser.parse_args()

    case_dir = Path(args.case_dir).resolve()
    result_dir = Path(args.result_dir).resolve()

    if not RUNNER.exists():
        raise FileNotFoundError(f"缺失脚本: {RUNNER}")
    if not EXPORT.exists():
        raise FileNotFoundError(f"缺失脚本: {EXPORT}")

    cmd_run = [
        sys.executable, str(RUNNER),
        "--case-dir", str(case_dir),
        "--result-dir", str(result_dir),
    ]
    if args.runtime_config:
        cmd_run.extend(["--runtime-config", str(Path(args.runtime_config).resolve())])

    code = run_cmd("run_case", cmd_run)
    if code != 0:
        raise SystemExit(code)

    expected_path = case_dir / "expected_run_summary.json"
    if args.verify_if_expected_exists and expected_path.exists():
        if not VERIFY.exists():
            raise FileNotFoundError(f"缺失脚本: {VERIFY}")
        cmd_verify = [
            sys.executable, str(VERIFY),
            "--case-dir", str(case_dir),
            "--result-dir", str(result_dir),
        ]
        code = run_cmd("verify_case", cmd_verify)
        if code != 0:
            raise SystemExit(code)

    cmd_export = [
        sys.executable, str(EXPORT),
        "--result-dir", str(result_dir),
    ]
    if args.runtime_config:
        cmd_export.extend(["--runtime-config", str(Path(args.runtime_config).resolve())])

    code = run_cmd("export_latest_target_state", cmd_export)
    raise SystemExit(code)

if __name__ == "__main__":
    main()

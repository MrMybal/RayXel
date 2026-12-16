#!/usr/bin/env python3
"""Exercise CyInsights' existing CLI on an isolated portable host, without UI automation."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-dir", type=Path, default=Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/CyInsights")
    parser.add_argument("--capture", type=Path, default=ROOT / "build/insight/static-on/verified.cytrace")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("The installed native CyInsights CLI tested here is Windows-only")
    capture = args.capture.resolve()
    if not capture.is_file() or capture.read_bytes()[:8] != b"CYITR001":
        parser.error("Generate a valid .cytrace with scripts/test_insight.py first")
    for name in ("CyInsightsApp.exe", "CyInsightsCli.exe"):
        if not (args.app_dir / name).is_file():
            parser.error(f"Missing {name}; use --app-dir for the installed application")
    host = ROOT / "build/insight/viewer-cli-test"
    host.mkdir(parents=True, exist_ok=True)
    for name in ("CyInsightsApp.exe", "CyInsightsCli.exe"):
        shutil.copy2(args.app_dir / name, host / name)
    (host / "cyinsights-portable.txt").touch()
    exit_file = host / "exit-request"
    exit_file.unlink(missing_ok=True)
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    process = subprocess.Popen([str(host / "CyInsightsApp.exe"), "--ai-enable", "--no-update-check",
                                "--test-exit-file", str(exit_file)], cwd=host, startupinfo=startup)
    cli = host / "CyInsightsCli.exe"
    evidence: dict = {}

    def invoke(operation: str, params: dict | None = None) -> tuple[int, dict]:
        command = [str(cli), "invoke", operation, "--pid", str(process.pid), "--document", "0"]
        if params is not None:
            request = host / "parameters.json"
            request.write_text(json.dumps(params), encoding="utf-8")
            command.extend(["--params-file", str(request)])
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=10)
        return result.returncode, json.loads(result.stdout or result.stderr)

    try:
        deadline = time.monotonic() + 20
        while True:
            if process.poll() is not None:
                raise RuntimeError("The isolated CyInsights host exited before its bridge became ready")
            code, state = invoke("get_state")
            if code == 0:
                evidence["state"] = state
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"CLI did not connect: {state}")
            time.sleep(0.1)
        code, capabilities = invoke("get_capabilities")
        if code:
            raise RuntimeError(f"get_capabilities failed: {capabilities}")
        evidence["capabilities"] = capabilities
        code, opened = invoke("open_trace", {"path": str(capture)})
        evidence["open_trace"] = {"exit_code": code, "result": opened}
        if code == 0:
            deadline = time.monotonic() + 20
            while True:
                status, state = invoke("get_state")
                evidence["import_state"] = state
                if status or state.get("error"):
                    code = 1
                    break
                if state.get("ready"):
                    break
                if time.monotonic() >= deadline:
                    code = 1
                    break
                time.sleep(0.1)
        (host / "result.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"cli_connected": True, "capture_opened": code == 0,
                          "open_result": opened, "evidence": str(host / "result.json")}, indent=2))
        return 0 if code == 0 else 1
    finally:
        exit_file.touch()  # The application's documented test loop shuts down normally.
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.terminate()  # Only this newly created isolated child process.
            process.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())

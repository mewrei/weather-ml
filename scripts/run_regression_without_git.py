#!/usr/bin/env python3
# Copyright 2026 weather-ml contributors
# SPDX-License-Identifier: Apache-2.0
"""Run deploy-time regression entry points with git removed from PATH.

Collector and trainer hosts may not have git installed. This helper rebuilds
PATH so `git` is unavailable, then runs the privacy tests plus
`regression_test.py --collector-only` and `--trainer-only`. Each command must
succeed, and the privacy tests must print `skipped: git unavailable`.

Used by CI on Ubuntu and Windows. Standard library only.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SKIP_MSG = "skipped: git unavailable"


def _git_names() -> tuple[str, ...]:
    if os.name == "nt":
        return ("git", "git.exe", "git.cmd", "git.bat")
    return ("git",)


def path_without_git(path_value: str) -> str:
    kept: list[str] = []
    for part in path_value.split(os.pathsep):
        if not part:
            continue
        directory = Path(part)
        if any((directory / name).exists() for name in _git_names()):
            continue
        kept.append(part)
    return os.pathsep.join(kept)


def child_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = path_without_git(env.get("PATH", ""))
    env.pop("WEATHER_ML_REQUIRE_GIT_TESTS", None)
    return env


def run(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(REPO),
        env=env,
        text=True,
        capture_output=True,
    )


def main() -> int:
    env = child_env()
    if shutil.which("git", path=env.get("PATH", "")) is not None:
        print("run_regression_without_git: FAILED: git is still on PATH", file=sys.stderr)
        return 1

    # Confirm the helper itself sees no git, then run the deploy entry points.
    probe = subprocess.run(
        [sys.executable, "-c", "import shutil,sys; sys.exit(0 if shutil.which('git') is None else 1)"],
        cwd=str(REPO),
        env=env,
        text=True,
        capture_output=True,
    )
    if probe.returncode != 0:
        print("run_regression_without_git: FAILED: child process can still find git", file=sys.stderr)
        return 1

    commands = [
        [str(REPO / "scripts" / "test_privacy_check.py")],
        [str(REPO / "scripts" / "regression_test.py"), "--collector-only"],
        [str(REPO / "scripts" / "regression_test.py"), "--trainer-only"],
    ]
    for args in commands:
        proc = run(args, env)
        label = " ".join(Path(a).name if a.endswith(".py") else a for a in args)
        output = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0:
            print(f"run_regression_without_git: FAILED: {label} rc={proc.returncode}", file=sys.stderr)
            print(output[-2000:], file=sys.stderr)
            return 1
        if args[0].endswith("test_privacy_check.py") or args[0].endswith("regression_test.py"):
            if SKIP_MSG not in output and args[0].endswith("test_privacy_check.py"):
                print(
                    f"run_regression_without_git: FAILED: {label} did not print {SKIP_MSG!r}",
                    file=sys.stderr,
                )
                print(output[-2000:], file=sys.stderr)
                return 1
        print(f"run_regression_without_git: {label} OK")

    # A required-git run must fail when git is missing, so CI cannot silently skip.
    required = env.copy()
    required["WEATHER_ML_REQUIRE_GIT_TESTS"] = "1"
    proc = run([str(REPO / "scripts" / "test_privacy_check.py")], required)
    if proc.returncode == 0:
        print(
            "run_regression_without_git: FAILED: required git tests succeeded without git",
            file=sys.stderr,
        )
        return 1
    print("run_regression_without_git: required git tests fail closed without git")
    print("run_regression_without_git: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

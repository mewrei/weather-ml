#!/usr/bin/env python3
# Copyright 2026 weather-ml contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for scripts/privacy_check.py (standard library only).

Positive and negative cases for secret names, placeholders, coordinate
assignments, staged-blob scanning, coordinate-pair detection, synthetic
markers, and the optional local denylist. Sample secrets and coordinates in
this file are assembled at runtime so the repository audit does not trip on
the test source itself.

Git-backed cases (staged blobs, denylist tracking, full-tree audit) run only
when `git` is on PATH and this checkout is a git work tree. Deploy hosts and
the collector image often have neither. Those cases print
`skipped: git unavailable` and succeed, unless WEATHER_ML_REQUIRE_GIT_TESTS=1
is set (CI), in which case a skip is a failure.

Run directly:  python3 scripts/test_privacy_check.py
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("privacy_check", REPO / "scripts" / "privacy_check.py")
PC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PC)

RESULTS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise AssertionError(name + (": " + detail if detail else ""))
    RESULTS.append(name)


def issues_for(text: str, name: str = "sample.env", denylist=None) -> list[str]:
    return PC.audit_bytes(name, text.encode("utf-8"), denylist or [])


def joined(items: list[str]) -> str:
    return "\n".join(items)


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        text=True,
        capture_output=True,
    )


def _init_repo(repo: Path) -> None:
    _git(repo, "init")
    _git(repo, "config", "user.email", "privacy-test@example.invalid")
    _git(repo, "config", "user.name", "Privacy Test")
    _git(repo, "config", "commit.gpgsign", "false")


def run_unit_cases() -> None:
    password_name = "WEATHER_ML_MQTT_" + "PASSWORD"
    token_name = "WEATHER_ML_NOTIFY_" + "TOKEN"
    secret_val = "s3cr3t-" + "value-42"
    token_val = "tok_" + "live_abc123xyz"

    found = issues_for(f"{password_name}={secret_val}\n")
    check("prefixed MQTT password is flagged", any("secret assignment" in x for x in found), joined(found))

    found = issues_for(f"{token_name}={token_val}\n")
    check("prefixed notify token is flagged", any("secret assignment" in x for x in found), joined(found))

    found = issues_for(f"{password_name}=YOUR_MQTT_PASSWORD\n{token_name}=YOUR_NOTIFY_TOKEN\n")
    check("YOUR_ placeholders are allowed", found == [], joined(found))

    found = issues_for("MQTT_" + "PASSWORD" + "=noneofyourbusiness\n")
    check("none-prefixed secret is not treated as a placeholder", any("secret assignment" in x for x in found), joined(found))

    found = issues_for("MQTT_" + "PASSWORD" + "=none\nMQTT_" + "PASSWORD" + "=NULL\n")
    check("exact none/null placeholders are allowed", found == [], joined(found))

    lat_name = "WEATHER_ML_SITE_" + "LAT"
    lon_name = "WEATHER_ML_SITE_" + "LON"
    lat_val = "12." + "345"
    lon_val = "-45." + "678"

    found = issues_for(f"export {lat_name}={lat_val}\n")
    check("export coordinate assignment is flagged", any("coordinate" in x for x in found), joined(found))

    found = issues_for(f'{lon_name}="{lon_val}"\n')
    check("quoted coordinate assignment is flagged", any("coordinate" in x for x in found), joined(found))

    found = issues_for(f"$env:{lat_name} = {lat_val}\n")
    check("PowerShell env coordinate assignment is flagged", any("coordinate" in x for x in found), joined(found))

    found = issues_for(f"{lat_name}=YOUR_STATION_LAT\n{lon_name}=YOUR_STATION_LON\n")
    check("placeholder coordinate assignments are allowed", found == [], joined(found))

    pair = lat_val + ", " + lon_val
    found = issues_for(f"site = ({pair})\n", name="sample.py")
    check("decimal lat/lon pair is flagged", any("coordinate" in x for x in found), joined(found))

    found = issues_for(f"site = ({pair})  # privacy-check: synthetic\n", name="sample.py")
    check("synthetic marker allows a decimal pair", found == [], joined(found))

    acars = "N" + "122042" + " W" + "0454041"
    found = issues_for(acars + "\n", name="sample.py")
    check("raw ACARS position encoding is flagged", any("coordinate" in x for x in found), joined(found))

    found = issues_for(acars + "  # privacy-check: synthetic\n", name="sample.py")
    check("synthetic marker allows an ACARS encoding", found == [], joined(found))

    # Looks like a coordinate pair but is ordinary telemetry; must not fire.
    found = issues_for('"barometricPressureRelative": [30.02, 29.20]\n', name="sample.py")
    check("two-decimal telemetry pair is not treated as coordinates", found == [], joined(found))

    found = issues_for("unrelated = 1\n", name="sample.py")
    check("clean source line is allowed", found == [], joined(found))

    deny_literal = "local-only-" + "hostname"
    found = issues_for(f"host = '{deny_literal}'\n", name="sample.py", denylist=[(deny_literal, None)])
    check("denylist literal is flagged", any("denylist literal" in x for x in found), joined(found))

    import re
    pat = "lab-" + r"\d{2}" + "-host"
    found = issues_for("endpoint lab-07-host\n", name="sample.py", denylist=[("re:" + pat, re.compile(pat))])
    check("denylist regex is flagged", any("denylist pattern" in x for x in found), joined(found))

    found = issues_for("endpoint other-host\n", name="sample.py", denylist=[(deny_literal, None)])
    check("denylist does not flag unrelated lines", found == [], joined(found))

    for forbidden_rel in (
        "collector/messages.sqlite3",
        "certs/client.p12",
        "keys/id_ed25519",
        ".netrc",
        "trainer/checkpoints/latest_summary.json",
        "trainer/logs/inference_latest_rollup.json",
        "collector/acars-wx-logger-state.json",
    ):
        f_issues = issues_for("ok\n", name=forbidden_rel)
        check(
            f"forbidden path {forbidden_rel} is flagged",
            any("forbidden" in x for x in f_issues),
            joined(f_issues),
        )


def run_git_cases() -> None:
    secret_val = "s3cr3t-" + "value-42"
    password_line = "MQTT_" + "PASSWORD" + "=" + secret_val + "\n"
    placeholder_line = "MQTT_" + "PASSWORD" + "=YOUR_MQTT_PASSWORD\n"

    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        _init_repo(repo)
        spaced = repo / "notes with spaces.txt"
        spaced.write_text("ok\n", encoding="utf-8")
        probe = repo / "probe.env"
        probe.write_text(placeholder_line, encoding="utf-8")
        _git(repo, "add", "notes with spaces.txt", "probe.env")

        listed = PC.git_files(staged_only=True, repo_root=repo)
        check("staged listing includes a path with spaces", "notes with spaces.txt" in listed, str(listed))

        # Working tree dirty with a secret; staged blob is still the placeholder.
        probe.write_text(password_line, encoding="utf-8")
        staged_issues, _ = PC.audit_repo(staged_only=True, repo_root=repo)
        check(
            "staged mode reads the index blob, not the dirty working tree",
            staged_issues == [],
            joined(staged_issues),
        )

        # Stage the secret, then clean the working tree: staged mode must fail.
        _git(repo, "add", "probe.env")
        probe.write_text(placeholder_line, encoding="utf-8")
        staged_issues, _ = PC.audit_repo(staged_only=True, repo_root=repo)
        check(
            "staged mode flags a secret that is staged even if the working tree is clean",
            any("secret assignment" in x for x in staged_issues),
            joined(staged_issues),
        )

        # Full scan sees the working tree / untracked files.
        work_issues, _ = PC.audit_repo(staged_only=False, repo_root=repo)
        check(
            "full scan reads the working tree",
            work_issues == [],
            joined(work_issues),
        )

        deny = repo / ".privacy-denylist"
        deny.write_text("# local only\n" + "never-commit-" + "me\n", encoding="utf-8")
        leak = repo / "leak.txt"
        leak.write_text("never-commit-" + "me\n", encoding="utf-8")
        _git(repo, "add", "leak.txt")
        deny_issues, _ = PC.audit_repo(staged_only=False, repo_root=repo)
        check(
            "optional local denylist flags matching working-tree content",
            any("denylist literal" in x for x in deny_issues),
            joined(deny_issues),
        )

        _git(repo, "add", "-f", ".privacy-denylist")
        tracked_deny, _ = PC.audit_repo(staged_only=True, repo_root=repo)
        check(
            "tracked denylist file is forbidden",
            any(".privacy-denylist" in x and "forbidden" in x for x in tracked_deny),
            joined(tracked_deny),
        )


def run_cli_smoke() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "privacy_check.py")],
        cwd=str(REPO),
        text=True,
        capture_output=True,
    )
    check("repository privacy audit passes", proc.returncode == 0, proc.stdout + proc.stderr)


def git_available(repo: Path | None = None) -> bool:
    if shutil.which("git") is None:
        return False
    root = repo or REPO
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=root,
            text=True,
            capture_output=True,
        )
    except OSError:
        return False
    return proc.returncode == 0 and proc.stdout.strip() == "true"


def require_git_tests() -> bool:
    return os.environ.get("WEATHER_ML_REQUIRE_GIT_TESTS", "").strip() in {"1", "true", "TRUE", "yes", "YES"}


def main() -> int:
    try:
        run_unit_cases()
        if git_available():
            run_git_cases()
            run_cli_smoke()
        else:
            print("skipped: git unavailable")
            if require_git_tests():
                print(
                    "privacy_check tests FAILED: git is required but unavailable",
                    file=sys.stderr,
                )
                return 1
    except AssertionError as exc:
        print("privacy_check tests FAILED:", exc, file=sys.stderr)
        return 1
    print("privacy_check tests OK (" + str(len(RESULTS)) + " checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

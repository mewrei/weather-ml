#!/usr/bin/env python3
"""Automated privacy and sanitization audit for weather-ML.

Scans tracked (and untracked non-ignored) repository files—or only staged files
when --staged is passed—for private IPs, MAC addresses, credentials, OS home
paths, deployment coordinates, real ICAO/NEXRAD station IDs, and forbidden
data/checkpoint/env artifacts.

Cross-platform Python 3.12 standard library only (runs on Linux and Windows).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_PATH_PATTERNS = [
    re.compile(r"(^|/)\.env(\..+)?$"),
    re.compile(r"^collector/events\.json$"),
    re.compile(r"\.(npz|npy|grib|grib2|nc|h5|hdf5|csv|jsonl|parquet|pt|pth|ckpt|pkl|pickle|joblib|onnx|safetensors|log|pem|key)$", re.I),
    re.compile(r"_V0[0-9](\.gz)?$"),
]
ALLOWED_ENV_EXAMPLES = {".env.example", "collector/.env.example", "trainer/.env.example"}

# Files that document the audit patterns themselves
SELF_DOC_FILES = {"AGENTS.md", "scripts/privacy_check.py"}

PRIVATE_IP_RE = re.compile(
    r"(?<![0-9.])(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
    r")(?![0-9.])"
)
MAC_RE = re.compile(r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b")
USER_PATH_RE = re.compile(r"(?:[A-Za-z]:\\Users\\[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+)")
BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._\-+/=]{12,}\b", re.I)
SECRET_ASSIGN_RE = re.compile(
    r"\b(?:password|passwd|secret|api_key|apikey|access_token|auth_token|mqtt_password)\s*[:=]\s*['\"]?([^\s'\"#,;]+)",
    re.I,
)
ENV_COORD_RE = re.compile(
    r"^\s*WEATHER_ML_(?:SITE_LAT|SITE_LON|LAT_MIN|LAT_MAX|LON_MIN|LON_MAX)\s*=\s*([-+]?\d+(?:\.\d+)?)\b"
)
ICAO_RE = re.compile(r"\bK[A-Z]{3}\b")
ALLOWED_K_WORDS = {"KXXX", "KIND", "KEYS", "KEEP", "KILL", "KNOW", "KNEW", "KNOB", "KNOT"}


def git_files(staged_only: bool) -> list[str]:
    if staged_only:
        out = subprocess.check_output(
            ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
            cwd=REPO_ROOT,
            text=True,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    tracked = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).splitlines()
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=REPO_ROOT, text=True
    ).splitlines()
    return sorted({line.strip() for line in [*tracked, *untracked] if line.strip()})


def is_placeholder_secret(val: str) -> bool:
    upper = val.upper()
    if upper.startswith(("YOUR_", "PLACEHOLDER", "CHANGE_ME", "EXAMPLE", "REDACTED", "NONE", "NULL")):
        return True
    if val.startswith(("os.environ", "env(", "$", "${", "<")):
        return True
    return False


def audit_file(rel_path: str) -> list[str]:
    issues: list[str] = []
    norm = rel_path.replace("\\", "/")

    if norm not in ALLOWED_ENV_EXAMPLES:
        for pat in FORBIDDEN_PATH_PATTERNS:
            if pat.search(norm):
                issues.append(f"{norm}: forbidden data/secret/config file tracked or staged")
                return issues

    full = REPO_ROOT / norm
    if not full.is_file():
        return issues

    try:
        raw = full.read_bytes()
    except OSError as exc:
        return [f"{norm}: unreadable ({exc})"]

    if b"\x00" in raw:
        issues.append(f"{norm}: unexpected binary file in repository")
        return issues

    text = raw.decode("utf-8", errors="replace")
    is_self_doc = norm in SELF_DOC_FILES

    for lineno, line in enumerate(text.splitlines(), start=1):
        if not is_self_doc:
            for m in PRIVATE_IP_RE.finditer(line):
                issues.append(f"{norm}:{lineno}: private IP address {m.group(0)!r}")
            for m in MAC_RE.finditer(line):
                issues.append(f"{norm}:{lineno}: MAC address {m.group(0)!r}")
            for m in USER_PATH_RE.finditer(line):
                issues.append(f"{norm}:{lineno}: OS user home path {m.group(0)!r}")
            for m in BEARER_RE.finditer(line):
                issues.append(f"{norm}:{lineno}: bearer token literal")

        for m in SECRET_ASSIGN_RE.finditer(line):
            val = m.group(1)
            if not is_placeholder_secret(val):
                issues.append(f"{norm}:{lineno}: non-placeholder secret assignment ({val!r})")

        m_coord = ENV_COORD_RE.match(line)
        if m_coord:
            issues.append(f"{norm}:{lineno}: numeric deployment coordinate {m_coord.group(0).strip()!r}")

        for m in ICAO_RE.finditer(line):
            tok = m.group(0)
            if tok not in ALLOWED_K_WORDS:
                issues.append(f"{norm}:{lineno}: possible ICAO/NEXRAD station ID {tok!r} (use KXXX placeholder)")

        if norm.endswith("events.example.json") and re.search(r"\b20\d{2}-\d{2}-\d{2}\b", line):
            issues.append(f"{norm}:{lineno}: real date in events.example.json (use YYYY-MM-DD placeholders)")

    return issues


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staged", action="store_true", help="audit only staged git files (for pre-commit)")
    args = ap.parse_args()

    files = git_files(args.staged)
    all_issues: list[str] = []
    for rel in files:
        all_issues.extend(audit_file(rel))

    if all_issues:
        print("PRIVACY AUDIT FAILED:", file=sys.stderr)
        for item in all_issues:
            print(f"  - {item}", file=sys.stderr)
        return 1

    scope = "staged" if args.staged else "repository"
    print(f"privacy_check: OK ({len(files)} {scope} files audited, 0 issues)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

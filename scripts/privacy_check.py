#!/usr/bin/env python3
"""Automated privacy and sanitization audit for weather-ML.

Scans tracked (and untracked non-ignored) repository files—or only staged files
when --staged is passed—for private IPs, MAC addresses, credentials, OS home
paths, deployment coordinates, raw aircraft position encodings, real ICAO/NEXRAD
station IDs, and forbidden data/checkpoint/env artifacts.

--staged reads the staged blob (`git show :path`) rather than the working tree,
and file lists are collected with NUL-delimited git output.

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
    re.compile(r"(^|/)\.privacy-denylist$"),
    re.compile(r"(^|/)(\.netrc|\.pypirc)$"),
    re.compile(r"(^|/)id_(rsa|ed25519)(\..+)?$"),
    re.compile(r"(^|/)(acars-wx-logger-state|latest_summary|inference_latest_rollup)\.json$"),
    re.compile(r"^collector/events\.json$"),
    re.compile(
        r"\.(npz|npy|grib|grib2|nc|h5|hdf5|csv|jsonl|parquet|pt|pth|ckpt|pkl|pickle|joblib|onnx|safetensors|log|pem|key|p12|pfx|db|sqlite|sqlite3)$",
        re.I,
    ),
    re.compile(r"_V0[0-9](\.gz)?$"),
]
ALLOWED_ENV_EXAMPLES = {".env.example", "collector/.env.example", "trainer/.env.example"}

# Files that document the audit patterns themselves
SELF_DOC_FILES = {"AGENTS.md", "scripts/privacy_check.py"}

# Intentionally synthetic fixtures (open-ocean ACARS samples, checker tests)
# mark the line so generic coordinate detection can allow them.
SYNTHETIC_MARKER = "privacy-check: synthetic"
DENYLIST_NAME = ".privacy-denylist"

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

# Underscore is a word character, so \b does not fire between '_' and 'P' in
# names such as WEATHER_ML_MQTT_PASSWORD. Match a secret token even when it is
# the suffix of a longer identifier.
SECRET_NAME = (
    r"(?:password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|"
    r"mqtt[_-]?password|notify[_-]?token|token)"
)
SECRET_ASSIGN_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:[A-Za-z0-9]+[_-])*" + SECRET_NAME
    + r"\s*[:=]\s*['\"]?([^\s'\"#,;]+)"
)
ENV_COORD_RE = re.compile(
    r"(?i)(?:export\s+)?(?:\$env:)?['\"]?WEATHER_ML_"
    r"(?:SITE_LAT|SITE_LON|LAT_MIN|LAT_MAX|LON_MIN|LON_MAX)"
    r"\s*=\s*['\"]?([-+]?\d+(?:\.\d+)?)"
)
ICAO_RE = re.compile(r"\bK[A-Z]{3}\b")
ALLOWED_K_WORDS = {"KXXX", "KIND", "KEYS", "KEEP", "KILL", "KNOW", "KNEW", "KNOB", "KNOT"}

# Decimal lat/lon written with keys, hemisphere letters, or a bare pair.
LATLON_KEYED_RE = re.compile(
    r"(?i)\b(?:lat(?:itude)?)\s*[=:]\s*['\"]?([-+]?\d{1,2}(?:\.\d+)?)"
    r".{0,48}?"
    r"\b(?:lon(?:gitude)?)\s*[=:]\s*['\"]?([-+]?\d{1,3}(?:\.\d+)?)"
)
HEMI_DECIMAL_RE = re.compile(
    r"(?i)(?:"
    r"[NS]\s*\d{1,2}\.\d+\s*[, ]\s*[EW]\s*\d{1,3}\.\d+"
    r"|"
    r"\d{1,2}\.\d+\s*[NS]\s*[, ]\s*\d{1,3}\.\d+\s*[EW]"
    r"|"
    r"POSN\s*\d{1,2}\.\d+\s*[NSEW]\s*\d{1,3}\.\d+"
    r")"
)
DECIMAL_PAIR_RE = re.compile(
    r"(?<![\d.])([-+]?\d{1,2}\.\d{2,})\s*[,;]\s*([-+]?\d{1,3}\.\d{2,})(?![\d.])"
)
# Raw ACARS / VDL2 encodings: N122042 W0454041, POSN12207W045407, N 122042W 454041,  # privacy-check: synthetic
# label-15 N12207W 45407, AMDAR N1220.7,W04540.7, compact N1220.7W04540.7  # privacy-check: synthetic
ACARS_POS_RE = re.compile(
    r"(?i)(?:^|[^A-Z0-9])(?:POS)?[NS]\s*\d{2,6}(?:\.\d+)?\s*,?\s*[EW]\s*\d{2,7}(?:\.\d+)?"
)
DMS_POS_RE = re.compile(
    r"(?i)\bLAT\s+[NS]\s*\d{1,2}:\d{2}(?:\.\d+)?\s+LONG(?:ITUDE)?\s+[EW]\s*\d{1,3}:\d{2}(?:\.\d+)?"
)
# Compact AMDAR thousandths-of-a-degree pair at the start of a report line.
AMDAR_COMPACT_RE = re.compile(
    r"(?<![\d.])(-?\d{5,6})\s+(-?\d{5,7})(?=\d{4})"
)

PLACEHOLDER_EXACT = {
    "NONE", "NULL", "EMPTY", "CHANGEME", "CHANGE_ME", "REDACTED", "PLACEHOLDER",
    "EXAMPLE", "TODO", "XXX", "XXXX",
}
PLACEHOLDER_PREFIXES = ("YOUR_", "PLACEHOLDER", "CHANGE_ME", "EXAMPLE_", "REDACTED_")


def _split_nul(raw: bytes) -> list[str]:
    parts = raw.split(b"\0")
    out: list[str] = []
    for part in parts:
        if not part:
            continue
        out.append(part.decode("utf-8", errors="surrogateescape"))
    return out


def git_files(staged_only: bool, repo_root: Path | None = None) -> list[str]:
    root = repo_root or REPO_ROOT
    if staged_only:
        out = subprocess.check_output(
            ["git", "diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR"],
            cwd=root,
        )
        return _split_nul(out)
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    untracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--others", "--exclude-standard"], cwd=root
    )
    names = {p.replace("\\", "/") for p in [*_split_nul(tracked), *_split_nul(untracked)] if p}
    return sorted(names)


CODE_SUFFIXES = (".py", ".ps1", ".pyi")


def is_placeholder_secret(val: str, rel_path: str = "") -> bool:
    stripped = val.strip().strip("'\"")
    if not stripped:
        return True
    upper = stripped.upper()
    if upper in PLACEHOLDER_EXACT:
        return True
    if upper.startswith(PLACEHOLDER_PREFIXES):
        return True
    if stripped.startswith(("os.environ", "env(", "_env(", "$", "${", "<")):
        return True
    if re.match(r"[A-Za-z_][A-Za-z0-9_.]*\(", stripped):
        return True
    # Unquoted identifiers in source are variable references, not committed secrets.
    if rel_path.endswith(CODE_SUFFIXES) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", stripped):
        return True
    return False


def _in_lat_lon_range(lat: float, lon: float) -> bool:
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def find_coordinate_hits(line: str) -> list[str]:
    """Return human-readable coordinate snippets found on a single line."""
    hits: list[str] = []

    def add(snippet: str) -> None:
        snippet = snippet.strip()
        if snippet and snippet not in hits:
            hits.append(snippet)

    m_env = ENV_COORD_RE.search(line)
    if m_env:
        add(m_env.group(0).strip())

    for m in LATLON_KEYED_RE.finditer(line):
        try:
            lat, lon = float(m.group(1)), float(m.group(2))
        except ValueError:
            continue
        if _in_lat_lon_range(lat, lon):
            add(m.group(0))

    for m in HEMI_DECIMAL_RE.finditer(line):
        add(m.group(0))

    for m in DECIMAL_PAIR_RE.finditer(line):
        try:
            lat, lon = float(m.group(1)), float(m.group(2))
        except ValueError:
            continue
        # Bare pairs without a sign or 3+ decimals collide with ordinary telemetry
        # (for example pressure readings). Geographic pairs usually have either.
        lon_s = m.group(2)
        lat_s = m.group(1)
        precise = ("." in lat_s and len(lat_s.split(".", 1)[1]) >= 3) or (
            "." in lon_s and len(lon_s.split(".", 1)[1]) >= 3
        )
        signed_or_wide = lon < 0 or lat < 0 or abs(lon) > 90
        if _in_lat_lon_range(lat, lon) and abs(lat) >= 1.0 and abs(lon) >= 1.0 and (precise or signed_or_wide):
            add(m.group(0))

    for m in ACARS_POS_RE.finditer(line):
        add(m.group(0).lstrip(" \t,;:|/"))

    for m in DMS_POS_RE.finditer(line):
        add(m.group(0))

    for m in AMDAR_COMPACT_RE.finditer(line):
        try:
            lat = int(m.group(1)) / 1000.0
            lon = int(m.group(2)) / 1000.0
        except ValueError:
            continue
        if _in_lat_lon_range(lat, lon) and abs(lat) >= 1.0 and abs(lon) >= 1.0:
            add(m.group(0))

    return hits


def load_denylist(repo_root: Path | None = None) -> list[tuple[str, re.Pattern[str] | None]]:
    """Load optional local denylist. Missing file is fine; never required in git."""
    root = repo_root or REPO_ROOT
    path = root / DENYLIST_NAME
    entries: list[tuple[str, re.Pattern[str] | None]] = []
    if not path.is_file():
        return entries
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return entries
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("re:"):
            pattern = line[3:].strip()
            if not pattern:
                continue
            try:
                entries.append((line, re.compile(pattern)))
            except re.error:
                entries.append((line, None))
        else:
            entries.append((line, None))
    return entries


def _read_bytes(rel_path: str, staged_only: bool, repo_root: Path) -> bytes | None:
    norm = rel_path.replace("\\", "/")
    if staged_only:
        try:
            return subprocess.check_output(
                ["git", "show", f":{norm}"],
                cwd=repo_root,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError:
            return None
    full = repo_root / norm
    if not full.is_file():
        return None
    try:
        return full.read_bytes()
    except OSError:
        return None


def audit_bytes(
    rel_path: str,
    raw: bytes,
    denylist: list[tuple[str, re.Pattern[str] | None]] | None = None,
) -> list[str]:
    issues: list[str] = []
    norm = rel_path.replace("\\", "/")

    if norm not in ALLOWED_ENV_EXAMPLES:
        for pat in FORBIDDEN_PATH_PATTERNS:
            if pat.search(norm):
                issues.append(f"{norm}: forbidden data/secret/config file tracked or staged")
                return issues

    if b"\x00" in raw:
        issues.append(f"{norm}: unexpected binary file in repository")
        return issues

    text = raw.decode("utf-8", errors="replace")
    is_self_doc = norm in SELF_DOC_FILES
    deny = denylist if denylist is not None else []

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
            if not is_placeholder_secret(val, norm):
                issues.append(f"{norm}:{lineno}: non-placeholder secret assignment ({val!r})")

        marked_synthetic = SYNTHETIC_MARKER in line
        if not marked_synthetic:
            for snippet in find_coordinate_hits(line):
                issues.append(f"{norm}:{lineno}: coordinate or aircraft position {snippet!r}")

        for m in ICAO_RE.finditer(line):
            tok = m.group(0)
            if tok not in ALLOWED_K_WORDS:
                issues.append(f"{norm}:{lineno}: possible ICAO/NEXRAD station ID {tok!r} (use KXXX placeholder)")

        if norm.endswith("events.example.json") and re.search(r"\b20\d{2}-\d{2}-\d{2}\b", line):
            issues.append(f"{norm}:{lineno}: real date in events.example.json (use YYYY-MM-DD placeholders)")

        if not is_self_doc:
            for literal, pattern in deny:
                if pattern is not None:
                    if pattern.search(line):
                        issues.append(f"{norm}:{lineno}: local denylist pattern matched")
                elif literal and literal in line:
                    issues.append(f"{norm}:{lineno}: local denylist literal matched")

    return issues


def audit_file(
    rel_path: str,
    staged_only: bool = False,
    repo_root: Path | None = None,
    denylist: list[tuple[str, re.Pattern[str] | None]] | None = None,
) -> list[str]:
    root = repo_root or REPO_ROOT
    norm = rel_path.replace("\\", "/")

    if norm not in ALLOWED_ENV_EXAMPLES:
        for pat in FORBIDDEN_PATH_PATTERNS:
            if pat.search(norm):
                return [f"{norm}: forbidden data/secret/config file tracked or staged"]

    raw = _read_bytes(norm, staged_only, root)
    if raw is None:
        return []
    deny = denylist if denylist is not None else load_denylist(root)
    return audit_bytes(norm, raw, deny)


def audit_repo(staged_only: bool = False, repo_root: Path | None = None) -> tuple[list[str], int]:
    root = repo_root or REPO_ROOT
    files = git_files(staged_only, root)
    denylist = load_denylist(root)
    all_issues: list[str] = []
    for rel in files:
        all_issues.extend(audit_file(rel, staged_only=staged_only, repo_root=root, denylist=denylist))
    return all_issues, len(files)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staged", action="store_true", help="audit only staged git files (for pre-commit)")
    ap.add_argument("--root", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    root = Path(args.root).resolve() if args.root else REPO_ROOT
    all_issues, n_files = audit_repo(staged_only=args.staged, repo_root=root)
    if all_issues:
        print("PRIVACY AUDIT FAILED:", file=sys.stderr)
        for item in all_issues:
            print(f"  - {item}", file=sys.stderr)
        return 1

    scope = "staged" if args.staged else "repository"
    print(f"privacy_check: OK ({n_files} {scope} files audited, 0 issues)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

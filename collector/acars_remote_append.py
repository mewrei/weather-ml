#!/usr/bin/env python3
"""Standalone stdin-JSON receiver for ACARS/VDL2 weather records (SSH forced-command friendly).

Designed to be invoked as an SSH `authorized_keys` forced command on the storage/collector host:

    command="/usr/bin/python3 /opt/weather-ml/collector/acars_remote_append.py /mnt/weather-ml",restrict <pubkey>

Reads a JSON array of validated ACARS weather observation records from stdin, verifies every target
path resolves strictly inside `<data_root>/live/YYYY/MM/DD/acars_wx.jsonl`, appends de-duplicated
records (`hub_row_id`) with `fsync`, and prints the integer count of newly written lines.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

OUTPUT_NAME = "acars_wx.jsonl"
MAX_STDIN_BYTES = 16 * 1024 * 1024  # 16 MiB batch guard


def append_records_from_list(root: str | Path, recs: list[dict]) -> int:
    if not isinstance(recs, list):
        raise ValueError("stdin payload must be a JSON array of records")
    live_base = (Path(root).resolve(strict=False) / "live").resolve(strict=False)
    groups: dict[Path, list[dict]] = {}
    for rec in recs:
        if not isinstance(rec, dict) or "ts_utc" not in rec:
            raise ValueError("each record must be an object containing ts_utc")
        ts_raw = str(rec["ts_utc"]).replace("Z", "+00:00")
        ts = dt.datetime.fromisoformat(ts_raw).astimezone(dt.timezone.utc)
        day_dir = (live_base / ts.strftime("%Y") / ts.strftime("%m") / ts.strftime("%d")).resolve(strict=False)
        if not day_dir.is_relative_to(live_base):
            raise ValueError(f"target directory escapes live root: {day_dir}")
        groups.setdefault(day_dir, []).append(rec)

    written = 0
    for day_dir, rs in groups.items():
        day_dir.mkdir(parents=True, exist_ok=True)
        target = (day_dir / OUTPUT_NAME).resolve(strict=False)
        if target.parent != day_dir or not target.is_relative_to(live_base):
            raise ValueError(f"target file escapes live root: {target}")
        seen: set = set()
        if target.exists():
            with target.open("r", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        seen.add(json.loads(line).get("hub_row_id"))
                    except ValueError:
                        continue
        with target.open("a", encoding="utf-8") as fh:
            for rec in rs:
                hid = rec.get("hub_row_id")
                if hid is not None and hid in seen:
                    continue
                fh.write(json.dumps(rec, ensure_ascii=True, separators=(",", ":")) + "\n")
                seen.add(hid)
                written += 1
            fh.flush()
            os.fsync(fh.fileno())
    return written


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    root = args[0] if args else os.environ.get("ACARS_WX_REMOTE_DATA_ROOT", "").strip()
    if not root:
        print("usage: acars_remote_append.py <data_root>", file=sys.stderr)
        return 2
    raw = sys.stdin.buffer.read(MAX_STDIN_BYTES + 1)
    if len(raw) > MAX_STDIN_BYTES:
        print(f"stdin payload exceeds {MAX_STDIN_BYTES} bytes", file=sys.stderr)
        return 2
    recs = json.loads(raw.decode("utf-8"))
    written = append_records_from_list(root, recs)
    print(written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

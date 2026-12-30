#!/usr/bin/env python3
"""Fill gaps in the live dataset after a collector outage.

Re-downloads missing GOES-16/19 and MRMS 10-minute slots for live/YYYY/MM/DD between
--start and --end (UTC), repairs partial MRMS slots whose products arrived late,
and recreates missing 10-minute ASOS snapshots (surface_asos_HHMM.csv) on the live
cadence, then rebuilds each day's deduplicated surface_asos_daily.csv. Existing
complete files are never overwritten.

Generalised from a one-off repair script: the original hard-coded one outage
window; this version takes the window on the command line.

Usage (inside the collector image, with the data volume mounted at /data):
  python gap_backfill.py --start 2026-01-01T08:00 --end 2026-01-01T15:00 [--asos-minute 7]
"""
import argparse
import csv
import io
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, "/app")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import collector as c  # noqa: E402


def parse_utc(s):
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def fill_goes(start, end):
    keys = []
    t = start.replace(minute=0)
    while t <= end:
        _, ks = c.list_hour(c.select_goes_satellite(t), t, refresh=True)
        if ks:
            keys += ks
        t += timedelta(hours=1)
    keys = sorted(set(k for k in keys if c.is_ten_minute(k)))
    saved, skip, fail, expected = [], 0, [], 0
    for k in keys:
        ts = c.scan_start(k)
        if ts is None or ts < start or ts > end:
            continue
        expected += 1
        out = c.DATA / "live" / f"{ts:%Y/%m/%d}" / "goes" / (Path(k).stem + ".npz")
        if out.exists() and out.stat().st_size > 0:
            skip += 1
            continue
        try:
            shape = c.crop_and_save(k, out)
            saved.append(f"{ts:%Y%m%d_%H%M}")
            c.log(f"  GOES saved {out.relative_to(c.DATA)} {shape}")
        except Exception as e:
            fail.append(f"{ts:%Y%m%d_%H%M} {type(e).__name__}: {e}")
            c.log(f"  GOES ERROR {k}: {type(e).__name__}: {e}")
    c.log(f"GOES done: expected_in_window={expected} saved={len(saved)} already={skip} failed={len(fail)}")
    return saved, fail


def fill_mrms(start, end):
    latest = end.replace(second=0, microsecond=0)
    latest -= timedelta(minutes=latest.minute % 10)
    if c.utcnow() - latest < timedelta(minutes=3):
        latest -= timedelta(minutes=10)  # give MRMS time to land on S3
    slot = start.replace(second=0, microsecond=0)
    slot -= timedelta(minutes=slot.minute % 10)
    saved, skip, unavail, fail = [], 0, [], []
    while slot <= latest:
        out = c.DATA / "live" / f"{slot:%Y/%m/%d}" / "mrms" / f"{slot:%Y%m%d_%H%M}.npz"
        if not c.mrms_slot_needs_refetch(out):
            skip += 1
        else:
            was_partial = out.exists()
            try:
                res = c.mrms_slot_save(slot, out, refresh=True)
                if res and res.get("updated", True):
                    saved.append(f"{slot:%Y%m%d_%H%M}")
                    verb = "repaired" if was_partial else "saved"
                    c.log(f"  MRMS {verb} {out.relative_to(c.DATA)} {res['shape']}"
                          + (f" missing={res['missing']}" if res["missing"] else ""))
                elif res:
                    skip += 1
                else:
                    unavail.append(f"{slot:%Y%m%d_%H%M}")
            except Exception as e:
                fail.append(f"{slot:%Y%m%d_%H%M} {type(e).__name__}: {e}")
                c.log(f"  MRMS ERROR {slot:%Y%m%d_%H%M}: {type(e).__name__}: {e}")
        slot += timedelta(minutes=10)
    c.log(f"MRMS done through {latest:%Y-%m-%d %H:%M}Z: saved={len(saved)} already={skip} "
          f"unavailable={len(unavail)} failed={len(fail)}")
    return saved, unavail, fail


def fill_asos(start, end, minute):
    body = c.fetch_asos(start - timedelta(minutes=40), end + timedelta(minutes=5))
    body, n = c.enrich_asos(body)
    rows = list(csv.reader(io.StringIO(body)))
    header, data = rows[0], [r for r in rows[1:] if len(r) >= 2]
    # snapshot times on the live cadence: HH:<minute>, every 10 minutes
    s = start.replace(second=0, microsecond=0)
    s = s.replace(minute=s.minute - s.minute % 10) + timedelta(minutes=minute % 10)
    if s < start:
        s += timedelta(minutes=10)
    written, skip, days = [], 0, set()
    while s <= end:
        day_dir = c.DATA / "live" / f"{s:%Y/%m/%d}"
        days.add(day_dir)
        snap = day_dir / f"surface_asos_{s:%H%M}.csv"
        if snap.exists():
            skip += 1
            s += timedelta(minutes=10)
            continue
        lo, hi = s - timedelta(minutes=30), s + timedelta(minutes=5)
        sel = []
        for r in data:
            try:
                vt = datetime.strptime(r[1], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if lo <= vt <= hi:
                sel.append(r)
        out = io.StringIO()
        w = csv.writer(out, lineterminator="\n")
        w.writerow(header)
        w.writerows(sel)
        c.atomic_write_text(snap, out.getvalue())
        written.append(f"{s:%Y%m%d_%H%M}({len(sel)})")
        s += timedelta(minutes=10)

    for day_dir in sorted(days):
        daily = day_dir / "surface_asos_daily.csv"
        merged, hdr = {}, None
        for src in [daily] + sorted(day_dir.glob("surface_asos_[0-9]*.csv")):
            if not src.exists():
                continue
            rr = list(csv.reader(io.StringIO(src.read_text())))
            if not rr:
                continue
            hdr = rr[0]
            for r in rr[1:]:
                if len(r) >= 2:
                    merged[(r[0], r[1])] = r
        if hdr:
            out = io.StringIO()
            w = csv.writer(out, lineterminator="\n")
            w.writerow(hdr)
            for key in sorted(merged, key=lambda k: (k[1], k[0])):
                w.writerow(merged[key])
            c.atomic_write_text(daily, out.getvalue())
    c.log(f"ASOS done: fetched_rows={n} snapshots_written={len(written)} existing={skip}")
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True, help="gap start, UTC ISO time, e.g. 2026-01-01T08:00")
    ap.add_argument("--end", help="gap end, UTC ISO time (default: now)")
    ap.add_argument("--asos-minute", type=int, default=7,
                    help="minute-of-hour offset of the live ASOS snapshot cadence (default 7 => HH:07, HH:17, ...)")
    ap.add_argument("--skip-asos", action="store_true")
    args = ap.parse_args()
    start = parse_utc(args.start)
    end = parse_utc(args.end) if args.end else c.utcnow()
    c.log(f"gap backfill start; window {start:%Y-%m-%d %H:%M}Z -> {end:%Y-%m-%d %H:%M}Z")
    g_saved, g_fail = fill_goes(start, end)
    m_saved, m_unavail, m_fail = fill_mrms(start, end)
    a_written = [] if args.skip_asos else fill_asos(start, end, args.asos_minute)
    print("ASOS snapshots:", " ".join(a_written))
    print("GOES saved slots:", " ".join(g_saved), "failed:", g_fail)
    print("MRMS saved slots:", " ".join(m_saved), "unavailable:", m_unavail, "failed:", m_fail)


if __name__ == "__main__":
    main()

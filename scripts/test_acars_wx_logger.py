#!/usr/bin/env python3
# Copyright 2026 weather-ml contributors
# SPDX-License-Identifier: Apache-2.0
"""Synthetic tests for collector/acars_wx_logger.py (standard library only).

Run directly:  python3 scripts/test_acars_wx_logger.py
Also invoked by scripts/regression_test.py (collector suite).
All frames below are synthetic look-alikes of real airline formats.
Positions and navigation-fix names are invented (open-ocean coordinates and
FIXAA/FIXAB-style placeholders), not copied from a receiver log.
"""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("acars_wx_logger", REPO / "collector" / "acars_wx_logger.py")
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)


def row(id_, mtype, label, text, t=1798300000.0, **kw):
    d = {
        "id": id_, "message_type": mtype, "msg_time": t, "station_id": "TEST", "toaddr": "",
        "fromaddr": "", "depa": "", "dsta": "", "lat": "", "lon": "", "alt": "", "msg_text": text,
        "tail": "N000XX", "flight": "XX0001", "icao": "", "freq": "131.550", "mode": "2",
        "label": label, "block_id": "1", "msgno": "M01A", "error": "0", "libacars": "", "level": "-30",
    }
    d.update(kw)
    return d


def close(a, b, tol=0.01):
    return a is not None and abs(a - b) <= tol


# Positions below are synthetic open-ocean coordinates, not receiver logs.
# Each coordinate-bearing line is marked privacy-check: synthetic.
CASES = [
    # (label, text, wx_type, checks on parsed)
    ("21", "POSN 12.345W 45.678, 151,030348,35990,25961,  65,-51,042124,KXXX", "pos_wx",  # privacy-check: synthetic
     dict(lat=12.345, lon=-45.678, alt_ft=35990, temp_c=-51.0, wind_dir_deg=259.61, wind_kt=65)),  # privacy-check: synthetic
    ("22", "N 122042W 454041,-------,030348,35990, ,      , ,M 51,25961  65, 151,", "pos_wx",  # privacy-check: synthetic
     dict(lat=12.345, lon=-45.6781, alt_ft=35990, temp_c=-51.0, wind_dir_deg=259.61, wind_kt=65)),  # privacy-check: synthetic
    ("15", "(2N12207W 45407274111389-49(Z", "pos_wx",  # privacy-check: synthetic
     dict(lat=12.345, lon=-45.6783, flight_level=389, temp_c=-49.0, wind_dir_deg=274, wind_kt=111)),  # privacy-check: synthetic
    ("15", "(2N12345W 45321--- 92400-46(Z", "pos_wx",  # privacy-check: synthetic
     dict(lat=12.575, lon=-45.535, flight_level=400, temp_c=-46.0, wind_dir_deg=None, wind_kt=92)),  # privacy-check: synthetic
    ("32", "P,R,2026-12-27 19:40:01,6516,64300,N12.345 W045.678,8520,301,25,+03,274,288,446,,", "pos_wx",  # privacy-check: synthetic
     dict(lat=12.345, lon=-45.678, alt_ft=8520, temp_c=3.0, wind_dir_deg=301.0, wind_kt=25.0)),  # privacy-check: synthetic
    ("16", "260849/AUTPOS/LLD N122042 W0454041\r\n/ALT 35274/SAT -046\r\n/WND 260084/TAT ****/TAS 468/CRZ 079", "pos_wx",  # privacy-check: synthetic
     dict(lat=12.345, lon=-45.6781, alt_ft=35274, temp_c=-46.0, wind_dir_deg=260, wind_kt=84)),  # privacy-check: synthetic
    ("H1", "POSN12207W045407,FIXAA,015019,300,FIXAC,015919,FIXAB,M46,25361,401,803E3F9", "pos_wx",  # privacy-check: synthetic
     dict(lat=12.345, lon=-45.6783, flight_level=300, alt_ft=30000, temp_c=-46.0, wind_dir_deg=253, wind_kt=61)),  # privacy-check: synthetic
    ("H1", "POSN12345W045321,FIXAD,041810,260,FIXAE,045839,FIXAF,M38,344098,1742872", "pos_wx",  # privacy-check: synthetic
     dict(lat=12.575, lon=-45.535, flight_level=260, temp_c=-38.0, wind_dir_deg=344, wind_kt=98)),  # privacy-check: synthetic
    ("H1", "A320,112305,1,1,TB000000/REP281,00,00,4//WX02EN26KXXXKXXX\r\nN12345W04567816353397M4502620630XXXX2400B0/9W\r\n", "wx_report",  # privacy-check: synthetic
     dict(lat=12.345, lon=-45.678, alt_ft=33970, temp_c=-45.0, wind_dir_deg=262, wind_kt=63)),  # privacy-check: synthetic
    ("H1", "A319,102840,1,1,TB000000/REP239,00,00,4/239N361NB0611122626170345781N12345W 45678340-17-45261 85T 0512 240", "wx_report",  # privacy-check: synthetic
     dict(lat=12.345, lon=-45.678, flight_level=340, temp_c=-45.0, wind_dir_deg=261, wind_kt=85)),  # privacy-check: synthetic
    ("H1", "WEATHER/POSITION REPORT\r\n\r\nAID:N000XX DA:26/12    GMT:21:58\r\nTAT: -12.8 SAT:-42.3   ALT: 36003   MACH:0.799\r\n\r\nLAT N 12:20.7  LONG W 45:40.7\r\nWIND DIR TRUE (FMC)  271   WIND SPEED (FMC)   76\r\n", "wx_report",  # privacy-check: synthetic
     dict(lat=12.345, lon=-45.6783, alt_ft=36003, temp_c=-42.3, wind_dir_deg=271, wind_kt=76)),  # privacy-check: synthetic
    ("H1", "ABS001DA_N000XX  KXXXKXXX245\r\n 12345 -456782018035004-53-283105XA0YY,0190240000--\r\n", "amdar",  # privacy-check: synthetic
     dict(lat=12.345, lon=-45.678, alt_ft=35004, temp_c=-53.0, wind_dir_deg=283, wind_kt=105)),  # privacy-check: synthetic
    ("H1", "++86501,N000XX,B738,261227,XX0001,KXXX,KXXX,0865,SMX34\r\n2\r\nN1220.7,W04540.7,270505,22606,-30.0,348,096,DC,00000,0,\r\nN1221.0,W04541.0,270506,20423,-24.3,345,093,DC,00000,0,\r\n", "amdar",  # privacy-check: synthetic
     dict(lat=12.345, lon=-45.6783, alt_ft=22606, temp_c=-30.0, wind_dir_deg=348, wind_kt=96)),  # privacy-check: synthetic
    ("RA", "METAR KXXX 271853Z 18012G20KT 10SM FEW050 07/M01 A3012", "metar",
     dict(station_icao="KXXX", temp_c=7, dewpoint_c=-1, wind_dir_deg=180, wind_kt=12)),
    ("80", "UA /OV KXXX180020/TM 1854/FL310/TP M42/WV 270080/TB MOD/IC LGT", "pirep",
     dict(flight_level=310, temp_c=-42.0, wind_dir_deg=270, wind_kt=80, turbulence="MOD", icing="LGT")),
]

NON_WEATHER = [
    ("H1", "USADCXA.AT1.N000XX630D0DC700DB4D"),
    ("Q0", ""),
    ("_d", ""),
    ("16", "010200,33930,0303, 232,N 12.345,W 45.678"),   # privacy-check: synthetic; position only, no temp/wind
    ("83", "001PR26165348N1220.7W04540.73895650119"),    # privacy-check: synthetic; position + altitude only
    ("5U", "KXXX-SA"),                                   # weather request
    ("32", "250032 KXXX KXXX7\r\n         26R    060005      05"),
    ("", ""),
]


def run_tests():
    results = []

    def check(name, cond, detail=""):
        if not cond:
            raise AssertionError(name + (": " + detail if detail else ""))
        results.append(name)

    for i, (label, text, wx_type, expect) in enumerate(CASES):
        text = text.encode().decode("unicode_escape") if "\\" in text else text
        rec = L.classify(row(i + 1, "ACARS", label, text))
        check("parse " + label + " " + wx_type + " #" + str(i), rec is not None, repr(text[:60]))
        check("wx_type " + label + " #" + str(i), rec["wx_type"] == wx_type, rec["wx_type"])
        for k, v in expect.items():
            got = rec["parsed"][k]
            ok = close(got, v) if isinstance(v, float) else got == v
            check("field " + k + " " + label + " #" + str(i), ok, "got " + repr(got) + " want " + repr(v))
        for key in ("ts_utc", "source", "freq_mhz", "flight", "tail", "icao_hex", "label", "block_id",
                    "msgno", "wx_type", "parsed", "observations", "raw"):
            check("schema " + key + " #" + str(i), key in rec)
        check("raw preserved #" + str(i), rec["raw"]["msg_text"] == text)
        check("ts utc Z #" + str(i), rec["ts_utc"].endswith("Z"))

    multi = L.classify(row(99, "VDL-M2", "H1", CASES[12][1]))
    check("vdl2 source name", multi["source"] == "vdl2")
    check("amdar profile keeps every point", len(multi["observations"]) == 2, str(len(multi["observations"])))

    for j, (label, text) in enumerate(NON_WEATHER):
        check("non-weather rejected #" + str(j), L.classify(row(200 + j, "ACARS", label, text)) is None, repr(text))

    # End to end: SQLite hub DB -> daily JSONL in UTC day directories, idempotent re-runs.
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        db = td / "messages.db"
        con = sqlite3.connect(db)
        cols = list(row(1, "ACARS", "Q0", "").keys())
        con.execute("CREATE TABLE messages (" + ", ".join(cols) + ")")
        rows = [
            row(1, "ACARS", "21", CASES[0][1], t=1798246768.0),            # 2025-12-25? computed below
            row(2, "ACARS", "Q0", "", t=1798246800.0),
            row(3, "VDL-M2", "H1", CASES[12][1], t=1798333200.0),
        ]
        con.executemany("INSERT INTO messages VALUES (" + ",".join("?" * len(cols)) + ")",
                        [[r[c] for c in cols] for r in rows])
        con.commit()
        con.close()
        data = td / "data"
        state = td / "state.json"
        argv = ["--db", str(db), "--data-root", str(data), "--state", str(state), "--once"]
        L.main(argv)
        files = sorted(data.glob("live/*/*/*/acars_wx.jsonl"))
        lines = [json.loads(x) for f in files for x in f.read_text().splitlines()]
        check("e2e writes only weather frames", len(lines) == 2, str(len(lines)))
        import datetime as dt
        for ln in lines:
            d = dt.datetime.fromisoformat(ln["ts_utc"].replace("Z", "+00:00"))
            rel = [f for f in files if ln in [json.loads(x) for x in f.read_text().splitlines()]][0]
            check("e2e UTC day directory", rel.parent.name == d.strftime("%d") and rel.parent.parent.name == d.strftime("%m"))
        check("e2e state advances", json.loads(state.read_text())["last_id"] == 3)
        L.main(argv)
        lines2 = [x for f in files for x in f.read_text().splitlines()]
        check("e2e re-run adds nothing", len(lines2) == 2, str(len(lines2)))
        # crash recovery: state lost, output already written -> de-duplicated by hub_row_id
        state.unlink()
        L.main(argv)
        lines3 = [x for f in files for x in f.read_text().splitlines()]
        check("e2e lost state does not duplicate", len(lines3) == 2, str(len(lines3)))

        # L14: non-string SQLite columns (int label/flight, bytes msg_text) + malformed msg_time row do not stall polling
        con = sqlite3.connect(db)
        bad_and_typed_rows = [
            row(4, "ACARS", 21, CASES[0][1].encode("utf-8"), t="not-a-timestamp"),
            row(5, "ACARS", 21, CASES[0][1].encode("utf-8"), t=1798333500.0, flight=1234, tail=None),
        ]
        con.executemany(
            "INSERT INTO messages VALUES (" + ",".join("?" * len(cols)) + ")",
            [[r[c] for c in cols] for r in bad_and_typed_rows],
        )
        con.commit()
        con.close()
        check("dry-run survives malformed msg_time row", L.main(["--db", str(db), "--dry-run", "--from-id", "3"]) == 0)
        L.main(argv)
        st_after = json.loads(state.read_text())
        check("malformed row advances last_id", st_after["last_id"] == 5, repr(st_after))
        check("malformed row increments skipped_malformed", st_after.get("skipped_malformed") == 1, repr(st_after))
        files_after = sorted(data.glob("live/*/*/*/acars_wx.jsonl"))
        lines4 = [json.loads(x) for f in files_after for x in f.read_text().splitlines()]
        check("non-string bytes/int weather row written after malformed row", len(lines4) == 3, str(len(lines4)))
        row5 = [r for r in lines4 if r.get("hub_row_id") == 5][0]
        check("int flight coerced to string", row5["flight"] == "1234" and row5["label"] == "21", repr(row5))

        # M2: standalone acars_remote_append.py receiver + CLI stdin round-trip + deduplication
        import subprocess
        rem_spec = importlib.util.spec_from_file_location(
            "acars_remote_append", REPO / "collector" / "acars_remote_append.py"
        )
        RA = importlib.util.module_from_spec(rem_spec)
        rem_spec.loader.exec_module(RA)
        remote_root = td / "remote_data"
        proc_ra = subprocess.run(
            [sys.executable, str(REPO / "collector" / "acars_remote_append.py"), str(remote_root)],
            input=json.dumps(lines4),
            text=True,
            capture_output=True,
            check=True,
        )
        check("acars_remote_append CLI writes 3 records", proc_ra.stdout.strip() == "3", repr(proc_ra.stdout))
        check("acars_remote_append deduplicates by hub_row_id", RA.append_records_from_list(remote_root, lines4) == 0)

        # M2: append_remote rejects leading-dash SSH option injection, bad host-key modes, and builds forced command
        rejected_dash = False
        try:
            L.append_remote("-oProxyCommand=evil", "/mnt/weather-ml", lines4[:1])
        except ValueError:
            rejected_dash = True
        check("append_remote rejects leading-dash SSH target", rejected_dash)

        rejected_hk = False
        try:
            L.append_remote("wx@storage-host", "/mnt/weather-ml", lines4[:1], strict_host_key="no")
        except ValueError:
            rejected_hk = True
        check("append_remote rejects StrictHostKeyChecking=no", rejected_hk)

        seen_cmds = []
        orig_run = L.subprocess.run
        try:
            class _Done:
                returncode = 0
                stdout = "1\n"
                stderr = ""

            def _fake_run(cmd, **kw):
                seen_cmds.append(cmd)
                return _Done()

            L.subprocess.run = _fake_run
            w_forced = L.append_remote(
                "wx@storage-host",
                "/mnt/weather-ml",
                lines4[:1],
                remote_command="forced",
                strict_host_key="yes",
            )
            check("append_remote forced mode returns count", w_forced == 1)
            check(
                "append_remote passes -- and StrictHostKeyChecking=yes and forced token",
                "--" in seen_cmds[0]
                and "StrictHostKeyChecking=yes" in seen_cmds[0]
                and seen_cmds[0][-2:] == ["wx@storage-host", "acars-remote-append"],
                repr(seen_cmds[0]),
            )
        finally:
            L.subprocess.run = orig_run

        # PR #19 review fixes: STATE_DIRECTORY fallback, umask-readable state.json, and systemd ProtectSystem=strict writable paths
        import os
        import re
        import stat

        orig_sd = os.environ.get("STATE_DIRECTORY")
        orig_st_env = os.environ.pop("ACARS_WX_STATE", None)
        try:
            sd_dir = td / "systemd_state_dir"
            os.environ["STATE_DIRECTORY"] = str(sd_dir)
            parsed_sd = L.parse_args(["--db", str(db), "--data-root", str(data)])
            check(
                "STATE_DIRECTORY sets default --state path",
                Path(parsed_sd.state) == sd_dir / "state.json",
                repr(parsed_sd.state),
            )
        finally:
            if orig_sd is None:
                os.environ.pop("STATE_DIRECTORY", None)
            else:
                os.environ["STATE_DIRECTORY"] = orig_sd
            if orig_st_env is not None:
                os.environ["ACARS_WX_STATE"] = orig_st_env

        orig_umask = L._INIT_UMASK
        try:
            L._INIT_UMASK = 0o022
            perm_state = td / "perm_state.json"
            L.save_state(perm_state, {"last_id": 7})
            st_mode = stat.S_IMODE(perm_state.stat().st_mode)
            if os.name != "nt":
                check("save_state restores 0644 under umask 022 (not mkstemp 0600)", st_mode == 0o644, oct(st_mode))
            else:
                check("save_state readable on Windows", (st_mode & 0o444) == 0o444, oct(st_mode))
        finally:
            L._INIT_UMASK = orig_umask

        unit_text = (REPO / "collector" / "systemd" / "acars-wx-logger.service").read_text(encoding="utf-8")
        doc_text = (REPO / "docs" / "acars-wx-logger.md").read_text(encoding="utf-8")
        doc_ini_blocks = re.findall(r"```ini\s*\n(.*?)```", doc_text, flags=re.S)
        check("docs/acars-wx-logger.md embeds systemd ini snippet", len(doc_ini_blocks) == 1, str(len(doc_ini_blocks)))
        for label_u, raw_u in (("unit template", unit_text), ("docs ini snippet", doc_ini_blocks[0])):
            active_lines = [
                ln.strip()
                for ln in raw_u.splitlines()
                if ln.strip() and not ln.lstrip().startswith(("#", ";"))
            ]
            has_strict = "ProtectSystem=strict" in active_lines
            has_state_dir = "StateDirectory=acars-wx-logger" in active_lines
            rw_lines = [ln for ln in active_lines if ln.startswith("ReadWritePaths=")]
            rw_tokens = [tok for ln in rw_lines for tok in ln.split("=", 1)[1].split()]
            check(f"{label_u} enables ProtectSystem=strict", has_strict)
            check(f"{label_u} sets active StateDirectory=acars-wx-logger", has_state_dir, repr(active_lines))
            check(
                f"{label_u} grants active ReadWritePaths for /var/lib/acars-wx-logger and optional local data roots",
                "/var/lib/acars-wx-logger" in rw_tokens and "-/mnt/weather-ml" in rw_tokens,
                repr(rw_lines),
            )
    return results


def main():
    try:
        res = run_tests()
    except AssertionError as exc:
        print("acars_wx_logger tests FAILED:", exc, file=sys.stderr)
        return 1
    print("acars_wx_logger tests OK (" + str(len(res)) + " checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

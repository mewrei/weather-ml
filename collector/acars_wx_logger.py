#!/usr/bin/env python3
# Copyright 2026 weather-ml contributors
# SPDX-License-Identifier: Apache-2.0
"""ACARS / VDL Mode 2 weather-observation logger.

Reads decoded ACARS and VDL2 frames that an ACARS hub (for example ACARS Hub)
has stored in its SQLite database, keeps the frames that carry weather
observations (AMDAR profiles, position reports with temperature or wind,
airline weather reports, METAR/TAF/PIREP text), and appends one JSON object per
frame to daily JSON Lines files:

    <data root>/live/YYYY/MM/DD/acars_wx.jsonl      (UTC day, like local_station.jsonl)

Why read the hub database instead of tapping the UDP feeds: the decoders keep
sending to the hub exactly as before, nothing in the SDR stack changes, and the
database is a durable buffer. The logger remembers the last hub row id it
processed, so after a restart, a network outage or an unreachable data share it
simply catches up from where it stopped.

Two ways to write the output:

* local:  --data-root /data            (the data share is mounted locally)
* remote: --ssh-target collector-host --remote-data-root /mnt/weather-ml
          (the logger runs on the SDR host and appends through SSH; the remote
          side de-duplicates by hub row id, so retries never create duplicates)

Standard library only (Python 3.9+). The hub database is opened read-only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

VERSION = "1.0.0"
OUTPUT_NAME = "acars_wx.jsonl"
UTC = dt.timezone.utc

PARSED_FIELDS = (
    "lat", "lon", "alt_ft", "flight_level", "temp_c", "dewpoint_c",
    "wind_dir_deg", "wind_kt", "turbulence", "icing", "station_icao",
)


def log(*args: Any) -> None:
    stamp = dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(stamp, *args, flush=True)


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _num(s):
    if s is None:
        return None
    s = str(s).strip().replace(" ", "")
    if not s or not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s):
        return None
    return float(s)


def _dm(deg, minutes, hemi):
    v = int(deg) + float(minutes) / 60.0
    return -v if hemi in ("S", "W") else v


def _dms(deg, mm, ss, hemi):
    v = int(deg) + int(mm) / 60.0 + int(ss) / 3600.0
    return -v if hemi in ("S", "W") else v


def _signed_temp(s):
    """'-51', '- 4', 'M 51', 'P05', '+03' -> degrees C."""
    if s is None:
        return None
    m = re.fullmatch(r"\s*([-+MP]?)\s*(\d{1,2}(?:\.\d)?)\s*", s)
    if not m:
        return None
    v = float(m.group(2))
    return -v if m.group(1) in ("-", "M") else v


def _obs(**kw):
    out = {k: None for k in PARSED_FIELDS}
    for k, v in kw.items():
        if k not in out:
            raise KeyError(k)
        out[k] = v
    if out["alt_ft"] is not None and out["flight_level"] is None:
        out["flight_level"] = int(round(out["alt_ft"] / 100.0))
    if out["flight_level"] is not None and out["alt_ft"] is None:
        out["alt_ft"] = int(out["flight_level"]) * 100
    for k in ("lat", "lon"):
        if out[k] is not None:
            out[k] = round(float(out[k]), 4)
    return out


def _plausible(o):
    if o["lat"] is not None and not -90 <= o["lat"] <= 90:
        return False
    if o["lon"] is not None and not -180 <= o["lon"] <= 180:
        return False
    if o["temp_c"] is not None and not -95 <= o["temp_c"] <= 60:
        return False
    if o["wind_dir_deg"] is not None and not 0 <= o["wind_dir_deg"] <= 360:
        return False
    if o["wind_kt"] is not None and not 0 <= o["wind_kt"] <= 250:
        return False
    if o["alt_ft"] is not None and not -1500 <= o["alt_ft"] <= 65000:
        return False
    return True


# --------------------------------------------------------------------------
# format-specific parsers; each returns (wx_type, [observations]) or None
# --------------------------------------------------------------------------

def parse_label15(label, text):
    """Label 15 '(2' position report (fixed width): position, wind dir/speed, flight level, OAT.

    (2 N 12207 W 45407 274 111 389 -49 (Z   privacy-check: synthetic
       lat ddmm.m, lon ddmm.m (5-digit lon field), wind dir (--- if not sent), wind speed, flight level, OAT.
       Sample position is synthetic.
    """
    t = text.strip()
    if not t.startswith("(2") or len(t) < 27:
        return None
    b = t[2:]
    lat_h, lat_d, lat_m = b[0], b[1:3], b[3:6]
    lon_h, lon_dm = b[6], b[7:13].strip()
    wdir, wspd, fl, temp = b[13:16], b[16:19].strip(), b[19:22], b[22:25]
    if lat_h not in "NS" or not (lat_d + lat_m).isdigit() or not lon_dm.isdigit() or len(lon_dm) != 5:
        return None
    if not re.fullmatch(r"[-+MP]\d{1,2}", temp):
        return None
    lat = _dm(lat_d, lat_m[:2] + "." + lat_m[2], lat_h)
    lon = None
    if lon_h in "EW":
        # 5 digits = ddmmm (degrees, minutes, tenths); 6 digits = dddmm.m
        deg_len = len(lon_dm) - 3
        lon = int(lon_dm[:deg_len]) + int(lon_dm[deg_len:]) / 600.0
        lon = -lon if lon_h == "W" else lon
    wd = int(wdir) if wdir.isdigit() else None
    ws = int(wspd) if wspd.isdigit() else None
    level = int(fl) if fl.isdigit() else None
    return "pos_wx", [_obs(
        lat=lat, lon=lon, flight_level=level, temp_c=_signed_temp(temp),
        wind_dir_deg=wd, wind_kt=ws,
    )]


_F21 = re.compile(
    r"^POSN\s*(\d{1,2}\.\d+)\s*([NSEW])\s*(\d{1,3}\.\d+)\s*,\s*(\d{1,3})\s*,\s*(\d{6})\s*,"
    r"\s*(\d{1,5})\s*,\s*(\d{4,5}|-+|\s*)\s*,\s*(\d{1,3}|\s*)\s*,\s*([-+MP]?\s*\d{1,2}|\s*)\s*,"
)


def parse_label21(label, text):
    """Label 21 'POSN' report (e.g. Frontier): altitude, wind dir (hundredths), speed, OAT."""
    if label != "21":
        return None
    m = _F21.match(text.strip())
    if not m:
        return None
    lat_s, hemi, lon_s = m.group(1), m.group(2), m.group(3)
    # 'POSN 12.345W 45.678': the hemisphere letter follows the latitude. privacy-check: synthetic
    if hemi in ("W", "E"):
        lat, lon = float(lat_s), float(lon_s) * (-1 if hemi == "W" else 1)
    else:
        lat, lon = float(lat_s) * (-1 if hemi == "S" else 1), -float(lon_s)
    wd = ws = None
    if re.fullmatch(r"\d{4,5}", m.group(7) or "") and (m.group(8) or "").strip():
        wd = int(m.group(7)) / 100.0
        ws = int(m.group(8))
    temp = _signed_temp(m.group(9))
    if temp is None and wd is None:
        return None
    return "pos_wx", [_obs(
        lat=lat, lon=lon, alt_ft=int(m.group(6)), temp_c=temp,
        wind_dir_deg=wd, wind_kt=ws,
    )]


def parse_label22(label, text):
    """Label 22 position report (DMS position, altitude, OAT, wind dir hundredths + speed)."""
    if label != "22":
        return None
    f = text.strip().split(",")
    if len(f) < 10:
        return None
    m = re.match(r"^\s*([NS])\s*(\d{2})(\d{2})(\d{2})\s*([EW])\s*(\d{2,3})(\d{2})(\d{2})\s*$", f[0])
    if not m:
        return None
    wd = ws = None
    w = re.match(r"^\s*(\d{4,5})\s+(\d{1,3})\s*$", f[8])
    if w:
        wd, ws = int(w.group(1)) / 100.0, int(w.group(2))
    alt = _num(f[3])
    temp = _signed_temp(f[7])
    if temp is None and wd is None:
        return None
    return "pos_wx", [_obs(
        lat=_dms(m.group(2), m.group(3), m.group(4), m.group(1)),
        lon=_dms(m.group(6), m.group(7), m.group(8), m.group(5)),
        alt_ft=int(alt) if alt is not None else None,
        temp_c=temp, wind_dir_deg=wd, wind_kt=ws,
    )]


def parse_label32(label, text):
    """Label 32 'P,<family>,...' CSV position report (e.g. SkyWest): altitude, wind, OAT."""
    f = text.strip().split(",")
    if len(f) < 10 or f[0] != "P" or not re.fullmatch(r"[A-Z]", f[1]):
        return None
    p = re.match(r"^\s*([NS])\s*(\d{1,2}\.\d+)\s+([EW])\s*(\d{1,3}\.\d+)\s*$", f[5])
    if not p:
        return None
    alt = _num(f[6])
    wd, ws = _num(f[7]), _num(f[8])
    temp = _signed_temp(f[9])
    if temp is None and wd is None:
        return None
    return "pos_wx", [_obs(
        lat=float(p.group(2)) * (-1 if p.group(1) == "S" else 1),
        lon=float(p.group(4)) * (-1 if p.group(3) == "W" else 1),
        alt_ft=int(alt) if alt is not None else None,
        temp_c=temp,
        wind_dir_deg=wd if wd is not None and wd <= 360 else None,
        wind_kt=ws,
    )]


def parse_autpos(label, text):
    """Label 16 'AUTPOS' report: /ALT, /SAT static temperature, /WND dddsss."""
    if "AUTPOS" not in text:
        return None
    p = re.search(r"([NS])\s*(\d{2})(\d{2})(\d{2})\s+([EW])\s*(\d{3})(\d{2})(\d{2})", text)
    alt = re.search(r"/ALT\s+(-?\d{3,5})", text)
    sat = re.search(r"/SAT\s+([-+MP]?\s*\d{1,3})", text)
    wnd = re.search(r"/WND\s+(\d{3})(\d{3})", text)
    if not (sat or wnd):
        return None
    sat_v = None
    if sat and re.search(r"\d", sat.group(1)):
        digits = re.sub(r"[^\d]", "", sat.group(1))
        sat_v = float(digits) * (-1 if ("-" in sat.group(1) or "M" in sat.group(1)) else 1)
    return "pos_wx", [_obs(
        lat=_dms(p.group(2), p.group(3), p.group(4), p.group(1)) if p else None,
        lon=_dms(p.group(6), p.group(7), p.group(8), p.group(5)) if p else None,
        alt_ft=int(alt.group(1)) if alt else None,
        temp_c=sat_v,
        wind_dir_deg=int(wnd.group(1)) if wnd else None,
        wind_kt=int(wnd.group(2)) if wnd else None,
    )]


_H1POS = re.compile(
    r"(?:^|\s)POS([NS])(\d{2})(\d{3})([EW])(\d{2,3})(\d{3}),(.*)$", re.S
)


def parse_h1_posn(label, text):
    """H1 'POSN...' position report: flight level (hundreds of ft), OAT (M/P), wind dddss."""
    if label != "H1":
        return None
    m = _H1POS.search(text.strip())
    if not m:
        return None
    f = m.group(7).split(",")
    if len(f) < 8:
        return None
    fl = _num(f[2])
    temp = _signed_temp(f[6]) if re.match(r"^\s*[MP]", f[6] or "") else None
    wd = ws = None
    w = (f[7] or "").strip()
    if re.fullmatch(r"\d{5}", w):
        wd, ws = int(w[:3]), int(w[3:])
    elif re.fullmatch(r"\d{6}", w):
        wd, ws = int(w[:3]), int(w[3:])
    if temp is None and wd is None:
        return None
    return "pos_wx", [_obs(
        lat=_dm(m.group(2), str(int(m.group(3)) / 10.0), m.group(1)),
        lon=_dm(m.group(5), str(int(m.group(6)) / 10.0), m.group(4)),
        flight_level=int(fl) if fl is not None else None,
        temp_c=temp, wind_dir_deg=wd, wind_kt=ws,
    )]


_AMDAR_CSV = re.compile(
    r"^([NS])(\d{2})(\d{2}\.\d),([EW])(\d{3})(\d{2}\.\d),(\d{2})(\d{2})(\d{2}),\s*(-?\d+),"
    r"\s*([-+]?\d+\.\d),(\d{3}),(\d{3}),([A-Z]{2})"
)


def parse_amdar(label, text):
    """AMDAR-style H1 reports: compact ABS/SB0/EB0 lines and readable '++' profile lines."""
    lines = re.split(r"\r\n|\r|\n", text)
    head = lines[0].strip() if lines else ""
    compact = bool(re.match(r"^(?:#DF[BC])?(ABS|SB0|EB0)\d{3}[A-Z]{2}_", head))
    readable = head.startswith("++")
    if not (compact or readable):
        return None
    obs = []
    for ln in lines[1:]:
        if compact and len(ln) >= 33:
            # Fixed width: lat (thousandths deg, 6), lon (7), HHMM (4), altitude ft (6),
            # temperature (4: sign, 2 digits, tenths or '-'), wind dir (3), wind speed (3).
            lat, lon, tm, alt = ln[0:6], ln[6:13], ln[13:17], ln[17:23]
            t, wdir, wspd = ln[23:27], ln[27:30], ln[30:33]
            if (re.fullmatch(r" *-?\d{1,5}", lat) and re.fullmatch(r" *-?\d{1,6}", lon)
                    and tm.isdigit() and re.fullmatch(r" *-?\d{1,6}", alt)
                    and re.fullmatch(r"[+-]\d\d[\d-]", t)
                    and wdir.strip().isdigit() and wspd.strip().isdigit()):
                tenths = 0 if t[3] == "-" else int(t[3])
                temp = (-1 if t[0] == "-" else 1) * (int(t[1:3]) + tenths / 10.0)
                obs.append(_obs(
                    lat=int(lat) / 1000.0, lon=int(lon) / 1000.0,
                    alt_ft=int(alt), temp_c=round(temp, 1),
                    wind_dir_deg=int(wdir), wind_kt=int(wspd),
                ))
                continue
        m = _AMDAR_CSV.match(ln.strip())
        if m:
            obs.append(_obs(
                lat=_dm(m.group(2), m.group(3), m.group(1)),
                lon=_dm(m.group(5), m.group(6), m.group(4)),
                alt_ft=int(m.group(10)), temp_c=float(m.group(11)),
                wind_dir_deg=int(m.group(12)), wind_kt=int(m.group(13)),
            ))
    if not obs:
        return None
    return "amdar", obs


_WX02_LINE = re.compile(
    r"^ ?([NS ])(\d{5})([EW ])(\d{6})(\d{2})(\d{2})(\d{4})([PM ])(\d{3})(\d{3})(\d{3})"
)


def parse_wx02(label, text):
    """Airbus ACMS 'WX02' weather reports (REP281/REP286): position, altitude (tens of ft),
    temperature (tenths), wind."""
    if "WX02" not in text:
        return None
    obs = []
    for ln in re.split(r"\r\n|\r|\n", text):
        if "WX02" in ln:
            rest = ln.split("WX02", 1)[1]
            ln = rest[12:] if len(rest) > 12 else ""  # 2 letters + day + origin + destination
        m = _WX02_LINE.match(ln)
        if not m:
            continue
        temp = None
        if m.group(8) != " ":
            temp = (-1 if m.group(8) == "M" else 1) * int(m.group(9)) / 10.0
        wd = int(m.group(10))
        obs.append(_obs(
            lat=(int(m.group(2)) / 1000.0) * (-1 if m.group(1) == "S" else 1) if m.group(1) != " " else None,
            lon=(int(m.group(4)) / 1000.0) * (-1 if m.group(3) == "W" else 1) if m.group(3) != " " else None,
            alt_ft=int(m.group(7)) * 10,
            temp_c=temp,
            wind_dir_deg=wd if wd <= 360 else None,
            wind_kt=int(m.group(11)) if wd <= 360 else None,
        ))
    if not obs:
        return None
    return "wx_report", obs


_D239 = re.compile(
    r"([NS])(\d{2})(\d{3})\s*([EW])\s*(\d{2,3})(\d{3})\s*(\d{3,4})\s*([-+]\s?\d{1,2})\s*([-+]\s?\d{1,2})\s*(\d{3})\s+(\d{1,3})"
)


def parse_delta239(label, text):
    """Delta '239' report carried in H1/ACMS: position, flight level, TAT, SAT, wind."""
    if label != "H1":
        return None
    idx = text.find("/239")
    if idx >= 0:
        body = text[idx + 1:]
    elif text.startswith("239"):
        body = text
    else:
        return None
    m = _D239.search(body)
    if not m:
        return None
    lat = int(m.group(2)) + int(m.group(3)) / 1000.0
    lon = int(m.group(5)) + int(m.group(6)) / 1000.0
    lvl = int(m.group(7))
    kw = {}
    if lvl > 600:
        kw["alt_ft"] = lvl * 10
    else:
        kw["flight_level"] = lvl
    wd = int(m.group(10))
    return "wx_report", [_obs(
        lat=-lat if m.group(1) == "S" else lat,
        lon=-lon if m.group(4) == "W" else lon,
        temp_c=_signed_temp(m.group(9)),
        wind_dir_deg=wd if wd <= 360 else None,
        wind_kt=int(m.group(11)) if wd <= 360 else None,
        **kw,
    )]


def parse_weather_position_report(label, text):
    """'WEATHER/POSITION REPORT' text: SAT, ALT, LAT/LONG, FMC wind."""
    if "WEATHER/POSITION REPORT" not in text:
        return None
    sat = re.search(r"\bSAT:\s*([-+]?\d{1,2}(?:\.\d)?)", text)
    alt = re.search(r"\bALT:\s*(-?\d{1,5})", text)
    lat = re.search(r"\bLAT\s+([NS])\s*(\d{1,2}):(\d{2}(?:\.\d)?)", text)
    lon = re.search(r"\bLONG\s+([EW])\s*(\d{1,3}):(\d{2}(?:\.\d)?)", text)
    wd = re.search(r"WIND DIR[^0-9-]{0,20}(\d{1,3})", text)
    ws = re.search(r"WIND SPEED[^0-9-]{0,20}(\d{1,3})", text)
    if not sat and not (wd and ws):
        return None
    return "wx_report", [_obs(
        lat=_dm(lat.group(2), lat.group(3), lat.group(1)) if lat else None,
        lon=_dm(lon.group(2), lon.group(3), lon.group(1)) if lon else None,
        alt_ft=int(alt.group(1)) if alt else None,
        temp_c=float(sat.group(1)) if sat else None,
        wind_dir_deg=int(wd.group(1)) if wd else None,
        wind_kt=int(ws.group(1)) if ws else None,
    )]


_METAR = re.compile(r"\b(METAR|SPECI)\s+(?:COR\s+)?([A-Z]{4})\s+(\d{6}Z)")
_TAF = re.compile(r"\bTAF\s+(?:AMD\s+|COR\s+)?([A-Z]{4})\s+(\d{6}Z)")
_PIREP = re.compile(r"\b(UUA|UA)\s*/OV\s")


def _metar_fields(text):
    o = {}
    w = re.search(r"\b(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?(KT|MPS)\b", text)
    if w:
        o["wind_dir_deg"] = None if w.group(1) == "VRB" else int(w.group(1))
        spd = int(w.group(2))
        o["wind_kt"] = int(round(spd * 1.94384)) if w.group(4) == "MPS" else spd
    t = re.search(r"\s(M?\d{2})/(M?\d{2})?\s", " " + text + " ")
    if t:
        o["temp_c"] = -int(t.group(1)[1:]) if t.group(1).startswith("M") else int(t.group(1))
        if t.group(2):
            o["dewpoint_c"] = -int(t.group(2)[1:]) if t.group(2).startswith("M") else int(t.group(2))
    return o


def parse_text_weather(label, text):
    """Plain-text METAR/SPECI, TAF and PIREP/AIREP uplinks or downlinks."""
    m = _METAR.search(text)
    if m:
        f = _metar_fields(text[m.start():])
        return "metar", [_obs(station_icao=m.group(2), **f)]
    m = _TAF.search(text)
    if m:
        f = _metar_fields(text[m.start():])
        return "taf", [_obs(station_icao=m.group(1), **f)]
    if _PIREP.search(text) or "PIREP" in text or "AIREP" in text:
        o = {}
        fl = re.search(r"/FL(\d{3})", text)
        tp = re.search(r"/TP\s*(M?\d{1,2})", text)
        wv = re.search(r"/WV\s*(\d{3})(\d{2,3})", text)
        tb = re.search(r"/TB\s*([^/\r\n]+)", text)
        ic = re.search(r"/IC\s*([^/\r\n]+)", text)
        if fl:
            o["flight_level"] = int(fl.group(1))
        if tp:
            o["temp_c"] = _signed_temp(tp.group(1).replace("M", "-"))
        if wv:
            o["wind_dir_deg"], o["wind_kt"] = int(wv.group(1)), int(wv.group(2))
        if tb:
            o["turbulence"] = tb.group(1).strip()
        if ic:
            o["icing"] = ic.group(1).strip()
        return "pirep", [_obs(**o)]
    return None


PARSERS = (
    parse_label15, parse_label21, parse_label22, parse_label32, parse_autpos,
    parse_h1_posn, parse_amdar, parse_wx02, parse_delta239,
    parse_weather_position_report, parse_text_weather,
)

# Weather requests (e.g. label 5U '<station>-SA') ask for weather but carry none.
_REQUEST_LABELS = {"5U"}
_WX_KEYS = ("temp_c", "dewpoint_c", "wind_dir_deg", "wind_kt", "turbulence", "icing")


def _clean_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (bytes, bytearray)):
        return val.decode("utf-8", "replace")
    return str(val)


def _opt_str(val: Any) -> str | None:
    s = _clean_text(val).strip()
    return s or None


def classify(row):
    """Return the JSONL record for a hub row if it carries weather, else None."""
    label = _clean_text(row.get("label")).strip()
    text = _clean_text(row.get("msg_text"))
    if label in _REQUEST_LABELS or not text.strip():
        return None
    for parser in PARSERS:
        try:
            res = parser(label, text)
        except Exception:  # a malformed frame must never stop the logger
            res = None
        if not res:
            continue
        wx_type, obs = res
        obs = [o for o in obs if _plausible(o)]
        if not obs:
            continue
        # Reports without any weather element (position only) are not logged.
        if wx_type not in ("metar", "taf", "pirep") and not any(
            o[k] is not None for o in obs for k in _WX_KEYS
        ):
            continue
        return build_record(row, wx_type, obs)
    return None


def _source_name(message_type):
    mt = _clean_text(message_type).strip().upper()
    if mt.startswith("VDL"):
        return "vdl2"
    if mt.startswith("ACARS"):
        return "acars"
    return mt.lower() or "unknown"


def _iso_utc(ts):
    t = dt.datetime.fromtimestamp(float(ts), UTC)
    return t.isoformat(timespec="milliseconds").replace("+00:00", "Z")


RAW_COLUMNS = (
    "id", "message_type", "msg_time", "station_id", "toaddr", "fromaddr", "depa", "dsta",
    "lat", "lon", "alt", "msg_text", "tail", "flight", "icao", "freq", "mode", "label",
    "block_id", "msgno", "error", "level",
)


def build_record(row, wx_type, obs):
    freq = _num(_clean_text(row.get("freq")))
    libacars_raw = row.get("libacars")
    libacars = _clean_text(libacars_raw) if libacars_raw is not None else ""
    try:
        libacars_obj = json.loads(libacars) if libacars else None
    except ValueError:
        libacars_obj = libacars
    raw = {
        k: (_clean_text(row.get(k)) if isinstance(row.get(k), (bytes, bytearray)) else row.get(k))
        for k in RAW_COLUMNS
        if k in row
    }
    raw["libacars"] = libacars_obj
    return {
        "ts_utc": _iso_utc(row["msg_time"]),
        "source": _source_name(row.get("message_type")),
        "freq_mhz": freq,
        "flight": _opt_str(row.get("flight")),
        "tail": _opt_str(row.get("tail")),
        "icao_hex": _opt_str(row.get("icao")),
        "label": _opt_str(row.get("label")),
        "block_id": _opt_str(row.get("block_id")),
        "msgno": _opt_str(row.get("msgno")),
        "wx_type": wx_type,
        "parsed": obs[0],
        "observations": obs,
        "hub_row_id": row.get("id"),
        "raw": raw,
    }


# --------------------------------------------------------------------------
# hub database
# --------------------------------------------------------------------------

def open_db(path):
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def read_rows(con, after_id, limit=5000):
    cols = ", ".join(RAW_COLUMNS[:-1] + ("libacars", "level"))
    cur = con.execute(
        "SELECT " + cols + " FROM messages WHERE id > ? ORDER BY id LIMIT ?", (after_id, limit)
    )
    return [dict(r) for r in cur.fetchall()]


def max_id(con):
    return int(con.execute("SELECT COALESCE(MAX(id), 0) FROM messages").fetchone()[0])


# --------------------------------------------------------------------------
# output sinks
# --------------------------------------------------------------------------

def day_dir(root, ts_utc):
    d = dt.datetime.fromisoformat(ts_utc.replace("Z", "+00:00")).astimezone(UTC)
    return os.path.join(root, "live", d.strftime("%Y"), d.strftime("%m"), d.strftime("%d"))


def _existing_ids(path):
    seen = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    seen.add(json.loads(line).get("hub_row_id"))
                except ValueError:
                    continue
    return seen


def append_local(root, records):
    """Append records, skipping hub ids already present in the day's file. Returns lines written."""
    written = 0
    by_day = {}
    for r in records:
        by_day.setdefault(day_dir(root, r["ts_utc"]), []).append(r)
    for d, recs in by_day.items():
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, OUTPUT_NAME)
        seen = _existing_ids(path)
        with open(path, "a", encoding="utf-8") as fh:
            for r in recs:
                if r.get("hub_row_id") is not None and r["hub_row_id"] in seen:
                    continue
                fh.write(json.dumps(r, ensure_ascii=True, separators=(",", ":")) + "\n")
                seen.add(r.get("hub_row_id"))
                written += 1
            fh.flush()
            os.fsync(fh.fileno())
    return written


# Fallback inline receiver when --remote-command is not set (prefer collector/acars_remote_append.py
# via SSH authorized_keys command="...",restrict + --remote-command forced).
REMOTE_APPEND = r'''
import json, os, sys, datetime as dt
from pathlib import Path
live_base = (Path(sys.argv[1]).resolve(strict=False) / "live").resolve(strict=False)
recs = json.load(sys.stdin)
written = 0
groups = {}
for r in recs:
    d = dt.datetime.fromisoformat(str(r["ts_utc"]).replace("Z", "+00:00")).astimezone(dt.timezone.utc)
    dd = (live_base / d.strftime("%Y") / d.strftime("%m") / d.strftime("%d")).resolve(strict=False)
    if not dd.is_relative_to(live_base):
        raise ValueError(f"path escapes live root: {dd}")
    groups.setdefault(dd, []).append(r)
for dd, rs in groups.items():
    dd.mkdir(parents=True, exist_ok=True)
    p = dd / "acars_wx.jsonl"
    seen = set()
    if p.exists():
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    seen.add(json.loads(line).get("hub_row_id"))
                except ValueError:
                    pass
    with p.open("a", encoding="utf-8") as fh:
        for r in rs:
            if r.get("hub_row_id") is not None and r["hub_row_id"] in seen:
                continue
            fh.write(json.dumps(r, ensure_ascii=True, separators=(",", ":")) + "\n")
            seen.add(r.get("hub_row_id"))
            written += 1
        fh.flush()
        os.fsync(fh.fileno())
print(written)
'''

_VALID_SSH_HOST_KEY_MODES = frozenset({"yes", "accept-new"})


def append_remote(
    target,
    root,
    records,
    timeout=90,
    *,
    remote_command="",
    strict_host_key="yes",
):
    tgt = str(target or "").strip()
    if not tgt or tgt.startswith("-"):
        raise ValueError(f"invalid SSH target {target!r}")
    hk_mode = str(strict_host_key or "yes").strip().lower()
    if hk_mode not in _VALID_SSH_HOST_KEY_MODES:
        raise ValueError(f"unsupported StrictHostKeyChecking mode {strict_host_key!r} (use 'yes' or 'accept-new')")
    rcmd_cfg = str(remote_command or "").strip()
    if rcmd_cfg.lower() == "forced":
        remote_cmd = "acars-remote-append"
    elif rcmd_cfg:
        remote_cmd = "python3 " + shlex.quote(rcmd_cfg) + " " + shlex.quote(str(root))
    else:
        remote_cmd = "python3 -c " + shlex.quote(REMOTE_APPEND) + " " + shlex.quote(str(root))
    proc = subprocess.run(
        [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", f"StrictHostKeyChecking={hk_mode}",
            "-o", "ConnectTimeout=15",
            "--",
            tgt,
            remote_cmd,
        ],
        input=json.dumps(records),
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError("remote append failed rc=%d: %s" % (proc.returncode, proc.stderr.strip()[:300]))
    return int(proc.stdout.strip() or 0)


# --------------------------------------------------------------------------
# main loop
# --------------------------------------------------------------------------

def load_state(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


_INIT_UMASK = os.umask(0o022)
os.umask(_INIT_UMASK)


def save_state(path, state):
    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.tmp.", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(state, fh)
            fh.flush()
            os.fsync(fh.fileno())
        if os.name != "nt":
            os.chmod(tmp, 0o666 & ~_INIT_UMASK)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def process_once(args, state):
    con = open_db(args.db)
    try:
        top = max_id(con)
        last = int(state.get("last_id", 0))
        if top < last:
            log("hub database id went backwards (max %d < last %d); restarting from 0" % (top, last))
            last = 0
        rows = read_rows(con, last)
    finally:
        con.close()
    if not rows:
        return 0, 0
    records = []
    malformed = 0
    for row in rows:
        try:
            rec = classify(row)
        except Exception as exc:
            malformed += 1
            log("WARNING: skipping malformed hub row id=%r (%s: %s)" % (row.get("id"), type(exc).__name__, exc))
            continue
        if rec:
            records.append(rec)
    written = 0
    if records:
        if args.ssh_target:
            written = append_remote(
                args.ssh_target,
                args.remote_data_root,
                records,
                remote_command=getattr(args, "remote_command", ""),
                strict_host_key=getattr(args, "ssh_strict_host_key", "yes"),
            )
        else:
            written = append_local(args.data_root, records)
    state["last_id"] = rows[-1]["id"]
    state["updated_utc"] = dt.datetime.now(UTC).isoformat(timespec="seconds")
    state["frames_seen"] = int(state.get("frames_seen", 0)) + len(rows)
    state["weather_written"] = int(state.get("weather_written", 0)) + written
    if malformed:
        state["skipped_malformed"] = int(state.get("skipped_malformed", 0)) + malformed
    save_state(args.state, state)
    return len(rows), written


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=os.environ.get("ACARS_WX_DB", ""), help="ACARS hub SQLite database (opened read-only)")
    ap.add_argument("--data-root", default=os.environ.get("ACARS_WX_DATA_ROOT", ""), help="local data root containing live/")
    ap.add_argument("--ssh-target", default=os.environ.get("ACARS_WX_SSH_TARGET", ""), help="SSH target that can write the data root")
    ap.add_argument("--remote-data-root", default=os.environ.get("ACARS_WX_REMOTE_DATA_ROOT", "/mnt/weather-ml"))
    ap.add_argument(
        "--remote-command",
        default=os.environ.get("ACARS_WX_REMOTE_COMMAND", ""),
        help="'forced' when SSH authorized_keys enforces acars_remote_append.py, a remote script path, or empty for inline fallback",
    )
    ap.add_argument(
        "--ssh-strict-host-key",
        default=os.environ.get("ACARS_WX_SSH_STRICT_HOST_KEY", "yes"),
        choices=("yes", "accept-new"),
        help="SSH StrictHostKeyChecking mode (default: yes)",
    )
    state_default = os.environ.get("ACARS_WX_STATE", "").strip()
    if not state_default and os.environ.get("STATE_DIRECTORY", "").strip():
        state_default = os.path.join(os.environ["STATE_DIRECTORY"].strip().split(os.pathsep)[0], "state.json")
    ap.add_argument("--state", default=state_default, help="state file holding the last processed hub row id")
    ap.add_argument("--interval", type=float, default=float(os.environ.get("ACARS_WX_INTERVAL", "30")), help="poll interval seconds")
    ap.add_argument("--once", action="store_true", help="process new rows once and exit")
    ap.add_argument("--dry-run", action="store_true", help="print weather records as JSONL without writing or saving state")
    ap.add_argument("--from-id", type=int, default=None, help="start after this hub row id (overrides state)")
    ap.add_argument("--version", action="version", version=VERSION)
    args = ap.parse_args(argv)
    if not args.db:
        ap.error("--db is required")
    if not args.dry_run and not args.data_root and not args.ssh_target:
        ap.error("one of --data-root or --ssh-target is required")
    if not args.state and not args.dry_run:
        ap.error("--state is required")
    return args


def dry_run(args):
    con = open_db(args.db)
    try:
        rows = read_rows(con, args.from_id or 0, limit=10 ** 9)
    finally:
        con.close()
    n = 0
    for row in rows:
        try:
            rec = classify(row)
        except Exception as exc:
            log("WARNING: skipping malformed hub row id=%r (%s: %s)" % (row.get("id"), type(exc).__name__, exc))
            continue
        if rec:
            print(json.dumps(rec, ensure_ascii=True))
            n += 1
    log("dry-run: %d frames scanned, %d weather frames" % (len(rows), n))
    return 0


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        return dry_run(args)
    state = load_state(args.state)
    if args.from_id is not None:
        state["last_id"] = args.from_id
    log("acars-wx-logger %s starting; last_id=%s" % (VERSION, state.get("last_id", 0)))
    backoff = args.interval
    while True:
        try:
            scanned, written = process_once(args, state)
            if scanned:
                log("scanned %d new frames, wrote %d weather records, last_id=%s" % (scanned, written, state["last_id"]))
            backoff = args.interval
        except Exception as exc:  # keep running through transient DB/SSH/NFS errors
            log("ERROR %s: %s; retrying in %.0fs" % (type(exc).__name__, exc, backoff))
            backoff = min(backoff * 2, 600)
        if args.once:
            return 0
        time.sleep(backoff)


if __name__ == "__main__":
    sys.exit(main())

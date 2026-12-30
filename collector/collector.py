#!/usr/bin/env python3
"""weather-ml collector: GOES-16/19 ABI crops (regional box around the local site)
+ IEM ASOS surface + MRMS radar labels + LibreWXR snapshots + local station via MQTT.

Usage: collector.py live | backfill | mrms-backfill | discover-storms | hrit-ingest | healthcheck

Site, domain, stations and service endpoints are configured with environment
variables; see .env.example.
"""
import csv
import io
import json
import os
import re
import shutil
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

import numpy as np


def _normalize_mqtt_topic(raw: str) -> str:
    val = (raw or "").strip()
    return "" if val.lower() in ("", "none", "off", "false", "0", "disabled") else val


def _secret_env(name: str, default: str = "") -> str:
    """Read secret from `<NAME>_FILE` (Docker/Podman/systemd secret file) if set, else `<NAME>`."""
    file_var = f"{name}_FILE"
    fp = os.environ.get(file_var, "").strip()
    if fp:
        try:
            return Path(fp).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise SystemExit(f"unable to read secret file {file_var}={fp!r}: {exc}")
    return os.environ.get(name, default).strip()


DATA = Path(os.environ.get("DATA_DIR", "/data"))
LIBREWXR = os.environ.get("LIBREWXR_URL", "").rstrip("/")  # e.g. http://librewxr:8080; empty disables LibreWXR snapshots
EVENTS = Path(os.environ.get("EVENTS_FILE", "/app/events.json"))
INCLUDE_DISCOVERED_EVENTS = os.environ.get("INCLUDE_DISCOVERED_EVENTS", "1").strip().lower() not in ("0", "false", "no")
_GOES19_CUTOVER_RAW = os.environ.get("GOES19_CUTOVER_UTC", "2025-04-07T15:00:00Z").strip()
GOES19_CUTOVER_UTC = datetime.fromisoformat(_GOES19_CUTOVER_RAW.replace("Z", "+00:00")).astimezone(timezone.utc)
LIVE_INTERVAL = int(os.environ.get("LIVE_INTERVAL_SEC", "600"))
GOES_KEY_MAX_RETRIES = max(1, int(os.environ.get("GOES_KEY_MAX_RETRIES", "3")))
HEALTHCHECK_MAX_AGE_SEC = max(120, int(os.environ.get("HEALTHCHECK_MAX_AGE_SEC", str(max(1800, LIVE_INTERVAL * 3)))))
HEALTHCHECK_MAX_CONSECUTIVE_ERRORS = max(1, int(os.environ.get("HEALTHCHECK_MAX_CONSECUTIVE_ERRORS", "3")))
NOTIFY_URL = os.environ.get("WEATHER_ML_NOTIFY_URL", "").strip()
NOTIFY_TOKEN = _secret_env("WEATHER_ML_NOTIFY_TOKEN")
NOTIFY_FORMAT = os.environ.get("WEATHER_ML_NOTIFY_FORMAT", "auto").strip().lower()
NOTIFY_REQUIRE_HTTPS = os.environ.get("WEATHER_ML_NOTIFY_REQUIRE_HTTPS", "0").strip().lower() in ("1", "true", "yes")
ALERT_TOPIC = _normalize_mqtt_topic(os.environ.get("WEATHER_ML_ALERT_TOPIC", "weather-ml/alerts/collector"))
HEARTBEAT_TOPIC = _normalize_mqtt_topic(os.environ.get("WEATHER_ML_HEARTBEAT_TOPIC", "weather-ml/heartbeat/collector"))


def _req_float(name):
    v = os.environ.get(name, "").strip()
    if not v:
        raise SystemExit(f"missing required setting {name}; see .env.example")
    try:
        return float(v)
    except ValueError:
        raise SystemExit(f"{name} must be a number, got {v!r}; see .env.example")


# Regional box around the local site (e.g. ~400 miles across, biased west toward incoming storms).
# WEATHER_ML_SITE_LAT / WEATHER_ML_SITE_LON document the site itself; crops use the box below.
SITE_LAT = os.environ.get("WEATHER_ML_SITE_LAT", "").strip()
SITE_LON = os.environ.get("WEATHER_ML_SITE_LON", "").strip()
LAT_MIN, LAT_MAX = _req_float("WEATHER_ML_LAT_MIN"), _req_float("WEATHER_ML_LAT_MAX")
LON_MIN, LON_MAX = _req_float("WEATHER_ML_LON_MIN"), _req_float("WEATHER_ML_LON_MAX")
if not (-90.0 <= LAT_MIN < LAT_MAX <= 90.0):
    raise SystemExit(f"invalid latitude bounds: WEATHER_ML_LAT_MIN={LAT_MIN} WEATHER_ML_LAT_MAX={LAT_MAX}")
if not (-180.0 <= LON_MIN < LON_MAX <= 180.0):
    raise SystemExit(f"invalid longitude bounds: WEATHER_ML_LON_MIN={LON_MIN} WEATHER_ML_LON_MAX={LON_MAX}")
if SITE_LAT and not (LAT_MIN <= float(SITE_LAT) <= LAT_MAX):
    raise SystemExit(f"WEATHER_ML_SITE_LAT={SITE_LAT} lies outside [{LAT_MIN}, {LAT_MAX}]")
if SITE_LON and not (LON_MIN <= float(SITE_LON) <= LON_MAX):
    raise SystemExit(f"WEATHER_ML_SITE_LON={SITE_LON} lies outside [{LON_MIN}, {LON_MAX}]")
BBOX = f"{LON_MIN},{LAT_MIN},{LON_MAX},{LAT_MAX}"

# Bands matching what GOES-19 HRIT delivers offline via SatDump
HRIT_BANDS = ["CMI_C02", "CMI_C07", "CMI_C08", "CMI_C09", "CMI_C13", "CMI_C14", "CMI_C15"]

SURFACE_STATIONS = [s.strip().upper() for s in os.environ.get("SURFACE_STATIONS", "").split(",") if s.strip()]
if not SURFACE_STATIONS:
    raise SystemExit("missing required setting SURFACE_STATIONS (comma-separated ASOS/AWOS IDs); see .env.example")
SURFACE_FIELDS = [
    "tmpf", "dwpf", "relh", "drct", "sknt", "gust",
    "alti", "mslp", "p01i", "vsby", "wxcodes", "ice_accretion_1hr",
    "metar",  # raw METAR: 5-min HFMETARs carry temp/dewpoint only in the RMK T-group
]
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
UA = {"User-Agent": "weather-ml-collector/1.0 (homelab)"}


def log(*a):
    print(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), *a, flush=True)


def utcnow():
    return datetime.now(timezone.utc)


def discovered_events_path() -> Path:
    override = os.environ.get("DISCOVERED_EVENTS_FILE", "").strip()
    return Path(override) if override else (DATA / "historical" / "discovered_events.json")


_EVENT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_VALID_GOES_SATS = frozenset({16, 17, 18, 19})


def validate_event_entry(ev: dict, *, historical_root: Path | None = None) -> dict:
    """Validate an event catalog entry and ensure its target directory stays inside `historical/`."""
    if not isinstance(ev, dict):
        raise ValueError(f"event entry must be an object, got {type(ev).__name__}")
    for key in ("name", "sat", "start", "hours"):
        if key not in ev:
            raise ValueError(f"event entry missing required key {key!r}")
    name = str(ev.get("name", "")).strip()
    if not _EVENT_NAME_RE.fullmatch(name) or ".." in Path(name).parts:
        raise ValueError(f"invalid event name {name!r} (must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$)")
    try:
        sat = int(ev["sat"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid event sat {ev.get('sat')!r} for {name!r}") from exc
    if sat not in _VALID_GOES_SATS:
        raise ValueError(f"unsupported GOES satellite {sat!r} for {name!r}")
    try:
        hours = int(ev["hours"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid event hours {ev.get('hours')!r} for {name!r}") from exc
    if not (1 <= hours <= 240):
        raise ValueError(f"event hours {hours} out of allowed [1, 240] range for {name!r}")
    try:
        event_window_utc(ev)
    except Exception as exc:
        raise ValueError(f"invalid ISO-8601 event start {ev.get('start')!r} for {name!r}") from exc
    hist_base = (historical_root or (DATA / "historical")).resolve(strict=False)
    ev_dir = (hist_base / name).resolve(strict=False)
    if ev_dir == hist_base or not ev_dir.is_relative_to(hist_base):
        raise ValueError(f"event directory escapes historical root for {name!r}")
    return ev


def event_window_utc(ev: dict) -> tuple[datetime, datetime]:
    raw_s = str(ev["start"]).replace("Z", "+00:00")
    st = datetime.fromisoformat(raw_s)
    st = st.replace(tzinfo=timezone.utc) if st.tzinfo is None else st.astimezone(timezone.utc)
    return st, st + timedelta(hours=int(ev["hours"]))


def events_overlap(ev_a: dict, ev_b: dict, *, buffer_hours: float = 0.0) -> bool:
    if ev_a.get("name") and ev_a.get("name") == ev_b.get("name"):
        return True
    s_a, e_a = event_window_utc(ev_a)
    s_b, e_b = event_window_utc(ev_b)
    buf = timedelta(hours=max(0.0, float(buffer_hours)))
    return s_a < (e_b + buf) and s_b < (e_a + buf)


def merge_event_catalogs(
    curated_events: list[dict],
    discovered_events: list[dict],
    *,
    min_gap_hours: float = 2.0,
) -> list[dict]:
    """Preserve authoritative curated events first, then append non-overlapping discovered storm events."""
    merged: list[dict] = []
    for cur in curated_events:
        validate_event_entry(cur)
        merged.append(cur)
    for cand in discovered_events:
        if not isinstance(cand, dict):
            continue
        if "YYYY" in str(cand.get("start", "")):
            continue
        if not all(k in cand for k in ("name", "sat", "start", "hours")):
            continue
        try:
            validate_event_entry(cand)
            if any(events_overlap(cand, prev, buffer_hours=min_gap_hours) for prev in merged):
                continue
        except Exception:
            continue
        merged.append(cand)
    return merged


def load_events_catalog(*, allow_missing_base: bool = False, include_discovered: bool | None = None) -> list[dict]:
    events: list[dict] = []
    if EVENTS.is_file():
        events = json.loads(EVENTS.read_text(encoding="utf-8"))
        if not isinstance(events, list):
            raise SystemExit(f"events catalog {EVENTS} must be a JSON array")
        for ev in events:
            if isinstance(ev, dict) and "YYYY" in str(ev.get("start", "")):
                raise SystemExit(
                    f"events catalog {EVENTS} still contains placeholder timestamps ({ev.get('name')!r}); replace with real UTC event windows"
                )
            try:
                validate_event_entry(ev)
            except ValueError as exc:
                raise SystemExit(f"invalid event entry in {EVENTS}: {exc}")
    elif not allow_missing_base:
        raise SystemExit(
            f"events catalog not found at {EVENTS}; copy collector/events.example.json to collector/events.json and edit it"
        )

    use_disc = INCLUDE_DISCOVERED_EVENTS if include_discovered is None else bool(include_discovered)
    if use_disc:
        dp = discovered_events_path()
        if dp.is_file():
            try:
                raw_disc = json.loads(dp.read_text(encoding="utf-8"))
                disc_list = raw_disc.get("events", []) if isinstance(raw_disc, dict) else raw_disc
                if isinstance(disc_list, list) and disc_list:
                    before = len(events)
                    events = merge_event_catalogs(events, disc_list)
                    added = len(events) - before
                    if added > 0:
                        log(f"merged {added} discovered storm event(s) from {dp} (total catalog={len(events)})")
            except Exception as exc:
                log(f"WARNING: failed reading discovered storm catalog {dp}: {exc}")
    return events


# ---------------------------------------------------------------- GOES
_fs = None


def fs():
    global _fs
    if _fs is None:
        import s3fs
        _fs = s3fs.S3FileSystem(anon=True, config_kwargs={"connect_timeout": 15, "read_timeout": 60})
    return _fs


import goes_align
import hrit_ingest

ABI_CROP_MARGIN_RAD = 1.5e-4  # ~2 ABI 2 km pixels of bilinear safety margin around domain perimeter
LIVE_ALIGN_OFFSET_SEC = int(os.environ.get("LIVE_ALIGN_OFFSET_SEC", "330"))
MRMS_MAX_CATCHUP_HOURS = max(3, int(os.environ.get("MRMS_MAX_CATCHUP_HOURS", "24")))
MRMS_AUX_RETRY_MINUTES = max(10, int(os.environ.get("MRMS_AUX_RETRY_MINUTES", "90")))
_GOES_EXPECTED_LON0_RAW = os.environ.get("GOES_EXPECTED_LON0", "-75.2").strip()
GOES_EXPECTED_LON0 = float(_GOES_EXPECTED_LON0_RAW) if _GOES_EXPECTED_LON0_RAW else None
GOES_LON0_MAX_DRIFT_DEG = max(0.5, float(os.environ.get("GOES_LON0_MAX_DRIFT_DEG", "2.5")))
GOES_ALLOW_CHECKOUT_LON0 = os.environ.get("GOES_ALLOW_CHECKOUT_LON0", "0").strip().lower() in ("1", "true", "yes")


def latlon_to_abi_xy(lat_deg, lon_deg, proj):
    """GOES-R PUG exact geodetic (lat, lon) -> ABI fixed-grid scan angles (x, y) in rad."""
    return goes_align.latlon_to_abi_xy(lat_deg, lon_deg, proj)


def scan_start(key):
    """Parse the sYYYYJJJHHMMSSs start stamp from an ABI filename -> datetime UTC."""
    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key)
    if not m:
        return None
    y, j, hh, mm, ss = map(int, m.groups())
    return datetime(y, 1, 1, tzinfo=timezone.utc) + timedelta(days=j - 1, hours=hh, minutes=mm, seconds=ss)


def scan_end(key):
    """Parse the eYYYYJJJHHMMSSs end stamp from an ABI filename -> datetime UTC."""
    m = re.search(r"_e(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key)
    if not m:
        return None
    y, j, hh, mm, ss = map(int, m.groups())
    return datetime(y, 1, 1, tzinfo=timezone.utc) + timedelta(days=j - 1, hours=hh, minutes=mm, seconds=ss)


def is_ten_minute(key):
    """CONUS scans start ~:01,:06,:11,:16...; keep the :x1 ones => 10-minute cadence."""
    t = scan_start(key)
    return t is None or (t.minute % 10) < 5


def list_hour(sat, t, refresh=False):
    prefix = f"noaa-goes{sat}/ABI-L2-MCMIPC/{t.year}/{t.timetuple().tm_yday:03d}/{t.hour:02d}/"
    try:
        keys = fs().ls(prefix, refresh=refresh)
    except FileNotFoundError:
        return prefix, None
    return prefix, sorted(k for k in keys if k.endswith(".nc"))


def select_goes_satellite(slot_utc: datetime, *, probe_s3: bool = False, list_hour_fn=None) -> int:
    """Select operational GOES-East satellite (16 before GOES19_CUTOVER_UTC, 19 on/after) with optional S3 fallback."""
    t = slot_utc.replace(tzinfo=timezone.utc) if slot_utc.tzinfo is None else slot_utc.astimezone(timezone.utc)
    preferred = 19 if t >= GOES19_CUTOVER_UTC else 16
    if not probe_s3:
        return preferred
    lfn = list_hour_fn or list_hour
    try:
        _p, keys = lfn(preferred, t)
        if keys:
            return preferred
        alt = 16 if preferred == 19 else 19
        _pa, alt_keys = lfn(alt, t)
        if alt_keys:
            return alt
    except Exception:
        pass
    return preferred


def _domain_abi_xy_bounds(proj) -> tuple[float, float, float, float]:
    """Compute ABI `(x_min, x_max, y_min, y_max)` covering the full curved lat/lon domain perimeter."""
    return hrit_ingest.domain_abi_xy_bounds(
        proj,
        (LAT_MIN, LAT_MAX, LON_MIN, LON_MAX),
        margin_rad=ABI_CROP_MARGIN_RAD,
    )


def crop_and_save(s3_key, out_file):
    import xarray as xr

    with fs().open(s3_key, "rb") as f:
        raw = f.read()
    sat_bucket = s3_key.split("/")[0] if "/" in str(s3_key) else "noaa-goes19"
    plat_guess = "G16" if "16" in sat_bucket else "G19"
    with xr.open_dataset(io.BytesIO(raw), engine="h5netcdf", mask_and_scale=False) as ds:
        payload = hrit_ingest.extract_crop_payload_from_dataset(
            ds,
            domain_bounds=(LAT_MIN, LAT_MAX, LON_MIN, LON_MAX),
            source=str(s3_key),
            satellite_default=sat_bucket,
            platform_default=plat_guess,
            scene_default="CONUS",
            expected_lon0=GOES_EXPECTED_LON0,
            max_drift_deg=GOES_LON0_MAX_DRIFT_DEG,
            allow_checkout=GOES_ALLOW_CHECKOUT_LON0,
        )
    if not str(payload["scan_start_utc"]):
        st_dt = scan_start(str(s3_key))
        if st_dt is not None:
            payload["scan_start_utc"] = np.array(hrit_ingest.format_utc_z(st_dt))
    if not str(payload["scan_end_utc"]):
        en_dt = scan_end(str(s3_key)) or scan_start(str(s3_key))
        if en_dt is not None:
            payload["scan_end_utc"] = np.array(hrit_ingest.format_utc_z(en_dt))
    return hrit_ingest.atomic_save_goes_npz(Path(out_file), payload)


# ---------------------------------------------------------------- ASOS
def fetch_asos(t0, t1, tries=6):
    params = [
        ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "yes"),
        ("missing", "M"), ("trace", "T"), ("direct", "no"),
        ("sts", t0.strftime("%Y-%m-%dT%H:%MZ")), ("ets", t1.strftime("%Y-%m-%dT%H:%MZ")),
        ("report_type", "1"), ("report_type", "3"), ("report_type", "4"),
    ]
    params += [("station", s) for s in SURFACE_STATIONS]
    params += [("data", d) for d in SURFACE_FIELDS]
    url = IEM_URL + "?" + urlencode(params)
    delay = 10
    last = None
    for attempt in range(tries):
        try:
            with urlopen(Request(url, headers=UA), timeout=120) as resp:
                body = resp.read().decode("utf-8", "replace")
            if body.lstrip().startswith("station"):
                return body
            last = f"unexpected body: {body[:120]!r}"
        except HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except (URLError, TimeoutError, OSError) as e:
            last = f"{type(e).__name__}: {e}"
        log(f"  IEM ASOS attempt {attempt + 1}/{tries} failed ({last}); retrying in {delay}s")
        time.sleep(delay)
        delay = min(delay * 2, 300)
    raise RuntimeError(f"IEM ASOS failed after {tries} tries: {last}")


_TG = re.compile(r"\bT([01])(\d{3})(?:([01])(\d{3}))?\b")


def _c_to_f(sign, digits):
    c = int(digits) / 10.0
    return round((-c if sign == "1" else c) * 9.0 / 5.0 + 32.0, 2)


def enrich_asos(body):
    """Fill tmpf/dwpf that are 'M' on 5-min HFMETARs from the METAR RMK T-group."""
    rows = list(csv.reader(io.StringIO(body)))
    if not rows:
        return body, 0
    hdr = rows[0]
    try:
        it, idp, im = hdr.index("tmpf"), hdr.index("dwpf"), hdr.index("metar")
    except ValueError:
        return body, max(len(rows) - 1, 0)
    filled = 0
    for r in rows[1:]:
        if len(r) <= max(it, idp, im):
            continue
        m = _TG.search(r[im] or "")
        if not m:
            continue
        if r[it] in ("M", "") :
            r[it] = str(_c_to_f(m.group(1), m.group(2)))
            filled += 1
        if r[idp] in ("M", "") and m.group(3) is not None:
            r[idp] = str(_c_to_f(m.group(3), m.group(4)))
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue(), len(rows) - 1


def _os_replace_retry(src, dst, retries=5, delay_s=0.05):
    last_err = None
    for attempt in range(max(1, retries)):
        try:
            os.replace(src, dst)
            return
        except OSError as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(delay_s * (2 ** attempt))
    try:
        Path(src).unlink(missing_ok=True)
    except OSError:
        pass
    raise last_err


import gzip
import tempfile


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    tmp = Path(tmp_str)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        hrit_ingest._chmod_shared_data_file(tmp)
        _os_replace_retry(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def nonempty(path):
    return path.exists() and path.stat().st_size > 0


# ---------------------------------------------------------------- LibreWXR
def get_json(url, timeout=60):
    with urlopen(Request(url, headers=UA), timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def in_bbox(feature):
    try:
        geom = feature.get("geometry") or {}
        coords = geom.get("coordinates")
        if geom.get("type") == "Point":
            lon, lat = coords[0], coords[1]
            return LON_MIN <= lon <= LON_MAX and LAT_MIN <= lat <= LAT_MAX
        # polygons: keep if any vertex falls in bbox
        pts = []
        def walk(c):
            if isinstance(c, (list, tuple)) and c and isinstance(c[0], (int, float)):
                pts.append(c)
            elif isinstance(c, (list, tuple)):
                for x in c:
                    walk(x)
        walk(coords)
        return any(LON_MIN <= p[0] <= LON_MAX and LAT_MIN <= p[1] <= LAT_MAX for p in pts)
    except Exception:
        return True


def librewxr_snapshot():
    if not LIBREWXR:
        return {"fetched_utc": utcnow().isoformat(), "skipped": "LIBREWXR_URL not set"}, 0
    snap = {"fetched_utc": utcnow().isoformat(), "bbox": [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX], "endpoints": {}}
    reqs = {
        "storm_cells": "/v2/storm-cells",  # filter to bbox locally
        "alerts": f"/v2/alerts?bbox={BBOX}",
        "lightning": f"/v2/lightning?bbox={BBOX}&minutes=30",
        "weather_maps": "/public/weather-maps.json",  # radar frame timestamps (ground-truth index)
    }
    ok = 0
    for name, path in reqs.items():
        try:
            status, data = get_json(LIBREWXR + path)
            entry = {"url": path, "status": status}
            if name == "storm_cells" and isinstance(data, dict) and "features" in data:
                feats = [f for f in data["features"] if in_bbox(f)]
                entry["total_features"] = len(data["features"])
                entry["data"] = {**{k: v for k, v in data.items() if k != "features"}, "features": feats}
            else:
                entry["data"] = data
            snap["endpoints"][name] = entry
            ok += 1
        except Exception as e:
            snap["endpoints"][name] = {"url": path, "error": f"{type(e).__name__}: {e}"}
    return snap, ok


# ---------------------------------------------------------------- live
_goes_bad_keys: dict[str, int] = {}
_last_cycle_details: dict[str, dict] = {}


def live_goes(now):
    keys = []
    for back in (2, 1, 0):
        t_hr = now - timedelta(hours=back)
        sat_hr = select_goes_satellite(t_hr)
        _, ks = list_hour(sat_hr, t_hr, refresh=True)
        if ks:
            keys += ks
    keys = [k for k in keys if is_ten_minute(k)]
    # Process newest scans FIRST so a bad older object never delays real-time t0 frames,
    # and cap retries per bad S3 key so corrupt upstream objects cannot stall the loop for 3 hours.
    latest_key = keys[-1] if keys else None
    latest_t = (scan_start(latest_key) or now) if latest_key is not None else None
    latest_out = (
        DATA / "live" / f"{latest_t:%Y/%m/%d}" / "goes" / (Path(latest_key).stem + ".npz")
        if (latest_key is not None and latest_t is not None)
        else None
    )
    saved = already = failed = quarantined = 0
    latest_quarantined = False
    last_err = None
    for k in reversed(keys[-18:]):
        t = scan_start(k) or now
        out = DATA / "live" / f"{t:%Y/%m/%d}" / "goes" / (Path(k).stem + ".npz")
        if nonempty(out):
            already += 1
            continue
        if _goes_bad_keys.get(k, 0) >= GOES_KEY_MAX_RETRIES:
            quarantined += 1
            if k == latest_key:
                latest_quarantined = True
            continue
        try:
            shape = crop_and_save(k, out)
            _goes_bad_keys.pop(k, None)
            saved += 1
            log(f"  GOES saved {out.relative_to(DATA)} {shape}")
        except Exception as e:
            cnt = _goes_bad_keys.get(k, 0) + 1
            if len(_goes_bad_keys) >= 256 and k not in _goes_bad_keys:
                _goes_bad_keys.pop(next(iter(_goes_bad_keys)))
            _goes_bad_keys[k] = cnt
            failed += 1
            last_err = f"{Path(k).name}: {type(e).__name__}: {e}"
            log(f"  GOES ERROR ({cnt}/{GOES_KEY_MAX_RETRIES}) {Path(k).name}: {type(e).__name__}: {e}")
    _last_cycle_details["goes"] = {
        "listed": len(keys),
        "saved": saved,
        "already": already,
        "failed_keys": failed,
        "quarantined_keys": quarantined,
        "latest_quarantined": latest_quarantined,
        "last_key_error": last_err,
    }
    if not keys:
        log("  GOES: no scans listed for the last 3 hours")
    elif (failed > 0 or latest_quarantined) and (latest_out is None or not nonempty(latest_out)):
        why = last_err or f"newest scan {Path(latest_key).name if latest_key else 'unknown'} quarantined after >={GOES_KEY_MAX_RETRIES} failures"
        raise RuntimeError(f"GOES failed with newest scan missing ({why})")
    elif saved == 0:
        suffix = f" (older lookback errors={failed}, quarantined={quarantined})" if (failed or quarantined) else ""
        log(f"  GOES: latest {Path(keys[-1]).stem} already saved{suffix}")
    return saved


def live_asos(now):
    body = fetch_asos(now - timedelta(minutes=30), now + timedelta(minutes=5))
    body, n = enrich_asos(body)
    day_dir = DATA / "live" / f"{now:%Y/%m/%d}"
    snap = day_dir / f"surface_asos_{now:%H%M}.csv"
    atomic_write_text(snap, body)

    # deduped daily CSV (merge rows keyed by station+valid)
    daily = day_dir / "surface_asos_daily.csv"
    merged = {}
    header = None
    for src in (daily, snap):
        if not src.exists():
            continue
        rows = list(csv.reader(io.StringIO(src.read_text())))
        if not rows:
            continue
        header = rows[0]
        for r in rows[1:]:
            if len(r) >= 2:
                merged[(r[0], r[1])] = r
    if header:
        out = io.StringIO()
        w = csv.writer(out, lineterminator="\n")
        w.writerow(header)
        for key in sorted(merged, key=lambda k: (k[1], k[0])):
            w.writerow(merged[key])
        atomic_write_text(daily, out.getvalue())
    _last_cycle_details["asos"] = {"rows": n, "daily_rows": len(merged)}
    log(f"  ASOS saved {snap.relative_to(DATA)} rows={n}; daily rows={len(merged)}")
    return n


def live_librewxr(now):
    if not LIBREWXR:
        _last_cycle_details["librewxr"] = {"enabled": False}
        return 0
    snap, ok = librewxr_snapshot()
    out = DATA / "live" / f"{now:%Y/%m/%d}" / "librewxr" / f"{now:%Y%m%d_%H%M}.json"
    atomic_write_text(out, json.dumps(snap, indent=1))
    counts = {}
    for name, e in snap["endpoints"].items():
        d = e.get("data")
        counts[name] = len(d["features"]) if isinstance(d, dict) and "features" in d else ("ok" if "data" in e else "ERR")
    _last_cycle_details["librewxr"] = {"enabled": True, "ok_endpoints": ok, "total_endpoints": 4}
    log(f"  LibreWXR saved {out.relative_to(DATA)} ok={ok}/4 {counts}")
    if ok == 0:
        raise RuntimeError("LibreWXR failed all 4 endpoints")
    return ok


# ---------------------------------------------------------------- local Ambient Weather station (MQTT)
MQTT_TLS = (
    os.environ.get("MQTT_TLS", os.environ.get("WEATHER_ML_MQTT_TLS", "0")).strip().lower()
    in ("1", "true", "yes")
)
MQTT_CA_FILE = (os.environ.get("MQTT_CA_FILE") or os.environ.get("WEATHER_ML_MQTT_CA_FILE") or "").strip() or None
MQTT_CERT_FILE = (os.environ.get("MQTT_CERT_FILE") or os.environ.get("WEATHER_ML_MQTT_CERT_FILE") or "").strip() or None
MQTT_KEY_FILE = (os.environ.get("MQTT_KEY_FILE") or os.environ.get("WEATHER_ML_MQTT_KEY_FILE") or "").strip() or None
MQTT_HOST = os.environ.get("MQTT_HOST", "")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "8883" if MQTT_TLS else "1883"))
MQTT_USERNAME = os.environ.get("MQTT_USERNAME") or None
MQTT_PASSWORD = _secret_env("MQTT_PASSWORD") or None
# ambientWeather2mqtt publishes HA-discovery per-sensor states, not one JSON blob
MQTT_STATION_ID = os.environ.get("MQTT_STATION_ID", "").strip()  # station ID used in the HA discovery topics
MQTT_TOPIC = os.environ.get("MQTT_TOPIC", "").strip() or (
    f"homeassistant/sensor/{MQTT_STATION_ID}/+/state" if MQTT_STATION_ID else "")
MQTT_FLUSH_DELAY = float(os.environ.get("MQTT_FLUSH_DELAY", "8"))
MQTT_FIELD_MAX_AGE_SEC = max(60.0, float(os.environ.get("MQTT_FIELD_MAX_AGE_SEC", "1800")))
MQTT_MAX_PAYLOAD_BYTES = max(64, int(os.environ.get("MQTT_MAX_PAYLOAD_BYTES", "512")))
MQTT_MAX_FIELDS = max(16, int(os.environ.get("MQTT_MAX_FIELDS", "128")))

_MQTT_SENSOR_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_MQTT_RESERVED_KEYS = frozenset({"received_utc", "eventDate", "station_id"})

_station_lock = __import__("threading").Lock()
_station = {"event": None, "fields": {}, "field_ts": {}, "timer": None, "written": set()}


def _coerce(v):
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in v else f
    except (TypeError, ValueError):
        return v


def _sanitize_log_val(val, max_len: int = 48) -> str:
    if val is None:
        return "None"
    cleaned = "".join(ch if ord(ch) >= 32 else " " for ch in str(val)).strip()
    return cleaned[:max_len]


def _parse_valid_event_date(raw: str) -> datetime | None:
    if not raw or len(raw) > 64 or any(ord(ch) < 32 for ch in raw):
        return None
    try:
        dt_val = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt_val.replace(tzinfo=timezone.utc) if dt_val.tzinfo is None else dt_val.astimezone(timezone.utc)


def _configure_mqtt_client_security(client) -> None:
    if MQTT_USERNAME:
        client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)
    if MQTT_TLS and hasattr(client, "tls_set"):
        client.tls_set(ca_certs=MQTT_CA_FILE, certfile=MQTT_CERT_FILE, keyfile=MQTT_KEY_FILE)


def _prune_stale_station_fields_unlocked(now_mono: float, max_age_sec: float | None = None) -> list[str]:
    """Evict MQTT sensor fields whose last update is older than `max_age_sec` (caller holds `_station_lock`)."""
    limit = MQTT_FIELD_MAX_AGE_SEC if max_age_sec is None else float(max_age_sec)
    field_ts = _station.setdefault("field_ts", {})
    stale = [
        k
        for k in list(_station["fields"])
        if k != "eventDate" and (now_mono - float(field_ts.get(k, now_mono))) > limit
    ]
    for k in stale:
        _station["fields"].pop(k, None)
        field_ts.pop(k, None)
    return stale


def _station_flush(event, *, now_mono: float | None = None):
    ref_mono = time.monotonic() if now_mono is None else float(now_mono)
    with _station_lock:
        if event in _station["written"] or _station["event"] != event:
            return
        _prune_stale_station_fields_unlocked(ref_mono)
        fields = dict(_station["fields"])
        _station["written"].add(event)
        if len(_station["written"]) > 500:
            _station["written"] = set(sorted(_station["written"])[-100:])
    now = utcnow()
    parsed_day = _parse_valid_event_date(str(event))
    day = parsed_day if parsed_day is not None else now
    safe_fields = {
        k: v
        for k, v in fields.items()
        if k not in _MQTT_RESERVED_KEYS and _MQTT_SENSOR_RE.fullmatch(str(k))
    }
    rec = {
        **safe_fields,
        "received_utc": now.isoformat(),
        "eventDate": event,
        "station_id": MQTT_STATION_ID,
    }
    path = DATA / "live" / f"{day:%Y/%m/%d}" / "local_station.jsonl"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        log(
            f"  station logged {path.relative_to(DATA)} eventDate={_sanitize_log_val(event)} "
            f"temp={_sanitize_log_val(safe_fields.get('temperatureOutdoor'))} "
            f"dew={_sanitize_log_val(safe_fields.get('dewpoint'))} "
            f"rh={_sanitize_log_val(safe_fields.get('humidityOutdoor'))} "
            f"baro={_sanitize_log_val(safe_fields.get('barometricPressureRelative'))}"
        )
    except Exception as e:
        log(f"  station write ERROR: {type(e).__name__}: {e}")


def _station_on_message(client, userdata, msg, *, recv_mono: float | None = None):
    import threading
    parts = msg.topic.split("/")
    if len(parts) < 5 or parts[-1] != "state":
        return
    sensor = parts[-2]
    if not _MQTT_SENSOR_RE.fullmatch(sensor):
        return
    if sensor in _MQTT_RESERVED_KEYS and sensor != "eventDate":
        return
    raw_payload = msg.payload if isinstance(msg.payload, (bytes, bytearray)) else str(msg.payload).encode("utf-8", "replace")
    if len(raw_payload) > MQTT_MAX_PAYLOAD_BYTES:
        return
    raw_str = raw_payload.decode("utf-8", "replace").strip()
    if any(ord(ch) < 32 for ch in raw_str):
        return
    value = raw_str
    if sensor == "eventDate" and _parse_valid_event_date(value) is None:
        return
    ts_mono = time.monotonic() if recv_mono is None else float(recv_mono)
    flush_now = None
    with _station_lock:
        if sensor != "eventDate" and sensor not in _station["fields"] and len(_station["fields"]) >= MQTT_MAX_FIELDS:
            _prune_stale_station_fields_unlocked(ts_mono)
            if len(_station["fields"]) >= MQTT_MAX_FIELDS:
                return
        if sensor == "eventDate":
            prev = _station["event"]
            if prev and prev != value and prev not in _station["written"]:
                flush_now = prev  # new reading began before the old one's timer fired
            if value != prev:
                _station["event"] = value
                if _station["timer"]:
                    _station["timer"].cancel()
                t = threading.Timer(MQTT_FLUSH_DELAY, _station_flush, args=(value,))
                t.daemon = True
                _station["timer"] = t
                t.start()
        # keep latest value + arrival timestamp per sensor so offline sensors expire cleanly
        _station["fields"][sensor] = _coerce(value)
        _station.setdefault("field_ts", {})[sensor] = ts_mono
    if flush_now:
        _station_flush(flush_now, now_mono=ts_mono)


def _create_mqtt_client(mqtt_mod, client_id: str):
    """Instantiate paho-mqtt Client preferring CallbackAPIVersion.VERSION2 (falling back cleanly if older)."""
    cb_enum = getattr(mqtt_mod, "CallbackAPIVersion", None)
    if cb_enum is not None and hasattr(cb_enum, "VERSION2"):
        return mqtt_mod.Client(cb_enum.VERSION2, client_id=client_id), 2
    if cb_enum is not None and hasattr(cb_enum, "VERSION1"):
        return mqtt_mod.Client(cb_enum.VERSION1, client_id=client_id), 1
    return mqtt_mod.Client(client_id=client_id), 1


def _station_thread():
    import paho.mqtt.client as mqtt
    while True:
        try:
            client, _api_ver = _create_mqtt_client(mqtt, "weather-ml-collector")
            _configure_mqtt_client_security(client)

            def on_connect(c, u, flags, reason_code, *a):
                ok = (reason_code == 0) if isinstance(reason_code, int) else (not bool(getattr(reason_code, "is_failure", False)))
                if ok:
                    c.subscribe(MQTT_TOPIC, qos=0)
                    log(f"  station MQTT connected to {MQTT_HOST}:{MQTT_PORT}, subscribed {MQTT_TOPIC}")
                else:
                    log(f"  station MQTT connect refused rc={reason_code}")

            def on_disconnect(c, u, *a):
                log("  station MQTT disconnected; paho will reconnect")

            client.on_connect = on_connect
            client.on_disconnect = on_disconnect
            client.on_message = _station_on_message
            client.reconnect_delay_set(min_delay=2, max_delay=120)
            client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
            client.loop_forever(retry_first_connection=True)
        except Exception as e:
            log(f"  station MQTT ERROR: {type(e).__name__}: {e}; retrying in 30s")
            time.sleep(30)


def start_station_logger():
    import threading
    if not MQTT_HOST:
        log("  station MQTT disabled (MQTT_HOST not set)")
        return
    if not MQTT_TOPIC:
        log("  station MQTT disabled (set MQTT_TOPIC or MQTT_STATION_ID)")
        return
    t = threading.Thread(target=_station_thread, name="station-mqtt", daemon=True)
    t.start()


# ---------------------------------------------------------------- MRMS radar labels (+ NEXRAD Level II for pre-MRMS events)

MRMS_BUCKET = "noaa-mrms-pds"
MRMS_PRODUCTS = {
    # key in npz: (S3 product dir, dtype)
    "reflectivity": "MergedReflectivityQCComposite_00.50",
    "precip_rate": "PrecipRate_00.00",
    "precip_flag": "PrecipFlag_00.00",
    "mesh": "MESH_00.50",
}
MRMS_START = datetime(2020, 10, 14, tzinfo=timezone.utc)  # noaa-mrms-pds archive begins here
MRMS_TOLERANCE = timedelta(minutes=3)
MRMS_COHERENT_TOLERANCE = timedelta(seconds=60)
NEXRAD_BUCKET = os.environ.get("NEXRAD_BUCKET", "unidata-nexrad-level2")  # noaa-nexrad-level2 returns 403 anonymously
NEXRAD_SITE = os.environ.get("WEATHER_ML_NEXRAD_SITE", "").strip().upper()  # nearest NEXRAD, e.g. KXXX

_mrms_listing_cache = {}


def mrms_list_day(product, day, refresh=False):
    """Return sorted [(timestamp, key)] for one product/day (cached).

    The in-process cache avoids repeat S3 LIST calls within a cycle. Any real
    LIST refreshes the s3fs directory cache so newly published objects appear
    after `_mrms_listing_cache` is dropped at the start of a live cycle.
    """
    ck = (product, day.strftime("%Y%m%d"))
    if not refresh and ck in _mrms_listing_cache:
        return _mrms_listing_cache[ck]
    prefix = f"{MRMS_BUCKET}/CONUS/{product}/{day:%Y%m%d}/"
    try:
        # s3fs keeps its own dircache; refresh=False would hide files published
        # after the first listing of this prefix in the process lifetime.
        keys = fs().ls(prefix, refresh=True)
    except FileNotFoundError:
        keys = []
    out = []
    for k in keys:
        m = re.search(r"_(\d{8})-(\d{6})\.grib2\.gz$", k)
        if m:
            out.append((datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc), k))
    out.sort()
    if len(_mrms_listing_cache) > 64:
        _mrms_listing_cache.clear()
    _mrms_listing_cache[ck] = out
    return out


def mrms_nearest(product, slot, refresh=False, *, anchor_utc=None, anchor_tolerance=MRMS_COHERENT_TOLERANCE):
    """Select the MRMS GRIB2 object nearest to `slot` (or nearest to `anchor_utc` within <=60s when given)."""
    cands = []
    for day in {slot.date(), (slot - MRMS_TOLERANCE).date(), (slot + MRMS_TOLERANCE).date()}:
        cands += mrms_list_day(product, datetime(day.year, day.month, day.day, tzinfo=timezone.utc), refresh=refresh)
    in_window = [(t, k) for t, k in cands if abs(t - slot) <= MRMS_TOLERANCE]
    if not in_window:
        return (None, None)
    if anchor_utc is not None:
        best_coh = None
        for t, k in in_window:
            da = abs(t - anchor_utc)
            if da <= anchor_tolerance and (best_coh is None or (da, abs(t - slot)) < (best_coh[0], best_coh[1])):
                best_coh = (da, abs(t - slot), t, k)
        if best_coh is not None:
            return (best_coh[2], best_coh[3])
    best = min(in_window, key=lambda tk: abs(tk[0] - slot))
    return best


def _parse_used_product_utc(entry_val: str | None) -> datetime | None:
    if not entry_val or "@" not in str(entry_val):
        return None
    stamp = str(entry_val).rsplit("@", 1)[-1].strip()
    try:
        return datetime.strptime(stamp, "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _call_mrms_nearest(product, slot, refresh=False, anchor_utc=None):
    if anchor_utc is not None:
        try:
            return mrms_nearest(product, slot, refresh=refresh, anchor_utc=anchor_utc)
        except TypeError:
            pass
    return mrms_nearest(product, slot, refresh=refresh)


def read_mrms_crop(key):
    """Download .grib2.gz, decompress to a /tmp file, crop to the regional box, delete temp file."""
    import xarray as xr

    raw = gzip.decompress(fs().cat(key))
    fd, tmp = tempfile.mkstemp(suffix=".grib2", dir="/tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        del raw
        ds = xr.open_dataset(tmp, engine="cfgrib", backend_kwargs={"indexpath": ""})
        try:
            var = list(ds.data_vars)[0]
            lat = ds["latitude"].values
            lon = ds["longitude"].values
            lon_w = np.where(lon > 180, lon - 360, lon)  # MRMS longitudes are 0..360
            li = np.where((lat >= LAT_MIN) & (lat <= LAT_MAX))[0]
            lj = np.where((lon_w >= LON_MIN) & (lon_w <= LON_MAX))[0]
            sub = ds[var].values[li.min():li.max() + 1, lj.min():lj.max() + 1].astype(np.float32)
            return sub, lat[li.min():li.max() + 1].astype(np.float32), lon_w[lj.min():lj.max() + 1].astype(np.float32)
        finally:
            ds.close()
    finally:
        try:
            os.remove(tmp)
        except FileNotFoundError:
            pass


def mrms_slot_missing(path: Path) -> set[str] | None:
    """Return set of missing MRMS product names in an existing .npz, or None if absent/unreadable."""
    if not path.exists():
        return None
    try:
        if path.stat().st_size == 0:
            return None
        with np.load(path) as z:
            files = set(z.files)
            if "reflectivity" not in files:
                return None
            miss = {str(x) for x in z["missing"]} if "missing" in files else set()
            for prod in MRMS_PRODUCTS:
                if prod not in files:
                    miss.add(prod)
            return miss
    except Exception:
        return None


def _mrms_slot_has_valid_reflectivity(path: Path) -> bool:
    try:
        with np.load(path) as z:
            if "reflectivity" not in z.files:
                return False
            return bool(np.isfinite(z["reflectivity"]).any())
    except Exception:
        return False


def mrms_slot_needs_refetch(
    path: Path,
    *,
    slot: datetime | None = None,
    now: datetime | None = None,
    aux_retry_minutes: int | None = None,
) -> bool:
    """True when an MRMS slot file is absent, corrupt, missing primary `reflectivity`, or within the aux retry window."""
    miss = mrms_slot_missing(path)
    if miss is None:
        return True
    if not miss:
        return False
    if "reflectivity" in miss or not _mrms_slot_has_valid_reflectivity(path):
        return True
    if slot is not None and now is not None:
        limit_min = MRMS_AUX_RETRY_MINUTES if aux_retry_minutes is None else max(0, int(aux_retry_minutes))
        if (now - slot).total_seconds() >= float(limit_min) * 60.0:
            return False
    return True


def mrms_slot_save(slot, out_file, refresh=False):
    """Save or repair one 10-minute MRMS slot (4 products) cropped to the regional box.

    Selects `reflectivity` first and anchors auxiliary products (`precip_rate`, `precip_flag`, `mesh`)
    to the reflectivity scan timestamp (`<= 60s`) before falling back to `MRMS_TOLERANCE` around `slot`.
    When out_file already exists with a non-empty `missing` product list, existing valid
    product arrays are preserved and only the previously missing products are re-queried.
    Returns dict of stats or None if nothing is available.
    """
    prev_missing = mrms_slot_missing(out_file)
    prev_arrays, prev_lat, prev_lon, prev_used = {}, None, None, {}
    if prev_missing is not None and len(prev_missing) > 0:
        try:
            with np.load(out_file) as z:
                prev_lat = z["lat"].astype(np.float32) if "lat" in z.files else None
                prev_lon = z["lon"].astype(np.float32) if "lon" in z.files else None
                if "products" in z.files:
                    for item in z["products"]:
                        s_item = str(item)
                        if "=" in s_item:
                            pk, pv = s_item.split("=", 1)
                            prev_used[pk] = pv
                for prod in MRMS_PRODUCTS:
                    if prod not in prev_missing and prod in z.files:
                        prev_arrays[prod] = z[prod].copy()
        except Exception:
            prev_missing = None
            prev_arrays, prev_lat, prev_lon, prev_used = {}, None, None, {}

    arrays, lat, lon, used, missing = {}, prev_lat, prev_lon, {}, []
    anchor_utc: datetime | None = None
    if prev_missing is not None and "reflectivity" not in prev_missing:
        anchor_utc = _parse_used_product_utc(prev_used.get("reflectivity"))
    product_times: dict[str, datetime] = {}
    if anchor_utc is not None:
        product_times["reflectivity"] = anchor_utc

    for name, product in MRMS_PRODUCTS.items():
        if prev_missing is not None and name not in prev_missing and name in prev_arrays and lat is not None:
            arrays[name] = prev_arrays[name]
            used[name] = prev_used.get(name, product)
            pt = _parse_used_product_utc(used[name])
            if pt is not None:
                product_times[name] = pt
            continue
        t, key = _call_mrms_nearest(
            product,
            slot,
            refresh=refresh,
            anchor_utc=(anchor_utc if name != "reflectivity" else None),
        )
        if key is None:
            missing.append(name)
            continue
        try:
            sub, la, lo = read_mrms_crop(key)
        except Exception as e:
            log(f"  MRMS read ERROR {key}: {type(e).__name__}: {e}")
            missing.append(name)
            continue
        if lat is None:
            lat, lon = la, lo
        elif (len(la), len(lo)) != (len(lat), len(lon)):
            # Shape mismatch against existing partial slot: discard cached partial arrays
            lat, lon = la, lo
            arrays = {k: v for k, v in arrays.items() if v.shape == (len(lat), len(lon))}
        if name == "precip_flag":
            a = np.rint(sub)
            a[~np.isfinite(a)] = -3
            arrays[name] = a.astype(np.int8)
        else:
            sub[sub <= -99] = np.nan  # -99 = missing, -999 = no coverage
            if name != "reflectivity":
                sub[sub == -3] = np.nan  # MRMS precip/MESH missing flag
            arrays[name] = sub.astype(np.float16)
        used[name] = f"{product}@{t:%Y%m%d-%H%M%S}"
        product_times[name] = t
        if name == "reflectivity":
            anchor_utc = t
    if lat is None:
        return None
    shape = (len(lat), len(lon))
    if prev_missing is not None and set(missing) >= prev_missing:
        return {"shape": shape, "missing": missing, "updated": False}
    for name in MRMS_PRODUCTS:
        if name not in arrays:
            if name == "precip_flag":
                arrays[name] = np.full(shape, -3, dtype=np.int8)
            else:
                arrays[name] = np.full(shape, np.nan, dtype=np.float16)
    max_skew_s = 0.0
    if len(product_times) >= 2:
        t_vals = list(product_times.values())
        max_skew_s = float((max(t_vals) - min(t_vals)).total_seconds())
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{out_file.name}.tmp.", dir=str(out_file.parent))
    tmp = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(
                fh,
                schema_version=np.int32(2),
                reflectivity=arrays["reflectivity"],
                precip_rate=arrays["precip_rate"],
                precip_flag=arrays["precip_flag"],
                mesh=arrays["mesh"],
                lat=lat,
                lon=lon,
                time_utc=np.array(slot.strftime("%Y-%m-%dT%H:%M:%SZ")),
                anchor_time_utc=np.array(anchor_utc.strftime("%Y-%m-%dT%H:%M:%SZ") if anchor_utc else ""),
                max_product_skew_s=np.float32(max_skew_s),
                products=np.array([f"{k}={v}" for k, v in used.items()]),
                missing=np.array(missing),
                missing_values=np.array(
                    "reflectivity/precip_rate/mesh: NaN = missing or no coverage (source -99/-999, and -3 for precip_rate/mesh); "
                    "precip_flag: int8, -3 = missing/unavailable"
                ),
            )
            fh.flush()
            os.fsync(fh.fileno())
        hrit_ingest._chmod_shared_data_file(tmp)
        _os_replace_retry(tmp, out_file)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return {"shape": shape, "missing": missing, "updated": True, "max_product_skew_s": max_skew_s}


def ten_minute_slots(start, end):
    t = start.replace(second=0, microsecond=0)
    t -= timedelta(minutes=t.minute % 10)
    if t < start:
        t += timedelta(minutes=10)
    while t < end:
        yield t
        t += timedelta(minutes=10)


def mrms_watermark_path() -> Path:
    return DATA / "live" / "_mrms_watermark.json"


def _load_mrms_watermark() -> dict:
    wp = mrms_watermark_path()
    if not wp.is_file():
        return {}
    try:
        doc = json.loads(wp.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except Exception:
        return {}


def _save_mrms_watermark(doc: dict) -> None:
    try:
        atomic_write_text(mrms_watermark_path(), json.dumps(doc, indent=2))
    except Exception as exc:
        log(f"  MRMS watermark write ERROR: {type(exc).__name__}: {exc}")


def _invalidate_mrms_listing_days(day_stamps: set[str]) -> None:
    for ck in list(_mrms_listing_cache):
        if len(ck) >= 2 and ck[1] in day_stamps:
            _mrms_listing_cache.pop(ck, None)


def _mrms_slot_path(slot: datetime) -> Path:
    return DATA / "live" / f"{slot:%Y/%m/%d}" / "mrms" / f"{slot:%Y%m%d_%H%M}.npz"


def live_mrms(now):
    # Latest completed 10-min slot FIRST, plus persistent watermark catch-up (up to MRMS_MAX_CATCHUP_HOURS)
    # and an automatic once-per-UTC-day 24h gap scan. Invalidate _mrms_listing_cache once per cycle so
    # each needed product/day is listed at most once; mrms_list_day refreshes the s3fs directory cache
    # on that LIST so newly published slots appear.
    latest = now.replace(second=0, microsecond=0)
    latest -= timedelta(minutes=latest.minute % 10)
    if now - latest < timedelta(minutes=3):
        latest -= timedelta(minutes=10)  # give MRMS time to land on S3

    wm_doc = _load_mrms_watermark()
    wm_slot = hrit_ingest.parse_utc_z(wm_doc.get("last_complete_slot_utc"))
    today_str = f"{now:%Y-%m-%d}"
    daily_gap_scan = bool(wm_doc) and wm_doc.get("last_daily_gap_scan_day") != today_str

    floor_cap = latest - timedelta(hours=MRMS_MAX_CATCHUP_HOURS)
    start_slot = latest - timedelta(hours=3)
    if wm_slot is not None:
        wm_next = wm_slot.replace(second=0, microsecond=0)
        wm_next -= timedelta(minutes=wm_next.minute % 10)
        start_slot = min(start_slot, max(floor_cap, wm_next))
    if daily_gap_scan:
        start_slot = min(start_slot, floor_cap)

    slots = []
    s = start_slot
    while s <= latest:
        slots.append(s)
        s += timedelta(minutes=10)

    touched_days = {
        d.strftime("%Y%m%d")
        for sl in slots
        for d in (sl.date(), (sl - MRMS_TOLERANCE).date(), (sl + MRMS_TOLERANCE).date())
    } if slots else set()
    _invalidate_mrms_listing_days(touched_days)

    latest_out = _mrms_slot_path(latest)
    saved = repaired = already = failed = aged_out_aux = 0
    latest_failed = False
    last_err = None
    for slot in reversed(slots):
        out = _mrms_slot_path(slot)
        if not mrms_slot_needs_refetch(out, slot=slot, now=now):
            if mrms_slot_needs_refetch(out):
                aged_out_aux += 1
            already += 1
            continue
        was_partial = out.exists()
        try:
            res = mrms_slot_save(slot, out, refresh=False)
            if res and res.get("updated", True):
                saved += 1
                if was_partial:
                    repaired += 1
                verb = "repaired" if was_partial else "saved"
                log(f"  MRMS {verb} {out.relative_to(DATA)} {res['shape']}"
                    + (f" missing={res['missing']}" if res["missing"] else ""))
        except Exception as e:
            failed += 1
            if slot == latest:
                latest_failed = True
            last_err = f"{slot:%Y%m%d_%H%M}: {type(e).__name__}: {e}"
            log(f"  MRMS ERROR {slot:%Y%m%d_%H%M}: {type(e).__name__}: {e}")

    # Count incomplete window slots, and advance the contiguous watermark only
    # up to the first still-incomplete slot (slots older than MRMS_AUX_RETRY_MINUTES
    # whose primary reflectivity is valid age out missing auxiliary GRIBs cleanly).
    new_wm_slot = wm_slot
    missing_slots = 0
    stale_slots = 0
    watermark_open = True
    for slot in slots:
        out_s = _mrms_slot_path(slot)
        if mrms_slot_needs_refetch(out_s, slot=slot, now=now):
            missing_slots += 1
            if slot < latest:
                stale_slots += 1
            watermark_open = False
        elif watermark_open and (new_wm_slot is None or slot > new_wm_slot):
            new_wm_slot = slot
    if new_wm_slot is not None or daily_gap_scan:
        _save_mrms_watermark({
            "updated_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "last_complete_slot_utc": (
                new_wm_slot.strftime("%Y-%m-%dT%H:%M:%SZ")
                if new_wm_slot is not None
                else wm_doc.get("last_complete_slot_utc")
            ),
            "last_daily_gap_scan_day": today_str,
        })

    latest_missing = mrms_slot_needs_refetch(latest_out, slot=latest, now=now)
    _last_cycle_details["mrms"] = {
        "saved": saved,
        "repaired": repaired,
        "already_complete": already,
        "aged_out_aux_only_slots": aged_out_aux,
        "failed_slots": failed,
        "missing_slots": missing_slots,
        "stale_slots": stale_slots,
        "latest_failed": latest_failed,
        "latest_missing": latest_missing,
        "last_slot_error": last_err,
        "window_slots": len(slots),
        "daily_gap_scan": daily_gap_scan,
        "latest_slot_utc": latest.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_complete_slot_utc": (
            new_wm_slot.strftime("%Y-%m-%dT%H:%M:%SZ") if new_wm_slot is not None else None
        ),
    }
    if failed > 0 and (latest_failed or latest_missing):
        raise RuntimeError(f"MRMS failed with newest slot {latest:%Y%m%d_%H%M} incomplete ({last_err})")
    if missing_slots:
        log(
            f"  MRMS: {missing_slots}/{len(slots)} window slots missing or incomplete"
            f" ({stale_slots} stale, latest_missing={latest_missing})"
        )
    elif saved == 0:
        log("  MRMS: all recent slots already complete")
    return saved


# ---- NEXRAD Level II raw volumes (pre-MRMS events)
def nexrad_list_day(day):
    prefix = f"{NEXRAD_BUCKET}/{day:%Y/%m/%d}/{NEXRAD_SITE}/"
    try:
        keys = fs().ls(prefix)
    except FileNotFoundError:
        return []
    out = []
    for k in keys:
        name = k.rsplit("/", 1)[-1]
        if name.endswith("_MDM") or "_MDM" in name:
            continue
        m = re.match(re.escape(NEXRAD_SITE) + r"(\d{8})_(\d{6})", name)
        if m:
            out.append((datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc), k))
    out.sort()
    return out


def nexrad_backfill_event(ev):
    validate_event_entry(ev)
    name = str(ev["name"]).strip()
    start = datetime.fromisoformat(str(ev["start"]).replace("Z", "+00:00")).astimezone(timezone.utc)
    end = start + timedelta(hours=int(ev["hours"]))
    out_dir = DATA / "historical" / name / "nexrad"
    out_dir.mkdir(parents=True, exist_ok=True)
    scans = []
    d = (start - timedelta(hours=1)).replace(hour=0, minute=0, second=0)
    while d <= end + timedelta(hours=1):
        scans += nexrad_list_day(d)
        d += timedelta(days=1)
    scans.sort()
    slots = list(ten_minute_slots(start, end))
    chosen = {}
    for s in slots:
        best = min(scans, key=lambda x: abs(x[0] - s)) if scans else None
        if best and abs(best[0] - s) <= timedelta(minutes=6):
            chosen[best[1]] = best[0]
    saved = skipped = failed = 0
    for k in sorted(chosen):
        bname = Path(k.rsplit("/", 1)[-1]).name
        if not bname or bname in (".", ".."):
            continue
        out = out_dir / bname
        if out.exists() and out.stat().st_size > 0:
            skipped += 1
            continue
        tmp = None
        try:
            data = fs().cat(k)
            fd, tmp_str = tempfile.mkstemp(prefix=f".{out.name}.tmp.", dir=str(out_dir))
            tmp = Path(tmp_str)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            hrit_ingest._chmod_shared_data_file(tmp)
            _os_replace_retry(tmp, out)
            saved += 1
        except Exception as e:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
            failed += 1
            log(f"  NEXRAD ERROR {k}: {type(e).__name__}: {e}")
    on_disk = len([p for p in out_dir.iterdir() if not p.name.startswith(".")])
    complete = failed == 0 and on_disk >= len(chosen) and len(chosen) > 0
    meta = {
        "event": ev, "source": f"s3://{NEXRAD_BUCKET}/{NEXRAD_SITE}", "format": "NEXRAD Level II raw volume scans (MDM files skipped)",
        "reason": "event predates the MRMS archive (starts 2020-10-14); raw NEXRAD Level II volumes kept for gridding with pyart/xradar",
        "slots": len(slots), "selected_scans": len(chosen), "saved_this_run": saved, "already_present": skipped,
        "failed": failed, "files_on_disk": on_disk, "status": "complete" if complete else "incomplete",
        "updated_utc": utcnow().isoformat(),
    }
    atomic_write_text(DATA / "historical" / name / "nexrad_metadata.json", json.dumps(meta, indent=2))
    log(f"  {name}: {NEXRAD_SITE} Level II {meta['status']} files_on_disk={on_disk}/{len(chosen)} (slots={len(slots)})")
    return complete


def mrms_backfill_event(ev):
    validate_event_entry(ev)
    name = str(ev["name"]).strip()
    start = datetime.fromisoformat(str(ev["start"]).replace("Z", "+00:00")).astimezone(timezone.utc)
    end = start + timedelta(hours=int(ev["hours"]))
    out_dir = DATA / "historical" / name / "mrms"
    out_dir.mkdir(parents=True, exist_ok=True)
    slots = list(ten_minute_slots(start, end))
    saved = skipped = unavailable = failed = 0
    partial = {}
    for s in slots:
        out = out_dir / f"{s:%Y%m%d_%H%M}.npz"
        if not mrms_slot_needs_refetch(out):
            skipped += 1
            continue
        try:
            res = mrms_slot_save(s, out)
        except Exception as e:
            failed += 1
            log(f"  MRMS ERROR {name} {s:%Y%m%d_%H%M}: {type(e).__name__}: {e}")
            continue
        if res is None:
            unavailable += 1
            continue
        if res.get("updated", True):
            saved += 1
        else:
            skipped += 1
        if res["missing"]:
            for m in res["missing"]:
                partial[m] = partial.get(m, 0) + 1
        if saved > 0 and res.get("updated", True) and saved % 36 == 1:
            log(f"  {name}: MRMS saved {out.name} {res['shape']} (saved {saved}, existing {skipped})")
    on_disk = len([p for p in out_dir.glob("*.npz") if not p.name.startswith(".")])
    complete = failed == 0 and "reflectivity" not in partial and on_disk + unavailable >= len(slots) and on_disk > 0
    meta = {
        "event": ev, "source": f"s3://{MRMS_BUCKET}/CONUS", "products": MRMS_PRODUCTS, "cadence": "10-minute",
        "bbox": {"lat_min": LAT_MIN, "lat_max": LAT_MAX, "lon_min": LON_MIN, "lon_max": LON_MAX},
        "slots": len(slots), "saved_this_run": saved, "already_present": skipped,
        "slots_with_no_mrms": unavailable, "failed": failed, "files_on_disk": on_disk,
        "slots_missing_product": partial, "status": "complete" if complete else "incomplete",
        "updated_utc": utcnow().isoformat(),
    }
    atomic_write_text(DATA / "historical" / name / "mrms_metadata.json", json.dumps(meta, indent=2))
    log(f"  {name}: MRMS {meta['status']} files_on_disk={on_disk}/{len(slots)} no_mrms={unavailable} partial={partial}")
    return complete


def run_mrms_backfill():
    log("weather-mrms-backfill starting")
    events = load_events_catalog()
    results = {}
    for ev in events:
        start = datetime.fromisoformat(ev["start"]).replace(tzinfo=timezone.utc)
        meta_name = "mrms_metadata.json" if start >= MRMS_START else "nexrad_metadata.json"
        mp = DATA / "historical" / ev["name"] / meta_name
        try:
            if mp.exists() and json.loads(mp.read_text()).get("status") == "complete":
                log(f"{ev['name']}: already complete, skipping")
                results[ev["name"]] = True
                continue
        except Exception:
            pass
        try:
            if start < MRMS_START:
                if not NEXRAD_SITE:
                    log(f"{ev['name']}: predates the MRMS archive and WEATHER_ML_NEXRAD_SITE is not set; skipping")
                    results[ev["name"]] = False
                    continue
                log(f"=== {ev['name']}: starts {ev['start']} before MRMS archive ({MRMS_START:%Y-%m-%d}); "
                    f"pulling raw {NEXRAD_SITE} NEXRAD Level II volumes from s3://{NEXRAD_BUCKET} instead ===")
                results[ev["name"]] = nexrad_backfill_event(ev)
            else:
                log(f"=== {ev['name']} ({ev.get('label')}) MRMS start={ev['start']} hours={ev['hours']} ===")
                results[ev["name"]] = mrms_backfill_event(ev)
        except Exception as e:
            log(f"{ev['name']} ERROR: {type(e).__name__}: {e}")
            traceback.print_exc()
            results[ev["name"]] = False
    summary = {"finished_utc": utcnow().isoformat(),
               "complete": [k for k, v in results.items() if v],
               "incomplete": [k for k, v in results.items() if not v]}
    atomic_write_text(DATA / "historical" / "mrms_backfill_summary.json", json.dumps(summary, indent=2))
    log(f"mrms-backfill finished: {len(summary['complete'])} complete, {len(summary['incomplete'])} incomplete")
    sys.exit(0 if not summary["incomplete"] else 2)


# ---------------------------------------------------------------- status, healthcheck & notifications
_mqtt_pub_lock = __import__("threading").Lock()
_mqtt_pub_state: dict = {"client": None, "key": None, "connected_evt": None}


def _reset_mqtt_publisher() -> None:
    """Stop and clear the cached persistent MQTT publisher client (used on config change or tests)."""
    with _mqtt_pub_lock:
        old = _mqtt_pub_state.get("client")
        _mqtt_pub_state["client"] = None
        _mqtt_pub_state["key"] = None
        _mqtt_pub_state["connected_evt"] = None
    if old is not None:
        try:
            old.loop_stop()
        except Exception:
            pass
        try:
            old.disconnect()
        except Exception:
            pass


def _ensure_mqtt_publisher(mqtt_mod=None):
    """Return `(client, connected_evt)` for a persistent background MQTT publisher, avoiding `publish.single` churn."""
    import threading

    if mqtt_mod is None:
        import paho.mqtt.client as mqtt_mod  # type: ignore[no-redef]
    cfg_key = (
        MQTT_HOST,
        int(MQTT_PORT),
        MQTT_USERNAME or "",
        MQTT_PASSWORD or "",
        bool(MQTT_TLS),
        MQTT_CA_FILE or "",
        MQTT_CERT_FILE or "",
    )
    with _mqtt_pub_lock:
        cur = _mqtt_pub_state.get("client")
        evt = _mqtt_pub_state.get("connected_evt")
        if cur is not None and _mqtt_pub_state.get("key") == cfg_key and evt is not None:
            return cur, evt
        old = cur
        _mqtt_pub_state["client"] = None
        _mqtt_pub_state["key"] = None
        _mqtt_pub_state["connected_evt"] = None
    if old is not None:
        try:
            old.loop_stop()
        except Exception:
            pass
        try:
            old.disconnect()
        except Exception:
            pass

    conn_evt = threading.Event()
    client, _ver = _create_mqtt_client(mqtt_mod, f"weather-ml-collector-notify-{os.getpid()}")
    _configure_mqtt_client_security(client)

    def _on_pub_connect(c, u, flags, reason_code, *a):
        ok = (reason_code == 0) if isinstance(reason_code, int) else (not bool(getattr(reason_code, "is_failure", False)))
        if ok:
            conn_evt.set()
        else:
            conn_evt.clear()

    def _on_pub_disconnect(c, u, *a):
        conn_evt.clear()

    client.on_connect = _on_pub_connect
    client.on_disconnect = _on_pub_disconnect
    if hasattr(client, "reconnect_delay_set"):
        client.reconnect_delay_set(min_delay=5, max_delay=300)
    client.connect_async(MQTT_HOST, int(MQTT_PORT), keepalive=60)
    client.loop_start()
    conn_evt.wait(timeout=2.0)
    with _mqtt_pub_lock:
        _mqtt_pub_state["client"] = client
        _mqtt_pub_state["key"] = cfg_key
        _mqtt_pub_state["connected_evt"] = conn_evt
    return client, conn_evt


def _publish_mqtt_message(topic: str, payload: dict, retain: bool = False, *, mqtt_mod=None) -> bool:
    norm_topic = _normalize_mqtt_topic(topic)
    if not MQTT_HOST or not norm_topic:
        return False
    try:
        client, conn_evt = _ensure_mqtt_publisher(mqtt_mod=mqtt_mod)
        is_conn = client.is_connected() if hasattr(client, "is_connected") else conn_evt.is_set()
        if not is_conn and not conn_evt.wait(timeout=0.5):
            return False
        if hasattr(client, "is_connected") and not client.is_connected():
            return False
        info = client.publish(norm_topic, payload=json.dumps(payload, default=str), qos=0, retain=retain)
        rc = getattr(info, "rc", 0)
        return int(rc) == 0
    except Exception:
        return False


_URL_CRED_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)([^/\s@]+@)")
_UNC_BACKSLASH_RE = re.compile(r"\\\\[A-Za-z0-9_.-]+\\[^\s\"']+")
_UNC_SLASH_RE = re.compile(r"(?<![A-Za-z0-9+.-]:)//[A-Za-z0-9_.-]+/[^\s\"']+")
_WIN_DRIVE_RE = re.compile(r"\b[A-Za-z]:\\[^\s\"']+")
_UNIX_USER_PATH_RE = re.compile(r"/(?:home|Users)/[^/\s\"']+(?:/[^\s\"']*)?")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_notify_http_token_warned: set[str] = set()


def redact_alert_text(text: str) -> str:
    """Scrub URL userinfo, UNC shares, and local user/data-root paths from outbound webhook messages."""
    s = str(text or "")
    s = _URL_CRED_RE.sub(r"\1<redacted>@", s)
    s = _UNC_BACKSLASH_RE.sub("<unc-path>", s)
    s = _UNC_SLASH_RE.sub("<unc-path>", s)
    s = _WIN_DRIVE_RE.sub("<local-path>", s)
    s = _UNIX_USER_PATH_RE.sub("<user-path>", s)
    data_str = str(DATA)
    if data_str and data_str != "/" and data_str in s:
        s = s.replace(data_str, "<data-root>")
    return s


def _redact_alert_details(obj):
    if isinstance(obj, str):
        return redact_alert_text(obj)
    if isinstance(obj, dict):
        return {str(k): _redact_alert_details(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_redact_alert_details(v) for v in obj]
    return obj


class _SafeNotifyRedirectHandler(HTTPRedirectHandler):
    """Allow only http/https redirects, block https->http downgrades, and strip Authorization across origins."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old_parts = urlsplit(req.full_url)
        new_parts = urlsplit(newurl)
        new_scheme = (new_parts.scheme or "").lower()
        old_scheme = (old_parts.scheme or "").lower()
        if new_scheme not in ("http", "https"):
            raise URLError(f"refusing redirect to disallowed scheme {new_scheme!r}")
        if old_scheme == "https" and new_scheme != "https":
            raise URLError("refusing https->http redirect downgrade")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        if (old_scheme, (old_parts.netloc or "").lower()) != (new_scheme, (new_parts.netloc or "").lower()):
            for hdr_dict in (new_req.headers, new_req.unredirected_hdrs):
                for k in list(hdr_dict.keys()):
                    if k.lower() == "authorization":
                        hdr_dict.pop(k, None)
        return new_req


def _validate_notify_url(url: str, *, auth_configured: bool) -> tuple[bool, str]:
    parts = urlsplit(str(url or "").strip())
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    if scheme not in ("http", "https") or not host:
        return False, f"unsupported notification URL scheme {scheme!r} (only http/https allowed)"
    if scheme == "http" and auth_configured and host not in _LOOPBACK_HOSTS:
        if NOTIFY_REQUIRE_HTTPS:
            return False, "refusing bearer credentials over non-loopback http:// (WEATHER_ML_NOTIFY_REQUIRE_HTTPS enabled)"
        if host not in _notify_http_token_warned:
            _notify_http_token_warned.add(host)
            log(f"WARNING: sending WEATHER_ML_NOTIFY_TOKEN over unencrypted http://{host}; prefer https://")
    return True, "ok"


def send_collector_alert(title: str, message: str, severity: str = "error", details: dict | None = None) -> dict:
    """Best-effort failure/recovery alert via MQTT and/or HTTP webhook/ntfy (never raises)."""
    sent = {"mqtt": False, "http": False}
    ts_iso = utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "timestamp_utc": ts_iso,
        "component": "collector",
        "severity": severity,
        "title": title,
        "message": message,
        "details": details or {},
    }
    if ALERT_TOPIC and MQTT_HOST:
        sent["mqtt"] = _publish_mqtt_message(ALERT_TOPIC, payload, retain=False)
    if NOTIFY_URL:
        try:
            ok_url, reason_url = _validate_notify_url(NOTIFY_URL, auth_configured=bool(NOTIFY_TOKEN))
            if not ok_url:
                log(f"  WARNING: skipping HTTP alert ({reason_url})")
                return sent
            safe_title = redact_alert_text(title)
            safe_msg = redact_alert_text(message)
            http_payload = {
                "timestamp_utc": ts_iso,
                "component": "collector",
                "severity": severity,
                "title": safe_title,
                "message": safe_msg,
                "details": _redact_alert_details(details or {}),
            }
            use_json = NOTIFY_FORMAT == "json" or (
                NOTIFY_FORMAT == "auto"
                and any(tok in NOTIFY_URL.lower() for tok in ("webhook", "discord", "slack", "hooks.", "/json"))
            )
            headers = dict(UA)
            if NOTIFY_TOKEN:
                headers["Authorization"] = f"Bearer {NOTIFY_TOKEN}"
            if use_json:
                headers["Content-Type"] = "application/json; charset=utf-8"
                body = json.dumps(
                    {"text": f"[{severity.upper()}] {safe_title}: {safe_msg}", **http_payload},
                    default=str,
                ).encode("utf-8")
            else:
                headers["Title"] = safe_title[:120]
                headers["Priority"] = "high" if severity == "error" else "default"
                headers["Tags"] = "rotating_light" if severity == "error" else "white_check_mark"
                body = safe_msg.encode("utf-8")
            opener = build_opener(_SafeNotifyRedirectHandler())
            with opener.open(Request(NOTIFY_URL, data=body, headers=headers, method="POST"), timeout=8) as resp:
                sent["http"] = 200 <= resp.status < 300
        except Exception:
            sent["http"] = False
    return sent


def evaluate_collector_status(sources: dict) -> tuple[str, list[str]]:
    """Derive overall_status ('ok' | 'degraded' | 'failing') and human-readable reasons from source state."""
    core = ("goes", "mrms", "asos")
    failing_reasons = []
    degraded_reasons = []
    core_err_now = [s for s in core if int((sources.get(s) or {}).get("consecutive_errors", 0)) >= 1]
    if len(core_err_now) == len(core):
        failing_reasons.append("all core sources (goes, mrms, asos) failed")
    for s in ("goes", "mrms"):
        ce = int((sources.get(s) or {}).get("consecutive_errors", 0))
        if ce >= HEALTHCHECK_MAX_CONSECUTIVE_ERRORS:
            failing_reasons.append(f"{s} failed {ce} consecutive cycles")
        elif ce > 0:
            degraded_reasons.append(f"{s} error ({ce})")
    asos_ce = int((sources.get("asos") or {}).get("consecutive_errors", 0))
    if asos_ce >= HEALTHCHECK_MAX_CONSECUTIVE_ERRORS * 2:
        failing_reasons.append(f"asos failed {asos_ce} consecutive cycles")
    elif asos_ce > 0:
        degraded_reasons.append(f"asos error ({asos_ce})")
    lw_info = sources.get("librewxr") or {}
    if lw_info.get("status") != "disabled" and int(lw_info.get("consecutive_errors", 0)) > 0:
        degraded_reasons.append(f"librewxr error ({lw_info.get('consecutive_errors')})")
    goes_det = (sources.get("goes") or {}).get("details") or {}
    if int(goes_det.get("failed_keys", 0)) > 0 and int((sources.get("goes") or {}).get("consecutive_errors", 0)) == 0:
        degraded_reasons.append(f"goes partial key errors ({goes_det.get('failed_keys')})")
    mrms_info = sources.get("mrms") or {}
    mrms_det = mrms_info.get("details") or {}
    mrms_ce = int(mrms_info.get("consecutive_errors", 0))
    if int(mrms_det.get("failed_slots", 0)) > 0 and mrms_ce == 0:
        degraded_reasons.append(f"mrms partial slot errors ({mrms_det.get('failed_slots')})")
    missing_n = int(mrms_det.get("missing_slots", 0) or 0)
    stale_n = int(mrms_det.get("stale_slots", 0) or 0)
    if (missing_n > 0 or stale_n > 0 or bool(mrms_det.get("latest_missing"))) and mrms_ce == 0:
        degraded_reasons.append(
            f"mrms missing slots ({missing_n} missing, {stale_n} stale)"
        )
    if str(mrms_info.get("status") or "") == "degraded" and mrms_ce == 0 and missing_n == 0 and stale_n == 0:
        degraded_reasons.append("mrms degraded")
    if failing_reasons:
        return "failing", failing_reasons + degraded_reasons
    if degraded_reasons:
        return "degraded", degraded_reasons
    return "ok", []


def check_collector_health(status_path: Path | None = None, now: datetime | None = None) -> tuple[bool, str]:
    """Validate live/_status.json freshness and per-source error thresholds for Docker HEALTHCHECK."""
    sp = status_path or (DATA / "live" / "_status.json")
    ref_now = now or utcnow()
    if not sp.is_file():
        return False, f"unhealthy: status file missing ({sp})"
    try:
        doc = json.loads(sp.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"unhealthy: status file unreadable ({type(exc).__name__}: {exc})"
    upd_raw = doc.get("updated_utc")
    if not upd_raw:
        return False, "unhealthy: status file missing updated_utc"
    try:
        upd = datetime.fromisoformat(str(upd_raw).replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return False, f"unhealthy: invalid updated_utc ({upd_raw!r})"
    age_s = (ref_now - upd).total_seconds()
    if age_s > HEALTHCHECK_MAX_AGE_SEC:
        return False, f"unhealthy: collector status stale ({age_s:.0f}s > {HEALTHCHECK_MAX_AGE_SEC}s)"
    overall = str(doc.get("overall_status") or "")
    if overall == "starting":
        startup_budget = max(900, LIVE_INTERVAL * 2)
        if age_s <= startup_budget:
            return True, f"healthy: starting ({age_s:.0f}s)"
        return False, f"unhealthy: stuck in starting state ({age_s:.0f}s)"
    derived, reasons = evaluate_collector_status(doc.get("sources") or {})
    if overall == "failing" or derived == "failing":
        return False, "unhealthy: " + ("; ".join(reasons) or "source threshold exceeded")
    return True, f"healthy: {derived or overall or 'ok'}" + (f" ({'; '.join(reasons)})" if reasons else "")


def run_live():
    log("weather-live starting")
    start_station_logger()
    status_path = DATA / "live" / "_status.json"
    started_iso = utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    sources_state: dict[str, dict] = {}
    for sname in ("goes", "asos", "librewxr", "mrms"):
        disabled = sname == "librewxr" and not LIBREWXR
        sources_state[sname] = {
            "status": "disabled" if disabled else "pending",
            "last_attempt_utc": None,
            "last_success_utc": None,
            "consecutive_errors": 0,
            "error_count_total": 0,
            "last_error": None,
        }
    sources_state["station_mqtt"] = {
        "status": "enabled" if (MQTT_HOST and MQTT_TOPIC) else "disabled",
    }

    def write_status(cycle_num: int, force_overall: str | None = None, publish_hb: bool = False) -> dict:
        overall, reasons = evaluate_collector_status(sources_state)
        if force_overall is not None:
            overall = force_overall
        doc = {
            "started_utc": started_iso,
            "updated_utc": utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cycle_count": cycle_num,
            "interval_sec": LIVE_INTERVAL,
            "overall_status": overall,
            "reasons": reasons,
            "sources": sources_state,
        }
        try:
            atomic_write_text(status_path, json.dumps(doc, indent=2))
        except Exception as exc:
            log(f"  status write ERROR: {type(exc).__name__}: {exc}")
        if publish_hb and HEARTBEAT_TOPIC and MQTT_HOST:
            _publish_mqtt_message(HEARTBEAT_TOPIC, doc, retain=True)
        return doc

    write_status(0, force_overall="starting", publish_hb=True)
    alert_sent_at: dict[str, float] = {}
    cycle = 0
    while True:
        cycle += 1
        started = time.monotonic()
        now = utcnow()
        log("live cycle")
        _last_cycle_details.clear()
        for name, fn in (("goes", live_goes), ("asos", live_asos), ("librewxr", live_librewxr), ("mrms", live_mrms)):
            if name == "librewxr" and not LIBREWXR:
                continue
            st = sources_state[name]
            st["last_attempt_utc"] = utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
            try:
                fn(now)
                was_alerting = name in alert_sent_at
                st["status"] = "ok"
                st["last_success_utc"] = utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
                st["consecutive_errors"] = 0
                st["last_error"] = None
                if name in _last_cycle_details:
                    st["details"] = _last_cycle_details[name]
                if name == "mrms":
                    mrms_det = st.get("details") or {}
                    if int(mrms_det.get("missing_slots", 0) or 0) > 0 or bool(mrms_det.get("latest_missing")):
                        st["status"] = "degraded"
                if was_alerting:
                    alert_sent_at.pop(name, None)
                    send_collector_alert(
                        f"weather-ml collector {name} recovered",
                        f"Source '{name}' succeeded on cycle {cycle}.",
                        severity="info",
                        details={"source": name, "cycle": cycle},
                    )
            except Exception as e:
                err_msg = f"{type(e).__name__}: {e}"
                log(f"  {name} ERROR: {err_msg}")
                st["status"] = "error"
                st["consecutive_errors"] = int(st.get("consecutive_errors", 0)) + 1
                st["error_count_total"] = int(st.get("error_count_total", 0)) + 1
                st["last_error"] = err_msg
                if name in _last_cycle_details:
                    st["details"] = _last_cycle_details[name]
                ce = st["consecutive_errors"]
                now_m = time.monotonic()
                if ce >= HEALTHCHECK_MAX_CONSECUTIVE_ERRORS and (
                    name not in alert_sent_at or (now_m - alert_sent_at[name]) >= 3600.0
                ):
                    alert_sent_at[name] = now_m
                    send_collector_alert(
                        f"weather-ml collector {name} failing",
                        f"Source '{name}' failed {ce} consecutive cycles: {err_msg}",
                        severity="error",
                        details={"source": name, "consecutive_errors": ce, "last_error": err_msg},
                    )
            write_status(cycle, force_overall="starting" if cycle == 1 and any(
                sources_state[s]["status"] == "pending" for s in ("goes", "asos", "mrms")
            ) else None)
        write_status(cycle, publish_hb=True)
        sleep = next_clock_aligned_sleep_sec(
            utcnow(),
            interval_sec=LIVE_INTERVAL,
            offset_sec=LIVE_ALIGN_OFFSET_SEC,
        )
        time.sleep(sleep)


def next_clock_aligned_sleep_sec(
    now_utc: datetime,
    *,
    interval_sec: int = LIVE_INTERVAL,
    offset_sec: int = LIVE_ALIGN_OFFSET_SEC,
    min_sleep_sec: float = 5.0,
) -> float:
    """Compute sleep duration to the next wall-clock mark `(k * interval_sec + offset_sec)` in UTC."""
    iv = max(10.0, float(interval_sec))
    off = float(offset_sec) % iv
    epoch_s = now_utc.timestamp()
    rem = (epoch_s - off) % iv
    wait_s = iv - rem
    if wait_s < float(min_sleep_sec):
        wait_s += iv
    return round(wait_s, 3)


# ---------------------------------------------------------------- backfill
def backfill_event(ev):
    validate_event_entry(ev)
    name = str(ev["name"]).strip()
    sat = int(ev["sat"])
    start = datetime.fromisoformat(str(ev["start"]).replace("Z", "+00:00")).astimezone(timezone.utc)
    hours = int(ev["hours"])
    ev_dir = DATA / "historical" / name
    goes_dir = ev_dir / "goes"
    goes_dir.mkdir(parents=True, exist_ok=True)
    meta_path = ev_dir / "metadata.json"
    status = {"event": ev, "satellite_bucket": f"noaa-goes{sat}", "product": "ABI-L2-MCMIPC",
              "cadence": "10-minute", "bands": HRIT_BANDS,
              "bbox": {"lat_min": LAT_MIN, "lat_max": LAT_MAX, "lon_min": LON_MIN, "lon_max": LON_MAX}}

    if meta_path.exists():
        try:
            if json.loads(meta_path.read_text()).get("status") == "complete":
                log(f"{name}: already complete, skipping")
                return True
        except Exception:
            pass

    log(f"=== {name} ({ev.get('label')}) sat={sat} start={ev['start']} hours={hours} ===")

    # 1. surface
    surf = ev_dir / "surface_asos.csv"
    try:
        if nonempty(surf):
            log("  surface_asos.csv exists, skipping")
        else:
            body = fetch_asos(start - timedelta(hours=2), start + timedelta(hours=hours + 1))
            body, n = enrich_asos(body)
            atomic_write_text(surf, body)
            log(f"  saved surface_asos.csv rows={n}")
        status["surface_rows"] = max(sum(1 for _ in surf.open()) - 1, 0)
        status["surface_ok"] = status["surface_rows"] > 0
    except Exception as e:
        log(f"  surface ERROR: {type(e).__name__}: {e}")
        status["surface_ok"] = False
        status["surface_error"] = str(e)

    # 2. GOES
    expected = saved = skipped = failed = 0
    missing_hours, errors = [], []
    for h in range(hours):
        t = start + timedelta(hours=h)
        prefix, keys = list_hour(sat, t)
        if keys is None:
            missing_hours.append(prefix)
            log(f"  missing hour {prefix}")
            continue
        sel = [k for k in keys if is_ten_minute(k)]
        expected += len(sel)
        for k in sel:
            out = goes_dir / (Path(k).stem + ".npz")
            if nonempty(out):
                skipped += 1
                continue
            try:
                shape = crop_and_save(k, out)
                saved += 1
                if (saved % 12) == 1:
                    log(f"  saved {out.name} {shape}")
            except Exception as e:
                failed += 1
                errors.append(f"{Path(k).name}: {type(e).__name__}: {e}")
                log(f"  GOES ERROR {Path(k).name}: {type(e).__name__}: {e}")
        log(f"  {prefix} listed={len(keys)} selected={len(sel)} (saved so far {saved}, existing {skipped})")

    on_disk = len([p for p in goes_dir.glob("*.npz") if not p.name.startswith(".")])
    status.update({
        "goes_expected_scans": expected, "goes_saved_this_run": saved, "goes_already_present": skipped,
        "goes_failed": failed, "goes_files_on_disk": on_disk, "missing_hours": missing_hours,
        "errors": errors[:50],
    })
    complete = status.get("surface_ok", False) and failed == 0 and on_disk >= expected and expected > 0
    status["status"] = "complete" if complete else "incomplete"
    status["updated_utc"] = utcnow().isoformat()
    atomic_write_text(meta_path, json.dumps(status, indent=2))
    log(f"  {name}: {status['status']} goes_on_disk={on_disk}/{expected} surface_rows={status.get('surface_rows')}")
    return complete


def run_backfill():
    log("weather-backfill starting")
    events = load_events_catalog()
    DATA.mkdir(parents=True, exist_ok=True)
    atomic_write_text(DATA / "events.json", json.dumps(events, indent=2) + "\n")
    results = {}
    for ev in events:
        try:
            results[ev["name"]] = backfill_event(ev)
        except Exception as e:
            log(f"{ev['name']} ERROR: {type(e).__name__}: {e}")
            traceback.print_exc()
            results[ev["name"]] = False
    summary = {"finished_utc": utcnow().isoformat(),
               "complete": [k for k, v in results.items() if v],
               "incomplete": [k for k, v in results.items() if not v]}
    atomic_write_text(DATA / "historical" / "backfill_summary.json", json.dumps(summary, indent=2))
    log(f"backfill finished: {len(summary['complete'])} complete, {len(summary['incomplete'])} incomplete")
    # exit non-zero if anything incomplete so 'restart: on-failure' retries the gaps later
    sys.exit(0 if not summary["incomplete"] else 2)


def run_healthcheck():
    ok, msg = check_collector_health()
    print(msg)
    sys.exit(0 if ok else 1)


def run_discover_storms(argv):
    import discover_storms

    sys.exit(discover_storms.main(argv))


def run_hrit_ingest(argv):
    sys.exit(hrit_ingest.main(argv))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "live":
        run_live()
    elif mode == "backfill":
        run_backfill()
    elif mode == "mrms-backfill":
        run_mrms_backfill()
    elif mode == "discover-storms":
        run_discover_storms(sys.argv[2:])
    elif mode == "hrit-ingest":
        run_hrit_ingest(sys.argv[2:])
    elif mode == "healthcheck":
        run_healthcheck()
    else:
        print(__doc__)
        sys.exit(1)

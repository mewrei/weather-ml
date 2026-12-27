#!/usr/bin/env python3
"""weather-ml collector: GOES-16/19 ABI crops (regional box around the local site)
+ IEM ASOS surface + MRMS radar labels + LibreWXR snapshots + local station via MQTT.

Usage: collector.py live | backfill | mrms-backfill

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
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

DATA = Path(os.environ.get("DATA_DIR", "/data"))
LIBREWXR = os.environ.get("LIBREWXR_URL", "").rstrip("/")  # e.g. http://librewxr:8080; empty disables LibreWXR snapshots
EVENTS = Path(os.environ.get("EVENTS_FILE", "/app/events.json"))
LIVE_INTERVAL = int(os.environ.get("LIVE_INTERVAL_SEC", "600"))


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


def load_events_catalog():
    if not EVENTS.is_file():
        raise SystemExit(
            f"events catalog not found at {EVENTS}; copy collector/events.example.json to collector/events.json and edit it"
        )
    events = json.loads(EVENTS.read_text(encoding="utf-8"))
    for ev in events:
        if "YYYY" in str(ev.get("start", "")):
            raise SystemExit(
                f"events catalog {EVENTS} still contains placeholder timestamps ({ev.get('name')!r}); replace with real UTC event windows"
            )
    return events


# ---------------------------------------------------------------- GOES
_fs = None


def fs():
    global _fs
    if _fs is None:
        import s3fs
        _fs = s3fs.S3FileSystem(anon=True, config_kwargs={"connect_timeout": 15, "read_timeout": 60})
    return _fs


def latlon_to_abi_xy(lat_deg, lon_deg, proj):
    """GOES-R PUG exact geodetic (lat, lon) -> ABI fixed-grid scan angles (x, y) in rad."""
    r_eq = float(proj.attrs["semi_major_axis"])
    r_pol = float(proj.attrs["semi_minor_axis"])
    h = float(proj.attrs["perspective_point_height"])
    lon_0 = np.deg2rad(float(proj.attrs["longitude_of_projection_origin"]))
    H = r_eq + h
    e2 = 1.0 - (r_pol / r_eq) ** 2

    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    phi_c = np.arctan((r_pol ** 2 / r_eq ** 2) * np.tan(lat))
    r_c = r_pol / np.sqrt(1.0 - e2 * np.cos(phi_c) ** 2)

    sx = H - r_c * np.cos(phi_c) * np.cos(lon - lon_0)
    sy = -r_c * np.cos(phi_c) * np.sin(lon - lon_0)
    sz = r_c * np.sin(phi_c)

    x = np.arcsin(-sy / np.sqrt(sx**2 + sy**2 + sz**2))
    y = np.arctan(sz / sx)
    return float(x), float(y)


def scan_start(key):
    """Parse the sYYYYJJJHHMMSSs start stamp from an ABI filename -> datetime UTC."""
    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key)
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


def crop_and_save(s3_key, out_file):
    import xarray as xr

    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_name("." + out_file.stem + ".tmp.npz")
    with fs().open(s3_key, "rb") as f:
        raw = f.read()
    with xr.open_dataset(io.BytesIO(raw), engine="h5netcdf") as ds:
        proj = ds["goes_imager_projection"]
        corners = [
            latlon_to_abi_xy(lat, lon, proj)
            for lat in (LAT_MIN, LAT_MAX)
            for lon in (LON_MIN, LON_MAX)
        ]
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        # ABI y runs north->south (descending), x runs west->east (ascending)
        sub = ds[HRIT_BANDS].sel(x=slice(min(xs), max(xs)), y=slice(max(ys), min(ys)))
        stack = np.stack([sub[b].values.astype(np.float16) for b in HRIT_BANDS], axis=0)
        np.savez_compressed(
            tmp,
            bands=stack,  # (7, H, W)
            band_names=np.array(HRIT_BANDS),
            time_utc=str(ds["t"].values),
            x=sub["x"].values,
            y=sub["y"].values,
            satellite=np.array(s3_key.split("/")[0]),
            source=np.array(s3_key),
        )
    os.replace(tmp, out_file)
    return stack.shape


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


def atomic_write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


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
def live_goes(now):
    keys = []
    for back in (2, 1, 0):
        _, ks = list_hour(19, now - timedelta(hours=back), refresh=True)
        if ks:
            keys += ks
    keys = [k for k in keys if is_ten_minute(k)]
    # only consider scans from the last 3 hours
    saved = 0
    for k in keys[-18:]:
        t = scan_start(k) or now
        out = DATA / "live" / f"{t:%Y/%m/%d}" / "goes" / (Path(k).stem + ".npz")
        if out.exists():
            continue
        shape = crop_and_save(k, out)
        saved += 1
        log(f"  GOES saved {out.relative_to(DATA)} {shape}")
    if not keys:
        log("  GOES: no scans listed for the last 3 hours")
    elif saved == 0:
        log(f"  GOES: latest {Path(keys[-1]).stem} already saved")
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
    log(f"  ASOS saved {snap.relative_to(DATA)} rows={n}; daily rows={len(merged)}")
    return n


def live_librewxr(now):
    snap, ok = librewxr_snapshot()
    out = DATA / "live" / f"{now:%Y/%m/%d}" / "librewxr" / f"{now:%Y%m%d_%H%M}.json"
    atomic_write_text(out, json.dumps(snap, indent=1))
    counts = {}
    for name, e in snap["endpoints"].items():
        d = e.get("data")
        counts[name] = len(d["features"]) if isinstance(d, dict) and "features" in d else ("ok" if "data" in e else "ERR")
    log(f"  LibreWXR saved {out.relative_to(DATA)} ok={ok}/4 {counts}")
    return ok


# ---------------------------------------------------------------- local Ambient Weather station (MQTT)
MQTT_HOST = os.environ.get("MQTT_HOST", "")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
MQTT_USERNAME = os.environ.get("MQTT_USERNAME") or None
MQTT_PASSWORD = os.environ.get("MQTT_PASSWORD") or None
# ambientWeather2mqtt publishes HA-discovery per-sensor states, not one JSON blob
MQTT_STATION_ID = os.environ.get("MQTT_STATION_ID", "").strip()  # station ID used in the HA discovery topics
MQTT_TOPIC = os.environ.get("MQTT_TOPIC", "").strip() or (
    f"homeassistant/sensor/{MQTT_STATION_ID}/+/state" if MQTT_STATION_ID else "")
MQTT_FLUSH_DELAY = float(os.environ.get("MQTT_FLUSH_DELAY", "8"))

_station_lock = __import__("threading").Lock()
_station = {"event": None, "fields": {}, "timer": None, "written": set()}


def _coerce(v):
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in v else f
    except (TypeError, ValueError):
        return v


def _station_flush(event):
    with _station_lock:
        if event in _station["written"] or _station["event"] != event:
            return
        fields = dict(_station["fields"])
        _station["written"].add(event)
        if len(_station["written"]) > 500:
            _station["written"] = set(sorted(_station["written"])[-100:])
    now = utcnow()
    try:
        day = datetime.fromisoformat(event.replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        day = now
    rec = {"received_utc": now.isoformat(), "eventDate": event, "station_id": MQTT_STATION_ID, **fields}
    path = DATA / "live" / f"{day:%Y/%m/%d}" / "local_station.jsonl"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"  station logged {path.relative_to(DATA)} eventDate={event} "
            f"temp={fields.get('temperatureOutdoor')} dew={fields.get('dewpoint')} "
            f"rh={fields.get('humidityOutdoor')} baro={fields.get('barometricPressureRelative')}")
    except Exception as e:
        log(f"  station write ERROR: {type(e).__name__}: {e}")


def _station_on_message(client, userdata, msg):
    import threading
    parts = msg.topic.split("/")
    if len(parts) < 5 or parts[-1] != "state":
        return
    sensor = parts[-2]
    value = msg.payload.decode("utf-8", "replace").strip()
    flush_now = None
    with _station_lock:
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
        # always keep the latest value per sensor (some arrive before eventDate in a batch)
        _station["fields"][sensor] = _coerce(value)
    if flush_now:
        _station_flush(flush_now)


def _station_thread():
    import paho.mqtt.client as mqtt
    while True:
        try:
            try:
                client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1, client_id="weather-ml-collector")
            except (AttributeError, TypeError):
                client = mqtt.Client(client_id="weather-ml-collector")
            if MQTT_USERNAME:
                client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)

            def on_connect(c, u, flags, rc, *a):
                ok = (rc == 0) if isinstance(rc, int) else (not rc.is_failure)
                if ok:
                    c.subscribe(MQTT_TOPIC, qos=0)
                    log(f"  station MQTT connected to {MQTT_HOST}:{MQTT_PORT}, subscribed {MQTT_TOPIC}")
                else:
                    log(f"  station MQTT connect refused rc={rc}")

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
import gzip
import tempfile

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
NEXRAD_BUCKET = os.environ.get("NEXRAD_BUCKET", "unidata-nexrad-level2")  # noaa-nexrad-level2 returns 403 anonymously
NEXRAD_SITE = os.environ.get("WEATHER_ML_NEXRAD_SITE", "").strip().upper()  # nearest NEXRAD, e.g. KXXX  # noaa-nexrad-level2 returns 403 anonymously

_mrms_listing_cache = {}


def mrms_list_day(product, day, refresh=False):
    """Return sorted [(timestamp, key)] for one product/day (cached)."""
    ck = (product, day.strftime("%Y%m%d"))
    if not refresh and ck in _mrms_listing_cache:
        return _mrms_listing_cache[ck]
    prefix = f"{MRMS_BUCKET}/CONUS/{product}/{day:%Y%m%d}/"
    try:
        keys = fs().ls(prefix, refresh=refresh)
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


def mrms_nearest(product, slot, refresh=False):
    cands = []
    for day in {slot.date(), (slot - MRMS_TOLERANCE).date(), (slot + MRMS_TOLERANCE).date()}:
        cands += mrms_list_day(product, datetime(day.year, day.month, day.day, tzinfo=timezone.utc), refresh=refresh)
    best = None
    for t, k in cands:
        d = abs(t - slot)
        if d <= MRMS_TOLERANCE and (best is None or d < best[0]):
            best = (d, t, k)
    return (best[1], best[2]) if best else (None, None)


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


def mrms_slot_save(slot, out_file, refresh=False):
    """Save one 10-minute MRMS slot (4 products) cropped to the regional box. Returns dict of stats or None if nothing available."""
    arrays, lat, lon, used, missing = {}, None, None, {}, []
    for name, product in MRMS_PRODUCTS.items():
        t, key = mrms_nearest(product, slot, refresh=refresh)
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
    if lat is None:
        return None
    shape = (len(lat), len(lon))
    for name in MRMS_PRODUCTS:
        if name not in arrays:
            if name == "precip_flag":
                arrays[name] = np.full(shape, -3, dtype=np.int8)
            else:
                arrays[name] = np.full(shape, np.nan, dtype=np.float16)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_name("." + out_file.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        reflectivity=arrays["reflectivity"],
        precip_rate=arrays["precip_rate"],
        precip_flag=arrays["precip_flag"],
        mesh=arrays["mesh"],
        lat=lat,
        lon=lon,
        time_utc=np.array(slot.strftime("%Y-%m-%dT%H:%M:%SZ")),
        products=np.array([f"{k}={v}" for k, v in used.items()]),
        missing=np.array(missing),
        missing_values=np.array(
            "reflectivity/precip_rate/mesh: NaN = missing or no coverage (source -99/-999, and -3 for precip_rate/mesh); "
            "precip_flag: int8, -3 = missing/unavailable"
        ),
    )
    os.replace(tmp, out_file)
    return {"shape": shape, "missing": missing}


def ten_minute_slots(start, end):
    t = start.replace(second=0, microsecond=0)
    t -= timedelta(minutes=t.minute % 10)
    if t < start:
        t += timedelta(minutes=10)
    while t < end:
        yield t
        t += timedelta(minutes=10)


def live_mrms(now):
    # latest completed 10-min slot, plus up to 3 h catch-up
    latest = now.replace(second=0, microsecond=0)
    latest -= timedelta(minutes=latest.minute % 10)
    if now - latest < timedelta(minutes=3):
        latest -= timedelta(minutes=10)  # give MRMS time to land on S3
    saved = 0
    slot = latest - timedelta(hours=3)
    while slot <= latest:
        out = DATA / "live" / f"{slot:%Y/%m/%d}" / "mrms" / f"{slot:%Y%m%d_%H%M}.npz"
        if not out.exists():
            res = mrms_slot_save(slot, out, refresh=True)
            if res:
                saved += 1
                log(f"  MRMS saved {out.relative_to(DATA)} {res['shape']}"
                    + (f" missing={res['missing']}" if res["missing"] else ""))
        slot += timedelta(minutes=10)
    if saved == 0:
        log("  MRMS: all recent slots already saved")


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
    name = ev["name"]
    start = datetime.fromisoformat(ev["start"]).replace(tzinfo=timezone.utc)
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
        out = out_dir / k.rsplit("/", 1)[-1]
        if out.exists() and out.stat().st_size > 0:
            skipped += 1
            continue
        tmp = out_dir / ("." + out.name + ".tmp")
        try:
            data = fs().cat(k)
            tmp.write_bytes(data)
            os.replace(tmp, out)
            saved += 1
        except Exception as e:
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
    name = ev["name"]
    start = datetime.fromisoformat(ev["start"]).replace(tzinfo=timezone.utc)
    end = start + timedelta(hours=int(ev["hours"]))
    out_dir = DATA / "historical" / name / "mrms"
    out_dir.mkdir(parents=True, exist_ok=True)
    slots = list(ten_minute_slots(start, end))
    saved = skipped = unavailable = failed = 0
    partial = {}
    for s in slots:
        out = out_dir / f"{s:%Y%m%d_%H%M}.npz"
        if out.exists():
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
        saved += 1
        if res["missing"]:
            for m in res["missing"]:
                partial[m] = partial.get(m, 0) + 1
        if saved % 36 == 1:
            log(f"  {name}: MRMS saved {out.name} {res['shape']} (saved {saved}, existing {skipped})")
    on_disk = len(list(out_dir.glob("*.npz")))
    complete = failed == 0 and on_disk + unavailable >= len(slots) and on_disk > 0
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


def run_live():
    log("weather-live starting")
    start_station_logger()
    while True:
        started = time.monotonic()
        now = utcnow()
        log("live cycle")
        for name, fn in (("goes", live_goes), ("asos", live_asos), ("librewxr", live_librewxr), ("mrms", live_mrms)):
            try:
                fn(now)
            except Exception as e:
                log(f"  {name} ERROR: {type(e).__name__}: {e}")
                traceback.print_exc()
        sleep = max(5, LIVE_INTERVAL - (time.monotonic() - started))
        time.sleep(sleep)


# ---------------------------------------------------------------- backfill
def backfill_event(ev):
    name = ev["name"]
    sat = int(ev["sat"])
    start = datetime.fromisoformat(ev["start"]).replace(tzinfo=timezone.utc)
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
            if out.exists():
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

    on_disk = len(list(goes_dir.glob("*.npz")))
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
    shutil.copyfile(EVENTS, DATA / "events.json")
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


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "live":
        run_live()
    elif mode == "backfill":
        run_backfill()
    elif mode == "mrms-backfill":
        run_mrms_backfill()
    else:
        print(__doc__)
        sys.exit(1)

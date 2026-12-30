# Data Root File & Schema Contract (`weather-ml`)

The `collector/` container and the `trainer/` host communicate **exclusively** through flat files under the configured data root (`DATA_DIR` on the collector, `WEATHER_ML_DATA_ROOT` on the trainer). All multi-byte writes use atomic temp files (`*.tmp.*`, starting with a leading `.`) followed by `os.replace`, restoring umask-derived read permissions (`0644` under default `umask 022`, overridable via octal `WEATHER_ML_DATA_FILE_MODE`) before replacement so cross-host SMB/NFS readers running under different UIDs retain read access. Readers ignore dotfiles (`name.startswith(".")`) and `.tmp` artifacts.

---

## 1. Directory Layout

```text
<data_root>/
  events.json                          # Merged curated + discovered historical event catalog snapshot
  historical/
    discovered_events.json             # Automated MRMS storm-discovery catalog (Wave 2a.4 / R4)
    storm_discovery_scan.json          # Resumable UTC day-scan ledger for storm discovery
    backfill_summary.json              # Latest GOES + ASOS historical backfill summary
    mrms_backfill_summary.json         # Latest MRMS / Level II radar historical backfill summary
    <event_name>/
      metadata.json                    # GOES + ASOS event backfill metadata (with nested `event.label` / `event.regime` / `event.discovery.regime`)
      mrms_metadata.json               # MRMS event backfill metadata
      nexrad_metadata.json             # Pre-MRMS NEXRAD Level II volume backfill metadata
      surface_asos.csv                 # Enriched IEM ASOS/AWOS observations covering [start-2h, end+1h]
      goes/*.npz                       # 10-minute 7-band GOES ABI regional crops (schema_version 1 or 2)
      mrms/*.npz                       # 10-minute 4-product MRMS regional crops (schema_version 1 or 2)
      nexrad/*                         # Raw NEXRAD Level II volume scans (pre-2020-10-14 events)
  live/
    _status.json                       # Collector per-source health & freshness (Docker HEALTHCHECK); MRMS is degraded when live window slots are missing or stale
    _mrms_watermark.json               # Persistent live MRMS contiguous slot watermark & daily gap-scan state
    YYYY/MM/DD/
      goes/*.npz                       # Live 10-minute 7-band GOES ABI crops (schema_version 2)
      mrms/YYYYMMDD_HHMM.npz           # Live 10-minute 4-product MRMS crops (schema_version 2)
      hrit/*.npz                       # Optional parallel local SatDump HRIT crops (schema_version 2)
      hrit_vs_cmi/*.json               # Optional paired HRIT-vs-CMI calibration comparison summaries
      surface_asos_HHMM.csv            # 10-minute IEM ASOS snapshot
      surface_asos_daily.csv           # Deduplicated daily ASOS table keyed by (station, valid)
      local_station.jsonl              # Append-only local MQTT weather-station records (fresh fields only)
      acars_wx.jsonl                   # Optional append-only ACARS/VDL2 aircraft weather observations
      librewxr/YYYYMMDD_HHMM.json      # Optional regional storm-cell / alert / lightning snapshots
```

On the trainer local SSD (`WEATHER_ML_ROOT`), pre-MRMS NEXRAD Level II scans are gridded into:

```text
<WEATHER_ML_ROOT>/
  cache/nexrad_mrms/<event_name>/YYYYMMDD_HHMM.npz   # Gridded Level II composite reflectivity (schema_version 2)
```

---

## 2. GOES ABI Crop `.npz` (`goes/*.npz`, `hrit/*.npz`)

All GOES crops contain the 7 HRIT-compatible ABI channels in fixed order:
`["CMI_C02", "CMI_C07", "CMI_C08", "CMI_C09", "CMI_C13", "CMI_C14", "CMI_C15"]`.

### `schema_version = 2` (Current — Lossless Packed `uint16` + `DQF` + Metadata)

| Key | Dtype & Shape | Description |
| --- | --- | --- |
| `schema_version` | `int32` scalar (`2`) | Explicit file schema version. |
| `bands_packed` | `uint16 (7, H, W)` | Lossless scaled integer CMI counts (`unpacked = bands_packed * band_scales + band_offsets`). |
| `band_scales` | `float32 (7,)` | Per-band multiplicative `scale_factor` (native NetCDF `scale_factor` or `0.005 K` / `1.3/65534` reflectance). |
| `band_offsets` | `float32 (7,)` | Per-band additive `add_offset` (native NetCDF `add_offset` or `100.0 K` / `0.0`). |
| `band_fill_values` | `uint16 (7,)` | Per-band missing/space sentinel count (typically `65535` or native `_FillValue`). |
| `dqf` | `uint8 (7, H, W)` | Per-band ABI L2 Data Quality Flags (`0` = good, `1` = conditionally usable, `>= 2` = invalid/space, `255` = missing). Trainer masks `dqf >= 2` (except `255` unprovided legacy sentinel when no DQF exists) and `bands_packed == band_fill_values` to `NaN`. |
| `band_names` | `str (7,)` | Canonical 7-band names (`CMI_C02..CMI_C15`). |
| `x` | `float32/float64 (W,)` | Ascending west-to-east ABI fixed-grid scan angle in radians. |
| `y` | `float32/float64 (H,)` | Descending north-to-south ABI fixed-grid scan angle in radians. |
| `proj_attrs` | `str` scalar (JSON) | `goes_imager_projection` attributes (`perspective_point_height`, `semi_major_axis`, `semi_minor_axis`, `longitude_of_projection_origin`, `sweep_angle_axis`). Verified against expected operational `lon_0` (`-75.2° ± 2.5°` for GOES-East) unless checkout drift is explicitly permitted. |
| `scan_start_utc` | `str` scalar | ISO-8601 UTC scan start timestamp with trailing `Z` (e.g. `2026-06-01T12:21:17Z`). |
| `scan_end_utc` | `str` scalar | ISO-8601 UTC scan end timestamp with trailing `Z` (e.g. `2026-06-01T12:23:56Z`). |
| `time_utc` | `str` scalar | Midpoint/product timestamp in ISO-8601 UTC with trailing `Z`. |
| `platform_id` | `str` scalar | Satellite platform identifier (`G16`, `G19`, etc.). |
| `scene_id` | `str` scalar | Scan sector identifier (`CONUS`, `Full Disk`, `Mesoscale`, `HRIT`, etc.). |
| `satellite` | `str` scalar | Bucket or source family (`noaa-goes19`, `noaa-goes16`, `satdump-hrit`, etc.). |
| `source` | `str` scalar | Original S3 key or local SatDump/NetCDF source identifier. |

### `schema_version = 1` (Legacy — Supported Seamlessly by Trainer)

Older `.npz` files omit `schema_version` (treated as `1`) and store `bands` (`float16 (7, H, W)`), `band_names`, `time_utc`, `x`, `y`, optional `proj_attrs`, `satellite`, and `source`. `train_weather` / `wm_data.unpack_goes_npz()` reads both `schema_version=2` and `schema_version=1` transparently.

---

## 3. MRMS Radar Crop `.npz` (`mrms/YYYYMMDD_HHMM.npz`)

| Key | Dtype & Shape | Description |
| --- | --- | --- |
| `schema_version` | `int32` scalar (`2`) | Explicit file schema version (`1` if omitted on legacy files). |
| `reflectivity` | `float16 (H_m, W_m)` | `MergedReflectivityQCComposite_00.50` in dBZ (`NaN` = missing / no coverage). |
| `precip_rate` | `float16 (H_m, W_m)` | `PrecipRate_00.00` in mm/hr (`NaN` = missing / no coverage). |
| `precip_flag` | `int8 (H_m, W_m)` | `PrecipFlag_00.00` category (`>= 0` covered; `-3` = missing / no coverage). |
| `mesh` | `float16 (H_m, W_m)` | `MESH_00.50` hail size in mm (`NaN` = missing / no coverage). |
| `lat` | `float32 (H_m,)` | 1-D latitude axis in degrees north (verified by trainer against configured domain bounds; south-to-north axes are oriented north-to-south automatically). |
| `lon` | `float32 (W_m,)` | 1-D longitude axis in degrees east (`[-180, 180]`, ascending west-to-east; verified by trainer against configured domain bounds). |
| `time_utc` | `str` scalar | 10-minute slot timestamp (`YYYY-MM-DDTHH:MM:SSZ`). |
| `anchor_time_utc` | `str` scalar | Reflectivity scan timestamp (`...Z`) used to anchor auxiliary products within `<= 60 s`. |
| `max_product_skew_s` | `float32` scalar | Maximum timestamp spread in seconds across present MRMS products in the slot. |
| `products` | `str (<=4,)` | `<field>=<MRMSProduct>@YYYYMMDD-HHMMSS` provenance entries. |
| `missing` | `str (K,)` | Names of any MRMS products unavailable when the slot was written. Live cycles retry partial slots until complete, aging out missing auxiliary-only products after `MRMS_AUX_RETRY_MINUTES` (default `90` min) once primary `reflectivity` is valid; `gap_backfill.py` and `mrms-backfill` still repair any remaining missing products if present on S3. |
| `missing_values` | `str` scalar | Human-readable legend documenting missing/no-coverage sentinels (`NaN` for `float16` arrays, `-3` for `int8` `precip_flag`). |

---

## 4. Gridded NEXRAD Level II `.npz` (`cache/nexrad_mrms/<event>/YYYYMMDD_HHMM.npz`)

| Key | Dtype & Shape | Description |
| --- | --- | --- |
| `schema_version` | `int32` scalar (`2`) | Explicit file schema version. |
| `reflectivity` | `float16 (NLAT, NLON)` | Column-max composite reflectivity in dBZ after dual-pol `RHOHV` non-meteorological gate filtering (when present) and isolated single-gate speckle removal (`NaN` outside `MAX_RANGE_KM` or uncovered cells). |
| `lat` / `lon` | `float32 (NLAT,)` / `(NLON,)` | Configured 0.01° MRMS-aligned descending latitude and ascending longitude axes. |
| `time_utc` | `str` scalar | Target 10-minute slot (`YYYY-MM-DDTHH:MM:SSZ`). |
| `scan_time_utc` | `str` scalar | Volume scan start timestamp (`YYYY-MM-DDTHH:MM:SSZ`), selected causally from `(slot - 10 min, slot]`. |
| `grid_config_hash` | `str` scalar | SHA-256 digest of `(SITE, LAT0, LON0, NLAT, NLON, STEP, MAX_RANGE_KM, causal_mode, qc_version)` used to invalidate stale gridded caches automatically. |
| `qc_applied` | `str` scalar (JSON) | Summary of dual-pol `RHOHV` and speckle QC gates filtered. |
| `source` | `str` scalar | Raw NEXRAD Level II volume scan filename selected for the slot. |
| `product` | `str` scalar | Human-readable description of the `<SITE>` Level II composite reflectivity grid and QC pass. |

---

## 5. Surface & Aircraft Observations (`surface_asos*.csv`, `local_station.jsonl`, `acars_wx.jsonl`)

- **ASOS/AWOS (`surface_asos.csv`, `surface_asos_daily.csv`):** Comma-separated table from IEM (`station,valid,lat,lon,tmpf,dwpf,relh,drct,sknt,gust,alti,mslp,p01i,vsby,wxcodes,ice_accretion_1hr,metar`) in UTC (`valid` formatted `YYYY-MM-DD HH:MM`), with missing 5-minute HFMETAR `tmpf`/`dwpf` enriched from the raw METAR `RMK T-group`. Trainer enforces strict causal `valid <= t0` lookback (`[t0 - 180 min, t0]`).
- **Local MQTT Weather Station (`local_station.jsonl`):** One JSON object per station `eventDate` (`received_utc`, `eventDate`, `station_id`, plus numeric sensor fields such as `temperatureOutdoor`, `dewpoint`, `humidityOutdoor`, `barometricPressureRelative`, `windSpeed`, `windGust`, `rainHourly`, `solarRadiation`). The collector tracks per-sensor arrival timestamps and expires any sensor field older than `MQTT_FIELD_MAX_AGE_SEC` (default `1800 s`) before flushing so offline sensors are omitted rather than repeated stale. Trainer enforces strict causal `ts <= t0` lookback.
- **ACARS / VDL Mode 2 Aircraft Weather (`acars_wx.jsonl`, optional):** One JSON object per decoded aircraft weather downlink (`ts_utc`, `source`, `freq_mhz`, `wx_type`, `parsed`, `observations`, `hub_row_id`, `raw`), logged by `collector/acars_wx_logger.py`. Recorded for future thermodynamic/wind-shear feature engineering; see [docs/acars-wx-logger.md](acars-wx-logger.md) for the full field specification.

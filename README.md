# weather-ML: local hyperlocal weather nowcasting

A privacy-first, locally trained pipeline that forecasts short-term radar
reflectivity and precipitation rate (+30 and +60 minutes) for one local site.
It is anchored to a personal weather station, regional surface observations,
GOES ABI satellite imagery and MRMS radar, and every forecast is scored against
the **persistence** baseline ("the next hour looks like right now").

> **Not for Life-Safety Use:** This is an experimental personal research project,
> not a certified weather forecasting or alerting system. Its outputs may be
> wrong, delayed, or miss severe weather—including tornadoes, hail, damaging
> winds, and flash flooding—entirely. Never rely on this software for
> life-safety, property-protection, or emergency decisions, and never treat it
> as a substitute for official National Weather Service (NWS) / NOAA watches,
> warnings, or emergency alerts.

## Intent

The goal is to learn whether a small model, trained on commodity hardware at
home, can beat persistence at 30-60 minute lead times, and to measure that
honestly rather than by training loss alone. The longer-term motivation is
resilience: predicting rain and storms from data that can be collected and
processed locally, including satellite imagery received directly by a local
GOES ground station, when internet-delivered forecasts are unavailable.

Design principles visible in the code:

- **Local first.** Collection, storage, training and inference all run on
  hardware you control. No cloud ML services are involved.
- **Persistence is the yardstick.** Training metrics and live scores always
  report the persistence baseline next to the model.
- **Anomalies are logged individually.** Large errors, false alarms and missed
  storms are recorded one by one, because averages hide how a model fails.
- **Honest status.** In early runs on mostly dry days, persistence still beats
  both models. The pipeline is built to show that plainly.

## Architecture

```text
  Public data sources                    Local sources
  -------------------                    -------------
  NOAA GOES-16/19 ABI (AWS S3)           Personal weather station
  NOAA MRMS radar (AWS S3)                 -> ambientWeather2mqtt -> MQTT broker
  NEXRAD Level II (AWS S3, pre-MRMS)     Self-hosted LibreWXR (storm cells,
  IEM ASOS/AWOS surface obs                alerts, lightning, radar frame index)
              |                          Local SDR (SatDump HRIT, ACARS/VDL2)
              +------------------+------------------+
                                 v
              +--------------------------------------+
              | collector/  (Docker Compose + SDR)   |
              |  weather-live: 10-min (:05:30)       |
              |  weather-storm-discover: MRMS scan   |
              |  weather-backfill / mrms-backfill    |
              |  gap_backfill.py / hrit_ingest.py    |
              |  acars_wx_logger.py (optional SDR)   |
              +--------------------------------------+
                                 | writes
                                 v
              +--------------------------------------+
              | data root (NAS share / local disk)   |
              |  historical/<event>/...              |
              |  live/YYYY/MM/DD/...                 |
              +--------------------------------------+
                                 | read over SMB/NFS/local path
                                 v
   GPU host (e.g. RTX 3080)      +--------------------------------------+
   daily 05:00  ---------------> | trainer/src/run_daily_training.ps1   |
   + 15m lock watchdog           |  LM Studio unload (free VRAM)        |
     (watchdog_training_lock)    |  grid_nexrad.py                      |
   + 22:00 night load            |  train_weather.py (wm_*.py)          |
     (run_lmstudio_night,        |    Stage 1 LightGBM (tabular)        |
      schedule flag)             |    Stage 2 Two-Track U-Net (spatial) |
                                 |  LM Studio reload (unless daytime    |
                                 |  schedule keeps the model unloaded)  |
                                 +--------------------------------------+
                                 | checkpoints/
                                 v
   every 10m (:07) -----------> +--------------------------------------+
                                 | trainer/src/run_hourly_inference.ps1 |
                                 |  infer_live.py (CPU only)            |
                                 |  forecast + catch-up -> verify       |
                                 |  -> anomalies -> rollup JSON         |
                                 +--------------------------------------+
```

## What it does

### 1. Collector (`collector/`)

A Python container (dependencies pinned in `collector/requirements.lock.txt`) with five collection/ingest modes plus a container healthcheck mode:

| Mode | Service | What it collects |
|------|---------|------------------|
| `live` | `weather-live` | Clock-aligned 10-minute UTC cycles (`LIVE_INTERVAL_SEC`, default 600; `LIVE_ALIGN_OFFSET_SEC`, default 330 s = `:05:30` past `:00/:10/...` so GOES-East CONUS scans landing ~`:04`–`:05` are ingested in the same cycle): GOES ABI CONUS scans (satellite chosen dynamically via `select_goes_satellite()`, processed newest-first with per-object error isolation, capped retries, and a geostationary `lon_0` checkout drift guard), cropped around the full domain perimeter via shared GOES-R PUG projection math (`goes_align.py`) and saved atomically as lossless `schema_version=2` `uint16` 7-band `.npz` (`bands_packed`, `band_scales`, `band_offsets`, `band_fill_values`, `uint8` `dqf`, `proj_attrs`, and `Z`-suffixed `scan_start_utc`/`scan_end_utc` across C02, C07, C08, C09, C13, C14, C15 — the bands a GOES HRIT downlink carries); MRMS composite reflectivity, precipitation rate, precipitation flag and MESH (`schema_version=2`, anchoring auxiliary MRMS products within `<= 60 s` of `reflectivity`'s scan timestamp, persisting `live/_mrms_watermark.json` to catch up up to `MRMS_MAX_CATCHUP_HOURS` = 24 h across restarts plus a once-daily 24 h gap scan while refreshing S3 listings at most once per product/day per cycle so newly published slots appear, aging out missing auxiliary-only GRIBs after `MRMS_AUX_RETRY_MINUTES` = 90 min once primary `reflectivity` is valid so upstream auxiliary dropouts do not pin the watermark for 24 h, and reporting MRMS as degraded in `live/_status.json` when window slots are missing or stale); IEM ASOS/AWOS observations (with 5-minute temperature/dewpoint filled from the METAR remark T-group); LibreWXR snapshots. Writes per-source health to `live/_status.json` (with optional HTTP alerts and persistent background MQTT heartbeat/alert publishing, optional `MQTT_TLS`, and `*_FILE` secret loading). A background MQTT subscriber thread (`paho-mqtt` v2 callback API) logs validated local station readings to `local_station.jsonl`, expiring stale per-sensor fields older than `MQTT_FIELD_MAX_AGE_SEC` (default 1800 s). |
| `hrit-ingest` | CLI / local SDR | Source-agnostic local SatDump HRIT / full-disk `MCMIPF` NetCDF ingest (`hrit_ingest.py`): derives 10-minute UTC slots strictly from dataset metadata (`time_coverage_start` / `t`), enforces the `lon_0` sub-satellite origin guard, writes `schema_version=2` `<YYYYMMDD_HHMM>.npz` crops, and provides 8-bit/10-bit quantization simulation and paired HRIT-vs-CMI overlap comparison (`compare_hrit_vs_cmi_pair`). |
| `discover-storms` | `weather-storm-discover` | Two-stage coarse-to-fine MRMS S3 archive scanner (`discover_storms.py`, 2020-10-15 onward, resumable via `historical/storm_discovery_scan.json`): probes coarse reflectivity frames per day, refines active episodes (`>= 25 dBZ` scout / `>= 35 dBZ` storm target) at 30-minute cadence with peak-time `MESH` and `PrecipFlag` enrichment, selects up to `--target-events` (default 100) non-overlapping events stratified across meteorological seasons (`DJF`, `MAM`, `JJA`, `SON`) and storm regimes (`supercell`, `squall_line`, `convective`, `winter`, `stratiform`), verifies GOES-16/19 bucket availability, and writes `historical/discovered_events.json` atomically. |
| `backfill` | `weather-backfill` | For each validated event in the merged catalog (`events.json` + non-overlapping `historical/discovered_events.json`): `schema_version=2` GOES-16 or GOES-19 ABI crops plus ASOS surface data. Writes `metadata.json`; exits non-zero if anything is incomplete so `restart: on-failure:5` retries gaps. |
| `mrms-backfill` | `weather-mrms-backfill` | Radar labels for each validated event in the merged catalog: MRMS crops on 10-minute slots (repairing any partial slots missing `reflectivity` or auxiliary products). Events that start before the MRMS archive begins (2020-10-14) get raw NEXRAD Level II volume scans for `WEATHER_ML_NEXRAD_SITE` instead. |
| `healthcheck` | Docker `HEALTHCHECK` | Validates `live/_status.json` freshness (`HEALTHCHECK_MAX_AGE_SEC`) and consecutive source error thresholds (`HEALTHCHECK_MAX_CONSECUTIVE_ERRORS`). Overall status is `degraded` when recent MRMS window slots are missing or stale, even if the live cycle itself did not raise. |

`gap_backfill.py` repairs gaps in the live dataset after an outage: it fills
missing GOES (selecting GOES-16 or GOES-19 automatically across the operational
cutover) and MRMS slots, repairs partial MRMS `.npz` archives in place
(re-fetching only missing products while preserving existing valid arrays), and
recreates missing ASOS snapshots for a window given on the command line.

`acars_wx_logger.py` logs weather observations decoded from aircraft datalink
messages (ACARS and VDL Mode 2: AMDAR profiles, position reports with
temperature and wind, airline weather reports, METAR/TAF/PIREP text) to
`live/YYYY/MM/DD/acars_wx.jsonl`. It runs as a sandboxed `systemd` service on
the SDR host, reads the ACARS hub's SQLite database read-only, and appends
locally or through SSH (supporting `authorized_keys` forced-command lockdown via
`collector/acars_remote_append.py`). It only records the data; the models do
not use it yet. See [docs/acars-wx-logger.md](docs/acars-wx-logger.md).

Data layout written under the data root (formal schemas and `schema_version`
rules are documented in [docs/data-contract.md](docs/data-contract.md)):

```text
<data root>/
  events.json
  historical/
    discovered_events.json     # season/regime-stratified storm catalog from discover-storms
    storm_discovery_scan.json  # resumable MRMS archive scan ledger
    <event>/
      goes/*.npz               # schema_version=2 packed uint16 + DQF (or legacy v1 float16)
      mrms/*.npz               # or nexrad/<SITE>...* Level II volumes for pre-MRMS events
      surface_asos.csv
      metadata.json, mrms_metadata.json | nexrad_metadata.json
  live/
    _status.json               # per-source health, last slot timestamps, consecutive error counts
    _mrms_watermark.json       # persistent MRMS slot watermark & daily gap-scan ledger
    YYYY/MM/DD/
      goes/*.npz
      mrms/YYYYMMDD_HHMM.npz
      librewxr/*.json
      surface_asos_HHMM.csv, surface_asos_daily.csv
      local_station.jsonl
      acars_wx.jsonl           # ACARS/VDL2 weather observations (optional logger)
```

There is no database: everything is flat files (compressed NumPy archives,
CSV and JSON Lines). Atomic `mkstemp` writes restore umask-derived read
permissions (`0644` under default `umask 022`, overridable via octal
`WEATHER_ML_DATA_FILE_MODE`) before `os.replace` so cross-host SMB/NFS readers
running under different UIDs retain read access.

### 2. Trainer (`trainer/src/train_weather.py` + `wm_*.py`)

`train_weather.py` is the CLI entrypoint and backwards-compatible re-export hub
for the modular trainer components (`wm_data.py`, `wm_features.py`,
`wm_stage1.py`, `wm_stage2.py`, and `wm_promote.py`), preserving the shared
train/serve import surface used by `infer_live.py`.

- **Discovery, lossless `schema_version=2` GOES unpacking + `DQF` masking,
  geostationary alignment, core-preserving radar pooling & bounded-RAM frame
  store.** Finds historical events (`historical/<event>`) and live days
  (`live/YYYY/MM/DD`) and indexes GOES (`_sYYYYJJJHHMM` AWS names or
  `YYYYMMDD_HHMM.npz` HRIT metadata-slot names) and radar frames onto 10-minute
  slots (ignoring hidden temp artifacts). Live surface data reads deduplicated
  `surface_asos_daily.csv` once across all live days rather than re-reading
  per-10-minute snapshots. Pre-MRMS events use the Level II grids produced by
  `grid_nexrad.py`. GOES frames (`v4_` SSD cache) unpack `schema_version=2`
  lossless `uint16` `bands_packed` (`~0.005 K` IR step vs `~0.25 K` `float16`
  quantization, masking fill values and invalid ABI Data Quality Flags `dqf >= 2`
  to `NaN`, while remaining backwards-compatible with `schema_version=1`
  `float16` `bands`) and resample onto the exact `(232, 368)` MRMS
  latitude/longitude grid via a memoized GOES-R PUG geostationary fixed-grid
  `(x, y)` bilinear LUT (`goes_align.py`, supporting both new `proj_attrs` crops
  and legacy `x`/`y` `.npz` files so GOES site and directional boxes co-register
  pixel-for-pixel with radar). Radar caching (`cached_radar`, `v7_` SSD cache)
  verifies saved `lat`/`lon` axes against configured domain bounds
  (`verify_radar_grid_axes()`, normalizing south-to-north axes to canonical
  north-to-south order and rejecting mismatched domains), uses NaN-aware 2D
  block **max** pooling for reflectivity (`pool_radar_to_grid(mode="max")`,
  preserving convective storm cores `>= 35 dBZ` instead of smoothing dBZ
  linearly) and area-mean pooling for precipitation rate while distinguishing
  covered clear-air MRMS (`0.0 dBZ`) from missing reflectivity or no-coverage
  radar outages (`NaN`) and requiring `>= 50%` valid site-box coverage. Local
  SSD frame caches (`cache/frames/goes/` and `cache/frames/radar/`) encode
  source file byte size (`_s<bytes>`) and validate source `mtime` so repaired
  files never read stale cache entries; `LazyGoesFrameStore` warms aligned GOES
  `.npy` frames onto local SSD and serves Stage 1 featurization and Stage 2
  batches through a bounded RAM LRU (`WEATHER_ML_GOES_RAM_CACHE_FRAMES`, default
  512 frames ~= 585 MiB, plus two-pass streaming normalization stats and
  optional quiet-period clear-air training downsampling above
  `WEATHER_ML_QUIET_DOWNSAMPLE_AFTER_SAMPLES`) so memory stays flat as the
  archive scales to years of live data and 100+ storm events.
- **Samples.** A sample is a GOES sequence at t-30, t-20, t-10 and t0 paired
  with valid target radar at t+30 and t+60 (plus causal radar history at
  `-50..0` min when available).
- **Stratified split, expanded benchmark & confirmation holdout.** Separates
  data into disjoint splits: `train`, `val` (for early stopping and epoch
  selection, stratified to include both historical storms and live days while
  keeping live days in training), a persisted `benchmark`
  (`checkpoints/benchmark_groups.json`, or `WEATHER_ML_BENCHMARK_GROUPS`) that
  scales automatically to 3-5 stratified storm events plus 1-3 interior live
  days as the catalog grows (pinned once written unless `--reseed-benchmark` is
  passed, but it also grows automatically, by up to 2 groups per run and 12 in
  total, with new events that are disjoint from every active checkpoint's
  train/val groups; the newest, possibly partial, live day is never added and
  growth is skipped when split provenance is unknown. Growth also prunes
  benchmark groups that an active checkpoint trained on, including when every
  current benchmark group is leaked; leaked groups do not count toward the
  paired bootstrap or gate evaluation. If the remaining clean benchmark has
  fewer than 4 groups, the run records `benchmark_bootstrap_warning` in the
  summary and training heartbeat; Stage 1 baseline and primary BSS gates still
  apply. `--reseed-benchmark` likewise only selects groups disjoint from every
  active checkpoint's train/val groups (including legacy top-level
  `train_groups` / `val_groups` on `current.json`). If those groups are
  unknown, reseed is refused and the existing file is kept. If too few
  disjoint groups remain, the previous benchmark is retained only after
  dropping any known-leaked groups. Tradeoff: growth prefers the stormiest
  eligible events, which removes them from training; the 12-group cap and the
  requirement to leave at least 4 groups for train/val bound this), and an optional rarely-scored quarterly
  `confirmation` holdout (`checkpoints/confirmation_groups.json`, or
  `WEATHER_ML_CONFIRMATION_GROUPS`, scored only when `--eval-confirmation` is
  passed and never used for daily promotion). Falls back to a chronological
  split with 1-hour gaps on tiny datasets.
- **Stage 1: LightGBM & Primary Success Metric.** Residual-over-advection
  regressors (`target_mode: "advection_residual"`, learning `y - advect` with
  automatic fallback to `t0` persistence when motion/advection is unavailable,
  reconstructed and clipped to physical `[0, 85]` dBZ / `>= 0` bounds at predict
  time; legacy `"residual"` persistence-anchored bundles remain supported) for
  canonical 50 km site-box maximum reflectivity and precipitation rate at
  +30/+60 min (`stage1`) plus hyperlocal 5 km and 25 km site-box reflectivity at
  +30/+60 min (`stage1_multiscale`), paired with satellite/surface-only direct
  fallback regressors and `direct_prob_*` fallback exceedance classifiers (used
  automatically when causal `t0`/`t0-10m` radar is unavailable, while remaining
  backwards-compatible with checkpoints predating `direct_prob_*.txt`) and 9 calibrated binary
  exceedance classifiers: `P(>= 20 dBZ)` and `P(>= 35 dBZ)` at +30/+60 min over
  50 km and 25 km site boxes, plus `prob_precip_site_60` (despite its name, this
  is `P(5 km max reflectivity >= 20 dBZ at any time in [t0+10m..t0+60m])`,
  requiring at least 5 of 6 valid forward 10-minute radar slots rather than a
  partial window, and not a rain-rate probability; the key is kept for checkpoint
  compatibility), trained with unweighted binary log-loss,
  event/day grouped out-of-fold Platt scaling in `schema_meta.json`, and
  out-of-fold decision thresholds. Features (180 canonical columns, omitting
  retired `doy_sin`/`doy_cos` while keeping a zero-downtime compatibility shim
  for older checkpoints): GOES band statistics over the site box and upstream
  boxes (`west`, `southwest`, `south`, `northwest`); split-window / water-vapour
  differences; 30-minute cloud-top trends; strictly causal (`<= t0`) ASOS and
  local station readings and trends; diurnal `hour_sin`/`hour_cos`; causal radar
  site scalars, spatial coverage, upstream directional radar boxes, concentric
  distance rings (`0-25`, `25-60`, `60-110`, `110-175` km), optical-flow storm
  motion vector, and semi-Lagrangian advected site projections / deltas
  (simulating live `t0-10m` MRMS lag on 35% of training rows and reporting
  `lag10_benchmark`). Evaluates per storm regime (`by_regime` from
  `events.json`, `historical/discovered_events.json`, and `metadata.json`) and per radar source
  (`by_radar_source`: `mrms` vs `nexrad_gridded`), and emits a top-level
  `primary_scorecard` anchored to the locked-in **Primary Success Metric**:
  mean Brier Skill Score of `P(>= 35 dBZ within 25 km)` at +30/+60 min vs
  semi-Lagrangian radar advection (with automatic `20 dBZ` fallback on mild
  splits, paired with `prob_precip_site_60`, `25 km` `CSI20`/`CSI35`, and
  wet-only RMSE).
- **Stage 2: Two-Track PyTorch U-Net (`offline_satellite` +
  `online_radar_residual`).** Trains two complementary 4-level U-Nets (base
  width 32, GroupNorm, SiLU, `cout = 7`: `refl_p30`, `refl_p60`, `prate_p30`,
  plus 4 spatial exceedance logit heads for `P(>= 20 dBZ)` and `P(>= 35 dBZ)`
  at `+30/+60 min`) on the co-registered `(232, 368)` grid:
  1. **Track A — Offline Satellite-Only (`best.pt` / `best_offline.pt`,
     `cin = 28`):** takes only the 4 geostationary-aligned GOES frames x 7 HRIT
     ABI bands with zero radar inputs, preserving full spatial forecasting
     capability during MRMS/internet outages or local SatDump HRIT operation.
  2. **Track B — Online Radar + Advection-Residual (`best_online.pt`,
     `cin = 36`):** appends 8 causal radar/advection/motion channels (`r0_refl`,
     `r0_valid`, `r_prev_refl`, `adv_refl_p30`, `adv_refl_p60`, `adv_prate_p30`,
     `flow_vx`, `flow_vy`, simulating live `t0-10m` MRMS lag on 35% of training
     samples) and predicts reflectivity **residuals over causal semi-Lagrangian
     advection** (`target_mode: "advection_residual"`, zero-initialized at the
     output head so training begins anchored on causal advection).
  Both tracks train with `stage2_multitask_loss` (masked echo-weighted MSE +
  log-precip L1 + focal binary cross-entropy on the 4 exceedance heads +
  multi-scale `k = 3, 11` differentiable Soft-FSS) and select their best
  checkpoint using an FSS-aware validation score (`RMSE - 3.0 * mean(FSS_20km)`).
  Reports overall and wet-only metrics, multi-scale `4/20/50 km` FSS, exceedance
  Brier skill, and persistence + advection baselines on `val` and `benchmark`.
- **Staged outputs, decoupled per-stage promotion gate & cache hygiene.** Every
  run writes exclusively to `checkpoints/runs/<run_id>/` (`summary.json` is
  written before any pointer flip). Stage 1, Offline Stage 2 (`stage2_best`),
  and Online Stage 2 (`stage2_online_best`) are gated **independently**
  (`stage1_promoted`, `stage2_promoted`, `stage2_online_promoted`,
  `stage1_run_id`, `stage2_run_id`, `stage2_online_run_id` in
  `checkpoints/current.json`): any winning stage or track can promote while
  retaining loadable incumbents for the others, requiring paired event/day
  block-bootstrap 95% CI upper bound `<= 0` on `(RMSE_cand - RMSE_inc)` when
  `>= 4` evaluation groups are available (or point RMSE + wet-only RMSE +
  `CSI35`/`CSI20` non-regression on smaller splits), alongside tightened Stage 2
  baseline bounds. Track B (online radar + advection-residual) is held to a
  stricter bar than Track A: on bootstrap and steady-state paths its +30 min
  RMSE must be `<=` both the advection and persistence baselines evaluated on
  the identical causal-radar (`t0` / `t0-10m` fallback) online sample set (no
  added margin) and it must still beat any Track B incumbent. A missing or NaN
  Track B baseline fails closed.  Independently of whether the bootstrap can run, a Stage 1
  candidate must strictly beat both advection and persistence on composite
  multi-scale (`50 km` + `25 km`) benchmark RMSE,
  have a Primary Success Metric (mean BSS vs advection) `> 0`, and not trail the
  incumbent's by more than `0.02`. The same baseline and primary BSS checks (plus
  the Stage 2 baseline bound) apply to the first promotion when no incumbent
  exists. If the probability classifiers are skipped for class balance, Stage 1
  cannot be promoted and the run records `promotion.stage1_stall_warning`, also
  sent in the training heartbeat. A clean benchmark below the 4-group bootstrap
  minimum is recorded the same way as `promotion.benchmark_bootstrap_warning`
  (`--force-promote` overrides for intentional migrations;
  `--no-promote` stages without promoting). On first bootstrap from legacy
  unsplit checkpoints, pre-`current.json` weights are snapshotted into
  `checkpoints/legacy_pre_promotion_backup/` (marked with
  `_backup_complete.json`). Partial promotions assemble a component-merged
  `checkpoints/active_summary.json` (retaining held incumbent stage/track
  metrics and recording `active_component_run_ids`) while keeping the candidate
  run's unmerged evaluation in `checkpoints/runs/<run_id>/summary.json`.
  Rejected runs update `checkpoints/latest_summary.json`
  (`is_active_production: false`) without overwriting
  `checkpoints/active_summary.json`. Both GOES and radar frames stream through
  bounded-RAM SSD-backed LRU stores (`LazyGoesFrameStore` and
  `LazyRadarFrameStore`), and all PyTorch checkpoints load strictly via
  `weights_only=True` (`safe_torch_load`). Non-smoke runs prune stale
  frame-cache entries and old staged run dirs (failing closed if `current.json`
  cannot be parsed) while protecting active and rollback run dirs for *all*
  promoted stages and tracks.
- **`--check-retrain-needed` & `--smoke-test`.** `--check-retrain-needed` runs a
  fast pre-GPU trigger check (exiting `0` when retraining is due because of
  `WEATHER_ML_RETRAIN_MAX_DAYS`, a new historical storm event, or
  `>= WEATHER_ML_RETRAIN_MIN_NEW_WET_SAMPLES` new wet live slots, or exiting
  `10` to skip without unloading the local LLM). `--smoke-test` runs a small
  subset with fewer trees and 2 epochs, writing
  `checkpoints/latest_smoke_summary.json` without touching `current.json`,
  `active_summary.json`, or `latest_summary.json`.

### 3. NEXRAD gridding (`trainer/src/grid_nexrad.py`)

Reads raw Level II volume scans for historical events that predate MRMS,
selects strictly causal volume scans (`slot - 10m < scan <= slot`, with
`--allow-nearest-noncausal` override), applies dual-pol clutter/biological
gate filtering (`RHOHV < 0.70` when reflectivity `< 35 dBZ`) plus 3x3 isolated
single-gate speckle removal, and bins column-maximum reflectivity onto the MRMS
0.01-degree grid (within 300 km of the radar, `schema_version=2`). Embeds a
configuration hash (`grid_config_hash`) so domain, radar-site, or QC changes
automatically rebuild stale cached grids.

### 4. Live inference and verification (`trainer/src/infer_live.py`)

Runs on CPU (`CUDA_VISIBLE_DEVICES=""` before torch is imported) on a 10-minute
cadence so it never competes with a local LLM on the GPU. Resolves the active
promoted models per stage and track (`stage1_run_id`, `stage2_run_id`,
`stage2_online_run_id`, emitting `s1:<id>+s2:<id>[+s2on:<id>]@...` when
decoupled) from `checkpoints/current.json` and `checkpoints/active_summary.json`
(falling back to legacy checkpoint paths).
Each run:

1. **Forecast & bounded catch-up** (`select_forecast_targets`): forecasts the
   newest live GOES sequence (`reason: "realtime"` when within `STALE_GOES_MIN`
   = 25 min, otherwise `"catchup"`) plus up to 12 missed 10-minute slots within
   the past 3 hours since the last recorded forecast watermark (for example,
   catching up every missed 10-minute slot automatically after daily training
   releases `train.lock`; `--catchup-minutes` and `--max-catchup-slots` tune
   cold-start or per-run bounds). Records `issue_delay_min`
   (`created_utc - t0_utc`) and `effective_lead_min`
   (`horizon - issue_delay_min`), uses the shared `select_persistence_radar`
   selector for a 10-minute MRMS lag fallback when valid `t0` radar trails GOES
   (anchoring the 30-minute radar trend baseline to `r0_slot - 30m` or
   rate-normalizing, or falling back to direct Stage 1 models & direct
   exceedance classifiers when no valid radar is available), emits canonical
   4-key `stage1` plus hyperlocal 5 km / 25 km `stage1_multiscale` and 9
   calibrated exceedance probabilities (`stage1_prob`, including
   `prob_refl{20,35}_25km_{30,60}` and `prob_precip_site_60`), runs **Two-Track
   Stage 2** on CPU (`track: "online_radar_residual"` when causal radar `r0` is
   valid and `best_online.pt` is promoted, automatically falling back to
   `track: "offline_satellite"` with `fallback_reason: "no_valid_causal_radar"`
   when causal radar is absent, and emitting 4 spatial exceedance probability
   maps `prob_refl{20,35}_p{30,60}`), and stores `persistence_as_issued` and
   causal semi-Lagrangian `advection_as_issued` (at 50 km, 25 km, and 5 km site
   scales) on every forecast in `logs/inference_forecasts.jsonl`. Stage 2
   regression, spatial exceedance probability, and advected baseline grids are
   cached atomically in `cache/live_preds/` (kept 48 h).
2. **Schema guard** separates true schema bugs (`stage1_absent_columns`) from
   normal empty sensor readings (`stage1_nan_columns`); if any expected Stage 1
   column is absent, inference logs a `feature_schema_mismatch` error anomaly
   and skips Stage 1 rather than emitting corrupt predictions (supplying retired
   `doy_sin`/`doy_cos` automatically only for older pre-retirement checkpoints).
3. **Score** every forecast whose t+30 / t+60 MRMS frame now has valid
   reflectivity coverage (partial MRMS slots missing reflectivity are held until
   repaired rather than scored as `0 dBZ`): model vs actual vs
   `persistence_as_issued` and `advection_as_issued` across 50 km, 25 km, and
   5 km site boxes (plus `prob_precip_site_60` once at least 5 of the 6
   `[t0+10m..t0+60m]` slots have valid site radar coverage, deferring `+60`
   finalization for up to a 60-minute grace window past `t0+60m` so MRMS
   catch-up can fill delayed intermediate slots, and omitting
   `prob_precip_site_60` rather than scoring incomplete windows as dry if fewer
   than 5 valid slots exist after the grace period), never substituting fresher
   `mrms[t0]` that arrived after forecast issue time while recording true `t0`
   reflectivity diagnostically.
   Records effective lead time, site errors, Stage 2 `prate_p30` site & full-grid
   precipitation-rate errors (`stage2_prate`), Stage 2 spatial exceedance Brier
   scores (`stage2_prob`: `prob_refl{20,35}_p{30,60}`), pixel-level grid
   contingency counts (`hits`, `misses`, `false_alarms`, `CSI`, `POD`, `FAR` at
   `20` and `35` dBZ), and multi-scale Fractions Skill Score (`FSS` at `4`, `20`,
   and `50` km and `20` and `35` dBZ via `O(H*W)` 2D integral images over the
   common finite pixel domain) in `logs/inference_scores.jsonl`.
4. **Anomalies** to `logs/inference_anomalies.jsonl` (deduplicated per slot, or
   bucketed hourly for run-level errors): stale GOES or MRMS, missing GOES
   sequence, feature-schema mismatch, model errors, non-finite or out-of-range
   predictions, large forecast error (> 15 dBZ), severe false alarms and missed
   storms.
5. **Verification rollup, JSONL archive rotation & run status** to
   `logs/inference_latest_rollup.json` with `status: "ok" | "degraded" | "failed"`
   (exiting non-zero on `"failed"`), `primary_metric_spec`,
   `stage2_experimental` (`false` once `best_online.pt` is active, `true` when
   serving offline-only Stage 2), 24-hour verification windowed by target valid
   time (`target_utc`, `window_basis: "target_utc"`) and all-time rollups across
   overall, wet-only (`>= 20 dBZ`), `by_persistence_lag` (`lag_0m`, `lag_10m`,
   `no_radar`), `by_forecast_reason` (`realtime`, `catchup`), and per-checkpoint
   `active_model_scores` / `scores_by_model_version` blocks so promoted model
   upgrades never blur together. Reports `effective_lead_min` distributions,
   paired MAE/RMSE skill vs persistence and advection (including
   `stage1_site_refl_5km`, `stage1_site_refl_25km`, and `stage2_full_grid_prate`),
   Stage 1 and Stage 2 (`stage2_prob`) Brier skill vs persistence, advection, and
   sample climatology (`brier_skill_vs_climatology`, including `25 km`
   exceedance and `prob_precip_site_60`), pooled site categorical
   (`stage1_site_categorical`) and grid spatial (`stage2_grid_spatial`: pooled
   `CSI`/`POD`/`FAR` and `sum(MSE)/sum(MSE_ref)` multi-scale `FSS` at
   `4`/`20`/`50` km), minimum paired sample skill suppression
   (`min_n_paired_for_skill = 10`), and autocorrelation-safe UTC day-block
   bootstrap 95% confidence intervals (`>= 3` UTC day blocks, `500` resamples).
   Automatically rotates `inference_forecasts.jsonl`,
   `inference_scores.jsonl`, and `inference_anomalies.jsonl` into
   `logs/archive/<stem>_YYYYMM.jsonl` once a file exceeds
   `WEATHER_ML_INFER_LOG_MAX_BYTES` (default 10 MiB) while retaining recent
   active records (`WEATHER_ML_INFER_LOG_KEEP_DAYS`, default 30 days), and reads
   both archived monthly shards and active JSONL files across `rollup()`,
   `score_pending()`, forecast watermarks, and anomaly deduplication so all-time
   rollups and scored-slot tracking never lose rotated history.

Feature row construction, Stage 1 bundle prediction and the U-Net architecture
are imported from `train_weather.py`, so inference cannot drift from training.

### 5. Scheduling, GPU handoff and alerts (`trainer/src/*.ps1`, `trainer/src/notify.py`, `trainer/tasks/`)

- `run_daily_training.ps1` (daily 05:00; `-ForceRetrain` and `-EvalConfirmation`
  switches): takes an atomic `CreateNew` PID-stamped `cache/train.lock` heartbeat
  (refreshed throughout training), checks the data root, runs
  `train_weather.py --check-retrain-needed` *before* touching LM Studio (skipping
  cleanly without unloading the local LLM when no weekly/storm/wet-sample trigger
  has fired), persists `cache/lmstudio_restore.json` before unloading LM Studio
  models when training proceeds, runs `grid_nexrad.py` and `train_weather.py`,
  reloads the recorded models in `finally` (falling back to
  `WEATHER_ML_LMSTUDIO_FALLBACK_MODEL`), and propagates non-zero exit codes
  cleanly to Task Scheduler. Set `WEATHER_ML_LMSTUDIO_SCHEDULE=1` to unload
  every morning immediately after the training lock is taken (including skip
  days and early errors) and to restore the model in `finally` only when the
  run ends inside the overnight window.
- `run_hourly_inference.ps1` (every 10 min starting at `00:07`, aligned ~90 s
  after the `:05:30` collector cycle; filename and `WeatherML-HourlyInfer` task
  name retained for in-place re-registration):
  verifies the owner PID on `train.lock` (recovering LM Studio and clearing
  orphaned locks immediately if the training process died), checks the data
  root, and streams unbuffered `infer_live.py` output on CPU. Hourly inference
  does not use the LLM.
- `watchdog_training_lock.ps1` (every 15 min): inspects `cache/train.lock` and
  `cache/lmstudio_restore.json`; if daily training was terminated externally,
  reloads LM Studio and clears the orphaned lock within 15 minutes (re-verifying
  lock ownership immediately before deletion). With the overnight schedule flag
  on, recovery reloads the model only inside the overnight window and otherwise
  just clears the lock and manifest.
- `run_lmstudio_night.ps1` (daily 22:00, `WeatherML-LMStudioNight`): no-op
  unless `WEATHER_ML_LMSTUDIO_SCHEDULE=1`. Inside the overnight window it
  ensures the LM Studio server is running without changing bind/port, then
  loads `WEATHER_ML_LMSTUDIO_FALLBACK_MODEL` (default `google/gemma-4-12b-qat`)
  with no TTL. It skips when the training lock is held, when a delayed start
  falls outside the window, and when the model is already loaded. Daytime
  on-demand loading is left to LM Studio JIT with an idle TTL configured on
  the host.
- `notify.py`: stdlib-only helper writing atomic `logs/heartbeat_<component>.json`
  files and delivering optional failure/recovery alerts via HTTP (`ntfy` or JSON
  webhooks, redacting local/UNC paths and stripping bearer headers across
  cross-origin redirects) and/or MQTT (with optional TLS and `*_FILE` secrets).
- `tasks/run_hidden.py` is the windowless launcher for those wrappers. Task
  Scheduler starts it with the venv `pythonw.exe`; it runs PowerShell with
  `CREATE_NO_WINDOW`, returns the script exit code, and puts the process tree
  in a job object so stopping the task kills the children. The tasks stay on
  an Interactive logon so the wrappers can read the mapped data share and the
  user profile (Git, uv, LM Studio).
- `tasks/register_tasks.ps1` registers `WeatherML-DailyTrain`,
  `WeatherML-HourlyInfer` (10-minute repetition at `:07`), `WeatherML-LockWatchdog`,
  and `WeatherML-LMStudioNight` (22:00) as Windows scheduled tasks through that
  launcher. Re-run it after upgrades so a later registration keeps the
  windowless action.

## Repository structure

```text
.
|-- README.md
|-- AGENTS.md
|-- .env.example                 # pointer to the component .env.example files
|-- .gitignore
|-- .githooks/
|   `-- pre-commit               # runs scripts/privacy_check.py --staged
|-- docs/
|   |-- data-contract.md         # collector <-> trainer file layout & schema_version=1/2 contracts
|   `-- acars-wx-logger.md       # ACARS/VDL2 weather logger design, schema, setup
|-- scripts/
|   |-- regression_test.py       # deterministic unit + synthetic end-to-end tests
|   |-- test_acars_wx_logger.py  # synthetic tests for the ACARS/VDL2 weather logger
|   |-- test_privacy_check.py    # positive/negative tests for the privacy checker
|   |-- run_regression_without_git.py  # CI helper: deploy regression with git off PATH
|   `-- privacy_check.py         # cross-platform privacy & sanitization audit
|-- collector/
|   |-- collector.py             # live | backfill | mrms-backfill | discover-storms | hrit-ingest | healthcheck
|   |-- hrit_ingest.py           # schema_version=2 lossless GOES packing, SatDump HRIT ingest & CMI comparison
|   |-- goes_align.py            # GOES-R PUG geostationary projection math (mirrored with trainer)
|   |-- discover_storms.py       # resumable MRMS storm discovery & season/regime stratification
|   |-- acars_wx_logger.py       # ACARS/VDL2 weather observations -> live/YYYY/MM/DD/acars_wx.jsonl
|   |-- systemd/                 # unit template for the ACARS/VDL2 weather logger
|   |-- gap_backfill.py          # repair live-data gaps & partial MRMS slots for a window
|   |-- requirements.lock.txt    # pinned Python 3.12 collector dependencies
|   |-- Dockerfile
|   |-- docker-compose.yml
|   |-- events.example.json      # template copied to git-ignored events.json
|   `-- .env.example
`-- trainer/
    |-- requirements.lock.txt    # exact package versions from the training host
    |-- .env.example
    |-- src/
    |   |-- wm_config.py         # loads .env; paths, site, domain, grid, radar site
    |   |-- wm_data.py           # discovery, schema_version=2 GOES + radar caches, stratified splits
    |   |-- wm_features.py       # shared train/serve ASOS, MQTT, GOES ABI & radar/motion features
    |   |-- wm_stage1.py         # Stage 1 LightGBM models, Platt calibration & regime/source metrics
    |   |-- wm_stage2.py         # Stage 2 Two-Track 2D U-Net & multi-scale Soft-FSS loss
    |   |-- wm_promote.py        # primary scorecard, paired bootstrap gate & atomic promotion
    |   |-- train_weather.py     # CLI entrypoint & backwards-compatible re-export hub
    |   |-- goes_align.py        # GOES-R PUG geostationary fixed-grid alignment LUT
    |   |-- advection.py         # pure-NumPy semi-Lagrangian radar advection baseline
    |   |-- infer_live.py        # 10-min CPU forecast + catch-up, verification, rollup & log rotation
    |   |-- grid_nexrad.py       # causal Level II -> MRMS grid with dual-pol/speckle QC & config hash
    |   |-- notify.py            # atomic heartbeats + optional HTTP/MQTT failure alerts
    |   |-- verify_env.py        # environment and sample-data check
    |   |-- load_env.ps1         # .env loader + shared lock/LM Studio recovery helpers
    |   |-- run_daily_training.ps1
    |   |-- run_hourly_inference.ps1
    |   |-- run_lmstudio_night.ps1
    |   `-- watchdog_training_lock.ps1
    |-- tests/                   # pytest suite for split/benchmark/promotion invariants
    `-- tasks/
        |-- register_tasks.ps1   # Windows scheduled task registration
        `-- run_hidden.py        # windowless pythonw launcher for those tasks
```

## Configuration and secrets

Deployment-specific values are **not** in the code. Copy the example files and
fill them in:

- `collector/.env.example` -> `collector/.env`: domain bounds, site
  coordinates, ASOS station list, NEXRAD site, LibreWXR URL, MQTT broker and
  credentials, healthcheck thresholds, optional storm-discovery parameters,
  optional notification URL/topics, and host data directory.
- `collector/events.example.json` -> `collector/events.json`: curated
  historical event catalog for `backfill` and `mrms-backfill` (bind-mounted
  read-only into the backfill containers and merged automatically with
  `historical/discovered_events.json` when present).
- `trainer/.env.example` -> `trainer/.env` (or `.env` at the repo root):
  working directory, optional log directory override (`WEATHER_ML_LOGS`), data
  root and fallback, site coordinates and box size, domain bounds, optional grid
  overrides, optional fixed benchmark and confirmation group lists
  (`WEATHER_ML_BENCHMARK_GROUPS`, `WEATHER_ML_CONFIRMATION_GROUPS`), NEXRAD site,
  Python path, LM Studio fallback model, optional overnight LM Studio schedule
  (`WEATHER_ML_LMSTUDIO_SCHEDULE`, `WEATHER_ML_LMSTUDIO_NIGHT_START`,
  `WEATHER_ML_LMSTUDIO_NIGHT_END`), optional GOES RAM / SSD frame-cache
  bounds, optional retrain trigger thresholds (`WEATHER_ML_RETRAIN_*`), and
  optional HTTP/MQTT alert & heartbeat settings.

`.env` files, `collector/events.json`, and `.privacy-denylist` are git-ignored.
Never commit credentials, coordinates, aircraft positions from a local receiver,
local storm catalogs, internal addresses or hostnames. Test fixtures that need
coordinates must use invented open-ocean positions and mark those lines with
`privacy-check: synthetic`.

Enable the pre-commit privacy hook locally with:

```bash
git config core.hooksPath .githooks
python scripts/privacy_check.py
python scripts/test_privacy_check.py
```

Git-backed privacy tests skip with `skipped: git unavailable` when `git` is
missing, so collector and trainer regression gates can run on hosts without
git. CI sets `WEATHER_ML_REQUIRE_GIT_TESTS=1` so those cases cannot skip there.

To catch deployment-specific strings that should never be committed (home
coordinates, hostnames, addresses), copy extra literals or `re:` patterns into
a local `.privacy-denylist` file at the repo root. The checker loads that file
when it is present and ignores it when it is absent. Do not commit the denylist
or put real values in tracked files. Example of the file format only:

```text
# one literal or regular expression per line
example-host.lan
re:lab-\d+-host
```

## Quick start

### Collector (Docker host with access to the data share)

```bash
cd collector
cp .env.example .env                 # fill in domain, stations, MQTT, etc.
cp events.example.json events.json   # fill in your curated historical event windows
docker compose build
docker compose up -d weather-live
# optional: auto-discover season/regime-stratified MRMS storm events (2020-10-15+)
docker compose run --rm weather-storm-discover
# one-shot historical backfills (gated behind the 'backfill' Compose profile)
docker compose run --rm weather-backfill
docker compose run --rm weather-mrms-backfill
# repair a gap in live data (UTC)
docker compose run --rm weather-live \
  python /app/gap_backfill.py --start 2026-01-01T08:00 --end 2026-01-01T15:00
```

### Trainer (Windows GPU host, or any machine with the dependencies)

```powershell
cd trainer
py -3.12 -m venv .venv          # or: uv venv --python 3.12 .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
copy .env.example .env          # fill in site, domain and data root
.\.venv\Scripts\python.exe src\verify_env.py
.\.venv\Scripts\python.exe src\train_weather.py --smoke-test
.\src\run_daily_training.ps1
.\.venv\Scripts\python.exe src\infer_live.py
```

PyTorch in the lock file is the CUDA 12.6 build (`+cu126`); install it from the
PyTorch CUDA wheel index if pip cannot find it.

Register the schedules (optional; **re-run after upgrading** if an older task
was registered at `:04` so `WeatherML-HourlyInfer` moves to `:07`, ~90 s after
the `:05:30` collector cycle start—slower collector cycles finishing after `:07`
are picked up automatically by the next cycle's `catchup` pass). Registration
uses `trainer/.venv` or a repo-root `.venv` `pythonw.exe` and
`trainer/tasks/run_hidden.py`, so the Interactive tasks do not flash a console
and a later re-run keeps that windowless action:

```powershell
powershell -ExecutionPolicy Bypass -File trainer\tasks\register_tasks.ps1
```

When deploying or upgrading `acars-wx-logger.service` on an SDR host, also:
1. Pre-seed and verify the collector/storage host's SSH host key in the service
   user's `~/.ssh/known_hosts` (`StrictHostKeyChecking=yes` is enforced by
   default).
2. Confirm `ACARS_WX_STATE` (and any local `ACARS_WX_DATA_ROOT`) resides under
   `/var/lib/acars-wx-logger`, `/mnt/weather-ml`, or `/data`, or add a
   `ReadWritePaths=` systemd drop-in (`sudo systemctl edit acars-wx-logger`)
   before restarting under `ProtectSystem=strict`.

### Testing & verification

Run the deterministic regression, pytest, ACARS, and privacy test suites from the
repository root:

```bash
python scripts/privacy_check.py
python scripts/test_privacy_check.py
python scripts/test_acars_wx_logger.py
python scripts/regression_test.py
python scripts/run_regression_without_git.py
python -m pytest trainer/tests -q
```

## Roadmap

Next milestones for improving skill over persistence and advection:

- Expanding the historical storm archive (50-100+ discovered and backfilled
  convective/winter events across all four seasons).
- Parallel live SatDump HRIT downlink overlap testing against AWS CMI via
  `hrit_ingest.py` (`compare_hrit_vs_cmi_pair`) ahead of local SDR cutover.
- Thermodynamic profile features from logged aircraft observations
  (`acars_wx.jsonl`) and optional environmental instability indices.

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See `LICENSE` for
the full terms, including the "AS IS" warranty disclaimer and limitation of
liability.

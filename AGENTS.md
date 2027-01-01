# AGENTS.md

Instructions for AI coding agents (Claude Code, Cursor, Codex, etc.) working in this repository.

## Layout and component boundaries

- `collector/` runs in Docker on the collection host. `collector.py` has six modes:
  `live`, `backfill`, `mrms-backfill`, `discover-storms`, `hrit-ingest`, and
  `healthcheck` (backed by `discover_storms.py` and `hrit_ingest.py`).
  `gap_backfill.py` repairs live-data gaps, and `acars_wx_logger.py` logs optional
  ACARS/VDL2 aircraft weather observations. They write flat files to the data root
  (`historical/`, `live/YYYY/MM/DD/`).
- `trainer/` runs on the GPU host. `trainer/src/wm_config.py` loads `.env` and owns all
  paths, site coordinates, domain bounds, grid geometry and the NEXRAD site ID.
- `trainer/src/train_weather.py` is the CLI entrypoint and backwards-compatible
  re-export hub for `wm_data.py`, `wm_features.py`, `wm_stage1.py`, `wm_stage2.py`,
  and `wm_promote.py` (Stage 1 LightGBM and Two-Track Stage 2 PyTorch U-Net, paired
  with `advection.py` and `notify.py`).
- `trainer/src/infer_live.py` imports feature code, `build_unet()`, and shared
  constants from `train_weather.py`. Keep that shared path intact so inference
  matches training.
- `trainer/src/grid_nexrad.py` grids Level II scans for pre-MRMS events.
- `trainer/src/run_daily_training.ps1`, `run_hourly_inference.ps1`,
  `watchdog_training_lock.ps1`, and `run_lmstudio_night.ps1` are the scheduled
  wrappers; all dot-source `load_env.ps1`. `trainer/tasks/register_tasks.ps1`
  starts them through `trainer/tasks/run_hidden.py` and the venv `pythonw.exe`
  so Interactive Task Scheduler runs do not flash a console.
  `WEATHER_ML_LMSTUDIO_SCHEDULE=1` keeps the LM Studio model loaded only during
  the overnight window (defaults 22:00–05:00); when the flag is unset, training
  still unloads LM Studio only for a retrain and reloads it afterwards.
- The collector and trainer communicate through the data-root file layout
  (`docs/data-contract.md`; `trainer/src/goes_align.py` loads shared GOES-R
  projection math from `collector/goes_align.py`). If you change file names or
  formats on one side, update the other side, `docs/data-contract.md`, and the README.

## Privacy and sanitization (hard rules)

This repository is meant to be public. Never commit:

- Coordinates or domain bounds of the deployment site, station IDs, radar site IDs tied
  to the deployment, or town/county names that locate it.
- Internal or public IP addresses, MAC addresses, internal hostnames, usernames, or
  absolute paths containing a username.
- API keys, tokens, passwords, MQTT credentials, webhook URLs, or `.env` files.
- Datasets, collected data, logs, checkpoints or model weights.

Put deployment values in `.env` (git-ignored) and add the variable with a placeholder to
the relevant `.env.example`. Use generic names in code and docs: `site`, `data root`,
`gpu-trainer`, `nas`, `mqtt-broker`, `KXXX`, `YOUR_STATION_LAT`.

Before finishing, audit the tree:

```bash
python scripts/privacy_check.py
python scripts/test_privacy_check.py
# Deploy regression hosts may lack git; privacy git cases then skip unless
# WEATHER_ML_REQUIRE_GIT_TESTS=1 is set (CI).
git grep -n -I -E '172\.20\.|192\.168\.|\b10\.[0-9]+\.[0-9]+\.[0-9]+' -- .
git grep -n -I -E '([0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}' -- .
git grep -n -I -i -E 'password|token|secret|api_key|bearer ' -- .
```

Review every hit; placeholders such as `YOUR_MQTT_PASSWORD` in `.env.example` are fine.
Coordinate-bearing synthetic fixtures must use invented positions far from any
deployment site and mark those lines with `privacy-check: synthetic`.
An optional git-ignored `.privacy-denylist` at the repo root can list extra
local literals or `re:` patterns; never commit that file or its real values.
Enable the pre-commit hook with `git config core.hooksPath .githooks`.

## Checks

```bash
# syntax
python -m py_compile scripts/*.py collector/*.py trainer/src/*.py trainer/tasks/*.py

# automated unit, synthetic end-to-end, ACARS, and privacy test suites
python scripts/test_privacy_check.py
python scripts/test_acars_wx_logger.py
python scripts/regression_test.py
python scripts/run_regression_without_git.py
python -m pytest trainer/tests -q

# collector config: import fails clearly if required settings are missing
cd collector && cp .env.example .env   # fill placeholders with numeric test values first
python -c "import collector"
docker compose config >/dev/null

# trainer (against local data root)
cd trainer
python src/verify_env.py
python src/train_weather.py --smoke-test
python src/infer_live.py --backfill-score-recent
```

For ML or scoring behavior changes, run the full `scripts/regression_test.py` and
`pytest trainer/tests` suites; when testing against a copy of real data, also run
the smoke test and one inference pass and compare `latest_summary.json` and
`inference_latest_rollup.json` before and after.

## Conventions

- Python 3.12. Keep dependencies pinned and sorted in `trainer/requirements.lock.txt`
  and `collector/requirements.lock.txt` when they change.
- Keep writes atomic (temp file + `os.replace`), as the existing code does.
- Keep live inference on CPU; do not let it use the GPU that serves the local LLM.
- Always report the persistence and semi-Lagrangian advection baselines next to
  model metrics.
- Do not rename feature columns or output keys casually: saved Stage 1 models and
  `feature_columns.json` depend on them.
- Update `README.md` (and `docs/data-contract.md` when schemas change) when behavior,
  configuration or the data layout changes.

## Commit hygiene

- Small, focused commits with imperative messages.
- Run the privacy audit and `git status` before committing; confirm no ignored data,
  logs, checkpoints or `.env` files are staged (`git status --ignored`).
- Do not commit generated output, and do not add remotes or push unless asked.

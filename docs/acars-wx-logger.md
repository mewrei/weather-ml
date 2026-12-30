# ACARS / VDL Mode 2 weather logger

`collector/acars_wx_logger.py` logs weather observations carried by aircraft
datalink messages (ACARS and VDL Mode 2) into the same daily flat-file layout
the collector uses:

```text
<data root>/live/YYYY/MM/DD/acars_wx.jsonl      # UTC day, same convention as local_station.jsonl
```

Aircraft climbing, cruising and descending report position, altitude, outside
air temperature and wind. These reports fill the vertical gap between surface
stations and satellite cloud tops, for example the warm layer aloft that decides
freezing rain versus sleet versus snow, or mid-level winds that drive shear.
The logger only **records** these observations; nothing in the training or
inference feature set reads them yet.

It is standard-library Python (3.9+) and Apache-2.0 licensed like the rest of
the repository.

## Data flow

```text
  RTL-SDR (VHF ACARS)  -> acarsdec  --UDP JSON--> \
                                                  ACARS hub (e.g. ACARS Hub) -> SQLite messages.db
  RTL-SDR (VDL Mode 2) -> dumpvdl2 --ZMQ/UDP---> /            (DB_SAVEALL=true)
                                                                   | read-only, by row id
                                                                   v
                                                     acars_wx_logger.py (systemd service)
                                                                   | weather frames only
                                                                   v
                                     <data root>/live/YYYY/MM/DD/acars_wx.jsonl
```

The logger reads the hub's SQLite database **read-only** instead of tapping the
decoders' UDP feeds. The decoders keep sending to the hub exactly as before, so
nothing in the SDR stack has to change, and the database acts as a durable
buffer: the logger stores the last hub row id it processed in a state file, so
after a restart, a hub restart or an unreachable data share it catches up from
where it stopped. Writes are de-duplicated by hub row id, so a retry after a
partial failure never duplicates a line.

### SDR host wiring (reference deployment)

- `acarsdec` decodes North American VHF ACARS channels and sends JSON to its
  local bridge, which forwards UDP JSON to the hub (hub port 5550).
- `dumpvdl2` decodes US VDL Mode 2 channels and publishes JSON over ZMQ; its
  bridge forwards UDP JSON to the hub (hub port 5555).
- The hub stores every message (`DB_SAVEALL=true`) in `messages.db` (SQLite,
  WAL mode) in its data volume.
- The hub database lives on the SDR host, while the data root is an NFS share
  mounted on the collector host. The collector host cannot log in to the SDR
  host, but the SDR host can log in to the collector host over SSH, so the
  logger runs as a systemd service on the SDR host and appends through SSH
  (`--ssh-target`). Where the data root is mounted locally, use
  `--data-root` instead.
- The SDR stack configuration is not part of this repository and is not a git
  repository; the logger does not modify it.

### Example SDR feed configuration

An external SDR compose stack (for example `sdr-stack/acars/docker-compose.yml`)
typically runs three containers:

| Container | Image | Role |
|-----------|-------|------|
| `acarshub` | `ghcr.io/sdr-enthusiasts/docker-acarshub:latest` | Web UI on `YOUR_ACARSHUB_PORT`. Data volume `./acars_data` mounted at `/run/acars`, which holds `messages.db`. |
| `acarsdec` | `ghcr.io/sdr-enthusiasts/docker-acarsdec:latest` | VHF ACARS decoder on an RTL-SDR (`YOUR_ACARS_RTL_SERIAL`). |
| `dumpvdl2` | `ghcr.io/sdr-enthusiasts/docker-dumpvdl2:latest` | VDL Mode 2 decoder on a second RTL-SDR (`YOUR_VDL2_RTL_SERIAL`). |

Hub environment in that compose file:

```text
ENABLE_ACARS=true
ENABLE_VDLM=external
VDLM_CONNECTIONS=udp
ACARS_CONNECTIONS=udp
```

`DB_SAVEALL=true` is set in the running hub container (the image default), so
every stored frame is kept in the `messages` table.

`acarsdec` environment example:

```text
RTL_SERIAL=YOUR_ACARS_RTL_SERIAL
FREQUENCIES=130.025;130.450;131.125;131.550;131.725
GAIN=-10
PPM=0
OUTPUT_SERVER=acarshub
OUTPUT_SERVER_PORT=5550
OUTPUT_SERVER_MODE=udp
MODE=J
```

`dumpvdl2` environment example:

```text
RTL_SERIAL=YOUR_VDL2_RTL_SERIAL
FREQUENCIES=136.650 136.725 136.775 136.800 136.975
GAIN=29.7
PPM=0
AB_DESTINATION=acarshub
AB_DESTINATION_PORT=5555
AB_DESTINATION_PROTOCOL=udp
```

Point `--db` (or `ACARS_WX_DB` in `/etc/default/acars-wx-logger`) at the hub's
`messages.db` file and run `collector/acars_wx_logger.py` from the SDR host
checkout of this repository.

### Why this is not a collector compose service

`collector/docker-compose.yml` only runs `weather-live` (plus optional backfill
profiles). When the hub database lives on a separate SDR host and the collector
host does not initiate inbound SSH to the SDR host, a container on the collector
host cannot read new frames directly. Running the logger as a `systemd` service
on the SDR host lets it read `messages.db` locally and write either to a local
mount or over outbound SSH.

If you use an automated pull-based deploy script on the SDR host, compare the
content hashes of `collector/acars_wx_logger.py` and
`collector/systemd/acars-wx-logger.service` after fast-forwarding the checkout:
re-render `SDR_USER` and `REPO_DIR` (`systemctl daemon-reload`) when the unit
template changes, and restart `acars-wx-logger.service` when either file
changes.

## Running

```bash
# one pass (also how the first backfill of everything already in the hub DB is done)
python3 collector/acars_wx_logger.py \
  --db /path/to/hub/messages.db \
  --ssh-target collector-host --remote-data-root /mnt/weather-ml \
  --state ~/.local/state/acars-wx-logger/state.json --once

# continuous (poll every 30 s)
python3 collector/acars_wx_logger.py \
  --db /path/to/hub/messages.db --data-root /data \
  --state ./acars-wx-logger-state.json --interval 30

# inspect what would be logged, without writing anything
python3 collector/acars_wx_logger.py --db /path/to/hub/messages.db --dry-run
```

Settings can also come from environment variables: `ACARS_WX_DB`,
`ACARS_WX_DATA_ROOT`, `ACARS_WX_SSH_TARGET`, `ACARS_WX_REMOTE_DATA_ROOT`,
`ACARS_WX_REMOTE_COMMAND`, `ACARS_WX_SSH_STRICT_HOST_KEY`,
`ACARS_WX_STATE`, `ACARS_WX_INTERVAL`.

### Hardening SSH appends (`acars_remote_append.py`)

When writing over `--ssh-target`, restrict the dedicated SSH key on the
collector/storage host with `authorized_keys` `command="...",restrict` pointing
at `collector/acars_remote_append.py` (which validates that every target path
resolves strictly inside `<data root>/live/YYYY/MM/DD/acars_wx.jsonl`):

```text
command="/usr/bin/python3 /opt/weather-ml/collector/acars_remote_append.py /mnt/weather-ml",restrict ssh-ed25519 AAAA...
```

Then set `ACARS_WX_REMOTE_COMMAND=forced` (or `--remote-command forced`) on the
SDR host so `acars_wx_logger.py` streams validated JSON records on stdin without
needing `python3 -c` shell access. `StrictHostKeyChecking=yes` is enforced by
default: **before starting or upgrading the service**, verify and pre-seed the
collector/storage host's SSH host key in the service user's `~/.ssh/known_hosts`
(for example, `sudo -u SDR_USER ssh -o StrictHostKeyChecking=accept-new collector-host true`
after verifying the host fingerprint, or set `ACARS_WX_SSH_STRICT_HOST_KEY=accept-new`
for one-time TOFU provisioning).

### systemd unit (SDR host)

`collector/systemd/acars-wx-logger.service`:

```ini
[Unit]
Description=ACARS/VDL2 weather observation logger (weather-ml)
After=network-online.target docker.service
Wants=network-online.target

[Service]
Type=simple
User=SDR_USER
EnvironmentFile=-/etc/default/acars-wx-logger
ExecStart=/usr/bin/python3 REPO_DIR/collector/acars_wx_logger.py
Restart=always
RestartSec=15
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectKernelTunables=true
ProtectKernelModules=true
ProtectControlGroups=true
RestrictSUIDSGID=true
LockPersonality=true
CapabilityBoundingSet=
RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6
StateDirectory=acars-wx-logger
# Grant write access to the state directory and optional local data roots (- prefix ignores missing paths).
# For custom ACARS_WX_STATE / ACARS_WX_DATA_ROOT paths outside these defaults, add a systemd drop-in:
#   sudo systemctl edit acars-wx-logger   ->   [Service] / ReadWritePaths=/your/custom/path
ReadWritePaths=/var/lib/acars-wx-logger -/mnt/weather-ml -/data

[Install]
WantedBy=multi-user.target
```

`/etc/default/acars-wx-logger` holds the deployment paths:

```bash
ACARS_WX_DB=/path/to/hub/messages.db
ACARS_WX_SSH_TARGET=collector-host
ACARS_WX_REMOTE_DATA_ROOT=/mnt/weather-ml
ACARS_WX_REMOTE_COMMAND=forced
ACARS_WX_STATE=/var/lib/acars-wx-logger/state.json
ACARS_WX_INTERVAL=30
```

Before reloading an existing installation onto `ProtectSystem=strict`, confirm
that `ACARS_WX_STATE` (and any local `ACARS_WX_DATA_ROOT`) lives under
`/var/lib/acars-wx-logger`, `/mnt/weather-ml`, or `/data`—or add a
`ReadWritePaths=` override via `sudo systemctl edit acars-wx-logger` so state
saves are not blocked by the read-only filesystem sandbox:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now acars-wx-logger
journalctl -u acars-wx-logger -f
```

Transient errors (hub database locked, SSH failure, NFS share unavailable) are
logged and retried with exponential backoff up to 10 minutes; the state file is
only advanced after the output has been written.

## Which frames are logged

A frame is logged when a format parser recognises it **and** it carries at
least one weather element (temperature, dewpoint, wind, turbulence or icing),
or it is METAR/SPECI, TAF or PIREP/AIREP text. Position-only reports, weather
requests (for example label 5U requests), ATC and maintenance traffic are
skipped. Every logged line keeps the complete hub row in `raw`, so formats can
be re-parsed later without data loss.

| `wx_type` | Formats recognised |
|-----------|--------------------|
| `amdar` | AMDAR-style H1 reports: compact `ABS`/`SB0`/`EB0` fixed-width lines and readable `++` profile lines (one observation per line, all kept in `observations`) |
| `pos_wx` | Position reports with temperature/wind: label 15 `(2` reports, label 16 `AUTPOS`, label 21 `POSN` and label 22 reports, label 32 `P,` CSV reports, H1 `POSN` reports |
| `wx_report` | Airbus ACMS `WX02` weather reports (REP281/REP286), Delta `239` reports, `WEATHER/POSITION REPORT` text |
| `metar`, `taf`, `pirep` | Plain-text METAR/SPECI, TAF and PIREP/AIREP |

Airline formats are not standardised; field interpretations follow public
decoding notes (airframes.io message documentation and decoders). Treat parsed
values as best-effort and use `raw` to verify.

## JSONL schema

One JSON object per logged frame:

| Field | Meaning |
|-------|---------|
| `ts_utc` | Hub receive time, ISO-8601 UTC with milliseconds and `Z` suffix |
| `source` | `"acars"` or `"vdl2"` |
| `freq_mhz` | Channel frequency in MHz, or null |
| `flight`, `tail`, `icao_hex`, `label`, `block_id`, `msgno` | As decoded, null when absent |
| `wx_type` | See table above |
| `parsed` | First observation: `lat`, `lon`, `alt_ft`, `flight_level`, `temp_c`, `dewpoint_c`, `wind_dir_deg`, `wind_kt`, `turbulence`, `icing`, `station_icao` (null when not present) |
| `observations` | All observations in the frame (profiles have several), same fields as `parsed` |
| `hub_row_id` | Row id in the hub database, used for de-duplication |
| `raw` | The complete hub row, including `msg_text` and any `libacars` decode |

The same report is often received twice (for example label 21 and label 22
pairs, or the same downlink on two channels). Each reception is logged as its
own line with its own `hub_row_id`; de-duplicate downstream by content if
needed.

## Tests

```bash
python3 scripts/test_acars_wx_logger.py
python3 scripts/regression_test.py --collector-only   # includes the logger tests
```

Parser fixtures use invented open-ocean positions and placeholder fix names
(`FIXAA`, `FIXAB`, …). Do not paste receiver logs or local navigation fixes
into the repository.

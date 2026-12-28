#!/usr/bin/env python
"""Best-effort failure notifications and dead-man's-switch heartbeats for weather-ML trainer & inference.

Uses only the Python 3.12 standard library (with optional paho-mqtt fast path if installed) and loads .env
without requiring site/grid variables, so wrapper failures (missing .env, unreachable data share, crashed
training, or orphaned train.lock recovery) can still record heartbeats and send alerts.

Supported transports (configured via environment / .env):
  - Local atomic heartbeat JSON: <WEATHER_ML_ROOT>/logs/heartbeat_<component>.json (always written)
  - HTTP ntfy or JSON webhook:   WEATHER_ML_NOTIFY_URL (+ optional WEATHER_ML_NOTIFY_TOKEN, WEATHER_ML_NOTIFY_FORMAT)
  - MQTT v3.1.1 publish:         WEATHER_ML_MQTT_HOST (or MQTT_HOST) + WEATHER_ML_ALERT_TOPIC / WEATHER_ML_HEARTBEAT_TOPIC
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

SRC_DIR = Path(__file__).resolve().parent
TRAINER_DIR = SRC_DIR.parent
REPO_DIR = TRAINER_DIR.parent
UA = {"User-Agent": "weather-ml-trainer/1.0"}


def _load_env_file() -> Path | None:
    candidates: list[Path] = []
    explicit = os.environ.get("WEATHER_ML_ENV_FILE")
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend([TRAINER_DIR / ".env", REPO_DIR / ".env"])
    for p in candidates:
        try:
            if not p.is_file():
                continue
        except OSError:
            continue
        for raw in p.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.lower().startswith("export "):
                line = line[7:].strip()
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            os.environ.setdefault(key, val)
        return p
    return None


def _env(name: str, default: str = "") -> str:
    v = os.environ.get(name)
    return default if v is None or v.strip() == "" else v.strip()


def _logs_dir() -> Path:
    _load_env_file()
    explicit_logs = _env("WEATHER_ML_LOGS")
    if explicit_logs:
        return Path(explicit_logs).expanduser()
    root = Path(_env("WEATHER_ML_ROOT", str(TRAINER_DIR))).expanduser()
    return root / "logs"


def _utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _os_replace_retry(src: Path, dst: Path, retries: int = 5, delay_s: float = 0.05) -> None:
    last_err: OSError | None = None
    for attempt in range(max(1, retries)):
        try:
            os.replace(src, dst)
            return
        except OSError as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(delay_s * (2 ** attempt))
    try:
        src.unlink(missing_ok=True)
    except OSError:
        pass
    if last_err is not None:
        raise last_err


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    _os_replace_retry(tmp, path)


def _mqtt_encode_remaining_len(n: int) -> bytes:
    out = bytearray()
    while True:
        digit = n % 128
        n //= 128
        if n > 0:
            digit |= 0x80
        out.append(digit)
        if n == 0:
            break
    return bytes(out)


def _mqtt_utf8(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("!H", len(b)) + b


def _publish_mqtt_stdlib(
    host: str,
    port: int,
    topic: str,
    payload_bytes: bytes,
    *,
    retain: bool = False,
    auth: tuple[str, str] | None = None,
    client_id: str = "weather-ml-trainer",
    timeout: float = 4.0,
) -> bool:
    """Minimal pure-stdlib MQTT v3.1.1 QoS-0 publisher so trainer requires no extra MQTT package."""
    flags = 0x02  # CleanSession
    body = bytearray(_mqtt_utf8(client_id))
    if auth and auth[0]:
        flags |= 0x80
        body.extend(_mqtt_utf8(auth[0]))
        if auth[1]:
            flags |= 0x40
            body.extend(_mqtt_utf8(auth[1]))
    var_hdr = b"\x00\x04MQTT\x04" + bytes([flags]) + struct.pack("!H", 15)
    connect_rem = var_hdr + bytes(body)
    connect_pkt = b"\x10" + _mqtt_encode_remaining_len(len(connect_rem)) + connect_rem

    pub_hdr_byte = 0x31 if retain else 0x30
    pub_rem = _mqtt_utf8(topic) + payload_bytes
    publish_pkt = bytes([pub_hdr_byte]) + _mqtt_encode_remaining_len(len(pub_rem)) + pub_rem
    disconnect_pkt = b"\xe0\x00"

    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(connect_pkt)
        connack = sock.recv(4)
        if len(connack) < 4 or connack[0] != 0x20 or connack[3] != 0x00:
            return False
        sock.sendall(publish_pkt)
        sock.sendall(disconnect_pkt)
    return True


def publish_mqtt(topic: str, payload: dict, *, retain: bool = False) -> bool:
    _load_env_file()
    host = _env("WEATHER_ML_MQTT_HOST") or _env("MQTT_HOST")
    if not host or not topic:
        return False
    try:
        port = int(_env("WEATHER_ML_MQTT_PORT") or _env("MQTT_PORT") or "1883")
    except ValueError:
        port = 1883
    user = _env("WEATHER_ML_MQTT_USERNAME") or _env("MQTT_USERNAME")
    pw = _env("WEATHER_ML_MQTT_PASSWORD") or _env("MQTT_PASSWORD")
    raw = json.dumps(payload, default=str).encode("utf-8")
    try:
        import paho.mqtt.publish as paho_publish  # optional fast path

        auth_dict = {"username": user, "password": pw} if user else None
        paho_publish.single(
            topic,
            payload=raw.decode("utf-8"),
            qos=0,
            retain=retain,
            hostname=host,
            port=port,
            client_id=f"weather-ml-trainer-{os.getpid()}",
            keepalive=10,
            auth=auth_dict,
        )
        return True
    except ImportError:
        pass
    except Exception:
        return False
    try:
        return _publish_mqtt_stdlib(
            host,
            port,
            topic,
            raw,
            retain=retain,
            auth=(user, pw) if user else None,
            client_id=f"weather-ml-trainer-{os.getpid()}",
        )
    except Exception:
        return False


def _resolve_topic(env_name: str, default_prefix: str, component: str) -> str:
    configured = _env(env_name)
    if not configured:
        return f"{default_prefix}/{component}"
    if configured.endswith("/"):
        return f"{configured}{component}"
    return configured


def record_heartbeat(
    component: str,
    status: str = "ok",
    exit_code: int | None = None,
    details: dict | None = None,
) -> Path | None:
    """Write atomic logs/heartbeat_<component>.json and publish optional retained MQTT heartbeat."""
    _load_env_file()
    safe_comp = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in (component or "trainer"))
    payload = {
        "timestamp_utc": _utc_iso(),
        "component": safe_comp,
        "status": status,
        "exit_code": exit_code,
        "details": details or {},
    }
    hb_path: Path | None = None
    try:
        hb_path = _logs_dir() / f"heartbeat_{safe_comp}.json"
        atomic_write_json(hb_path, payload)
    except Exception:
        hb_path = None
    if _env("WEATHER_ML_MQTT_HOST") or _env("MQTT_HOST"):
        topic = _resolve_topic("WEATHER_ML_HEARTBEAT_TOPIC", "weather-ml/heartbeat", safe_comp)
        publish_mqtt(topic, payload, retain=True)
    return hb_path


def send_alert(
    title: str = "weather-ml alert",
    message: str = "",
    *,
    component: str = "trainer",
    severity: str = "error",
    details: dict | None = None,
) -> dict:
    """Best-effort alert delivery via local alerts.jsonl, MQTT, and/or HTTP ntfy/webhook (never raises)."""
    _load_env_file()
    safe_comp = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in (component or "trainer"))
    sent = {"logged": False, "mqtt": False, "http": False}
    payload = {
        "timestamp_utc": _utc_iso(),
        "component": safe_comp,
        "severity": severity,
        "title": title,
        "message": message,
        "details": details or {},
    }
    try:
        alerts_file = _logs_dir() / "alerts.jsonl"
        alerts_file.parent.mkdir(parents=True, exist_ok=True)
        with open(alerts_file, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, default=str) + "\n")
        sent["logged"] = True
    except Exception:
        sent["logged"] = False

    if _env("WEATHER_ML_MQTT_HOST") or _env("MQTT_HOST"):
        topic = _resolve_topic("WEATHER_ML_ALERT_TOPIC", "weather-ml/alerts", safe_comp)
        sent["mqtt"] = publish_mqtt(topic, payload, retain=False)

    notify_url = _env("WEATHER_ML_NOTIFY_URL")
    notify_token = _env("WEATHER_ML_NOTIFY_TOKEN")
    notify_fmt = _env("WEATHER_ML_NOTIFY_FORMAT", "auto").lower()
    if notify_url:
        try:
            use_json = notify_fmt == "json" or (
                notify_fmt == "auto"
                and any(tok in notify_url.lower() for tok in ("webhook", "discord", "slack", "hooks.", "/json"))
            )
            headers = dict(UA)
            headers["X-WeatherML-Component"] = safe_comp
            headers["X-WeatherML-Severity"] = severity
            if notify_token:
                headers["Authorization"] = f"Bearer {notify_token}"
            if use_json:
                headers["Content-Type"] = "application/json; charset=utf-8"
                text_line = f"[{severity.upper()}] {title}: {message}".strip()
                body = json.dumps({"text": text_line, "content": text_line, **payload}, default=str).encode("utf-8")
            else:
                headers["Content-Type"] = "text/plain; charset=utf-8"
                headers["Title"] = title[:120]
                headers["Priority"] = "high" if severity == "error" else "default"
                headers["Tags"] = "rotating_light" if severity == "error" else ("warning" if severity == "warning" else "white_check_mark")
                body = (message or title).encode("utf-8")
            with urlopen(Request(notify_url, data=body, headers=headers, method="POST"), timeout=8) as resp:
                sent["http"] = 200 <= resp.status < 300
        except Exception:
            sent["http"] = False
    return sent


def main() -> int:
    ap = argparse.ArgumentParser(description="Record a weather-ML heartbeat and/or send an alert.")
    ap.add_argument("--component", default="trainer")
    ap.add_argument("--status", default=None, help="If set, record logs/heartbeat_<component>.json with this status")
    ap.add_argument("--exit-code", type=int, default=None)
    ap.add_argument("--alert", action="store_true", help="Send an alert notification")
    ap.add_argument("--severity", default="error", choices=("info", "warning", "error"))
    ap.add_argument("--title", default="weather-ml alert")
    ap.add_argument("--message", default="")
    ap.add_argument("--details-json", default="")
    args = ap.parse_args()

    details: dict = {}
    if args.details_json:
        try:
            parsed = json.loads(args.details_json)
            if isinstance(parsed, dict):
                details = parsed
        except Exception:
            details = {"raw": args.details_json}

    if args.status is not None:
        record_heartbeat(args.component, status=args.status, exit_code=args.exit_code, details=details)
    if args.alert:
        send_alert(args.title, args.message, component=args.component, severity=args.severity, details=details)
    return 0


if __name__ == "__main__":
    sys.exit(main())

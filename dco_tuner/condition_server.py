"""
External Condition / Job IPC Server (TCP NDJSON, default port 5056).

Allows external Python scripts (e.g., thermal chamber controller, master test
automation) to push measurement conditions (temperature, chip_id, target_freqs)
to the DCO Tuner UI or headless runner, and receive job results back in JSON.
"""

from __future__ import annotations

import json
import socket
import threading
from typing import Any, Callable, Optional

from .models import DCOSpec, TestCondition


class ExternalConditionServer:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5056,
        on_job_received: Optional[Callable[[TestCondition, bool, Callable[[dict[str, Any]], None]], None]] = None,
    ) -> None:
        self.host = host
        self.port = port
        self._on_job_received = on_job_received
        self._sock: Optional[socket.socket] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._running:
            return
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.listen(8)
        self._sock.settimeout(0.5)
        self._running = True
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def _accept_loop(self) -> None:
        while self._running and self._sock is not None:
            try:
                conn, _addr = self._sock.accept()
                t = threading.Thread(target=self._handle_client, args=(conn,), daemon=True)
                t.start()
            except socket.timeout:
                continue
            except OSError:
                break

    def _handle_client(self, conn: socket.socket) -> None:
        conn.settimeout(2.0)
        buffer = ""
        lock = threading.Lock()

        def reply(payload: dict[str, Any]) -> None:
            raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            with lock:
                try:
                    conn.sendall(raw)
                except OSError:
                    pass

        try:
            while self._running:
                try:
                    data = conn.recv(8192)
                    if not data:
                        break
                    buffer += data.decode("utf-8", errors="ignore")
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        line = line.strip()
                        if not line:
                            continue
                        self._dispatch_line(line, reply)
                except socket.timeout:
                    continue
                except OSError:
                    break
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _dispatch_line(self, line: str, reply: Callable[[dict[str, Any]], None]) -> None:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            reply({"type": "error", "message": f"Invalid JSON: {exc}"})
            return

        cmd = msg.get("cmd", "run_auto_config")
        if cmd == "ping":
            reply({"type": "pong"})
            return

        if cmd in ("run_auto_config", "characterize_only"):
            try:
                spec_raw = msg.get("dco_spec") or {}
                dco_spec = DCOSpec(
                    d_bits=int(spec_raw.get("d_bits", 4)),
                    div_bits=int(spec_raw.get("div_bits", 4)),
                    clk_check_divider=int(
                        spec_raw.get("clk_check_divider", msg.get("clk_check_divider", 1 << 15))
                    ),
                    d_zero_is_off=bool(spec_raw.get("d_zero_is_off", True)),
                    custom_div_ratios=(
                        tuple(int(x) for x in spec_raw["custom_div_ratios"])
                        if spec_raw.get("custom_div_ratios")
                        else None
                    ),
                )
                ch_map_raw = msg.get("dco_channel_map") or {}
                dco_channel_map = {int(k): str(v) for k, v in ch_map_raw.items()}
                cond = TestCondition(
                    chip_id=str(msg.get("chip_id", "CHIP_01")),
                    temperature_c=float(msg.get("temperature_c", 25.0)),
                    target_freqs_hz=(
                        []
                        if cmd == "characterize_only"
                        else [float(f) for f in msg.get("target_freqs_hz", [])]
                    ),
                    tolerance_pct=float(msg.get("tolerance_pct", 2.0)),
                    device_ids=[str(d) for d in msg.get("device_ids", [])],
                    dco_ids=[int(d) for d in msg.get("dco_ids", [0, 1])],
                    verify_on_hw=bool(msg.get("verify_on_hw", True)),
                    samples_per_point=int(msg.get("samples_per_point", 2)),
                    settling_time_s=float(msg.get("settling_time_s", 0.25)),
                    dco_spec=dco_spec,
                    dco_channel_map=dco_channel_map,
                    parallel_devices=bool(msg.get("parallel_devices", False)),
                )
            except Exception as exc:
                reply({"type": "error", "message": f"Invalid condition fields: {exc}"})
                return

            force_rechar = bool(msg.get("force_recharacterize", True))
            reply({"type": "accepted", "chip_id": cond.chip_id, "temperature_c": cond.temperature_c})
            if self._on_job_received is not None:
                self._on_job_received(cond, force_rechar, reply)
        else:
            reply({"type": "error", "message": f"Unknown cmd: {cmd}"})

"""
Lightweight TCP NDJSON (Newline-Delimited JSON) IPC Server.

Runs inside the Oscilloscope UI process (default 127.0.0.1:5055) so external
Python tools (e.g., FPGA JTAG controller, sweep automation, loggers) can:
  1. Subscribe to real-time frequency measurements (pushed as JSON lines).
  2. Send remote commands back to the Scope UI (e.g., set_timebase, tag, get_latest).

Uses only Python standard library so external vendor Python environments
(Vivado, Quartus, custom JTAG tools) can connect with zero extra packages.
"""

from __future__ import annotations

import json
import socket
import threading
from datetime import datetime
from typing import Any, Callable, Optional


class ScopeIPCServer:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5055,
        on_command: Optional[Callable[[dict[str, Any]], None]] = None,
        on_client_count_change: Optional[Callable[[int], None]] = None,
    ) -> None:
        self.host = host
        self.port = port
        self._on_command = on_command
        self._on_client_count_change = on_client_count_change

        self._server_sock: Optional[socket.socket] = None
        self._clients: list[socket.socket] = []
        self._lock = threading.Lock()
        self._running = False
        self._accept_thread: Optional[threading.Thread] = None
        self._seq = 0
        self._latest_payload: Optional[dict[str, Any]] = None

    def start(self) -> None:
        if self._running:
            return
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((self.host, self.port))
        self._server_sock.listen(8)
        self._server_sock.settimeout(0.5)
        self._running = True

        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    def stop(self) -> None:
        self._running = False
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except Exception:
                pass
            self._server_sock = None

        with self._lock:
            for c in self._clients:
                try:
                    c.close()
                except Exception:
                    pass
            self._clients.clear()
        self._notify_count()

    @property
    def client_count(self) -> int:
        with self._lock:
            return len(self._clients)

    def _notify_count(self) -> None:
        if self._on_client_count_change is not None:
            self._on_client_count_change(self.client_count)

    def _accept_loop(self) -> None:
        while self._running and self._server_sock is not None:
            try:
                conn, _addr = self._server_sock.accept()
                conn.settimeout(1.0)
                with self._lock:
                    self._clients.append(conn)
                self._notify_count()
                # Spawn reader thread for incoming commands from this client
                t = threading.Thread(
                    target=self._client_reader_loop, args=(conn,), daemon=True
                )
                t.start()
            except socket.timeout:
                continue
            except OSError:
                break

    def _client_reader_loop(self, conn: socket.socket) -> None:
        buffer = ""
        try:
            while self._running:
                try:
                    data = conn.recv(4096)
                    if not data:
                        break
                    buffer += data.decode("utf-8", errors="ignore")
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        line = line.strip()
                        if not line:
                            continue
                        self._handle_client_line(conn, line)
                except socket.timeout:
                    continue
                except OSError:
                    break
        finally:
            self._remove_client(conn)

    def _handle_client_line(self, conn: socket.socket, line: str) -> None:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            return

        if not isinstance(msg, dict):
            return

        cmd = msg.get("cmd")
        if cmd == "get_latest":
            if self._latest_payload is not None:
                self._send_to_one(conn, self._latest_payload)
            return

        if self._on_command is not None:
            self._on_command(msg)

    def _remove_client(self, conn: socket.socket) -> None:
        removed = False
        with self._lock:
            if conn in self._clients:
                self._clients.remove(conn)
                removed = True
        try:
            conn.close()
        except Exception:
            pass
        if removed:
            self._notify_count()

    def _send_to_one(self, conn: socket.socket, payload: dict[str, Any]) -> None:
        raw = (json.dumps(payload) + "\n").encode("utf-8")
        try:
            conn.sendall(raw)
        except OSError:
            self._remove_client(conn)

    def broadcast_measurement(
        self,
        timestamp: float,
        method: str,
        divided_hz: Optional[float],
        original_hz: Optional[float],
        valid: bool,
        divider: int,
        tag: str = "",
    ) -> None:
        self._seq += 1
        payload = {
            "type": "measurement",
            "seq": self._seq,
            "timestamp": timestamp,
            "iso_time": datetime.fromtimestamp(timestamp).strftime("%H:%M:%S.%f")[:-3],
            "method": method,
            "divided_hz": divided_hz,
            "original_hz": original_hz,
            "divider": divider,
            "valid": valid,
            "tag": tag,
        }
        self._latest_payload = payload
        raw = (json.dumps(payload) + "\n").encode("utf-8")

        dead: list[socket.socket] = []
        with self._lock:
            clients_snapshot = list(self._clients)

        for conn in clients_snapshot:
            try:
                conn.sendall(raw)
            except OSError:
                dead.append(conn)

        for conn in dead:
            self._remove_client(conn)

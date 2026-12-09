"""
External Python Client Example: Real-Time Scope -> FPGA JTAG Closed-Loop Controller.

Uses ONLY Python standard library (socket, json, time) so it can run inside any
Python environment (including vendor FPGA tool environments like Vivado/Quartus).

How it works:
1. Connects to the Scope UI's TCP NDJSON server (127.0.0.1:5055).
2. Receives real-time frequency measurements (original_hz, divided_hz, method).
3. Runs a closed-loop control step (e.g., tuning an oscillator/TRNG control code)
   and writes the new register/code to the FPGA over JTAG.
4. Sends optional commands back to the Scope UI (e.g., tag CSV logs with current
   FPGA code, or adjust timebase when sweeping across decades).
"""

from __future__ import annotations

import json
import socket
import time
from typing import Any, Iterator, Optional


class ScopeClient:
    """Client for subscribing to real-time measurements from scope_ui.py."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5055) -> None:
        self.host = host
        self.port = port
        self._sock: Optional[socket.socket] = None
        self._file = None

    def connect(self) -> None:
        self._sock = socket.create_connection((self.host, self.port), timeout=10.0)
        self._file = self._sock.makefile("r", encoding="utf-8")
        print(f"[ScopeClient] Connected to {self.host}:{self.port}")

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def send_command(self, payload: dict[str, Any]) -> None:
        if self._sock is None:
            return
        raw = (json.dumps(payload) + "\n").encode("utf-8")
        self._sock.sendall(raw)

    def set_tag(self, label: str) -> None:
        self.send_command({"cmd": "tag", "label": label})

    def set_timebase(self, sec_per_div: float) -> None:
        self.send_command({"cmd": "set_timebase", "sec_per_div": sec_per_div})

    def stream_measurements(self) -> Iterator[dict[str, Any]]:
        assert self._file is not None
        for line in self._file:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                if msg.get("type") == "measurement":
                    yield msg
            except json.JSONDecodeError:
                continue


class FPGAJTAGController:
    """
    Hardware abstraction layer for FPGA JTAG communication.
    Replace write_control_code() with your actual JTAG backend:
      - Xilinx Vivado: subprocess/socket to xsdb / vivado -mode tcl (JTAG-to-AXI or VIO)
      - Intel/Altera: system-console TCP bridge
      - OpenOCD: local TCL RPC port (6666)
      - Direct FTDI: pyftdi / ftd2xx
    """

    def __init__(self) -> None:
        self.current_code: int = 128

    def write_control_code(self, code: int) -> None:
        self.current_code = max(0, min(255, code))
        # TODO: Replace with actual JTAG write call
        # Example (OpenOCD / Vivado Tcl / pyftdi):
        #   jtag.write_reg(addr=0x40000000, value=self.current_code)
        print(f"  -> [FPGA JTAG] Write control_code = {self.current_code} (0x{self.current_code:02X})")


def run_closed_loop_example(target_hz: float = 100e6, tolerance_ratio: float = 0.01) -> None:
    """Example closed-loop frequency tuning using live Scope UI data."""
    client = ScopeClient("127.0.0.1", 5055)
    fpga = FPGAJTAGController()

    client.connect()
    try:
        # Enable auto-timebase on the scope if sweeping wide ranges
        client.send_command({"cmd": "set_auto_timebase", "enabled": True})
        client.set_tag(f"CODE={fpga.current_code}")

        print(f"[Controller] Target Original Freq: {target_hz / 1e6:.3f} MHz")
        last_action_time = 0.0
        settling_time_s = 1.0  # Wait for FPGA + Scope to settle after each JTAG write

        for meas in client.stream_measurements():
            if not meas.get("valid"):
                print(f"[{meas['iso_time']}] Scope measurement invalid, waiting...")
                continue

            orig_hz = float(meas["original_hz"])
            method = meas["method"]
            err_ratio = (orig_hz - target_hz) / target_hz

            print(
                f"[{meas['iso_time']}] ({method:7s}) "
                f"Orig={orig_hz / 1e6:10.4f} MHz | Err={err_ratio * 100:+.2f}% | Code={fpga.current_code}"
            )

            # Respect settling time before issuing next JTAG update
            now = time.time()
            if (now - last_action_time) < settling_time_s:
                continue

            if abs(err_ratio) <= tolerance_ratio:
                print(f"[Controller] LOCKED within {tolerance_ratio * 100:.1f}% at code={fpga.current_code}!")
                continue

            # Simple proportional/step update (replace with binary search or PID as needed)
            step = -1 if orig_hz > target_hz else +1
            new_code = fpga.current_code + step
            if new_code != fpga.current_code:
                fpga.write_control_code(new_code)
                client.set_tag(f"CODE={fpga.current_code}")
                last_action_time = now

    except KeyboardInterrupt:
        print("\n[Controller] Stopped by user.")
    finally:
        client.close()


if __name__ == "__main__":
    run_closed_loop_example(target_hz=100e6)

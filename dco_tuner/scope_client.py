"""
Measurement source abstraction for reading frequency from scope_ui.py (TCP IPC)
or from a local simulator when running standalone without hardware.
"""

from __future__ import annotations

import json
import random
import socket
import statistics
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class ScopeSample:
    timestamp: float
    divided_hz: Optional[float]
    original_hz: Optional[float]
    method: str
    valid: bool


class FrequencyMeasurementSource(ABC):
    """Abstract interface for obtaining frequency measurements."""

    @abstractmethod
    def connect(self) -> None:
        pass

    @abstractmethod
    def disconnect(self) -> None:
        pass

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        pass

    @abstractmethod
    def set_tag(self, label: str) -> None:
        pass

    @abstractmethod
    def set_divider(self, divider: int) -> None:
        pass

    def set_channel(self, channel: str) -> None:
        """Optional: switch oscilloscope input channel (e.g., CHANnel1 / CHANnel2)."""
        pass

    @abstractmethod
    def set_sim_freq(self, original_hz: float) -> None:
        pass

    @abstractmethod
    def measure_average(
        self,
        num_samples: int = 2,
        settling_time_s: float = 0.25,
        timeout_s: float = 12.0,
    ) -> ScopeSample:
        """Wait for settling, then collect and average `num_samples` fresh valid samples."""


class ScopeIPCClient(FrequencyMeasurementSource):
    """
    Connects to scope_ui.py's TCP NDJSON server (default 127.0.0.1:5055).
    Background reader thread continuously receives pushed measurements so
    measure_average() always gets fresh samples arriving *after* a JTAG change.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 5055) -> None:
        self.host = host
        self.port = port
        self._sock: Optional[socket.socket] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._cond = threading.Condition()
        self._latest_seq = 0
        self._latest_sample: Optional[ScopeSample] = None

    @property
    def is_connected(self) -> bool:
        return self._running and self._sock is not None

    def connect(self) -> None:
        if self.is_connected:
            return
        self._sock = socket.create_connection((self.host, self.port), timeout=5.0)
        self._sock.settimeout(1.0)
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def disconnect(self) -> None:
        self._running = False
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        with self._cond:
            self._cond.notify_all()

    def _send_cmd(self, payload: dict[str, Any]) -> None:
        if self._sock is None:
            return
        try:
            raw = (json.dumps(payload) + "\n").encode("utf-8")
            self._sock.sendall(raw)
        except OSError:
            pass

    def set_tag(self, label: str) -> None:
        self._send_cmd({"cmd": "tag", "label": label})

    def set_divider(self, divider: int) -> None:
        self._send_cmd({"cmd": "set_divider", "divider": divider})

    def set_channel(self, channel: str) -> None:
        self._send_cmd({"cmd": "set_channel", "channel": channel})

    def set_sim_freq(self, original_hz: float) -> None:
        self._send_cmd({"cmd": "set_sim_freq", "original_hz": original_hz})

    def _reader_loop(self) -> None:
        buffer = ""
        while self._running and self._sock is not None:
            try:
                data = self._sock.recv(4096)
                if not data:
                    break
                buffer += data.decode("utf-8", errors="ignore")
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    self._handle_line(line)
            except socket.timeout:
                continue
            except OSError:
                break
        self._running = False
        with self._cond:
            self._cond.notify_all()

    def _handle_line(self, line: str) -> None:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            return
        if msg.get("type") != "measurement":
            return
        sample = ScopeSample(
            timestamp=float(msg.get("timestamp", time.time())),
            divided_hz=msg.get("divided_hz"),
            original_hz=msg.get("original_hz"),
            method=str(msg.get("method", "FAIL")),
            valid=bool(msg.get("valid", False)),
        )
        with self._cond:
            self._latest_seq += 1
            self._latest_sample = sample
            self._cond.notify_all()

    def measure_average(
        self,
        num_samples: int = 2,
        settling_time_s: float = 0.25,
        timeout_s: float = 12.0,
    ) -> ScopeSample:
        if not self.is_connected:
            raise RuntimeError("ScopeIPCClient is not connected to scope_ui.py")

        if settling_time_s > 0:
            time.sleep(settling_time_s)

        start_t = time.time()
        collected_div: list[float] = []
        collected_orig: list[float] = []
        last_method = "FAIL"

        with self._cond:
            last_seen_seq = self._latest_seq

        while len(collected_div) < max(1, num_samples):
            remaining = timeout_s - (time.time() - start_t)
            if remaining <= 0:
                break
            with self._cond:
                self._cond.wait(timeout=min(0.5, remaining))
                if self._latest_seq > last_seen_seq and self._latest_sample is not None:
                    last_seen_seq = self._latest_seq
                    s = self._latest_sample
                    if s.valid and s.divided_hz is not None and s.original_hz is not None:
                        collected_div.append(s.divided_hz)
                        collected_orig.append(s.original_hz)
                        last_method = s.method

        if not collected_div:
            return ScopeSample(time.time(), None, None, "FAIL", False)

        return ScopeSample(
            timestamp=time.time(),
            divided_hz=statistics.median(collected_div),
            original_hz=statistics.median(collected_orig),
            method=last_method,
            valid=True,
        )


class LocalSimMeasurementSource(FrequencyMeasurementSource):
    """
    Standalone simulated measurement source (no scope_ui.py needed).
    Reads the active simulated frequency directly from a callback (e.g., MockJTAGWrapper).
    """

    def __init__(self, get_active_hz_fn: Callable[[], float]) -> None:
        self._get_active_hz = get_active_hz_fn
        self._connected = False
        self._divider = 1 << 15
        self._tag = ""

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def set_tag(self, label: str) -> None:
        self._tag = label

    def set_divider(self, divider: int) -> None:
        self._divider = max(1, divider)

    def set_sim_freq(self, original_hz: float) -> None:
        pass

    def measure_average(
        self,
        num_samples: int = 2,
        settling_time_s: float = 0.05,
        timeout_s: float = 5.0,
    ) -> ScopeSample:
        if not self._connected:
            raise RuntimeError("LocalSimMeasurementSource is not connected.")
        # Keep simulation responsive
        time.sleep(min(settling_time_s, 0.04))
        active_hz = self._get_active_hz()
        if active_hz <= 0:
            return ScopeSample(time.time(), None, None, "FAIL", False)

        # Add tiny realistic measurement jitter (0.05%)
        samples = [active_hz * (1.0 + random.gauss(0.0, 0.0005)) for _ in range(max(1, num_samples))]
        div_hz = statistics.median(samples)
        method = "COUNTER" if div_hz >= 10.0 else "PERIOD"
        return ScopeSample(
            timestamp=time.time(),
            divided_hz=div_hz,
            original_hz=div_hz * self._divider,
            method=method,
            valid=True,
        )


class DirectScopeMeasurementSource(FrequencyMeasurementSource):
    """
    In-process thread-safe measurement bridge for the unified scope_ui.py.
    ScopeWorker pushes every live measurement via push_sample(), and commands
    (tag, divider, sim pin freq) are forwarded straight into ScopeWorker's queue.
    """

    def __init__(
        self,
        send_cmd_fn: Callable[[dict[str, Any]], None],
        is_connected_fn: Callable[[], bool],
    ) -> None:
        self._send_cmd = send_cmd_fn
        self._is_connected_fn = is_connected_fn
        self._cond = threading.Condition()
        self._seq = 0
        self._latest: Optional[ScopeSample] = None

    @property
    def is_connected(self) -> bool:
        return self._is_connected_fn()

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def set_tag(self, label: str) -> None:
        self._send_cmd({"cmd": "tag", "label": label})

    def set_divider(self, divider: int) -> None:
        self._send_cmd({"cmd": "set_divider", "divider": max(1, int(divider))})

    def set_channel(self, channel: str) -> None:
        self._send_cmd({"cmd": "set_channel", "channel": str(channel)})

    def set_sim_freq(self, original_hz: float) -> None:
        self._send_cmd({"cmd": "set_sim_freq", "original_hz": float(original_hz)})

    def set_sim_pin_freq(self, pin_hz: float) -> None:
        self._send_cmd({"cmd": "set_sim_pin_freq", "pin_hz": float(pin_hz)})

    def push_sample(self, sample: ScopeSample) -> None:
        with self._cond:
            self._seq += 1
            self._latest = sample
            self._cond.notify_all()

    def measure_average(
        self,
        num_samples: int = 2,
        settling_time_s: float = 0.25,
        timeout_s: float = 12.0,
    ) -> ScopeSample:
        if not self.is_connected:
            raise RuntimeError(
                "오실로스코프가 연결되어 있지 않습니다. 상단 'Connect Scope' 버튼을 먼저 눌러주세요."
            )

        if settling_time_s > 0:
            time.sleep(settling_time_s)

        start_t = time.time()
        collected_div: list[float] = []
        collected_orig: list[float] = []
        last_method = "FAIL"

        with self._cond:
            last_seen_seq = self._seq

        while len(collected_div) < max(1, num_samples):
            if not self.is_connected:
                break
            remaining = timeout_s - (time.time() - start_t)
            if remaining <= 0:
                break
            with self._cond:
                self._cond.wait(timeout=min(0.4, remaining))
                if self._seq > last_seen_seq and self._latest is not None:
                    last_seen_seq = self._seq
                    s = self._latest
                    if s.valid and s.divided_hz is not None and s.original_hz is not None:
                        collected_div.append(s.divided_hz)
                        collected_orig.append(s.original_hz)
                        last_method = s.method

        if not collected_div:
            return ScopeSample(time.time(), None, None, "FAIL", False)

        return ScopeSample(
            timestamp=time.time(),
            divided_hz=statistics.median(collected_div),
            original_hz=statistics.median(collected_orig),
            method=last_method,
            valid=True,
        )

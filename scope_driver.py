"""
Multi-Vendor Auto-Detecting Oscilloscope PyVISA Driver + Mock Simulator.

Supported Vendors (Auto-Detected via *IDN?):
- Keysight / Agilent InfiniiVision (DSO-X / MSO-X 2000/3000/4000/6000 series)
- Tektronix (TBS / TDS / DPO / MDO / MSO series)
- MockScopeDriver (Hardware-free simulation mode)

Handles:
- Dual-mode frequency measurement (High freq >= 10 Hz / Low freq Period < 10 Hz)
- Fast binary waveform acquisition (1-byte transfer + vendor-specific preamble scaling)
- Horizontal Time/div and Trigger Level remote control
- Single-thread ownership (called from ScopeWorker in scope_ui.py)
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import pyvisa
except ImportError:
    pyvisa = None


DEFAULT_DIVIDER = 2**15  # 32,768
LOW_FREQ_THRESHOLD = 10.0  # Hz (divided signal)
INVALID_VAL = 9.9e36  # Keysight & Tektronix measurement-unavailable sentinel (9.9E+37)


@dataclass
class MeasurementResult:
    timestamp: float
    method: str  # "COUNTER", "FREQ", "PERIOD", "FAIL"
    divided_hz: Optional[float]
    original_hz: Optional[float]
    valid: bool


@dataclass
class WaveformData:
    time_s: np.ndarray
    voltage_v: np.ndarray
    time_per_div: float
    trigger_level: float


def format_freq(hz: Optional[float]) -> str:
    if hz is None:
        return "---"
    if hz >= 1e6:
        return f"{hz / 1e6:.6f} MHz"
    if hz >= 1e3:
        return f"{hz / 1e3:.4f} kHz"
    return f"{hz:.4f} Hz"


def _snap_1_2_5(value: float, min_val: float = 5e-9, max_val: float = 5.0) -> float:
    """Snap a positive timebase value to standard 1-2-5 oscilloscope steps."""
    decade = 10 ** math.floor(math.log10(value))
    norm = value / decade
    if norm <= 1.0:
        step = 1.0
    elif norm <= 2.0:
        step = 2.0
    elif norm <= 5.0:
        step = 5.0
    else:
        step = 10.0
    return max(min_val, min(max_val, step * decade))


class BaseScopeDriver(ABC):
    """Common vendor-agnostic oscilloscope driver interface."""

    vendor_name: str = "GENERIC"

    def __init__(
        self,
        channel: str = "CHANnel1",
        divider: int = DEFAULT_DIVIDER,
        waveform_points: int = 1000,
    ) -> None:
        self.channel = channel
        self.divider = divider
        self.waveform_points = waveform_points
        self._rm = None
        self._scope = None
        self.idn: str = ""
        self.connected: bool = False

    def attach_open_resource(self, rm, scope, idn: str) -> None:
        """Attach an already-opened PyVISA session (used by AutoScopeDriver)."""
        self._rm = rm
        self._scope = scope
        self.idn = idn
        self._configure_defaults()
        self.connected = True

    @abstractmethod
    def _configure_defaults(self) -> None:
        """Configure vendor-specific defaults after connection."""

    @abstractmethod
    def connect(self, resource_name: Optional[str] = None) -> str:
        pass

    def close(self) -> None:
        if self._scope is not None:
            try:
                self._scope.close()
            except Exception:
                pass
            self._scope = None
        if self._rm is not None:
            try:
                self._rm.close()
            except Exception:
                pass
            self._rm = None
        self.connected = False

    @abstractmethod
    def set_channel(self, channel: str) -> None:
        pass

    @abstractmethod
    def set_timebase(self, sec_per_div: float) -> None:
        pass

    @abstractmethod
    def get_timebase(self) -> float:
        pass

    @abstractmethod
    def set_trigger_level(self, volts: float) -> None:
        pass

    @abstractmethod
    def get_trigger_level(self) -> float:
        pass

    def auto_adjust_timebase(self, divided_hz: float) -> Optional[float]:
        """Set horizontal scale so ~3 periods are visible on the 10-div screen."""
        if divided_hz <= 0:
            return None
        period = 1.0 / divided_hz
        new_scale = _snap_1_2_5(period * 0.3)
        self.set_timebase(new_scale)
        return new_scale

    @abstractmethod
    def measure_frequency(self) -> MeasurementResult:
        pass

    @abstractmethod
    def acquire_waveform(self) -> Optional[WaveformData]:
        pass


# =============================================================================
# 1. Keysight / Agilent InfiniiVision Driver (DSO-X / MSO-X)
# =============================================================================
class KeysightScopeDriver(BaseScopeDriver):
    vendor_name = "KEYSIGHT"

    @staticmethod
    def _norm_ch(channel: str) -> str:
        digits = "".join(c for c in channel if c.isdigit())
        return f"CHANnel{digits or '1'}"

    def _configure_defaults(self) -> None:
        assert self._scope is not None
        ch = self._norm_ch(self.channel)
        self.channel = ch
        self._scope.write(f":MEASure:COUNter:SOURce {ch}")
        self._scope.write(f":WAVeform:SOURce {ch}")
        self._scope.write(":WAVeform:POINts:MODE NORMal")
        self._scope.write(f":WAVeform:POINts {self.waveform_points}")
        self._scope.write(":WAVeform:FORMat BYTE")
        self._scope.write(":WAVeform:UNSigned ON")

    def connect(self, resource_name: Optional[str] = None) -> str:
        rm, scope, idn = _open_visa_resource(resource_name)
        self.attach_open_resource(rm, scope, idn)
        return idn

    def set_channel(self, channel: str) -> None:
        self.channel = self._norm_ch(channel)
        if self._scope is not None:
            self._scope.write(f":MEASure:COUNter:SOURce {self.channel}")
            self._scope.write(f":WAVeform:SOURce {self.channel}")

    def set_timebase(self, sec_per_div: float) -> None:
        if self._scope is not None:
            self._scope.write(f":TIMebase:SCALe {sec_per_div:.6e}")

    def get_timebase(self) -> float:
        if self._scope is None:
            return 1e-3
        try:
            return float(self._scope.query(":TIMebase:SCALe?").strip())
        except Exception:
            return 1e-3

    def set_trigger_level(self, volts: float) -> None:
        if self._scope is not None:
            self._scope.write(f":TRIGger:EDGE:LEVel {volts:.4f},{self.channel}")

    def get_trigger_level(self) -> float:
        if self._scope is None:
            return 0.9
        try:
            return float(self._scope.query(":TRIGger:EDGE:LEVel?").strip())
        except Exception:
            return 0.9

    def measure_frequency(self) -> MeasurementResult:
        now = time.time()
        if self._scope is None:
            return MeasurementResult(now, "FAIL", None, None, False)

        # 1) 5-digit hardware counter (>= 10 Hz)
        try:
            cnt_val = float(self._scope.query(":MEASure:COUNter?").strip())
            if LOW_FREQ_THRESHOLD <= cnt_val < INVALID_VAL:
                return MeasurementResult(
                    timestamp=now,
                    method="COUNTER",
                    divided_hz=cnt_val,
                    original_hz=cnt_val * self.divider,
                    valid=True,
                )
        except Exception:
            pass

        # 2) Period measurement fallback (< 10 Hz)
        try:
            period = float(self._scope.query(f":MEASure:PERiod? {self.channel}").strip())
            if 0 < period < INVALID_VAL:
                div_freq = 1.0 / period
                return MeasurementResult(
                    timestamp=now,
                    method="PERIOD",
                    divided_hz=div_freq,
                    original_hz=div_freq * self.divider,
                    valid=True,
                )
        except Exception:
            pass

        return MeasurementResult(now, "FAIL", None, None, False)

    def acquire_waveform(self) -> Optional[WaveformData]:
        if self._scope is None:
            return None
        try:
            preamble = self._scope.query(":WAVeform:PREamble?").strip().split(",")
            if len(preamble) < 10:
                return None
            x_inc = float(preamble[4])
            x_org = float(preamble[5])
            x_ref = float(preamble[6])
            y_inc = float(preamble[7])
            y_org = float(preamble[8])
            y_ref = float(preamble[9])

            raw = self._scope.query_binary_values(
                ":WAVeform:DATA?",
                datatype="B",
                container=np.ndarray,
            )
            if raw.size == 0:
                return None

            idx = np.arange(raw.size, dtype=np.float64)
            time_s = (idx - x_ref) * x_inc + x_org
            voltage_v = (raw.astype(np.float64) - y_ref) * y_inc + y_org

            return WaveformData(
                time_s=time_s,
                voltage_v=voltage_v,
                time_per_div=self.get_timebase(),
                trigger_level=self.get_trigger_level(),
            )
        except Exception:
            return None


# =============================================================================
# 2. Tektronix Driver (TBS / TDS / DPO / MDO / MSO series)
# =============================================================================
class TektronixScopeDriver(BaseScopeDriver):
    vendor_name = "TEKTRONIX"

    def __init__(
        self,
        channel: str = "CH1",
        divider: int = DEFAULT_DIVIDER,
        waveform_points: int = 1000,
    ) -> None:
        super().__init__(channel=channel, divider=divider, waveform_points=waveform_points)
        self._wfm_prefix = "WFMOutpre"  # Auto-falls back to WFMPre for legacy TDS/TBS1000

    @staticmethod
    def _norm_ch(channel: str) -> str:
        digits = "".join(c for c in channel if c.isdigit())
        return f"CH{digits or '1'}"

    def _configure_defaults(self) -> None:
        assert self._scope is not None
        ch = self._norm_ch(self.channel)
        self.channel = ch

        # Disable header in responses so queries return clean numeric values
        try:
            self._scope.write("HEADer OFF")
        except Exception:
            pass

        # Configure immediate measurement source
        self._scope.write(f"MEASUrement:IMMed:SOUrce1 {ch}")

        # Configure fast 1-byte signed binary waveform transfer
        self._scope.write(f"DATa:SOUrce {ch}")
        self._scope.write("DATa:ENCdg RIBinary")
        self._scope.write("DATa:WIDth 1")
        self._scope.write("DATa:STARt 1")
        self._scope.write(f"DATa:STOP {self.waveform_points}")

        # Detect whether this Tektronix model uses WFMOutpre (modern) or WFMPre (legacy)
        try:
            float(self._scope.query("WFMOutpre:XINcr?").strip())
            self._wfm_prefix = "WFMOutpre"
        except Exception:
            self._wfm_prefix = "WFMPre"

    def connect(self, resource_name: Optional[str] = None) -> str:
        rm, scope, idn = _open_visa_resource(resource_name)
        self.attach_open_resource(rm, scope, idn)
        return idn

    def set_channel(self, channel: str) -> None:
        self.channel = self._norm_ch(channel)
        if self._scope is not None:
            self._scope.write(f"MEASUrement:IMMed:SOUrce1 {self.channel}")
            self._scope.write(f"DATa:SOUrce {self.channel}")

    def set_timebase(self, sec_per_div: float) -> None:
        if self._scope is not None:
            self._scope.write(f"HORizontal:SCAle {sec_per_div:.6e}")

    def get_timebase(self) -> float:
        if self._scope is None:
            return 1e-3
        try:
            return float(self._scope.query("HORizontal:SCAle?").strip())
        except Exception:
            return 1e-3

    def set_trigger_level(self, volts: float) -> None:
        if self._scope is None:
            return
        try:
            # Modern MSO/DPO/MDO per-channel trigger level
            self._scope.write(f"TRIGger:A:LEVel:{self.channel} {volts:.4f}")
        except Exception:
            pass
        try:
            # Universal Tektronix fallback
            self._scope.write(f"TRIGger:A:LEVel {volts:.4f}")
        except Exception:
            pass

    def get_trigger_level(self) -> float:
        if self._scope is None:
            return 0.9
        for q in (f"TRIGger:A:LEVel:{self.channel}?", "TRIGger:A:LEVel?"):
            try:
                return float(self._scope.query(q).strip())
            except Exception:
                continue
        return 0.9

    def measure_frequency(self) -> MeasurementResult:
        now = time.time()
        if self._scope is None:
            return MeasurementResult(now, "FAIL", None, None, False)

        # 1) Try immediate FREQuency measurement (>= 10 Hz)
        try:
            self._scope.write("MEASUrement:IMMed:TYPe FREQuency")
            freq_val = float(self._scope.query("MEASUrement:IMMed:VALue?").strip())
            if LOW_FREQ_THRESHOLD <= freq_val < INVALID_VAL:
                return MeasurementResult(
                    timestamp=now,
                    method="FREQ",
                    divided_hz=freq_val,
                    original_hz=freq_val * self.divider,
                    valid=True,
                )
        except Exception:
            pass

        # 2) Fallback to immediate PERIod measurement (< 10 Hz)
        try:
            self._scope.write("MEASUrement:IMMed:TYPe PERIod")
            period = float(self._scope.query("MEASUrement:IMMed:VALue?").strip())
            if 0 < period < INVALID_VAL:
                div_freq = 1.0 / period
                return MeasurementResult(
                    timestamp=now,
                    method="PERIOD",
                    divided_hz=div_freq,
                    original_hz=div_freq * self.divider,
                    valid=True,
                )
        except Exception:
            pass

        return MeasurementResult(now, "FAIL", None, None, False)

    def acquire_waveform(self) -> Optional[WaveformData]:
        if self._scope is None:
            return None
        try:
            p = self._wfm_prefix
            x_incr = float(self._scope.query(f"{p}:XINcr?").strip())
            x_zero = float(self._scope.query(f"{p}:XZEro?").strip())
            pt_off = float(self._scope.query(f"{p}:PT_Off?").strip())
            y_mult = float(self._scope.query(f"{p}:YMUlt?").strip())
            y_off = float(self._scope.query(f"{p}:YOFf?").strip())
            y_zero = float(self._scope.query(f"{p}:YZEro?").strip())

            raw = self._scope.query_binary_values(
                "CURVe?",
                datatype="b",
                is_big_endian=True,
                container=np.ndarray,
            )
            if raw.size == 0:
                return None

            idx = np.arange(raw.size, dtype=np.float64)
            time_s = (idx - pt_off) * x_incr + x_zero
            voltage_v = (raw.astype(np.float64) - y_off) * y_mult + y_zero

            return WaveformData(
                time_s=time_s,
                voltage_v=voltage_v,
                time_per_div=self.get_timebase(),
                trigger_level=self.get_trigger_level(),
            )
        except Exception:
            return None


# =============================================================================
# 3. Auto-Detecting Multi-Vendor Facade (Default ScopeDriver)
# =============================================================================
def _open_visa_resource(resource_name: Optional[str] = None):
    if pyvisa is None:
        raise RuntimeError("pyvisa가 설치되어 있지 않습니다. `pip install pyvisa`를 실행하세요.")

    rm = pyvisa.ResourceManager()
    if resource_name is None:
        all_res = list(rm.list_resources())
        # Prefer USB-TMC scopes, then TCPIP/LAN scopes
        usb_res = [r for r in all_res if "USB" in r.upper()]
        tcp_res = [r for r in all_res if "TCPIP" in r.upper()]
        candidates = usb_res or tcp_res
        if not candidates:
            rm.close()
            raise RuntimeError(
                "연결된 USB/LAN 오실로스코프를 찾을 수 없습니다. "
                "Keysight Connection Expert 또는 NI-VISA / TekVISA를 확인하세요."
            )
        resource_name = candidates[0]

    scope = rm.open_resource(resource_name)
    # 0.305 Hz (period 3.28 s) needs generous timeout
    scope.timeout = 10000
    idn = scope.query("*IDN?").strip()
    return rm, scope, idn


class AutoScopeDriver(BaseScopeDriver):
    """
    Connects to the first available VISA oscilloscope, queries *IDN?,
    and automatically delegates to KeysightScopeDriver or TektronixScopeDriver.
    """

    vendor_name = "AUTO"

    def __init__(
        self,
        channel: str = "CHANnel1",
        divider: int = DEFAULT_DIVIDER,
        waveform_points: int = 1000,
    ) -> None:
        super().__init__(channel=channel, divider=divider, waveform_points=waveform_points)
        self._impl: Optional[BaseScopeDriver] = None

    def _configure_defaults(self) -> None:
        pass

    @staticmethod
    def detect_vendor(idn: str) -> str:
        upper = idn.upper()
        if any(k in upper for k in ("KEYSIGHT", "AGILENT", "HEWLETT-PACKARD")):
            return "KEYSIGHT"
        if "TEKTRONIX" in upper:
            return "TEKTRONIX"
        return "UNKNOWN"

    def connect(self, resource_name: Optional[str] = None) -> str:
        rm, scope, idn = _open_visa_resource(resource_name)
        vendor = self.detect_vendor(idn)

        if vendor == "KEYSIGHT":
            impl: BaseScopeDriver = KeysightScopeDriver(
                channel=self.channel,
                divider=self.divider,
                waveform_points=self.waveform_points,
            )
        elif vendor == "TEKTRONIX":
            impl = TektronixScopeDriver(
                channel=self.channel,
                divider=self.divider,
                waveform_points=self.waveform_points,
            )
        else:
            scope.close()
            rm.close()
            raise RuntimeError(
                f"지원하지 않는 오실로스코프 제조사입니다 (*IDN?: {idn}). "
                "현재 지원: Keysight/Agilent, Tektronix"
            )

        impl.attach_open_resource(rm, scope, idn)
        self._impl = impl
        self.vendor_name = impl.vendor_name
        self.idn = idn
        self.connected = True
        return f"[{vendor}] {idn}"

    def close(self) -> None:
        if self._impl is not None:
            self._impl.close()
            self._impl = None
        self.connected = False

    def set_channel(self, channel: str) -> None:
        self.channel = channel
        if self._impl is not None:
            self._impl.set_channel(channel)

    def set_timebase(self, sec_per_div: float) -> None:
        if self._impl is not None:
            self._impl.set_timebase(sec_per_div)

    def get_timebase(self) -> float:
        return self._impl.get_timebase() if self._impl is not None else 1e-3

    def set_trigger_level(self, volts: float) -> None:
        if self._impl is not None:
            self._impl.set_trigger_level(volts)

    def get_trigger_level(self) -> float:
        return self._impl.get_trigger_level() if self._impl is not None else 0.9

    def auto_adjust_timebase(self, divided_hz: float) -> Optional[float]:
        if self._impl is not None:
            return self._impl.auto_adjust_timebase(divided_hz)
        return None

    def measure_frequency(self) -> MeasurementResult:
        if self._impl is None:
            return MeasurementResult(time.time(), "FAIL", None, None, False)
        self._impl.divider = self.divider
        return self._impl.measure_frequency()

    def acquire_waveform(self) -> Optional[WaveformData]:
        if self._impl is None:
            return None
        return self._impl.acquire_waveform()


# Backwards-compatible default alias used by scope_ui.py
ScopeDriver = AutoScopeDriver


# =============================================================================
# 4. Mock Simulator Driver (No Hardware Required)
# =============================================================================
class MockScopeDriver(BaseScopeDriver):
    """Simulated oscilloscope for UI & FPGA IPC testing without hardware."""

    vendor_name = "MOCK"

    def __init__(
        self,
        channel: str = "CHANnel1",
        divider: int = DEFAULT_DIVIDER,
        waveform_points: int = 1000,
    ) -> None:
        super().__init__(channel, divider, waveform_points)
        self._sim_original_hz = 100e6
        self._sim_pin_hz: Optional[float] = None
        self._timebase = 100e-6
        self._trigger_level = 0.9
        self._t0 = time.time()

    def _configure_defaults(self) -> None:
        pass

    def connect(self, resource_name: Optional[str] = None) -> str:
        self.idn = "[MOCK] SIMULATED,DSO-X/TEK,SIM0001,02.50"
        self.connected = True
        return self.idn

    def close(self) -> None:
        self.connected = False

    def set_channel(self, channel: str) -> None:
        self.channel = channel

    def set_sim_original_freq(self, hz: float) -> None:
        self._sim_pin_hz = None
        self._sim_original_hz = max(1e3, min(1.2e9, hz))

    def set_sim_pin_freq(self, pin_hz: float) -> None:
        """Directly set the physical frequency seen at the oscilloscope BNC input pin (0 = stopped)."""
        if pin_hz <= 0:
            self._sim_pin_hz = 0.0
        else:
            self._sim_pin_hz = max(0.05, min(1.2e9, pin_hz))

    def _current_pin_hz(self) -> float:
        if self._sim_pin_hz is not None:
            return self._sim_pin_hz
        return self._sim_original_hz / max(1, self.divider)

    def set_timebase(self, sec_per_div: float) -> None:
        self._timebase = sec_per_div

    def get_timebase(self) -> float:
        return self._timebase

    def set_trigger_level(self, volts: float) -> None:
        self._trigger_level = volts

    def get_trigger_level(self) -> float:
        return self._trigger_level

    def measure_frequency(self) -> MeasurementResult:
        now = time.time()
        pin_hz = self._current_pin_hz()
        if pin_hz <= 0:
            return MeasurementResult(now, "FAIL", None, None, False)
        drift = 1.0 + 0.0003 * math.sin((now - self._t0) * 0.7) + np.random.normal(0, 1e-4)
        div_hz = pin_hz * drift
        orig_hz = div_hz * self.divider
        method = "COUNTER" if div_hz >= LOW_FREQ_THRESHOLD else "PERIOD"
        return MeasurementResult(
            timestamp=now,
            method=method,
            divided_hz=div_hz,
            original_hz=orig_hz,
            valid=True,
        )

    def acquire_waveform(self) -> Optional[WaveformData]:
        div_hz = self._current_pin_hz()
        total_span = self._timebase * 10.0
        t = np.linspace(-total_span / 2.0, total_span / 2.0, self.waveform_points)
        if div_hz <= 0:
            v = np.random.normal(0, 0.01, t.size)
        else:
            phase = 2.0 * math.pi * div_hz * t
            v = 0.9 + 0.9 * np.tanh(8.0 * np.sin(phase)) + np.random.normal(0, 0.02, t.size)
        return WaveformData(
            time_s=t,
            voltage_v=v,
            time_per_div=self._timebase,
            trigger_level=self._trigger_level,
        )

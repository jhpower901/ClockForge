"""
JTAG / FPGA Hardware Wrapper Abstraction Layer matching OSC/DCO netlist pins:
  D[3:0], DIV[3:0], EN, DCO_SEL, PAD_CLK -> CLKOUT, CLK_CHECK (always genclk / 2^15).

Supports:
- Multiple JTAG devices managed simultaneously (MultiJTAGManager)
- Multiple DCOs per JTAG device (default 2: DCO0, DCO1)
- Realistic MockJTAGWrapper reflecting the actual 21-stage DCINV netlist:
    * EN=0 -> OSC stopped & divider FFs held in reset (CLK_CHECK = 0 Hz)
    * DCO_SEL=0 -> external PAD_CLK selected
    * DCO_SEL=1, D[3:0]=0 -> all footer NMOS OFF -> no oscillation (0 Hz)
    * DCO_SEL=1, D[3:0]=1..15 -> oscillates; CLK_CHECK = f_osc / 2^15 ALWAYS
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Callable, Optional

from .models import CLK_CHECK_DIVIDER, DCOConfig


class JTAGDeviceWrapper(ABC):
    """Abstract wrapper for a single JTAG-connected FPGA board."""

    def __init__(self, device_id: str, dco_count: int = 2) -> None:
        self.device_id = device_id
        self.dco_count = dco_count
        self._connected = False
        self._selected_dco: int = 0
        self._configs: dict[int, DCOConfig] = {
            i: DCOConfig(d=1, div=0, en=True, dco_sel=True) for i in range(dco_count)
        }

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def dco_ids(self) -> list[int]:
        return list(range(self.dco_count))

    @abstractmethod
    def connect(self) -> None:
        """Open JTAG connection to this FPGA device."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close JTAG connection."""

    @abstractmethod
    def write_dco_config(self, dco_id: int, config: DCOConfig) -> None:
        """
        Write D[3:0], DIV[3:0], EN, DCO_SEL to the FPGA wrapper.
        Tip: use `config.to_pin_dict()` to access individual pin values.
        """

    def select_output_mux(self, dco_id: int) -> None:
        """
        Optional: Select which DCO's CLK_CHECK is being observed if multiple DCOs
        share an external board mux. Override in hardware wrapper if applicable.
        """
        self._validate_dco_id(dco_id)
        self._selected_dco = dco_id

    def get_dco_config(self, dco_id: int) -> DCOConfig:
        self._validate_dco_id(dco_id)
        return self._configs[dco_id]

    def _validate_dco_id(self, dco_id: int) -> None:
        if dco_id not in self._configs:
            raise ValueError(
                f"Device '{self.device_id}' has DCOs {list(self._configs.keys())}, got {dco_id}"
            )


class MockJTAGWrapper(JTAGDeviceWrapper):
    """
    Simulated FPGA JTAG wrapper matching the 21-stage DCINV netlist behavior:
      - EN=0 -> 0 Hz (stopped & reset)
      - DCO_SEL=0 -> PAD_CLK (default 100 MHz)
      - DCO_SEL=1, D[3:0]=0 -> 0 Hz (all 4 footer NMOS OFF)
      - DCO_SEL=1, D[3:0]=1..15 -> non-linear current-starved ring oscillator
      - CLK_CHECK output is ALWAYS genclk / 2^15 (32,768), independent of DIV[3:0]
    """

    def __init__(
        self,
        device_id: str,
        dco_count: int = 2,
        base_min_hz: float = 120e6,
        base_max_hz: float = 880e6,
        pad_clk_hz: float = 100e6,
        process_offset_pct: float = 0.0,
        on_sim_freq_update: Optional[Callable[[float], None]] = None,
    ) -> None:
        super().__init__(device_id=device_id, dco_count=dco_count)
        self.base_min_hz = base_min_hz
        self.base_max_hz = base_max_hz
        self.pad_clk_hz = pad_clk_hz
        self.process_offset_pct = process_offset_pct
        self._temperature_c = 25.0
        self._on_sim_freq_update = on_sim_freq_update

    def set_sim_temperature(self, temp_c: float) -> None:
        self._temperature_c = temp_c

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def compute_sim_osc_hz(self, dco_id: int, d_code: int) -> float:
        """
        Simulate internal OSC_CLK frequency for D[3:0] (0..15).
        D=0 turns off all 4 footer NMOS (MM2..MM5) -> no oscillation (0 Hz).
        """
        if d_code <= 0:
            return 0.0
        dco_factor = 1.0 + (self.process_offset_pct / 100.0) + 0.035 * dco_id
        temp_factor = 1.0 - 0.0012 * (self._temperature_c - 25.0)
        # Map active codes 1..15 across base_min_hz..base_max_hz with mild saturation
        norm = math.pow((d_code - 1) / 14.0, 0.80)
        base_hz = self.base_min_hz + (self.base_max_hz - self.base_min_hz) * norm
        return max(1e6, base_hz * dco_factor * temp_factor)

    def get_genclk_hz(self, dco_id: int) -> float:
        cfg = self._configs[dco_id]
        if not cfg.en:
            return 0.0
        if not cfg.dco_sel:
            return self.pad_clk_hz
        return self.compute_sim_osc_hz(dco_id, cfg.d)

    def get_clk_check_hz(self) -> float:
        """CLK_CHECK pin is ALWAYS genclk / 2^15 regardless of DIV[3:0]."""
        genclk = self.get_genclk_hz(self._selected_dco)
        return genclk / CLK_CHECK_DIVIDER if genclk > 0 else 0.0

    def get_active_output_hz(self) -> float:
        """Alias returning the physical frequency on the CLK_CHECK monitoring pin."""
        return self.get_clk_check_hz()

    def write_dco_config(self, dco_id: int, config: DCOConfig) -> None:
        self._validate_dco_id(dco_id)
        if not self._connected:
            raise RuntimeError(f"JTAG device '{self.device_id}' is not connected.")
        self._configs[dco_id] = config
        if dco_id == self._selected_dco and self._on_sim_freq_update is not None:
            self._on_sim_freq_update(self.get_clk_check_hz())

    def select_output_mux(self, dco_id: int) -> None:
        super().select_output_mux(dco_id)
        if self._on_sim_freq_update is not None:
            self._on_sim_freq_update(self.get_clk_check_hz())


class MultiJTAGManager:
    """Registry and coordinator for multiple JTAG devices."""

    def __init__(self) -> None:
        self._devices: dict[str, JTAGDeviceWrapper] = {}

    def register_device(self, device: JTAGDeviceWrapper) -> None:
        self._devices[device.device_id] = device

    def unregister_device(self, device_id: str) -> None:
        dev = self._devices.pop(device_id, None)
        if dev is not None and dev.is_connected:
            dev.disconnect()

    def get_device(self, device_id: str) -> JTAGDeviceWrapper:
        if device_id not in self._devices:
            raise KeyError(f"Unknown JTAG device: '{device_id}'")
        return self._devices[device_id]

    @property
    def device_ids(self) -> list[str]:
        return list(self._devices.keys())

    def devices(self) -> list[JTAGDeviceWrapper]:
        return list(self._devices.values())

    def connect_all(self) -> None:
        for dev in self._devices.values():
            if not dev.is_connected:
                dev.connect()

    def disconnect_all(self) -> None:
        for dev in self._devices.values():
            if dev.is_connected:
                dev.disconnect()

    @classmethod
    def create_mock_cluster(
        cls,
        num_devices: int = 2,
        dcos_per_device: int = 2,
        on_sim_freq_update: Optional[Callable[[float], None]] = None,
    ) -> "MultiJTAGManager":
        mgr = cls()
        for idx in range(num_devices):
            dev = MockJTAGWrapper(
                device_id=f"JTAG_{idx}",
                dco_count=dcos_per_device,
                base_min_hz=120e6,
                base_max_hz=880e6,
                process_offset_pct=idx * 4.0,
                on_sim_freq_update=on_sim_freq_update,
            )
            mgr.register_device(dev)
        return mgr

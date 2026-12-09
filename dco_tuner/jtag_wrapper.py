"""
JTAG / FPGA Hardware Wrapper Abstraction Layer.

Assumes an intermediate wrapper handles low-level JTAG transport, FPGA register
mapping, and pin assignments. Supports:
- Multiple JTAG devices managed simultaneously (MultiJTAGManager)
- Multiple DCOs per JTAG device (default 2: DCO0, DCO1)
- Realistic MockJTAGWrapper for full offline testing with process/temperature drift
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Callable, Optional

from .models import DCOConfig


class JTAGDeviceWrapper(ABC):
    """Abstract wrapper for a single JTAG-connected FPGA board."""

    def __init__(self, device_id: str, dco_count: int = 2) -> None:
        self.device_id = device_id
        self.dco_count = dco_count
        self._connected = False
        self._selected_dco: int = 0
        self._configs: dict[int, DCOConfig] = {
            i: DCOConfig(nmos_code=0, div_sel=15, enabled=True) for i in range(dco_count)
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
        """Write 4-bit NMOS width + internal mux divider to the FPGA wrapper."""

    def select_output_mux(self, dco_id: int) -> None:
        """
        Optional: Route the chosen DCO output to the oscilloscope probe pin
        when multiple DCOs share a single measurement output pin.
        Override in hardware wrapper if your FPGA has an output selection mux.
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
    Simulated FPGA JTAG wrapper with realistic 4-bit NMOS DCO characteristics
    (including non-linear width steps, device/DCO process variation, and
    temperature coefficient) so grey zones naturally appear during testing.
    """

    def __init__(
        self,
        device_id: str,
        dco_count: int = 2,
        base_min_hz: float = 120e6,
        base_max_hz: float = 880e6,
        process_offset_pct: float = 0.0,
        on_sim_freq_update: Optional[Callable[[float], None]] = None,
    ) -> None:
        super().__init__(device_id=device_id, dco_count=dco_count)
        self.base_min_hz = base_min_hz
        self.base_max_hz = base_max_hz
        self.process_offset_pct = process_offset_pct
        self._temperature_c = 25.0
        self._on_sim_freq_update = on_sim_freq_update

    def set_sim_temperature(self, temp_c: float) -> None:
        self._temperature_c = temp_c

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def compute_sim_osc_hz(self, dco_id: int, nmos_code: int) -> float:
        """
        Simulate base DCO oscillation frequency for nmos_code (0..15).
        Higher NMOS width -> more current -> faster oscillation (with slight
        non-linearity and per-DCO variation).
        """
        # Slight per-DCO process mismatch (~3.5% per DCO index)
        dco_factor = 1.0 + (self.process_offset_pct / 100.0) + 0.035 * dco_id
        # Temperature coefficient: ~ -0.12% / degC relative to 25C
        temp_factor = 1.0 - 0.0012 * (self._temperature_c - 25.0)
        # Non-linear curve across 0..15 (mild saturation at high width)
        norm = math.pow(nmos_code / 15.0, 0.82)
        base_hz = self.base_min_hz + (self.base_max_hz - self.base_min_hz) * norm
        return max(1e6, base_hz * dco_factor * temp_factor)

    def get_active_output_hz(self) -> float:
        cfg = self._configs[self._selected_dco]
        if not cfg.enabled:
            return 0.0
        osc_hz = self.compute_sim_osc_hz(self._selected_dco, cfg.nmos_code)
        return osc_hz / cfg.divider_ratio

    def write_dco_config(self, dco_id: int, config: DCOConfig) -> None:
        self._validate_dco_id(dco_id)
        if not self._connected:
            raise RuntimeError(f"JTAG device '{self.device_id}' is not connected.")
        self._configs[dco_id] = config
        if dco_id == self._selected_dco and self._on_sim_freq_update is not None:
            # Push the actual divided DCO output pin frequency to the simulated scope
            self._on_sim_freq_update(self.get_active_output_hz())

    def select_output_mux(self, dco_id: int) -> None:
        super().select_output_mux(dco_id)
        if self._on_sim_freq_update is not None:
            self._on_sim_freq_update(self.get_active_output_hz())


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
                process_offset_pct=idx * 4.0,  # Slight board-to-board variation
                on_sim_freq_update=on_sim_freq_update,
            )
            mgr.register_device(dev)
        return mgr

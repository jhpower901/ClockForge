"""
Data models for DCO characterization and target-frequency auto-configuration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional


class MatchStatus(str, Enum):
    MATCHED = "MATCHED"
    GREY_ZONE = "GREY_ZONE"  # Hardware cannot reach target within tolerance
    FAILED = "FAILED"        # Measurement or hardware communication failed


@dataclass(frozen=True)
class DCOConfig:
    """
    Configuration for a single DCO.
    - nmos_code: 4-bit integer (0..15) controlling NMOS widths:
        bit0 = 1W, bit1 = 2W, bit2 = 4W, bit3 = 8W
    - div_sel: 4-bit integer (0..15) selecting internal mux divider 2^div_sel (1..32768)
    - enabled: whether this DCO is enabled
    """

    nmos_code: int = 0
    div_sel: int = 15
    enabled: bool = True

    def __post_init__(self) -> None:
        if not (0 <= self.nmos_code <= 15):
            raise ValueError(f"nmos_code must be 0..15, got {self.nmos_code}")
        if not (0 <= self.div_sel <= 15):
            raise ValueError(f"div_sel must be 0..15, got {self.div_sel}")

    @property
    def w1(self) -> bool:
        return bool(self.nmos_code & 0x1)

    @property
    def w2(self) -> bool:
        return bool(self.nmos_code & 0x2)

    @property
    def w4(self) -> bool:
        return bool(self.nmos_code & 0x4)

    @property
    def w8(self) -> bool:
        return bool(self.nmos_code & 0x8)

    @property
    def nmos_bits_str(self) -> str:
        """Human-readable NMOS width string, e.g. '1011 (8W+2W+1W)'."""
        parts = []
        if self.w8:
            parts.append("8W")
        if self.w4:
            parts.append("4W")
        if self.w2:
            parts.append("2W")
        if self.w1:
            parts.append("1W")
        label = "+".join(parts) if parts else "0W"
        return f"{self.nmos_code:04b} ({label})"

    @property
    def divider_ratio(self) -> int:
        return 1 << self.div_sel

    @classmethod
    def from_widths(
        cls,
        w1: bool = False,
        w2: bool = False,
        w4: bool = False,
        w8: bool = False,
        div_sel: int = 15,
        enabled: bool = True,
    ) -> "DCOConfig":
        code = (int(w1) << 0) | (int(w2) << 1) | (int(w4) << 2) | (int(w8) << 3)
        return cls(nmos_code=code, div_sel=div_sel, enabled=enabled)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nmos_code": self.nmos_code,
            "nmos_bits": self.nmos_bits_str,
            "w1": self.w1,
            "w2": self.w2,
            "w4": self.w4,
            "w8": self.w8,
            "div_sel": self.div_sel,
            "divider_ratio": self.divider_ratio,
            "enabled": self.enabled,
        }


@dataclass
class TestCondition:
    """Measurement condition supplied by UI or external Python program."""

    chip_id: str = "CHIP_01"
    temperature_c: float = 25.0
    target_freqs_hz: list[float] = field(default_factory=list)
    tolerance_pct: float = 2.0
    device_ids: list[str] = field(default_factory=list)  # Empty = all connected devices
    dco_ids: list[int] = field(default_factory=lambda: [0, 1])
    obs_div_sel: int = 15  # Internal mux divider used during 16-pt characterization
    verify_on_hw: bool = True  # Apply best config and verify on scope
    samples_per_point: int = 2
    settling_time_s: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CharacterizationPoint:
    nmos_code: int
    obs_div_sel: int
    measured_divided_hz: Optional[float]
    osc_freq_hz: Optional[float]  # Reconstructed base DCO oscillation frequency
    method: str
    valid: bool


@dataclass
class DCOCharacterization:
    """Result of 16-point characterization (nmos_code 0..15) for one DCO."""

    chip_id: str
    temperature_c: float
    device_id: str
    dco_id: int
    obs_div_sel: int
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    points: list[CharacterizationPoint] = field(default_factory=list)

    def valid_points(self) -> list[CharacterizationPoint]:
        return [p for p in self.points if p.valid and p.osc_freq_hz is not None and p.osc_freq_hz > 0]

    def get_osc_freq(self, nmos_code: int) -> Optional[float]:
        for p in self.points:
            if p.nmos_code == nmos_code and p.valid:
                return p.osc_freq_hz
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chip_id": self.chip_id,
            "temperature_c": self.temperature_c,
            "device_id": self.device_id,
            "dco_id": self.dco_id,
            "obs_div_sel": self.obs_div_sel,
            "timestamp": self.timestamp,
            "points": [asdict(p) for p in self.points],
        }


@dataclass
class TargetSearchResult:
    """Result of searching for the best DCOConfig for one target frequency."""

    chip_id: str
    temperature_c: float
    device_id: str
    dco_id: int
    target_hz: float
    tolerance_pct: float
    status: MatchStatus
    best_config: Optional[DCOConfig]
    predicted_hz: Optional[float]
    measured_hz: Optional[float]
    error_pct: Optional[float]
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "chip_id": self.chip_id,
            "temperature_c": self.temperature_c,
            "device_id": self.device_id,
            "dco_id": self.dco_id,
            "target_hz": self.target_hz,
            "tolerance_pct": self.tolerance_pct,
            "status": self.status.value,
            "best_config": self.best_config.to_dict() if self.best_config else None,
            "predicted_hz": self.predicted_hz,
            "measured_hz": self.measured_hz,
            "error_pct": self.error_pct,
            "note": self.note,
        }


def format_freq(hz: Optional[float]) -> str:
    if hz is None:
        return "---"
    if hz >= 1e6:
        return f"{hz / 1e6:.4f} MHz"
    if hz >= 1e3:
        return f"{hz / 1e3:.4f} kHz"
    return f"{hz:.4f} Hz"

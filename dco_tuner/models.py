"""
Data models matching the OSC/DCO schematic netlist:
  - D[3:0]   : 4-bit current-starving NMOS footer on 21-stage DCINV ring oscillator
               (D<0>=1W, D<1>=2W, D<2>=4W, D<3>=8W; D=0 turns off all footers)
  - DIV[3:0] : 4-bit mux select for CLKOUT = genclk / 2^DIV (0..15 -> 1..32768)
  - EN       : Active-high enable (0 = OSC stopped & 15-stage divider reset; 1 = run)
  - DCO_SEL  : Clock source mux (1 = internal OSC_CLK, 0 = external PAD_CLK)
  - CLK_CHECK: Dedicated monitor output, ALWAYS genclk / 2^15 (32,768)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional


CLK_CHECK_DIVIDER = 1 << 15  # 32,768 (default XSTG0..XSTG14 fixed output on CLK_CHECK)


@dataclass(frozen=True)
class DCOSpec:
    """
    Extensible hardware specification for a DCO block.
    Defaults match the OSC/DCO schematic netlist:
      - D[3:0]          : 4 bits (0..15), D=0 turns off all footer NMOS
      - DIV[3:0]        : 4 bits (0..15), internal CLKOUT divider 2^0..2^15
      - CLK_CHECK pin   : fixed 2^15 (32,768) divider
    Users can override any parameter for future chips or custom test setups.
    """

    d_bits: int = 4
    div_bits: int = 4
    clk_check_divider: int = CLK_CHECK_DIVIDER
    d_zero_is_off: bool = True
    custom_div_ratios: Optional[tuple[int, ...]] = None  # Optional non-power-of-2 table

    @property
    def max_d_code(self) -> int:
        return (1 << self.d_bits) - 1

    @property
    def num_d_codes(self) -> int:
        return 1 << self.d_bits

    @property
    def max_div_code(self) -> int:
        if self.custom_div_ratios is not None:
            return len(self.custom_div_ratios) - 1
        return (1 << self.div_bits) - 1

    def divider_ratio_for(self, div_code: int) -> int:
        if self.custom_div_ratios is not None:
            return self.custom_div_ratios[div_code]
        return 1 << div_code

    def all_div_codes(self) -> range:
        return range(self.max_div_code + 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "d_bits": self.d_bits,
            "div_bits": self.div_bits,
            "clk_check_divider": self.clk_check_divider,
            "d_zero_is_off": self.d_zero_is_off,
            "custom_div_ratios": list(self.custom_div_ratios) if self.custom_div_ratios else None,
        }


DEFAULT_DCO_SPEC = DCOSpec()


class MatchStatus(str, Enum):
    MATCHED = "MATCHED"
    GREY_ZONE = "GREY_ZONE"  # Hardware cannot reach target within tolerance
    FAILED = "FAILED"        # Measurement or hardware communication failed


@dataclass(frozen=True)
class DCOConfig:
    """
    Configuration for a single DCO instance matching netlist pins:
      D[d_bits-1:0], DIV[div_bits-1:0], EN, DCO_SEL.
    """

    d: int = 1            # D[3:0] default (0..15, extensible for wider D)
    div: int = 0          # DIV[3:0] default (0..15 -> 2^0..2^15)
    en: bool = True       # EN: 1 = Run, 0 = Stop OSC & Reset divider FFs
    dco_sel: bool = True  # DCO_SEL: 1 = OSC_CLK (internal), 0 = PAD_CLK (external)

    def __post_init__(self) -> None:
        if self.d < 0:
            raise ValueError(f"D code must be >= 0, got {self.d}")
        if self.div < 0:
            raise ValueError(f"DIV code must be >= 0, got {self.div}")

    # Backwards-compatible aliases
    @property
    def nmos_code(self) -> int:
        return self.d

    @property
    def div_sel(self) -> int:
        return self.div

    @property
    def enabled(self) -> bool:
        return self.en

    @property
    def d0(self) -> bool:
        return bool(self.d & 0x1)

    @property
    def d1(self) -> bool:
        return bool(self.d & 0x2)

    @property
    def d2(self) -> bool:
        return bool(self.d & 0x4)

    @property
    def d3(self) -> bool:
        return bool(self.d & 0x8)

    @property
    def d_bits_str(self) -> str:
        """Human-readable D[3:0] string, e.g. '1011 (8W+2W+1W)' or '0000 (OFF)'."""
        parts = []
        if self.d3:
            parts.append("8W")
        if self.d2:
            parts.append("4W")
        if self.d1:
            parts.append("2W")
        if self.d0:
            parts.append("1W")
        label = "+".join(parts) if parts else "OFF"
        return f"{self.d:04b} ({label})"

    @property
    def nmos_bits_str(self) -> str:
        return self.d_bits_str

    @property
    def divider_ratio(self) -> int:
        return 1 << self.div

    @classmethod
    def from_pins(
        cls,
        d0: bool = False,
        d1: bool = False,
        d2: bool = False,
        d3: bool = False,
        div: int = 0,
        en: bool = True,
        dco_sel: bool = True,
    ) -> "DCOConfig":
        d_val = (int(d0) << 0) | (int(d1) << 1) | (int(d2) << 2) | (int(d3) << 3)
        return cls(d=d_val, div=div, en=en, dco_sel=dco_sel)

    @classmethod
    def from_widths(
        cls,
        w1: bool = False,
        w2: bool = False,
        w4: bool = False,
        w8: bool = False,
        div_sel: int = 0,
        enabled: bool = True,
        dco_sel: bool = True,
    ) -> "DCOConfig":
        return cls.from_pins(
            d0=w1, d1=w2, d2=w4, d3=w8, div=div_sel, en=enabled, dco_sel=dco_sel
        )

    def to_pin_dict(self) -> dict[str, int]:
        """Exact netlist pin-level dictionary for FPGA JTAG wrappers."""
        return {
            "D": self.d,
            "D<3>": int(self.d3),
            "D<2>": int(self.d2),
            "D<1>": int(self.d1),
            "D<0>": int(self.d0),
            "DIV": self.div,
            "DIV<3>": (self.div >> 3) & 1,
            "DIV<2>": (self.div >> 2) & 1,
            "DIV<1>": (self.div >> 1) & 1,
            "DIV<0>": (self.div >> 0) & 1,
            "EN": int(self.en),
            "DCO_SEL": int(self.dco_sel),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "D": self.d,
            "D_bits": self.d_bits_str,
            "DIV": self.div,
            "divider_ratio": self.divider_ratio,
            "EN": int(self.en),
            "DCO_SEL": int(self.dco_sel),
            "pins": self.to_pin_dict(),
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
    verify_on_hw: bool = True  # Apply best config and verify via CLK_CHECK
    samples_per_point: int = 2
    settling_time_s: float = 0.25
    # Extensible hardware spec & multi-channel / parallel controls
    dco_spec: DCOSpec = field(default_factory=DCOSpec)
    # Optional mapping: dco_id -> scope channel (e.g. {0: "CHANnel1", 1: "CHANnel2"})
    dco_channel_map: dict[int, str] = field(default_factory=dict)
    parallel_devices: bool = False  # True when each JTAG device has its own measurement source

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CharacterizationPoint:
    d_code: int  # D[3:0] (0..15)
    clk_check_hz: Optional[float]  # Measured on CLK_CHECK pin (always genclk / 2^15)
    osc_freq_hz: Optional[float]   # Reconstructed OSC_CLK = clk_check_hz * 2^15
    method: str
    valid: bool

    @property
    def nmos_code(self) -> int:
        return self.d_code


@dataclass
class DCOCharacterization:
    """Result of 16-point characterization (D[3:0] = 0..15) for one DCO."""

    chip_id: str
    temperature_c: float
    device_id: str
    dco_id: int
    clk_check_divider: int = CLK_CHECK_DIVIDER
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    points: list[CharacterizationPoint] = field(default_factory=list)

    def valid_points(self) -> list[CharacterizationPoint]:
        return [p for p in self.points if p.valid and p.osc_freq_hz is not None and p.osc_freq_hz > 0]

    def get_osc_freq(self, d_code: int) -> Optional[float]:
        for p in self.points:
            if p.d_code == d_code and p.valid:
                return p.osc_freq_hz
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chip_id": self.chip_id,
            "temperature_c": self.temperature_c,
            "device_id": self.device_id,
            "dco_id": self.dco_id,
            "clk_check_divider": self.clk_check_divider,
            "timestamp": self.timestamp,
            "points": [asdict(p) for p in self.points],
        }


@dataclass
class TargetSearchResult:
    """Result of searching for the best DCOConfig (D[3:0], DIV[3:0]) for one target CLKOUT."""

    chip_id: str
    temperature_c: float
    device_id: str
    dco_id: int
    target_hz: float
    tolerance_pct: float
    status: MatchStatus
    best_config: Optional[DCOConfig]
    predicted_hz: Optional[float]  # Predicted CLKOUT = f_osc(D) / 2^DIV
    measured_hz: Optional[float]   # Verified CLKOUT = (CLK_CHECK * 2^15) / 2^DIV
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

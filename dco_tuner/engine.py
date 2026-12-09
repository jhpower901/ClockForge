"""
DCO Characterization & Target-Frequency Auto-Configuration Engine.

Matched to the OSC/DCO schematic netlist:
- External monitor pin `CLK_CHECK` is ALWAYS genclk / 2^15 (32,768),
  independent of `DIV[3:0]`.
- Internal `CLKOUT` = genclk / 2^DIV[3:0] (where `genclk = OSC_CLK` when `DCO_SEL=1`).
- `EN=1` enables both the 21-stage DCINV ring oscillator and the 15-stage divider.
- `D[3:0]=0` turns off all 4 NMOS footers (no oscillation); `D[3:0]=1..15` oscillates.

Workflow:
1. 16-Point Characterization (`characterize_dco`):
   Sweeps `D[3:0] = 0..15` with `EN=1, DCO_SEL=1, DIV=0`. Measures `CLK_CHECK`
   (always 2^15 divided) and reconstructs `f_osc = f_clk_check * 32,768`.
   Gracefully marks `D=0` as non-oscillating (FAIL) without interrupting the sweep.
2. Target Frequency List Auto-Search (`search_target_frequencies`):
   Evaluates all valid `(D[3:0], DIV[3:0])` pairs for `CLKOUT = f_osc(D) / 2^DIV`.
   Applies the best `DCOConfig(d, div, en=True, dco_sel=True)` via JTAG and
   verifies `f_osc` directly on `CLK_CHECK` (keeping scope divider fixed at 32,768!),
   then computes `measured_clkout = (f_clk_check * 32,768) / 2^DIV` and classifies
   as `MATCHED` or `GREY_ZONE`.
"""

from __future__ import annotations

import csv
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from .jtag_wrapper import MockJTAGWrapper, MultiJTAGManager
from .models import (
    CLK_CHECK_DIVIDER,
    CharacterizationPoint,
    DCOCharacterization,
    DCOConfig,
    MatchStatus,
    TargetSearchResult,
    TestCondition,
    format_freq,
)
from .scope_client import FrequencyMeasurementSource


class DCOAutoConfigEngine:
    """Core automation engine usable both as a standalone Python library and inside the UI."""

    def __init__(
        self,
        jtag_manager: MultiJTAGManager,
        scope_source: FrequencyMeasurementSource,
    ) -> None:
        self.jtag_manager = jtag_manager
        self.scope_source = scope_source

        # Cache of characterization tables keyed by (chip_id, temperature_c, device_id, dco_id)
        self.char_cache: dict[tuple[str, float, str, int], DCOCharacterization] = {}
        self._cancel_event = threading.Event()
        self._active_device_id: Optional[str] = None

    def cancel(self) -> None:
        self._cancel_event.set()

    def reset_cancel(self) -> None:
        self._cancel_event.clear()

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def get_active_sim_hz(self) -> float:
        """Helper for LocalSimMeasurementSource to read the active MockJTAGWrapper's CLK_CHECK."""
        if self._active_device_id is not None:
            dev = self.jtag_manager.get_device(self._active_device_id)
            if isinstance(dev, MockJTAGWrapper):
                return dev.get_clk_check_hz()
        for dev in self.jtag_manager.devices():
            if isinstance(dev, MockJTAGWrapper):
                return dev.get_clk_check_hz()
        return 0.0

    def characterize_dco(
        self,
        device_id: str,
        dco_id: int,
        condition: TestCondition,
        on_point: Optional[Callable[[CharacterizationPoint, int, int], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> DCOCharacterization:
        """
        Perform 16-point characterization (D[3:0] = 0..15) for one DCO.
        Sets EN=1, DCO_SEL=1 (internal OSC_CLK), DIV=0, and measures CLK_CHECK (fixed 2^15).
        """
        dev = self.jtag_manager.get_device(device_id)
        if not dev.is_connected:
            dev.connect()
        if isinstance(dev, MockJTAGWrapper):
            dev.set_sim_temperature(condition.temperature_c)

        self._active_device_id = device_id
        dev.select_output_mux(dco_id)
        self.scope_source.set_divider(CLK_CHECK_DIVIDER)

        char = DCOCharacterization(
            chip_id=condition.chip_id,
            temperature_c=condition.temperature_c,
            device_id=device_id,
            dco_id=dco_id,
            clk_check_divider=CLK_CHECK_DIVIDER,
        )

        if on_log:
            on_log(
                f"[{device_id}/DCO{dco_id}] 16-pt Characterization 시작 "
                f"(Chip={condition.chip_id}, Temp={condition.temperature_c:.1f}°C, "
                f"EN=1, DCO_SEL=1, CLK_CHECK=2^15)"
            )

        for d_code in range(16):
            if self.is_cancelled:
                if on_log:
                    on_log(f"[{device_id}/DCO{dco_id}] Characterization 중단됨.")
                break

            cfg = DCOConfig(d=d_code, div=0, en=True, dco_sel=True)
            dev.write_dco_config(dco_id, cfg)
            self.scope_source.set_tag(
                f"{condition.chip_id}|T={condition.temperature_c:.0f}C|{device_id}|DCO{dco_id}|D={d_code:02d}"
            )

            # D=0 turns off all 4 NMOS footers -> use shorter timeout so sweep doesn't stall
            timeout_s = 1.5 if d_code == 0 else 12.0
            sample = self.scope_source.measure_average(
                num_samples=condition.samples_per_point,
                settling_time_s=condition.settling_time_s,
                timeout_s=timeout_s,
            )

            osc_hz = (
                sample.divided_hz * CLK_CHECK_DIVIDER
                if (sample.valid and sample.divided_hz is not None)
                else None
            )
            pt = CharacterizationPoint(
                d_code=d_code,
                clk_check_hz=sample.divided_hz,
                osc_freq_hz=osc_hz,
                method=sample.method,
                valid=sample.valid and osc_hz is not None,
            )
            char.points.append(pt)

            if on_point:
                on_point(pt, d_code + 1, 16)
            if on_log:
                if pt.valid:
                    on_log(
                        f"  D={d_code:2d} ({cfg.d_bits_str}) -> "
                        f"CLK_CHECK={format_freq(pt.clk_check_hz)} | "
                        f"OSC_CLK={format_freq(pt.osc_freq_hz)} ({pt.method})"
                    )
                else:
                    on_log(
                        f"  D={d_code:2d} ({cfg.d_bits_str}) -> 발진 없음 / 측정 불가 ({pt.method})"
                    )

        key = (condition.chip_id, condition.temperature_c, device_id, dco_id)
        self.char_cache[key] = char
        return char

    @staticmethod
    def find_best_candidate(
        char: DCOCharacterization,
        target_hz: float,
    ) -> tuple[Optional[DCOConfig], Optional[float], Optional[float]]:
        """
        Evaluate all valid (D[3:0], DIV[3:0]) combinations using the 16-pt table:
          CLKOUT = f_osc(D) / 2^DIV
        Returns (best_config, predicted_clkout_hz, signed_error_pct).
        """
        valid_pts = char.valid_points()
        if not valid_pts or target_hz <= 0:
            return None, None, None

        best_cfg: Optional[DCOConfig] = None
        best_pred: Optional[float] = None
        best_abs_err = float("inf")
        best_signed_err = 0.0

        for pt in valid_pts:
            assert pt.osc_freq_hz is not None
            for div_code in range(16):
                pred_hz = pt.osc_freq_hz / (1 << div_code)
                signed_err = ((pred_hz - target_hz) / target_hz) * 100.0
                abs_err = abs(signed_err)
                if abs_err < best_abs_err:
                    best_abs_err = abs_err
                    best_signed_err = signed_err
                    best_pred = pred_hz
                    best_cfg = DCOConfig(d=pt.d_code, div=div_code, en=True, dco_sel=True)

        return best_cfg, best_pred, best_signed_err

    @staticmethod
    def _explain_grey_zone(char: DCOCharacterization, target_hz: float, err_pct: float) -> str:
        valid_osc = [p.osc_freq_hz for p in char.valid_points() if p.osc_freq_hz is not None]
        if not valid_osc:
            return "유효한 16-pt 특성 측정값 없음"
        max_possible = max(valid_osc)  # DIV = 0 (2^0 = 1)
        min_possible = min(valid_osc) / CLK_CHECK_DIVIDER  # DIV = 15 (2^15)
        if target_hz > max_possible:
            return f"최대 발진 주파수({format_freq(max_possible)}) 초과"
        if target_hz < min_possible:
            return f"최소 분주 주파수({format_freq(min_possible)}) 미만"
        return f"D[3:0]/DIV[3:0] 스텝 간 회색 지대 (최근접 오차 {err_pct:+.2f}%)"

    def search_target_frequencies(
        self,
        device_id: str,
        dco_id: int,
        condition: TestCondition,
        char: Optional[DCOCharacterization] = None,
        on_result: Optional[Callable[[TargetSearchResult, int, int], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> list[TargetSearchResult]:
        """
        Find optimal (D[3:0], DIV[3:0]) for each target CLKOUT in `condition.target_freqs_hz`.
        Applies the config via JTAG and verifies via fixed 2^15 CLK_CHECK pin on oscilloscope.
        """
        key = (condition.chip_id, condition.temperature_c, device_id, dco_id)
        if char is None:
            char = self.char_cache.get(key)
        if char is None or not char.valid_points():
            char = self.characterize_dco(device_id, dco_id, condition, on_log=on_log)

        dev = self.jtag_manager.get_device(device_id)
        if not dev.is_connected:
            dev.connect()
        if isinstance(dev, MockJTAGWrapper):
            dev.set_sim_temperature(condition.temperature_c)

        self._active_device_id = device_id
        dev.select_output_mux(dco_id)
        # CLK_CHECK is ALWAYS 2^15 divided
        self.scope_source.set_divider(CLK_CHECK_DIVIDER)

        results: list[TargetSearchResult] = []
        total = len(condition.target_freqs_hz)

        if on_log:
            on_log(
                f"[{device_id}/DCO{dco_id}] 목표 CLKOUT {total}개 자동 탐색 시작 "
                f"(허용 오차 ±{condition.tolerance_pct:.2f}%, 검증: CLK_CHECK 2^15 고정)"
            )

        for idx, target_hz in enumerate(condition.target_freqs_hz):
            if self.is_cancelled:
                break

            best_cfg, pred_hz, pred_err_pct = self.find_best_candidate(char, target_hz)
            if best_cfg is None or pred_hz is None or pred_err_pct is None:
                res = TargetSearchResult(
                    chip_id=condition.chip_id,
                    temperature_c=condition.temperature_c,
                    device_id=device_id,
                    dco_id=dco_id,
                    target_hz=target_hz,
                    tolerance_pct=condition.tolerance_pct,
                    status=MatchStatus.FAILED,
                    best_config=None,
                    predicted_hz=None,
                    measured_hz=None,
                    error_pct=None,
                    note="특성 테이블이 비어 탐색 불가",
                )
                results.append(res)
                if on_result:
                    on_result(res, idx + 1, total)
                continue

            # Write final DCOConfig (D[3:0], DIV[3:0], EN=1, DCO_SEL=1) to FPGA
            dev.write_dco_config(dco_id, best_cfg)

            measured_hz: Optional[float] = None
            final_err_pct = pred_err_pct
            note = ""

            if condition.verify_on_hw:
                self.scope_source.set_tag(
                    f"{condition.chip_id}|{device_id}|DCO{dco_id}|D={best_cfg.d}|DIV={best_cfg.div}"
                )
                sample = self.scope_source.measure_average(
                    num_samples=condition.samples_per_point,
                    settling_time_s=condition.settling_time_s,
                )
                if sample.valid and sample.divided_hz is not None:
                    measured_osc = sample.divided_hz * CLK_CHECK_DIVIDER
                    measured_hz = measured_osc / best_cfg.divider_ratio
                    final_err_pct = ((measured_hz - target_hz) / target_hz) * 100.0

            if abs(final_err_pct) <= condition.tolerance_pct:
                status = MatchStatus.MATCHED
                note = "허용 오차 내 매칭 완료 (CLK_CHECK 검증)" if measured_hz else "예측 매칭 완료"
            else:
                status = MatchStatus.GREY_ZONE
                note = self._explain_grey_zone(char, target_hz, final_err_pct)

            res = TargetSearchResult(
                chip_id=condition.chip_id,
                temperature_c=condition.temperature_c,
                device_id=device_id,
                dco_id=dco_id,
                target_hz=target_hz,
                tolerance_pct=condition.tolerance_pct,
                status=status,
                best_config=best_cfg,
                predicted_hz=pred_hz,
                measured_hz=measured_hz,
                error_pct=final_err_pct,
                note=note,
            )
            results.append(res)

            if on_result:
                on_result(res, idx + 1, total)
            if on_log:
                on_log(
                    f"  [{status.value:9s}] Target={format_freq(target_hz)} -> "
                    f"D={best_cfg.d:2d}({best_cfg.d_bits_str}), DIV={best_cfg.div:2d}(2^{best_cfg.div}) | "
                    f"CLKOUT={format_freq(measured_hz or pred_hz)} (Err={final_err_pct:+.2f}%) | {note}"
                )

        return results

    def run_condition(
        self,
        condition: TestCondition,
        force_recharacterize: bool = True,
        on_char_point: Optional[Callable[[str, int, CharacterizationPoint, int, int], None]] = None,
        on_char_done: Optional[Callable[[DCOCharacterization], None]] = None,
        on_search_result: Optional[Callable[[TargetSearchResult, int, int], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> tuple[list[DCOCharacterization], list[TargetSearchResult]]:
        """Execute a full TestCondition across all specified JTAG devices and DCOs."""
        self.reset_cancel()
        device_ids = condition.device_ids if condition.device_ids else self.jtag_manager.device_ids
        all_chars: list[DCOCharacterization] = []
        all_results: list[TargetSearchResult] = []

        for dev_id in device_ids:
            if self.is_cancelled:
                break
            dev = self.jtag_manager.get_device(dev_id)
            dco_ids = [d for d in condition.dco_ids if d in dev.dco_ids]
            for dco_id in dco_ids:
                if self.is_cancelled:
                    break
                key = (condition.chip_id, condition.temperature_c, dev_id, dco_id)
                char = None if force_recharacterize else self.char_cache.get(key)
                if char is None:
                    char = self.characterize_dco(
                        device_id=dev_id,
                        dco_id=dco_id,
                        condition=condition,
                        on_point=(
                            (lambda pt, cur, tot, _d=dev_id, _c=dco_id: on_char_point(_d, _c, pt, cur, tot))
                            if on_char_point
                            else None
                        ),
                        on_log=on_log,
                    )
                all_chars.append(char)
                if on_char_done:
                    on_char_done(char)

                if condition.target_freqs_hz and not self.is_cancelled:
                    res_list = self.search_target_frequencies(
                        device_id=dev_id,
                        dco_id=dco_id,
                        condition=condition,
                        char=char,
                        on_result=on_search_result,
                        on_log=on_log,
                    )
                    all_results.extend(res_list)

        return all_chars, all_results

    @staticmethod
    def export_results(
        output_dir: str | Path,
        chip_id: str,
        temperature_c: float,
        chars: list[DCOCharacterization],
        results: list[TargetSearchResult],
    ) -> tuple[Path, Path]:
        """Export characterization + target search results to JSON and CSV."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_chip = chip_id.replace(" ", "_")
        base = f"clockforge_{safe_chip}_T{temperature_c:.0f}C_{stamp}"

        json_path = out_dir / f"{base}.json"
        payload = {
            "chip_id": chip_id,
            "temperature_c": temperature_c,
            "timestamp": stamp,
            "characterizations": [c.to_dict() for c in chars],
            "target_search_results": [r.to_dict() for r in results],
        }
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        csv_path = out_dir / f"{base}_targets.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "Chip_ID",
                    "Temp_C",
                    "Device_ID",
                    "DCO_ID",
                    "Target_CLKOUT_Hz",
                    "Status",
                    "D[3:0]",
                    "D_Bits",
                    "DIV[3:0]",
                    "Divider_Ratio",
                    "EN",
                    "DCO_SEL",
                    "Predicted_CLKOUT_Hz",
                    "Measured_CLKOUT_Hz",
                    "Error_Pct",
                    "Note",
                ]
            )
            for r in results:
                cfg = r.best_config
                writer.writerow(
                    [
                        r.chip_id,
                        f"{r.temperature_c:.1f}",
                        r.device_id,
                        r.dco_id,
                        f"{r.target_hz:.2f}",
                        r.status.value,
                        cfg.d if cfg else "",
                        cfg.d_bits_str if cfg else "",
                        cfg.div if cfg else "",
                        cfg.divider_ratio if cfg else "",
                        int(cfg.en) if cfg else "",
                        int(cfg.dco_sel) if cfg else "",
                        f"{r.predicted_hz:.2f}" if r.predicted_hz is not None else "",
                        f"{r.measured_hz:.2f}" if r.measured_hz is not None else "",
                        f"{r.error_pct:.3f}" if r.error_pct is not None else "",
                        r.note,
                    ]
                )

        return json_path, csv_path

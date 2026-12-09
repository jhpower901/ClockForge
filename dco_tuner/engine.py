"""
DCO Characterization & Target-Frequency Auto-Configuration Engine.

Capabilities:
1. 16-Point DCO Characterization:
   Sweeps 4-bit NMOS width (0..15) with an observation divider (default 2^15)
   to map the complete oscillation frequency table f_osc[0..15] for each DCO.
2. Target Frequency List Auto-Search:
   Evaluates all 16 (NMOS) x 16 (internal mux divider 2^0..2^15) = 256 hardware
   states against each target frequency, optionally applies & verifies on the
   FPGA + oscilloscope, and classifies each target as MATCHED or GREY_ZONE.
3. Multi-JTAG / Multi-DCO orchestration + CSV/JSON result export.
"""

from __future__ import annotations

import csv
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from .jtag_wrapper import JTAGDeviceWrapper, MockJTAGWrapper, MultiJTAGManager
from .models import (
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
        max_direct_verify_hz: float = 20e6,
    ) -> None:
        self.jtag_manager = jtag_manager
        self.scope_source = scope_source
        self.max_direct_verify_hz = max_direct_verify_hz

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
        """Helper for LocalSimMeasurementSource to read the currently selected MockJTAGWrapper."""
        if self._active_device_id is not None:
            dev = self.jtag_manager.get_device(self._active_device_id)
            if isinstance(dev, MockJTAGWrapper):
                return dev.get_active_output_hz()
        for dev in self.jtag_manager.devices():
            if isinstance(dev, MockJTAGWrapper):
                return dev.get_active_output_hz()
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
        Perform 16-point characterization (4-bit NMOS code 0..15) for one DCO.
        Fixes internal mux divider to `condition.obs_div_sel` (default 15 -> 2^15)
        so even 900 MHz DCOs divide down to ~27.47 kHz for the oscilloscope.
        """
        dev = self.jtag_manager.get_device(device_id)
        if not dev.is_connected:
            dev.connect()
        if isinstance(dev, MockJTAGWrapper):
            dev.set_sim_temperature(condition.temperature_c)

        self._active_device_id = device_id
        dev.select_output_mux(dco_id)

        obs_div_sel = condition.obs_div_sel
        obs_divider = 1 << obs_div_sel
        self.scope_source.set_divider(obs_divider)

        char = DCOCharacterization(
            chip_id=condition.chip_id,
            temperature_c=condition.temperature_c,
            device_id=device_id,
            dco_id=dco_id,
            obs_div_sel=obs_div_sel,
        )

        if on_log:
            on_log(
                f"[{device_id}/DCO{dco_id}] 16-pt Characterization 시작 "
                f"(Chip={condition.chip_id}, Temp={condition.temperature_c:.1f}°C, ObsDiv=2^{obs_div_sel})"
            )

        for code in range(16):
            if self.is_cancelled:
                if on_log:
                    on_log(f"[{device_id}/DCO{dco_id}] Characterization 중단됨.")
                break

            cfg = DCOConfig(nmos_code=code, div_sel=obs_div_sel, enabled=True)
            dev.write_dco_config(dco_id, cfg)
            self.scope_source.set_tag(
                f"{condition.chip_id}|T={condition.temperature_c:.0f}C|{device_id}|DCO{dco_id}|NMOS={code:02d}"
            )

            sample = self.scope_source.measure_average(
                num_samples=condition.samples_per_point,
                settling_time_s=condition.settling_time_s,
            )

            osc_hz = (
                sample.divided_hz * obs_divider
                if (sample.valid and sample.divided_hz is not None)
                else None
            )
            pt = CharacterizationPoint(
                nmos_code=code,
                obs_div_sel=obs_div_sel,
                measured_divided_hz=sample.divided_hz,
                osc_freq_hz=osc_hz,
                method=sample.method,
                valid=sample.valid and osc_hz is not None,
            )
            char.points.append(pt)

            if on_point:
                on_point(pt, code + 1, 16)
            if on_log:
                on_log(
                    f"  NMOS={code:2d} ({cfg.nmos_bits_str}) -> "
                    f"Div={format_freq(pt.measured_divided_hz)} | f_osc={format_freq(pt.osc_freq_hz)} ({pt.method})"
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
        Evaluate all 16 (nmos_code) x 16 (div_sel 0..15) combinations using
        the 16-point characterization table.
        Returns (best_config, predicted_hz, signed_error_pct).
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
            for div_sel in range(16):
                pred_hz = pt.osc_freq_hz / (1 << div_sel)
                signed_err = ((pred_hz - target_hz) / target_hz) * 100.0
                abs_err = abs(signed_err)
                if abs_err < best_abs_err:
                    best_abs_err = abs_err
                    best_signed_err = signed_err
                    best_pred = pred_hz
                    best_cfg = DCOConfig(nmos_code=pt.nmos_code, div_sel=div_sel, enabled=True)

        return best_cfg, best_pred, best_signed_err

    @staticmethod
    def _explain_grey_zone(char: DCOCharacterization, target_hz: float, err_pct: float) -> str:
        valid_osc = [p.osc_freq_hz for p in char.valid_points() if p.osc_freq_hz is not None]
        if not valid_osc:
            return "유효한 16-pt 특성 측정값 없음"
        max_possible = max(valid_osc)  # div_sel = 0 (2^0 = 1)
        min_possible = min(valid_osc) / (1 << 15)  # div_sel = 15 (2^15)
        if target_hz > max_possible:
            return f"최대 발진 주파수({format_freq(max_possible)}) 초과"
        if target_hz < min_possible:
            return f"최소 분주 주파수({format_freq(min_possible)}) 미만"
        return f"NMOS/분주비 스텝 간 회색 지대 (최근접 오차 {err_pct:+.2f}%)"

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
        Search optimal DCOConfig for each target frequency in `condition.target_freqs_hz`.
        Uses cached or newly measured 16-point characterization, applies best config to FPGA,
        optionally verifies on scope, and flags MATCHED vs GREY_ZONE.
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

        results: list[TargetSearchResult] = []
        total = len(condition.target_freqs_hz)

        if on_log:
            on_log(
                f"[{device_id}/DCO{dco_id}] 목표 주파수 {total}개 자동 탐색 시작 "
                f"(허용 오차 ±{condition.tolerance_pct:.2f}%)"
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

            measured_hz: Optional[float] = None
            final_err_pct = pred_err_pct
            note = ""

            if condition.verify_on_hw:
                # Apply the chosen config to FPGA via JTAG
                if pred_hz <= self.max_direct_verify_hz:
                    # Direct measurement at the chosen div_sel
                    dev.write_dco_config(dco_id, best_cfg)
                    self.scope_source.set_divider(1)
                    self.scope_source.set_tag(
                        f"{condition.chip_id}|{device_id}|DCO{dco_id}|TGT={format_freq(target_hz)}"
                    )
                    sample = self.scope_source.measure_average(
                        num_samples=condition.samples_per_point,
                        settling_time_s=condition.settling_time_s,
                    )
                    if sample.valid and sample.divided_hz is not None:
                        measured_hz = sample.divided_hz
                        final_err_pct = ((measured_hz - target_hz) / target_hz) * 100.0
                else:
                    # High frequency (> scope direct limit): verify via obs_div_sel, then apply final div_sel
                    obs_div = 1 << condition.obs_div_sel
                    obs_cfg = DCOConfig(
                        nmos_code=best_cfg.nmos_code,
                        div_sel=condition.obs_div_sel,
                        enabled=True,
                    )
                    dev.write_dco_config(dco_id, obs_cfg)
                    self.scope_source.set_divider(obs_div)
                    self.scope_source.set_tag(
                        f"{condition.chip_id}|{device_id}|DCO{dco_id}|VERIFY_OBS"
                    )
                    sample = self.scope_source.measure_average(
                        num_samples=condition.samples_per_point,
                        settling_time_s=condition.settling_time_s,
                    )
                    # Now set the actual target config on the FPGA
                    dev.write_dco_config(dco_id, best_cfg)
                    if sample.valid and sample.divided_hz is not None:
                        measured_osc = sample.divided_hz * obs_div
                        measured_hz = measured_osc / best_cfg.divider_ratio
                        final_err_pct = ((measured_hz - target_hz) / target_hz) * 100.0
                        note = f"2^{condition.obs_div_sel} 관측분주로 검증 후 div=2^{best_cfg.div_sel} 적용"
            else:
                dev.write_dco_config(dco_id, best_cfg)

            if abs(final_err_pct) <= condition.tolerance_pct:
                status = MatchStatus.MATCHED
                if not note:
                    note = "허용 오차 내 매칭 완료"
            else:
                status = MatchStatus.GREY_ZONE
                gz_reason = self._explain_grey_zone(char, target_hz, final_err_pct)
                note = f"{gz_reason} | {note}" if note else gz_reason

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
                    f"NMOS={best_cfg.nmos_code:2d}({best_cfg.nmos_bits_str}), Div=2^{best_cfg.div_sel} | "
                    f"Meas={format_freq(measured_hz or pred_hz)} (Err={final_err_pct:+.2f}%) | {note}"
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
        """
        Execute a full TestCondition across all specified JTAG devices and DCOs.
        """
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
        base = f"dco_{safe_chip}_T{temperature_c:.0f}C_{stamp}"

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
                    "Target_Hz",
                    "Status",
                    "NMOS_Code",
                    "NMOS_Bits",
                    "Div_Sel",
                    "Divider_Ratio",
                    "Predicted_Hz",
                    "Measured_Hz",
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
                        cfg.nmos_code if cfg else "",
                        cfg.nmos_bits_str if cfg else "",
                        cfg.div_sel if cfg else "",
                        cfg.divider_ratio if cfg else "",
                        f"{r.predicted_hz:.2f}" if r.predicted_hz is not None else "",
                        f"{r.measured_hz:.2f}" if r.measured_hz is not None else "",
                        f"{r.error_pct:.3f}" if r.error_pct is not None else "",
                        r.note,
                    ]
                )

        return json_path, csv_path

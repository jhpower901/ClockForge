"""
Extensible DCO Characterization & Target-Frequency Auto-Configuration Engine.

Default hardware spec matches the OSC/DCO schematic netlist:
  - D[3:0]   : 4 bits (0..15), D=0 turns off all footer NMOS
  - DIV[3:0] : 4 bits (0..15 -> 2^0..2^15)
  - CLK_CHECK: fixed 2^15 (32,768) divider

Extensibility & Concurrency:
  - All bit-widths, CLK_CHECK divider ratio, and custom divider tables are
    configurable via `condition.dco_spec` (DCOSpec).
  - Multi-channel oscilloscope auto-switching via `condition.dco_channel_map`
    (e.g., {0: "CHANnel1", 1: "CHANnel2"}).
  - True parallel Multi-JTAG execution (`condition.parallel_devices=True`) when
    per-device measurement sources are registered in `device_sources` (e.g.,
    multiple scopes or per-FPGA internal frequency counters).
  - Simultaneous multi-FPGA / multi-DCO configuration via `apply_configs_parallel()`.
"""

from __future__ import annotations

import csv
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from .jtag_wrapper import MockJTAGWrapper, MultiJTAGManager
from .models import (
    CharacterizationPoint,
    DCOCharacterization,
    DCOConfig,
    DCOSpec,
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
        device_sources: Optional[dict[str, FrequencyMeasurementSource]] = None,
    ) -> None:
        self.jtag_manager = jtag_manager
        self.scope_source = scope_source
        # Optional per-JTAG-device measurement source for true parallel multi-device testing
        self.device_sources: dict[str, FrequencyMeasurementSource] = dict(device_sources or {})

        # Cache of characterization tables keyed by (chip_id, temperature_c, device_id, dco_id)
        self.char_cache: dict[tuple[str, float, str, int], DCOCharacterization] = {}
        self._cache_lock = threading.Lock()
        self._shared_scope_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._active_device_id: Optional[str] = None

    def register_device_source(self, device_id: str, source: FrequencyMeasurementSource) -> None:
        """Bind a dedicated measurement source (scope or FPGA counter) to one JTAG device."""
        self.device_sources[device_id] = source

    def get_source_for_device(self, device_id: str) -> FrequencyMeasurementSource:
        return self.device_sources.get(device_id, self.scope_source)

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

    def apply_configs_parallel(
        self,
        config_map: dict[tuple[str, int], DCOConfig],
        max_workers: int = 8,
    ) -> None:
        """
        Simultaneously write DCO configs across multiple JTAG devices and DCOs.
        Each JTAG device runs in parallel; multiple DCOs on the same JTAG device
        are written sequentially on that device's JTAG link.
        """
        by_device: dict[str, list[tuple[int, DCOConfig]]] = {}
        for (dev_id, dco_id), cfg in config_map.items():
            by_device.setdefault(dev_id, []).append((dco_id, cfg))

        def _write_one_device(dev_id: str, items: list[tuple[int, DCOConfig]]) -> None:
            dev = self.jtag_manager.get_device(dev_id)
            if not dev.is_connected:
                dev.connect()
            for dco_id, cfg in items:
                dev.write_dco_config(dco_id, cfg)

        with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(by_device)))) as pool:
            futs = [pool.submit(_write_one_device, dev_id, items) for dev_id, items in by_device.items()]
            for f in as_completed(futs):
                f.result()

    def characterize_dco(
        self,
        device_id: str,
        dco_id: int,
        condition: TestCondition,
        on_point: Optional[Callable[[CharacterizationPoint, int, int], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> DCOCharacterization:
        """
        Perform full D-code characterization (default 16-pt: D[3:0] = 0..15) for one DCO.
        Uses `condition.dco_spec` for extensible bit-width and CLK_CHECK divider ratio.
        """
        spec = condition.dco_spec
        clk_check_div = max(1, spec.clk_check_divider)
        source = self.get_source_for_device(device_id)
        uses_shared = source is self.scope_source

        dev = self.jtag_manager.get_device(device_id)
        if not dev.is_connected:
            dev.connect()
        if isinstance(dev, MockJTAGWrapper):
            dev.set_sim_temperature(condition.temperature_c)

        char = DCOCharacterization(
            chip_id=condition.chip_id,
            temperature_c=condition.temperature_c,
            device_id=device_id,
            dco_id=dco_id,
            clk_check_divider=clk_check_div,
        )

        if on_log:
            ch_info = (
                f", Ch={condition.dco_channel_map[dco_id]}"
                if dco_id in condition.dco_channel_map
                else ""
            )
            on_log(
                f"[{device_id}/DCO{dco_id}] {spec.num_d_codes}-pt Characterization 시작 "
                f"(Chip={condition.chip_id}, Temp={condition.temperature_c:.1f}°C, "
                f"CLK_CHECK_Div={clk_check_div}{ch_info})"
            )

        def _run_sweep() -> None:
            self._active_device_id = device_id
            dev.select_output_mux(dco_id)
            if dco_id in condition.dco_channel_map:
                source.set_channel(condition.dco_channel_map[dco_id])
            source.set_divider(clk_check_div)

            for d_code in range(spec.num_d_codes):
                if self.is_cancelled:
                    if on_log:
                        on_log(f"[{device_id}/DCO{dco_id}] Characterization 중단됨.")
                    break

                cfg = DCOConfig(d=d_code, div=0, en=True, dco_sel=True)
                dev.write_dco_config(dco_id, cfg)
                source.set_tag(
                    f"{condition.chip_id}|T={condition.temperature_c:.0f}C|{device_id}|DCO{dco_id}|D={d_code:02d}"
                )

                timeout_s = 1.5 if (d_code == 0 and spec.d_zero_is_off) else 12.0
                sample = source.measure_average(
                    num_samples=condition.samples_per_point,
                    settling_time_s=condition.settling_time_s,
                    timeout_s=timeout_s,
                )

                osc_hz = (
                    sample.divided_hz * clk_check_div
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
                    on_point(pt, d_code + 1, spec.num_d_codes)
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

        if uses_shared:
            with self._shared_scope_lock:
                _run_sweep()
        else:
            _run_sweep()

        key = (condition.chip_id, condition.temperature_c, device_id, dco_id)
        with self._cache_lock:
            self.char_cache[key] = char
        return char

    @staticmethod
    def find_best_candidate(
        char: DCOCharacterization,
        target_hz: float,
        spec: Optional[DCOSpec] = None,
    ) -> tuple[Optional[DCOConfig], Optional[float], Optional[float]]:
        """
        Evaluate all valid (D, DIV) combinations using the characterization table
        and extensible DCOSpec divider ratios:
          CLKOUT = f_osc(D) / spec.divider_ratio_for(DIV)
        """
        if spec is None:
            spec = DCOSpec()
        valid_pts = char.valid_points()
        if not valid_pts or target_hz <= 0:
            return None, None, None

        best_cfg: Optional[DCOConfig] = None
        best_pred: Optional[float] = None
        best_abs_err = float("inf")
        best_signed_err = 0.0

        for pt in valid_pts:
            assert pt.osc_freq_hz is not None
            for div_code in spec.all_div_codes():
                ratio = spec.divider_ratio_for(div_code)
                pred_hz = pt.osc_freq_hz / ratio
                signed_err = ((pred_hz - target_hz) / target_hz) * 100.0
                abs_err = abs(signed_err)
                if abs_err < best_abs_err:
                    best_abs_err = abs_err
                    best_signed_err = signed_err
                    best_pred = pred_hz
                    best_cfg = DCOConfig(d=pt.d_code, div=div_code, en=True, dco_sel=True)

        return best_cfg, best_pred, best_signed_err

    @staticmethod
    def _explain_grey_zone(
        char: DCOCharacterization,
        target_hz: float,
        err_pct: float,
        spec: DCOSpec,
    ) -> str:
        valid_osc = [p.osc_freq_hz for p in char.valid_points() if p.osc_freq_hz is not None]
        if not valid_osc:
            return "유효한 특성 측정값 없음"
        min_ratio = min(spec.divider_ratio_for(c) for c in spec.all_div_codes())
        max_ratio = max(spec.divider_ratio_for(c) for c in spec.all_div_codes())
        max_possible = max(valid_osc) / min_ratio
        min_possible = min(valid_osc) / max_ratio
        if target_hz > max_possible:
            return f"최대 출력 주파수({format_freq(max_possible)}) 초과"
        if target_hz < min_possible:
            return f"최소 분주 주파수({format_freq(min_possible)}) 미만"
        return f"D/DIV 스텝 간 회색 지대 (최근접 오차 {err_pct:+.2f}%)"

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
        Find optimal (D, DIV) for each target CLKOUT in `condition.target_freqs_hz`.
        Applies config via JTAG and verifies via CLK_CHECK (`spec.clk_check_divider`).
        """
        spec = condition.dco_spec
        clk_check_div = max(1, spec.clk_check_divider)
        source = self.get_source_for_device(device_id)
        uses_shared = source is self.scope_source

        key = (condition.chip_id, condition.temperature_c, device_id, dco_id)
        if char is None:
            with self._cache_lock:
                char = self.char_cache.get(key)
        if char is None or not char.valid_points():
            char = self.characterize_dco(device_id, dco_id, condition, on_log=on_log)

        dev = self.jtag_manager.get_device(device_id)
        if not dev.is_connected:
            dev.connect()
        if isinstance(dev, MockJTAGWrapper):
            dev.set_sim_temperature(condition.temperature_c)

        results: list[TargetSearchResult] = []
        total = len(condition.target_freqs_hz)

        if on_log:
            on_log(
                f"[{device_id}/DCO{dco_id}] 목표 CLKOUT {total}개 자동 탐색 시작 "
                f"(허용 오차 ±{condition.tolerance_pct:.2f}%, CLK_CHECK_Div={clk_check_div})"
            )

        def _run_search() -> None:
            self._active_device_id = device_id
            dev.select_output_mux(dco_id)
            if dco_id in condition.dco_channel_map:
                source.set_channel(condition.dco_channel_map[dco_id])
            source.set_divider(clk_check_div)

            for idx, target_hz in enumerate(condition.target_freqs_hz):
                if self.is_cancelled:
                    break

                best_cfg, pred_hz, pred_err_pct = self.find_best_candidate(char, target_hz, spec=spec)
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

                dev.write_dco_config(dco_id, best_cfg)

                measured_hz: Optional[float] = None
                final_err_pct = pred_err_pct
                note = ""

                if condition.verify_on_hw:
                    source.set_tag(
                        f"{condition.chip_id}|{device_id}|DCO{dco_id}|D={best_cfg.d}|DIV={best_cfg.div}"
                    )
                    sample = source.measure_average(
                        num_samples=condition.samples_per_point,
                        settling_time_s=condition.settling_time_s,
                    )
                    if sample.valid and sample.divided_hz is not None:
                        measured_osc = sample.divided_hz * clk_check_div
                        measured_hz = measured_osc / spec.divider_ratio_for(best_cfg.div)
                        final_err_pct = ((measured_hz - target_hz) / target_hz) * 100.0

                if abs(final_err_pct) <= condition.tolerance_pct:
                    status = MatchStatus.MATCHED
                    note = "허용 오차 내 매칭 완료 (CLK_CHECK 검증)" if measured_hz else "예측 매칭 완료"
                else:
                    status = MatchStatus.GREY_ZONE
                    note = self._explain_grey_zone(char, target_hz, final_err_pct, spec)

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
                    ratio = spec.divider_ratio_for(best_cfg.div)
                    on_log(
                        f"  [{status.value:9s}] Target={format_freq(target_hz)} -> "
                        f"D={best_cfg.d:2d}({best_cfg.d_bits_str}), DIV={best_cfg.div:2d}(/{ratio}) | "
                        f"CLKOUT={format_freq(measured_hz or pred_hz)} (Err={final_err_pct:+.2f}%) | {note}"
                    )

        if uses_shared:
            with self._shared_scope_lock:
                _run_search()
        else:
            _run_search()

        return results

    def _run_single_device(
        self,
        dev_id: str,
        condition: TestCondition,
        force_recharacterize: bool,
        on_char_point,
        on_char_done,
        on_search_result,
        on_log,
    ) -> tuple[list[DCOCharacterization], list[TargetSearchResult]]:
        dev_chars: list[DCOCharacterization] = []
        dev_results: list[TargetSearchResult] = []
        dev = self.jtag_manager.get_device(dev_id)
        dco_ids = [d for d in condition.dco_ids if d in dev.dco_ids]

        for dco_id in dco_ids:
            if self.is_cancelled:
                break
            key = (condition.chip_id, condition.temperature_c, dev_id, dco_id)
            with self._cache_lock:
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
            dev_chars.append(char)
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
                dev_results.extend(res_list)

        return dev_chars, dev_results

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
        If `condition.parallel_devices=True` and multiple devices have dedicated
        measurement sources, devices execute concurrently in parallel threads.
        """
        self.reset_cancel()
        device_ids = condition.device_ids if condition.device_ids else self.jtag_manager.device_ids
        all_chars: list[DCOCharacterization] = []
        all_results: list[TargetSearchResult] = []

        if condition.parallel_devices and len(device_ids) > 1:
            if on_log:
                on_log(f"[Engine] 다중 JTAG 병렬 모드 실행 ({len(device_ids)}개 장치 동시 실행)")
            with ThreadPoolExecutor(max_workers=len(device_ids)) as pool:
                futs = [
                    pool.submit(
                        self._run_single_device,
                        dev_id,
                        condition,
                        force_recharacterize,
                        on_char_point,
                        on_char_done,
                        on_search_result,
                        on_log,
                    )
                    for dev_id in device_ids
                ]
                for f in as_completed(futs):
                    dc, dr = f.result()
                    all_chars.extend(dc)
                    all_results.extend(dr)
        else:
            for dev_id in device_ids:
                if self.is_cancelled:
                    break
                dc, dr = self._run_single_device(
                    dev_id,
                    condition,
                    force_recharacterize,
                    on_char_point,
                    on_char_done,
                    on_search_result,
                    on_log,
                )
                all_chars.extend(dc)
                all_results.extend(dr)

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
                    "D_Code",
                    "D_Bits",
                    "DIV_Code",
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

"""
DCO Characterization & Target-Frequency Auto-Config UI (PySide6 + pyqtgraph).

Uses the `dco_tuner` library to:
- Manage multiple JTAG devices and multiple DCOs (2 DCOs/device default)
- Run 16-point DCO characterization (4-bit NMOS: 1W, 2W, 4W, 8W) and plot f_osc curves
- Auto-search optimal (NMOS, 2^div_sel) config for a list of target frequencies
- Explicitly detect and highlight hardware GREY_ZONE targets
- Accept measurement conditions (temp, chip_id, target_freqs) from UI OR external
  Python scripts over TCP NDJSON (127.0.0.1:5056)
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import pyqtgraph as pg
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from dco_tuner import (
    DCOAutoConfigEngine,
    DCOCharacterization,
    DCOConfig,
    ExternalConditionServer,
    LocalSimMeasurementSource,
    MatchStatus,
    MultiJTAGManager,
    ScopeIPCClient,
    TargetSearchResult,
    TestCondition,
    format_freq,
)


CURVE_COLORS = ["#00e676", "#4fc3f7", "#ffd54f", "#ff7043", "#ce93d8", "#80cbc4"]


def parse_freq_list(text: str) -> list[float]:
    """
    Parse comma/newline/space separated frequencies with optional unit suffixes:
    e.g., '900M, 500MHz, 125.5M, 10M, 500k, 10kHz, 10000' -> list[float] in Hz.
    """
    tokens = [t.strip() for t in re.split(r"[,;\s]+", text) if t.strip()]
    freqs: list[float] = []
    unit_map = {
        "g": 1e9,
        "ghz": 1e9,
        "m": 1e6,
        "mhz": 1e6,
        "k": 1e3,
        "khz": 1e3,
        "hz": 1.0,
        "": 1.0,
    }
    for tok in tokens:
        m = re.fullmatch(r"([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*([a-zA-Z]*)", tok)
        if not m:
            raise ValueError(f"잘못된 주파수 형식: '{tok}' (예: 500M, 100k, 10000)")
        val = float(m.group(1))
        unit = m.group(2).lower()
        if unit not in unit_map:
            raise ValueError(f"알 수 없는 단위: '{tok}'")
        freqs.append(val * unit_map[unit])
    return freqs


class EngineWorker(QThread):
    """Background worker executing characterization & auto-config search."""

    log_signal = Signal(str)
    progress_signal = Signal(int, int)
    char_done_signal = Signal(object)  # DCOCharacterization
    result_signal = Signal(object)  # TargetSearchResult
    finished_job_signal = Signal(list, list)  # (all_chars, all_results)
    error_signal = Signal(str)

    def __init__(
        self,
        engine: DCOAutoConfigEngine,
        condition: TestCondition,
        force_rechar: bool = True,
        external_reply: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.condition = condition
        self.force_rechar = force_rechar
        self.external_reply = external_reply

    def run(self) -> None:
        try:
            all_chars, all_results = self.engine.run_condition(
                condition=self.condition,
                force_recharacterize=self.force_rechar,
                on_char_point=lambda _d, _c, _pt, cur, tot: self.progress_signal.emit(cur, tot),
                on_char_done=lambda ch: self.char_done_signal.emit(ch),
                on_search_result=lambda res, cur, tot: (
                    self.result_signal.emit(res),
                    self.progress_signal.emit(cur, tot),
                ),
                on_log=lambda msg: self.log_signal.emit(msg),
            )
            self.finished_job_signal.emit(all_chars, all_results)

            if self.external_reply is not None:
                self.external_reply(
                    {
                        "type": "completed",
                        "chip_id": self.condition.chip_id,
                        "temperature_c": self.condition.temperature_c,
                        "characterizations": [c.to_dict() for c in all_chars],
                        "target_search_results": [r.to_dict() for r in all_results],
                    }
                )
        except Exception as exc:
            self.error_signal.emit(str(exc))
            if self.external_reply is not None:
                self.external_reply({"type": "error", "message": str(exc)})


class DCOTunerMainWindow(QMainWindow):
    external_job_signal = Signal(object, bool, object)  # (TestCondition, force_rechar, reply_fn)

    def __init__(
        self,
        scope_port: int = 5055,
        api_port: int = 5056,
        standalone_sim: bool = True,
    ) -> None:
        super().__init__()
        self.setWindowTitle("Multi-JTAG DCO Characterization & Auto-Config UI")
        self.resize(1380, 860)

        self.scope_port = scope_port
        self.api_port = api_port
        self.worker: Optional[EngineWorker] = None
        self.last_chars: list[DCOCharacterization] = []
        self.last_results: list[TargetSearchResult] = []
        self.char_curves: dict[str, Any] = {}

        # Setup JTAG manager & Measurement source
        self.jtag_manager = MultiJTAGManager.create_mock_cluster(num_devices=2, dcos_per_device=2)
        self.jtag_manager.connect_all()

        self.scope_source = None
        self.engine: Optional[DCOAutoConfigEngine] = None
        self._init_engine(standalone_sim=standalone_sim)

        # External condition IPC server (port 5056)
        self.external_job_signal.connect(self._on_external_job)
        self.cond_server = ExternalConditionServer(
            host="127.0.0.1",
            port=self.api_port,
            on_job_received=lambda cond, rechar, reply: self.external_job_signal.emit(
                cond, rechar, reply
            ),
        )
        self.cond_server.start()

        self._build_ui(standalone_sim)
        self._apply_dark_theme()

    def _init_engine(self, standalone_sim: bool) -> None:
        if self.scope_source is not None and self.scope_source.is_connected:
            self.scope_source.disconnect()

        if standalone_sim:
            # Create engine first so local sim source can query active mock DCO freq
            dummy_src = LocalSimMeasurementSource(lambda: 0.0)
            self.engine = DCOAutoConfigEngine(self.jtag_manager, dummy_src)
            local_src = LocalSimMeasurementSource(self.engine.get_active_sim_hz)
            local_src.connect()
            self.scope_source = local_src
            self.engine.scope_source = local_src
        else:
            ipc_src = ScopeIPCClient(host="127.0.0.1", port=self.scope_port)
            ipc_src.connect()
            self.scope_source = ipc_src
            self.engine = DCOAutoConfigEngine(self.jtag_manager, ipc_src)

    def _build_ui(self, standalone_sim: bool) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # --- Top Bar ---
        top = QHBoxLayout()
        self.sim_cb = QCheckBox("Standalone Simulation Mode (No Scope UI Required)")
        self.sim_cb.setChecked(standalone_sim)
        self.reconnect_btn = QPushButton("Apply / Reconnect Scope")
        self.reconnect_btn.clicked.connect(self._on_reconnect_scope)

        self.scope_status_lbl = QLabel(
            "Measurement: Local Simulator" if standalone_sim else f"Measurement: Scope IPC (:{self.scope_port})"
        )
        self.scope_status_lbl.setStyleSheet("color: #00e676; font-weight: bold;")

        self.api_status_lbl = QLabel(f"External Condition API: 127.0.0.1:{self.api_port} (Listening)")
        self.api_status_lbl.setStyleSheet("color: #4fc3f7; font-weight: bold;")

        top.addWidget(self.sim_cb)
        top.addWidget(self.reconnect_btn)
        top.addWidget(self.scope_status_lbl, stretch=1)
        top.addWidget(self.api_status_lbl)
        root.addLayout(top)

        # --- Main Splitter ---
        splitter = QSplitter(Qt.Horizontal)

        # === LEFT PANEL: Conditions & Manual Control ===
        left_w = QWidget()
        left_col = QVBoxLayout(left_w)
        left_col.setContentsMargins(0, 0, 6, 0)

        # 1) Test Condition Group
        cond_grp = QGroupBox("1. Test Condition (UI 또는 외부 Python 툴 입력)")
        cond_form = QFormLayout(cond_grp)

        self.chip_edit = QLineEdit("CHIP_01")
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(-55.0, 150.0)
        self.temp_spin.setValue(25.0)
        self.temp_spin.setSuffix(" °C")

        self.tol_spin = QDoubleSpinBox()
        self.tol_spin.setRange(0.1, 50.0)
        self.tol_spin.setValue(2.0)
        self.tol_spin.setSingleStep(0.5)
        self.tol_spin.setSuffix(" %")

        # Multi-JTAG device checkboxes
        dev_row = QHBoxLayout()
        self.dev_checks: dict[str, QCheckBox] = {}
        for dev_id in self.jtag_manager.device_ids:
            cb = QCheckBox(dev_id)
            cb.setChecked(True)
            self.dev_checks[dev_id] = cb
            dev_row.addWidget(cb)

        # Multi-DCO checkboxes
        dco_row = QHBoxLayout()
        self.dco_checks: dict[int, QCheckBox] = {}
        for dco_id in [0, 1]:
            cb = QCheckBox(f"DCO {dco_id}")
            cb.setChecked(True)
            self.dco_checks[dco_id] = cb
            dco_row.addWidget(cb)

        self.target_freqs_edit = QPlainTextEdit()
        self.target_freqs_edit.setFixedHeight(85)
        self.target_freqs_edit.setPlainText("950M, 600M, 250M, 100M, 15M, 1M, 50k, 10k, 1k")
        self.target_freqs_edit.setPlaceholderText("예: 800M, 250M, 100M, 1M, 10k")

        self.verify_cb = QCheckBox("Verify Best Config on HW / Scope")
        self.verify_cb.setChecked(True)
        self.rechar_cb = QCheckBox("Force 16-pt Re-Characterization")
        self.rechar_cb.setChecked(True)

        cond_form.addRow("Chip ID:", self.chip_edit)
        cond_form.addRow("Temperature:", self.temp_spin)
        cond_form.addRow("Tolerance (±%):", self.tol_spin)
        cond_form.addRow("JTAG Devices:", dev_row)
        cond_form.addRow("Target DCOs:", dco_row)
        cond_form.addRow("Target Freqs:", self.target_freqs_edit)
        cond_form.addRow(self.verify_cb)
        cond_form.addRow(self.rechar_cb)
        left_col.addWidget(cond_grp)

        # 2) Action Buttons
        act_grp = QGroupBox("2. Automation Controls")
        act_layout = QVBoxLayout(act_grp)

        btn_row1 = QHBoxLayout()
        self.char_btn = QPushButton("16-pt DCO Characterization")
        self.char_btn.clicked.connect(lambda: self._start_ui_job(char_only=True))
        self.auto_btn = QPushButton("Run Auto-Config Search")
        self.auto_btn.setStyleSheet("background-color: #1565c0; font-weight: bold;")
        self.auto_btn.clicked.connect(lambda: self._start_ui_job(char_only=False))
        btn_row1.addWidget(self.char_btn)
        btn_row1.addWidget(self.auto_btn)

        btn_row2 = QHBoxLayout()
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop)
        self.export_btn = QPushButton("Export JSON / CSV")
        self.export_btn.clicked.connect(self._on_export)
        btn_row2.addWidget(self.stop_btn)
        btn_row2.addWidget(self.export_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        act_layout.addLayout(btn_row1)
        act_layout.addLayout(btn_row2)
        act_layout.addWidget(self.progress_bar)
        left_col.addWidget(act_grp)

        # 3) Manual DCO Control
        man_grp = QGroupBox("3. Manual DCO Register Control")
        man_form = QFormLayout(man_grp)

        self.man_dev_combo = QComboBox()
        self.man_dev_combo.addItems(self.jtag_manager.device_ids)
        self.man_dco_combo = QComboBox()
        self.man_dco_combo.addItems(["DCO 0", "DCO 1"])

        nmos_row = QHBoxLayout()
        self.cb_8w = QCheckBox("8W")
        self.cb_4w = QCheckBox("4W")
        self.cb_2w = QCheckBox("2W")
        self.cb_1w = QCheckBox("1W")
        for cb in (self.cb_8w, self.cb_4w, self.cb_2w, self.cb_1w):
            nmos_row.addWidget(cb)

        self.man_div_combo = QComboBox()
        for k in range(16):
            self.man_div_combo.addItem(f"2^{k} ({1 << k})", k)
        self.man_div_combo.setCurrentIndex(15)

        apply_man_btn = QPushButton("Apply Manual Config to FPGA")
        apply_man_btn.clicked.connect(self._on_apply_manual)

        man_form.addRow("Device:", self.man_dev_combo)
        man_form.addRow("DCO:", self.man_dco_combo)
        man_form.addRow("NMOS Width:", nmos_row)
        man_form.addRow("Internal Mux:", self.man_div_combo)
        man_form.addRow(apply_man_btn)
        left_col.addWidget(man_grp)

        left_col.addStretch(1)
        splitter.addWidget(left_w)

        # === RIGHT PANEL: 16-pt Plot + Target Search Table + Logs ===
        right_w = QWidget()
        right_col = QVBoxLayout(right_w)
        right_col.setContentsMargins(6, 0, 0, 0)

        # 1) 16-pt Characterization Plot
        pg.setConfigOptions(antialias=True)
        self.char_plot = pg.PlotWidget(title="16-Point DCO Characterization (NMOS 0..15 vs Base f_osc)")
        self.char_plot.setBackground("#121212")
        self.char_plot.showGrid(x=True, y=True, alpha=0.3)
        self.char_plot.setLabel("left", "Base Osc Freq", units="Hz")
        self.char_plot.setLabel("bottom", "4-bit NMOS Code (0=0W .. 15=15W)")
        self.char_plot.addLegend()
        right_col.addWidget(self.char_plot, stretch=2)

        # 2) Target Frequency Search Table
        self.result_table = QTableWidget(0, 10)
        self.result_table.setHorizontalHeaderLabels(
            [
                "Device",
                "DCO",
                "Target Freq",
                "Status",
                "NMOS (Bits)",
                "Div Mux",
                "Predicted",
                "Measured",
                "Error (%)",
                "Note",
            ]
        )
        self.result_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.result_table.horizontalHeader().setStretchLastSection(True)
        self.result_table.setAlternatingRowColors(True)
        right_col.addWidget(self.result_table, stretch=3)

        # 3) Log Console
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setFont(QFont("Consolas", 9))
        self.log_box.setMaximumHeight(160)
        right_col.addWidget(self.log_box, stretch=1)

        splitter.addWidget(right_w)
        splitter.setSizes([410, 950])
        root.addWidget(splitter, stretch=1)

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #1e1e1e; color: #e0e0e0; font-size: 12px; }
            QGroupBox {
                border: 1px solid #3c3c3c; border-radius: 6px; margin-top: 8px; padding-top: 8px;
                font-weight: bold; color: #90caf9;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QPushButton {
                background-color: #2d2d30; border: 1px solid #555; border-radius: 4px;
                padding: 5px 10px; color: #ffffff;
            }
            QPushButton:hover { background-color: #3e3e42; }
            QPushButton:disabled { color: #777; background-color: #252526; }
            QLineEdit, QPlainTextEdit, QComboBox, QDoubleSpinBox {
                background-color: #252526; border: 1px solid #555; border-radius: 3px; padding: 3px;
            }
            QTableWidget {
                background-color: #1a1a1a; alternate-background-color: #222222;
                gridline-color: #333;
            }
            QHeaderView::section {
                background-color: #2d2d30; color: #e0e0e0; padding: 4px; border: 1px solid #3c3c3c;
            }
            """
        )

    def _append_log(self, msg: str) -> None:
        self.log_box.appendPlainText(msg)

    def _on_reconnect_scope(self) -> None:
        sim = self.sim_cb.isChecked()
        try:
            self._init_engine(standalone_sim=sim)
            if sim:
                self.scope_status_lbl.setText("Measurement: Local Simulator")
            else:
                self.scope_status_lbl.setText(f"Measurement: Scope IPC (127.0.0.1:{self.scope_port})")
            self.scope_status_lbl.setStyleSheet("color: #00e676; font-weight: bold;")
            self._append_log(f"[System] Measurement source switched ({self.scope_status_lbl.text()})")
        except Exception as exc:
            self.scope_status_lbl.setText("Measurement: Disconnected")
            self.scope_status_lbl.setStyleSheet("color: #ef5350; font-weight: bold;")
            QMessageBox.warning(
                self,
                "Scope Connection Error",
                f"scope_ui.py (port {self.scope_port}) 연결 실패:\n{exc}\n\n"
                "scope_ui.py가 실행 중인지 확인하거나 Standalone Simulation Mode를 사용하세요.",
            )

    def _build_condition_from_ui(self, char_only: bool) -> TestCondition:
        selected_devs = [d for d, cb in self.dev_checks.items() if cb.isChecked()]
        if not selected_devs:
            raise ValueError("최소 1개 이상의 JTAG 장치를 선택하세요.")
        selected_dcos = [d for d, cb in self.dco_checks.items() if cb.isChecked()]
        if not selected_dcos:
            raise ValueError("최소 1개 이상의 DCO를 선택하세요.")

        targets = [] if char_only else parse_freq_list(self.target_freqs_edit.toPlainText())
        return TestCondition(
            chip_id=self.chip_edit.text().strip() or "CHIP_01",
            temperature_c=self.temp_spin.value(),
            target_freqs_hz=targets,
            tolerance_pct=self.tol_spin.value(),
            device_ids=selected_devs,
            dco_ids=selected_dcos,
            verify_on_hw=self.verify_cb.isChecked(),
        )

    def _start_ui_job(self, char_only: bool) -> None:
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "Busy", "현재 측정 작업이 실행 중입니다.")
            return
        try:
            cond = self._build_condition_from_ui(char_only=char_only)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Input", str(exc))
            return
        self._launch_worker(cond, force_rechar=self.rechar_cb.isChecked(), external_reply=None)

    def _on_external_job(
        self,
        cond: TestCondition,
        force_rechar: bool,
        reply_fn: Callable[[dict[str, Any]], None],
    ) -> None:
        """Triggered when an external Python script submits a condition over TCP:5056."""
        self._append_log(
            f"[External API] 작업 수신: Chip={cond.chip_id}, Temp={cond.temperature_c:.1f}°C, "
            f"Targets={len(cond.target_freqs_hz)}개"
        )
        # Reflect incoming condition in UI fields
        self.chip_edit.setText(cond.chip_id)
        self.temp_spin.setValue(cond.temperature_c)
        self.tol_spin.setValue(cond.tolerance_pct)
        if cond.target_freqs_hz:
            self.target_freqs_edit.setPlainText(
                ", ".join(format_freq(f).replace(" ", "") for f in cond.target_freqs_hz)
            )
        if self.worker is not None and self.worker.isRunning():
            reply_fn({"type": "error", "message": "DCO Tuner UI is currently busy."})
            return
        self._launch_worker(cond, force_rechar=force_rechar, external_reply=reply_fn)

    def _launch_worker(
        self,
        cond: TestCondition,
        force_rechar: bool,
        external_reply: Optional[Callable[[dict[str, Any]], None]],
    ) -> None:
        assert self.engine is not None
        self.result_table.setRowCount(0)
        self.char_plot.clear()
        self.char_curves.clear()
        self.progress_bar.setValue(0)

        self.char_btn.setEnabled(False)
        self.auto_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

        self.worker = EngineWorker(
            engine=self.engine,
            condition=cond,
            force_rechar=force_rechar,
            external_reply=external_reply,
        )
        self.worker.log_signal.connect(self._append_log)
        self.worker.progress_signal.connect(self._on_progress)
        self.worker.char_done_signal.connect(self._on_char_done)
        self.worker.result_signal.connect(self._on_search_result)
        self.worker.finished_job_signal.connect(self._on_job_finished)
        self.worker.error_signal.connect(self._on_job_error)
        self.worker.start()

    def _on_stop(self) -> None:
        if self.engine is not None:
            self.engine.cancel()
        self._append_log("[System] 중단 요청됨...")

    def _on_progress(self, cur: int, total: int) -> None:
        if total > 0:
            self.progress_bar.setValue(int((cur / total) * 100))

    def _on_char_done(self, char: DCOCharacterization) -> None:
        pts = char.valid_points()
        if not pts:
            return
        xs = [p.nmos_code for p in pts]
        ys = [p.osc_freq_hz for p in pts]
        label = f"{char.device_id} / DCO{char.dco_id} ({char.temperature_c:.0f}°C)"
        color = CURVE_COLORS[len(self.char_curves) % len(CURVE_COLORS)]
        curve = self.char_plot.plot(
            xs,
            ys,
            name=label,
            pen=pg.mkPen(color=color, width=2),
            symbol="o",
            symbolSize=6,
            symbolBrush=color,
        )
        self.char_curves[label] = curve

    def _on_search_result(self, res: TargetSearchResult) -> None:
        row = self.result_table.rowCount()
        self.result_table.insertRow(row)

        cfg = res.best_config
        vals = [
            res.device_id,
            f"DCO {res.dco_id}",
            format_freq(res.target_hz),
            res.status.value,
            cfg.nmos_bits_str if cfg else "-",
            f"2^{cfg.div_sel} ({cfg.divider_ratio})" if cfg else "-",
            format_freq(res.predicted_hz),
            format_freq(res.measured_hz),
            f"{res.error_pct:+.2f}%" if res.error_pct is not None else "-",
            res.note,
        ]
        for col, text in enumerate(vals):
            item = QTableWidgetItem(text)
            if col == 3:  # Status column color coding
                item.setTextAlignment(Qt.AlignCenter)
                if res.status == MatchStatus.MATCHED:
                    item.setBackground(QColor("#1b5e20"))
                    item.setForeground(QColor("#ffffff"))
                elif res.status == MatchStatus.GREY_ZONE:
                    item.setBackground(QColor("#e65100"))
                    item.setForeground(QColor("#ffffff"))
                else:
                    item.setBackground(QColor("#b71c1c"))
                    item.setForeground(QColor("#ffffff"))
            self.result_table.setItem(row, col, item)
        self.result_table.scrollToBottom()

    def _on_job_finished(self, chars: list[DCOCharacterization], results: list[TargetSearchResult]) -> None:
        self.last_chars = chars
        self.last_results = results
        self.char_btn.setEnabled(True)
        self.auto_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setValue(100)

        matched = sum(1 for r in results if r.status == MatchStatus.MATCHED)
        grey = sum(1 for r in results if r.status == MatchStatus.GREY_ZONE)
        self._append_log(
            f"[Done] 작업 완료: Char {len(chars)}개 DCO | Target {len(results)}개 "
            f"(MATCHED={matched}, GREY_ZONE={grey})"
        )

    def _on_job_error(self, msg: str) -> None:
        self.char_btn.setEnabled(True)
        self.auto_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self._append_log(f"[ERROR] {msg}")
        QMessageBox.critical(self, "Job Error", msg)

    def _on_apply_manual(self) -> None:
        dev_id = self.man_dev_combo.currentText()
        dco_id = self.man_dco_combo.currentIndex()
        div_sel = self.man_div_combo.currentData()
        cfg = DCOConfig.from_widths(
            w1=self.cb_1w.isChecked(),
            w2=self.cb_2w.isChecked(),
            w4=self.cb_4w.isChecked(),
            w8=self.cb_8w.isChecked(),
            div_sel=div_sel,
            enabled=True,
        )
        dev = self.jtag_manager.get_device(dev_id)
        dev.select_output_mux(dco_id)
        dev.write_dco_config(dco_id, cfg)
        self._append_log(
            f"[Manual] {dev_id}/DCO{dco_id} <- NMOS={cfg.nmos_code} ({cfg.nmos_bits_str}), "
            f"Div=2^{cfg.div_sel} ({cfg.divider_ratio})"
        )

    def _on_export(self) -> None:
        if not self.last_chars and not self.last_results:
            QMessageBox.information(self, "No Data", "내보낼 측정 결과가 없습니다.")
            return
        out_dir = Path("results")
        json_path, csv_path = DCOAutoConfigEngine.export_results(
            output_dir=out_dir,
            chip_id=self.chip_edit.text().strip() or "CHIP_01",
            temperature_c=self.temp_spin.value(),
            chars=self.last_chars,
            results=self.last_results,
        )
        self._append_log(f"[Export] 저장 완료:\n  JSON: {json_path.resolve()}\n  CSV:  {csv_path.resolve()}")
        QMessageBox.information(
            self,
            "Export Complete",
            f"결과가 저장되었습니다:\n{json_path.resolve()}\n{csv_path.resolve()}",
        )

    def closeEvent(self, event) -> None:
        if self.engine is not None:
            self.engine.cancel()
        if self.worker is not None and self.worker.isRunning():
            self.worker.wait(3000)
        self.cond_server.stop()
        if self.scope_source is not None:
            self.scope_source.disconnect()
        self.jtag_manager.disconnect_all()
        super().closeEvent(event)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-JTAG DCO Auto-Config UI")
    parser.add_argument("--scope-port", type=int, default=5055, help="scope_ui.py IPC port")
    parser.add_argument("--api-port", type=int, default=5056, help="External condition API port")
    parser.add_argument(
        "--live-scope",
        action="store_true",
        help="Connect directly to scope_ui.py instead of standalone simulator",
    )
    args = parser.parse_args()

    app = QApplication(sys.argv)
    win = DCOTunerMainWindow(
        scope_port=args.scope_port,
        api_port=args.api_port,
        standalone_sim=not args.live_scope,
    )
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

"""
Unified DSO-X 2012A Oscilloscope & Multi-JTAG DCO Auto-Config Studio (PySide6 + pyqtgraph).

Tab 1 — Oscilloscope & Live Waveform:
  - Real-time DSO-X 2012A waveform + Trigger level indicator
  - Dual-mode frequency measurement (Hardware Counter >= 10 Hz / Period < 10 Hz)
  - Original frequency trend plot + CSV logging with FPGA tags
  - Built-in TCP NDJSON Scope IPC Server (127.0.0.1:5055) for external tools

Tab 2 — DCO Auto-Config & Characterization (powered by `dco_tuner` library):
  - Multi-JTAG / Multi-DCO management (default: 2 JTAG devices x 2 DCOs)
  - 16-point DCO characterization (4-bit NMOS: 1W, 2W, 4W, 8W) + curve plot
  - Target frequency list auto-config search with explicit GREY_ZONE detection
  - Manual DCO register control (1W/2W/4W/8W + internal mux 2^0..2^15)
  - External Condition IPC Server (127.0.0.1:5056) for external Python scripts
    to inject (temperature, chip_id, target_freqs) and receive JSON results
"""

from __future__ import annotations

import argparse
import csv
import queue
import re
import sys
import time
from collections import deque
from datetime import datetime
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
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from dco_tuner import (
    CLK_CHECK_DIVIDER,
    DCOAutoConfigEngine,
    DCOCharacterization,
    DCOConfig,
    DCOSpec,
    DirectScopeMeasurementSource,
    ExternalConditionServer,
    MatchStatus,
    MultiJTAGManager,
    ScopeSample,
    TargetSearchResult,
    TestCondition,
)
from ipc_server import ScopeIPCServer
from scope_driver import (
    DEFAULT_DIVIDER,
    MeasurementResult,
    MockScopeDriver,
    ScopeDriver,
    WaveformData,
    format_freq,
)


TIMEBASE_PRESETS = [
    ("5 µs/div (High Freq)", 5e-6),
    ("10 µs/div", 10e-6),
    ("20 µs/div", 20e-6),
    ("50 µs/div", 50e-6),
    ("100 µs/div", 100e-6),
    ("500 µs/div", 500e-6),
    ("1 ms/div", 1e-3),
    ("5 ms/div", 5e-3),
    ("20 ms/div", 20e-3),
    ("100 ms/div", 100e-3),
    ("500 ms/div (Low Freq)", 500e-3),
    ("1 s/div (10 kHz Target)", 1.0),
]

CURVE_COLORS = ["#00e676", "#4fc3f7", "#ffd54f", "#ff7043", "#ce93d8", "#80cbc4"]


def parse_freq_list(text: str) -> list[float]:
    """Parse comma/newline/space separated frequencies with optional unit suffixes."""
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


class ScopeWorker(QThread):
    """Single-owner acquisition thread for thread-safe PyVISA communication."""

    measurement_ready = Signal(object, str)  # (MeasurementResult, current_tag)
    waveform_ready = Signal(object)  # WaveformData
    divider_synced = Signal(int)
    connected_signal = Signal(str)  # IDN string
    disconnected_signal = Signal()
    error_signal = Signal(str)

    def __init__(
        self,
        ipc_server: ScopeIPCServer,
        direct_source: DirectScopeMeasurementSource,
        use_mock: bool = False,
        channel: str = "CHANnel1",
        divider: int = DEFAULT_DIVIDER,
        poll_interval_ms: int = 200,
    ) -> None:
        super().__init__()
        self.ipc_server = ipc_server
        self.direct_source = direct_source
        self.use_mock = use_mock
        self.channel = channel
        self.divider = divider
        self.poll_interval_s = max(0.05, poll_interval_ms / 1000.0)
        self.fetch_waveform = True
        self.auto_timebase = False
        self.current_tag = ""

        self._cmd_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._running = False
        self._driver: Optional[ScopeDriver] = None
        self._last_auto_tb_time = 0.0

    def enqueue_command(self, cmd: dict[str, Any]) -> None:
        self._cmd_queue.put(cmd)

    def stop(self) -> None:
        self._running = False

    def _process_commands(self) -> None:
        if self._driver is None:
            return
        while True:
            try:
                msg = self._cmd_queue.get_nowait()
            except queue.Empty:
                break

            cmd = msg.get("cmd")
            try:
                if cmd == "set_timebase":
                    self._driver.set_timebase(float(msg["sec_per_div"]))
                elif cmd == "set_trigger_level":
                    self._driver.set_trigger_level(float(msg["volts"]))
                elif cmd == "set_channel":
                    self.channel = str(msg["channel"])
                    self._driver.set_channel(self.channel)
                elif cmd == "set_divider":
                    self.divider = max(1, int(msg["divider"]))
                    self._driver.divider = self.divider
                    self.divider_synced.emit(self.divider)
                elif cmd == "set_poll_ms":
                    self.poll_interval_s = max(0.05, int(msg["ms"]) / 1000.0)
                elif cmd == "set_fetch_waveform":
                    self.fetch_waveform = bool(msg["enabled"])
                elif cmd == "set_auto_timebase":
                    self.auto_timebase = bool(msg["enabled"])
                elif cmd == "tag":
                    self.current_tag = str(msg.get("label", ""))
                elif cmd == "set_sim_freq" and isinstance(self._driver, MockScopeDriver):
                    self._driver.set_sim_original_freq(float(msg["original_hz"]))
                elif cmd == "set_sim_pin_freq" and isinstance(self._driver, MockScopeDriver):
                    self._driver.set_sim_pin_freq(float(msg["pin_hz"]))
            except Exception as exc:
                self.error_signal.emit(f"Command '{cmd}' failed: {exc}")

    def run(self) -> None:
        self._driver = (
            MockScopeDriver(channel=self.channel, divider=self.divider)
            if self.use_mock
            else ScopeDriver(channel=self.channel, divider=self.divider)
        )

        try:
            idn = self._driver.connect()
            self.connected_signal.emit(idn)
        except Exception as exc:
            self.error_signal.emit(str(exc))
            self.disconnected_signal.emit()
            return

        self._running = True
        try:
            while self._running:
                loop_start = time.time()
                self._process_commands()

                meas = self._driver.measure_frequency()
                self.measurement_ready.emit(meas, self.current_tag)

                # 1) Feed in-process DCO Auto-Config Engine directly
                self.direct_source.push_sample(
                    ScopeSample(
                        timestamp=meas.timestamp,
                        divided_hz=meas.divided_hz,
                        original_hz=meas.original_hz,
                        method=meas.method,
                        valid=meas.valid,
                    )
                )

                # 2) Broadcast to any external TCP IPC clients (port 5055)
                self.ipc_server.broadcast_measurement(
                    timestamp=meas.timestamp,
                    method=meas.method,
                    divided_hz=meas.divided_hz,
                    original_hz=meas.original_hz,
                    valid=meas.valid,
                    divider=self.divider,
                    tag=self.current_tag,
                )

                # Optional auto-timebase (rate-limited to once every 1.2s)
                if (
                    self.auto_timebase
                    and meas.valid
                    and meas.divided_hz is not None
                    and (time.time() - self._last_auto_tb_time) >= 1.2
                ):
                    self._driver.auto_adjust_timebase(meas.divided_hz)
                    self._last_auto_tb_time = time.time()

                # Acquire live waveform for UI
                if self.fetch_waveform:
                    wf = self._driver.acquire_waveform()
                    if wf is not None:
                        self.waveform_ready.emit(wf)

                elapsed = time.time() - loop_start
                sleep_time = self.poll_interval_s - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
        finally:
            self._driver.close()
            self._driver = None
            self.direct_source.disconnect()
            self.disconnected_signal.emit()


class DCOEngineWorker(QThread):
    """Background worker executing 16-pt DCO characterization & target auto-config."""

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


class ScopeMainWindow(QMainWindow):
    ipc_client_count_signal = Signal(int)
    external_job_signal = Signal(object, bool, object)  # (TestCondition, force_rechar, reply_fn)

    def __init__(
        self,
        ipc_port: int = 5055,
        api_port: int = 5056,
        start_mock: bool = False,
    ) -> None:
        super().__init__()
        self.setWindowTitle("ClockForge — Oscilloscope & Multi-JTAG DCO Auto-Config Studio")
        self.resize(1400, 880)

        self.ipc_port = ipc_port
        self.api_port = api_port
        self.worker: Optional[ScopeWorker] = None
        self.dco_worker: Optional[DCOEngineWorker] = None
        self.csv_file = None
        self.csv_writer = None
        self.csv_filename = ""

        # Scope trend buffers
        self.trend_t = deque(maxlen=300)
        self.trend_f = deque(maxlen=300)
        self.t_start = time.time()

        # DCO state
        self.last_chars: list[DCOCharacterization] = []
        self.last_results: list[TargetSearchResult] = []
        self.char_curves: dict[str, Any] = {}

        # In-process bridge from ScopeWorker -> DCOAutoConfigEngine
        self.direct_source = DirectScopeMeasurementSource(
            send_cmd_fn=self._send_worker_cmd,
            is_connected_fn=self._is_scope_connected,
        )

        # Multi-JTAG manager (Mock cluster by default; replace with real JTAGDeviceWrapper)
        self.jtag_manager = MultiJTAGManager.create_mock_cluster(
            num_devices=2,
            dcos_per_device=2,
            on_sim_freq_update=self.direct_source.set_sim_pin_freq,
        )
        self.jtag_manager.connect_all()
        self.dco_engine = DCOAutoConfigEngine(
            jtag_manager=self.jtag_manager,
            scope_source=self.direct_source,
        )

        # 1) Scope IPC Server (port 5055)
        self.ipc_client_count_signal.connect(self._update_ipc_client_label)
        self.ipc_server = ScopeIPCServer(
            host="127.0.0.1",
            port=self.ipc_port,
            on_command=self._on_ipc_command,
            on_client_count_change=lambda cnt: self.ipc_client_count_signal.emit(cnt),
        )
        self.ipc_server.start()

        # 2) External Condition API Server (port 5056)
        self.external_job_signal.connect(self._on_external_job)
        self.cond_server = ExternalConditionServer(
            host="127.0.0.1",
            port=self.api_port,
            on_job_received=lambda cond, rechar, reply: self.external_job_signal.emit(
                cond, rechar, reply
            ),
        )
        self.cond_server.start()

        self._build_ui(start_mock)
        self._apply_dark_theme()

    def _is_scope_connected(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    # =========================================================================
    # UI Construction
    # =========================================================================
    def _build_ui(self, start_mock: bool) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)

        # --- Top Bar: Connection & IPC Status ---
        top_bar = QHBoxLayout()
        self.mock_checkbox = QCheckBox("Simulation Mode (No Scope HW)")
        self.mock_checkbox.setChecked(start_mock)
        self.connect_btn = QPushButton("Connect Scope")
        self.connect_btn.setFixedWidth(140)
        self.connect_btn.clicked.connect(self._toggle_connection)

        self.idn_label = QLabel("Status: Disconnected")
        self.ipc_label = QLabel(f"Scope IPC :{self.ipc_port} (Clients: 0)")
        self.ipc_label.setStyleSheet("color: #4fc3f7; font-weight: bold;")
        self.api_label = QLabel(f"Condition API :{self.api_port} (Ready)")
        self.api_label.setStyleSheet("color: #81c784; font-weight: bold;")

        top_bar.addWidget(self.mock_checkbox)
        top_bar.addWidget(self.connect_btn)
        top_bar.addWidget(self.idn_label, stretch=1)
        top_bar.addWidget(self.ipc_label)
        top_bar.addWidget(QLabel(" | "))
        top_bar.addWidget(self.api_label)
        root_layout.addLayout(top_bar)

        # --- Shared Live Readout Banner ---
        banner = QHBoxLayout()
        self.orig_freq_label = QLabel("Original: ---")
        self.orig_freq_label.setStyleSheet(
            "color: #00e676; font-family: Consolas; font-size: 22px; font-weight: bold; padding: 4px;"
        )

        self.div_freq_label = QLabel("Divided: ---")
        self.div_freq_label.setStyleSheet(
            "color: #ffd54f; font-family: Consolas; font-size: 14px; font-weight: bold; padding: 4px;"
        )

        self.tag_label = QLabel("FPGA Tag: -")
        self.tag_label.setStyleSheet(
            "color: #ce93d8; font-family: Consolas; font-size: 12px; padding: 4px;"
        )

        self.method_badge = QLabel("IDLE")
        self.method_badge.setAlignment(Qt.AlignCenter)
        self.method_badge.setFixedWidth(105)
        self.method_badge.setStyleSheet(
            "background-color: #424242; color: white; font-family: Consolas; "
            "font-size: 13px; font-weight: bold; border-radius: 6px; padding: 6px;"
        )

        banner.addWidget(self.orig_freq_label, stretch=2)
        banner.addWidget(self.div_freq_label, stretch=1)
        banner.addWidget(self.tag_label, stretch=1)
        banner.addWidget(self.method_badge)
        root_layout.addLayout(banner)

        # --- Main Tabs ---
        pg.setConfigOptions(antialias=True)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_scope_tab(), "1. Oscilloscope && Live Waveform")
        self.tabs.addTab(self._build_dco_tab(), "2. DCO Auto-Config && Characterization")
        root_layout.addWidget(self.tabs, stretch=1)

    def _build_scope_tab(self) -> QWidget:
        tab = QWidget()
        body = QHBoxLayout(tab)
        body.setContentsMargins(6, 6, 6, 6)

        # Left Plots
        plot_col = QVBoxLayout()

        self.wf_plot = pg.PlotWidget(title="Live Oscilloscope Waveform")
        self.wf_plot.setBackground("#121212")
        self.wf_plot.showGrid(x=True, y=True, alpha=0.3)
        self.wf_plot.setLabel("left", "Voltage", units="V")
        self.wf_plot.setLabel("bottom", "Time", units="s")
        self.wf_curve = self.wf_plot.plot(pen=pg.mkPen(color="#ffeb3b", width=2))
        self.trig_line = pg.InfiniteLine(
            pos=0.9,
            angle=0,
            pen=pg.mkPen(color="#ff7043", style=Qt.DashLine, width=1.5),
            label="Trig",
            labelOpts={"position": 0.95, "color": "#ff7043"},
        )
        self.wf_plot.addItem(self.trig_line)
        plot_col.addWidget(self.wf_plot, stretch=3)

        self.trend_plot = pg.PlotWidget(title="Original Frequency Trend")
        self.trend_plot.setBackground("#121212")
        self.trend_plot.showGrid(x=True, y=True, alpha=0.3)
        self.trend_plot.setLabel("left", "Original Freq", units="Hz")
        self.trend_plot.setLabel("bottom", "Elapsed Time", units="s")
        self.trend_curve = self.trend_plot.plot(
            pen=pg.mkPen(color="#00e676", width=2),
            symbol="o",
            symbolSize=4,
            symbolBrush="#00e676",
        )
        plot_col.addWidget(self.trend_plot, stretch=2)
        body.addLayout(plot_col, stretch=4)

        # Right Control Panel
        ctrl_col = QVBoxLayout()
        ctrl_col.setSpacing(10)

        meas_grp = QGroupBox("Measurement Settings")
        meas_form = QFormLayout(meas_grp)

        self.channel_combo = QComboBox()
        self.channel_combo.addItems(["CHANnel1", "CHANnel2", "CHANnel3", "CHANnel4"])
        self.channel_combo.currentTextChanged.connect(
            lambda ch: self._send_worker_cmd({"cmd": "set_channel", "channel": ch})
        )

        self.divider_spin = QSpinBox()
        self.divider_spin.setRange(1, 10_000_000)
        self.divider_spin.setValue(DEFAULT_DIVIDER)
        self.divider_spin.valueChanged.connect(
            lambda d: self._send_worker_cmd({"cmd": "set_divider", "divider": d})
        )

        self.poll_spin = QSpinBox()
        self.poll_spin.setRange(50, 5000)
        self.poll_spin.setSingleStep(50)
        self.poll_spin.setValue(200)
        self.poll_spin.setSuffix(" ms")
        self.poll_spin.valueChanged.connect(
            lambda ms: self._send_worker_cmd({"cmd": "set_poll_ms", "ms": ms})
        )

        self.wf_enable_cb = QCheckBox("Enable Live Waveform")
        self.wf_enable_cb.setChecked(True)
        self.wf_enable_cb.toggled.connect(
            lambda en: self._send_worker_cmd({"cmd": "set_fetch_waveform", "enabled": en})
        )

        meas_form.addRow("Channel:", self.channel_combo)
        meas_form.addRow("Divider:", self.divider_spin)
        meas_form.addRow("Poll Interval:", self.poll_spin)
        meas_form.addRow(self.wf_enable_cb)
        ctrl_col.addWidget(meas_grp)

        scope_grp = QGroupBox("Scope Horizontal && Trigger")
        scope_form = QFormLayout(scope_grp)

        self.tb_combo = QComboBox()
        for label, val in TIMEBASE_PRESETS:
            self.tb_combo.addItem(label, val)
        self.tb_combo.setCurrentIndex(4)
        self.tb_combo.currentIndexChanged.connect(self._on_timebase_selected)

        self.auto_tb_cb = QCheckBox("Auto-Adjust Time/div")
        self.auto_tb_cb.setChecked(True)
        self.auto_tb_cb.toggled.connect(
            lambda en: self._send_worker_cmd({"cmd": "set_auto_timebase", "enabled": en})
        )

        self.trig_spin = QDoubleSpinBox()
        self.trig_spin.setRange(-10.0, 10.0)
        self.trig_spin.setSingleStep(0.05)
        self.trig_spin.setDecimals(2)
        self.trig_spin.setValue(0.90)
        self.trig_spin.setSuffix(" V")
        self.trig_spin.valueChanged.connect(
            lambda v: self._send_worker_cmd({"cmd": "set_trigger_level", "volts": v})
        )

        trig_preset_row = QHBoxLayout()
        btn_1v8 = QPushButton("1.8V (0.90V)")
        btn_1v8.clicked.connect(lambda: self.trig_spin.setValue(0.90))
        btn_3v3 = QPushButton("3.3V (1.65V)")
        btn_3v3.clicked.connect(lambda: self.trig_spin.setValue(1.65))
        trig_preset_row.addWidget(btn_1v8)
        trig_preset_row.addWidget(btn_3v3)

        scope_form.addRow("Time/div:", self.tb_combo)
        scope_form.addRow(self.auto_tb_cb)
        scope_form.addRow("Trigger Level:", self.trig_spin)
        scope_form.addRow("Presets:", trig_preset_row)
        ctrl_col.addWidget(scope_grp)

        log_grp = QGroupBox("Logging && Plot")
        log_layout = QVBoxLayout(log_grp)
        self.log_btn = QPushButton("Start CSV Logging")
        self.log_btn.clicked.connect(self._toggle_csv_logging)
        self.log_status_label = QLabel("Not logging")
        self.log_status_label.setWordWrap(True)
        clear_btn = QPushButton("Clear Trend Plot")
        clear_btn.clicked.connect(self._clear_trend)

        log_layout.addWidget(self.log_btn)
        log_layout.addWidget(self.log_status_label)
        log_layout.addWidget(clear_btn)
        ctrl_col.addWidget(log_grp)

        sim_grp = QGroupBox("Simulator Quick Freq (Mock Only)")
        sim_layout = QVBoxLayout(sim_grp)
        for label, hz in [
            ("900 MHz (Div: 27.47 kHz)", 900e6),
            ("100 MHz (Div: 3.05 kHz)", 100e6),
            ("1 MHz (Div: 30.5 Hz)", 1e6),
            ("10 kHz (Div: 0.305 Hz)", 10e3),
        ]:
            b = QPushButton(label)
            b.clicked.connect(
                lambda _checked=False, f=hz: self._send_worker_cmd(
                    {"cmd": "set_sim_freq", "original_hz": f}
                )
            )
            sim_layout.addWidget(b)
        ctrl_col.addWidget(sim_grp)

        ctrl_col.addStretch(1)
        body.addLayout(ctrl_col, stretch=1)
        return tab

    def _build_dco_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)

        splitter = QSplitter(Qt.Horizontal)

        # === Left Panel ===
        left_w = QWidget()
        left_col = QVBoxLayout(left_w)
        left_col.setContentsMargins(0, 0, 6, 0)

        cond_grp = QGroupBox("1. Test Condition (UI 또는 외부 Python :5056 입력)")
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

        dev_row = QHBoxLayout()
        self.dev_checks: dict[str, QCheckBox] = {}
        for dev_id in self.jtag_manager.device_ids:
            cb = QCheckBox(dev_id)
            cb.setChecked(True)
            self.dev_checks[dev_id] = cb
            dev_row.addWidget(cb)

        dco_row = QHBoxLayout()
        self.dco_checks: dict[int, QCheckBox] = {}
        for dco_id in [0, 1]:
            cb = QCheckBox(f"DCO {dco_id}")
            cb.setChecked(True)
            self.dco_checks[dco_id] = cb
            dco_row.addWidget(cb)

        self.target_freqs_edit = QPlainTextEdit()
        self.target_freqs_edit.setFixedHeight(80)
        self.target_freqs_edit.setPlainText("950M, 600M, 250M, 100M, 15M, 1M, 50k, 10k, 1k")

        self.verify_cb = QCheckBox("Verify Best Config on Scope")
        self.verify_cb.setChecked(True)
        self.rechar_cb = QCheckBox("Force Re-Characterization")
        self.rechar_cb.setChecked(True)

        # Extensible DCO Spec controls (defaults match OSC/DCO netlist)
        spec_row = QHBoxLayout()
        self.clk_check_div_spin = QSpinBox()
        self.clk_check_div_spin.setRange(1, 16_777_216)
        self.clk_check_div_spin.setValue(CLK_CHECK_DIVIDER)
        self.clk_check_div_spin.setToolTip("CLK_CHECK 핀의 고정 분주비 (기본 2^15 = 32768)")

        self.d_bits_spin = QSpinBox()
        self.d_bits_spin.setRange(1, 8)
        self.d_bits_spin.setValue(4)
        self.d_bits_spin.setPrefix("D:")
        self.d_bits_spin.setSuffix("b")

        self.div_bits_spin = QSpinBox()
        self.div_bits_spin.setRange(1, 6)
        self.div_bits_spin.setValue(4)
        self.div_bits_spin.setPrefix("DIV:")
        self.div_bits_spin.setSuffix("b")

        spec_row.addWidget(self.clk_check_div_spin, stretch=2)
        spec_row.addWidget(self.d_bits_spin, stretch=1)
        spec_row.addWidget(self.div_bits_spin, stretch=1)

        # Optional per-DCO oscilloscope channel mapping (e.g., DCO0->CH1, DCO1->CH2)
        ch_map_row = QHBoxLayout()
        self.dco0_ch_combo = QComboBox()
        self.dco0_ch_combo.addItems(["Auto(Keep)", "CHANnel1", "CHANnel2", "CHANnel3", "CHANnel4"])
        self.dco1_ch_combo = QComboBox()
        self.dco1_ch_combo.addItems(["Auto(Keep)", "CHANnel1", "CHANnel2", "CHANnel3", "CHANnel4"])
        ch_map_row.addWidget(QLabel("DCO0:"))
        ch_map_row.addWidget(self.dco0_ch_combo)
        ch_map_row.addWidget(QLabel("DCO1:"))
        ch_map_row.addWidget(self.dco1_ch_combo)

        cond_form.addRow("Chip ID:", self.chip_edit)
        cond_form.addRow("Temperature:", self.temp_spin)
        cond_form.addRow("Tolerance (±%):", self.tol_spin)
        cond_form.addRow("JTAG Devices:", dev_row)
        cond_form.addRow("Target DCOs:", dco_row)
        cond_form.addRow("CLK_CHECK Div:", spec_row)
        cond_form.addRow("Scope Ch Map:", ch_map_row)
        cond_form.addRow("Target Freqs:", self.target_freqs_edit)
        cond_form.addRow(self.verify_cb)
        cond_form.addRow(self.rechar_cb)
        left_col.addWidget(cond_grp)

        act_grp = QGroupBox("2. Automation Controls")
        act_layout = QVBoxLayout(act_grp)

        btn_row1 = QHBoxLayout()
        self.char_btn = QPushButton("16-pt DCO Characterization")
        self.char_btn.clicked.connect(lambda: self._start_dco_ui_job(char_only=True))
        self.auto_btn = QPushButton("Run Auto-Config Search")
        self.auto_btn.setStyleSheet("background-color: #1565c0; font-weight: bold;")
        self.auto_btn.clicked.connect(lambda: self._start_dco_ui_job(char_only=False))
        btn_row1.addWidget(self.char_btn)
        btn_row1.addWidget(self.auto_btn)

        btn_row2 = QHBoxLayout()
        self.dco_stop_btn = QPushButton("Stop")
        self.dco_stop_btn.setEnabled(False)
        self.dco_stop_btn.clicked.connect(self._on_dco_stop)
        self.export_btn = QPushButton("Export JSON / CSV")
        self.export_btn.clicked.connect(self._on_dco_export)
        btn_row2.addWidget(self.dco_stop_btn)
        btn_row2.addWidget(self.export_btn)

        self.dco_progress = QProgressBar()
        self.dco_progress.setRange(0, 100)
        self.dco_progress.setValue(0)

        act_layout.addLayout(btn_row1)
        act_layout.addLayout(btn_row2)
        act_layout.addWidget(self.dco_progress)
        left_col.addWidget(act_grp)

        man_grp = QGroupBox("3. Manual DCO Pin Control (D[3:0], DIV[3:0], EN, DCO_SEL)")
        man_form = QFormLayout(man_grp)

        self.man_dev_combo = QComboBox()
        self.man_dev_combo.addItems(self.jtag_manager.device_ids)
        self.man_dco_combo = QComboBox()
        self.man_dco_combo.addItems(["DCO 0", "DCO 1"])

        nmos_row = QHBoxLayout()
        self.cb_8w = QCheckBox("D<3> 8W")
        self.cb_4w = QCheckBox("D<2> 4W")
        self.cb_2w = QCheckBox("D<1> 2W")
        self.cb_1w = QCheckBox("D<0> 1W")
        self.cb_1w.setChecked(True)
        for cb in (self.cb_8w, self.cb_4w, self.cb_2w, self.cb_1w):
            nmos_row.addWidget(cb)

        self.man_div_combo = QComboBox()
        for k in range(16):
            self.man_div_combo.addItem(f"DIV={k} (2^{k} = {1 << k})", k)
        self.man_div_combo.setCurrentIndex(0)

        self.man_en_cb = QCheckBox("EN = 1 (Run OSC && Divider)")
        self.man_en_cb.setChecked(True)

        self.man_sel_combo = QComboBox()
        self.man_sel_combo.addItem("DCO_SEL=1 (Internal OSC_CLK)", True)
        self.man_sel_combo.addItem("DCO_SEL=0 (External PAD_CLK)", False)

        apply_man_btn = QPushButton("Apply Manual Pins to FPGA")
        apply_man_btn.clicked.connect(self._on_apply_manual_dco)

        man_form.addRow("Device:", self.man_dev_combo)
        man_form.addRow("DCO:", self.man_dco_combo)
        man_form.addRow("D[3:0]:", nmos_row)
        man_form.addRow("DIV[3:0]:", self.man_div_combo)
        man_form.addRow("DCO_SEL:", self.man_sel_combo)
        man_form.addRow(self.man_en_cb)
        man_form.addRow(apply_man_btn)
        left_col.addWidget(man_grp)

        left_col.addStretch(1)
        splitter.addWidget(left_w)

        # === Right Panel ===
        right_w = QWidget()
        right_col = QVBoxLayout(right_w)
        right_col.setContentsMargins(6, 0, 0, 0)

        self.char_plot = pg.PlotWidget(
            title="16-Point DCO Characterization (D[3:0] vs OSC_CLK via CLK_CHECK 2^15)"
        )
        self.char_plot.setBackground("#121212")
        self.char_plot.showGrid(x=True, y=True, alpha=0.3)
        self.char_plot.setLabel("left", "OSC_CLK Freq", units="Hz")
        self.char_plot.setLabel("bottom", "D[3:0] (0=OFF, 1=1W .. 15=15W)")
        self.char_plot.addLegend()
        right_col.addWidget(self.char_plot, stretch=2)

        self.result_table = QTableWidget(0, 10)
        self.result_table.setHorizontalHeaderLabels(
            [
                "Device",
                "DCO",
                "Target CLKOUT",
                "Status",
                "D[3:0]",
                "DIV[3:0]",
                "Pred CLKOUT",
                "Meas CLKOUT",
                "Error (%)",
                "Note",
            ]
        )
        self.result_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.result_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.result_table.setAlternatingRowColors(True)
        hdr = self.result_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.Interactive)
        hdr.setStretchLastSection(True)
        for col, w in enumerate([68, 56, 112, 92, 145, 92, 112, 112, 72, 220]):
            self.result_table.setColumnWidth(col, w)
        right_col.addWidget(self.result_table, stretch=3)

        self.dco_log_box = QPlainTextEdit()
        self.dco_log_box.setReadOnly(True)
        self.dco_log_box.setFont(QFont("Consolas", 9))
        self.dco_log_box.setMaximumHeight(150)
        right_col.addWidget(self.dco_log_box, stretch=1)

        splitter.addWidget(right_w)
        splitter.setSizes([410, 960])
        layout.addWidget(splitter)
        return tab

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #1e1e1e; color: #e0e0e0; font-size: 12px; }
            QTabWidget::pane { border: 1px solid #3c3c3c; }
            QTabBar::tab {
                background-color: #2d2d30; color: #cccccc; padding: 8px 18px;
                border: 1px solid #3c3c3c; border-bottom: none; border-top-left-radius: 4px;
                border-top-right-radius: 4px; font-weight: bold;
            }
            QTabBar::tab:selected { background-color: #1e1e1e; color: #4fc3f7; }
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
            QPushButton:pressed { background-color: #007acc; }
            QPushButton:disabled { color: #777; background-color: #252526; }
            QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #252526; border: 1px solid #555; border-radius: 3px;
                padding: 3px 6px; color: #f0f0f0;
            }
            QSpinBox::up-button, QDoubleSpinBox::up-button,
            QSpinBox::down-button, QDoubleSpinBox::down-button {
                background-color: #3c3c3c; border: 1px solid #555; width: 16px;
            }
            QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
            QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
                background-color: #505050;
            }
            QTableWidget {
                background-color: #1a1a1a; alternate-background-color: #222222; gridline-color: #333;
            }
            QHeaderView::section {
                background-color: #2d2d30; color: #e0e0e0; padding: 4px; border: 1px solid #3c3c3c;
            }
            """
        )

    # =========================================================================
    # Scope Controls & Callbacks
    # =========================================================================
    def _send_worker_cmd(self, cmd: dict[str, Any]) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.enqueue_command(cmd)

    def _on_ipc_command(self, cmd: dict[str, Any]) -> None:
        self._send_worker_cmd(cmd)

    def _update_ipc_client_label(self, count: int) -> None:
        self.ipc_label.setText(f"Scope IPC :{self.ipc_port} (Clients: {count})")

    def _on_timebase_selected(self, idx: int) -> None:
        sec_per_div = self.tb_combo.itemData(idx)
        if sec_per_div is not None:
            self._send_worker_cmd({"cmd": "set_timebase", "sec_per_div": sec_per_div})

    def _sync_divider_spin(self, divider: int) -> None:
        self.divider_spin.blockSignals(True)
        self.divider_spin.setValue(divider)
        self.divider_spin.blockSignals(False)

    def _toggle_connection(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.connect_btn.setEnabled(False)
            self.worker.stop()
            self.worker.wait(3000)
            self.connect_btn.setEnabled(True)
            return

        self.connect_btn.setEnabled(False)
        self.idn_label.setText("Status: Connecting...")
        self.worker = ScopeWorker(
            ipc_server=self.ipc_server,
            direct_source=self.direct_source,
            use_mock=self.mock_checkbox.isChecked(),
            channel=self.channel_combo.currentText(),
            divider=self.divider_spin.value(),
            poll_interval_ms=self.poll_spin.value(),
        )
        self.worker.fetch_waveform = self.wf_enable_cb.isChecked()
        self.worker.auto_timebase = self.auto_tb_cb.isChecked()

        self.worker.connected_signal.connect(self._on_connected)
        self.worker.disconnected_signal.connect(self._on_disconnected)
        self.worker.measurement_ready.connect(self._on_measurement)
        self.worker.waveform_ready.connect(self._on_waveform)
        self.worker.divider_synced.connect(self._sync_divider_spin)
        self.worker.error_signal.connect(self._on_scope_error)
        self.worker.start()

    def _on_connected(self, idn: str) -> None:
        self.idn_label.setText(f"Connected: {idn}")
        self.connect_btn.setText("Disconnect")
        self.connect_btn.setEnabled(True)
        self.mock_checkbox.setEnabled(False)
        self._clear_trend()

    def _on_disconnected(self) -> None:
        self.idn_label.setText("Status: Disconnected")
        self.connect_btn.setText("Connect Scope")
        self.connect_btn.setEnabled(True)
        self.mock_checkbox.setEnabled(True)
        self.method_badge.setText("IDLE")
        self.method_badge.setStyleSheet(
            "background-color: #424242; color: white; font-family: Consolas; "
            "font-size: 13px; font-weight: bold; border-radius: 6px; padding: 6px;"
        )

    def _on_scope_error(self, msg: str) -> None:
        QMessageBox.warning(self, "Scope Error", msg)

    def _on_measurement(self, meas: MeasurementResult, tag: str) -> None:
        self.tag_label.setText(f"FPGA Tag: {tag if tag else '-'}")
        if meas.valid and meas.original_hz is not None and meas.divided_hz is not None:
            self.orig_freq_label.setText(f"Original: {format_freq(meas.original_hz)}")
            self.div_freq_label.setText(f"Divided: {meas.divided_hz:.6f} Hz")
            self.method_badge.setText(meas.method)
            bg = "#1565c0" if meas.method in ("COUNTER", "FREQ") else "#ef6c00"
            self.method_badge.setStyleSheet(
                f"background-color: {bg}; color: white; font-family: Consolas; "
                "font-size: 13px; font-weight: bold; border-radius: 6px; padding: 6px;"
            )

            if not self.trend_t:
                self.t_start = meas.timestamp
            self.trend_t.append(max(0.0, meas.timestamp - self.t_start))
            self.trend_f.append(meas.original_hz)
            self.trend_curve.setData(list(self.trend_t), list(self.trend_f))

            if self.csv_writer is not None:
                iso = datetime.fromtimestamp(meas.timestamp).strftime("%H:%M:%S.%f")[:-3]
                self.csv_writer.writerow(
                    [iso, meas.method, f"{meas.divided_hz:.6f}", f"{meas.original_hz:.2f}", tag]
                )
                self.csv_file.flush()
        else:
            self.orig_freq_label.setText("Original: ---")
            self.div_freq_label.setText("Divided: NO SIGNAL")
            self.method_badge.setText("FAIL")
            self.method_badge.setStyleSheet(
                "background-color: #c62828; color: white; font-family: Consolas; "
                "font-size: 13px; font-weight: bold; border-radius: 6px; padding: 6px;"
            )

    def _on_waveform(self, wf: WaveformData) -> None:
        self.wf_curve.setData(wf.time_s, wf.voltage_v)
        self.trig_line.setValue(wf.trigger_level)

    def _toggle_csv_logging(self) -> None:
        if self.csv_file is not None:
            self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None
            self.log_btn.setText("Start CSV Logging")
            self.log_status_label.setText(f"Saved: {self.csv_filename}")
            return

        self.csv_filename = f"clock_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        self.csv_file = open(self.csv_filename, "w", newline="", encoding="utf-8")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(["Timestamp", "Method", "Divided_Hz", "Original_Hz", "Tag"])
        self.log_btn.setText("Stop CSV Logging")
        self.log_status_label.setText(f"Logging -> {self.csv_filename}")

    def _clear_trend(self) -> None:
        self.trend_t.clear()
        self.trend_f.clear()
        self.trend_curve.setData([], [])
        self.t_start = time.time()

    # =========================================================================
    # DCO Auto-Config & External Condition API Handlers
    # =========================================================================
    def _append_dco_log(self, msg: str) -> None:
        self.dco_log_box.appendPlainText(msg)

    def _build_condition_from_ui(self, char_only: bool) -> TestCondition:
        selected_devs = [d for d, cb in self.dev_checks.items() if cb.isChecked()]
        if not selected_devs:
            raise ValueError("최소 1개 이상의 JTAG 장치를 선택하세요.")
        selected_dcos = [d for d, cb in self.dco_checks.items() if cb.isChecked()]
        if not selected_dcos:
            raise ValueError("최소 1개 이상의 DCO를 선택하세요.")

        targets = [] if char_only else parse_freq_list(self.target_freqs_edit.toPlainText())
        spec = DCOSpec(
            d_bits=self.d_bits_spin.value(),
            div_bits=self.div_bits_spin.value(),
            clk_check_divider=self.clk_check_div_spin.value(),
            d_zero_is_off=True,
        )
        ch_map: dict[int, str] = {}
        if self.dco0_ch_combo.currentIndex() > 0:
            ch_map[0] = self.dco0_ch_combo.currentText()
        if self.dco1_ch_combo.currentIndex() > 0:
            ch_map[1] = self.dco1_ch_combo.currentText()

        return TestCondition(
            chip_id=self.chip_edit.text().strip() or "CHIP_01",
            temperature_c=self.temp_spin.value(),
            target_freqs_hz=targets,
            tolerance_pct=self.tol_spin.value(),
            device_ids=selected_devs,
            dco_ids=selected_dcos,
            verify_on_hw=self.verify_cb.isChecked(),
            settling_time_s=0.15 if self.mock_checkbox.isChecked() else 0.35,
            dco_spec=spec,
            dco_channel_map=ch_map,
        )

    def _start_dco_ui_job(self, char_only: bool) -> None:
        if not self._is_scope_connected():
            QMessageBox.warning(
                self,
                "Scope Not Connected",
                "오실로스코프가 연결되지 않았습니다.\n상단의 'Connect Scope' 버튼을 먼저 눌러주세요.",
            )
            return
        if self.dco_worker is not None and self.dco_worker.isRunning():
            QMessageBox.information(self, "Busy", "현재 DCO 측정 작업이 실행 중입니다.")
            return
        try:
            cond = self._build_condition_from_ui(char_only=char_only)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Input", str(exc))
            return
        self._launch_dco_worker(cond, force_rechar=self.rechar_cb.isChecked(), external_reply=None)

    def _on_external_job(
        self,
        cond: TestCondition,
        force_rechar: bool,
        reply_fn: Callable[[dict[str, Any]], None],
    ) -> None:
        self._append_dco_log(
            f"[External API] 작업 수신: Chip={cond.chip_id}, Temp={cond.temperature_c:.1f}°C, "
            f"Targets={len(cond.target_freqs_hz)}개"
        )
        self.chip_edit.setText(cond.chip_id)
        self.temp_spin.setValue(cond.temperature_c)
        self.tol_spin.setValue(cond.tolerance_pct)
        if cond.target_freqs_hz:
            self.target_freqs_edit.setPlainText(
                ", ".join(format_freq(f).replace(" ", "") for f in cond.target_freqs_hz)
            )
        self.tabs.setCurrentIndex(1)

        if not self._is_scope_connected():
            reply_fn(
                {
                    "type": "error",
                    "message": "Scope is not connected in scope_ui.py. Click 'Connect Scope' first.",
                }
            )
            return
        if self.dco_worker is not None and self.dco_worker.isRunning():
            reply_fn({"type": "error", "message": "DCO Auto-Config is currently busy."})
            return

        self._launch_dco_worker(cond, force_rechar=force_rechar, external_reply=reply_fn)

    def _launch_dco_worker(
        self,
        cond: TestCondition,
        force_rechar: bool,
        external_reply: Optional[Callable[[dict[str, Any]], None]],
    ) -> None:
        self.result_table.setRowCount(0)
        self.char_plot.clear()
        self.char_curves.clear()
        self.dco_progress.setValue(0)

        self.char_btn.setEnabled(False)
        self.auto_btn.setEnabled(False)
        self.dco_stop_btn.setEnabled(True)

        self.dco_worker = DCOEngineWorker(
            engine=self.dco_engine,
            condition=cond,
            force_rechar=force_rechar,
            external_reply=external_reply,
        )
        self.dco_worker.log_signal.connect(self._append_dco_log)
        self.dco_worker.progress_signal.connect(self._on_dco_progress)
        self.dco_worker.char_done_signal.connect(self._on_char_done)
        self.dco_worker.result_signal.connect(self._on_search_result)
        self.dco_worker.finished_job_signal.connect(self._on_dco_finished)
        self.dco_worker.error_signal.connect(self._on_dco_error)
        self.dco_worker.start()

    def _on_dco_stop(self) -> None:
        self.dco_engine.cancel()
        self._append_dco_log("[System] 중단 요청됨...")

    def _on_dco_progress(self, cur: int, total: int) -> None:
        if total > 0:
            self.dco_progress.setValue(int((cur / total) * 100))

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
            if col == 3:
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

    def _on_dco_finished(
        self, chars: list[DCOCharacterization], results: list[TargetSearchResult]
    ) -> None:
        self.last_chars = chars
        self.last_results = results
        self.char_btn.setEnabled(True)
        self.auto_btn.setEnabled(True)
        self.dco_stop_btn.setEnabled(False)
        self.dco_progress.setValue(100)

        matched = sum(1 for r in results if r.status == MatchStatus.MATCHED)
        grey = sum(1 for r in results if r.status == MatchStatus.GREY_ZONE)
        self._append_dco_log(
            f"[Done] 작업 완료: Char {len(chars)}개 DCO | Target {len(results)}개 "
            f"(MATCHED={matched}, GREY_ZONE={grey})"
        )

    def _on_dco_error(self, msg: str) -> None:
        self.char_btn.setEnabled(True)
        self.auto_btn.setEnabled(True)
        self.dco_stop_btn.setEnabled(False)
        self._append_dco_log(f"[ERROR] {msg}")
        QMessageBox.critical(self, "DCO Job Error", msg)

    def _on_apply_manual_dco(self) -> None:
        dev_id = self.man_dev_combo.currentText()
        dco_id = self.man_dco_combo.currentIndex()
        div_code = self.man_div_combo.currentData()
        en = self.man_en_cb.isChecked()
        dco_sel = bool(self.man_sel_combo.currentData())
        cfg = DCOConfig.from_pins(
            d0=self.cb_1w.isChecked(),
            d1=self.cb_2w.isChecked(),
            d2=self.cb_4w.isChecked(),
            d3=self.cb_8w.isChecked(),
            div=div_code,
            en=en,
            dco_sel=dco_sel,
        )
        dev = self.jtag_manager.get_device(dev_id)
        dev.select_output_mux(dco_id)
        dev.write_dco_config(dco_id, cfg)
        # CLK_CHECK is always 2^15 divided
        self.direct_source.set_divider(self.clk_check_div_spin.value())
        self.direct_source.set_tag(
            f"MAN|{dev_id}|DCO{dco_id}|D={cfg.d}|DIV={cfg.div}|EN={int(cfg.en)}|SEL={int(cfg.dco_sel)}"
        )
        self._append_dco_log(
            f"[Manual] {dev_id}/DCO{dco_id} <- D={cfg.d} ({cfg.d_bits_str}), "
            f"DIV={cfg.div} (2^{cfg.div}), EN={int(cfg.en)}, DCO_SEL={int(cfg.dco_sel)}"
        )

    def _on_dco_export(self) -> None:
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
        self._append_dco_log(
            f"[Export] 저장 완료:\n  JSON: {json_path.resolve()}\n  CSV:  {csv_path.resolve()}"
        )
        QMessageBox.information(
            self,
            "Export Complete",
            f"결과가 저장되었습니다:\n{json_path.resolve()}\n{csv_path.resolve()}",
        )

    def closeEvent(self, event) -> None:
        self.dco_engine.cancel()
        if self.dco_worker is not None and self.dco_worker.isRunning():
            self.dco_worker.wait(3000)
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3000)
        if self.csv_file is not None:
            self.csv_file.close()
        self.cond_server.stop()
        self.ipc_server.stop()
        self.jtag_manager.disconnect_all()
        super().closeEvent(event)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified DSO-X 2012A Scope & Multi-JTAG DCO Auto-Config Studio"
    )
    parser.add_argument(
        "--sim", action="store_true", help="Start with Scope Simulation Mode checked"
    )
    parser.add_argument(
        "--port", type=int, default=5055, help="Scope TCP IPC Server port (default: 5055)"
    )
    parser.add_argument(
        "--api-port",
        type=int,
        default=5056,
        help="External Condition API Server port (default: 5056)",
    )
    args = parser.parse_args()

    app = QApplication(sys.argv)
    win = ScopeMainWindow(ipc_port=args.port, api_port=args.api_port, start_mock=args.sim)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

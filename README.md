# ClockForge

Multi-Vendor Oscilloscope Waveform Monitor & Multi-JTAG DCO Auto-Configuration Studio for TRNG / Clock Characterization.

## Features
- **Auto-Detecting Oscilloscope Driver (`scope_driver.py`)**: Automatically detects **Keysight / Agilent** (`DSO-X / MSO-X`) and **Tektronix** (`TBS / TDS / DPO / MDO / MSO`) oscilloscopes via `*IDN?`, plus a built-in hardware-free simulator (`--sim`).
- **Dual-Mode Wideband Frequency Measurement**: High-precision hardware counter/frequency measurement (`>= 10 Hz`) with automatic fallback to period measurement (`< 10 Hz`) for signals down to `0.305 Hz` (`10 kHz` divided by $2^{15}$).
- **Unified Studio UI (`scope_ui.py`)**:
  - **Tab 1 — Oscilloscope & Live Waveform**: Real-time waveform, trigger level overlay, original frequency trend, Time/div & trigger control, CSV logging, and TCP NDJSON IPC server (`127.0.0.1:5055`).
  - **Tab 2 — DCO Auto-Config & Characterization**: Multi-JTAG / Multi-DCO management, 16-point DCO characterization (4-bit NMOS: `1W, 2W, 4W, 8W`), target frequency list auto-config search (`2^0..2^15` internal mux) with **Grey Zone (`GREY_ZONE`)** detection, manual register control, and JSON/CSV export.
- **Reusable Python Library (`dco_tuner/`)**: Importable package with `JTAGDeviceWrapper` abstraction and an External Condition API Server (`127.0.0.1:5056`) so external Python scripts can inject `(chip_id, temperature_c, target_freqs_hz)` jobs.

## Quick Start
```powershell
pip install -r requirements.txt

# Run unified UI (real oscilloscope — Keysight or Tektronix auto-detected)
python scope_ui.py

# Run unified UI in simulation mode (no hardware required)
python scope_ui.py --sim

# Send measurement conditions from an external Python script
python external_job_sender_example.py
```

"""
Example 1: Send measurement conditions (temperature, chip_id, target_freqs)
           from an external Python program to dco_tuner_ui.py (127.0.0.1:5056).
Example 2: Run the `dco_tuner` Python library directly in headless mode.
"""

from __future__ import annotations

import argparse
import json
import socket

from dco_tuner import (
    DCOAutoConfigEngine,
    LocalSimMeasurementSource,
    MultiJTAGManager,
    TestCondition,
    format_freq,
)


def send_condition_to_ui(
    host: str = "127.0.0.1",
    port: int = 5056,
    chip_id: str = "CHIP_07",
    temperature_c: float = 85.0,
) -> None:
    """Send a JSON TestCondition to running dco_tuner_ui.py and wait for results."""
    job = {
        "cmd": "run_auto_config",
        "chip_id": chip_id,
        "temperature_c": temperature_c,
        "device_ids": ["JTAG_0", "JTAG_1"],
        "dco_ids": [0, 1],
        "target_freqs_hz": [950e6, 500e6, 200e6, 100e6, 12.5e6, 1e6, 50e3, 10e3, 1e3],
        "tolerance_pct": 2.0,
        "verify_on_hw": True,
        "force_recharacterize": True,
    }

    with socket.create_connection((host, port), timeout=120.0) as sock:
        sock.sendall((json.dumps(job) + "\n").encode("utf-8"))
        reader = sock.makefile("r", encoding="utf-8")
        for line in reader:
            msg = json.loads(line)
            msg_type = msg.get("type")
            if msg_type == "accepted":
                print(f"[External] Job accepted by UI: {msg}")
            elif msg_type == "completed":
                results = msg.get("target_search_results", [])
                print(f"\n[External] Job completed! ({len(results)} target results)")
                for r in results:
                    cfg = r["best_config"] or {}
                    print(
                        f"  {r['device_id']}/DCO{r['dco_id']} | "
                        f"Target={format_freq(r['target_hz']):>12s} | "
                        f"Status={r['status']:9s} | "
                        f"NMOS={cfg.get('nmos_code', '-'):>2} | "
                        f"Div=2^{cfg.get('div_sel', '-')} | "
                        f"Err={r['error_pct']:+6.2f}% | {r['note']}"
                    )
                break
            elif msg_type == "error":
                print(f"[External] Error from UI: {msg.get('message')}")
                break


def run_headless_library_demo() -> None:
    """Use `dco_tuner` directly as a pure Python module without launching any UI."""
    jtag_mgr = MultiJTAGManager.create_mock_cluster(num_devices=2, dcos_per_device=2)
    jtag_mgr.connect_all()

    dummy_src = LocalSimMeasurementSource(lambda: 0.0)
    engine = DCOAutoConfigEngine(jtag_mgr, dummy_src)
    sim_src = LocalSimMeasurementSource(engine.get_active_sim_hz)
    sim_src.connect()
    engine.scope_source = sim_src

    condition = TestCondition(
        chip_id="CHIP_01",
        temperature_c=25.0,
        target_freqs_hz=[950e6, 500e6, 100e6, 15e6, 1e6, 50e3, 10e3, 1e3],
        tolerance_pct=2.0,
        device_ids=["JTAG_0", "JTAG_1"],
        dco_ids=[0, 1],
        settling_time_s=0.01,
    )

    chars, results = engine.run_condition(condition, on_log=print)
    matched = sum(1 for r in results if r.status.value == "MATCHED")
    grey = sum(1 for r in results if r.status.value == "GREY_ZONE")
    print(f"\n=== Summary: {len(chars)} DCOs characterized | MATCHED={matched}, GREY_ZONE={grey} ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run dco_tuner library directly without connecting to dco_tuner_ui.py",
    )
    args = parser.parse_args()

    if args.headless:
        run_headless_library_demo()
    else:
        send_condition_to_ui()

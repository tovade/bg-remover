"""scripts/hardware_table.py on a made-up `logo-bg-cli benchmark` report."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "hardware_table", Path(__file__).resolve().parents[1] / "scripts" / "hardware_table.py"
)
ht = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ht)


def run(adapter, mode, outcome, ms, precision):
    return {
        "adapter": adapter, "device": "Intel(R) Graphics" if adapter == 0 else "CPU name", "mode": mode,
        "outcome": outcome, "precision": precision, "load_ms": 500.0, "first_image_ms": 1000.0,
        "times": [{"size": 1024, "median_ms": ms, "max_ms": ms + 5, "rounds": 5}] if outcome == "ok" else [],
        "peak_ram_mb": 700, "peak_gpu_mb": 900 if adapter is not None else None, "golden": [],
    }


REPORT = {
    "format": 1,
    "created_utc": "2026-12-08T10:00:00Z",
    "pc": {
        "windows": {"name": "Windows 11 Home", "release": "24H2", "build": "26100.1"},
        "cpu": {"name": "Intel(R) Core(TM) i5-8250U CPU @ 1.60GHz", "cores": 4, "threads": 8,
                "performance_cores": None, "efficient_cores": None},
        "ram_mb": 8192,
        "power": "on_battery",
        "adapters": [{"index": 0, "name": "Intel(R) Graphics", "vendor_id": "0x8086", "dedicated_mb": 128,
                      "shared_mb": 4000, "driver": "31.0.1", "integrated": True, "software": False,
                      "high_performance": True}],
    },
    "power_at_end": "on_battery",
    "settings": {"sizes": [1024], "warmup_rounds": 2, "rounds": 5},
    "runs": [run(0, "normal", "wrong_output", 0, "fp16"), run(0, "fast", "ok", 300.0, "fp16"),
             run(None, "normal", "ok", 900.0, "int8")],
    "automatic": 0,
    "fastest": 1,
    "fastest_default": 2,
}


def test_table_rows():
    lines = ht.table([REPORT]).splitlines()
    assert len(lines) == 2 + 3
    assert lines[0].count("|") == lines[1].count("|") == lines[2].count("|")
    assert "i5-8250U, 8 GB, Win 26100, **on battery**" in lines[2]
    assert "**wrong output**" in lines[2] and lines[2].rstrip(" |").endswith("A")
    assert "integrated, shared, driver 31.0.1" in lines[2]
    assert "| 300 |" in lines[3] and "F+" in lines[3]
    assert "CPU 4c/8t" in lines[4] and "| 900 |" in lines[4] and lines[4].rstrip(" |").endswith("F")


def test_update_between_markers(tmp_path):
    doc = tmp_path / "RESULTS.md"
    doc.write_text(f"intro\n{ht.START}\nold\n{ht.END}\noutro\n", encoding="utf-8")
    ht.update(doc, "new table")
    assert doc.read_text(encoding="utf-8") == f"intro\n{ht.START}\nnew table\n{ht.END}\noutro\n"
    doc.write_text("no markers", encoding="utf-8")
    with pytest.raises(SystemExit):
        ht.update(doc, "x")


def test_short_cpu_names():
    assert ht.short_cpu("Intel(R) Core(TM) Ultra 9 275HX") == "Intel Core Ultra 9 275HX"
    assert ht.short_cpu("AMD Ryzen 7 5800H with Radeon Graphics") == "AMD Ryzen 7 5800H with Radeon Graphics"
    assert ht.short_cpu("AMD Ryzen 5 3600 6-Core Processor") == "AMD Ryzen 5 3600"

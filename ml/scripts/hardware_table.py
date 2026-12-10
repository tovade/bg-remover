"""Turn `logo-bg-cli benchmark` reports into the hardware table in docs/RESULTS.md.

    uv run python scripts/hardware_table.py                    # print the table (docs/benchmarks/*.json)
    uv run python scripts/hardware_table.py --update           # and write it into docs/RESULTS.md
    uv run python scripts/hardware_table.py D:/sent/*.json     # other reports

One row per device and mode; the PC is named on its first row. In the last column, **A** marks what the
app's Automatic setting uses on that PC and **F** the fastest device with correct output (at the
largest size, default settings; **F+** with "Faster on the graphics card").
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
START, END = "<!-- hardware-table:start -->", "<!-- hardware-table:end -->"


def short_cpu(name: str) -> str:
    name = re.sub(r"\((R|TM|C)\)|®|™", "", name, flags=re.I)
    name = re.sub(r"\s+(CPU\s+)?@.*$", "", name)
    name = re.sub(r"\b(\d+-Core )?Processor\b", "", name)
    return re.sub(r"\s+", " ", name).strip()


def pc_cell(r: dict) -> str:
    pc = r["pc"]
    win = pc["windows"]
    power = {"plugged_in": "", "no_battery": ", desktop", "on_battery": ", **on battery**"}.get(pc["power"], "")
    if r.get("power_at_end", pc["power"]) != pc["power"]:
        power += ", **power changed during the run**"
    build = win["build"].split(".")[0]
    return f"{short_cpu(pc['cpu']['name'])}, {pc['ram_mb'] / 1024:.0f} GB, Win {build}{power} ({r['created_utc'][:10]})"


def device_type(r: dict, run: dict) -> str:
    if run["adapter"] is None:
        cpu = r["pc"]["cpu"]
        hybrid = cpu.get("performance_cores")
        return f"CPU {cpu['cores']}c/{cpu['threads']}t" + (f" ({hybrid}P+{cpu['efficient_cores']}E)" if hybrid else "")
    a = next((a for a in r["pc"]["adapters"] if a["index"] == run["adapter"]), None)
    if a is None:
        return "GPU"
    kind = {True: "integrated", False: "separate"}.get(a["integrated"], "GPU")
    memory = f"{a['dedicated_mb'] / 1024:.0f} GB" if not a["integrated"] else "shared"
    return f"{kind}, {memory}, driver {a['driver'] or '?'}"


def model(run: dict) -> str:
    p = run.get("precision") or ("fp16" if run["adapter"] is not None else "int8")
    return p + (" fast" if run["mode"] == "fast" else "")


def rows(r: dict, sizes: list[int]) -> list[list[str]]:
    out = []
    for i, run in enumerate(r["runs"]):
        times = {t["size"]: t for t in run["times"]}
        first = ""
        if run.get("load_ms") is not None and run.get("first_image_ms") is not None:
            first = f"{(run['load_ms'] + run['first_image_ms']) / 1000:.1f}"
        memory = run.get("peak_gpu_mb") if run["adapter"] is not None else run.get("peak_ram_mb")
        status = {"ok": "ok", "wrong_output": "**wrong output**", "failed": "**failed**"}[run["outcome"]]
        marks = []
        if i == r.get("automatic"):
            marks.append("A")
        if i == r.get("fastest_default"):
            marks.append("F")
        elif i == r.get("fastest"):
            marks.append("F+")
        out.append([
            pc_cell(r) if i == 0 else "",
            run["device"],
            device_type(r, run),
            model(run),
            first,
            *[f"{times[s]['median_ms']:.0f}" if s in times else "–" for s in sizes],
            f"{memory}" if memory is not None else "",
            status,
            " ".join(marks),
        ])
    return out


def table(reports: list[dict]) -> str:
    sizes = sorted({s for r in reports for s in r["settings"]["sizes"]})
    head = ["PC", "Device", "Type", "Model", "First (s)", *[f"{s} px ms" for s in sizes], "Memory MB", "Output", ""]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in sorted(reports, key=lambda r: (r["pc"]["cpu"]["name"], r["created_utc"])):
        lines += ["| " + " | ".join(row) + " |" for row in rows(r, sizes)]
    return "\n".join(lines)


def update(results: Path, text: str) -> None:
    doc = results.read_text(encoding="utf-8")
    if START not in doc or END not in doc:
        raise SystemExit(f"{results} has no {START} … {END} markers to write between.")
    before, rest = doc.split(START, 1)
    after = rest.split(END, 1)[1]
    results.write_text(f"{before}{START}\n{text}\n{END}{after}", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reports", nargs="*", help="report files (default: docs/benchmarks/*.json)")
    ap.add_argument("--update", action="store_true", help="write the table into docs/RESULTS.md")
    args = ap.parse_args()
    paths = [p for pattern in (args.reports or [str(ROOT / "docs/benchmarks/*.json")]) for p in glob.glob(pattern)]
    if not paths:
        raise SystemExit("No reports found (put them in docs/benchmarks/).")
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in sorted(set(paths))]
    for p, r in zip(sorted(set(paths)), reports):
        if r.get("format") != 1:
            raise SystemExit(f"{p}: report format {r.get('format')}, this script reads 1")
    text = table(reports)
    print(text)
    if args.update:
        update(ROOT / "docs/RESULTS.md", text)
        print(f"\nWrote {len(reports)} report(s) into docs/RESULTS.md")


if __name__ == "__main__":
    main()

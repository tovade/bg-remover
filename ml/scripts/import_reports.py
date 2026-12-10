"""Turn the app's bad-result reports into a test set and a training set.

    uv run python scripts/import_reports.py                      # from the app's own reports folder
    uv run python scripts/import_reports.py --reports D:/reports # e.g. reports someone sent you

Writes (rebuilt every time, so re-run after new reports):

- data/eval/reports/   a stable 25% of the corrected reports: real failures, never trained on.
                       Score a model on them:  scripts/evaluate.py --method <run> --set data/eval/reports
- data/reports/train/  the rest, picked up by scripts/train.py (data.report_dir, data.report_ratio).

Reports without a correction (no touch-ups, sliders untouched) are listed but not imported.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from logo_matting.reports import default_reports_dir, import_reports


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports", type=Path, default=default_reports_dir(), help="the app's reports folder")
    ap.add_argument("--test-out", type=Path, default=Path("data/eval/reports"))
    ap.add_argument("--train-out", type=Path, default=Path("data/reports/train"))
    args = ap.parse_args()
    if not args.reports.is_dir():
        raise SystemExit(f"No reports folder at {args.reports} (the app creates it with the first report).")

    s = import_reports(args.reports, args.test_out, args.train_out)
    print(f"{s['reports']} reports in {args.reports}")
    print(f"  test set:     {s['test']:4d} -> {args.test_out}")
    print(f"  training set: {s['train']:4d} -> {args.train_out}")
    if s["model_mae_test"] is not None:
        print(f"  the reporting model's alpha MAE on the test set: {s['model_mae_test']:.1f} (×1000)")
    if s["uncorrected"]:
        print(f"  not imported, no correction ({len(s['uncorrected'])}): {', '.join(s['uncorrected'][:10])}"
              + (" …" if len(s["uncorrected"]) > 10 else ""))
        print("    Fix them in the app with Keep/Remove and report again, or label them by hand.")


if __name__ == "__main__":
    main()

"""Command-line entry point for reproducible FlowCast runs."""
import argparse
import json
import logging
from pathlib import Path
from .config import ROOT, load_config, project_path
from .data import load_and_prepare
from .train import train_all

def main():
    parser = argparse.ArgumentParser(description="Build the FlowCast data and modelling pipeline.")
    parser.add_argument("command", choices=["prepare", "train", "all"])
    parser.add_argument("--skip-deep", action="store_true", help="Skip optional PyTorch LSTM training.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    processed = project_path(cfg["data"]["processed"])
    if args.command in {"prepare", "all"}:
        frame, report = load_and_prepare(
            project_path(cfg["data"]["traffic"]), project_path(cfg["data"]["weather"]),
            project_path(cfg["data"]["calendar"]), processed)
        report_path = ROOT / "artifacts" / "reports" / "data_quality.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Prepared {len(frame):,} rows -> {processed}")
        print(f"Data-quality report -> {report_path}")
    if args.command in {"train", "all"}:
        if not processed.exists():
            raise SystemExit("Processed data missing. Run: python -m flowcast.cli prepare")
        import pandas as pd
        frame = pd.read_csv(processed, parse_dates=["timestamp"])
        result = train_all(frame, ROOT / "artifacts" / "models",
                           max_rows=cfg["model"]["max_train_rows"],
                           train_deep=not args.skip_deep)
        print(json.dumps(result, indent=2))
if __name__ == "__main__":
    main()

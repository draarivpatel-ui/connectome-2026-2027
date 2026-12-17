#!/usr/bin/env python3
"""Reproduce the human analysis offline, or rebuild inputs from public records.

Default mode uses supplied real derived observations. --raw --download rebuilds
those observations from the public time series, confounds, ECG, and tables.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from threadpoolctl import threadpool_limits

from download_data import Downloader, sha256
from human_analysis import run
from physiology_features import extract_all

ROOT = Path(__file__).resolve().parents[1]


def verify_frozen(root):
    path = root / "data/frozen/frozen_input_checksums.json"
    checksums = json.loads(path.read_text())
    for rel, expected in checksums.items():
        source = root / rel
        if not source.is_file() or sha256(source) != expected:
            raise ValueError("Frozen input checksum mismatch " + rel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--fly", action="store_true", help="Also run the full male CNS analysis")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.download and not args.raw:
        parser.error("--download requires --raw")
    if args.raw:
        if args.download:
            data = Downloader(root)
            data.tables()
            data.brain()
            import pandas as pd
            ids = sorted(pd.read_csv(root / "data/neuroimaging/schaefer100_timeseries_long.csv", usecols=[0]).iloc[:, 0].unique())
            data.confounds(ids)
            data.physiology(ids)
        extract_all(root)
    else:
        verify_frozen(root)
    with threadpool_limits(limits=1):
        run(root, frozen=not args.raw)
    subprocess.run([sys.executable, str(root / "src/make_figures.py"), "--root", str(root)], check=True)
    if args.fly:
        if args.download:
            Downloader(root).fly()
        subprocess.run([sys.executable, str(root / "src/track1_fly_analysis.py"), "--root", str(root)], check=True)


if __name__ == "__main__":
    main()

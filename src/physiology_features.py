"""Extract conservative ECG rate and RMSSD estimates from real LEMON recordings.

Two QRS detectors must agree. MRI ECG is vulnerable to artifacts. These estimates
are analyzed as provisional HRV sensitivity measures with their automated QC
status retained. They are not presented as independently validated biomarkers.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal
import neurokit2 as nk

ROOT = Path(__file__).resolve().parents[1]


def retire_failed_record_outputs(root, sid):
    """Retain superseded exports outside current results after detector failure."""
    root = Path(root)
    stale = [root / "results/tables" / (sid + "_rr_intervals.csv"),
             root / "data/physiology/derived_qc" / (sid + ".npz")]
    records = []
    for path in stale:
        if not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        archive = root / "reviews/superseded_ecg_outputs"
        archive.mkdir(parents=True, exist_ok=True)
        target = archive / (path.stem + "_prior_" + digest[:12] + path.suffix)
        copy_number = 1
        while target.exists():
            target = archive / (path.stem + "_prior_" + digest[:12] + "_" + str(copy_number) + path.suffix)
            copy_number += 1
        original = str(path.relative_to(root))
        path.replace(target)
        records.append(dict(original=original, retired=str(target.relative_to(root)), sha256=digest))
    return records


def detect_qrs(ecg, fs):
    target_fs = 250
    ecg = np.asarray(ecg, float)
    if not np.all(np.isfinite(ecg)):
        raise ValueError("ECG contains non-finite samples")
    ratio = int(round(fs / target_fs))
    if ratio < 1 or abs(fs / ratio - target_fs) > 1e-8:
        raise ValueError("Expected a sample rate divisible by 250 Hz")
    decimated = signal.resample_poly(ecg, 1, ratio)
    sos = signal.butter(3, [5, 25], fs=target_fs, btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, decimated)
    scale = np.median(np.abs(filtered - np.median(filtered))) / 0.67448975
    if scale < 1e-10:
        raise ValueError("Flat ECG trace")
    high, low = np.quantile(filtered, [0.997, 0.003])
    polarity = 1 if abs(high) >= abs(low) else -1
    # Use established QRS algorithms, rather than amplitude-only peak counting.
    # Both algorithms operate on the same ECG and are not independent validation.
    neurokit_clean = nk.ecg_clean(polarity * decimated, sampling_rate=target_fs, method="neurokit")
    _, primary = nk.ecg_peaks(neurokit_clean, sampling_rate=target_fs, method="neurokit", correct_artifacts=False)
    pan_clean = nk.ecg_clean(polarity * decimated, sampling_rate=target_fs, method="pantompkins1985")
    _, secondary = nk.ecg_peaks(pan_clean, sampling_rate=target_fs, method="pantompkins1985", correct_artifacts=False)
    primary_peaks = np.asarray(primary["ECG_R_Peaks"], int)
    secondary_peaks = np.asarray(secondary["ECG_R_Peaks"], int)
    if len(primary_peaks) < 10 or len(secondary_peaks) < 10:
        raise ValueError("No reliable QRS peaks")
    from scipy.spatial import cKDTree
    distances, nearest = cKDTree(primary_peaks[:, None]).query(secondary_peaks[:, None])
    close = distances <= 0.15 * target_fs
    lag = float(np.median(secondary_peaks[close] - primary_peaks[nearest[close]])) if close.any() else 0
    aligned_secondary = secondary_peaks - lag
    match_a = np.mean(cKDTree(aligned_secondary[:, None]).query(primary_peaks[:, None])[0] <= 0.05 * target_fs)
    match_b = np.mean(cKDTree(primary_peaks[:, None]).query(aligned_secondary[:, None])[0] <= 0.05 * target_fs)
    f1 = 2 * match_a * match_b / max(match_a + match_b, 1e-12)
    # Refine the primary peak times on the original 1 kHz signal to retain 1 ms resolution.
    full_sos = signal.butter(3, [5, 25], fs=fs, btype="bandpass", output="sos")
    full_filtered = signal.sosfiltfilt(full_sos, ecg)
    refined = []
    radius = int(round(0.012 * fs))
    for peak in primary_peaks:
        center = int(round(peak * fs / target_fs))
        lo, hi = max(0, center - radius), min(len(ecg), center + radius + 1)
        refined.append(lo + int(np.argmax(polarity * full_filtered[lo:hi])))
    peak_times = np.unique(refined) / fs
    rr = np.diff(peak_times)
    med = signal.medfilt(rr, kernel_size=11)
    valid = (rr >= 0.333) & (rr <= 1.5) & (np.abs(rr - med) <= 0.2 * np.maximum(med, 0.001))
    adjacent_valid = valid[:-1] & valid[1:]
    differences = np.diff(rr)[adjacent_valid]
    sharpness = float(np.median(np.abs(filtered[primary_peaks])) / scale)
    metrics = dict(
        n_beats=len(peak_times), detector_agreement_f1=float(f1), polarity=polarity,
        primary_detector="NeuroKit gradient QRS", secondary_detector="Pan-Tompkins 1985 via NeuroKit2",
        secondary_median_lag_ms=1000 * lag / target_fs, peak_timing_resolution_ms=1000 / fs,
        qrs_prominence_to_noise=float(sharpness), rejected_rr_fraction=float(1 - valid.mean()),
        recording_seconds=len(ecg) / fs,
        ecg_heart_rate_bpm=float(60 / np.median(rr[valid])) if np.any(valid) else None,
        rmssd_ms=float(1000 * np.sqrt(np.mean(differences**2))) if len(differences) else None,
        sdnn_ms=float(1000 * rr[valid].std(ddof=1)) if np.count_nonzero(valid) > 1 else None,
        valid_successive_rr_pairs=int(np.count_nonzero(adjacent_valid)),
    )
    passed = (f1 >= 0.95 and metrics["rejected_rr_fraction"] <= 0.05
              and len(differences) >= 300 and sharpness >= 5)
    metrics["automated_qc_pass"] = bool(passed)
    metrics["human_trace_reviewed"] = False
    return metrics, peak_times, rr, valid, decimated, filtered


def extract_all(root=ROOT):
    root = Path(root)
    out = root / "results/tables"
    out.mkdir(parents=True, exist_ok=True)
    rows, traces = [], []
    for path in sorted((root / "data/physiology/ecg").glob("*.tsv.gz")):
        sid = path.name.split("_ses-")[0]
        meta = json.loads(path.with_name(path.name.replace(".tsv.gz", ".json")).read_text())
        try:
            fs = float(meta["SamplingFrequency"])
            columns = meta["Columns"]
            raw = pd.read_csv(path, sep="\t", header=None, usecols=[columns.index("ecg")])[columns.index("ecg")].to_numpy()
            # Remove 7 seconds corresponding to the five discarded fMRI volumes.
            start = int(5 * 1.4 * fs)
            raw = raw[start:]
            metrics, peaks, rr, valid, decimated, filtered = detect_qrs(raw, fs)
            row = dict(subject_id=sid, **metrics)
            pair = pd.DataFrame(dict(beat_time_seconds=peaks[1:], rr_seconds=rr, accepted_nn_interval=valid))
            pair.to_csv(out / (sid + "_rr_intervals.csv"), index=False, float_format="%.12g")
            # First ten seconds of the detector output for reproducible review illustrations.
            trace_path = root / "data/physiology/derived_qc" / (sid + ".npz")
            trace_path.parent.mkdir(exist_ok=True)
            np.savez_compressed(trace_path, ecg=decimated[:2500], filtered=filtered[:2500],
                                peak_seconds=peaks[peaks < 10], fs=250)
            traces.append(sid)
        except (ValueError, KeyError) as exc:
            row = dict(subject_id=sid, automated_qc_pass=False, human_trace_reviewed=False, error=str(exc))
            # A failed re-run must not leave interval or trace exports from an
            # earlier detector beside the current QC ledger.
            retired = retire_failed_record_outputs(root, sid)
            if retired:
                ledger = root / "reviews/retired_ecg_derived_outputs.json"
                entries = json.loads(ledger.read_text()) if ledger.exists() else []
                entries += [dict(subject_id=sid, failure=str(exc), **r) for r in retired]
                ledger.write_text(json.dumps(entries, indent=2) + "\n")
        rows.append(row)
        if len(rows) % 25 == 0:
            print("ECG processed", len(rows), flush=True)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("No real ECG recordings downloaded")
    frame.to_csv(out / "ecg_qc_and_features.csv", index=False, float_format="%.12g")
    # No automatically estimated MRI HRV value is silently treated as a validated phenotype.
    return frame


if __name__ == "__main__":
    extract_all()

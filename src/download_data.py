#!/usr/bin/env python3
"""Fetch the real public LEMON and male CNS releases with a checksum ledger.

Only public, unauthenticated sources are used. Raw numerical values are preserved.
Run with Python 3.9 or newer. Use --mode tables or --mode fly for initial ingestion.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import threading
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GWDG = "https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/"
BEHAVIOR = GWDG + "Behavioural_Data_MPILMBB_LEMON/"
MRI = GWDG + "MRI_MPILMBB_LEMON/MRI_Preprocessed_Derivetives/"
PHYSIO = GWDG + "Continuous_Peripheral_Physiology_During_MRI_MPILMBB_LEMON/"
FLY_COMMIT = "a4df3b0d5345d2a34dac813f897d8427f6a6eb45"
FLY = "https://raw.githubusercontent.com/YijieYin/connectome_data_prep/" + FLY_COMMIT + "/data/maleCNS/"
LOCK = threading.Lock()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Downloader:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.data = self.root / "data"
        self.data.mkdir(parents=True, exist_ok=True)
        self.ledger = self.data / "source_manifest.json"
        self.records = json.loads(self.ledger.read_text()) if self.ledger.exists() else {}

    def record(self, path, url, source_hash, headers, normalization=None):
        rel = str(Path(path).relative_to(self.root))
        with LOCK:
            self.records[rel] = dict(
                url=url,
                source_sha256=source_hash,
                sha256=sha256(path),
                bytes=Path(path).stat().st_size,
                server_date=headers.get("Date"),
                last_modified=headers.get("Last-Modified"),
                etag=headers.get("ETag"),
                accessed_utc=datetime.now(timezone.utc).isoformat(),
                normalization=normalization or [],
            )
            tmp = self.ledger.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.records, indent=2, sort_keys=True) + "\n")
            tmp.replace(self.ledger)

    def fetch(self, url, relpath, normalize_text=False):
        path = self.root / relpath
        key = str(relpath)
        if path.exists() and key in self.records:
            if sha256(path) == self.records[key]["sha256"]:
                return path
            raise ValueError("Checksum mismatch in existing input " + key)
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "solo-connectome-reproducible-research/1.0"})
        tmp = path.with_name(path.name + ".part")
        original = hashlib.sha256()
        with urllib.request.urlopen(request, timeout=90) as response:
            headers = dict(response.headers.items())
            with tmp.open("wb") as f:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    original.update(block)
                    f.write(block)
        normalizations = []
        if normalize_text:
            text = tmp.read_bytes()
            cleaned = text.replace(b"\xe2\x80\x93", b"-").replace(b"\xe2\x80\x94", b"-")
            if cleaned != text:
                tmp.write_bytes(cleaned)
                normalizations.append("UTF-8 em and en dash punctuation replaced by ASCII hyphen; numerical values unchanged")
        tmp.replace(path)
        path.chmod(0o444)
        self.record(path, url, original.hexdigest(), headers, normalizations)
        print("downloaded", relpath, path.stat().st_size, flush=True)
        return path

    def listing(self, url):
        html = urllib.request.urlopen(url, timeout=40).read().decode("utf-8")
        return [x for x in re.findall(r'href="([^"]+)"', html) if x != "../" and not x.startswith(("/", "?"))]

    def tables(self):
        jobs = []
        for prefix in ["Cognitive_Test_Battery_LEMON/", "Medical_LEMON/", "Data_Availability_Tables/"]:
            queue = [prefix]
            while queue:
                rel = queue.pop(0)
                for entry in self.listing(BEHAVIOR + rel):
                    child = rel + entry
                    if entry.endswith("/"):
                        queue.append(child)
                    else:
                        local = "data/behavior/" + urllib.parse.unquote(child)
                        jobs.append((BEHAVIOR + child, local, True))
        for name in self.listing(BEHAVIOR):
            if not name.endswith("/"):
                jobs.append((BEHAVIOR + name, "data/behavior/" + urllib.parse.unquote(name), True))
        self.parallel(jobs)
        self.fetch(GWDG + "MRI_MPILMBB_LEMON/Participants_LEMON.csv", "data/neuroimaging/Participants_LEMON.csv", True)
        self.fetch(PHYSIO + "IMPORTANT_Readme_extra_CORRECTED_PPG_and_BPP_FILES.txt", "data/physiology/corrected_release_readme.txt", True)

    def fly(self):
        names = ["mcns_syncount_all_neuron.npz", "mcns_inprop_all_neuron.npz", "mcns_all_neuron_meta.csv"]
        self.parallel([(FLY + n, "data/track1_fly/" + n, n.endswith("csv")) for n in names], workers=3)

    def brain(self):
        url = "https://drive.usercontent.google.com/download?id=1Twk7LTqWbg9DX2a0Au_YW33q-YaNWSXD&export=download&confirm=t"
        path = self.fetch(url, "data/neuroimaging/schaefer100_timeseries_long.csv")
        with path.open() as f:
            first = f.readline()
        if "7Networks" not in first:
            raise ValueError("The public Drive response is not the Schaefer100 time series CSV")
        return path

    def parallel(self, jobs, workers=5):
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(lambda args: self.fetch(*args), jobs))
        return results

    def confounds(self, ids):
        jobs = []
        available = set(x.rstrip("/") for x in self.listing(MRI))
        for sid in ids:
            if sid not in available:
                continue
            name = sid + "_ses-01_task-rest_acq-AP_run-01_confounds.txt"
            jobs.append((MRI + sid + "/func/" + name, "data/neuroimaging/confounds/" + name, False))
        return self.parallel(jobs)

    def physiology(self, ids):
        jobs = []
        available = set(x.rstrip("/") for x in self.listing(PHYSIO + "MRI_PERPHYS_joined/"))
        for sid in ids:
            if sid not in available:
                continue
            prefix = "MRI_PERPHYS_joined/" + sid + "/ses-01/func/"
            try:
                entries = self.listing(PHYSIO + prefix)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    continue
                raise
            for name in entries:
                if name.endswith(("recording-ecg_physio.json", "recording-ecg_physio.tsv.gz")):
                    jobs.append((PHYSIO + prefix + name, "data/physiology/ecg/" + name, False))
        return self.parallel(jobs, workers=4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["tables", "fly", "brain", "confounds", "physiology"], required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--ids", type=Path, help="One BIDS subject ID per line")
    a = p.parse_args()
    d = Downloader(a.root)
    if a.mode in ["tables", "fly", "brain"]:
        getattr(d, a.mode)()
    else:
        if a.ids is None:
            p.error("--ids is required for this mode")
        ids = [x.strip() for x in a.ids.read_text().splitlines() if x.strip()]
        getattr(d, a.mode)(ids)


if __name__ == "__main__":
    main()

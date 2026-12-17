#!/usr/bin/env python3
"""Cross-check one public regional record against its actual preprocessed MRI.

The large source MRI is streamed into a temporary uncompressed file, then read
one volume at a time. This avoids repeated gzip seeks and large resident arrays.
"""
from pathlib import Path
import gzip
import json
import shutil
import tempfile
import nibabel as nib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / "data/neuroimaging/validation"
    source = folder / "sub-010003_MNI2mm.nii.gz"
    atlas_path = folder / "Schaefer2018_100Parcels_7Networks_2mm.nii.gz"
    atlas = nib.load(atlas_path)
    with tempfile.TemporaryDirectory(prefix="source_mri_", dir=folder) as work:
        nii_path = Path(work) / "source.nii"
        with gzip.open(source, "rb") as incoming, nii_path.open("wb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, length=8 * 1024 * 1024)
        image = nib.load(nii_path, mmap=True)
        if image.shape[-1] != 652:
            raise ValueError("Unexpected real source MRI time-point count")
        if atlas.shape != image.shape[:3] or not np.allclose(atlas.affine, image.affine):
            from nilearn.image import resample_img
            atlas = resample_img(atlas, target_affine=image.affine, target_shape=image.shape[:3],
                                 interpolation="nearest", force_resample=True, copy_header=True)
        labels = np.rint(np.asarray(atlas.dataobj)).astype(int).ravel(order="F")
        valid = np.flatnonzero(labels > 0)
        codes = labels[valid]
        if set(codes) != set(range(1, 101)):
            raise ValueError("The atlas is not the expected 100-parcel atlas")
        voxel_counts = np.bincount(codes, minlength=101)[1:]
        extracted = np.empty((652, 100))
        for frame in range(652):
            volume = np.asarray(image.dataobj[..., frame], dtype=float).ravel(order="F")
            extracted[frame] = np.bincount(codes, weights=volume[valid], minlength=101)[1:] / voxel_counts
        dimensions = list(image.shape)
    pieces = []
    for chunk in pd.read_csv(ROOT / "data/neuroimaging/schaefer100_timeseries_long.csv", chunksize=5000):
        part = chunk.loc[chunk.subject == "sub-010003"]
        if len(part):
            pieces.append(part)
        elif pieces:
            break
    regional = pd.concat(pieces, ignore_index=True)
    provided = regional.iloc[:, 1:].to_numpy(float)
    if provided.shape != extracted.shape:
        raise ValueError("Provided regional data do not align with source MRI")
    correlations = np.asarray([np.corrcoef(a, b)[0, 1] for a, b in zip(extracted.T, provided.T)])
    rows = pd.DataFrame(dict(parcel=regional.columns[1:], temporal_correlation=correlations,
                             source_mri_voxels=voxel_counts,
                             extracted_mean=extracted.mean(axis=0), provided_mean=provided.mean(axis=0),
                             extracted_sd=extracted.std(axis=0), provided_sd=provided.std(axis=0)))
    rows.to_csv(ROOT / "results/tables/source_mri_crosscheck.csv", index=False, float_format="%.17g")
    result = dict(subject_id="sub-010003", n_parcels=100, frames=652, source_dimensions=dimensions,
                  median_temporal_correlation=float(np.median(correlations)),
                  minimum_temporal_correlation=float(correlations.min()),
                  maximum_temporal_correlation=float(correlations.max()),
                  matching_parcels_above_r_0_95=int(np.count_nonzero(correlations > .95)),
                  crosscheck_scope="One record, not a validation of every participant or preprocessing assumption",
                  method="Mean of source-MRI voxels assigned to the Schaefer100 atlas, compared with supplied regional signals")
    (ROOT / "results/source_mri_validation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Source MRI cross-check", json.dumps(result), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

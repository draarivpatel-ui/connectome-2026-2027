#!/usr/bin/env python3
"""Run the real LEMON neurovascular analysis. No simulated participant values.

The distributed age variable contains five-year bins, not exact ages. Midpoints
are labeled accordingly, and categorical age-bin sensitivity models are included.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from statistical_utils import (SEED, N_PERMUTATIONS, N_BOOTSTRAPS, bh_fdr,
                               fit_test, descriptive_indirect_effect,
                               bootstrap_indices, block_indices, stable_seed)

ROOT = Path(__file__).resolve().parents[1]
NETWORKS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
FOCAL = ["Default", "Cont", "SalVentAttn", "SomMot"]
SEGREGATION = ["seg_global"] + ["seg_" + n for n in FOCAL]
BASE_COVARIATES = ["older", "age_midpoint_within_stratum", "male", "mean_fd_mm"]


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n")


def clean_numeric(frame, columns):
    for c in columns:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    return frame


def load_phenotypes(root, frozen=False):
    behavior = root / "data/behavior"
    meta = pd.read_csv(behavior / "META_File_IDs_Age_Gender_Education_Drug_Smoke_SKID_LEMON.csv")
    if meta.ID.duplicated().any():
        raise ValueError("Duplicate metadata IDs")
    sex_code = pd.to_numeric(meta["Gender_ 1=female_2=male"], errors="coerce")
    phenotype = pd.DataFrame(dict(subject_id=meta.ID, age_bin=meta.Age.astype(str),
                                  male=(sex_code - 1).where(sex_code.isin([1, 2]))))
    bounds = phenotype.age_bin.str.extract(r"^(\d+)\s*-\s*(\d+)$").astype(float)
    phenotype["age_midpoint"] = bounds.mean(axis=1)
    phenotype["older"] = (phenotype.age_midpoint >= 50).astype(float)
    phenotype.loc[phenotype.age_midpoint.isna(), "older"] = np.nan
    phenotype["age_midpoint_within_stratum"] = phenotype.age_midpoint - phenotype.groupby("older").age_midpoint.transform("mean")
    bp = pd.read_csv(behavior / "Medical_LEMON/Blood Pressure/Blood_Pressure_LEMON.csv")
    if bp.ID.duplicated().any():
        raise ValueError("Duplicate blood pressure IDs")
    phenotype = phenotype.merge(bp.rename(columns={"ID": "subject_id"}), on="subject_id", how="left", validate="one_to_one")
    sbp, dbp = phenotype.BP1_left_systole, phenotype.BP1_left_diastole
    valid = sbp.between(80, 250) & dbp.between(30, 160) & (sbp > dbp)
    phenotype["systolic"] = sbp.where(valid)
    phenotype["diastolic"] = dbp.where(valid)
    phenotype["pulse_pressure"] = phenotype.systolic - phenotype.diastolic
    phenotype["mean_arterial_pressure"] = (phenotype.systolic + 2 * phenotype.diastolic) / 3
    phenotype["resting_pulse"] = phenotype.pulse1_left.where(phenotype.pulse1_left.between(30, 200))
    sbp2, dbp2 = phenotype.BP2_left_systole, phenotype.BP2_left_diastole
    valid2 = sbp2.between(80, 250) & dbp2.between(30, 160) & (sbp2 > dbp2)
    pp2 = (sbp2 - dbp2).where(valid2)
    phenotype["pulse_pressure_two_occasions"] = pd.concat([phenotype.pulse_pressure, pp2], axis=1).mean(axis=1)
    battery = behavior / "Cognitive_Test_Battery_LEMON"
    for filename, columns in [
        ("TMT/TMT.csv", ["TMT_1", "TMT_5", "TMT_3", "TMT_7", "TMT_4", "TMT_8"]),
        ("CVLT /CVLT.csv", ["CVLT_6", "CVLT_13"]),
        ("RWT/RWT.csv", ["RWT_13", "RWT_20"]),
        ("TAP_Working_Memory/TAP-Working Memory.csv", ["TAP_WM_6", "TAP_WM_7", "TAP_WM_9"]),
    ]:
        frame = pd.read_csv(battery / filename, usecols=["ID"] + columns)
        phenotype = phenotype.merge(frame.rename(columns={"ID": "subject_id"}), on="subject_id", how="left", validate="one_to_one")
    clean_numeric(phenotype, ["TMT_1", "TMT_5", "TMT_3", "TMT_7", "CVLT_6", "CVLT_13", "RWT_13", "RWT_20", "TAP_WM_6", "TAP_WM_7", "TAP_WM_9"])
    phenotype["trail_a_seconds"] = phenotype.TMT_1.where(phenotype.TMT_1 > 0)
    phenotype["trail_b_seconds"] = phenotype.TMT_5.where(phenotype.TMT_5 > 0)
    phenotype["log_trail_a"] = np.log(phenotype.trail_a_seconds)
    phenotype["executive_score"] = -np.log(phenotype.trail_b_seconds)
    phenotype["trail_b_minus_a_seconds"] = phenotype.trail_b_seconds - phenotype.trail_a_seconds
    phenotype["verbal_learning_total"] = phenotype.CVLT_6
    phenotype["semantic_fluency"] = phenotype.RWT_20
    phenotype["working_memory_correct"] = phenotype.TAP_WM_6
    phenotype["trail_flagged"] = phenotype[["TMT_4", "TMT_8"]].notna().any(axis=1) | (phenotype.TMT_3.fillna(0) > 0) | (phenotype.TMT_7.fillna(0) > 0)
    ecg_path = root / ("data/frozen/ecg_qc_and_features.csv" if frozen else "results/tables/ecg_qc_and_features.csv")
    if ecg_path.exists():
        ecg = pd.read_csv(ecg_path)
        phenotype = phenotype.merge(ecg, on="subject_id", how="left", validate="one_to_one")
        accepted = phenotype.automated_qc_pass.eq(True)
        phenotype["rmssd_ms_qc"] = phenotype.rmssd_ms.where(accepted & phenotype.rmssd_ms.gt(0))
        phenotype["log_rmssd"] = np.log(phenotype.rmssd_ms_qc)
    else:
        phenotype["log_rmssd"] = np.nan
        phenotype["rmssd_ms_qc"] = np.nan
    return phenotype


def network_metrics(correlation, membership):
    n = len(membership)
    tri = np.triu_indices(n, k=1)
    z = np.arctanh(np.clip(correlation, -0.999999, 0.999999))
    positive_z = np.maximum(z, 0)
    same = membership[tri[0]] == membership[tri[1]]
    output = {}
    for prefix, matrix in [("", positive_z), ("signed_", z)]:
        within = float(matrix[tri][same].mean())
        between = float(matrix[tri][~same].mean())
        output[prefix + "within_global"] = within
        output[prefix + "between_global"] = between
        output[prefix + "seg_global"] = (within - between) / within if abs(within) > 1e-8 else np.nan
        for net in NETWORKS:
            present_i, present_j = membership[tri[0]] == net, membership[tri[1]] == net
            w = float(matrix[tri][present_i & present_j].mean())
            b = float(matrix[tri][present_i ^ present_j].mean())
            output[prefix + "within_" + net] = w
            output[prefix + "between_" + net] = b
            output[prefix + "seg_" + net] = (w - b) / w if abs(w) > 1e-8 else np.nan
    # Fixed 15 percent positive-edge density and inverse-correlation distances.
    strengths = correlation[tri]
    count = int(round(0.15 * len(strengths)))
    selected = np.argsort(-strengths, kind="stable")[:count]
    selected = selected[strengths[selected] > 0]
    lengths = np.zeros_like(correlation)
    lengths[tri[0][selected], tri[1][selected]] = 1 / strengths[selected]
    lengths += lengths.T
    distance = shortest_path(lengths, directed=False, unweighted=False)
    inverse = np.zeros_like(distance)
    valid = np.isfinite(distance) & (distance > 0)
    inverse[valid] = 1 / distance[valid]
    output["global_efficiency"] = float(inverse.sum() / (n * (n - 1)))
    output["graph_density"] = float(len(selected) / len(strengths))
    return output


def extract_connectomes(root):
    path = root / "data/neuroimaging/schaefer100_timeseries_long.csv"
    timeseries = pd.read_csv(path)
    sid_column = timeseries.columns[0]
    parcel_columns = [x for x in timeseries.columns if x.startswith("7Networks_")]
    if len(parcel_columns) != 100:
        raise ValueError("Expected exactly 100 labeled Schaefer parcels")
    membership = np.asarray([x.split("_")[2] for x in parcel_columns])
    if set(membership) != set(NETWORKS):
        raise ValueError("Unrecognized Schaefer network labels")
    rows, matrices, ids = [], [], []
    for sid, frame in timeseries.groupby(sid_column, sort=True):
        row = dict(subject_id=sid, original_frames=len(frame), connectivity_qc_pass=False)
        confound_file = root / "data/neuroimaging/confounds" / (sid + "_ses-01_task-rest_acq-AP_run-01_confounds.txt")
        if not confound_file.exists():
            row["qc_reason"] = "No matching session-01 motion confounds"
            rows.append(row)
            continue
        confounds = np.loadtxt(confound_file, ndmin=2)
        if len(frame) != 652 or confounds.shape[0] != len(frame) or confounds.shape[1] < 21:
            row["qc_reason"] = "Unexpected time point count or confound layout"
            rows.append(row)
            continue
        # The original LEMON pipeline concatenates six aCompCor components,
        # six FSL realignment parameters, their derivatives, and nuisance terms.
        motion = confounds[:, 6:12]
        delta = np.diff(motion, axis=0, prepend=motion[:1])
        if not np.allclose(delta[1:], confounds[1:, 12:18], atol=2e-9):
            raise ValueError("Motion derivative layout does not match the original preprocessing code")
        fd = np.abs(delta[:, :3]).sum(axis=1) * 50 + np.abs(delta[:, 3:]).sum(axis=1)
        high = fd > 0.5
        censored = np.convolve(high.astype(int), np.ones(3, int), mode="same") > 0
        keep = ~censored
        row.update(mean_fd_mm=float(fd[1:].mean()), max_fd_mm=float(fd.max()),
                   censored_fraction=float(censored.mean()), retained_frames=int(keep.sum()))
        values = frame[parcel_columns].to_numpy(float)
        if not np.all(np.isfinite(values)) or np.any(values[keep].std(axis=0) < 1e-10):
            row["qc_reason"] = "Non-finite or constant parcel time series"
        elif row["mean_fd_mm"] > 0.5 or keep.sum() < 300:
            row["qc_reason"] = "Mean FD above 0.5 mm or fewer than 300 retained frames"
        else:
            correlation = np.corrcoef(values[keep], rowvar=False)
            np.fill_diagonal(correlation, 1)
            row.update(network_metrics(correlation, membership))
            row.update(connectivity_qc_pass=True, qc_reason="pass")
            matrices.append(correlation)
            ids.append(sid)
        rows.append(row)
    output = pd.DataFrame(rows)
    archive = root / "data/neuroimaging/fc_summary.npz"
    np.savez_compressed(archive, correlations=np.asarray(matrices), subject_ids=np.asarray(ids),
                        parcel_labels=np.asarray(parcel_columns), network_labels=membership)
    return output


def model_test(frame, exposure, outcome, covariates, test_id, permute_by_stratum=True):
    needed = list(dict.fromkeys([exposure, outcome] + covariates + ["older", "male"]))
    sample = frame.dropna(subset=needed).copy()
    if len(sample) < len(covariates) + 12:
        return None, None, None, dict(test_id=test_id, reason="Insufficient complete cases", n=len(sample))
    blocks = sample.older.astype(int).astype(str) + "_" + sample.male.astype(int).astype(str)
    perm = blocks if permute_by_stratum else sample.male.astype(int).astype(str)
    bootstrap_blocks = blocks
    if any(name.startswith("age_bin_") for name in covariates):
        bootstrap_blocks = sample.age_bin.astype(str) + "_" + sample.male.astype(int).astype(str)
    try:
        result, null, boot = fit_test(sample[exposure], sample[outcome], sample[covariates], perm, bootstrap_blocks, test_id)
    except ValueError as exc:
        return None, None, None, dict(test_id=test_id, reason=str(exc), n=len(sample))
    result.update(exposure=exposure, outcome=outcome, covariates=covariates,
                  age_measure="public five-year age-bin midpoint with categorical sensitivity",
                  hrv_provisional=(exposure == "log_rmssd"))
    result["bootstrap_block_definition"] = "age bin and source-coded sex" if any(name.startswith("age_bin_") for name in covariates) else "age stratum and source-coded sex"
    membership = pd.DataFrame(dict(test_id=test_id, subject_id=sample.subject_id))
    return result, null, boot, membership


def predictive_benchmark(frame):
    sample = frame.dropna(subset=["executive_score", "age_midpoint", "older", "male", "mean_fd_mm"] + SEGREGATION).copy()
    sample = sample.sort_values("subject_id").reset_index(drop=True)
    strata = sample.older.astype(int).astype(str) + "_" + sample.male.astype(int).astype(str)
    if strata.value_counts().min() < 10:
        strata = sample.older.astype(int).astype(str)
    if strata.value_counts().min() < 10:
        raise ValueError("Insufficient strata for ten-fold cross validation")
    folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED).split(sample, strata))
    demo = ["older", "age_midpoint", "male"]
    motion = demo + ["mean_fd_mm"]
    vascular = motion + ["pulse_pressure", "mean_arterial_pressure", "resting_pulse", "log_rmssd"]
    features = dict(demographics_only=demo, demographics_motion=motion,
                    demographics_motion_vascular=vascular,
                    demographics_motion_vascular_brain=vascular + SEGREGATION + ["global_efficiency"])
    y = sample.executive_score.to_numpy()
    rows, fold_rows, smoothers, predictions = [], [], {}, {}
    for model_name, columns in features.items():
        x = sample[columns].to_numpy(float)
        prediction = np.empty(len(y))
        smoother = np.zeros((len(y), len(y)))
        for fold, (train, test) in enumerate(folds, start=1):
            # All imputation and scaling are fit within the outer training fold.
            model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                  StandardScaler(), Ridge(alpha=10.0))
            model.fit(x[train], y[train])
            prediction[test] = model.predict(x[test])
            xt = model[:-1].transform(x[train])
            xv = model[:-1].transform(x[test])
            mean_x = xt.mean(axis=0)
            xt, xv = xt - mean_x, xv - mean_x
            hat = xv @ np.linalg.solve(xt.T @ xt + 10 * np.eye(xt.shape[1]), xt.T)
            hat += 1 / len(train)
            smoother[np.ix_(test, train)] = hat
            fold_rows.append(dict(model=model_name, fold=fold, n_train=len(train), n_test=len(test),
                                  rmse_log_seconds=float(np.sqrt(mean_squared_error(y[test], prediction[test]))),
                                  mae_log_seconds=float(mean_absolute_error(y[test], prediction[test])),
                                  r2=float(r2_score(y[test], prediction[test]))))
        if not np.allclose(smoother @ y, prediction, atol=1e-8):
            raise AssertionError("Null-test smoother does not reproduce the actual fold predictions")
        predictions[model_name], smoothers[model_name] = prediction, smoother
        rows.append(dict(model=model_name, features=columns, n=len(y), folds=10, ridge_alpha=10.0,
                         rmse_log_seconds=float(np.sqrt(mean_squared_error(y, prediction))),
                         mae_log_seconds=float(mean_absolute_error(y, prediction)),
                         r2_oof=float(r2_score(y, prediction)),
                         rmse_seconds=float(np.sqrt(mean_squared_error(np.exp(-y), np.exp(-prediction)))),
                         mae_seconds=float(mean_absolute_error(np.exp(-y), np.exp(-prediction)))))
    full, baseline = "demographics_motion_vascular_brain", "demographics_only"
    rmse = lambda actual, pred: np.sqrt(np.mean((actual - pred)**2, axis=-1))
    improvement = float(rmse(y, predictions[baseline]) - rmse(y, predictions[full]))
    boot_rng = np.random.default_rng(stable_seed("prediction bootstrap"))
    indices = bootstrap_indices(boot_rng, strata, N_BOOTSTRAPS)
    boot_differences = rmse(y[indices], predictions[baseline][indices]) - rmse(y[indices], predictions[full][indices])
    vascular_increment = rmse(y[indices], predictions["demographics_motion_vascular"][indices]) - rmse(y[indices], predictions[full][indices])
    # Within-bin, within-sex label permutations preserve observed demographic bins.
    labels = sample.age_bin.astype(str) + "_" + sample.male.astype(int).astype(str)
    null_rng = np.random.default_rng(stable_seed("prediction demographic blocked null"))
    null_differences = np.empty(N_PERMUTATIONS)
    groups = block_indices(labels)
    for start in range(0, N_PERMUTATIONS, 250):
        count = min(250, N_PERMUTATIONS - start)
        permuted = np.broadcast_to(y, (count, len(y))).copy()
        for g in groups:
            permuted[:, g] = y[g][np.argsort(null_rng.random((count, len(g))), axis=1)]
        baseline_null = permuted @ smoothers[baseline].T
        full_null = permuted @ smoothers[full].T
        null_differences[start:start + count] = rmse(permuted, baseline_null) - rmse(permuted, full_null)
    p_null = (1 + np.count_nonzero(null_differences >= improvement)) / (N_PERMUTATIONS + 1)
    summary = dict(models=rows, target="negative natural logarithm of Trail Making B seconds",
                   seed=SEED, stratification="age stratum and sex where every stratum has ten cases",
                   improvement_vs_demographics_rmse_log_seconds=improvement,
                   improvement_ci95=list(map(float, np.quantile(boot_differences, [0.025, 0.975]))),
                   brain_increment_vs_vascular_rmse_log_seconds=float(rmse(y, predictions["demographics_motion_vascular"]) - rmse(y, predictions[full])),
                   brain_increment_ci95=list(map(float, np.quantile(vascular_increment, [0.025, 0.975]))),
                   p_demographic_blocked_permutation=float(p_null), n_permutations=N_PERMUTATIONS,
                   null_hypothesis="No predictive information beyond public age bins and sex in the combined added feature block",
                   uncertainty_limit="Subject bootstrap conditional on the fitted outer folds; not external validation",
                   model_selection="Fixed ridge alpha 10.0, fixed features, no outcome-driven selection")
    prediction_frame = pd.DataFrame(dict(subject_id=sample.subject_id, age_bin=sample.age_bin,
                                         observed_executive_score=y, observed_trail_b_seconds=np.exp(-y)))
    for name, values in predictions.items():
        prediction_frame[name] = values
    prediction_frame["fold"] = 0
    for fold, (_, test) in enumerate(folds, start=1):
        prediction_frame.loc[test, "fold"] = fold
    return summary, prediction_frame, pd.DataFrame(fold_rows), null_differences, boot_differences


def descriptive_age_context(frame):
    """Describe observed age strata without adding post hoc hypothesis tests."""
    variables = ["systolic", "diastolic", "pulse_pressure", "mean_arterial_pressure",
                 "trail_b_seconds", "executive_score"] + SEGREGATION + ["within_global", "between_global", "mean_fd_mm"]
    rows = []
    for variable in variables:
        complete = frame.dropna(subset=[variable, "older"])
        younger = complete.loc[complete.older == 0, variable].to_numpy(float)
        older = complete.loc[complete.older == 1, variable].to_numpy(float)
        y = complete[variable].to_numpy(float)
        design = np.column_stack([np.ones(len(y)), complete.older.to_numpy(float)])
        coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = y - design @ coefficients
        r2 = 1 - float(residual @ residual) / float(np.sum((y - y.mean())**2))
        pooled_sd = np.sqrt(((len(younger) - 1) * younger.var(ddof=1) +
                             (len(older) - 1) * older.var(ddof=1)) / (len(y) - 2))
        difference = float(older.mean() - younger.mean())
        rows.append(dict(variable=variable, n_younger=len(younger), n_older=len(older),
                         younger_mean=float(younger.mean()), older_mean=float(older.mean()),
                         younger_sd=float(younger.std(ddof=1)), older_sd=float(older.std(ddof=1)),
                         older_minus_younger=difference, descriptive_cohen_d=difference / float(pooled_sd),
                         age_stratum_in_sample_r2=r2,
                         interpretation="Descriptive cohort contrast; no new hypothesis test or causal aging claim"))
    return rows


def run(root=ROOT, frozen=False):
    root = Path(root)
    tables = root / "results/tables"
    tables.mkdir(parents=True, exist_ok=True)
    phenotypes = load_phenotypes(root, frozen=frozen)
    if frozen:
        connectomes = pd.read_csv(root / "data/frozen/human_connectivity_metrics.csv", float_precision="round_trip")
    else:
        connectomes = extract_connectomes(root)
    all_subjects = connectomes.merge(phenotypes, on="subject_id", how="left", validate="one_to_one")
    all_subjects.to_csv(tables / "subject_metrics_all.csv", index=False, float_format="%.17g")
    sample = all_subjects.loc[all_subjects.connectivity_qc_pass].copy()
    sample = sample.dropna(subset=["older", "age_midpoint_within_stratum", "male"])
    print("Human connectivity QC sample", len(sample), flush=True)
    tests, nulls, boots, memberships, skipped = [], {}, {}, [], []

    def add(data, exposure, outcome, covariates, tag="main", permute_by_stratum=True):
        test_id = tag + "__" + exposure + "__" + outcome
        result, null, boot, membership = model_test(data, exposure, outcome, covariates, test_id, permute_by_stratum)
        if result is None:
            skipped.append(membership)
            return
        tests.append(result)
        nulls[test_id], boots[test_id] = null, boot
        memberships.append(membership)
        if len(tests) % 10 == 0:
            print("Human resampling models", len(tests), flush=True)

    for exposure in ["pulse_pressure", "systolic", "diastolic", "resting_pulse", "log_rmssd"]:
        for outcome in SEGREGATION:
            add(sample, exposure, outcome, BASE_COVARIATES)
    for exposure in ["pulse_pressure", "log_rmssd"]:
        for measure in ["within", "between"]:
            for net in ["global"] + FOCAL:
                add(sample, exposure, measure + "_" + net, BASE_COVARIATES, "connectivity_components")
    for outcome in SEGREGATION:
        add(sample, "older", outcome, ["age_midpoint_within_stratum", "male", "mean_fd_mm"], "age_stratum", False)
        add(sample, "age_midpoint_within_stratum", outcome, ["older", "male", "mean_fd_mm"], "within_stratum_age_bins")
    for outcome in ["executive_score", "verbal_learning_total", "semantic_fluency", "working_memory_correct"]:
        covariates = BASE_COVARIATES + (["log_trail_a"] if outcome == "executive_score" else [])
        for exposure in SEGREGATION:
            add(sample, exposure, outcome, covariates, "brain_cognition")
    for exposure in ["pulse_pressure", "systolic", "diastolic", "resting_pulse", "log_rmssd"]:
        add(sample, exposure, "executive_score", BASE_COVARIATES + ["log_trail_a"], "vascular_cognition")
    older = sample.loc[sample.older == 1].copy()
    older["pulse_pressure_control_interaction"] = (older.pulse_pressure - older.pulse_pressure.mean()) * (older.seg_Cont - older.seg_Cont.mean())
    add(older, "pulse_pressure_control_interaction", "executive_score",
        ["age_midpoint_within_stratum", "male", "mean_fd_mm", "log_trail_a", "pulse_pressure", "seg_Cont"], "A2_older_interaction")
    for outcome in SEGREGATION:
        add(sample, "pulse_pressure", "signed_" + outcome, BASE_COVARIATES, "signed_sensitivity")
        add(sample, "pulse_pressure_two_occasions", outcome, BASE_COVARIATES, "two_occasion_sensitivity")
        add(sample.loc[sample.mean_fd_mm < 0.2], "pulse_pressure", outcome, BASE_COVARIATES, "low_motion_sensitivity")
    age_dummies = pd.get_dummies(sample.age_bin, prefix="age_bin", drop_first=True, dtype=float)
    categorical = pd.concat([sample, age_dummies], axis=1)
    for outcome in SEGREGATION:
        add(categorical, "pulse_pressure", outcome, ["male", "mean_fd_mm"] + list(age_dummies.columns), "categorical_age_sensitivity")
    add(sample.loc[sample.trail_flagged.eq(False)], "seg_global", "executive_score", BASE_COVARIATES + ["log_trail_a"], "unflagged_trail_sensitivity")
    # Efficiency is an additional, explicitly exploratory network endpoint.
    add(sample, "pulse_pressure", "global_efficiency", BASE_COVARIATES, "efficiency")
    add(sample, "log_rmssd", "global_efficiency", BASE_COVARIATES, "efficiency")
    indirect = {}
    for exposure in ["pulse_pressure", "log_rmssd"]:
        columns = [exposure, "seg_global", "executive_score"] + BASE_COVARIATES + ["log_trail_a"]
        complete = sample.dropna(subset=columns)
        if len(complete) < 30:
            indirect[exposure] = dict(status="not estimable", n=len(complete))
            continue
        blocks = complete.older.astype(int).astype(str) + "_" + complete.male.astype(int).astype(str)
        result, boot = descriptive_indirect_effect(complete[exposure], complete.seg_global, complete.executive_score,
                                                   complete[BASE_COVARIATES + ["log_trail_a"]], blocks, exposure + " indirect")
        indirect[exposure] = result
        boots["descriptive_indirect_" + exposure] = boot
    benchmark, predictions, folds, cv_null, cv_boot = predictive_benchmark(sample)
    nulls["prediction_added_features"] = cv_null
    boots["prediction_added_features"] = cv_boot
    pvalues = [x["p_permutation"] for x in tests] + [benchmark["p_demographic_blocked_permutation"]]
    corrected = bh_fdr(pvalues)
    for test, q in zip(tests, corrected[:-1]):
        test["q_bh"] = float(q)
        test["passes_q_lt_0_05"] = bool(q < 0.05)
    benchmark["q_bh_added_features"] = float(corrected[-1])
    flattened = []
    for t in tests:
        flattened.append({**t, "ci95_lower": t["ci95_standardized"][0], "ci95_upper": t["ci95_standardized"][1],
                          "covariates": ";".join(t["covariates"]),
                          "ci95_standardized": json.dumps(t["ci95_standardized"]),
                          "ci95_raw": json.dumps(t["ci95_raw"]),
                          "permutation_block_sizes": json.dumps(t["permutation_block_sizes"])})
    pd.DataFrame(flattened).to_csv(tables / "adjusted_associations.csv", index=False, float_format="%.17g")
    pd.DataFrame(nulls).to_csv(tables / "permutation_nulls_5000.csv", index=False, float_format="%.17g")
    pd.DataFrame(boots).to_csv(tables / "bootstrap_draws_5000.csv", index=False, float_format="%.17g")
    pd.concat(memberships, ignore_index=True).to_csv(tables / "model_complete_case_membership.csv", index=False)
    pd.DataFrame(skipped, columns=["test_id", "reason", "n"]).to_csv(tables / "not_estimable_tests.csv", index=False)
    predictions.to_csv(tables / "cross_validated_predictions.csv", index=False, float_format="%.17g")
    folds.to_csv(tables / "cross_validation_fold_metrics.csv", index=False, float_format="%.17g")
    pd.DataFrame(benchmark["models"]).to_csv(tables / "predictive_benchmarks.csv", index=False, float_format="%.17g")
    stats_rows = []
    describe = ["pulse_pressure", "systolic", "diastolic", "resting_pulse", "rmssd_ms_qc", "mean_fd_mm", "retained_frames", "trail_b_seconds"] + SEGREGATION
    for older_value, group in sample.groupby("older"):
        for column in describe:
            values = group[column].dropna()
            stats_rows.append(dict(age_stratum="older" if older_value else "younger", variable=column, n=len(values),
                                   mean=float(values.mean()) if len(values) else np.nan,
                                   sd=float(values.std()) if len(values) > 1 else np.nan,
                                   median=float(values.median()) if len(values) else np.nan,
                                   min=float(values.min()) if len(values) else np.nan,
                                   max=float(values.max()) if len(values) else np.nan))
    pd.DataFrame(stats_rows).to_csv(tables / "cohort_descriptives.csv", index=False, float_format="%.17g")
    age_context = descriptive_age_context(sample)
    pd.DataFrame(age_context).to_csv(tables / "descriptive_age_context.csv", index=False, float_format="%.17g")
    metrics = dict(
        status="computed from real public LEMON recordings; exploratory research draft",
        seed=SEED, n_permutations=N_PERMUTATIONS, n_bootstraps=N_BOOTSTRAPS,
        sample=dict(timeseries_subjects=len(connectomes), connectivity_qc_pass=int(connectomes.connectivity_qc_pass.sum()),
                    model_eligible=len(sample), younger=int((sample.older == 0).sum()), older=int((sample.older == 1).sum()),
                    women=int((sample.male == 0).sum()), men=int((sample.male == 1).sum()),
                    bp1_left_available=int(sample.pulse_pressure.notna().sum()),
                    provisional_hrv_available=int(sample.log_rmssd.notna().sum()),
                    trail_b_available=int(sample.executive_score.notna().sum())),
        methods=dict(age="Five-year public age bins; midpoint is an approximation, not exact age",
                     blood_pressure="Left-arm seated BP before MRI; pulse pressure equals systolic minus diastolic",
                     head_motion="Power-style FD from FSL rotations at radius 50 mm and translations; mean FD excludes first frame",
                     censoring="FD above 0.5 mm plus one neighbor on each side; retain at least 300 frames; mean FD at most 0.5 mm",
                     connectivity="Pearson correlation of retained regional time series; Fisher transformation; negative Fisher z set to zero in primary segregation",
                     segregation="(mean within-network Fisher z minus mean between-network Fisher z) divided by mean within-network Fisher z",
                     networks="All seven Yeo networks define between-network edges; four focal networks plus global endpoint",
                     inference="OLS with HC3 descriptive standard errors; blocked Freedman-Lane studentized residual permutations; stratified percentile bootstrap",
                     multiple_testing="One Benjamini-Hochberg family across every executed association, sensitivity model, and added-feature prediction null test",
                     hrv="Automated dual-detector ECG estimates with conservative QC; provisional sensitivity analysis; no independent trace validation"),
        fdr_family_size=len(pvalues), associations=tests, skipped_tests=skipped,
        descriptive_indirect_effects=indirect, predictive_benchmark=benchmark,
        descriptive_age_context=age_context,
        limitations=["Cross-sectional healthy volunteers; no causal mediation, clinical diagnosis, or treatment claims",
                     "Public ages are interval coded and the cohort has a large age gap",
                     "MRI BOLD combines neural and vascular contributions",
                     "Automated in-scanner ECG HRV requires independent trace validation",
                     "Within-dataset cross validation is not external or prospective validation",
                     "Human ownership and current contest compliance remain required before submission"],
    )
    write_json(root / "results/spine_a_metrics.json", metrics)
    print("Human pipeline complete", json.dumps(metrics["sample"]), "FDR family", len(pvalues), flush=True)
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--frozen", action="store_true", help="Recompute inference from the supplied real derived connectivity observations")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.root, frozen=args.frozen)


if __name__ == "__main__":
    main()

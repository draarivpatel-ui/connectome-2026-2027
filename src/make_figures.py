#!/usr/bin/env python3
"""Five vector human figures with exact results from the executed pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from figure_style import configure, export, COLORS, NETWORK_COLORS
from statistical_utils import SEED, N_BOOTSTRAPS, bootstrap_indices, stable_seed
from human_analysis import NETWORKS, FOCAL, SEGREGATION, BASE_COVARIATES

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"global": "Global", "Default": "Default mode", "Cont": "Control",
          "SalVentAttn": "Salience / ventral attention", "SomMot": "Somatomotor",
          "Vis": "Visual", "DorsAttn": "Dorsal attention", "Limbic": "Limbic"}
SHORT_LABELS = ["Visual", "Motor", "Dorsal\nattn", "Salience", "Limbic", "Control", "Default"]


def find_test(metrics, exposure, outcome, tag="main"):
    ident = tag + "__" + exposure + "__" + outcome
    return next((x for x in metrics["associations"] if x["test_id"] == ident), None)


def residualize(frame, exposure, outcome, covariates):
    complete = frame.dropna(subset=[exposure, outcome] + covariates)
    c = np.column_stack([np.ones(len(complete)), complete[covariates].to_numpy(float)])
    xv, yv = complete[exposure].to_numpy(float), complete[outcome].to_numpy(float)
    xs, ys = (xv - xv.mean()) / xv.std(), (yv - yv.mean()) / yv.std()
    return complete, xs - c @ np.linalg.lstsq(c, xs, rcond=None)[0], ys - c @ np.linalg.lstsq(c, ys, rcond=None)[0]


def cohort_figure(root, metrics, frame):
    fig = plt.figure(figsize=(12.2, 7.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[5.2, 2.1])
    ax, bx = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("A  Reproducible analysis and sample flow", loc="left", pad=12)
    flow = [
        (0.2, 4.6, "Real public LEMON release\n" + str(metrics["sample"]["timeseries_subjects"]) + " people, 100 parcels, 652 frames"),
        (5.25, 4.6, "Motion and demographic checks\n" + str(metrics["sample"]["connectivity_qc_pass"]) + " pass MRI QC; " + str(metrics["sample"]["model_eligible"]) + " are eligible"),
        (0.2, 2.5, "Within and between connectivity\nFour focal networks and\nglobal segregation"),
        (5.25, 2.5, "Covariate-controlled models\n5,000 null draws and 5,000 bootstraps"),
        (0.2, 0.4, "One correction across all tests\n" + str(metrics["fdr_family_size"]) + " tests in the BH family"),
        (5.25, 0.4, "Prediction on unseen outer folds\n10 folds and demographics-only baseline"),
    ]
    for x, y, text in flow:
        ax.add_patch(FancyBboxPatch((x, y), 4.55, 1.35, boxstyle="round,pad=0.12,rounding_size=0.12",
                                   facecolor="#EDF4F6", edgecolor="#C6D9E0"))
        ax.text(x + 2.28, y + 0.68, text, ha="center", va="center", fontsize=10, linespacing=1.6)
    for start, end in [((4.87, 5.3), (5.1, 5.3)), ((7.55, 4.45), (7.55, 3.98)),
                       ((5.1, 3.18), (4.87, 3.18)), ((2.48, 2.32), (2.48, 1.9)),
                       ((4.87, 1.08), (5.1, 1.08))]:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color=COLORS["muted"], lw=1.4))
    distribution = frame.groupby(["age_bin", "older"]).size().reset_index(name="n").sort_values("age_bin")
    distribution.to_csv(root / "results/tables/age_bin_counts.csv", index=False)
    metrics["age_bin_counts"] = distribution.to_dict("records")
    positions = np.arange(len(distribution))
    bx.bar(positions, distribution.n, color=[COLORS["older"] if x else COLORS["younger"] for x in distribution.older], width=0.75)
    for x, n in zip(positions, distribution.n):
        bx.text(x, n + 0.8, str(n), ha="center", fontsize=10)
    bx.set_xticks(positions, distribution.age_bin, rotation=40, ha="right")
    bx.set_ylim(0, distribution.n.max() * 1.16)
    bx.set_xlabel("Public age bins in years")
    bx.set_ylabel("People eligible for demographic models")
    bx.set_title("B  The cohort contains an age gap", loc="left", pad=12)
    bx.text(0.02, 0.96, "Age midpoints are approximate", transform=bx.transAxes, va="top", fontsize=10)
    cx = fig.add_subplot(grid[1, :])
    cx.axis("off")
    cx.set_title("C  Descriptive age contrasts explain why demographic controls matter", loc="left", pad=10)
    context = {row["variable"]: row for row in metrics["descriptive_age_context"]}
    cells = []
    for variable, label, decimals in [("systolic", "Systolic BP (mmHg)", 1),
                                     ("pulse_pressure", "Pulse pressure (mmHg)", 1),
                                     ("trail_b_seconds", "Trail Making B (seconds)", 1),
                                     ("seg_global", "Global segregation", 3)]:
        row = context[variable]
        cells.append([label, format(row["younger_mean"], "." + str(decimals) + "f") + " (n=" + str(row["n_younger"]) + ")",
                      format(row["older_mean"], "." + str(decimals) + "f") + " (n=" + str(row["n_older"]) + ")",
                      format(100 * row["age_stratum_in_sample_r2"], ".1f") + "%"])
    table = cx.table(cellText=cells, colLabels=["Measurement", "Younger mean", "Older mean", "Age-stratum R-squared"],
                     cellLoc="left", colLoc="left", colWidths=[0.31, 0.24, 0.24, 0.21], bbox=[0.01, 0.21, 0.98, 0.78])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#D4E1E6")
        cell.set_facecolor("#EDF4F6" if row == 0 else "white")
        cell.set_text_props(color=COLORS["ink"], weight="bold" if row == 0 else "normal")
    cx.text(0.01, 0.05, "Descriptive, unadjusted cohort summaries. R-squared is an in-sample variance summary, not a causal effect or prediction score.",
            transform=cx.transAxes, fontsize=9.5, color=COLORS["ink"])
    export(fig, root / "figures/fig1_cohort_and_pipeline")


def connectivity_figure(root, metrics, frame):
    archive = np.load(root / "data/neuroimaging/fc_summary.npz")
    membership, ids, correlations = archive["network_labels"], archive["subject_ids"], archive["correlations"]
    by_id = frame.set_index("subject_id")
    heatmaps, heat_rows = [], []
    for group in [0, 1]:
        keep = np.asarray([sid in by_id.index and by_id.loc[sid, "older"] == group for sid in ids])
        z = np.arctanh(np.clip(correlations[keep], -0.999999, 0.999999))
        z_mean = z.mean(axis=0)
        heat = np.empty((7, 7))
        for i, first in enumerate(NETWORKS):
            for j, second in enumerate(NETWORKS):
                block = z_mean[np.ix_(membership == first, membership == second)]
                if i == j:
                    block = block[np.triu_indices(len(block), 1)]
                heat[i, j] = block.mean()
                heat_rows.append(dict(age_stratum="older" if group else "younger", source_network=first,
                                      target_network=second, mean_signed_fisher_z=float(heat[i, j])))
        heatmaps.append(heat)
    pd.DataFrame(heat_rows).to_csv(root / "results/tables/network_fc_group_means.csv", index=False, float_format="%.17g")
    metrics["network_connectivity_group_means"] = heat_rows
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.9), layout="constrained")
    low, high = min(h.min() for h in heatmaps), max(h.max() for h in heatmaps)
    for ax, heat, title, n in zip(axes, heatmaps, ["A  Younger adults", "B  Older adults"], [metrics["sample"]["younger"], metrics["sample"]["older"]]):
        mesh = ax.pcolormesh(heat, cmap="RdBu_r", vmin=low, vmax=high, edgecolors="white", linewidth=0.8)
        ax.invert_yaxis()
        ax.set_xticks(np.arange(7) + 0.5, SHORT_LABELS, rotation=0, ha="center")
        ax.set_yticks(np.arange(7) + 0.5, ["Visual", "Somatomotor", "Dorsal attention", "Salience", "Limbic", "Control", "Default"])
        ax.set_aspect("equal")
        ax.set_title(title + " (n=" + str(n) + ")", loc="left", pad=15)
        ax.set_xlabel("Target network")
        ax.set_ylabel("Source network")
        for i in range(7):
            for j in range(7):
                ax.text(j + 0.5, i + 0.5, format(heat[i, j], ".2f"), ha="center", va="center", fontsize=8.5,
                        color="white" if abs(heat[i, j] - (low + high) / 2) > (high - low) * 0.33 else COLORS["ink"])
    fig.colorbar(mesh, ax=axes, shrink=0.8, pad=0.035, label="Mean signed Fisher z correlation")
    export(fig, root / "figures/fig2_network_connectivity")


def forest_figure(root, metrics):
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9), layout="constrained")
    for ax, exposure, title in zip(axes, ["pulse_pressure", "log_rmssd"],
                                    ["A  Pulse pressure and segregation", "B  Provisional ECG HRV and segregation"]):
        test_rows = [find_test(metrics, exposure, outcome) for outcome in SEGREGATION]
        if all(x is None for x in test_rows):
            ax.text(0.5, 0.5, "No eligible ECG sample\nfor the declared adjusted model", transform=ax.transAxes, ha="center", va="center")
            ax.axis("off")
            continue
        for i, test in enumerate(test_rows):
            if test is None:
                continue
            low, high = test["ci95_standardized"]
            beta = test["beta_standardized"]
            color = NETWORK_COLORS.get(test["outcome"].replace("seg_", ""), COLORS["ink"])
            ax.plot([low, high], [i, i], color=color, lw=2)
            ax.scatter([beta], [i], color=color, s=55, zorder=3)
            ax.text(0.99, i, "q=" + format(test["q_bh"], ".3f") + "; n=" + str(test["n"]),
                    transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9.5,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.95))
        lows = [x["ci95_standardized"][0] for x in test_rows if x]
        highs = [x["ci95_standardized"][1] for x in test_rows if x]
        left, right = min(lows + [0]), max(highs + [0])
        span = max(right - left, 0.25)
        ax.set_xlim(left - span * 0.15, right + span * 0.70)
        ax.axvline(0, color=COLORS["muted"], lw=1, ls="--")
        ax.set_ylim(4.65, -0.65)
        ax.set_yticks(np.arange(5), [LABELS[x.replace("seg_", "")] for x in SEGREGATION])
        ax.set_xlabel("Adjusted standardized slope and bootstrap 95% CI")
        ax.set_title(title, loc="left", pad=13)
        ax.grid(axis="x", color=COLORS["grid"], linewidth=0.6)
    export(fig, root / "figures/fig3_vascular_effects")


def association_figure(root, metrics, frame):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), layout="constrained")
    specs = [("pulse_pressure", "seg_global", BASE_COVARIATES, "main",
              "A  Vascular association after covariate control", "Residualized pulse pressure", "Residualized global segregation"),
             ("seg_global", "executive_score", BASE_COVARIATES + ["log_trail_a"], "brain_cognition",
              "B  Executive task after covariate control", "Residualized global segregation", "Residualized executive score")]
    residual_rows = []
    for ax, (exposure, outcome, covariates, tag, title, xlabel, ylabel) in zip(axes, specs):
        complete, x, y = residualize(frame, exposure, outcome, covariates)
        test = find_test(metrics, exposure, outcome, tag)
        residual_rows.append(pd.DataFrame(dict(test_id=test["test_id"], subject_id=complete.subject_id,
                                               residualized_exposure=x, residualized_outcome=y)))
        for group, name in [(0, "Younger"), (1, "Older")]:
            mask = complete.older.to_numpy() == group
            ax.scatter(x[mask], y[mask], s=20, alpha=0.65, color=COLORS["older"] if group else COLORS["younger"],
                       edgecolors="none", label=name)
        values = np.linspace(x.min(), x.max(), 100)
        ax.plot(values, values * test["beta_standardized"], color=COLORS["ink"], lw=2)
        ax.set_title(title, loc="left", pad=12)
        ax.set_xlabel(xlabel + " (reference SD units)")
        ax.set_ylabel(ylabel + " (reference SD units)")
        ax.legend(frameon=False, loc="lower right")
        ax.text(0.03, 0.97, "beta=" + format(test["beta_standardized"], ".3f") + "; q=" + format(test["q_bh"], ".3f") + "; n=" + str(test["n"]),
                transform=ax.transAxes, va="top", fontsize=10,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.92))
        ax.axhline(0, color=COLORS["grid"], lw=0.8, zorder=0)
        ax.axvline(0, color=COLORS["grid"], lw=0.8, zorder=0)
    pd.concat(residual_rows, ignore_index=True).to_csv(root / "results/tables/adjusted_plot_residuals.csv", index=False, float_format="%.17g")
    export(fig, root / "figures/fig4_adjusted_associations")


def prediction_figure(root, metrics):
    predicted = pd.read_csv(root / "results/tables/cross_validated_predictions.csv")
    benchmark = metrics["predictive_benchmark"]
    model_names = [m["model"] for m in benchmark["models"]]
    model_labels = ["Demographics\nonly", "Demographics\n+ motion", "Demographics\n+ motion\n+ vascular", "Demographics\n+ motion\n+ vascular + brain"]
    y = predicted.observed_executive_score.to_numpy()
    blocks = predicted.age_bin
    indices = bootstrap_indices(np.random.default_rng(stable_seed("figure prediction intervals")), blocks, N_BOOTSTRAPS)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5), layout="constrained")
    for i, (name, model) in enumerate(zip(model_names, benchmark["models"])):
        p = predicted[name].to_numpy()
        draws = np.sqrt(np.mean((y[indices] - p[indices])**2, axis=1))
        lo, hi = np.quantile(draws, [0.025, 0.975])
        model["ci95_rmse_log_seconds"] = [float(lo), float(hi)]
        value = model["rmse_log_seconds"]
        axes[0].errorbar(i, value, yerr=[[value - lo], [hi - value]], fmt="o", capsize=5,
                         color=COLORS["younger"] if i < 3 else COLORS["older"], markersize=8, lw=1.8)
        axes[0].text(i, hi + 0.006, format(value, ".3f"), ha="center", fontsize=10)
    axes[0].set_xticks(range(4), model_labels, fontsize=9.5)
    axes[0].set_xlim(-0.55, 3.55)
    axes[0].set_ylabel("Out-of-fold RMSE in log seconds")
    axes[0].set_title("A  Fixed ten-fold prediction benchmark", loc="left", pad=12)
    axes[0].grid(axis="y", color=COLORS["grid"], lw=0.7)
    axes[0].margins(y=0.2)
    full = predicted.demographics_motion_vascular_brain.to_numpy()
    axes[1].scatter(y, full, s=25, alpha=0.7, color=COLORS["younger"], edgecolors="none")
    low, high = min(y.min(), full.min()), max(y.max(), full.max())
    axes[1].plot([low, high], [low, high], color=COLORS["muted"], ls="--", lw=1.2)
    axes[1].set_xlabel("Observed negative log Trail B seconds")
    axes[1].set_ylabel("Predicted score from unseen outer fold")
    axes[1].set_title("B  Predictions in held-out participants", loc="left", pad=12)
    delta = benchmark["brain_increment_vs_vascular_rmse_log_seconds"]
    ci = benchmark["brain_increment_ci95"]
    axes[1].text(0.03, 0.97, "RMSE reduction from adding brain\n" + format(delta, ".4f") + " (95% CI " + format(ci[0], ".4f") + " to " + format(ci[1], ".4f") + ")\nNegative means higher error; intervals conditional on folds.",
                 transform=axes[1].transAxes, va="top", fontsize=10,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.92))
    export(fig, root / "figures/fig5_predictive_benchmarks")
    pd.DataFrame(benchmark["models"]).sort_index(axis=1).to_csv(root / "results/tables/predictive_benchmarks.csv", index=False, float_format="%.17g")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    configure()
    metrics = json.loads((root / "results/spine_a_metrics.json").read_text())
    frame = pd.read_csv(root / "results/tables/subject_metrics_all.csv")
    frame = frame.loc[frame.connectivity_qc_pass].dropna(subset=["older", "male"])
    cohort_figure(root, metrics, frame)
    connectivity_figure(root, metrics, frame)
    forest_figure(root, metrics)
    association_figure(root, metrics, frame)
    prediction_figure(root, metrics)
    (root / "results/spine_a_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("Exported five human vector PDFs and 300 DPI PNGs")


if __name__ == "__main__":
    main()

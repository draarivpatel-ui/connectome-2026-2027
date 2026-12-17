#!/usr/bin/env python3
"""Analyze the real male CNS synapse-count and input-fraction matrices.

The focal heading-circuit graph is selected by cell-type names before testing.
Directed edge swaps preserve exact binary in and out degrees. The null graphs
are a Markov chain, not biological replicates; mixing diagnostics are reported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sparse
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt

from statistical_utils import SEED, N_PERMUTATIONS, bh_fdr, stable_seed
from figure_style import configure, export, COLORS

ROOT = Path(__file__).resolve().parents[1]
CELL_TYPES = ["EPG", "EPGt", "PEG", "PEN_a(PEN1)", "PEN_b(PEN2)", "Delta7", "PFR_a", "PFR_b"]
SHORT_TYPES = ["EPG", "EPGt", "PEG", "PEN1", "PEN2", "Delta7", "PFR a", "PFR b"]
SOURCE_COMMIT = "a4df3b0d5345d2a34dac813f897d8427f6a6eb45"


def motif_counts(adjacency):
    a = adjacency.astype(np.int64)
    reciprocity_pairs = int(np.count_nonzero(adjacency & adjacency.T) // 2)
    cycles = int(np.trace(a @ a @ a) // 3)
    return reciprocity_pairs, cycles


def effective_sample_size(values):
    values = np.asarray(values, float)
    centered = values - values.mean()
    if np.sum(centered**2) < 1e-12:
        return float(len(values)), 0.0
    n = len(values)
    frequency = np.fft.rfft(centered, n=2**int(np.ceil(np.log2(2 * n))))
    autocov = np.fft.irfft(frequency * np.conjugate(frequency))[:min(1000, n)]
    autocorr = autocov / autocov[0]
    total = 0.0
    for k in range(1, len(autocorr) - 1, 2):
        pair = autocorr[k] + autocorr[k + 1]
        if pair <= 0:
            break
        total += pair
    return float(min(n, n / max(1, 1 + 2 * total))), float(autocorr[1])


def degree_preserving_null(adjacency, n_null=N_PERMUTATIONS):
    """Sample a symmetric chain at fixed proposal times, including rejections.

    Accepted-move-only timing samples a jump chain whose stationary weights can
    depend on graph-specific acceptance rates. Rejected proposals therefore count
    as time steps. Occasional directed triangle reversals also connect states that
    double-edge swaps alone cannot reach, such as the two oriented 3-cycles.
    """
    a = adjacency.copy()
    edges = np.column_stack(np.nonzero(a))
    edge_count = len(edges)
    if len(a) < 3 or edge_count < 2:
        raise ValueError("Graph is too small for a directed edge-swap null")
    original_in, original_out = a.sum(axis=0), a.sum(axis=1)
    observed_pairs, observed_cycles = motif_counts(a)
    pairs, cycles = observed_pairs, observed_cycles
    rng = np.random.default_rng(stable_seed("fly directed swaps"))
    accepted, attempted = 0, 0
    triangle_attempted, triangle_accepted = 0, 0
    slots = np.full(a.shape, -1, dtype=int)
    slots[edges[:, 0], edges[:, 1]] = np.arange(edge_count)

    def remove(u, v):
        nonlocal pairs, cycles
        cycles -= int(np.count_nonzero(a[v] & a[:, u]))
        if a[v, u]:
            pairs -= 1
        a[u, v] = False

    def add(u, v):
        nonlocal pairs, cycles
        cycles += int(np.count_nonzero(a[v] & a[:, u]))
        if a[v, u]:
            pairs += 1
        a[u, v] = True

    def proposals(target):
        nonlocal accepted, attempted, triangle_attempted, triangle_accepted
        edge_choices = rng.integers(edge_count, size=(target, 2))
        triangle_choices = rng.random(target) < 0.05
        for (i, j), triangle in zip(edge_choices, triangle_choices):
            attempted += 1
            if triangle:
                triangle_attempted += 1
                u, v, w = map(int, rng.choice(len(a), size=3, replace=False))
                if not (a[u, v] and a[v, w] and a[w, u]):
                    continue
                if a[v, u] or a[w, v] or a[u, w]:
                    continue
                old = [(u, v), (v, w), (w, u)]
                new = [(v, u), (w, v), (u, w)]
                positions = [int(slots[s, t]) for s, t in old]
                for s, t in old:
                    remove(s, t)
                    slots[s, t] = -1
                for position, (s, t) in zip(positions, new):
                    add(s, t)
                    edges[position] = [s, t]
                    slots[s, t] = position
                accepted += 1
                triangle_accepted += 1
                continue
            if i == j:
                continue
            u, v = map(int, edges[i])
            x, y = map(int, edges[j])
            if u == x or v == y or u == y or x == v or a[u, y] or a[x, v]:
                continue
            remove(u, v)
            remove(x, y)
            add(u, y)
            add(x, v)
            slots[u, v] = slots[x, y] = -1
            slots[u, y], slots[x, v] = i, j
            edges[i], edges[j] = [u, y], [x, v]
            accepted += 1

    burn_in = 50 * edge_count
    thin = max(200, 2 * (edge_count // 10))
    proposals(burn_in)
    burn_in_accepted = accepted
    draws = np.empty((n_null, 2), dtype=np.int64)
    for draw in range(n_null):
        proposals(thin)
        draws[draw] = pairs, cycles
        if draw % 1000 == 999:
            print("Fly null graphs", draw + 1, flush=True)
        if draw % 250 == 0:
            if not np.array_equal(original_in, a.sum(axis=0)) or not np.array_equal(original_out, a.sum(axis=1)):
                raise AssertionError("Degree sequence changed under the null")
            if np.any(np.diag(a)) or motif_counts(a) != (pairs, cycles):
                raise AssertionError("Incremental motif count or self-loop invariant failed")
    if not np.array_equal(original_in, a.sum(axis=0)) or not np.array_equal(original_out, a.sum(axis=1)):
        raise AssertionError("Final degree sequence changed under the null")
    if np.any(np.diag(a)) or motif_counts(a) != (pairs, cycles):
        raise AssertionError("Final motif count or self-loop invariant failed")
    ess_pairs, lag_pairs = effective_sample_size(draws[:, 0])
    ess_cycles, lag_cycles = effective_sample_size(draws[:, 1])
    info = dict(n_null_graphs=n_null, burn_in_proposals=burn_in,
                burn_in_accepted_moves=burn_in_accepted,
                proposals_between_samples=thin, total_accepted_moves=accepted,
                total_attempts=attempted, acceptance_fraction=accepted / attempted,
                triangle_reversal_proposal_probability=0.05,
                triangle_reversal_proposals=triangle_attempted,
                triangle_reversals_accepted=triangle_accepted,
                rejected_proposals_count_as_chain_steps=True,
                sampling_rule="Fixed proposal times, including rejected moves; symmetric edge swaps and triangle reversals",
                exact_in_and_out_degree_preservation=True, self_loops_allowed=False,
                null_is_independent=False, effective_sample_size_reciprocity=ess_pairs,
                effective_sample_size_cycles=ess_cycles, lag1_autocorrelation_reciprocity=lag_pairs,
                lag1_autocorrelation_cycles=lag_cycles,
                limitation="Symmetric conditional graph chain; uniform invariant reference does not prove finite-time convergence; one biological specimen")
    return draws, info


def two_sided_empirical(observed, null):
    lower = (1 + np.count_nonzero(null <= observed)) / (len(null) + 1)
    upper = (1 + np.count_nonzero(null >= observed)) / (len(null) + 1)
    return float(min(1, 2 * min(lower, upper)))


def run(root=ROOT):
    root = Path(root)
    data, output = root / "data/track1_fly", root / "results/tables"
    output.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(data / "mcns_all_neuron_meta.csv", low_memory=False).sort_values("idx").reset_index(drop=True)
    synapses = sparse.load_npz(data / "mcns_syncount_all_neuron.npz").tocsr()
    input_fraction = sparse.load_npz(data / "mcns_inprop_all_neuron.npz").tocsr()
    if synapses.shape != (len(meta), len(meta)) or input_fraction.shape != synapses.shape:
        raise ValueError("Metadata and sparse matrix dimensions do not match")
    if not np.array_equal(meta.idx.to_numpy(), np.arange(len(meta))):
        raise ValueError("Metadata idx does not match the sparse matrix ordering")
    if np.any(synapses.data <= 0) or not np.all(np.isfinite(input_fraction.data)):
        raise ValueError("Invalid real connectivity matrix")
    focal = meta.loc[meta.cell_type.isin(CELL_TYPES)].copy()
    if not set(CELL_TYPES).issubset(set(focal.cell_type)):
        raise ValueError("A prespecified focal cell type is absent")
    indices = focal.idx.to_numpy(int)
    counts = synapses[indices][:, indices].toarray().astype(np.int64)
    proportions = input_fraction[indices][:, indices].toarray()
    total_input = np.asarray(synapses.sum(axis=0)).ravel()[indices]
    denominator = np.where(total_input > 0, total_input, 1)
    expected = counts / denominator[None, :]
    if not np.allclose(expected, proportions, rtol=2e-6, atol=2e-7):
        raise ValueError("Input-fraction normalization differs from the raw synapse-count matrix")
    autapses = int(np.trace(counts))
    np.fill_diagonal(counts, 0)
    np.fill_diagonal(proportions, 0)
    labels = focal.cell_type.to_numpy()
    type_counts = focal.cell_type.value_counts().reindex(CELL_TYPES).astype(int)
    type_matrix = np.zeros((len(CELL_TYPES), len(CELL_TYPES)), dtype=np.int64)
    type_fraction = np.zeros_like(type_matrix, dtype=float)
    for i, source in enumerate(CELL_TYPES):
        for j, target in enumerate(CELL_TYPES):
            source_idx, target_idx = np.flatnonzero(labels == source), np.flatnonzero(labels == target)
            type_matrix[i, j] = int(counts[np.ix_(source_idx, target_idx)].sum())
            type_fraction[i, j] = float(proportions[np.ix_(source_idx, target_idx)].sum() / len(target_idx))
    adjacency = counts >= 5
    observed_pairs, observed_cycles = motif_counts(adjacency)
    draws, null_info = degree_preserving_null(adjacency)
    total = int(counts.sum())
    homophily = float(counts[labels[:, None] == labels[None, :]].sum() / total)
    rng = np.random.default_rng(stable_seed("fly cell-type label null"))
    homophily_null = np.empty(N_PERMUTATIONS)
    for draw in range(N_PERMUTATIONS):
        shuffled = rng.permutation(labels)
        homophily_null[draw] = counts[shuffled[:, None] == shuffled[None, :]].sum() / total
    test_rows = []
    for name, observed, values in [("reciprocal_pairs", observed_pairs, draws[:, 0]),
                                    ("directed_three_cycles", observed_cycles, draws[:, 1]),
                                    ("within_cell_type_synapse_fraction", homophily, homophily_null)]:
        test_rows.append(dict(metric=name, observed=float(observed), null_mean=float(values.mean()),
                              null_sd=float(values.std(ddof=1)), null_95_interval=list(map(float, np.quantile(values, [0.025, 0.975]))),
                              p_two_sided_empirical=two_sided_empirical(observed, values), n_null=N_PERMUTATIONS,
                              inference="conditional graph null, not biological population inference"))
    q = bh_fdr([t["p_two_sided_empirical"] for t in test_rows])
    for test, adjusted in zip(test_rows, q):
        test["q_bh"] = float(adjusted)
    edges = []
    for i, source in enumerate(CELL_TYPES):
        for j, target in enumerate(CELL_TYPES):
            edges.append(dict(source_type=source, target_type=target, synapse_count=int(type_matrix[i, j]),
                              mean_fraction_of_whole_connectome_target_input=float(type_fraction[i, j]),
                              source_neurons=int(type_counts.iloc[i]), target_neurons=int(type_counts.iloc[j])))
    edges_frame = pd.DataFrame(edges)
    edges_frame.to_csv(output / "track1_type_connectivity.csv", index=False, float_format="%.17g")
    focal[["idx", "bodyid", "cell_type", "status", "statusLabel", "top_nt"]].to_csv(output / "track1_focal_neurons.csv", index=False)
    pd.DataFrame(type_matrix, index=CELL_TYPES, columns=CELL_TYPES).to_csv(data / "focal_type_synapse_counts.csv")
    pd.DataFrame(type_fraction, index=CELL_TYPES, columns=CELL_TYPES).to_csv(data / "focal_type_input_fractions.csv", float_format="%.17g")
    sparse.save_npz(data / "focal_neuron_synapse_counts.npz", sparse.csr_matrix(counts))
    pd.DataFrame(dict(reciprocal_pairs=draws[:, 0], directed_three_cycles=draws[:, 1], within_type_fraction=homophily_null)).to_csv(output / "track1_nulls_5000.csv", index=False, float_format="%.17g")
    pd.DataFrame(test_rows).to_csv(output / "track1_null_tests.csv", index=False, float_format="%.17g")
    sensitivity = []
    for threshold in [1, 3, 5, 10]:
        graph = counts >= threshold
        pairs, cycles = motif_counts(graph)
        sensitivity.append(dict(min_synapses=threshold, directed_edges=int(graph.sum()), reciprocal_pairs=pairs,
                                 directed_three_cycles=cycles, density=float(graph.sum() / (len(graph) * (len(graph) - 1)))))
    pd.DataFrame(sensitivity).to_csv(output / "track1_threshold_sensitivity.csv", index=False, float_format="%.17g")
    metrics = dict(status="computed from the real public male CNS release", seed=SEED,
                   dataset="adult male Drosophila CNS, public Connectome Interpreter matrices",
                   source_commit=SOURCE_COMMIT, matrix_orientation="rows are presynaptic sources; columns are postsynaptic targets",
                   full_release=dict(neurons=len(meta), directed_neuron_pairs=int(synapses.nnz), synapses=int(synapses.sum())),
                   focal=dict(cell_types=CELL_TYPES, cell_type_counts=type_counts.to_dict(), neurons=len(focal),
                              internal_non_autaptic_synapses=total, excluded_autaptic_synapses=autapses,
                              directed_pairs_any_synapse=int(np.count_nonzero(counts)), min_synapses_primary=5,
                              directed_edges_primary=int(adjacency.sum()),
                              density=float(adjacency.sum() / (len(focal) * (len(focal) - 1))),
                              reciprocal_pairs=observed_pairs, directed_three_cycles=observed_cycles,
                              within_cell_type_synapse_fraction=homophily),
                   tests=test_rows, null_graph_diagnostics=null_info, threshold_sensitivity=sensitivity,
                   type_connectivity=edges_frame.to_dict("records"),
                   strongest_type_edges=edges_frame.sort_values("synapse_count", ascending=False).head(10).to_dict("records"),
                   limitations=["One adult male specimen; no across-animal uncertainty or human vascular homology claim",
                                "Cell-type selection creates an induced subgraph with omitted external partners",
                                "Synapse count is anatomical evidence, not measured signaling strength or dynamics",
                                "No excitatory or inhibitory sign is inferred from counts",
                                "MCMC null graph mixing is finite and reported explicitly"],
                   student_eligibility="Two written tracks plus at least one Advanced track and a real-voice video are still required for award consideration")
    (root / "results/track1_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False, sort_keys=True) + "\n")
    make_figures(root, type_matrix, type_fraction, type_counts, draws, test_rows)
    print("Track 1 complete", json.dumps(metrics["focal"]), flush=True)
    return metrics


def make_figures(root, matrix, fraction, counts, nulls, tests):
    configure()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8), layout="constrained")
    labels = [s + "\n(n=" + str(n) + ")" for s, n in zip(SHORT_TYPES, counts)]
    for ax, values, title, colorlabel in [
        (axes[0], np.log10(matrix + 1), "A  Anatomical connection counts", "log10(synapses + 1)"),
        (axes[1], fraction, "B  Input from the focal circuit", "Mean fraction of all target input"),
    ]:
        mesh = ax.pcolormesh(values, cmap="Blues", edgecolors="white", linewidth=0.6)
        ax.invert_yaxis()
        ax.set_xticks(np.arange(8) + 0.5, SHORT_TYPES, rotation=40, ha="right")
        ax.set_yticks(np.arange(8) + 0.5, labels)
        ax.set_title(title, loc="left", pad=14)
        ax.set_xlabel("Postsynaptic target cell type")
        ax.set_ylabel("Presynaptic source cell type")
        ax.set_aspect("equal")
        fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03, label=colorlabel)
    export(fig, root / "figures/track1_fig1")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, column, test, title in zip(axes, [0, 1], tests[:2], ["A  Reciprocal pairs", "B  Directed three-neuron cycles"]):
        ax.hist(nulls[:, column], bins=35, color="#6E98A8", edgecolor="none")
        ax.axvline(test["observed"], color=COLORS["older"], lw=2.5, label="Observed circuit")
        ax.set_title(title, loc="left", pad=14)
        ax.set_xlabel("Motif count in degree-preserving graph")
        ax.set_ylabel("Null graph samples")
        ax.legend(frameon=False)
        ax.text(0.03, 0.96, "5,000 null graphs\nq = " + format(test["q_bh"], ".4g"),
                transform=ax.transAxes, va="top", fontsize=10,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9))
        detail = ax.inset_axes([0.33, 0.50, 0.45, 0.36])
        detail.hist(nulls[:, column], bins=25, color="#6E98A8", edgecolor="none")
        detail.set_title("Null distribution detail", fontsize=9, pad=5)
        detail.tick_params(labelsize=8)
        detail.set_xlabel("Motif count", fontsize=8, labelpad=2)
    export(fig, root / "figures/track1_fig2")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.root)


if __name__ == "__main__":
    main()

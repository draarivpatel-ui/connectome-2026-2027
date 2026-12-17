# Connectome 2026-2027: Dual-Track Connectomics Analyses

**Author:** Aariv Patel (High School Category, Advanced Level)

Reproducible Python pipelines, frozen derived inputs, checksums, and figures for both tracks of the **2026-2027 Connectomics Research Competition (Clematis Research Empowerment Hub)**:

- **Track 1 (Synapse-Level Connectomics, Flies):** *How a Fly's Internal Compass Is Wired*
- **Track 2 (Macroscale Connectomics, Humans):** *Can a Brain Scan Beat Age and a Blood-Pressure Cuff?*

Both tracks share a single methodological theme: testing whether a connectome measurement adds real structure or predictive value beyond a fair reference baseline.

## Summary of Main Results

### Track 1: Adult Male *Drosophila* Heading Circuit (`src/track1_fly_analysis.py`)
- **Circuit:** 8 heading-related cell types (`EPG`, `EPGt`, `PEG`, `PEN1`, `PEN2`, `Delta7`, `PFR_a`, `PFR_b`), 196 neurons, 149,728 internal non-autaptic synapses, 7,064 directed edges at >= 5 synapses (density 0.1848).
- **Reciprocal pairs:** 2,111 observed vs. 1,042.4 degree-preserving reference mean (95% interval 1,003 to 1,082; BH-corrected `q = 0.0003999`, ESS = 1,323.0).
- **Directed 3-neuron cycles:** 44,529 observed vs. 31,240.1 degree-preserving reference mean (95% interval 30,911 to 31,560; BH-corrected `q = 0.0003999`, ESS = 819.1).
- **Cell-type weight concentration:** 0.3499 within-type synapse fraction vs. 0.1556 label-shuffled mean (95% interval 0.1420 to 0.1706; `q = 0.0003999`).
- **Scope:** Single reconstructed adult male CNS specimen; anatomical wiring counts do not establish neural dynamics or synaptic signs.

### Track 2: Public LEMON Human Neurovascular Cohort (`src/run_pipeline.py`)
- **Cohort:** 220 regional fMRI records -> 209 motion-screened -> 208 demographically eligible (151 younger, 57 older; 205 paired pre-MRI blood pressure, 207 Trail Making B, 17 provisional ECG records passing conservative dual-detector QC).
- **Primary association (pulse pressure vs. global network segregation):** standardized `beta = -0.078`, 95% stratified bootstrap CI `[-0.239, 0.075]`, permutation `p = 0.3377`, common 105-test BH `q = 0.9755`. No human test passed `q < 0.05`.
- **Held-out 10-fold ridge prediction (Trail Making B, RMSE in log seconds; lower is better):**
  - Age and sex alone: `0.2932` (`R^2 = 0.3937`)
  - Age, sex, and head motion: `0.2941`
  - Add vascular measures: `0.3011`
  - Full model (+ brain network metrics): `0.3065` (`R^2 = 0.3374`, added-feature permutation `p = 0.7672`, `q = 0.9755`).

## Quick Reproduction

Create a clean Python virtual environment (Python 3.9 to 3.12) and install the pinned dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Reproduce Track 2 (Offline from Included Frozen Inputs)

```sh
python3 src/run_pipeline.py
```

This verifies SHA-256 input checksums, runs all 105 blocked Freedman-Lane permutation tests (5,000 permutations + 5,000 participant bootstrap draws each), runs the 10-fold held-out ridge benchmark, and compares outputs against `expected_results/spine_a_metrics.json`.

To rebuild from raw public LEMON archives (requires network access and ~2 GB storage):

```sh
python3 src/run_pipeline.py --raw --download
```

### Reproduce Track 1 (Adult Male *Drosophila* CNS Matrices)

Download the public male CNS matrices referenced in `data/source_manifest.json` and run the degree-preserving Markov-chain graph-rewiring and label-permutation pipeline:

```sh
python3 src/download_data.py --mode fly
python3 src/track1_fly_analysis.py
```

Expected outputs are archived in `expected_results/track1_metrics.json`, with figures in `figures/track1_fig1.png` and `figures/track1_fig2.png`.

## Repository Layout

- `src/`: Track 1 and Track 2 analysis, data download, statistical inference, and figure scripts.
- `data/`: Frozen derived human connectivity/ECG metrics, required public LEMON behavioral tables, `source_manifest.json`, and SHA-256 checksums.
- `expected_results/`: Archived JSON metrics for exact verification (`spine_a_metrics.json`, `track1_metrics.json`).
- `figures/`: Publication-ready figures for Track 1 (`track1_fig1.png`, `track1_fig2.png`) and Track 2 (`fig1` to `fig5`).
- `references/`: Verified bibliography with DOIs (`verified_references.md`).

## Declaration of Generative AI and AI-Assisted Technologies

During the preparation of this repository and its accompanying manuscripts, generative AI coding and writing assistants (OpenAI GPT and Google Gemini models) were used to help explore the public LEMON and *Drosophila* male CNS datasets, debug Python analysis and plotting scripts, and refine documentation clarity. All quantitative results were produced directly by the scripts in `src/` from the cited public datasets, and the author reviewed, verified, and takes full responsibility for all code and interpretations.

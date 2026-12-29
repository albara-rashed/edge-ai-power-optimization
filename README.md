# Edge AI power optimization

How much server power can a video analytics service save under a delay limit, and how close can a small search get to the best recorded setting?

This is an offline comparison of standard search methods on [EdgeBOL measurements](https://github.com/jaayala/energy_edge_AI_dataset) from Ayala-Romero et al., [CoNEXT 2021](https://doi.org/10.1145/3485983.3494849). It does not reproduce the paper's optimizer. Data attribution: [MIT notice](DATA_LICENSE.txt).

## The cost of preserving average precision

Across 1,000 settings on one RTX 2080 Ti platform, the reference uses full resolution, full uplink airtime and a 280 W GPU cap. The objective is minimum recorded mean **server** power, not the cap, energy per image, or a bill.

| Case | Server W | Mean delay | AP1 | Power reduction |
|---|---:|---:|---:|---:|
| Reference | 226.42 | 330 ms | 0.50879 | — |
| No AP1 loss, ≤1 s | 135.09 | 936 ms | 0.50879 | 40.34% |
| Up to 0.02 AP1 loss, ≤1 s | 123.96 | 631 ms | 0.50160 | 45.25% |

The last row uses 70% resolution, 90% airtime and a 160 W GPU cap. It gives up 0.72 AP points and nearly doubles mean delay. These are exhaustive table lookups, not prospective savings. AP1 averages precision across IoU thresholds 0.50–0.95. The 74 non-dominated rows minimize watts and delay and maximize AP1. The plot projects them onto two axes.

![Recorded operating points and query budget](benchmark.png)

## How much search is enough?

With the 1 s / 0.02 limits, 305 settings qualify. Each search pays for the reference and returns the lowest-power feasible observation. Regret is excess watts over the full-grid minimum. All 11,062 trial rows reuse this table; they are not independent hardware experiments.

| 64 queries | Seeds | Mean W | Mean regret, W (95% bootstrap) |
|---|---:|---:|---:|
| Gaussian process, greedy | 20 | 134.78 | 10.82 (9.53–11.57) |
| Constrained Bayesian optimization | 20 | 134.93 | 10.97 (9.67–11.82) |
| Random forest, greedy | 20 | 136.44 | 12.48 (10.17–15.06) |
| Latin hypercube | 100 | 138.37 | 14.41 (13.02–15.67) |
| Uniform random | 1,000 | 138.14 | 14.19 (13.79–14.58) |

A 27-point Cartesian grid gave 142.11 W. Random and Latin hypercube searches use ten budgets from 5 to 1,000. Random prefixes share seeds. Latin points map to nearby unused grid settings with a deterministic fallback. Adaptive methods start with 16 points and add six batches of eight. GP uses a fixed Matérn kernel; the Bayesian score multiplies expected power improvement by Gaussian feasibility probabilities. No hyperparameter tuning or hardware profiling time is counted. The small GP–BO difference does not establish superiority. Percentile intervals resample seed outcomes 2,000 times within each method/budget, not measurement errors. Deterministic rows have no seed uncertainty.

## Separate image-level check

The aggregate source lacks per-image values. A partial copy of ai_edge_dataset_all.csv yielded the first 584 complete rows. Of these, 544 had matching image IDs and 150 AP and delay entries; 40 short rows were dropped. This nonrandom prefix lacks much of the resolution range. panel.csv is headerless: zero-based grid index, 150 per-image AP values, then 150 delays in seconds. Do not equate mean per-image AP with AP1.

For each of 100 overlapping random splits, scan the entire subset using 100 images and evaluate on the remaining 50. Require P95 delay (higher order statistic) below or equal to the deadline and mean image AP within 0.02 of the reference on that split. At 1 s without extra margin, all splits selected row 313. All passed held-out latency, 97 passed accuracy. This evaluates exhaustive selection only. Reusing images and configuration-level watts does not establish future reliability. The 900 rows cover three deadlines and three additional training AP margins.

## Reproduction

Python 3.12, tested on Linux. Both projected inputs are included.

    python -m pip install -r requirements.txt
    python search.py
    python audit.py
    python plot.py
    python -m unittest -v

Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 for faster small model fits. Tests also run against bundled results. Optional rebuild from upstream in original order: python prepare.py ai_edge_dataset.csv ai_edge_dataset_all.csv. The image projection intentionally stops at row count 584. Aggregate source SHA-256: 0852860a83c01caa7bba775164ef4c916cfab7534f74bee692bcf838f525e3ef.

- trials.csv and budgets.csv: individual search outcomes and seed summaries.
- pareto.csv and sensitivity.csv: frontier and 49 deadline/accuracy combinations; empty winners indicate infeasibility.
- noise.csv: 1,000 simulated exhaustive selections per level. Independent normal relative noise on watts and delay, absolute AP1 standard deviation sigma/10. Fixed clean reference floor. Score against original values; mean power excludes failures. These are illustrative perturbations, not instrument calibration.
- splits.csv: image-level sensitivity only. No independent deployment, new hardware, or per-request energy measurements.

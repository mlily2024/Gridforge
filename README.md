# GridForge

[![CI](https://github.com/mlily2024/Gridforge/actions/workflows/ci.yml/badge.svg)](https://github.com/mlily2024/Gridforge/actions/workflows/ci.yml)

**Open-source physics-informed digital twin and benchmark suite for UK 11kV underground distribution cables.**

GridForge is a research-grade reference implementation that bundles:

1. A **physics-informed neural network (PINN)** trained against the coupled heat, electric-field, and dielectric-ageing equations governing distribution cables — a model that satisfies first principles by construction.
2. A **calibrated synthetic UK 11kV cable dataset** large enough to train and benchmark on, with every parameter cited to a public source (IEC, CIGRE, BS EN, peer-reviewed literature).
3. A **benchmark suite** with five sealed-test tasks: 60-day failure prediction, remaining-useful-life regression, anomaly detection, virtual-sensor temperature reconstruction, and counterfactual fault attribution.

The goal is to give the UK distribution-grid community a common reference model and dataset against which any tool — vendor-built, academic, or in-house — can be measured.

## Project status

**Research release complete.** All four stages of the pipeline are implemented, tested and described in the preprint:

| Stage | Status | Where |
|---|---|---|
| Physics oracle: IEC 60287 steady-state and IEC 60853-2 transient thermal models, coaxial electric field, Crine dielectric ageing | Done | `gridforge/physics/` |
| Synthetic dataset generator: 64 cables, 320 cable-years of hourly telemetry with sealed ground-truth labels | Done | `gridforge/data/`, `scripts/04_generate_mini_dataset.py` |
| PINN surrogate (0.148 °C RMSE on an independent held-out set) and ensemble | Done | `gridforge/models/`, `gridforge/training/` |
| Benchmark suite: five sealed-label tasks with three reference baselines | Done | `gridforge/bench/`, `scripts/06_run_benchmark.py` |

The dataset is not stored in the repository; it is regenerated deterministically from the code and fixed random seeds (see Quickstart).

## Paper

Musoke, L. L. (2026). *GridForge: An Open Physics-Informed Digital Twin and Benchmark Suite for UK 11 kV Underground Distribution Cables.* arXiv:2611.23241. <https://arxiv.org/abs/2611.23241>

Citation details are in [`CITATION.cff`](CITATION.cff).

## Quickstart

```bash
git clone https://github.com/mlily2024/Gridforge.git
cd Gridforge
pip install -e ".[dev]"
pytest tests/
python scripts/01_validate_iec60287.py
python scripts/04_generate_mini_dataset.py   # regenerate the synthetic dataset
```

The validation script prints a load-vs-conductor-temperature table for the canonical 11kV 240 mm² XLPE cable buried at 0.8 m in soil with thermal resistivity 1.0 K·m/W.

## Why physics-informed

Pure-ML cable models overfit to one operator's load patterns and can violate conservation laws (e.g. predicting a conductor cooler than its surroundings). Pure-physics models need parameters that are never measured in the field. A PINN combines both: data fits the network where sensors exist, while the physics residual constrains its behaviour everywhere else. The result is a model engineers can trust because it satisfies Maxwell's equations and energy conservation by construction.

References:

- Raissi, Perdikaris, Karniadakis (2019), *Physics-informed neural networks*, J. Computational Physics
- Cuomo et al. (2022), *Scientific machine learning through physics-informed neural networks: where we are and what's next*, J. Scientific Computing
- IEC 60287 — Calculation of the current rating, 2006/2015
- IEC 60228 — Conductors of insulated cables, 2004
- Crine (2005), *On the interpretation of some electrical-ageing and life-test results*, IEEE Trans. Dielectr. Electr. Insul.

## Layout

```
gridforge/
├── gridforge/
│   ├── physics/        steady-state thermal model, electric field, ageing kinetics
│   ├── models/         PINN architectures and classical baselines
│   ├── training/       loss functions, optimisation, scheduling
│   ├── inference/      virtual sensors, RUL estimation
│   ├── bench/          benchmark suite + leaderboard harness
│   └── data/           synthetic dataset generator
├── tests/              unit + verification tests
├── scripts/            CLI entry points
├── docs/adr/           architecture decision records
└── notebooks/          worked examples
```

## License

MIT — see `LICENSE`.

## Citation

If you use GridForge in your work, please cite it via the **"Cite this repository"** button (backed by [`CITATION.cff`](CITATION.cff)).

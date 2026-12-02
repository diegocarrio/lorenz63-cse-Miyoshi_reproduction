# Lorenz-63 CSE: Miyoshi et al. reproduction

Research code for Lorenz-63 Control Simulation Experiments (CSE). The repository
contains the original full-state reproduction and updated experiments with
z-only observations and interventions applied separately to x, y, or z.

## Updated experiments: December 2026

The updated code is in [Python_Code_2026_Final](Python_Code_2026_Final/README.md).
Run Jupyter from that directory to use its notebooks and local modules.

- Notebook 23 completes the z-observation/z-control grid: 45 cells, with 40
  events each (1,800 event runs).
- Notebook 24, **Variable-specific control with z-only observations**, compares
  the intervention variable in 21 events whose initial analysis ensembles lie
  entirely in the mirror lobe. At T = 4T0 and D = 0.05, over 1,000 cycles,
  successes are 0/21 for x, 0/21 for y, and 16/21 for z. One z run stops
  numerically and is identified separately from the other unsuccessful runs.
- The notebook shows the initial analysis/truth distinction, event-level
  outcomes, and controlled true trajectories against the free nature run.

See the [protocol, verified results, and reproduction instructions](Python_Code_2026_Final/Z_ONLY_OBSERVATION_VARIABLE_CONTROL.md).
Results concern this event set and parameter choice. Code and documentation
are versioned; generated scientific data, figures, and notebook outputs are not.

The original root-level notebooks reproduce the Figure 3(a) parameter grid
with full-state assimilation and simultaneous xyz control.

## Scope of the original release

The original root-level release contains the full-state experiment:

- all three Lorenz-63 variables are observed and assimilated;
- the CSE perturbation is applied to all three variables (`x`, `y`, and `z`);
- regime changes are selected using the Miyoshi/Qiwen event-selection rule;
- the control horizon `T/T0` and perturbation magnitude `D` are swept over the
  Figure 3(a) grid;
- each experiment uses 40 events and deterministic seeds (`1000 + event index`).

The newer z-only experiments are provided separately in `Python_Code_2026_Final/`.

## Requirements

- Python 3.10 or newer
- JupyterLab or Jupyter Notebook
- Enough disk space for the generated long nature run and assimilation
  histories. These binary files can occupy several gigabytes.

Create an isolated environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

Run Jupyter from the repository root so that the notebooks can import the local
modules and exchange generated files through relative paths.

## Reproduction workflow

Execute the notebooks in this order:

1. `01_generate_nature.ipynb` generates the Lorenz-63 nature run.
2. `02_generate_observations.ipynb` generates synthetic observations of
   `x`, `y`, and `z`.
3. `03_initialize_assimilation.ipynb` configures the ensemble data-assimilation
   system and writes `x_analysis_init.pkl`.
4. `04_run_osse.ipynb` runs the observing system simulation experiment and
   writes the analysis history and summary used by CSE.
5. `05_reproduce_figure3a_xyz.ipynb` selects the 40 Miyoshi/Qiwen events, runs
   the resumable `T/T0` by `D` grid, and creates the Figure 3(a) comparison.

The complete grid is computationally expensive. Every `(T, D)` result is
checkpointed after each event, so an interrupted run can be resumed by
executing the same cell again.

## Main configuration

The final notebook explicitly sets:

```python
CONTROL_INDICES = None       # perturb x, y, and z
REGIME_REFERENCE_MODE = "nature"
EVENT_SELECTION = "qiwen"
N_BATCH_EVENTS = 40
```

The Figure 3(a) grid uses:

- `T/T0`: 1.5, 2.0, 2.5, 3.0, and 4.0
- `D`: 0.02, 0.03, 0.04, 0.05, 0.1, 0.2, 0.3, 0.4, and 0.5

## Generated files

Pickles, NumPy checkpoints, CSV tables, and figures are not versioned. They are
generated locally and excluded through `.gitignore`. This keeps the repository
small while preserving the complete code path needed to recreate them.

## Reproducibility notes

- Random seeds are fixed wherever the experimental workflow uses stochastic
  initialization or perturbations.
- The notebooks have been cleared of execution outputs and personal filesystem
  paths.
- The numerical modules retain their original research-code structure to keep
  the reproduction aligned with the experiment that produced the reported
  results.

## Reference

Miyoshi, T. and Sun, Q. (2022), “Control simulation experiment with Lorenz's
butterfly attractor”, *Nonlinear Processes in Geophysics*, 29, 133–139.
https://doi.org/10.5194/npg-29-133-2022

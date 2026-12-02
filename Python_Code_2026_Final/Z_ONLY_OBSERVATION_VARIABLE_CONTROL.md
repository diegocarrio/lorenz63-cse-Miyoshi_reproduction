# Variable-specific control with z-only observations

Verified on December 2, 2026, from locally saved results.

## Completed experiments

[Notebook 23](23_run_cse_qiwen_z_control_z_obs_sign_invariant_qiwenevents_batch.ipynb)
assimilates and controls only z, using `sign_invariant`. Its grid is complete:
5 horizons × 9 amplitudes × 40 original Qiwen events = **1,800 event runs**.
All 45 cells contain 40 results. At `T = 4T0`, success fractions are 24/40 for
`D = 0.05`, 35/40 for `D = 0.1`, and 31/40 for `D = 0.2`.
Comparison with Qiwen's xyz-observation/z-control reference changes both the
observation operator and control policy; it does not isolate observation effects.

[Notebook 24](24_run_cse_qiwen_z_obs_xyz_control_mirror_test.ipynb), titled
**Variable-specific control with z-only observations**, follows four steps:

1. Load the original z-only analysis and OSSE history.
2. Select events whose entire initial analysis ensemble has the opposite x sign
   to the true state. A mixed ensemble with an opposite-sign mean is excluded.
3. Run x-only, y-only, and z-only control for exactly the same selected events.
4. Compare event-level outcomes and plot the true trajectories.

The symmetry `(x, y, z) -> (-x, -y, z)` leaves z unchanged. Mirror-lobe selection
here means opposite signs of x, not an exact reflected copy of the true state.
The true-state sign is used offline for event selection and evaluation, not as
the regime reference for selecting safe trajectories. No analysis or OSSE
history is artificially reflected. The analysis can evolve after initialization.

## Protocol and verified results

Of the first 40 Qiwen events, **21** meet the initial mirror-lobe criterion:

```text
0, 1, 7, 8, 10, 11, 12, 13, 14, 22, 24,
25, 26, 29, 30, 31, 32, 33, 34, 35, 37
```

Each event is run with all three intervention variables, giving **63 runs**.
All runs assimilate only z (`H = [[0, 0, 1]]`), use `T = 4T0`, `D = 0.05`,
and request 1,000 DA cycles. `T0 = 75.1` gives `position = 301` model steps.
In the verified run the ensemble has 3 members, the DA cycle spans 8 model
steps, and the model time step is 0.01.

Each trio uses identical true initial states, original analysis ensembles,
and seeds (`1000 + original_event_index`). Only `control_indices` changes:
`[0]`, `[1]`, or `[2]`. The unchanged core uses `regime_reference='sign_invariant'`,
`candidate_pool='full'`, `ambiguous_regime_policy='continue'`, and
`numerical_failure_policy='record_failure'`. The observation-subset adapter
retains the core's three noise draws and passes only z to the DA update.

| Intervention | Events | Successful | Unsuccessful without numerical stop | Numerical stops |
|---|---:|---:|---:|---:|
| x only | 21 | 0 (0%) | 21 | 0 |
| y only | 21 | 0 (0%) | 21 | 0 |
| z only | 21 | 16 (76.2%) | 4 | 1 |

Success requires all 1,000 cycles to finish without a numerical stop and every
controlled true-state x value to retain its initial sign, including the final
model step. Event 32 is the z-control run with a numerical stop; it remains in
the denominator of 21 and is shown separately. Notebook 23 instead aggregates
the stored core success flags; notebook 24 explicitly checks the final interval.

These results support the predicted advantage of z-only interventions for this
event set and parameter choice. They do not prove universal failure of x/y or
universal success of z. The three outcomes for an event are paired: 63 runs
are not 63 independent true-state events.

## Figures and interpretation

- **Initial mirror-lobe evidence:** one event on the x-z attractor and the true
  initial x and all analysis-member x values for each of the 21 events.
- **Outcome summary:** three bars separating success, unsuccessful runs without
  a numerical stop, and numerical stops, with counts and success rates.
- **Event 0 trajectories:** an initial-state panel shows the positive-x truth
  and negative-x analysis ensemble. Three lower panels compare controlled true
  trajectories with the same free nature run, on identical scales. x/y control
  loses the initial lobe; z control retains it over all 1,000 cycles. Red dots
  mark first controlled lobe changes. This is one illustrative event.

A separate z-control figure includes a zoom of the first nature-run lobe change.
The system itself is not initialized in the mirror lobe: the **analysis** is.
All true trajectories start in the same positive lobe in event 0.

## Reproduction and saved files

Run Jupyter from `Python_Code_2026_Final/`, using its `requirements.txt`.
Execute notebooks 1, 12, 13, `14_run_osse_z_only_obs_qiwen40_4T0.ipynb`, and
`14_run_osse_z_only_obs_qiwen40_grid.ipynb`. Then run notebook 23 for the full
reference grid or notebook 24 for the paired comparison. Notebook 24 does not
require the CSE output pickles from notebook 23.

The helper [cse_takemasa_symmetry_experiment.py](cse_takemasa_symmetry_experiment.py)
reuses the existing core and observation adapter. Event JSONs are resumable and
saved in a configuration/input/code-dependent subdirectory of
`outputs/05_cse_qiwen/takemasa_mirror_xyz_control/`. The table is saved as
`comparacion_xyz.csv`. Plotting cells save PNG/SVG figures and compact trajectory
NPZs. A missing trajectory is recomputed once, with its success checked against
the batch outcome; cached trajectories are reused for later figure changes.

Generated outputs are not versioned. The repository publishes code and written
documentation, with notebook execution outputs cleared. The results above are
a verified local snapshot; binary data and figures are regenerated locally.

## Continuation point: forecast-based invariant z-control rule

The next experiment is separate from the completed mirror-lobe comparison.
The phase-lead test was considered appropriate, but its results did not support
the phase-lead hypothesis. Takemasa asked to set the remaining disagreement
aside and test the invariant rule directly.

### Requirements from the October 29 follow-up

- Use **z-only intervention**. The rule is not defined for x or y control.
- Keep the **same control-trigger algorithm** as the existing CSE.
- Allow the new simulation to evolve normally. Changed pushes can change later
  observations, analyses, triggers, and intervention times; do not force the old
  intervention schedule or replay the old control decisions.
- At **each intervention step**, use the forecast state of every ensemble member.
  First calculate `q_m = x_forecast[m] * (y_forecast[m] - x_forecast[m])` for
  each member, then calculate `q_bar = mean(q_m)` and use `sign(q_bar)` for
  the z-push direction.
- Do **not** substitute `mean(x) * (mean(y) - mean(x))`, or average the member
  signs instead of their products. Averaging the products preserves the
  intended meaning for members in different lobes.
- Report **the number of interventions and the success rate**.

The quantity x(y-x) is unchanged under simultaneous reflection of x and y.
Equivalently, x times dx/dt has the same sign because sigma is positive.
Forecast states, not true controlled states or retrospectively observed future
states, must determine the rule's direction.

### Proposed implementation and comparison after the break

1. Implement the rule in a separate notebook, provisionally number 25, reusing
   the CSE trigger, forecast machinery, and observation adapter. Preserve the
   validated notebooks 23/24 and their results.
2. Verify that products are computed member by member at each within-cycle
   intervention step, that mixed-lobe ensembles are handled, and that no
   true-state lobe sign enters the direction decision. Define and record the
   treatment of zero mean products and nonfinite forecasts.
3. As the initial comparison, use the existing notebook 23 reference: original
   Qiwen events 0–39, z-only observations, z-only control, T=4T0, D=0.05,
   1,000 cycles, identical initial histories and seeds. This baseline setting
   is proposed for continuity; the quoted instruction explicitly fixes the
   intervention variable, not a new observation configuration.
4. Check a small number of events first, including both initial lobes, then
   execute the 40-event comparison. The reference has 24/40 successes at these
   settings. Do not select the new rule's timing from the old trajectories.
5. Report paired per-event outcomes, total successes, actual nonzero pushes,
   triggered control cycles, and numerical stops. Distinguish a DA control
   cycle from each within-cycle model-step intervention.
6. Add a comparison table and trajectory/intervention-count figures, then send
   the results and address the remaining October 29 points. Consider a wider
   parameter grid only after validating the first comparison.

**Status on December 2, 2026:** this rule-based experiment has not been
implemented or run. The 63 completed runs in notebook 24 use the existing
safe-trajectory CSE construction, not this invariant rule. The 21-event
mirror-lobe subgroup can provide a secondary comparison, but it does not
replace the proposed 40-event reference experiment.

The saved trajectory NPZs for event 0 and the completed grid/event JSONs should
be reused for reference plots. They do not need to be regenerated to resume
this work. A separate secondary task is to inspect the numerical stop in event
32 under z control without silently changing the reported 16/21 denominator.

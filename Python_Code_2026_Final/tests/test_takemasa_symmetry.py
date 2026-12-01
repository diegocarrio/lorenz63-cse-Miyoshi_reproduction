"""Scientific invariants and endpoint accounting for the new protocol."""

import copy
import numpy as np
import pytest

import cse_takemasa_symmetry_experiment as experiment
from class_cse_qiwen import build_and_apply_perturbation, lorenz63, run_single_cse
from class_cse_observation_experiment import run_single_cse_with_observation_subset
from class_da_sys import da_system


def test_reflection_preserves_z_and_model_dynamics():
    state = np.array([4., 7., 22.])
    np.testing.assert_array_equal(experiment.reflect(experiment.reflect(state)), state)
    np.testing.assert_allclose(lorenz63(experiment.reflect(state), 0),
                               experiment.reflect(lorenz63(state, 0)))
    np.testing.assert_array_equal(experiment.reflect(state)[2], state[2])


@pytest.mark.parametrize('axis,multiplier', [(0, -1), (1, -1), (2, 1)])
def test_reflecting_both_forecasts_reverses_only_xy_push(axis, multiplier):
    safe = np.array([[2., 3., 4.], [3., 4., 5.], [20., 21., 22.]])
    shift = np.array([[1., 1., 1.], [1., 1., 1.], [15., 15., 15.]])
    before = safe.copy(), shift.copy()
    truth = np.array([3., 4., 20.])
    a = build_and_apply_perturbation(truth, safe, shift, .1, 3, {'dt': .01}, control_indices=[axis])
    b = build_and_apply_perturbation(truth, experiment.reflect(safe),
                                    experiment.reflect(shift), .1, 3, {'dt': .01}, control_indices=[axis])
    np.testing.assert_allclose(b[2], multiplier * a[2], atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(a[2], axis=0), .1)
    assert np.count_nonzero(a[2][[i for i in range(3) if i != axis]]) == 0
    if axis == 2:
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
    np.testing.assert_array_equal(safe, before[0])
    np.testing.assert_array_equal(shift, before[1])


def test_mixed_ensemble_with_mirror_mean_is_not_mirror_consensus():
    xa = np.array([[-10., -4., 1.], [-3., -2., 1.], [20., 20., 20.]])
    diag = experiment.lobe_diagnostic(xa, 2.)
    assert diag['lobe_status'] == 'mixed_or_boundary'
    assert diag['mean_lobe_status'] == 'mirror'
    assert experiment.lobe_diagnostic(experiment.reflect(xa), 2.)['lobe_status'] == 'mixed_or_boundary'
    xa[0] = [-10., -4., -1.]
    assert experiment.lobe_diagnostic(xa, 2.)['lobe_status'] == 'mirror_consensus'
    assert experiment.lobe_diagnostic(experiment.reflect(xa), 2.)['lobe_status'] == 'same_consensus'


def test_retention_checks_final_interval_and_incomplete_runs():
    row = {'cse_summary': {'requested_num_cycles': 2, 'Ta': 2},
           'evo_history': np.array([[1., 1., 1., 1., -1.]]),
           'yo_history': [0, 0], 'intervention_history': [0, 0], 'success': True}
    assert not experiment.retention(row)['initial_lobe_retained']
    assert experiment.retention(row)['core_success']
    row['evo_history'][0, -1] = 1
    assert experiment.retention(row)['initial_lobe_retained']
    row['yo_history'] = [0]
    assert not experiment.retention(row)['complete']
    assert not experiment.retention(row)['initial_lobe_retained']


def test_reflection_of_osse_uses_state_axis_not_member_axis():
    osse = np.arange(60.).reshape(5, 3, 4)
    mirrored = experiment.reflect(osse, 1)
    np.testing.assert_array_equal(mirrored[:, 2], osse[:, 2])
    np.testing.assert_array_equal(mirrored[:, :2], -osse[:, :2])
    np.testing.assert_array_equal(experiment.reflect(mirrored, 1), osse)


def test_missing_inputs_are_explicit(tmp_path):
    with pytest.raises(FileNotFoundError, match='14_run_osse_z_only_obs_qiwen40_grid'):
        experiment.load_inputs(tmp_path)


def test_empty_mirror_stratum_has_no_success_rate(tmp_path):
    records = [{'event': 0, 'D': .1, 'control': axis, 'orientation': 'original',
                'lobe_status': 'mixed_or_boundary', 'initial_lobe_retained': True,
                'complete': True} for axis in 'xyz']
    rows = experiment.aggregate(records, tmp_path, 40)
    mirror = [r for r in rows if r['initial_lobe_status'] == 'mirror_consensus']
    assert all(r['n'] == 0 and r['success_fraction'] == '' for r in mirror)
    assert all(not r['cell_complete'] for r in rows)


def test_real_core_free_branch_is_equivariant_with_z_only_adapter():
    """Run the actual core and ETKF for a tiny stable positive-lobe ensemble."""
    das = da_system()
    das.xdim, das.ydim, das.edim = 3, 1, 4
    das.H = np.array([[0., 0., 1.]])
    das.R = np.array([[2.]])
    das.method = 'EnKF'  # The existing DA dispatcher calls ETKF for this label.
    das.multiplicative_inflation = 1.04
    das.acyc_step, das.fcst_dt = 2, .01
    # A stable point, far from a crossing, avoids any safe-search fixture.
    point = np.array([np.sqrt(72), np.sqrt(72), 27.])
    initial = point[:, None] + np.array([[-.03, -.01, .01, .03],
                                        [-.02, .02, -.01, .01],
                                        [-.01, .01, -.02, .02]])
    history = np.repeat(initial[None], 8, axis=0)
    truth = np.repeat(point[:, None], 40, axis=1)
    kwargs = dict(event_index=0, D_run=.1, seed=1000, x_nature=truth,
                  t_start_series=[10], osse_summary={'t0': 0}, experiment_step=2,
                  position=4, Ta=2, fcst_dt=.01, regime_reference='sign_invariant',
                  ambiguous_regime_policy='continue', numerical_failure_policy='record_failure')
    results = []
    for osse in (history, experiment.reflect(history, 1)):
        result = run_single_cse_with_observation_subset(
            das=copy.deepcopy(das), observed_indices=(2,),
            run_single_cse_core=run_single_cse, osse_Xa_history=osse,
            control_indices=[2], **kwargs)
        results.append(result)
    assert results[0]['n_completed'] == results[1]['n_completed'] == 2
    np.testing.assert_allclose(results[0]['evo_history'], results[1]['evo_history'])
    np.testing.assert_allclose(results[0]['yo_history'], results[1]['yo_history'])
    assert results[0]['yo_history'].shape == (2, 1)
    assert experiment.retention(results[0])['initial_lobe_retained']


@pytest.mark.parametrize('axis,multiplier', [(0, -1), (1, -1), (2, 1)])
def test_real_core_control_branch_under_reflection(axis, multiplier):
    das = da_system()
    das.xdim, das.ydim, das.edim = 3, 1, 4
    das.H, das.R = np.matrix([[0., 0., 1.]]), np.matrix([[2.]])
    das.method = 'EnKF'
    point = np.array([np.sqrt(72), np.sqrt(72), 27.])
    # Two stable members and two members which cross x=0 immediately.
    initial = np.column_stack([point, point + .01, [.01, -2., 20.], [.02, -3., 21.]])
    history = np.repeat(initial[None], 8, axis=0)
    truth = np.repeat(point[:, None], 40, axis=1)
    results = []
    for osse in (history, experiment.reflect(history, 1)):
        result = run_single_cse_with_observation_subset(
            das=copy.deepcopy(das), observed_indices=(2,),
            run_single_cse_core=run_single_cse, osse_Xa_history=osse,
            control_indices=[axis], event_index=0, D_run=.1, seed=1000,
            x_nature=truth, t_start_series=[10], osse_summary={'t0': 0},
            experiment_step=1, position=4, Ta=2, fcst_dt=.01,
            regime_reference='sign_invariant', ambiguous_regime_policy='continue',
            numerical_failure_policy='record_failure')
        assert result['branch_history'] == ['current_safe_control']
        results.append(result)
    a, b = [r['intervention_history'][0]['perturbations'] for r in results]
    assert np.linalg.norm(a) > 0
    np.testing.assert_allclose(b, multiplier * a, atol=1e-14)
    if axis == 2:
        np.testing.assert_array_equal(results[0]['evo_history'], results[1]['evo_history'])


def test_batch_runs_six_arms_and_resumes_without_recomputing(tmp_path, monkeypatch):
    """Exercise orchestration with actual core runs on a small equilibrium case."""
    das = da_system()
    das.xdim, das.ydim, das.edim = 3, 1, 4
    das.H, das.R = np.matrix([[0., 0., 1.]]), np.matrix([[2.]])
    das.method, das.acyc_step, das.fcst_dt = 'EnKF', 2, .01
    point = np.array([np.sqrt(72), np.sqrt(72), 27.])
    history = np.repeat(np.column_stack([point + k * .001 for k in range(4)])[None], 100, axis=0)
    class State:
        def getTrajectory(self):
            return np.repeat(point[:, None], 600, axis=1)
    das.getStateVector = lambda: State()
    inputs = []
    for name in ('init', 'history', 'summary'):
        p = tmp_path / name
        p.write_text(name)
        inputs.append(p)
    monkeypatch.setattr(experiment, 'load_inputs', lambda root: (das, history, {'t0': 0}, inputs))
    monkeypatch.setattr(experiment.core, 'detect_regime_changes',
                        lambda *args, **kwargs: {'t_start_series': [400 + i for i in range(40)]})
    settings = dict(root=tmp_path, output=tmp_path / 'runs', events=(0,), magnitudes=(.1,), cycles=1)
    output, rows = experiment.run_batch(**settings)
    assert len(rows) == 6
    assert {r['lobe_status'] for r in rows} == {'same_consensus', 'mirror_consensus'}
    assert (output / 'manifest.json').exists()
    def forbidden(*args, **kwargs):
        raise AssertionError('A saved arm was recomputed.')
    monkeypatch.setattr(experiment, 'run_single_cse_with_observation_subset', forbidden)
    output2, rows2 = experiment.run_batch(**settings)
    assert output == output2 and rows == rows2

"""Selección de eventos espejo, éxito hasta el último paso y controles comparables."""

from types import SimpleNamespace

import numpy as np
import pytest
import cse_takemasa_symmetry_experiment as experiment


def test_select_requires_every_member_to_be_in_mirror_lobe():
    truth = np.ones((3, 10))
    history = np.ones((10, 3, 3))
    history[1, 0] = [-4, -2, -1]  # Espejo: se incluye.
    history[3, 0] = [-8, -2, 1]   # Media opuesta, pero mixto: se excluye.
    history[5, 0] = [-4, -2, 0]   # Frontera: se excluye.
    history[7, 0] = [1, 2, 3]     # Mismo lóbulo: se excluye.
    selected = experiment.select_mirror_events(truth, history, {'t0': 0}, [2, 4, 6, 8], 1, 1)
    assert selected == [0]


def test_selection_rejects_missing_osse_coverage():
    with pytest.raises(ValueError, match='no cubre'):
        experiment.select_mirror_events(np.ones((3, 10)), np.ones((2, 3, 3)),
                                        {'t0': 0}, [8], 1, 1)


def test_success_checks_final_step_and_numerical_failure():
    result = {'cse_summary': {'requested_num_cycles': 2, 'Ta': 2},
              'evo_history': np.array([[1., 1., 1., 1., -1.]]),
              'yo_history': [0, 0], 'intervention_history': [0, 0]}
    assert not experiment.successful(result)
    result['evo_history'][0, -1] = 1
    assert experiment.successful(result)
    result['numerical_stop_cycle'] = 1
    assert not experiment.successful(result)
    result['numerical_stop_cycle'] = None
    result['yo_history'] = [0]
    assert not experiment.successful(result)


def test_same_events_seed_and_observations_for_all_controls_and_resume(tmp_path, monkeypatch):
    truth = np.ones((3, 10))
    history = -np.ones((10, 3, 3))
    before = history.copy()
    calls = []
    def run(**kwargs):
        calls.append(kwargs)
        return {'cse_summary': {'requested_num_cycles': 1, 'Ta': 1},
                'evo_history': np.ones((3, 2)),
                'yo_history': [0], 'intervention_history': [0]}
    monkeypatch.setattr(experiment, 'run_single_cse_with_observation_subset', run)
    settings = dict(das=SimpleNamespace(acyc_step=1, fcst_dt=.01), truth=truth,
                    history=history, summary={'t0': 0}, starts=[2, 4], events=[0, 1],
                    D=.05, position=1, cycles=1, output=tmp_path)
    rows, output = experiment.run_comparison(**settings)
    assert len(rows) == len(calls) == 6
    for event in [0, 1]:
        group = [c for c in calls if c['event_index'] == event]
        assert [c['control_indices'] for c in group] == [[0], [1], [2]]
        assert all(c['observed_indices'] == (2,) and c['seed'] == 1000 + event
                   and c['regime_reference'] == 'sign_invariant' for c in group)
        assert all(c['osse_Xa_history'] is history and c['x_nature'] is truth for c in group)
    np.testing.assert_array_equal(history, before)
    calls.clear()
    rows2, output2 = experiment.run_comparison(**settings)
    assert rows == rows2 and output == output2 and not calls
    settings['D'] = .1
    _, different_output = experiment.run_comparison(**settings)
    assert different_output != output and len(calls) == 6

"""Paired tests of Takemasa's z-observation / intervention-symmetry prediction.

No controller changes: reuse run_single_cse and the observation-subset adapter.
Reflection is an experimental intervention on the complete OSSE history, never
on the truth. Truth signs are used exclusively for offline classification.
"""

import argparse
import copy
import csv
import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np

import class_cse_qiwen as core
from class_cse_observation_experiment import run_single_cse_with_observation_subset
from class_da_sys import da_system


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / 'outputs/05_cse_qiwen/z_control_z_obs_sign_invariant_qiwen40_batch/results'
OUTPUT = ROOT / 'outputs/05_cse_qiwen/takemasa_z_obs_xyz_interventions'
REFLECTION = np.array([-1., -1., 1.])
PROTOCOL = 'takemasa-symmetry-v1'


def reflect(values, state_axis=0):
    """Apply (x,y,z)->(-x,-y,z) along an explicitly specified state axis."""
    values = np.asarray(values, dtype=float)
    if values.shape[state_axis] != 3:
        raise ValueError('The selected state axis must have length 3.')
    shape = [1] * values.ndim
    shape[state_axis] = 3
    return values * REFLECTION.reshape(shape)


def lobe_diagnostic(ensemble, truth_x):
    """Offline classification: unanimity and mean sign are distinct quantities."""
    ensemble = np.asarray(ensemble, dtype=float)
    if ensemble.ndim != 2 or ensemble.shape[0] != 3:
        raise ValueError('Expected an ensemble with shape (3, members).')
    if not np.isfinite(truth_x) or truth_x == 0 or not np.all(np.isfinite(ensemble)):
        return {'lobe_status': 'undefined', 'mean_lobe_status': 'undefined',
                'mirror_member_fraction': None}
    relative_x = ensemble[0] * np.sign(truth_x)
    if np.all(relative_x > 0):
        status = 'same_consensus'
    elif np.all(relative_x < 0):
        status = 'mirror_consensus'
    else:
        status = 'mixed_or_boundary'
    mean = float(np.mean(relative_x))
    mean_status = 'same' if mean > 0 else 'mirror' if mean < 0 else 'boundary'
    return {'lobe_status': status, 'mean_lobe_status': mean_status,
            'mirror_member_fraction': float(np.mean(relative_x < 0))}


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
            temporary = stream.name
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if temporary and Path(temporary).exists():
            Path(temporary).unlink()


def load_pickle(path):
    with Path(path).open('rb') as stream:
        return pickle.load(stream)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def retention(result):
    """Evaluate every available model step, including the final DA interval.

    Keep the historical core success flag separately: its lobe check runs at
    the start of each cycle, so it can miss a crossing in the final interval.
    """
    n_requested = int(result['cse_summary']['requested_num_cycles'])
    Ta = int(result['cse_summary']['Ta'])
    trajectory = np.asarray(result['evo_history'])
    available = min(len(result['yo_history']), len(result['intervention_history']))
    end = min(available * Ta + 1, trajectory.shape[1])
    x = trajectory[0, :end]
    retained = bool(x.size and np.all(np.isfinite(x)) and np.all(x * x[0] > 0))
    complete = available == n_requested and result.get('numerical_stop_cycle') is None
    return {'initial_lobe_retained': bool(retained and complete),
            'core_success': bool(result['success']),
            'complete': bool(complete), 'completed_da_cycles': int(available)}


def event_diagnostics(result):
    """Only completed interventions; compare the analysis with controlled truth."""
    Ta = int(result['cse_summary']['Ta'])
    rows = []
    for cycle, item in enumerate(result['intervention_history']):
        truth = np.asarray(result['evo_history'])[:, cycle * Ta]
        ensemble = result['Xa_cycle_initial_history'][cycle]
        diag = lobe_diagnostic(ensemble, truth[0])
        meta = item['metadata']
        pairing = 'not_available'
        if item['branch'] == 'current_safe_control':
            forecasts = result['xf_4d_box_history'][cycle]
            sx = forecasts[int(meta['safe_member_index']), 0, 0]
            nx = forecasts[int(meta['shift_member_index']), 0, 0]
            pairing = 'same' if sx * nx > 0 else 'opposite' if sx * nx < 0 else 'boundary'
        rows.append({'event': int(result['event_index']), 'cycle': cycle,
                     'branch': item['branch'], 'controlled': bool(item['controlled']),
                     **diag, 'safe_shift_pair_lobes': pairing})
    return rows


def symmetry_replay(result):
    """Replay the first saved current-safe pair at the identical truth state.

    Reflect BOTH N and S while keeping truth fixed. Compare the actual discrete
    perturbations and short counterfactual trajectories. This tests orientation
    algebra, not the success of an entire closed-loop CSE event.
    Past-safe pairs are skipped because their safe forecast is not saved.
    """
    Ta = int(result['cse_summary']['Ta'])
    params = {'dt': result['cse_summary']['fcst_dt']}
    for cycle, item in enumerate(result['intervention_history']):
        if item['branch'] != 'current_safe_control':
            continue
        meta = item['metadata']
        forecasts = result['xf_4d_box_history'][cycle]
        safe = forecasts[int(meta['safe_member_index'])]
        shift = forecasts[int(meta['shift_member_index'])]
        truth = result['evo_history'][:, cycle * Ta]
        rows = []
        for axis, name in enumerate('xyz'):
            base = core.build_and_apply_perturbation(
                truth, safe, shift, result['D'], Ta, params, control_indices=[axis])
            mirrored = core.build_and_apply_perturbation(
                truth, reflect(safe), reflect(shift), result['D'], Ta,
                params, control_indices=[axis])
            expected = 1 if axis == 2 else -1
            difference = float(np.max(np.abs(mirrored[2] - expected * base[2])))
            rows.append({'event': int(result['event_index']), 'cycle': cycle,
                         'control': name, 'expected_increment_multiplier': expected,
                         'max_increment_symmetry_error': difference,
                         'symmetry_pass': bool(np.allclose(mirrored[2], expected * base[2],
                                                          rtol=1e-12, atol=1e-12)),
                         'same_truth_final_state_difference': float(np.max(np.abs(base[0] - mirrored[0]))),
                         'original_initial_lobe_retained_one_cycle': bool(np.all(
                             np.r_[base[1][:, 0], base[0][0]] * truth[0] > 0)),
                         'reflected_initial_lobe_retained_one_cycle': bool(np.all(
                             np.r_[mirrored[1][:, 0], mirrored[0][0]] * truth[0] > 0))})
        return rows
    return []


def diagnose_saved_baseline(baseline=BASELINE, output=OUTPUT, events=range(40)):
    """Read baseline files once each; do not rerun or overwrite notebook 23."""
    summaries, cycles, replays, missing = [], [], [], []
    for event in events:
        path = Path(baseline) / f'cse_z_obs_z_control_sign_invariant_event_{event:02d}_D0p05_4T0_qiwenevents.pkl'
        if not path.is_file():
            missing.append(event)
            continue
        result = load_pickle(path)
        if result['event_index'] != event or result['control_indices'] != [2]:
            raise ValueError(f'Unexpected baseline metadata: {path}')
        if result.get('observation_metadata', {}).get('observed_indices') != [2]:
            raise ValueError(f'Expected z-only observations: {path}')
        diag = lobe_diagnostic(result['Xa_cycle_initial_history'][0], result['evo_history'][0, 0])
        event_cycles = event_diagnostics(result)
        replay = symmetry_replay(result)
        cycles.extend(event_cycles)
        replays.extend(replay)
        summaries.append({'event': event, **diag, **retention(result),
                          'n_mirror_consensus_control_cycles': sum(
                              r['controlled'] and r['lobe_status'] == 'mirror_consensus'
                              for r in event_cycles),
                          'n_mixed_control_cycles': sum(
                              r['controlled'] and r['lobe_status'] == 'mixed_or_boundary'
                              for r in event_cycles),
                          'symmetry_replay_available': bool(replay)})
        print(f'Baseline diagnostics: event {event:02d}', flush=True)
        del result
    output = Path(output)
    write_csv(output / 'baseline_events.csv', summaries)
    write_csv(output / 'baseline_cycles.csv', cycles)
    write_csv(output / 'symmetry_replay.csv', replays)
    atomic_json(output / 'baseline_coverage.json', {
        'protocol': PROTOCOL, 'events_read': len(summaries), 'missing_events': missing,
        'events_with_replay': len(replays) // 3,
        'all_replay_symmetry_checks_pass': bool(replays and all(r['symmetry_pass'] for r in replays)),
        'scope': 'D=0.05, T=4T0 baseline; one current-safe pair per available event; no inference that x/y must always fail',
    })
    return summaries, cycles, replays


def load_inputs(root=ROOT):
    root = Path(root)
    analysis = root / 'outputs/03_analysis_initialization/z_only_obs/data/x_analysis_init_z_only_obs.pkl'
    osse = root / 'outputs/04_osse/z_only_obs_qiwen40_grid/data'
    paths = [analysis, osse / 'osse_Xa_history.pkl', osse / 'osse_summary.pkl']
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing batch inputs:\n' + '\n'.join(missing)
                                + '\nRun notebooks 12, 13 and 14_run_osse_z_only_obs_qiwen40_grid.ipynb first.')
    das = da_system().load(analysis)
    das.multiplicative_inflation = 1.04
    history = np.asarray(load_pickle(paths[1]), dtype=float)
    summary = load_pickle(paths[2])
    if not (das.xdim == 3 and das.ydim == 1 and np.array_equal(das.H, [[0., 0., 1.]])
            and summary['observed_indices'] == [2] and history.shape[1:] == (3, das.edim)
            and summary['Ta'] == das.acyc_step):
        raise ValueError('Inputs are not the matching z-only DA/OSSE experiment.')
    return das, history, summary, paths


def aggregate(records, output, expected_per_cell):
    """Report actual denominators, including mixed ensembles and missing runs."""
    rows = []
    for D in sorted({r['D'] for r in records}):
        for axis in 'xyz':
            for orientation in ('original', 'reflected'):
                cell = [r for r in records if r['D'] == D and r['control'] == axis
                        and r['orientation'] == orientation]
                for status in ('all', 'same_consensus', 'mirror_consensus', 'mixed_or_boundary', 'undefined'):
                    subset = cell if status == 'all' else [r for r in cell if r['lobe_status'] == status]
                    rows.append({'D': D, 'control': axis, 'orientation': orientation,
                                 'initial_lobe_status': status, 'n': len(subset),
                                 'n_cell': len(cell), 'expected_per_cell': expected_per_cell,
                                 'cell_complete': len(cell) == expected_per_cell,
                                 'n_success': sum(r['initial_lobe_retained'] for r in subset),
                                 'success_fraction': (sum(r['initial_lobe_retained'] for r in subset) / len(subset)
                                                      if subset else ''),
                                 'n_incomplete': sum(not r['complete'] for r in subset)})
    write_csv(Path(output) / 'closed_loop_summary.csv', rows)
    pairs = []
    for D in sorted({r['D'] for r in records}):
        for event in sorted({r['event'] for r in records}):
            for orientation in ('original', 'reflected'):
                cell = {r['control']: r for r in records if r['D'] == D
                        and r['event'] == event and r['orientation'] == orientation}
                if set(cell) == set('xyz'):
                    pairs.append({'D': D, 'event': event, 'orientation': orientation,
                                  'initial_lobe_status': cell['z']['lobe_status'],
                                  **{f'{k}_success': cell[k]['initial_lobe_retained'] for k in 'xyz'}})
    write_csv(Path(output) / 'paired_xyz_outcomes.csv', pairs)
    return rows


def run_batch(root=ROOT, output=OUTPUT, events=range(40), magnitudes=(0.05, 0.1, 0.2),
              cycles=1000, multiple=4.0):
    """Six paired arms per event/D: x,y,z control × original/reflected OSSE.

    Entire OSSE histories are reflected consistently, including past-safe
    candidates. The truth is identical in all arms. Mixed initial ensembles
    stay mixed and are never relabelled as mirror-consensus cases. This is a
    controlled symmetry intervention, not an independently rerun OSSE.
    """
    events = tuple(events)
    magnitudes = tuple(float(d) for d in magnitudes)
    if not events or len(set(events)) != len(events) or any(e < 0 or e >= 40 for e in events):
        raise ValueError('Choose distinct original Qiwen event indices 0..39.')
    if cycles < 1 or not np.isfinite(multiple) or multiple <= 0 or not magnitudes or any(not np.isfinite(d) or d <= 0 for d in magnitudes):
        raise ValueError('Positive cycles, horizon and magnitudes required.')
    if len(set(magnitudes)) != len(magnitudes):
        raise ValueError('Duplicate magnitudes are not allowed.')
    das, history, osse_summary, input_paths = load_inputs(root)
    truth = np.asarray(das.getStateVector().getTrajectory(), dtype=float)
    position = int(np.ceil(75.1 * multiple))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    detected = core.detect_regime_changes(truth, output, position=position,
                                          output_filename='qiwen_event_selection.pkl',
                                          event_selection='qiwen', verbose=False)
    starts = [int(t) for t in detected['t_start_series'][:40]]
    if len(starts) != 40:
        raise ValueError('The nature run must contain the first 40 Qiwen events.')
    signatures = {p.name: sha256_file(p) for p in input_paths}
    for filename in ('class_cse_qiwen.py', 'class_cse_observation_experiment.py',
                     'class_Lorenz63.py', 'class_da_sys.py', Path(__file__).name):
        signatures[filename] = sha256_file(ROOT / filename)
    import scipy
    config = {'protocol': PROTOCOL, 'events': list(events), 'magnitudes': list(magnitudes),
              'cycles': cycles, 'multiple': multiple, 'input_and_code_sha256': signatures}
    config['numerical_versions'] = {'numpy': np.__version__, 'scipy': scipy.__version__}
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    output = output / f'closed_loop_{run_id}'
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'manifest.json', config)
    reflected = reflect(history, state_axis=1)
    records = []
    for D in magnitudes:
        for event in events:
            t0 = ((starts[event] - position) // das.acyc_step) * das.acyc_step
            index = (t0 - int(osse_summary['t0'])) // das.acyc_step
            if not (0 <= index < len(history) and int(osse_summary['t0']) + index * das.acyc_step == t0):
                raise ValueError(f'OSSE history does not cover event {event}.')
            for orientation, osse in (('original', history), ('reflected', reflected)):
                initial = lobe_diagnostic(osse[index], truth[0, t0])
                for axis, name in enumerate('xyz'):
                    path = output / f'event_{event:02d}_D{D:g}_{orientation}_{name}.json'
                    if path.is_file():
                        record = json.loads(path.read_text())
                        expected = {'run_id': run_id, 'event': event, 'D': D,
                                    'control': name, 'orientation': orientation, 'seed': 1000 + event}
                        if any(record.get(k) != v for k, v in expected.items()):
                            raise ValueError(f'Invalid checkpoint: {path}')
                    else:
                        result = run_single_cse_with_observation_subset(
                            das=copy.deepcopy(das), observed_indices=(2,),
                            run_single_cse_core=core.run_single_cse,
                            event_index=event, D_run=D, seed=1000 + event,
                            x_nature=truth, t_start_series=starts, osse_Xa_history=osse,
                            osse_summary=osse_summary, experiment_step=cycles,
                            position=position, Ta=das.acyc_step, fcst_dt=das.fcst_dt,
                            path_figures=None, total_events=40,
                            regime_reference='sign_invariant', candidate_pool='full',
                            control_indices=[axis], T_0=75.1, multiple_number=multiple,
                            ambiguous_regime_policy='continue', numerical_failure_policy='record_failure')
                        diagnostic_rows = event_diagnostics(result)
                        # Do not keep full forecast cubes: only compact diagnostics.
                        write_csv(path.with_suffix('.cycles.csv'), diagnostic_rows)
                        record = {'run_id': run_id, 'event': event, 'D': D,
                                  'control': name, 'orientation': orientation, **initial,
                                  **retention(result), 'control_ratio': float(result['control_ratio']),
                                  'failure_reason': result['failure_reason'],
                                  'numerical_stop_reason': result.get('numerical_stop_reason'),
                                  'seed': 1000 + event}
                        atomic_json(path, record)
                        del result
                    records.append(record)
                    aggregate(records, output, len(events))
                    print(f'{len(records)}/{len(events)*len(magnitudes)*6}: {path.name}', flush=True)
    return output, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('diagnose', 'batch'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--events', type=int, nargs='+', default=list(range(40)))
    parser.add_argument('--D', type=float, nargs='+', default=[0.05, 0.1, 0.2])
    parser.add_argument('--cycles', type=int, default=1000)
    args = parser.parse_args()
    if args.mode == 'diagnose':
        diagnose_saved_baseline(args.root / BASELINE.relative_to(ROOT), args.output, args.events)
    else:
        run_batch(args.root, args.output, args.events, args.D, args.cycles)


if __name__ == '__main__':
    main()

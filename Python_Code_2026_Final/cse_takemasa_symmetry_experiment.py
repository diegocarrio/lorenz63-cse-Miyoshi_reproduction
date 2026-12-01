"""Test directo de Takemasa: observar z y controlar x, y o z en eventos espejo."""

import copy
import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import class_cse_qiwen as cse
from class_cse_observation_experiment import run_single_cse_with_observation_subset
from class_da_sys import da_system

ROOT = Path(__file__).resolve().parent


def load_inputs():
    """Los mismos datos z-only que utiliza el notebook 23."""
    analysis = ROOT / 'outputs/03_analysis_initialization/z_only_obs/data/x_analysis_init_z_only_obs.pkl'
    osse = ROOT / 'outputs/04_osse/z_only_obs_qiwen40_grid/data'
    paths = [analysis, osse / 'osse_Xa_history.pkl', osse / 'osse_summary.pkl']
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('Faltan archivos:\n' + '\n'.join(missing)
                               + '\nPreparar notebooks 1, 12, 13 y 14_run_osse_z_only_obs_qiwen40_grid.ipynb.')
    das = da_system().load(analysis)
    das.multiplicative_inflation = 1.04
    with paths[1].open('rb') as stream:
        history = np.asarray(pickle.load(stream), dtype=float)
    with paths[2].open('rb') as stream:
        summary = pickle.load(stream)
    if not (das.xdim == 3 and das.ydim == 1 and np.array_equal(das.H, [[0., 0., 1.]])
            and summary['observed_indices'] == [2] and history.shape[1:] == (3, das.edim)
            and summary['Ta'] == das.acyc_step):
        raise ValueError('Los archivos deben corresponder al OSSE con observaciones solo de z.')
    return das, history, summary, paths


def select_mirror_events(truth, history, summary, starts, position, Ta):
    """Seleccionar, antes del control, ensembles ENTEROS en el lóbulo opuesto.

    La verdad se usa solo para seleccionar el grupo experimental. No se pasa
    su signo al controlador. No se reflejan ni se modifican los análisis.
    """
    selected = []
    for event, start in enumerate(starts):
        t0 = ((start - position) // Ta) * Ta
        index = (t0 - int(summary['t0'])) // Ta
        if not (0 <= index < len(history) and int(summary['t0']) + index * Ta == t0):
            raise ValueError(f'El OSSE no cubre el evento {event}.')
        x_members = history[index, 0, :]
        if np.all(np.isfinite(x_members)) and np.all(x_members * truth[0, t0] < 0):
            selected.append(event)
    return selected


def successful(result):
    """Éxito: completar todos los ciclos sin abandonar el lóbulo inicial."""
    cycles = int(result['cse_summary']['requested_num_cycles'])
    Ta = int(result['cse_summary']['Ta'])
    if (len(result['yo_history']) != cycles
            or len(result['intervention_history']) != cycles
            or result.get('numerical_stop_cycle') is not None):
        return False
    x = np.asarray(result['evo_history'])[0, :cycles * Ta + 1]
    return bool(len(x) == cycles * Ta + 1 and np.all(np.isfinite(x)) and np.all(x * x[0] > 0))


def run_comparison(das, truth, history, summary, starts, events, D, position,
                   cycles, output, input_paths=()):
    """Los mismos eventos, semillas y parámetros; solo cambia control_indices.

    Se guarda un JSON pequeño por ejecución para poder reanudar el cálculo.
    El identificador evita reutilizar resultados de otros parámetros o códigos.
    """
    if not events:
        raise ValueError('No hay eventos con todo el análisis en el lóbulo espejo.')
    if not np.isfinite(D) or D <= 0 or cycles < 1:
        raise ValueError('D y el número de ciclos deben ser positivos.')
    if select_mirror_events(truth, history, summary, starts, position, das.acyc_step) != list(events):
        raise ValueError('Los eventos deben ser exactamente los seleccionados en el paso 2.')
    config = {'D': float(D), 'position': int(position), 'cycles': int(cycles), 'events': list(events)}
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    files = list(input_paths) + [Path(__file__), ROOT / 'class_cse_qiwen.py',
                                ROOT / 'class_cse_observation_experiment.py',
                                ROOT / 'class_Lorenz63.py', ROOT / 'class_da_sys.py']
    for path in files:
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
    output = Path(output) / digest.hexdigest()[:12]
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for event in events:
        for axis, name in enumerate('xyz'):
            path = output / f'event_{event:02d}_control_{name}.json'
            if path.is_file():
                row = json.loads(path.read_text())
                if row['event'] != event or row['control'] != name:
                    raise ValueError(f'Resultado guardado incorrecto: {path}')
            else:
                result = run_single_cse_with_observation_subset(
                    das=copy.deepcopy(das), observed_indices=(2,),
                    run_single_cse_core=cse.run_single_cse,
                    event_index=event, D_run=D, seed=1000 + event,
                    x_nature=truth, t_start_series=starts, osse_Xa_history=history,
                    osse_summary=summary, experiment_step=cycles,
                    position=position, Ta=das.acyc_step, fcst_dt=das.fcst_dt,
                    path_figures=None, total_events=40,
                    regime_reference='sign_invariant', candidate_pool='full',
                    control_indices=[axis], T_0=75.1, multiple_number=4.0,
                    ambiguous_regime_policy='continue', numerical_failure_policy='record_failure')
                row = {'event': int(event), 'control': name, 'success': successful(result),
                       'numerical_failure': result.get('numerical_stop_cycle') is not None}
                with tempfile.NamedTemporaryFile(mode='w', dir=output, delete=False) as stream:
                    json.dump(row, stream, indent=2)
                    temporary = stream.name
                os.replace(temporary, path)
                del result
            rows.append(row)
            print(f'Evento {event:02d}, control {name}: éxito={row["success"]}', flush=True)
    return rows, output

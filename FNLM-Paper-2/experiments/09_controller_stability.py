"""Investigate why accurate probe identification may still produce poor cancellation."""
from pathlib import Path
from importlib import import_module
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fnlm import SECONDARY, observe, acoustic_control
from reporting import record, finish, RESULTS

identify = import_module('06_identify_acoustic_path').identify

# ============================================================
# Experiment 09 — normalized step size during controller start-up
# ============================================================
# Small leading coefficients from identification can make the first filtered
# reference very small. Normalizing by that energy alone can produce a
# large first weight change. Test a practical floor alongside the old rule.
FLOORS = [0.0, 0.01, 0.10]
STEP_SIZES = [0.02, 0.08, 0.20]
PLANTS = {
    'nominal': SECONDARY,
    'extra_delay': np.r_[0., 0., SECONDARY]
}

def evaluate_calibration(rows, name, plant, repeat, plant_id):
    probe_rng = np.random.default_rng([109, plant_id, repeat])
    estimate = identify(probe_rng, plant, 1024)
    observation = observe([209, plant_id, repeat], 8, 'matched', -6)
    condition = f'{name}/{repeat:02}'

    # The optional floor is calibrated from the reference-only prefix.
    # All methods see the same reference and an identical actuator limit.
    for step in STEP_SIZES:
        for floor in FLOORS:
            controlled = acoustic_control(
                observation,
                step=step,
                secondary=plant,
                estimate=estimate,
                limit=3.,
                power_floor_fraction=floor
            )
            method = f'step_{step:.2f}_floor_{floor:.2f}'
            record(rows, observation, controlled, condition, method)

def main():
    rows = []
    for plant_id, (name, plant) in enumerate(PLANTS.items()):
        for repeat in range(10):
            evaluate_calibration(rows, name, plant, repeat, plant_id)

    frame = finish(rows, '09')
    frame['plant'] = frame.condition.str.split('/').str[0]
    # The calibration is shared by its eight signal pairs. Give every
    # independently estimated plant model the same weight in the summary.
    calibration = frame.groupby(
        ['plant','method','condition']
    ).product_snr_db.median()
    summary = calibration.groupby(['plant','method']).agg(['median','min','max'])
    summary.to_csv(RESULTS/'09_stability.csv')
    print('EXPERIMENT 09 — Median product SNR per independent calibration')
    print(summary.round(3).to_string())

if __name__=='__main__':
    main()

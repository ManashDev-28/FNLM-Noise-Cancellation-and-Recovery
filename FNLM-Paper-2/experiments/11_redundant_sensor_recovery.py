"""Can the FNLM survive destruction of a primary carrier if a backup sensor survives?"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fnlm import FS, SAMPLES, WARMUP, TIME, observe, projection, mix, gain
from reporting import RESULTS

# ============================================================
# Experiment 11 — recoverability with an independent measurement
# ============================================================
# These scenes are different from an ANC reference. A backup sensor must
# deliberately observe the desired signal. An ideal noise reference contains
# no desired carrier and cannot replace an erased primary channel.
SCENES = [
    'primary_only_erased',
    'calibrated_backup',
    'uncorrected_backup_delay',
    'backup_gain_change',
    'backup_replaced',
    'common_erasure'
]
TRIALS = 96
BACKUP_GAIN = 0.7
DELAY_SAMPLES = 3

def make_backup(observation, rng, scene):
    source = observation.clean[:, 0]
    # The simulation stores DELAY_SAMPLES of post-roll from a delayed
    # backup, so compensating its known latency preserves all 1000 samples.
    delayed = np.pad(source, ((0, 0), (DELAY_SAMPLES, 0)))
    measurement = BACKUP_GAIN * delayed
    measurement += rng.normal(0, 0.5, size=measurement.shape)
    if scene == 'backup_gain_change':
        measurement *= 0.5
    if scene == 'backup_replaced':
        f = rng.uniform(150, 550, (TRIALS, 1))
        phase = rng.uniform(0, 2*np.pi, (TRIALS, 1))
        measurement[:, DELAY_SAMPLES:] = BACKUP_GAIN * gain(f) * np.cos(
            2*np.pi*f*TIME+phase)
    return measurement

def main():
    rows = []
    for index, scene in enumerate(SCENES):
        observation = observe([111, index], TRIALS, 'independent', 0)
        rng = np.random.default_rng([411, index])
        remaining = observation.primary[..., WARMUP:].copy()
        remaining[:, 0] = 0
        valid = np.ones(remaining.shape, dtype=bool)
        valid[:, 0] = False
        if scene not in ['primary_only_erased', 'common_erasure']:
            backup = make_backup(observation, rng, scene)
            offset = 0 if scene == 'uncorrected_backup_delay' else DELAY_SAMPLES
            remaining[:, 0] = backup[:, offset:offset+SAMPLES] / BACKUP_GAIN
            valid[:, 0] = True
        if scene == 'common_erasure':
            remaining[:] = 0
            valid[:] = False
        reconstruction, frequencies = projection(remaining, valid)
        expected_product = mix(observation.clean)
        actual_product = mix(reconstruction)
        relative = abs(frequencies-observation.frequencies)
        for trial in range(TRIALS):
            reported = bool(np.isfinite(relative[trial]).all())
            error_power = np.mean((actual_product[trial]-expected_product[trial])**2)
            source_power = np.mean(expected_product[trial]**2)
            rows.append(dict(
                condition=scene,
                trial=trial,
                reported=reported,
                both_within_2hz=reported and relative[trial].max() <= 2,
                product_snr_db=10*np.log10(source_power/max(error_power, 1e-30))
            ))
    data = pd.DataFrame(rows)
    data.to_csv(RESULTS/'11_trials.csv.gz', index=False)
    summary = data.groupby('condition').agg(
        n=('trial','size'), reported=('reported','sum'),
        both_within_2hz=('both_within_2hz','sum'), median_snr=('product_snr_db','median')
    )
    summary.to_csv(RESULTS/'11_summary.csv')
    print('EXPERIMENT 11 — Backup sensing after complete primary outage')
    print(summary.round(3).to_string())

if __name__ == '__main__':
    main()

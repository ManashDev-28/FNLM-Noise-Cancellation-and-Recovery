"""Examine earphone-style active noise control at each FNLM input.

The controlled input is the signal at a simulated error microphone. The primary
input includes both the wanted carrier and an interferer. The actuator contributes
a second pressure waveform after propagation through the acoustic secondary path.
All methods below use identical noisy measurements within each trial.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fnlm import (
    WARMUP, SECONDARY, observe, acoustic_control, bandpass, projection
)
from reporting import RESULTS, finish, record

# ============================================================
# Experimental configuration
# ============================================================
SCENES = [
    'matched',
    'independent',
    'late_reference',
    'leak',
    'path_change'
]
INPUT_SNR_DB = -6
TRIALS = 64
SEED = 103

def evaluate_controller_variants(observation):
    """Change adaptation or acoustic paths independently where indicated."""
    raw = observation.primary[..., WARMUP:]
    online = acoustic_control(observation)
    frozen = acoustic_control(observation, adaptive=False)

    # This limited, correctly specified control lets us compare a wrong
    # secondary path at the SAME actuator range. Stronger clipping is separate.
    correctly_modelled_limited = acoustic_control(observation, limit=3.)
    missing_delay = acoustic_control(
        observation,
        estimate=np.array([1.]),
        limit=3.
    )
    delayed_plant = acoustic_control(
        observation,
        secondary=np.r_[0., SECONDARY],
        limit=3.
    )
    clipped = acoustic_control(observation, limit=.7)

    variants = {
        'off': raw,
        'frozen': frozen,
        'adaptive': online,
        'correct_secondary_limited': correctly_modelled_limited,
        'omit_secondary_model_limited': missing_delay,
        'actuator_limit': clipped,
        'extra_plant_delay_limited': delayed_plant,
        'adaptive_bandpass': bandpass(online),
        'adaptive_tone_fit': projection(online)[0],
        'frozen_tone_fit': projection(frozen)[0]
    }
    return variants

def error_sensor_diagnostics(observation, controlled, label, mode):
    """Score acoustic attenuation before FNLM multiplication.

    Truth is used by this scorer only. Subtracting the clean target at the
    scorer reveals the disturbance. The pressure added by the actuator is
    controlled minus primary. A negative normalized inner product with the
    primary disturbance indicates that the actuator opposes that disturbance.
    """
    raw = observation.primary[..., WARMUP:]
    nuisance = raw - observation.clean
    residual = controlled - observation.clean
    anti_noise = controlled - raw
    rows = []
    windows = {
        'first_20_ms': slice(0, 200),
        'last_20_ms': slice(800, 1000),
        'full_100_ms': slice(0, 1000)
    }
    for window, region in windows.items():
        primary_noise = nuisance[..., region]
        error_noise = residual[..., region]
        actuator_pressure = anti_noise[..., region]
        energy_in = np.sum(primary_noise**2, axis=-1)
        energy_out = np.sum(error_noise**2, axis=-1)
        energy_anti = np.sum(actuator_pressure**2, axis=-1)
        attenuation = 10 * np.log10(energy_in / np.maximum(energy_out, 1e-30))
        alignment = np.sum(primary_noise * actuator_pressure, axis=-1)
        alignment /= np.maximum(np.sqrt(energy_in * energy_anti), 1e-30)
        for trial in range(len(raw)):
            # A trial has two channels. Store both, with the trial identifier
            # intact so subsequent paired analyses can retain the clustering.
            for channel in range(2):
                rows.append({
                    'scene': label,
                    'mode': mode,
                    'trial': trial,
                    'channel': channel + 1,
                    'window': window,
                    'attenuation_db': attenuation[trial, channel],
                    'anti_noise_alignment': alignment[trial, channel]
                })
    return rows

def main():
    product_rows = []
    sensor_rows = []
    for index, scene in enumerate(SCENES):
        observation = observe(
            [SEED, index],
            TRIALS,
            scene,
            INPUT_SNR_DB
        )
        variants = evaluate_controller_variants(observation)
        for method, inputs in variants.items():
            # Apply the original waveform product before calculating FNLM error.
            record(product_rows, observation, inputs, scene, method)
        for mode in ['adaptive', 'frozen', 'correct_secondary_limited',
                     'omit_secondary_model_limited', 'extra_plant_delay_limited']:
            sensor_rows.extend(
                error_sensor_diagnostics(observation, variants[mode], scene, mode)
            )
    print('EXPERIMENT 03 — Reference microphone, actuator and error microphone')
    finish(product_rows, '03')
    sensor = pd.DataFrame(sensor_rows)
    sensor.to_csv(RESULTS/'03_sensor_trials.csv.gz', index=False)
    summary = sensor.groupby(['scene', 'mode', 'window']).agg(
        median_attenuation_db=('attenuation_db', 'median'),
        median_anti_noise_alignment=('anti_noise_alignment', 'median')
    )
    summary.to_csv(RESULTS/'03_sensor_summary.csv')
    print(summary.loc['matched'].round(3).to_string())

if __name__ == '__main__':
    main()

"""Should a reconstructed FNLM input be released after severe sensor loss?"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fnlm import SAMPLES, WARMUP, observe, projection, mix
from reporting import RESULTS

# ============================================================
# Experiment 10 — verify regeneration on withheld measurements
# ============================================================
# One tone per physical input is assumed by the fit. It may still return
# a frequency from pure noise. Reserve disjoint observed samples to test
# predictive error before accepting a reconstructed product.
SCENES = ['intact', 'random_half', 'center_half', 'ninety_percent_loss',
          'one_input_absent', 'both_absent', 'complete_loss', 'replacement']
COUNTS = {'calibration': 48, 'test': 96}

def create_trial_set(split, scenario, index):
    seed = 110 if split == 'calibration' else 910
    count = COUNTS[split]
    observation = observe([seed, index], count, 'independent', 0)
    rng = np.random.default_rng([seed, 510, index])
    values = observation.primary[..., WARMUP:].copy()
    valid = np.ones_like(values, dtype=bool)
    if scenario == 'random_half':
        valid = rng.random(values.shape) >= .50
    elif scenario == 'center_half':
        valid[..., 250:750] = False
    elif scenario == 'ninety_percent_loss':
        valid = rng.random(values.shape) >= .90
    elif scenario == 'complete_loss':
        valid[:] = False
    elif scenario in ['one_input_absent', 'both_absent', 'replacement']:
        values[:, 0] -= observation.clean[:, 0]
        if scenario == 'both_absent':
            values[:, 1] -= observation.clean[:, 1]
        elif scenario == 'replacement':
            # Source identity control: another valid-looking tone occupies
            # the missing input. Its random frequency is unknown to the fit.
            other = observe([seed, 777, index], count, 'matched', 0)
            values[:, 0] += other.clean[:, 0]
    return observation, values, valid, rng

def validate_inputs(values, valid, rng):
    training = valid & (rng.random(values.shape) < .65)
    validation = valid & ~training
    prediction, frequency = projection(values, training)
    error_energy = np.sum(np.where(validation, (values-prediction)**2, 0), axis=-1)
    raw_energy = np.sum(np.where(validation, values**2, 0), axis=-1)
    improvement = 1 - error_energy / np.maximum(raw_energy, 1e-12)
    sufficient = (validation.sum(axis=-1) >= 12) & np.isfinite(frequency)
    improvement[~sufficient] = -np.inf
    # A product requires evidence for BOTH input channels.
    return improvement.min(axis=1)

def main():
    all_rows = []
    threshold = None
    for split, count in COUNTS.items():
        rows = []
        for index, scenario in enumerate(SCENES):
            obs, values, valid, rng = create_trial_set(split, scenario, index)
            quality = validate_inputs(values, valid, rng)
            restored, frequency = projection(values, valid)
            truth = mix(obs.clean)
            estimate = mix(restored)
            snr = 10*np.log10(np.mean(truth**2, axis=1) /
                              np.maximum(np.mean((truth-estimate)**2, axis=1), 1e-30))
            identifiable = scenario in SCENES[:4]
            for trial in range(count):
                accurate = np.all(abs(frequency[trial]-obs.frequencies[trial]) <= 2)
                rows.append(dict(split=split, scenario=scenario, trial=trial,
                                 quality=quality[trial], identifiable=identifiable,
                                 recovered=bool(identifiable and accurate),
                                 candidate_snr_db=snr[trial]))
        table = pd.DataFrame(rows)
        if split == 'calibration':
            null = table[table.scenario.isin(['one_input_absent','both_absent'])]
            threshold = float(np.quantile(null.quality, .95))
        table['accepted'] = table.quality > threshold
        table['correct_release'] = table.accepted & table.recovered
        table['false_release'] = table.accepted & ~table.recovered
        all_rows.append(table)
    data = pd.concat(all_rows, ignore_index=True)
    data.to_csv(RESULTS/'10_trials.csv.gz', index=False)
    summary = data[data.split == 'test'].groupby('scenario').agg(
        trials=('trial','size'), accepted=('accepted','sum'),
        released_correct=('correct_release','sum'), released_wrong=('false_release','sum'))
    summary['calibrated_threshold'] = threshold
    summary.to_csv(RESULTS/'10_summary.csv')
    print('EXPERIMENT 10 — Independent checks on surviving samples')
    print(summary.to_string())

if __name__ == '__main__':
    main()

"""Measure FNLM recovery when a known sensor outage removes waveform samples."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fnlm import FS,TIME,WARMUP,SAMPLES,observe,projection,gain
from reporting import RESULTS,record,finish

# ============================================================
# Experiment 04 — damaged measurements and the absence of evidence
# ============================================================
TRIALS=64
FRACTIONS=[0,.25,.50,.75,.90,.97,1.]

def interpolate_rows(x,valid):
    out=np.zeros_like(x)
    samples=np.arange(SAMPLES)
    for trial in range(len(x)):
        for ch in range(2):
            keep=valid[trial,ch]
            if keep.any():
                out[trial,ch]=np.interp(samples,samples[keep],x[trial,ch,keep])
    return out

def main():
    rows=[]
    evidence=[]
    for k,kind in enumerate(['center_gap','random_loss','new_pitch_in_gap']):
        obs=observe([104,k],TRIALS,'independent',0)
        rng=np.random.default_rng([404,k])
        noise=obs.primary[...,WARMUP:]-obs.clean
        original=obs.clean.copy()
        for frac in FRACTIONS:
            valid=np.ones(original.shape,dtype=bool)
            lost=round(SAMPLES*frac)
            if kind=='random_loss':
                for row in valid.reshape(-1,SAMPLES):
                    row[rng.permutation(SAMPLES)[:lost]]=False
            else:
                start=(SAMPLES-lost)//2
                valid[...,start:start+lost]=False
            truth=original.copy()
            if kind=='new_pitch_in_gap' and lost:
                # A second, never observed waveform in exactly the missing interval.
                # Both hypotheses produce identical sensor data and validity flags.
                for ch in range(2):
                    alternative=gain(obs.frequencies[:,ch,None])*np.cos(
                        2*np.pi*(obs.frequencies[:,ch,None]+45)*TIME+1.3)
                    truth[:,ch]=np.where(valid[:,ch],truth[:,ch],alternative)
            obs.clean=truth
            observed=np.where(valid,truth+noise,0)
            fit,freq=projection(observed,valid)
            label=f'{kind}/{frac:.2f}'
            for method,value in [('zero_fill',observed),('linear_interp',interpolate_rows(observed,valid)),
                                 ('masked_tone_fit',fit)]:
                record(rows,obs,value,label,method)
            # For the changed-pitch experiment, reference labels below apply only
            # to the observed section. Gap reconstruction is scored separately.
            holes=~valid
            for t in range(TRIALS):
                region=holes[t]
                gap_mse=np.mean((truth[t][region]-fit[t][region])**2) if region.any() else np.nan
                evidence.append(dict(condition=label,trial=t,reported=np.isfinite(freq[t]).all(),
                                     observed_samples=int(valid[t,0].sum()),gap_mse=gap_mse))
    pd.DataFrame(evidence).to_csv(RESULTS/'04_evidence.csv',index=False)
    print('EXPERIMENT 04 — Conditional regeneration with a known validity mask')
    finish(rows,'04')

if __name__=='__main__':main()

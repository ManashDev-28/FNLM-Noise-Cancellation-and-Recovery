"""Reproduce Paper 1 Experiment 34 before changing the input processing chain."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fnlm import carriers, mix, gain, sum_amplitude
from reporting import RESULTS

# ============================================================
# Experiment 01 — original gain law and amplitude readout
# ============================================================
PAIRS=np.array([(125,225),(175,275),(225,325),(275,375),
                (325,425),(375,475),(425,525),(475,575)])
STANDARD_DEVIATIONS=[0,.01,.05,.1,.2,.5,1,2,5]
REPETITIONS=100

def main():
    # RandomState reproduces the original np.random.seed(42) draw order:
    # noise level, repetition, pair, input channel, sample.
    rng=np.random.RandomState(42)
    clean=carriers(PAIRS,np.zeros_like(PAIRS))
    target=.5*np.prod(gain(PAIRS),axis=1)
    rows=[]
    for noise_std in STANDARD_DEVIATIONS:
        for repeat in range(REPETITIONS):
            measurements=clean+rng.normal(0,noise_std,size=clean.shape)
            product=mix(measurements)
            measured=sum_amplitude(product,PAIRS)
            for j,(actual,expected) in enumerate(zip(measured,target)):
                rows.append(dict(noise_std=noise_std,repeat=repeat,
                                 f1=PAIRS[j,0],f2=PAIRS[j,1],expected=expected,
                                 measured=actual,error=abs(expected-actual),
                                 success=abs(expected-actual)<.05*expected))
    trials=pd.DataFrame(rows)
    trials.to_csv(RESULTS/'01_trials.csv.gz',index=False)
    groups=trials.groupby('noise_std')
    summary=groups.agg(n=('error','size'),mae=('error','mean'),
                       rmse=('error',lambda x:np.sqrt(np.mean(x**2))),
                       pass_pct=('success',lambda x:100*x.mean()))
    summary['relative_error_pct']=100*summary.mae/target.mean()
    summary.to_csv(RESULTS/'01_summary.csv')
    print('EXPERIMENT 01 — Reproduction of Experiment 34')
    print(summary.round(6).to_string())
    assert summary.loc[0,'mae']<1e-12

if __name__=='__main__':main()

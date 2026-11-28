"""Fit the actuator-to-error-microphone impulse response from an independent probe."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from numpy.lib.stride_tricks import sliding_window_view
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fnlm import SECONDARY,WARMUP,observe,acoustic_control
from reporting import RESULTS,record,finish

# ============================================================
# Experiment 06 — secondary-path identification without target data
# ============================================================
PROBE_LENGTHS=[16,64,256,1024]
PLANTS={'nominal':SECONDARY,'extra_delay':np.r_[0.,0.,SECONDARY],
        'reflection':np.r_[SECONDARY,0.,0.,-.30]}
REPLICATES=12
PAIRS_PER_CALIBRATION=6

def identify(rng,plant,n):
    drive=rng.normal(0,1,n)
    microphone=lfilter(plant,[1.],drive)+rng.normal(0,.30,n)
    taps=8
    design=sliding_window_view(np.pad(drive,(taps-1,0)),taps)[:,::-1]
    return np.linalg.solve(design.T@design+.01*np.eye(taps),design.T@microphone)

def main():
    rows=[]
    fits=[]
    for j,(plant_name,plant) in enumerate(PLANTS.items()):
        for repeat in range(REPLICATES):
            obs=observe([106,j,repeat],PAIRS_PER_CALIBRATION,'matched',-6)
            label=f'{plant_name}/{repeat:02}'
            # Same physical simulated plant for raw, nominal, ideal and
            # probe-estimated models. Limit actuator range to +/- 3 units.
            record(rows,obs,obs.primary[...,WARMUP:],label,'off')
            for name,est in [('nominal_model',SECONDARY),('known_plant',plant)]:
                result=acoustic_control(obs,secondary=plant,estimate=est,limit=3.)
                record(rows,obs,result,label,name)
            for length in PROBE_LENGTHS:
                rng=np.random.default_rng([406,j,repeat,length])
                estimate=identify(rng,plant,length)
                actual=np.pad(plant,(0,len(estimate)-len(plant)))
                fits.append(dict(plant=plant_name,repeat=repeat,length=length,
                                 coefficient_rmse=np.sqrt(np.mean((estimate-actual)**2))))
                result=acoustic_control(obs,secondary=plant,estimate=estimate,limit=3.)
                record(rows,obs,result,label,f'probe_{length}')
    frame=finish(rows,'06')
    frame['plant']=frame.condition.str.split('/').str[0]
    pooled=frame.groupby(['plant','method']).product_snr_db.median()
    pooled.to_csv(RESULTS/'06_plant_results.csv')
    pd.DataFrame(fits).to_csv(RESULTS/'06_identification.csv',index=False)
    print(pooled.unstack().round(2))

if __name__=='__main__':main()

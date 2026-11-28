"""Decide, channel by channel, whether cancellation preserves the carrier."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import signal
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fnlm import FS,SAMPLES,WARMUP,observe,acoustic_control,projection,score
from reporting import RESULTS,record,finish

# ============================================================
# Experiment 08 — select a guarded correction using measured data
# ============================================================
SCENES=['matched','independent','late_reference','leak','impulses','path_change']
NOISE_DB=[-12,0]
THRESHOLDS=[.10,.25,.50]
SPLITS=[('development',108,24),('test',908,64)]

def rms(x):
    return np.sqrt(np.mean(x*x,axis=-1))

def make_choices(obs):
    raw=obs.primary[...,WARMUP:]
    filtered=acoustic_control(obs,adaptive=False)
    raw_fit,_=projection(raw)
    filtered_fit,_=projection(filtered)
    # A fitted amplitude ratio is observable. A large reduction in target
    # amplitude suggests leakage, while increased residual power suggests
    # a poor noise path. Both checks are per input, before multiplication.
    ratio=rms(filtered_fit)/np.maximum(rms(raw_fit),1e-12)
    residual_improves=rms(filtered-filtered_fit)<.90*rms(raw-raw_fit)
    return raw_fit,filtered_fit,ratio,residual_improves

def main():
    selected=None
    for split,seed,trials in SPLITS:
        rows=[]
        decisions=[]
        for j,scene in enumerate(SCENES):
            for k,db in enumerate(NOISE_DB):
                obs=observe([seed,j,k],trials,scene,db)
                raw,filtered,ratio,improves=make_choices(obs)
                condition=f'{scene}/{db}dB'
                record(rows,obs,raw,condition,'raw_fit')
                record(rows,obs,filtered,condition,'always_cancel')
                for tol in THRESHOLDS:
                    use=improves & (abs(ratio-1)<=tol)
                    estimate=np.where(use[...,None],filtered,raw)
                    name=f'guard_{tol:.2f}'
                    record(rows,obs,estimate,condition,name)
                    decisions.append(dict(condition=condition,method=name,
                                          enabled_inputs=int(use.sum()),total_inputs=use.size))
        data=finish(rows,'08_'+split)
        pd.DataFrame(decisions).to_csv(RESULTS/f'08_{split}_decisions.csv',index=False)
        ranking=data.groupby(['condition','method']).product_snr_db.median().groupby('method').mean().sort_values(ascending=False)
        if split=='development':
            selected=ranking.index[0]
        else:
            # Report independent test performance of the frozen selection.
            comparison=data.pivot(index=['condition','trial'],columns='method',values='product_snr_db')
            rng=np.random.default_rng(2008)
            contrasts=[]
            for _,g in comparison.groupby(level=0):
                index=rng.integers(0,len(g),(4000,len(g)))
                contrasts.append(np.median(g[selected].to_numpy()[index],axis=1)-
                                 np.median(g.raw_fit.to_numpy()[index],axis=1))
            interval=np.quantile(np.mean(contrasts,axis=0),[.025,.975])
            pd.DataFrame([dict(selected=selected,gain_over_raw_fit=ranking[selected]-ranking.raw_fit,
                               ci_low=interval[0],ci_high=interval[1])]).to_csv(RESULTS/'08_validation.csv',index=False)
        ranking.to_csv(RESULTS/f'08_{split}_ranking.csv')
        print(split, ranking.round(3).to_string(), 'Selected:',selected)

if __name__=='__main__':main()

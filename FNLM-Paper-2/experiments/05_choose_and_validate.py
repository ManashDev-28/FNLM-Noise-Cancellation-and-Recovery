"""Choose a front end on development cases and freeze it before independent testing."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fnlm import WARMUP,observe,acoustic_control,bandpass,projection
from reporting import RESULTS,record,finish

# ============================================================
# Experiment 05 — model selection and amplitude–fidelity trade-off
# ============================================================
SCENES=['matched','independent','leak','late_reference','impulses','path_change']
SNR_LEVELS=[-12,0]
TRIALS={'development':24,'test':64}

def candidates(obs):
    raw=obs.primary[...,WARMUP:]
    frozen=acoustic_control(obs,adaptive=False)
    adaptive=acoustic_control(obs)
    center=np.median(frozen,axis=-1,keepdims=True)
    width=3*1.4826*np.median(abs(frozen-center),axis=-1,keepdims=True)
    limited=np.clip(frozen,center-width,center+width)
    return {'raw':raw,'bandpass':bandpass(raw),'raw_fit':projection(raw)[0],
            'adaptive_bandpass':bandpass(adaptive),'adaptive_fit':projection(adaptive)[0],
            'frozen_fit':projection(frozen)[0],'limited_frozen_fit':projection(limited)[0]}

def main():
    selected=None
    for split,seed in [('development',105),('test',905)]:
        rows=[]
        for j,scene in enumerate(SCENES):
            for k,db in enumerate(SNR_LEVELS):
                obs=observe([seed,j,k],TRIALS[split],scene,db)
                for method,value in candidates(obs).items():
                    record(rows,obs,value,f'{scene}/{db}dB',method)
        data=finish(rows,'05_'+split)
        # Mean of condition medians gives each condition equal weight and
        # limits influence from rare outliers within a condition.
        ranking=data.groupby(['condition','method']).product_snr_db.median().groupby('method').mean()
        ranking=ranking.sort_values(ascending=False)
        ranking.to_csv(RESULTS/f'05_{split}_ranking.csv')
        if split=='development':
            selected=ranking.index[0]
            (RESULTS/'selected.json').write_text(json.dumps({'method':selected,'criterion':'mean of condition median product SNR'},indent=2))
        else:
            paired=data.pivot(index=['condition','trial'],columns='method',values='product_snr_db')
            rng=np.random.default_rng(605)
            draws=[]
            # Resample paired trials within each condition and recompute the
            # same aggregate statistic that was used to select the model.
            for _,group in paired.groupby(level=0):
                sample=rng.integers(0,len(group),(4000,len(group)))
                gain=(np.median(group[selected].to_numpy()[sample],axis=1)
                      -np.median(group.raw.to_numpy()[sample],axis=1))
                draws.append(gain)
            lo,hi=np.quantile(np.mean(draws,axis=0),[.025,.975])
            pd.DataFrame([dict(selected=selected,gain_db=ranking[selected]-ranking.raw,
                               lower=lo,upper=hi)]).to_csv(RESULTS/'05_paired_interval.csv',index=False)
            print('Frozen selection:',selected,'; test interval (dB):',lo,hi)

if __name__=='__main__':main()

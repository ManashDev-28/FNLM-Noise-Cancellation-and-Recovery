"""Compare frequency selection and impulse suppression before the original product."""
from pathlib import Path
import sys
import numpy as np
from scipy import signal
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fnlm import FS,WARMUP,observe,bandpass,projection
from reporting import record,finish

# ============================================================
# Experiment 02 — one primary sensor per FNLM input
# ============================================================
SCENES=['matched','independent','hum','impulses']
INPUT_SNR=[-12,-6,0,6]
TRIALS=48

def limit_impulses(x):
    center=np.median(x,axis=-1,keepdims=True)
    deviation=np.median(abs(x-center),axis=-1,keepdims=True)
    width=3*1.4826*deviation
    return np.clip(x,center-width,center+width)

def remove_hum(x):
    # The filter knows the nuisance frequency. It never receives a target frequency.
    numerator,denominator=signal.iirnotch(50,8,fs=FS)
    return signal.filtfilt(numerator,denominator,x,axis=-1)

def main():
    rows=[]
    for j,scene in enumerate(SCENES):
        for k,db in enumerate(INPUT_SNR):
            obs=observe([102,j,k],TRIALS,scene,db)
            raw=obs.primary[...,WARMUP:]
            limited=limit_impulses(raw)
            methods={'raw':raw,'50Hz_notch':remove_hum(raw),
                     'bandpass':bandpass(raw),'limited_bandpass':bandpass(limited)}
            # Fits use the declared 100–600 Hz operating band for both inputs.
            # Synthesize first, multiply second. Changing that order changes the model.
            methods['tone_fit']=projection(raw)[0]
            for name,value in methods.items():
                record(rows,obs,value,f'{scene}/{db}dB',name)
    print('EXPERIMENT 02 — Filter comparison, common inputs for every method')
    finish(rows,'02')

if __name__=='__main__':main()

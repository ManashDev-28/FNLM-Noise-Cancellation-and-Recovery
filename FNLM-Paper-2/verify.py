"""Numerical and artifact checks for the FNLM experiment suite."""
from pathlib import Path
from importlib import import_module
import sys
import numpy as np
import pandas as pd
from fnlm import SAMPLES, WARMUP, FS, TIME, gain, carriers, mix, sum_amplitude
from fnlm import acoustic_control, observe, projection
from apply_fnlm import process

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'experiments'))
probe=import_module('06_identify_acoustic_path').identify

def verify_neuron():
    f=np.array([[125.,225.],[475.,575.]])
    s=carriers(f,np.zeros_like(f))
    product=mix(s)
    expected=.5*np.prod(gain(f),axis=1)
    np.testing.assert_allclose(sum_amplitude(product,f),expected,atol=1e-12)
    reference=expected[:,None]*(np.cos(2*np.pi*f.sum(axis=1)[:,None]*TIME)
                    +np.cos(2*np.pi*(f[:,0]-f[:,1])[:,None]*TIME))
    np.testing.assert_allclose(product,reference,atol=2e-13)

def verify_acoustic_plant():
    obs=observe(987,3,'matched',-6)
    bypass=obs.primary[...,WARMUP:]
    np.testing.assert_allclose(acoustic_control(obs,step=0),bypass)
    np.testing.assert_allclose(acoustic_control(obs,secondary=np.zeros(4)),bypass)
    r=acoustic_control(obs)
    # A later reference/primary alteration must not affect earlier residuals.
    cutoff=600
    obs.reference[...,WARMUP+cutoff:]*=-2
    obs.primary[...,WARMUP+cutoff:]+=3
    np.testing.assert_allclose(acoustic_control(obs)[...,:cutoff],r[...,:cutoff])
    actual=np.array([0.,0.,.8,.2])
    identified=probe(np.random.default_rng(991),actual,8000)
    assert np.max(abs(identified-np.pad(actual,(0,4))))<.025

def verify_no_evidence():
    obs=observe(988,2)
    mask=np.zeros_like(obs.clean,dtype=bool)
    restored,frequency=projection(obs.clean,mask)
    assert np.isnan(frequency).all() and not restored.any()
    recovered,freq=projection(obs.clean)
    assert np.isfinite(recovered).all()
    assert np.max(abs(freq-obs.frequencies))<1

def verify_published_tables():
    tables=ROOT/'results'
    baseline=pd.read_csv(tables/'01_summary.csv')
    np.testing.assert_allclose(baseline.pass_pct,[100,100,100,100,99.75,81.375,42.375,15.125,3.125])
    assert pd.read_csv(tables/'01_trials.csv.gz').shape[0]==7200
    result=pd.read_csv(tables/'08_validation.csv').iloc[0]
    assert result.selected=='guard_0.10' and result.ci_low<0<result.ci_high
    abstention=pd.read_csv(tables/'10_summary.csv').set_index('scenario')
    assert abstention.loc['complete_loss','accepted']==0
    for mode in ['raw_fit','frozen_anc_fit','guarded']:
        obs=observe(989,1)
        inputs,freq,flags=process(obs.primary[0],obs.reference[0],mode)
        assert inputs.shape==(2,SAMPLES) and np.isfinite(freq).all() and flags.shape==(2,)

if __name__=='__main__':
    verify_neuron()
    verify_acoustic_plant()
    verify_no_evidence()
    verify_published_tables()
    print('Passed: source equations, baseline, causal plant, probe identification, missing data, integration and reported decisions.')

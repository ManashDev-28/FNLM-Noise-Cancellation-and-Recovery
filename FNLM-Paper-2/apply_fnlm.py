"""Apply Paper 2 preprocessing to two synchronized FNLM inputs and save their product."""
from pathlib import Path
import argparse
import numpy as np
from fnlm import Observation, WARMUP, SAMPLES, observe, projection, mix, acoustic_control

def process(primary,reference,mode):
    size=WARMUP+SAMPLES
    if primary.shape!=(2,size) or reference.shape!=primary.shape:
        raise ValueError('Expected primary and reference arrays of shape (2, 1800).')
    if not np.all(np.isfinite(primary)) or not np.all(np.isfinite(reference)):
        raise ValueError('Input observations must be finite.')
    # Observed data only. Simulation truth fields are unused by the controller.
    obs=Observation(None,None,primary[None],reference[None])
    raw=obs.primary[...,WARMUP:]
    blind,raw_freq=projection(raw)
    if mode=='raw_fit':
        return blind[0],raw_freq[0],np.zeros(2,dtype=bool)
    residual=acoustic_control(obs,adaptive=False)
    restored,freq=projection(residual)
    if mode=='frozen_anc_fit':
        return restored[0],freq[0],np.ones(2,dtype=bool)
    def rms(x):
        return np.sqrt(np.mean(x*x,axis=-1))
    ratio=rms(restored)/np.maximum(rms(blind),1e-12)
    use=(abs(ratio-1)<=.10)&(rms(residual-restored)<.9*rms(raw-blind))
    return (np.where(use[...,None],restored,blind)[0],
            np.where(use,freq,raw_freq)[0],use[0])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,help='NPZ with primary and reference arrays.')
    p.add_argument('--mode',choices=['raw_fit','frozen_anc_fit','guarded'],default='guarded')
    p.add_argument('--output',type=Path,default=Path('fnlm_output.npz'))
    args=p.parse_args()
    if args.input:
        with np.load(args.input,allow_pickle=False) as data:
            primary,reference=data['primary'],data['reference']
    else:
        batch=observe(515,1,'matched',-6)
        primary,reference=batch.primary[0],batch.reference[0]
    inputs,freq,used=process(primary,reference,args.mode)
    output=mix(inputs[None])[0]
    np.savez(args.output,cleaned_inputs=inputs,fnlm_product=output,
             estimated_input_hz=freq,used_anc=used)
    print('Estimated input frequencies (Hz):',freq)
    print('ANC enabled per input:',used)
    print('Saved reconstructed inputs and 1000-sample FNLM product:',args.output)

if __name__=='__main__':main()

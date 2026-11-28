"""Check a blind sum detector separately from Paper 1's known-frequency amplitude."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fnlm import FS,SAMPLES,TIME,WARMUP,observe,gain,acoustic_control,mix,projection
from reporting import RESULTS

# ============================================================
# Experiment 07 — when the stationary carrier assumption breaks
# ============================================================
SLOPES=[0,100,300,700]
TRIALS=48
CENTERED_TIME=TIME-TIME.mean()

def chirp_fit(x):
    # Dechirp each candidate slope, estimate midpoint frequency by FFT,
    # then estimate sine/cosine coefficients in the sampled time domain.
    slope_grid=np.arange(-400,401,50)
    bank=np.exp(-1j*np.pi*slope_grid[:,None]*CENTERED_TIME**2)
    grid=np.fft.fftfreq(4096,1/FS)
    allowed=np.flatnonzero((grid>=100)&(grid<=600))
    output=np.zeros_like(x)
    for idx,row in zip(np.ndindex(x.shape[:-1]),x.reshape(-1,SAMPLES)):
        mag=np.abs(np.fft.fft(bank*row*np.hanning(SAMPLES),4096,axis=1))
        i,j=np.unravel_index(np.argmax(mag[:,allowed]),(len(bank),len(allowed)))
        k=allowed[j]
        a,b,c=np.log(np.maximum(mag[i,k-1:k+2],1e-12))
        f=grid[k]+.5*(a-c)/(a-2*b+c)*FS/4096
        angle=2*np.pi*f*CENTERED_TIME+np.pi*slope_grid[i]*CENTERED_TIME**2
        basis=np.column_stack([np.cos(angle),np.sin(angle)])
        output[idx]=basis@np.linalg.lstsq(basis,row,rcond=None)[0]
    return output

def blind_sum(product):
    # Inputs lie in 200–450 Hz. Their differences lie below 250 Hz
    # and sums in 400–900 Hz. No expected per-trial sum enters this search.
    freqs=np.fft.rfftfreq(8192,1/FS)
    band=np.flatnonzero((freqs>=400)&(freqs<=900))
    spectral=np.abs(np.fft.rfft(product*np.hanning(SAMPLES),8192))
    return freqs[band[np.argmax(spectral[:,band],axis=1)]]

def main():
    rows=[]
    for j,slope in enumerate(SLOPES):
        rng=np.random.default_rng([107,j])
        obs=observe([207,j],TRIALS,'matched',-6)
        noise=obs.primary[...,WARMUP:]-obs.clean
        f=rng.uniform(200,450,(TRIALS,2))
        slopes=slope*rng.choice([-1,1],size=f.shape)
        angle=(2*np.pi*f[...,None]*CENTERED_TIME+
               np.pi*slopes[...,None]*CENTERED_TIME**2+rng.uniform(0,2*np.pi,(*f.shape,1)))
        obs.frequencies=f
        obs.clean=gain(f)[...,None]*np.cos(angle)
        obs.primary[...,WARMUP:]=obs.clean+noise
        cleaned=acoustic_control(obs,adaptive=False)
        truth=mix(obs.clean)
        for name,inputs in [('raw',obs.primary[...,WARMUP:]),('frozen',cleaned),
                            ('stationary_fit',projection(cleaned)[0]),('chirp_fit',chirp_fit(cleaned))]:
            product=mix(inputs)
            err=abs(blind_sum(product)-f.sum(axis=1))
            snr=10*np.log10(np.mean(truth**2,axis=1)/np.mean((product-truth)**2,axis=1))
            for trial in range(TRIALS):
                rows.append(dict(slope=slope,method=name,trial=trial,
                                 midpoint_error_hz=err[trial],within_2hz=err[trial]<=2,
                                 product_snr_db=snr[trial]))
    data=pd.DataFrame(rows)
    data.to_csv(RESULTS/'07_trials.csv.gz',index=False)
    s=data.groupby(['slope','method']).agg(median_snr=('product_snr_db','median'),
              mean_midpoint_error=('midpoint_error_hz','mean'),within_2hz_pct=('within_2hz',lambda x:100*x.mean()))
    s.to_csv(RESULTS/'07_summary.csv')
    print(s.round(3).to_string())

if __name__=='__main__':main()

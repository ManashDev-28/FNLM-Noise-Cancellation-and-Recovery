"""Frequency-dependent gain, waveform mixer, acoustic control plant and readouts."""
from dataclasses import dataclass
import numpy as np
from scipy import signal
from numpy.lib.stride_tricks import sliding_window_view

FS = 10_000
SAMPLES = 1000
WARMUP = 800
TIME = np.arange(SAMPLES) / FS
SECONDARY = np.array([0., 0., .80, .20])
PRIMARY = np.array([0., 0., 0., 0., .85, -.20, .35])
BANDPASS = signal.butter(4, [80, 680], fs=FS, btype='bandpass', output='sos')

def gain(frequency):
    """Parameters learned in Paper 1 Experiment 32 and used in Experiment 34."""
    return 1.00038489 + .49924425 * (frequency - 100.) / 500.

def carriers(frequencies, phases):
    return gain(frequencies)[..., None] * np.cos(
        2*np.pi*frequencies[..., None]*TIME + phases[..., None])

def mix(inputs):
    return inputs[:, 0, :] * inputs[:, 1, :]

def sum_amplitude(product, frequencies):
    """The known-frequency amplitude readout from Paper 1, used for scoring only."""
    phasor = np.exp(-2j*np.pi*frequencies.sum(axis=1)[:, None]*TIME)
    return 2*np.abs(np.sum(product*phasor, axis=1)) / SAMPLES

@dataclass
class Observation:
    frequencies: np.ndarray
    clean: np.ndarray
    primary: np.ndarray
    reference: np.ndarray

def observe(seed, count, scene='matched', db=-6):
    """Batch dimensions are trial, independent input channel and time."""
    rng = np.random.default_rng(seed)
    frequencies = rng.uniform(150, 550, (count, 2))
    clean = carriers(frequencies, rng.uniform(0, 2*np.pi, (count, 2)))
    shape = (count, 2, WARMUP+SAMPLES)
    source = rng.normal(size=shape)
    noise = signal.lfilter(PRIMARY, [1.], source)
    if scene=='path_change':
        noise[..., WARMUP:] *= -1
    independent = rng.normal(size=shape)
    if scene=='independent':
        noise = independent
    else:
        noise += .18 * independent
    if scene=='hum':
        noise += 3*np.sin(2*np.pi*50*np.arange(shape[-1])/FS)
    if scene=='impulses':
        noise += (rng.random(shape)<.02)*rng.normal(0,10,shape)
    # Set the realized primary-input SNR separately for each measurement window.
    scale = (np.sqrt(np.mean(clean**2,axis=-1,keepdims=True)) /
             np.sqrt(np.mean(noise[...,WARMUP:]**2,axis=-1,keepdims=True))*10**(-db/20))
    primary = noise*scale
    reference = source*scale
    primary[...,WARMUP:] += clean
    if scene=='leak':
        reference[...,WARMUP:] += .9*clean
    if scene=='late_reference':
        reference = np.pad(reference,((0,0),(0,0),(6,0)))[...,:shape[-1]]
    return Observation(frequencies,clean,primary,reference)

def acoustic_control(obs, step=.08, adaptive=True, secondary=SECONDARY,
                     estimate=SECONDARY, taps=16, limit=None, power_floor_fraction=0.):
    """Sample-causal normalized filtered-x LMS. No clean target enters the update.

    A separate simulated controller drives each input channel. Positive residual
    is the sum of the primary and anti-noise at the simulated error microphone.
    The negative gradient therefore subtracts the filtered reference times error.
    """
    primary = obs.primary.reshape(-1,obs.primary.shape[-1])
    ref = obs.reference.reshape(primary.shape)
    filtered = signal.lfilter(estimate,[1.],ref)
    def windows(x):
        padded = np.pad(x,((0,0),(taps-1,0)))
        return sliding_window_view(padded,taps,axis=-1)[...,::-1]
    raw_history = windows(ref)
    filtered_history = windows(filtered)
    # At cold start an imperfect secondary model may give tiny nonzero
    # filtered-reference energy. A configurable floor bounds the first update.
    # The reference-only prefix supplies the scale in this optional protocol.
    floor = 1e-6 + power_floor_fraction*taps*np.mean(ref[:,:WARMUP]**2,axis=1)
    weights = np.zeros((len(ref),taps))
    output_history = np.zeros((len(ref),len(secondary)))
    residual = np.zeros_like(primary)
    for n in range(primary.shape[-1]):
        output_history[:,1:] = output_history[:,:-1].copy()
        command = np.sum(weights*raw_history[:,n],axis=1)
        if limit is not None:
            command = np.clip(command,-limit,limit)
        output_history[:,0] = command
        residual[:,n] = primary[:,n] + output_history @ secondary
        if adaptive or n<WARMUP:
            direction = filtered_history[:,n]
            norm = np.sum(direction*direction,axis=1)+floor
            weights -= step*(residual[:,n]/norm)[:,None]*direction
    return residual.reshape(obs.primary.shape)[...,WARMUP:]

def bandpass(x):
    """Zero-phase offline comparator; includes both block edges in scoring."""
    return signal.sosfiltfilt(BANDPASS,x,axis=-1)

def score(obs, inputs):
    product = mix(inputs)
    truth = mix(obs.clean)
    expected = .5*np.prod(gain(obs.frequencies),axis=1)
    # Paper 1's finite-window projection can have a small off-grid bias.
    amp = sum_amplitude(product,obs.frequencies)
    err = abs(amp-expected)/expected
    mse = np.mean((product-truth)**2,axis=1)
    snr = 10*np.log10(np.mean(truth**2,axis=1)/np.maximum(mse,1e-30))
    return err,snr

def projection(x, valid=None):
    """Recover one stationary carrier per channel from observed samples only."""
    if valid is None:
        valid=np.ones(x.shape,dtype=bool)
    flat=x.reshape(-1,SAMPLES)
    masks=np.broadcast_to(valid,x.shape).reshape(flat.shape)
    output=np.zeros_like(flat)
    frequencies=np.full(len(flat),np.nan)
    grid=np.fft.rfftfreq(8192,1/FS)
    allowed=np.flatnonzero((grid>=100)&(grid<=600))
    for i,(row,mask) in enumerate(zip(flat,masks)):
        if mask.sum()<32 or np.linalg.norm(row[mask])<1e-12:
            continue
        spectrum=np.abs(np.fft.rfft(np.where(mask,row,0),8192))
        k=allowed[np.argmax(spectrum[allowed])]
        left,mid,right=np.log(np.maximum(spectrum[k-1:k+2],1e-16))
        offset=.5*(left-right)/(left-2*mid+right) if left-2*mid+right else 0.
        freq=grid[k]+np.clip(offset,-.5,.5)*FS/8192
        angle=2*np.pi*freq*TIME
        design=np.stack([np.cos(angle),np.sin(angle)],axis=1)
        coef=np.linalg.lstsq(design[mask],row[mask],rcond=None)[0]
        output[i]=design@coef
        frequencies[i]=freq
    return output.reshape(x.shape),frequencies.reshape(x.shape[:-1])

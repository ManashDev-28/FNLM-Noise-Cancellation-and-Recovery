# FNLM noise cancellation and frequency recovery

**Research Paper 2 • Manash Dev • Author review draft**

[Read the manuscript](paper/FNLM_Noise_Cancellation_and_Recovery.pdf) · [Edit in Word](paper/FNLM_Noise_Cancellation_and_Recovery.docx) · [Experiment code](experiments/) · [Numerical results](results/)

Paper 1, Experiment 34 added noise to two waveforms, multiplied them, and read the amplitude at their sum frequency. This repository retains that neuron and its learned gain exactly. “FNLM” is the project author's requested model label. The implementation corresponds to the input-dependent nonlinear waveform model in Paper 1 Experiments 32–34. This edition supersedes the earlier Paper 2 package focused on general frequency sensing.

## Research outcome

A predictive upstream reference and a calibrated actuator path let the controller produce anti-noise before the two FNLM inputs are multiplied. For matched interference at −6 dB, 64/64 frozen-ANC-plus-fit trials stayed within 5% amplitude error. Target leakage reduced that to 4/64. Across mixed conditions the raw-input carrier fit is a strong simple baseline; the guarded hybrid's test advantage of 1.09 dB has a paired interval spanning zero. A backup carrying the desired signal can preserve a destroyed primary input. The experiments distinguish that case from a noise reference, gaps in a stationary tone, and permanently unobserved changes.

## Run on Windows 11

Extract the archive. Open FNLM-Paper-2 in File Explorer, enter powershell in the address bar, and press Enter. With Python 3.12 installed, run:

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe experiments\03_earphone_controller.py
    .\.venv\Scripts\python.exe run_all.py
    .\.venv\Scripts\python.exe verify.py

The experiments use CPU simulation. After the packages are installed the suite can run offline. Running the full suite replaces its own output tables and figures. Linux/macOS users can run the same Python scripts from an activated virtual environment.

## Experiment map

| ID | Design | What to inspect |
| --- | --- | --- |
| [01](experiments/01_reproduce_neuron.py) | Reproduce original Experiment 34 | Identical eight input pairs, original gain coefficients, nine noise levels, two error metrics and 5% amplitude threshold. |
| [02](experiments/02_filter_comparison.py) | Compare four preprocessing choices against raw | Notch, bandpass, robust limiter plus bandpass, and sinusoidal reconstruction at four SNRs in four noise families. |
| [03](experiments/03_earphone_controller.py) | Evaluate feedforward acoustic ANC | Reference microphone, actuator, acoustic secondary path, error microphone, filtered-reference weight update; online and frozen adaptation, actuator clipping, path mismatch, lack of preview and leakage. |
| [04](experiments/04_recovery_after_damage.py) | Reconstruct damaged inputs before multiplication | Seven damage fractions, two missing-data geometries and an unobservable hidden pitch change; explicit abstention and gap-only errors. |
| [05](experiments/05_choose_and_validate.py) | Choose a front end on development data | Seven policies, independent test seeds, paired resampling; rank by equal-weight condition medians. |
| [06](experiments/06_identify_acoustic_path.py) | Learn the simulated secondary path from a probe | Four probe lengths, three plants, 12 independent calibration draws; compare nominal, estimated and known models at equal actuator limits. |
| [07](experiments/07_drift_and_blind_readout.py) | Compare stationary and chirp input models | Four drift magnitudes, blind product-sum detection, and full waveform fidelity. |
| [08](experiments/08_guarded_cancellation.py) | Select a conditional ANC bypass | Three amplitude tolerances, two baselines, frozen selection and independent test uncertainty. |
| [09](experiments/09_controller_stability.py) | Diagnose adaptive-controller startup | Three step sizes, three normalization floors, two plants and replicated probe calibrations. |
| [10](experiments/10_verify_regeneration.py) | Test whether a reconstruction merits release | Fit on disjoint samples, calibrate on negative controls, then test silence, partial loss and coherent replacements. |
| [11](experiments/11_redundant_sensor_recovery.py) | Recover from primary-input destruction with redundancy | Synchronized backup, delay and gain errors, wrong source and common erasure. |

Each numbered script contains the actual experimental procedure and prints its own numerical results. Inspect [fnlm.py](fnlm.py) for the shared neuron, projection readout and sample-by-sample controller. [reporting.py](reporting.py) applies the same paired scoring rules across studies. This avoids changing the neuron or the definition of an error between experiments.

## Apply the front end

    .\.venv\Scripts\python.exe apply_fnlm.py --mode guarded --output fnlm_output.npz

The demo creates a seeded simulated input. To process existing data pass --input signals.npz. Supply primary and reference float arrays of shape (2, 1800) at 10 kHz. Each row represents one FNLM input channel. The first 800 samples must contain noise only, followed by 1000 measurement samples. The output contains both reconstructed inputs, the FNLM waveform product, input-frequency estimates and the per-channel ANC decisions. This interface uses the simulated secondary path in fnlm.py. It does not command an actual earphone or establish real acoustic attenuation.

## Reading the evidence

- The original readout knows the expected sum for scoring; Experiment 07 has a separate blind readout. Recovery requires both frequency accuracy and correct amplitude/phase.
- 0 dB product SNR can arise from writing zeros into a totally erased product. Check the reported/accepted flags and surviving-sample counts before interpreting a numeric score.
- Missing-region reconstruction assumes a stable source through the gap. What a source did exclusively inside a missing region cannot be recovered without new evidence.
- CSV summaries open in Excel; trial-level files use gzip-compressed CSV. Figures are regenerated by figures.py. The PDF contains the methods, references, limitations and proposed physical validation. Package review and an independent acoustic-bench replication are outstanding.

## Repository provenance

The original supplied DOCX and Python files use the title Frequency-Based Neural Computing and class name InputNoiseFrequencyNeuron. They contain no definition of the abbreviation FNLM. No expansion is inferred here. See SOURCE.md for the source checksum and exact reproduction mapping. The project contains only the second study, with its own implementation and dependencies.

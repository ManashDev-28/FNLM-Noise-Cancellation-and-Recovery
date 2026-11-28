"""Persist paired trial outputs using paths relative to the repository."""
from pathlib import Path
import pandas as pd
from fnlm import score
RESULTS=Path(__file__).resolve().parent/'results'
RESULTS.mkdir(exist_ok=True)

def record(rows,obs,inputs,condition,method):
    error,snr=score(obs,inputs)
    for trial,(a,s) in enumerate(zip(error,snr)):
        rows.append(dict(condition=condition,method=method,trial=trial,
                         amplitude_error_pct=100*a,within_five_pct=a<.05,product_snr_db=s))

def finish(rows,name):
    frame=pd.DataFrame(rows)
    frame.to_csv(RESULTS/(name+'_trials.csv.gz'),index=False)
    summary=frame.groupby(['condition','method'],sort=False).agg(
        n=('trial','size'),mean_amplitude_error_pct=('amplitude_error_pct','mean'),
        amplitude_pass_pct=('within_five_pct',lambda x:100*x.mean()),
        median_product_snr_db=('product_snr_db','median'))
    summary.to_csv(RESULTS/(name+'_summary.csv'))
    print(summary.round(3).to_string())
    return frame

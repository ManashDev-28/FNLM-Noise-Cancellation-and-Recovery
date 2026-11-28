"""Draw the published figures directly from the numerical results."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parent
results = root/'results'
figure_dir = root/'paper'/'figures'
figure_dir.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})

def draw_controller():
    summary = pd.read_csv(results/'03_summary.csv')
    grid = summary.pivot(index='condition', columns='method', values='median_product_snr_db')
    methods = ['off','adaptive','frozen','frozen_tone_fit']
    view = grid.loc[['matched','late_reference','leak','path_change'],methods].copy()
    view.index=['Matched','Late reference','Target leakage','Path reversal']
    view.columns=['Off','Online ANC','Frozen ANC','Frozen ANC + fit']
    ax=view.plot.bar(figsize=(8,3.4),color=['#7c858b','#398777','#234b67','#bf783d'],rot=0)
    ax.set_ylabel('Median FNLM product SNR (dB)')
    ax.set_xlabel('')
    ax.axhline(0,color='black',linewidth=.7)
    ax.legend(ncol=2,fontsize=8)
    ax.figure.tight_layout()
    ax.figure.savefig(figure_dir/'controller.png',dpi=180)
    plt.close(ax.figure)

def draw_recovery():
    summary = pd.read_csv(results/'04_summary.csv')
    data = summary[summary.method=='masked_tone_fit'].copy()
    labels = {'center_gap':'Contiguous gap','random_loss':'Scattered loss',
              'new_pitch_in_gap':'Hidden pitch change'}
    fig,ax=plt.subplots(figsize=(8,3.2))
    for name,label in labels.items():
        case = data[data.condition.str.startswith(name+'/')]
        fraction=case.condition.str.split('/').str[1].astype(float)
        measured=fraction<=.90
        ax.plot(100*fraction[measured],case.median_product_snr_db[measured],
                'o-',label=label)
    ax.set_xlabel('Input samples unavailable (%)')
    ax.set_ylabel('Median product SNR (dB)')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir/'recovery.png',dpi=180)
    plt.close(fig)

if __name__=='__main__':
    draw_controller()
    draw_recovery()

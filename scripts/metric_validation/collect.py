"""Collect only completed cells; retain incomplete and non-monotonic findings."""
import argparse
import csv
import json
import time
from pathlib import Path

from validation import ROOT, METRICS, KINDS, LEVELS, SEEDS, result_path, write
import numpy as np
from scipy.stats import spearmanr

LABELS = {'Set-Discriminative': 'Set-Discr', 'CoOb': 'CoOb', 'Pattern-MMD': r'Pattern-MMD$^2$',
    'Transition-MMD': r'Trans-MMD$^2$', 'Feature-Value-W1': 'Value-W1', 'Set-Correlational': 'Set-Corr'}
TITLES = dict(count_dropout='Count Dropout', time_jitter='Time Jitter', coob_shift='Co-observation Shift',
    value_noise='Value Noise', transition_shuffle='Transition Shuffle', cross_feature_shuffle='Cross-feature Shuffle',
    panel_time_permutation='Panel-Time Permutation', occasion_order_shuffle='Occasion-Order Shuffle')
TARGETS = dict(zip(METRICS, ['count_dropout', 'coob_shift', 'count_dropout', 'time_jitter', 'value_noise', 'cross_feature_shuffle']))


def plot(ds, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    plt.rcParams.update({'font.family':'Times New Roman', 'font.size':13,
        'pdf.fonttype':42, 'ps.fonttype':42, 'axes.spines.top':False, 'axes.spines.right':False})
    dest = ROOT/'figures'/ds
    dest.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2,3,figsize=(11,6.4),layout='constrained')
    for ax, metric in zip(axes.flat, METRICS):
        rows = [r for r in records if r['dataset']==ds and r['kind']==TARGETS[metric] and r['metric']==metric and r['complete']]
        rows.sort(key=lambda x:x['level'])
        levels = np.array([r['level'] for r in rows])
        means = np.array([r['mean'] for r in rows])
        stds = np.array([r['std'] or 0 for r in rows])
        # Draw connected curves only after ALL intermediate levels exist.
        if len(rows)==5:
            ax.plot(levels,means,'o-',color='#527e9f',lw=1.8,ms=5)
            ax.fill_between(levels,means-stds,means+stds,color='#527e9f',alpha=.16)
        else:
            ax.errorbar(levels,means,yerr=stds,fmt='o',color='#527e9f',capsize=3)
            ax.text(.04,.92,f'{len(rows)}/5 Levels Complete',transform=ax.transAxes,va='top',fontsize=10,color='#666666')
        base = next((r for r in rows if r['level']==0), None)
        if base:
            ax.axhline(base['mean'],ls='--',lw=1,color='#999999')
        ax.set_title(LABELS[metric],fontsize=16)
        ax.set_xlabel(TITLES[TARGETS[metric]] + ' Severity')
        ax.set_xticks(LEVELS)
        ax.set_xlim(-.035,1.035)
        ax.tick_params(direction='out')
        ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,3),useMathText=True)
        ax.grid(axis='y',alpha=.15,lw=.6)
    for ext in ['pdf','png']:
        fig.savefig(dest/f'metric_validation_progress.{ext}',dpi=240)
    plt.close(fig)
    matrix = np.full((len(METRICS),len(KINDS)),np.nan)
    for i, metric in enumerate(METRICS):
        for j, kind in enumerate(KINDS):
            rows={r['level']:r for r in records if r['dataset']==ds and r['metric']==metric and r['kind']==kind and r['complete']}
            if 0 in rows and 1 in rows:
                matrix[i,j]=rows[1]['mean']-rows[0]['mean']
    # Scale only WITHIN a metric; this is a response profile, not a significance
    # test and not a comparison of raw magnitudes between different metrics.
    for i in range(len(matrix)):
        finite=matrix[i,np.isfinite(matrix[i])]
        if len(finite) and np.max(np.abs(finite))>0:
            matrix[i] /= np.max(np.abs(finite))
    fig, ax=plt.subplots(figsize=(10,5.6),layout='constrained')
    im=ax.imshow(np.ma.masked_invalid(matrix),vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto')
    ax.set_xticks(range(len(KINDS)),[TITLES[k].replace(' ','\n',1) for k in KINDS],fontsize=11)
    ax.set_yticks(range(len(METRICS)),[LABELS[m] for m in METRICS])
    for i in range(len(METRICS)):
        for j in range(len(KINDS)):
            ax.text(j,i,f'{matrix[i,j]:.2f}' if np.isfinite(matrix[i,j]) else 'Pending',ha='center',va='center',fontsize=11)
    fig.colorbar(im,ax=ax,label='Response Relative to Largest Change Within Each Metric')
    for ext in ['pdf','png']:
        fig.savefig(dest/f'cross_response_progress.{ext}',dpi=240)
    plt.close(fig)


def collect():
    manifest=json.loads((ROOT/'manifest.json').read_text())
    rows=[]
    progress={}
    for ds in manifest['datasets']:
        progress[ds]={mode:len(list((ROOT/'results'/ds/mode).rglob('*.json'))) for mode in ['direct','sds']}
        for metric in METRICS:
            mode='sds' if metric=='Set-Discriminative' else 'direct'
            for kind in KINDS:
                for level in LEVELS:
                    vals=[]
                    ids=SEEDS if level else [SEEDS[0]]
                    for seed in ids:
                        p=result_path(ds,kind,seed,level,mode)
                        if p.exists():
                            value=json.loads(p.read_text())['metrics'].get(metric)
                            if value is not None:
                                vals.append(value)
                    rows.append(dict(dataset=ds,metric=metric,kind=kind,level=level,n=len(vals),
                        mean=float(np.mean(vals)) if vals else None,
                        std=float(np.std(vals,ddof=1)) if len(vals)>1 else None,
                        complete=len(vals)==len(ids),replicate_unit='corruption realization' if level else 'single shared control'))
    correlations=[]
    for ds in manifest['datasets']:
        for metric in METRICS:
            for kind in KINDS:
                r=[r for r in rows if r['dataset']==ds and r['metric']==metric and r['kind']==kind]
                if not all(v['complete'] for v in r):
                    continue
                means=np.array([v['mean'] for v in r])
                correlations.append(dict(dataset=ds,metric=metric,kind=kind,
                    spearman=float(spearmanr(LEVELS,means).statistic) if np.ptp(means)>1e-14 else None,
                    adjacent_mean_decreases=int((np.diff(means)<-1e-12).sum()),
                    endpoint_change=float(means[-1]-means[0])))
    for name, data in [('summary.csv',rows),('monotonicity.csv',correlations)]:
        if data:
            with (ROOT/name).open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    for ds in ['eicu','activity']:
        if progress[ds]['direct']:
            plot(ds,rows)
    write(ROOT/'progress.json',dict(updated_utc=time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime()),
        results=progress,direct_target_per_dataset=1 + len(KINDS) * len(SEEDS) * (len(LEVELS) - 1),
        sds_cells_for_all_operators=1 + len(KINDS) * len(SEEDS) * (len(LEVELS) - 1),
        sensitivity_completed=len(list((ROOT/'sensitivity').rglob('*.json')))))
    print(json.dumps(progress),flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--source-dir', type=Path)
    p.parse_args()
    collect()


if __name__ == '__main__':
    main()

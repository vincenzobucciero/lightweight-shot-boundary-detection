"""Replot manuscript figures from the archived numerical evidence."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
data = json.loads((root / 'data/figure_data.json').read_text())
out = root / 'figures'
out.mkdir(exist_ok=True)
plt.rcParams.update({
    'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.labelcolor': '#253746', 'xtick.color': '#253746',
    'ytick.color': '#253746', 'axes.titleweight': 'bold',
    'figure.facecolor': 'white', 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1, 'pdf.fonttype': 42,
})
colors = ['#667581', '#dc8a38', '#117a83']
h = data['history']
epochs = [x['epoch'] for x in h]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.0), layout='constrained')
for role, color in [('training', colors[2]), ('validation', colors[1])]:
    ax[0].plot(epochs, [x[role + '_loss'] for x in h], marker='o',
               label=role.title(), color=color)
ax[0].set(xlabel='Epoch', ylabel='Weighted masked BCE', xticks=epochs,
          title='Optimization')
for c, name, color in [(0, 'Hard cut', colors[2]), (1, 'Gradual', colors[1])]:
    ax[1].plot(epochs, [x['validation_frame_f1'][c] * 100 for x in h],
               marker='o', label=name, color=color)
ax[1].set(xlabel='Epoch', ylabel='Frame F1 (%)', xticks=epochs,
          ylim=(0, 100), title='Validation at threshold 0.5')
for a in ax:
    a.grid(axis='y', alpha=.2)
    a.legend(frameon=False, loc='best')
fig.savefig(out / 'training.pdf')
plt.close(fig)

d = data['official_test_results']
fig, ax = plt.subplots(figsize=(9.4, 3.4), layout='constrained')
labels = ['Hard cut', 'Gradual', 'Typed micro', 'Typed macro', 'Type-agnostic']
x = np.arange(5)
names = {'B01': 'PySceneDetect', 'B02': 'TransNetV2', 'M01': 'Lightweight SBD'}
for j, method in enumerate(['B01', 'B02', 'M01']):
    v = d[method]['typed']
    vals = [v['hard_cut']['f1'], v['gradual_transition']['f1'],
            v['all_typed']['f1'], v['macro_f1'], d[method]['type_agnostic']['f1']]
    bars = ax.bar(x + (j-1)*.25, np.array(vals)*100, .23,
                  color=colors[j], label=names[method])
    ax.bar_label(bars, fmt='%.1f', padding=2, fontsize=8)
ax.set(xticks=x, xticklabels=labels, ylabel='Event F1 (%)', ylim=(0, 104))
ax.legend(ncols=3, loc='upper center', frameon=False)
ax.grid(axis='y', alpha=.18)
fig.savefig(out / 'test_f1.pdf')
plt.close(fig)

duration = data['gradual_duration']
n = np.array(duration['reference_counts'])
x = np.arange(len(n))
fig, ax = plt.subplots(figsize=(8, 3.3), layout='constrained')
for j, (method, color) in enumerate([('B02', colors[1]), ('M01', colors[2])]):
    bars = ax.bar(x + (j-.5)*.32,
                  np.array(duration[method + '_matches']) / n * 100,
                  .30, color=color, label=names[method])
    ax.bar_label(bars, fmt='%.1f', padding=2, fontsize=9)
ax.set(xticks=x,
       xticklabels=[f'{l}\n(n={a})' for l, a in zip(duration['labels'], n)],
       ylabel='Event recall (%)', xlabel='Reference interval width (frames)',
       ylim=(0, 100))
ax.legend(frameon=False, ncols=2, loc='upper center')
ax.grid(axis='y', alpha=.18)
fig.savefig(out / 'duration.pdf')
plt.close(fig)

# Fig: CIFAR-10 learning curves against wall-clock time (isotropic, CDL-B) and final test accuracy
# of all three task and channel settings as a horizontal dot plot. Data only, no recomputation
# beyond converting update counts to the common wall-clock budget, time = updates * d / (N_ref * d_ref).
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
EVID = HERE.parent / 'results/extremum'
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'dejavuserif', 'font.size': 8,
                     'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8})
SEEDS = range(51024101, 51024105)
ARMS = ('C', 'G', 'D', 'A', 'E')
NAMES = {'C': 'Wait, then send', 'G': 'Wait to the extremum', 'D': 'Next lobe',
         'A': 'Send at once', 'E': 'Uncorrected'}
COLORS = {'A': '#b56635', 'C': '#16716a', 'G': '#7356a2', 'D': '#8f9493', 'E': '#c9cccb'}
NREF = 15600


def load(directory, arm, seed):
    path = (EVID if arm == 'G' else HERE / 'data') / directory / f'{arm}_{seed}.json'
    return json.load(open(path))


def curves(directory, dref):
    out = {}
    for arm in ARMS:
        runs = [load(directory, arm, s) for s in SEEDS]
        d = runs[0]['d']
        upd = np.array([e['updates'] for e in runs[0]['epochs']])
        acc = np.array([[100 * e['test_accuracy'] for e in r['epochs']] for r in runs])
        out[arm] = dict(t=upd * d / (NREF * dref), acc=acc, steps=runs[0]['steps'])
    out['F'] = np.mean([100 * load(directory, 'F', s)['epochs'][-1]['test_accuracy'] for s in SEEDS])
    return out


def mnist():
    comparisons = json.load(open(HERE / 'data/mnist/M_RESULTS.json'))['comparisons']
    res = {}
    for arm, dist, mode in (('A', 0.4, 'oracle'), ('C', 0.59, 'oracle'), ('D', 1.11, 'oracle'), ('E', 0.59, 'raw')):
        m = [c for c in comparisons if abs(c['distance'] - dist) < 1e-9 and c['mode'] == mode]
        assert len(m) == 1 and len(m[0]['rows']) == 4
        res[arm] = [100 * r['service']['accuracy'] for r in m[0]['rows']]
    rows = json.load(open(EVID / 'mnist/extremum_results.json'))['G']
    assert len(rows) == 4
    res['G'] = [100 * r['service']['accuracy'] for r in rows]
    return res


iso, cdl, mn = curves('cifar_iso', 0.6098), curves('cifar_cdl', 0.6028), mnist()
fig, axes = plt.subplots(1, 3, figsize=(176 / 25.4, 2.55), gridspec_kw={'width_ratios': [1, 1, 1.15]})
for ax, data, title in ((axes[0], iso, '(a) CIFAR-10, isotropic'), (axes[1], cdl, '(b) CIFAR-10, CDL-B')):
    ax.axhline(data['F'], color='0.25', lw=0.8, ls='--', zorder=1)
    ax.axhline(10, color='0.45', lw=0.8, ls=':', zorder=1)
    for arm in ARMS:
        c = data[arm]
        ax.fill_between(c['t'], c['acc'].min(0), c['acc'].max(0), color=COLORS[arm], alpha=0.25, lw=0, zorder=2)
        ax.plot(c['t'], c['acc'].mean(0), color=COLORS[arm], lw=1.2, zorder=3 if arm != 'G' else 2.5,
                ls='-' if arm != 'G' else (0, (3, 1.5)))
    for arm, dy in (('A', 0), ('D', 0), ('C', -6)):
        c = data[arm]
        ax.annotate(f"{c['steps']/1000:.1f}k", (1.0, c['acc'].mean(0)[-1]), xytext=(2, dy), textcoords='offset points',
                    ha='left', va='center', fontsize=7, color=COLORS[arm] if arm != 'E' else '0.4')
    ax.set_xlim(0, 1.13)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(0, 100)
    ax.set_xlabel('Time (fraction of budget)')
    ax.set_title(title, fontsize=8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel('Test accuracy (%)')
axes[1].set_yticklabels([])

ax = axes[2]
settings = (('CIFAR-10, isotropic', iso, 'o'), ('CIFAR-10, CDL-B', cdl, 's'), ('MNIST, isotropic', mn, '^'))
offs = (0.22, 0.0, -0.22)
for row, arm in enumerate(ARMS):
    y = len(ARMS) - 1 - row
    ax.axhline(y, color='0.9', lw=0.6, zorder=0)
    for (name, data, mk), off in zip(settings, offs):
        vals = data[arm]['acc'][:, -1] if isinstance(data[arm], dict) else np.array(data[arm])
        ax.scatter(vals, np.full(len(vals), y + off), s=7, marker=mk, color=COLORS[arm], alpha=0.45,
                   edgecolor='none', zorder=2)
        ax.scatter([vals.mean()], [y + off], s=22, marker=mk, facecolor='white' if arm == 'E' else COLORS[arm],
                   edgecolor='0.2' if arm == 'E' else 'white', linewidth=0.6, zorder=3)
ax.axvline(10, color='0.45', lw=0.8, ls=':', zorder=1)
ax.set_yticks(range(len(ARMS)))
ax.set_yticklabels([NAMES[a] for a in ARMS][::-1])
ax.set_xlim(0, 100)
ax.set_ylim(-0.5, len(ARMS) - 0.5)
ax.set_xlabel('Final test accuracy (%)')
ax.set_title('(c) All settings, final', fontsize=8)
ax.yaxis.tick_right()
ax.tick_params(axis='y', length=0)
for s in ('top', 'left', 'right'):
    ax.spines[s].set_visible(False)

order = ('C', 'A', 'G', 'D', 'E')
h = [Line2D([], [], color=COLORS[a], lw=1.2, ls='-' if a != 'G' else (0, (3, 1.5)), label=NAMES[a]) for a in order]
h += [Line2D([], [], color='0.25', lw=0.8, ls='--', label='Digital CSI reference'),
      Line2D([], [], color='0.45', lw=0.8, ls=':', label='Chance')]
h += [Line2D([], [], color='0.3', marker=mk, ls='none', ms=4, label=name) for name, _, mk in settings]
from matplotlib.patches import Patch
h += [Patch(facecolor='0.6', alpha=0.35, label='band: range of 4 runs'),
      Line2D([], [], color='0.3', marker='o', ls='none', ms=2.5, alpha=0.5, label='small: one run, large: mean')]
fig.legend(handles=h, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
           handlelength=1.6, columnspacing=0.9, handletextpad=0.4)
fig.subplots_adjust(left=0.07, right=0.80, bottom=0.17, top=0.66, wspace=0.12)
fig.savefig(HERE / 'fig_results.pdf')
fig.savefig(HERE / 'fig_results.png', dpi=220)
for name, data, _ in settings:
    print(name, {a: round(float(np.mean(data[a]['acc'][:, -1] if isinstance(data[a], dict) else data[a])), 2) for a in ARMS})
print('updates iso', {a: iso[a]['steps'] for a in ARMS}, 'cdl', {a: cdl[a]['steps'] for a in ARMS})

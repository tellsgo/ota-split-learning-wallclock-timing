# Fig: codebook task in one 2x3 figure. Columns 1-2 are the wall-clock sweeps of make_fig_wall.py
# (synchronous and pipelined; top row jointly trained receiver, bottom row receiver parameters held fixed).
# Column 3 holds the timing-error test (top) and the shared backward slot (bottom) of make_fig_timing_shared.py.
# Same data files, no new computation.
import csv, pathlib, matplotlib
matplotlib.use('Agg'); matplotlib.rcParams['pdf.fonttype'] = 42; matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
HERE = pathlib.Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'dejavuserif', 'font.size': 8,
                     'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 8})
joint = list(csv.DictReader(open(HERE / 'data/expA_SUMMARY.csv')))
fixed = list(csv.DictReader(open(HERE / 'data/expE1/SUMMARY.csv')))
bc = list(csv.DictReader(open(HERE / 'data/expBC_SUMMARY.csv')))
def rows_joint(mode): return [(float(r['d']), float(r['mean_ce']), float(r['ce_ci_low']), float(r['ce_ci_high'])) for r in joint if r['mode'] == mode]
def rows_fixed(mode): return [(float(r['d']), float(r['mean_ce']), float(r['ci_low']), float(r['ci_high'])) for r in fixed if r['experiment'] == 'E1' and r['schedule'] == mode]
styles = {
    'joint': dict(color='C0', linestyle='-', marker='o', markersize=2.5, linewidth=1),
    'fixed': dict(color='C4', linestyle='-', marker='s', markersize=2.5, linewidth=1),
    'wait': dict(color='#008080', linestyle='-', linewidth=1.3, alpha=0.8),
    'lobe': dict(color='#b2182b', linestyle=':', linewidth=1.4),
    'zero': dict(color='#555555', linestyle=':', linewidth=1.0),
    'minimizer': dict(color='#0072b2', linestyle='--', linewidth=1.4),
    'threshold': dict(color='#d55e00', linestyle='-.', linewidth=1.4),
}
labels = {'joint': 'jointly trained receiver', 'fixed': 'fixed receiver',
          'wait': 'Wait, then send (0.59 sync., 0.61 pipelined)', 'lobe': 'Next lobe ($d=1.11$)',
          'zero': r'first zero ($d=0.383$)', 'minimizer': 'predicted minimizer', 'threshold': 'predicted threshold'}
fig, ax = plt.subplots(2, 3, figsize=(176 / 25.4, 4.3), gridspec_kw={'width_ratios': [1, 1, 1]})
cols = [('sync', '(a) Synchronous', 0.592, 0.298, 0.59), ('pipeline', '(b) Pipelined', 0.6098, 0.269, 0.61)]
for j, (mode, title, dstar, thr, dref) in enumerate(cols):
    for i, (get, key) in enumerate([(rows_joint, 'joint'), (rows_fixed, 'fixed')]):
        a = ax[i][j]; R = get(mode)
        near = [x for x in R if x[0] < 1.0]; far = [x for x in R if x[0] > 1.0]
        a.errorbar([x[0] for x in near], [x[1] for x in near], yerr=[[x[1] - x[2] for x in near], [x[3] - x[1] for x in near]], capsize=1.5, **styles[key])
        ref = [x for x in R if abs(x[0] - dref) < 1e-9]
        if ref: a.axhline(ref[0][1], **styles['wait'])
        if far: a.axhline(far[0][1], **styles['lobe'])
        a.axvline(0.38274, zorder=2, **styles['zero']); a.axvline(dstar, zorder=4, **styles['minimizer'])
        a.axvline(thr, zorder=4, **styles['threshold'])
        a.set_xticks([0.2, 0.4, 0.6, 0.8])
        if i == 0: a.set_title(title, fontsize=8); a.set_xticklabels([])
        else: a.set_title(title.replace('(a)', '(d)').replace('(b)', '(e)'), fontsize=8); a.set_xlabel('Send displacement $d$')
        if j == 0: a.set_ylabel('Test CE, ' + ('joint' if i == 0 else 'fixed') + ' receiver')

def series(kind, pred=lambda r: True):
    return sorted((r for r in bc if r['kind'] == kind and pred(r)),
                  key=lambda r: abs(float(r['value'])) if kind == 'bias' else float(r['value']))
def eb(a, data, color, marker):
    x = [abs(float(r['value'])) if r['kind'] == 'bias' else float(r['value']) for r in data]
    m = [float(r['mean_ce']) for r in data]
    lo = [v - float(r['ce_ci_low']) for v, r in zip(m, data)]; hi = [float(r['ce_ci_high']) - v for v, r in zip(m, data)]
    a.errorbar(x, m, yerr=[lo, hi], fmt=marker + '-', ms=2.5, lw=1, capsize=1.5, color=color)
    return x, m
pal = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
a = ax[0][2]
for (lab, pred, c, mk) in (('early', lambda r: float(r['value']) < 0, pal[0], 'o'),
                           ('late', lambda r: float(r['value']) > 0, pal[1], 's')):
    x, m = eb(a, series('bias', pred), c, mk)
    a.annotate(lab + ' bias', (x[-1], m[-1]), xytext=(-4, 4) if lab == 'early' else (-5, 3), textcoords='offset points', ha='right', fontsize=7, color=c)
x, m = eb(a, series('jitter'), pal[2], '^')
a.annotate('jitter', (x[-1], m[-1]), xytext=(-5, -9), textcoords='offset points', ha='right', fontsize=7, color=pal[2])
exact = float(series('reference')[0]['mean_ce']); zero = float(series('zero')[0]['mean_ce'])
a.axhline(exact, color='0.5', lw=0.8); a.axhline(zero, color='0.5', lw=0.8, ls='--')
a.annotate('uncorrected at first zero', xy=(0.04, zero), xytext=(0, 2), textcoords='offset points', ha='left', va='bottom', fontsize=7, color='0.3')
a.annotate('exact timing', xy=(0.04, exact), xytext=(0, 2), textcoords='offset points', ha='left', va='bottom', fontsize=7, color='0.3')
a.set_yscale('log'); a.set_ylim(0.20, 2.2); a.set_xlim(0.03, 0.27)
a.yaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2])); a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); a.yaxis.set_minor_locator(NullLocator())
a.set_xticks([0.05, 0.10, 0.15, 0.20, 0.25]); a.set_xlabel('Timing error (wavelengths)')
a.set_title('(c) Timing error, joint receiver', fontsize=8)
a = ax[1][2]
for users, c, mk in zip((1, 2, 4, 8), pal, ('o', 's', '^', 'D')):
    x, m = eb(a, series('multi', lambda r: int(r['users']) == users), c, mk)
    last = max(range(len(x)), key=lambda k: x[k])
    a.annotate(f'$U={users}$', (x[last], m[last]), xytext=(3, {1: -7, 2: -1, 4: 5, 8: 0}[users]), textcoords='offset points', ha='left', va='center', fontsize=7, color=c)
a.axvline(0.383, **styles['zero']); a.axvline(0.610, color='0.6', lw=0.8, ls=':')
a.set_xlim(0.2, 1.17); a.set_xticks([0.3, 0.6, 0.9]); a.set_ylim(0.19, 0.64)
a.set_xlabel('Send displacement $d$'); a.set_title('(f) Shared backward slot, joint receiver', fontsize=8)
order = ['wait', 'lobe', 'zero', 'minimizer', 'threshold', 'joint', 'fixed']
from matplotlib.container import ErrorbarContainer
hh = [Line2D([], [], **styles[k]) for k in order] + [Line2D([], [], color='0.6', lw=0.8, ls=':'), Line2D([], [], color='0.3', marker='|', ls='none', ms=7)]
ll = [labels[k] for k in order] + [r'first extremum ($d=0.610$), panel (f)', 'bars: 95% bootstrap interval']
fig.legend(hh, ll, loc='lower center', frameon=False,
           ncol=3, columnspacing=1.2, handlelength=1.6, fontsize=7.5)
fig.tight_layout(rect=(0, 0.13, 1, 1), pad=0.4, h_pad=0.6, w_pad=0.8)
fig.savefig(HERE / 'fig_codebook.pdf'); fig.savefig(HERE / 'fig_codebook.png', dpi=220)
print({u: [r['value'] for r in series('multi', lambda r, u=u: int(r['users']) == u)] for u in (1, 8)})

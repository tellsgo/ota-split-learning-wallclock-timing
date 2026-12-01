import pathlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse, FancyArrowPatch, PathPatch, Polygon, Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.font_manager import FontProperties
from scipy.special import j0, jn_zeros

plt.rcParams.update({'font.family': 'Times New Roman', 'pdf.fonttype': 42,
                     'ps.fonttype': 42, 'font.size': 9, 'mathtext.fontset': 'stix'})
ink = '#282c2d'
muted = '#777b7a'
warning = '#b56635'
accent = '#16716a'
zero1, zero2 = jn_zeros(0, 2) / (2*np.pi)
extremum = jn_zeros(1, 1)[0] / (2*np.pi)
wait = 0.59

fig = plt.figure(figsize=(16/2.54, 2.85), facecolor='white')
ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
ax.set_xlim(-0.31, 1.13)
ax.set_ylim(-0.56, 2.12)
ax.axis('off')

def text(x, y, label, **kwargs):
    kwargs.setdefault('zorder', 6)
    ax.text(x, y, label, color=kwargs.pop('color', ink),
            fontsize=kwargs.pop('fontsize', 9), **kwargs)

def arrow(start, end, color=ink, rad=0, linestyle='-', lw=1.2, alpha=1):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=9,
                                connectionstyle=f'arc3,rad={rad}', color=color,
                                linestyle=linestyle, linewidth=lw, alpha=alpha,
                                shrinkA=0, shrinkB=0, zorder=5))

def car(x, alpha):
    # Generic handheld user device; the antenna tip, not the body centre, is the displacement anchor.
    ax.add_patch(FancyBboxPatch((x-.026, 1.005), .052, .175, boxstyle='round,pad=0,rounding_size=.012',
                                facecolor='white', edgecolor=ink, linewidth=1.05, alpha=alpha, zorder=5,
                                mutation_aspect=1))
    ax.add_patch(Rectangle((x-.018, 1.04), .036, .115, facecolor='none', edgecolor=ink,
                           linewidth=.6, alpha=alpha, zorder=6))
    ax.add_patch(Circle((x, 1.022), .005, facecolor='none', edgecolor=ink, linewidth=.6, alpha=alpha, zorder=6))
    ax.plot([x, x], [1.18, 1.28], color=ink, lw=1, alpha=alpha, zorder=6)
    ax.add_patch(Circle((x, 1.285), .006, color=ink, alpha=alpha, zorder=6))
    return x

def network(x, y, scale=1):
    nodes = [(x, y-.045*scale), (x, y+.045*scale),
             (x+.027*scale, y-.075*scale), (x+.027*scale, y),
             (x+.027*scale, y+.075*scale), (x+.054*scale, y)]
    for start, end in [(a, b) for a in (0, 1) for b in (2, 3, 4)] + [(a, 5) for a in (2, 3, 4)]:
        ax.plot([nodes[start][0], nodes[end][0]], [nodes[start][1], nodes[end][1]],
                color=muted, lw=.65, zorder=5)
    for nx, ny in nodes:
        ax.add_patch(Ellipse((nx, ny), .009*scale, .018*scale,
                             facecolor='white', edgecolor=ink, lw=.65, zorder=6))

def dial(x, y, color, restored=False):
    diameter_x = .085
    diameter_y = diameter_x * (2.68 / 1.44) * (16/2.54 / 2.85)
    ax.add_patch(Ellipse((x, y), diameter_x, diameter_y, facecolor='white',
                         edgecolor=color, lw=.8, zorder=4))
    arrow((x-.025, y+.045), (x+.024, y+.045), color=muted, lw=.7)
    if restored:
        arrow((x+.022, y-.005), (x-.022, y-.005), color=color, lw=.8, alpha=.55,
              linestyle=(0, (2, 2)))
        arrow((x-.022, y-.055), (x+.022, y-.055), color=color, lw=1.15)
    else:
        ax.plot(x, y-.045, 'o', color=color, ms=3, zorder=7)

# Plot and scene use the same data-coordinate x positions.
ax.add_patch(Rectangle((zero1-.035, -.27), .07, .80, color=warning, alpha=.10, lw=0, zorder=0))
ax.add_patch(Rectangle((wait-.026, -.27), extremum+.027-(wait-.026), .80, color=accent, alpha=.10, lw=0, zorder=0))
ax.plot([0, 1.10], [0, 0], color='#aeb3b1', lw=.65, zorder=1)
ax.plot([0, 0], [-.30, .59], color='#c4c7c5', lw=.6, zorder=0)
for x, color in [(zero1, warning), (wait, accent)]:
    plot_segments = [(.57*j0(2*np.pi*x), .34), (.62, .68)] if x == wait else [(.57*j0(2*np.pi*x), .68)]
    for low, high in plot_segments + [(.92, 1.01)]:
        ax.plot([x, x], [low, high], color=color, lw=.65,
                linestyle=(0, (2, 3)), alpha=.55, zorder=1)
d = np.linspace(0, 1.10, 1600)
ax.plot(d, j0(2*np.pi*d)*.57, color=ink, lw=1.65, zorder=3)
for x, color in [(zero1, warning), (wait, accent), (zero2, ink)]:
    ax.plot(x, .57*j0(2*np.pi*x), 'o', ms=4.3 if x != extremum else 3.5,
            color=color, markeredgecolor='white', markeredgewidth=.55, zorder=7)
ax.plot(extremum, .57*j0(2*np.pi*extremum), 'o', ms=5.2,
        markerfacecolor='white', markeredgecolor=accent, markeredgewidth=.8, zorder=8)
for y, label in [(0, '0'), (.57, '1')]:
    ax.plot([-.012, 0], [y, y], color=ink, lw=.7)
    text(-.024, y, label, fontsize=8, ha='right', va='center')
text(-.10, .66, r'$\rho(d)$', fontsize=10, ha='right')
text(-.075, .49, 'channel\ncorrelation', fontsize=8, color=muted, ha='right', va='top')
text(zero1, -.095, '0.383', color=warning, ha='center', va='top')
text(zero2, -.095, '0.879', ha='center', va='top')
text(.635, -.30, 'extremum 0.610, −0.403', color=accent, fontsize=8, ha='left', va='top')
text(.565, -.30, 'send here, just before the extremum,\nbecause waiting costs time', color=accent, fontsize=8, ha='right', va='top', linespacing=1.15)
ax.plot([.565, wait-.006], [-.28, .57*j0(2*np.pi*wait)-.012], color=accent, lw=.7)
text(1.10, -.54, r'displacement $d$ (wavelengths)', fontsize=9.5, ha='right', va='center')

dial(.30, .45, warning)
text(.25, .48, 'descent', color=muted, fontsize=8, ha='right', va='center')
text(.30, .66, 'mean ≈ 0', color=warning, fontsize=8, ha='center', va='bottom')
dial(.70, .45, accent, restored=True)
text(.70, .66, 'received', color=accent, fontsize=8, ha='center', va='bottom')
text(.755, .48, 'descent', color=muted, fontsize=8, ha='left', va='center')
text(.70, .23, r'$\times(-1)$', color=accent, fontsize=8, ha='center', va='top')

# Road and receiver positions.
ax.plot([-.242, 1.10], [.995, .995], color=ink, lw=1.2)
for bx, width, height in [(.10, .045, .15), (.17, .052, .20), (.245, .045, .13)]:
    ax.add_patch(Rectangle((bx, .995), width, height, fill=False,
                           edgecolor='#b8bdbb', lw=.65, zorder=1))
    for wx in (bx+.011, bx+width-.017):
        for wy in (1.025, 1.075):
            ax.add_patch(Rectangle((wx, wy), .007, .018, fill=False,
                                   edgecolor='#b8bdbb', lw=.45, zorder=1))
    ax.plot([bx+width, wait], [.995+height, 1.29], color='#b8bdbb',
            lw=.5, alpha=.7, zorder=1)
for position, opacity in [(0, .42), (zero1, .47), (wait, 1)]:
    antenna_x = car(position, opacity)
    assert np.isclose(antenna_x, position, rtol=0, atol=1e-12)
arrow((.68, 1.07), (.75, 1.07), color=muted, lw=.9)
text(.76, 1.07, r'$v$', color=muted, va='center', fontsize=10)
text(0, .85, r'forward, $d$ = 0', ha='center', fontsize=8.5, va='center')
text(zero1, .85, 'send at once', color=warning, ha='center', fontsize=8.5, va='center')
text(wait+.025, .85, 'wait, then send', color=accent, ha='left', fontsize=8.5, va='center')
text(zero1/2, .85, 'natural delay', color=muted, fontsize=8, ha='center', va='center')
text((zero1+wait)/2, .74, '+ wait ≈ 1.2 ms', color=accent, ha='center', va='center', fontsize=8)
arrow((zero1+.095, .85), (wait+.014, .85), color=accent, lw=.7)
network(wait+.065, 1.29, .72)
text(wait+.115, 1.29, r'loss $\ell$', fontsize=8, ha='left', va='center')

# Mast, neural network, and links all terminate at antenna tips.
mastx = -.21
ax.plot([mastx-.032, mastx, mastx+.032], [1.00, 1.66, 1.00], color=ink, lw=1.3)
for y, width in [(1.13, .025), (1.29, .018), (1.45, .010)]:
    ax.plot([mastx-width, mastx+width], [y, y], color=ink, lw=.7)
ax.add_patch(Circle((mastx, 1.67), .009, color=ink))
text(mastx, 1.90, 'transmitter\nnetwork', ha='center', va='bottom', fontsize=9)
network(-.275, 1.78, 1.15)
arrow((mastx+.020, 1.57), (0, 1.29), color=muted, rad=.12, lw=1)
arrow((zero1, 1.29), (mastx+.020, 1.64), color=warning, rad=.25, linestyle=(0, (3, 3)), lw=1.1, alpha=.75)
arrow((wait, 1.29), (mastx+.014, 1.73), color=accent, rad=.34, lw=1.5)
text(.12, 2.11, r'$\times(-1)$: sign flip restores update', color=accent, fontsize=8.5, ha='center', va='bottom')
text(-.02, 1.37, 'forward block', color=muted, fontsize=8.5, ha='left')
text(.395, 1.45, 'no scalar\nrecovery', color=warning, fontsize=8.2, linespacing=1.05,
     ha='left', va='center')
text(.59, 1.76, 'seed back,\nsame frequency band', color=ink,
     fontsize=8.5, ha='left', va='center')

# Key for shaded regions and points on the curve.
handles = [Patch(facecolor=warning, alpha=.25, label='first-zero region'),
           Patch(facecolor=accent, alpha=.25, label='wait / extremum region'),
           Line2D([], [], marker='o', linestyle='none', color=warning, markersize=4, label='send at once (first zero)'),
           Line2D([], [], marker='o', linestyle='none', color=accent, markersize=4, label='send at $d=0.59$'),
           Line2D([], [], marker='o', linestyle='none', markerfacecolor='white', markeredgecolor=accent, markersize=5, label='correlation extremum'),
           Line2D([], [], marker='o', linestyle='none', color=ink, markersize=4, label='second zero')]
ax.legend(handles=handles, loc='upper right', bbox_to_anchor=(1, .46), frameon=False, fontsize=7.5,
          handlelength=1.2, handletextpad=.4, borderpad=.2, labelspacing=0)

fig.savefig(pathlib.Path(__file__).resolve().parent / 'fig1_scene.pdf', facecolor='white', bbox_inches='tight', pad_inches=0)
fig.savefig(pathlib.Path(__file__).resolve().parent / 'fig1_scene.png', dpi=240, facecolor='white', bbox_inches='tight', pad_inches=0)

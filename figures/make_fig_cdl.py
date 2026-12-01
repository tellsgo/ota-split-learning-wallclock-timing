"""Render the CDL correlation curves from the original profile configuration."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                            "mathtext.fontset": "dejavuserif", "font.size": 8,
                            "axes.labelsize": 8, "xtick.labelsize": 8,
                            "ytick.labelsize": 8, "legend.fontsize": 8})
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
config = json.loads((HERE / "data/cdl/config.json").read_text())
grid = np.linspace(0, 3, 6001)
fig, axes = plt.subplots(1, 2, figsize=(176 / 25.4, 2.9), sharey=True)
for profile in "ABC":
    spec = config["profiles"][profile]
    table = np.array(spec["table"])
    angles = table[:, 4, None] + spec["spreads"][1] * np.array(config["ray_offsets"])[None, :]
    weights = 10 ** (table[:, 2] / 10)
    weights = np.repeat(weights / weights.sum() / 20, 20)
    for axis, direction in zip(axes, (0, 90)):
        frequency = 2 * np.pi * np.cos(np.deg2rad(angles.reshape(-1) - direction))
        values = [abs(np.sum(weights * np.exp(1j * distance * frequency))) for distance in grid]
        axis.plot(grid, values, label="CDL-" + profile)
for axis, direction in zip(axes, (0, 90)):
    axis.set(xlabel=r"Displacement $d$ (wavelengths)", title=rf"$\vartheta_m={direction}^\circ$", xlim=(0, 3), ylim=(0, 1.02))
    axis.grid(alpha=.25)
axes[0].set_ylabel(r"$|\rho(d)|$")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", frameon=False, ncol=3, handlelength=1.5)
fig.tight_layout(rect=(0, 0.10, 1, 1), pad=0.5)
fig.savefig(HERE / "fig4_cdl_rho.pdf")

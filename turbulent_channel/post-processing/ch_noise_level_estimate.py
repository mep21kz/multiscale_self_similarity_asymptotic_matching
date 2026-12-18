"""
Description:
    - sigma^2 = [sd(dU+/dy+) / (dU+/dy+)]^2 of the Lee & Moser (2015) channel DNS; for relative noise sigma
      the loss floor is J ~ 2 sigma^2, used as the threshold eps in ch_inner_outer_search.py
    - Figure: ch_sigma2.pdf, sigma^2 vs y/delta per station, station average and total average (saving commented out)
"""

# %% load the necessary libraries and functions
# load the necessary libraries and functions #####################################
# load the necessary libraries and functions #####################################
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
CHANNEL_DIR = os.path.join(PROJECT_ROOT, "turbulent_channel")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")

if CHANNEL_DIR not in sys.path:
    sys.path.insert(0, CHANNEL_DIR)

import numpy as np
import matplotlib.pyplot as plt

from data_process import load_data

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "sans-serif",
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 14,
        "axes.titlesize": 12,
        "lines.markersize": 6,
        "lines.linewidth": 2,
    }
)

# %% Initialisation
# Initialisation #################################################################
# Initialisation #################################################################

# mean profile, standard deviation, column of dU/dy
STD_FILES = {
    "LM5200": (
        "lee-moser-2015/LM_Channel_5200_mean_prof.dat",
        "lee-moser-2015/LM_Channel_5200_mean_stdev.dat",
        3,
    ),
    "LM2000": (
        "lee-moser-2015/LM_Channel_2000_mean_prof.dat",
        "lee-moser-2015/LM_Channel_2000_mean_stdev.dat",
        3,
    ),
    "LM1000": (
        "lee-moser-2015/LM_Channel_1000_mean_prof.dat",
        "lee-moser-2015/LM_Channel_1000_mean_stdev.dat",
        3,
    ),
    "LM550": (
        "lee-moser-2015/LM_Channel_0550_mean_prof.dat",
        "lee-moser-2015/LM_Channel_0550_mean_stdev.dat",
        3,
    ),
    "LM180": (
        "lee-moser-2015/LM_Channel_0180_mean_prof.dat",
        "lee-moser-2015/LM_Channel_0180_mean_stdev.dat",
        3,
    ),
}
nstations = list(STD_FILES)

y_cap = 1.0  # upper end of y/delta in the plot

Re_tau = {station: load_data(station)["Re_tau"] for station in nstations}

# %% Plot sigma^2
# Plot sigma^2 ###################################################################
# Plot sigma^2 ###################################################################

# One colour per station from a single copper colormap; all curves solid
cmap = plt.cm.copper
colors = cmap(np.linspace(0.15, 0.85, len(nstations)))

fig, ax = plt.subplots(1, 1, figsize=(6, 4))

y_sig, sig2 = [], []  # y/delta and sigma^2 of each station
for i, station in enumerate(nstations):
    f_prof, f_std, col = STD_FILES[station]
    prof = np.genfromtxt(os.path.join(CHANNEL_DIR, "dns-data", f_prof), comments="%")
    sd = np.genfromtxt(os.path.join(CHANNEL_DIR, "dns-data", f_std), comments="%")
    sigma = sd[:, col] / prof[:, col]  # relative sd of dU+/dy+
    y_sig.append(prof[:, 0])
    sig2.append(sigma**2)
    ax.plot(
        prof[:, 0],
        sigma**2,
        "-",
        color=colors[i],
        label=rf"{station}: $Re_\tau={Re_tau[station]:.0f}$",
    )

# average of sigma^2 over the stations, on the y/delta points of the coarsest station
y_avg = min(y_sig, key=len)
sig2_avg = np.mean(
    [np.interp(y_avg, y_sig[i], sig2[i]) for i in range(len(nstations))], axis=0
)
ax.plot(y_avg, sig2_avg, "--k", linewidth=2.5, label=r"average")

# total average: mean over y of each station (on its own points), then mean over the stations
sig2_tot = np.mean([np.mean(s2) for s2 in sig2])
ax.axhline(sig2_tot, linestyle=":", color="k", linewidth=1.5, label=r"total average")

ax.set_yscale("log")
ax.set_xlabel(r"$y/\delta$")
ax.set_ylabel(r"$\sigma^2$")
ax.set_xlim([0, y_cap])
ax.set_ylim([1e-7, 3e-3])
ax.minorticks_on()

ax.legend(frameon=False, fontsize=10, loc="upper left", handlelength=3)

# min excludes the round-off values at the wall (sd = 0 there, sigma^2 ~ 1e-16)
sig2_tiny = 1e-10
print(
    f"average 2*sigma^2 over the stations: min = {2.0*np.min(sig2_avg[sig2_avg > sig2_tiny]):.3e}"
    f" (excluding sigma^2 < {sig2_tiny:.0e}), max = {2.0*np.max(sig2_avg):.3e}"
)
print(f"total average: sigma^2 = {sig2_tot:.3e}, 2*sigma^2 = {2.0*sig2_tot:.3e}")

plt.tight_layout()

# plt.savefig(
#     os.path.join(FIG_DIR, "ch_sigma2.pdf"),
#     format="pdf",
#     bbox_inches="tight",
#     dpi=300,
# )

plt.show()

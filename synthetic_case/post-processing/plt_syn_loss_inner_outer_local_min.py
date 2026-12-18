"""
Description:
    - Post-processing of synthetic_case/syn_inner_outer_search.py, inner region only
      (one result file, fname_in, in synthetic_case/results)
    - Range of the search used for the collapse: the local minimum of the loss J(s_e) with the smallest J;
      local minima are points at which J changes from decreasing to increasing, J[k-1] > J[k] <= J[k+1]
    - Figure:
        syn_loss_minimum.pdf: (a) J vs the search bound s_e (in the s of the reference profile),
            with the local minima marked (grey) and the selected range filled (black);
            (b) the collapse at that range, with its upper bound marked
"""

# %% load the necessary libraries and functions
# load the necessary libraries and functions #####################################
# load the necessary libraries and functions #####################################
# load the necessary libraries and functions #####################################
# load the necessary libraries and functions #####################################
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES_DIR = os.path.join(PROJECT_ROOT, "synthetic_case", "results")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "sans-serif",
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
        "axes.titlesize": 12, 
        "lines.markersize": 6,
        "lines.linewidth": 2,
    }
)

# %% settings
# settings #######################################################################
# settings #######################################################################
# settings #######################################################################
# settings #######################################################################
# case plotted: result file of the inner search
fname_in = "syn_inner_noise0.1_loci_0.01_1_160_10_n5_ref10.npz"


# %% functions
# functions ######################################################################
# functions ######################################################################
# functions ######################################################################
# functions ######################################################################
def local_minima(s_x, loss_arr):
    """
    Local minima of the loss J along the search: points at which J changes from decreasing to increasing,
    J[k-1] > J[k] <= J[k+1] (the end points are excluded).

    Inputs:
        s_x      : (n_ranges,) moving end of the range, in search order (s_e for inner, decreasing)
        loss_arr : (n_ranges,) loss J of each range
    Outputs:
        idx_min : list of indices into s_x / loss_arr, one per minimum, in search order
    """
    return [k for k in range(1, len(loss_arr) - 1) if loss_arr[k - 1] > loss_arr[k] <= loss_arr[k + 1]]


# %% load data and collapse
# load data and collapse #########################################################
# load data and collapse #########################################################
# load data and collapse #########################################################
# load data and collapse #########################################################
data = np.load(os.path.join(RES_DIR, fname_in))
s, q, t = data["s"], data["q"], data["t"]  # s, q: (n_stations, n_points); t: (n_stations,)
A, s_o, s_i = data["A"], data["s_o"], data["s_i"]  # (n_stations,)
st_idx = int(data["st_idx"])  # reference station
s_e_arr, loss_arr = data["s_e_arr"], data["loss_arr"]  # search history, (n_ranges,)
p_s = float(data["p_s"]) if "p_s" in data.files else 1.0  # files saved before p_s was added: p_s = 1
print(f"loaded: {fname_in} (noise = {float(data['noise']):g}, p_s = {p_s:g})")

# range of the collapse: local minimum of J with the smallest J
idx_min = local_minima(s_e_arr, loss_arr)
if not idx_min:
    raise ValueError("no local minimum of J found")
idx_m = min(idx_min, key=lambda k: loss_arr[k])

# scalings of range idx_m: tilde(s) = s_i^ss_l_i s_o^ss_l_o s,  tilde(q) = A^-1 s_i^sq_l_i s_o^sq_l_o q
ss_l_i, ss_l_o = data["ss_l_i_arr"][idx_m], data["ss_l_o_arr"][idx_m]
sq_l_i, sq_l_o = data["sq_l_i_arr"][idx_m], data["sq_l_o_arr"][idx_m]
ss_const, sq_const = data["ss_const_arr"][idx_m], data["sq_const_arr"][idx_m]
ss_expr = s_i**ss_l_i * s_o**ss_l_o  # step-2 expression of each station, (n_stations,)
sq_expr = s_i**sq_l_i * s_o**sq_l_o / A
s_til, q_til = s * ss_expr[:, None], q * sq_expr[:, None]
# step-1 factors of each station, normalised by the same constants so that they share the axes of the step-2 collapse
s_til1 = s * (data["ss_mat_arr"][idx_m] / ss_const)[:, None]
q_til1 = q * (data["sq_mat_arr"][idx_m] / sq_const)[:, None]

# collapse range: window [llim, ulim] of range idx_m on the reference profile
llim, ulim = data["llim_arr"][idx_m], data["ulim_arr"][idx_m]
s_til_bnd = ulim / ss_const  # upper bound of the collapse range in tilde(s)
srange = np.column_stack([llim, ulim]) / (ss_const * ss_expr)[:, None]  # collapse range of each station in s

print("=" * 60)
print(f"Results summary ({fname_in}):")
for i, k in enumerate(idx_min):
    print(f"  local minimum {i + 1}: range {k + 1}, s_e = {s_e_arr[k]:.4g}, J = {loss_arr[k]:.3e}")
print(f"collapse: range {idx_m + 1} of {len(loss_arr)} (smallest of {len(idx_min)} local minima of J), J = {loss_arr[idx_m]:.3e}")
print(f"ss_loss={data['ss_loss_sr'][idx_m]}, sq_loss={data['sq_loss_sr'][idx_m]}")
print(f"search window on the reference profile (t = {t[st_idx]:g}): s = [{llim:.4g}, {ulim:.4g}] "
      f"({np.log10(ulim / llim):.2f} decades), vertical line at tilde(s) = {s_til_bnd:.4g}")
print(f"\\tilde{{s}} = s_i^{ss_l_i:0.3f} * s_o^{ss_l_o:0.3f} * s")
print(f"\\tilde{{q}} = A^{{-1}} * s_i^{sq_l_i:0.3f} * s_o^{sq_l_o:0.3f} * q")
print(f"self-similar model: \\tilde{{s}} = s_i^-1 * s,  \\tilde{{q}} = A^-1 * s_i^{p_s:g} * q")
print(f"step-1 factors of s:  {data['ss_mat_arr'][idx_m]}\nstep-2 expression:    {ss_const * ss_expr}")
print(f"step-1 factors of q:  {data['sq_mat_arr'][idx_m]}\nstep-2 expression:    {sq_const * sq_expr}")
print("collapse range: s =\n", srange)
print("=" * 60)

# quantities used in the plots
xlim_loss = [s[st_idx][0], s[st_idx][-1]]  # x range of the loss plots: s range of the reference profile (s_e is in its s)
mark_loss = sorted(set(range(0, len(loss_arr), 2)) | {len(loss_arr) - 1})  # markers on every 2nd point + the last

# one colour and legend label per station
colors = plt.cm.copper(np.linspace(0.15, 0.85, len(t)))
labels = [f"$t={ti:g}$" for ti in t]
# raw profiles shifted by 10^-j, and the same profiles masked (NaN) outside the collapse range of each station
shift = 0.1 ** np.arange(len(t))[:, None]
q_hl = np.where((s >= srange[:, [0]]) & (s <= srange[:, [1]]), q * shift, np.nan)




# %% Plotting loss vs s_e and the collapse (syn_loss_minimum.pdf)
# Plotting loss vs s_e ###########################################################
# Plotting loss vs s_e ###########################################################
# Plotting loss vs s_e ###########################################################
# Plotting loss vs s_e ###########################################################
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

# (a) loss vs s_e ################################################################
ax[0].plot(s_e_arr, loss_arr, "-k", linewidth=1.0, marker="o", markerfacecolor="w", markeredgecolor="k", markeredgewidth=1.0, markersize=5, markevery=mark_loss)
ax[0].plot(s_e_arr[idx_min], loss_arr[idx_min], "o", markerfacecolor="0.6", markeredgecolor="0.6", markersize=5, zorder=3)  # all local minima
ax[0].plot(s_e_arr[idx_m], loss_arr[idx_m], "o", markerfacecolor="k", markeredgecolor="k", markeredgewidth=1.0, markersize=5, zorder=3)  # range of the collapse

ax[0].set_xlabel(r"$s_e$")
ax[0].set_ylabel(r"$J$")
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlim(xlim_loss)
ax[0].text(-0.2, 1.1, r"$(a)$", transform=ax[0].transAxes, fontsize=16, va="top", ha="left")

# (b) inner collapse at the selected range #######################################
ax[1].set_prop_cycle(color=colors)
ax[1].plot(s_til.T, q_til.T, "-", label=labels)
ax[1].axvline(s_til_bnd, linestyle="-", color="k", linewidth=1.0)  # upper bound of the collapse range

ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel(r"$\tilde{s}_i$")
ax[1].set_ylabel(r"$\tilde{q}_i$")
ax[1].xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
ax[1].xaxis.set_minor_formatter(NullFormatter())
ax[1].tick_params(axis="x", which="minor", length=2)
ax[1].tick_params(axis="x", which="major", length=4)
ax[1].legend(frameon=False, fontsize=12, loc="lower left", handlelength=2)
ax[1].text(-0.2, 1.1, r"$(b)$", transform=ax[1].transAxes, fontsize=16, va="top", ha="left")

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "syn_loss_minimum.pdf"), format="pdf", bbox_inches="tight")


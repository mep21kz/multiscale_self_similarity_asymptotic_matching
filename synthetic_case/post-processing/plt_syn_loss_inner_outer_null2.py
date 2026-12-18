"""
Description:
    - Post-processing of synthetic_case/syn_inner_outer_search.py for the null model
      (results/syn_{region}_noise{noise}_eps2_{eps2}_{run_tag}.npz; file names set below)
    - J never drops below the noise threshold J_t of plt_syn_loss_inner_outer_null1.py, so
      the collapse of each region is taken at the lowest local minimum of J (J[k-1] > J[k] <= J[k+1])
      (the search stops once J < eps of the run, so only ranges before that are searched)
    - Figure:
        syn_null2_loss.pdf: loss J vs the search bound (selected range: filled dot), (a) inner (vs s_e), (b) outer (vs s_s)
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
# settings #####################################################################
# settings #####################################################################
# settings #####################################################################
# settings #####################################################################
# result files of the inner and outer searches
# drift of the outer exponent, (1 + s / s_o)**(eps1 ln t): breaks outer only
fname_in = "syn_inner_noise0.03_eps2_1.0_160_10_n5_ref10.npz"
fname_out = "syn_outer_noise0.03_eps2_1.0_160_10_n5_ref10.npz"


# %% functions
# functions ####################################################################
# functions ####################################################################
# functions ####################################################################
# functions ####################################################################
def load_region(fname):
    """
    Load the search history of one region.
    """
    data = np.load(os.path.join(RES_DIR, fname))

    d = {key: data[key] for key in data.files}
    d.setdefault("eps1", 0.0)  # files saved before the null model was added: self-similar model
    d.setdefault("p_s", 1.0)  # files saved before p_s was added: p_s = 1
    d.setdefault("rand_amp", 0.0)  # files saved before the random-profile surrogate was added: off
    d["s_flag"], d["st_idx"] = int(d["s_flag"]), int(d["st_idx"])
    return d


def lowest_local_minimum(x_arr, loss_arr):
    """
    Index of the local minimum of the loss J with the smallest J, where a local minimum is a point at which
    J changes from decreasing to increasing: J[k-1] > J[k] <= J[k+1] (the end points are excluded).
    Prints all the local minima.
    """
    idx_min = [k for k in range(1, len(loss_arr) - 1) if loss_arr[k - 1] > loss_arr[k] <= loss_arr[k + 1]]
    if not idx_min:
        raise ValueError("no local minimum of J found")

    for i, k in enumerate(idx_min):
        print(f"  local minimum {i + 1}: range {k + 1}, x = {x_arr[k]:.4g}, J = {loss_arr[k]:.3e}")
    return min(idx_min, key=lambda k: loss_arr[k])


def collapse(d, region):
    """
    Collapse of one region at the lowest local minimum of the loss. Prints the local minima and a two-line summary.
    """
    loss_arr = d["loss_arr"]
    A, s_o, s_i = d["A"], d["s_o"], d["s_i"]

    # lowest local minimum of J (the narrowest window, at the end of the search, is excluded as an end point)
    width = np.log10(d["s_e_arr"] / d["s_s_arr"])  # window width of each range, in decades (printed only)
    x_arr = d["s_e_arr"] if region == "inner" else d["s_s_arr"]  # moving bound of the search
    print(f"{region}:")
    idx_m = lowest_local_minimum(x_arr, loss_arr)

    d["idx_m"] = idx_m
    llim, ulim = d["llim_arr"][idx_m], d["ulim_arr"][idx_m]
    ss_const, sq_const = d["ss_const_arr"][idx_m], d["sq_const_arr"][idx_m]
    ss_l_o, ss_l_i = d["ss_l_o_arr"][idx_m], d["ss_l_i_arr"][idx_m]
    sq_l_o, sq_l_i = d["sq_l_o_arr"][idx_m], d["sq_l_i_arr"][idx_m]

    ss_interp = ss_const * s_o**ss_l_o * s_i**ss_l_i
    sq_interp = sq_const * A ** (-1) * s_o**sq_l_o * s_i**sq_l_i

    d["srange"] = np.column_stack([llim / ss_interp, ulim / ss_interp])  # collapse range of each station
    d["s_til"] = d["s"] * (ss_interp / ss_const)[:, None]
    d["q_til"] = d["q"] * (sq_interp / sq_const)[:, None]
    d["s_til_bnd"] = ulim / ss_const if d["s_flag"] == 1 else llim / ss_const
    # collapse with the step-1 factors of each station (before the fit of the expression in step 2),
    # normalised by the same constants so that it shares the axes of the step-2 collapse
    d["s_til1"] = d["s"] * (d["ss_mat_arr"][idx_m] / ss_const)[:, None]
    d["q_til1"] = d["q"] * (d["sq_mat_arr"][idx_m] / sq_const)[:, None]

    print(
        f"  lowest local minimum: range {idx_m + 1}/{len(loss_arr)} (window width {width[idx_m]:.2f} decades), "
        f"J = {loss_arr[idx_m]:.2e}, collapse range s = [{llim:.3g}, {ulim:.3g}]"
    )
    print(
        f"  s~ = s_i^{ss_l_i:.3f} s_o^{ss_l_o:.3f} s,   "
        f"q~ = A^-1 s_i^{sq_l_i:.3f} s_o^{sq_l_o:.3f} q"
    )


def load_and_collapse(fname, region):
    """
    Load one region and compute its collapse (load_region, collapse).
    """
    d = load_region(fname)
    collapse(d, region)
    return d


# %% load data and collapse
# load data and collapse #########################################################
# load data and collapse #########################################################
# load data and collapse #########################################################
# load data and collapse #########################################################
d_in = load_and_collapse(fname_in, "inner")
d_out = load_and_collapse(fname_out, "outer")

# x range of the loss plots: the s range of the reference profile
xlim_in = [d_in["s"][d_in["st_idx"]][0], d_in["s"][d_in["st_idx"]][-1]]
xlim_out = [d_out["s"][d_out["st_idx"]][0], d_out["s"][d_out["st_idx"]][-1]]
# markers on every 2nd point + always the last
mark_in = sorted(set(range(0, len(d_in["loss_arr"]), 2)) | {len(d_in["loss_arr"]) - 1})
mark_out = sorted(set(range(0, len(d_out["loss_arr"]), 2)) | {len(d_out["loss_arr"]) - 1})

# one colour and legend label per station
colors_in = plt.cm.copper(np.linspace(0.15, 0.85, len(d_in["t"])))
colors_out = plt.cm.copper(np.linspace(0.15, 0.85, len(d_out["t"])))
labels_in = [f"$t={ti:g}$" for ti in d_in["t"]]
labels_out = [f"$t={ti:g}$" for ti in d_out["t"]]
# raw profiles shifted by 10^-j, and the same profiles masked (NaN) outside the collapse range of each station
shift_in = 0.1 ** np.arange(len(d_in["t"]))[:, None]
in_range_in = (d_in["s"] >= d_in["srange"][:, [0]]) & (d_in["s"] <= d_in["srange"][:, [1]])
q_hl_in = np.where(in_range_in, d_in["q"] * shift_in, np.nan)
shift_out = 0.1 ** np.arange(len(d_out["t"]))[:, None]
in_range_out = (d_out["s"] >= d_out["srange"][:, [0]]) & (d_out["s"] <= d_out["srange"][:, [1]])
q_hl_out = np.where(in_range_out, d_out["q"] * shift_out, np.nan)

# %% Plotting loss vs s_e (inner, left) and s_s (outer, right)
# Plotting loss vs s_e and s_s ###################################################
# Plotting loss vs s_e and s_s ###################################################
# Plotting loss vs s_e and s_s ###################################################
# Plotting loss vs s_e and s_s ###################################################
# ---- plot ----
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))

# (a) inner ############################################################
ax[0].plot(
    d_in["s_e_arr"], d_in["loss_arr"], "-k", linewidth=1.0,
    marker="o", markerfacecolor="w", markeredgecolor="k", markeredgewidth=1.0, markersize=5, markevery=mark_in,
)
ax[0].plot(
    d_in["s_e_arr"][d_in["idx_m"]], d_in["loss_arr"][d_in["idx_m"]], "o",
    markerfacecolor="k", markeredgecolor="k", markeredgewidth=1.0, markersize=5, zorder=3,
)  # range of the collapse

ax[0].set_xlabel(r"$s_e$")
ax[0].set_ylabel(r"$J$")
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlim(xlim_in)
ax[0].text(-0.2, 1.1, r"$(a)$", transform=ax[0].transAxes, fontsize=16, va="top", ha="left")

# (b) outer ############################################################
ax[1].plot(
    d_out["s_s_arr"], d_out["loss_arr"], "-k", linewidth=1.0,
    marker="o", markerfacecolor="w", markeredgecolor="k", markeredgewidth=1.0, markersize=5, markevery=mark_out,
)
ax[1].plot(
    d_out["s_s_arr"][d_out["idx_m"]], d_out["loss_arr"][d_out["idx_m"]], "o",
    markerfacecolor="k", markeredgecolor="k", markeredgewidth=1.0, markersize=5, zorder=3,
)  # range of the collapse

ax[1].set_xlabel(r"$s_s$")
ax[1].set_ylabel(r"$J$")
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlim(xlim_out)
ax[1].text(-0.17, 1.1, r"$(b)$", transform=ax[1].transAxes, fontsize=16, va="top", ha="left")

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "syn_null2_loss.pdf"), format="pdf", bbox_inches="tight")


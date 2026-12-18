"""
Description:
    - Post-processing of synthetic_case/syn_inner_outer_search.py for the null model
      (results/syn_{region}_noise{noise}_eps1_{eps1}_{run_tag}.npz; file names set below)
    - Threshold J_t = J_floor + eps_tol (same for every range);
      J_floor = 2 noise^2 is the loss floor of relative noise of level `noise` (read from the file; 0 for noise-free data)
    - The collapse is taken at the first range with J < J_t, with the moving bound of the collapse range
      (s_e inner, s_s outer) set to the J = J_t crossing
    - Figures:
        syn_null1_loss.pdf: loss J and threshold J_t vs the search bound, (a) inner (vs s_e), (b) outer (vs s_s)
        syn_null1_inner_outer.pdf: collapses with the step-2 expression, (a) inner, (b) outer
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
fname_in = "syn_inner_noise0.03_eps1_0.2_160_10_n5_ref10.npz"
fname_out = "syn_outer_noise0.03_eps1_0.2_160_10_n5_ref10.npz"

eps_tol = 1e-3  # threshold J_t = 2 noise^2 + eps_tol 


# %% functions
# functions ####################################################################
# functions ####################################################################
# functions ####################################################################
# functions ####################################################################
def load_region(fname, eps_tol):
    """
    Load the search history of one region and set the threshold J_t.
    """
    data = np.load(os.path.join(RES_DIR, fname))

    d = {key: data[key] for key in data.files}
    d.setdefault("eps1", 0.0)  # files saved before the null model was added: self-similar model
    d.setdefault("p_s", 1.0)  # files saved before p_s was added: p_s = 1
    d.setdefault("rand_amp", 0.0)  # files saved before the random-profile surrogate was added: off
    d["s_flag"], d["st_idx"] = int(d["s_flag"]), int(d["st_idx"])
    d["J_floor"] = 2.0 * float(d["noise"]) ** 2  # loss floor of relative noise
    d["J_t"] = d["J_floor"] + eps_tol  # noise floor + margin
    return d


def crossing_x(x, loss, J_t):
    """
    Bound x where the loss J first drops below J_t (in search order).
    """
    below = np.flatnonzero(loss < J_t)
    if below.size == 0:
        return None
    k = below[0]
    if k == 0:
        return x[0]
    f0, f1 = np.log10(loss[k - 1] / J_t), np.log10(loss[k] / J_t)  # f0 >= 0 > f1
    lx0, lx1 = np.log10(x[k - 1]), np.log10(x[k])
    return 10 ** (lx0 + f0 / (f0 - f1) * (lx1 - lx0))


def collapse(d, region):
    """
    Collapse of one region at the first range with loss < J_t,
    with the moving bound of the collapse range set to the J = J_t crossing x_c. Prints a two-line summary.
    """
    loss_arr, J_t = d["loss_arr"], d["J_t"]
    A, s_o, s_i = d["A"], d["s_o"], d["s_i"]

    # first range with loss < J_t
    idx_m = np.flatnonzero(loss_arr < J_t)[0]

    d["idx_m"] = idx_m
    llim, ulim = d["llim_arr"][idx_m], d["ulim_arr"][idx_m]
    # moving bound of the collapse range set to the J = J_t crossing (scalings stay those of range idx_m)
    if region == "inner":
        ulim = d["x_c"]  # inner search moves s_e
    else:
        llim = d["x_c"]  # outer search moves s_s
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
        f"{region}: range {idx_m + 1}/{len(loss_arr)}, J = {loss_arr[idx_m]:.2e} < J_t = {J_t:.2e}, "
        f"collapse range s = [{llim:.3g}, {ulim:.3g}]"
    )
    print(
        f"  s~ = s_i^{ss_l_i:.3f} s_o^{ss_l_o:.3f} s,   "
        f"q~ = A^-1 s_i^{sq_l_i:.3f} s_o^{sq_l_o:.3f} q"
    )


def load_and_collapse(fname, region, eps_tol):
    """
    Load one region, find the J = J_t crossing and compute its collapse (load_region, crossing_x, collapse).
    """
    d = load_region(fname, eps_tol)
    x_arr = d["s_e_arr"] if region == "inner" else d["s_s_arr"]
    d["x_c"] = crossing_x(x_arr, d["loss_arr"], d["J_t"])
    collapse(d, region)
    return d


# %% load data and collapse
# load data and collapse #########################################################
# load data and collapse #########################################################
# load data and collapse #########################################################
# load data and collapse #########################################################
d_in = load_and_collapse(fname_in, "inner", eps_tol)
d_out = load_and_collapse(fname_out, "outer", eps_tol)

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
ax[0].axhline(d_in["J_t"], linestyle=(0, (2, 2)), color="k", linewidth=1.0, zorder=0)
ax[0].text(0.03, 1.3 * d_in["J_t"], r"$J_t$", transform=ax[0].get_yaxis_transform(), color="k", fontsize=14, va="bottom", ha="left")
if d_in["x_c"] is not None:
    ax[0].axvline(d_in["x_c"], linestyle=":", color="k", linewidth=1.0, zorder=0)  # J = J_t crossing
    ax[0].text(d_in["x_c"] / 1.3, 0.95, r"$s_e^t$", transform=ax[0].get_xaxis_transform(), color="k", fontsize=14, va="top", ha="right")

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
ax[1].axhline(d_out["J_t"], linestyle=(0, (2, 2)), color="k", linewidth=1.0, zorder=0)
ax[1].text(0.1, 1.3 * d_out["J_t"], r"$J_t$", transform=ax[1].get_yaxis_transform(), color="k", fontsize=14, va="bottom", ha="right")
if d_out["x_c"] is not None:
    ax[1].axvline(d_out["x_c"], linestyle=":", color="k", linewidth=1.0, zorder=0)  # J = J_t crossing
    # label at the top of the line (x in data, y in axes fractions)
    ax[1].text(d_out["x_c"] * 0.5, 0.95, r"$s_s^t$", transform=ax[1].get_xaxis_transform(), color="k", fontsize=14, va="top", ha="left")

ax[1].set_xlabel(r"$s_s$")
ax[1].set_ylabel(r"$J$")
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlim(xlim_out)
ax[1].text(-0.17, 1.1, r"$(b)$", transform=ax[1].transAxes, fontsize=16, va="top", ha="left")

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "syn_null1_loss.pdf"), format="pdf", bbox_inches="tight")



# %% inner and outer collapse side by side (paper plot: syn_null1_inner_outer.pdf)
# inner-outer combined ################################################################
# inner-outer combined ################################################################
# inner-outer combined ################################################################
# inner-outer combined ################################################################
# ---- plot ----
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))

# (a) inner ############################################################
ax[0].set_prop_cycle(color=colors_in)
ax[0].plot(d_in["s_til"].T, d_in["q_til"].T, "-", label=labels_in)
ax[0].axvline(d_in["s_til_bnd"], linestyle="-", color="k", linewidth=1.0)  # upper bound of the collapse range

ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel(r"$\tilde{s}_i$")
ax[0].set_ylabel(r"$\tilde{q}_i$")
ax[0].legend(frameon=False, fontsize=12, loc="lower left", handlelength=2)
ax[0].text(-0.2, 1.1, r"$(a)$", transform=ax[0].transAxes, fontsize=16, va="top", ha="left")

# (b) outer ############################################################
ax[1].set_prop_cycle(color=colors_out)
ax[1].plot(d_out["s_til"].T, d_out["q_til"].T, "-")
ax[1].axvline(d_out["s_til_bnd"], linestyle="-", color="k", linewidth=1.0)  # lower bound of the collapse range

ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel(r"$\tilde{s}_o$")
ax[1].set_ylabel(r"$\tilde{q}_o$")
ax[1].text(-0.2, 1.1, r"$(b)$", transform=ax[1].transAxes, fontsize=16, va="top", ha="left")

for a in ax:
    a.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
    a.xaxis.set_minor_formatter(NullFormatter())
    a.tick_params(axis="x", which="minor", length=2)
    a.tick_params(axis="x", which="major", length=4)

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "syn_null1_inner_outer.pdf"), format="pdf", bbox_inches="tight", dpi=300)

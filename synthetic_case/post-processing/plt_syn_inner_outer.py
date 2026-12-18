"""
Description:
    - Post-processing of synthetic_case/syn_inner_outer_search.py
    - Loads the saved search history (results/syn_{region}_noise{noise}_160_10_n5_ref10.npz)
    - The collapse is taken at the first range of the search with loss <= eps = 2 noise^2 + eps_tol 
    - Figures (top row: inner, bottom row: outer):
        syn_inner_outer_clean.pdf: noise-free collapses, one column per J_dev^t (eps_tol)
        syn_inner_outer_clean_range.pdf: noise-free raw profiles (shifted by 10^-j) with the collapse range
            highlighted, one column per J_dev^t
        syn_inner_outer_noise.pdf: collapses, one column per noise level sigma
        syn_loss_noise.pdf: loss J vs the search bound (s_e inner, s_s outer), one column per sigma
"""

# %% load the necessary libraries and functions
# load the necessary libraries and functions #####################################
# load the necessary libraries and functions #####################################
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
from scipy.interpolate import interp1d

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES_DIR = os.path.join(PROJECT_ROOT, "synthetic_case", "results")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")

SYN_DIR = os.path.join(PROJECT_ROOT, "synthetic_case")
if SYN_DIR not in sys.path:
    sys.path.insert(0, SYN_DIR)
from synthetic_data import generate

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "sans-serif",
        "axes.labelsize": 18,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 16,
        "axes.titlesize": 18,
        "lines.markersize": 6,
        "lines.linewidth": 2,
    }
)


panel_labels = [r"$(a)$", r"$(b)$", r"$(c)$", r"$(d)$", r"$(e)$", r"$(f)$", r"$(g)$", r"$(h)$", r"$(i)$", r"$(j)$"]


def load_case(region, noise, eps_tol):
    """Load one run of syn_inner_outer_search.py and select the collapse at the first range with J <= eps.

    Inputs : region ("inner" or "outer"); noise (sigma of the run); eps_tol, with eps = 2 noise^2 + eps_tol
             (if J never reaches eps, the range with the minimum J is used instead)
    Output : dict with
             - raw data: t, A, s_o, s_i (n_stations,); s, q (n_stations, n_points); st_idx, p_s
             - search history (n_ranges,): loss_arr, s_s_arr, s_e_arr, ss_l_o_arr, ss_l_i_arr, sq_l_o_arr, sq_l_i_arr
             - selected range idx_m: llim, ulim (collapse bounds in ss_interp * s), s_s, s_e, the exponents
               ss_l_o, ss_l_i, sq_l_o, sq_l_i, constants ss_const, sq_const, losses ss_loss, sq_loss,
               free scalings alpha, beta (n_stations,), and ss_interp, sq_interp (n_stations,)
             - collapsed profiles s_til = ss_interp s / ss_const, q_til = sq_interp q / sq_const (n_stations, n_points)
    """
    eps = 2.0 * noise**2 + eps_tol
    fname = f"syn_{region}_noise{noise}_160_10_n5_ref10.npz"
    data = np.load(os.path.join(RES_DIR, fname))
    loss_arr = data["loss_arr"]

    # first range with loss <= eps; if eps is never reached, fall back to the minimum loss
    below = np.flatnonzero(loss_arr <= eps)
    if below.size > 0:
        idx_m = below[0]
    else:
        idx_m = np.argmin(loss_arr)
        print(f"WARNING ({fname}): loss never <= eps = {eps:g}; using the minimum loss {loss_arr[idx_m]:.3e} instead")

    d = dict(region=region, noise=noise, tol=eps_tol, eps=eps, fname=fname, eps_run=float(data["eps"]),
             t=data["t"], A=data["A"], s_o=data["s_o"], s_i=data["s_i"], s=data["s"], q=data["q"],
             st_idx=int(data["st_idx"]), p_s=float(data["p_s"]),
             loss_arr=loss_arr, idx_m=idx_m, loss=loss_arr[idx_m])

    # whole search history (n_ranges,): ends of each range and exponents
    for key in ["s_s_arr", "s_e_arr", "ss_l_o_arr", "ss_l_i_arr", "sq_l_o_arr", "sq_l_i_arr"]:
        d[key] = data[key]

    d["llim"], d["ulim"] = data["llim_arr"][idx_m], data["ulim_arr"][idx_m]
    d["s_s"], d["s_e"] = data["s_s_arr"][idx_m], data["s_e_arr"][idx_m]
    d["ss_const"], d["ss_l_o"], d["ss_l_i"] = data["ss_const_arr"][idx_m], data["ss_l_o_arr"][idx_m], data["ss_l_i_arr"][idx_m]
    d["sq_const"], d["sq_l_o"], d["sq_l_i"] = data["sq_const_arr"][idx_m], data["sq_l_o_arr"][idx_m], data["sq_l_i_arr"][idx_m]
    d["ss_loss"], d["sq_loss"] = data["ss_loss_sr"][idx_m], data["sq_loss_sr"][idx_m]
    d["alpha"], d["beta"] = data["ss_mat_arr"][idx_m], data["sq_mat_arr"][idx_m]

    d["ss_interp"] = d["ss_const"] * d["s_o"] ** d["ss_l_o"] * d["s_i"] ** d["ss_l_i"]
    d["sq_interp"] = d["sq_const"] * d["A"] ** (-1) * d["s_o"] ** d["sq_l_o"] * d["s_i"] ** d["sq_l_i"]
    d["s_til"] = d["ss_interp"][:, None] * d["s"] / d["ss_const"]
    d["q_til"] = d["sq_interp"][:, None] * d["q"] / d["sq_const"]
    return d



def plateau_index(s_x, loss_arr, delta=0.15, span=0.3, n_persist=3):
    """
    First range of the search (i.e. the widest) at which the loss has reached its plateau.

    The local slope d ln J / d ln s is a least-squares fit of ln J vs ln s over the ranges whose
    moving end lies within +- span/2 decades; the plateau starts at the first range where
    |slope| < delta for n_persist consecutive ranges. Repeated ranges (the moving end snapped to
    the same grid point) are dropped first. The search starts only
    after |slope| has first exceeded delta, so a flat J at the start of the search (before the loss
    has started to drop) is not taken as the plateau.
    """
    # remove repeated windows
    _, first = np.unique(s_x, return_index=True)
    keep = np.sort(first)

    ls = np.log10(s_x[keep])
    lJ = np.log10(loss_arr[keep])

    # local slope: linear fit over the ranges within +- span/2 decades (NaN if fewer than 3 points)
    slope = np.full(len(keep), np.nan)
    for k in range(len(keep)):
        near = np.abs(ls - ls[k]) <= span / 2
        if near.sum() >= 3:
            slope[k] = np.polyfit(ls[near], lJ[near], 1)[0]

    # flat ranges (NaN slopes count as not flat)
    flat = np.abs(slope) < delta

    # skip the flat start of the search, before the loss has started to drop
    steep = np.flatnonzero(np.abs(slope) >= delta)
    k_start = steep[0] if steep.size > 0 else 0

    # first (widest) range that stays flat for n_persist consecutive ranges
    for k in range(k_start, len(keep) - n_persist + 1):
        if flat[k : k + n_persist].all():
            return keep[k], keep, slope

    return None, keep, slope


# %% syn_inner_outer_clean  ######################################################
##################################################################################
##################################################################################
##################################################################################
##################################################################################
noise = 0.0  
eps_tols = [0.0001, 0.001, 0.003, 0.01]  

# ---- load ----
inner = [load_case("inner", noise, tol) for tol in eps_tols]
outer = [load_case("outer", noise, tol) for tol in eps_tols]

nstations = len(inner[0]["t"])
color_map = plt.get_cmap("copper", nstations)
colors = [color_map(i / (nstations - 1)) for i in range(nstations)]

# ---- print ----
for d in inner + outer:
    print("=" * 60)
    print(f"loaded: {d['fname']} (p_s = {d['p_s']:g}, eps of the run = {d['eps_run']:g})")
    print(f"Results summary ({d['region']}, eps = {d['eps']:g}, range {d['idx_m'] + 1} of {len(d['loss_arr'])}):")
    print(f"loss={d['loss']}")
    print(f"ss_loss={d['ss_loss']}")
    print(f"sq_loss={d['sq_loss']}")
    print(f"s_s={d['s_s']:.5e}, s_e={d['s_e']:.5e}")
    print(f"\\tilde{{s}} = s_i^{d['ss_l_i']:0.3f} * s_o^{d['ss_l_o']:0.3f} * s")
    print(f"\\tilde{{q}} = A^{{-1}} * s_i^{d['sq_l_i']:0.3f} * s_o^{d['sq_l_o']:0.3f} * q")
    print("collapse range: s =\n", np.column_stack([d["llim"] / d["ss_interp"], d["ulim"] / d["ss_interp"]]))
print("=" * 60)
print(f"ground truth inner: \\tilde{{s}} = s_i^-1 * s,  \\tilde{{q}} = A^-1 * s_i^{inner[0]['p_s']:g} * q")
print(f"ground truth outer: \\tilde{{s}} = s_o^-1 * s,  \\tilde{{q}} = A^-1 * s_o^{outer[0]['p_s']:g} * q")

# collapse range of the lowest-t profile, in s and s~ (s~ bounds: same as the vertical lines of the plot)
print(f"\nCollapse range of the lowest-t profile (noise = {noise:g})")
print(f"{'region':<8}{'J_dev^t':>10}{'t_min':>10}{'s range':>18}{'s~ range':>20}")
for d in inner:  # inner: only the upper bound of the collapse range
    i_min = np.argmin(d["t"])
    s_hi, st_hi = d["ulim"] / d["ss_interp"][i_min], d["ulim"] / d["ss_const"]
    print(f"{'inner':<8}{d['tol']:>10g}{d['t'][i_min]:>10g}{f's < {s_hi:.4e}':>18}{f's~_i < {st_hi:.4e}':>20}")
for d in outer:  # outer: only the lower bound of the collapse range
    i_min = np.argmin(d["t"])
    s_lo, st_lo = d["llim"] / d["ss_interp"][i_min], d["llim"] / d["ss_const"]
    print(f"{'outer':<8}{d['tol']:>10g}{d['t'][i_min]:>10g}{f's > {s_lo:.4e}':>18}{f's~_o > {st_lo:.4e}':>20}")

# ---- plot ----
fig, ax = plt.subplots(2, len(eps_tols), figsize=(5 * len(eps_tols), 8))

for j, tol in enumerate(eps_tols):
    # inner (top row)
    a, d = ax[0, j], inner[j]
    for i in range(nstations):
        a.plot(d["s_til"][i], d["q_til"][i], "-", color=colors[i], label=f"$t={d['t'][i]:g}$")
    a.axvline(d["ulim"] / d["ss_const"], color="k", linewidth=1.0)  # inner: upper bound of the collapse range
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(3e-3, 3e5)
    a.set_yticks([1e-11, 1e-5, 1e1])
    a.set_xlabel(r"$\tilde{s}_i$")
    a.set_title(rf"$J_{{\mathrm{{dev}}}}^t = {tol:g}$", pad=8)

    # outer (bottom row)
    a, d = ax[1, j], outer[j]
    for i in range(nstations):
        a.plot(d["s_til"][i], d["q_til"][i], "-", color=colors[i])
    a.axvline(d["llim"] / d["ss_const"], color="k", linewidth=1.0)  # outer: lower bound of the collapse range
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(1e-7, 2e1)
    a.set_xticks([1e-6, 1e-3, 1e0])
    a.set_ylim(None, 1e9)
    a.set_yticks([1e-4, 1e2, 1e8])
    a.set_xlabel(r"$\tilde{s}_o$")

ax[0, 0].set_ylabel(r"$\tilde{q}_i$")
ax[1, 0].set_ylabel(r"$\tilde{q}_o$")
for n, a in enumerate(ax.flat):
    a.text(-0.2, 1.1, panel_labels[n], transform=a.transAxes, fontsize=16, va="top", ha="left")
ax[0, 0].legend(frameon=False, fontsize=15, loc="lower left", handlelength=3)

plt.tight_layout()

plt.savefig(
    os.path.join(FIG_DIR, f"syn_inner_outer_clean.pdf"),
    format="pdf",
    bbox_inches="tight",
    dpi=300,
)


# %% noise-free matched range
######################################################
##################################################################################
##################################################################################
##################################################################################
##################################################################################
noise = 0.0
eps_tols = [0.0001, 0.001, 0.003, 0.01]

# ---- load ----
inner = [load_case("inner", noise, tol) for tol in eps_tols]
outer = [load_case("outer", noise, tol) for tol in eps_tols]

nstations = len(inner[0]["t"])
color_map = plt.get_cmap("copper", nstations)
colors = [color_map(i / (nstations - 1)) for i in range(nstations)]
shift = 0.1 ** np.arange(nstations)  # vertical shift of station i: 10^-i

# ---- plot ----
fig, ax = plt.subplots(2, len(eps_tols), figsize=(5 * len(eps_tols), 8), sharex=True, sharey=True)

for j, tol in enumerate(eps_tols):
    # inner (top row)
    a, d = ax[0, j], inner[j]
    for i in range(nstations):
        m = (d["s"][i] >= d["llim"] / d["ss_interp"][i]) & (d["s"][i] <= d["ulim"] / d["ss_interp"][i])  # collapse range
        a.plot(d["s"][i], shift[i] * d["q"][i], "-", color=colors[i], linewidth=2.5, label=f"$t={d['t'][i]:g}$")
        a.plot(d["s"][i][m], shift[i] * d["q"][i][m], "-", color=colors[i], linewidth=7, alpha=0.5)
    a.set_title(rf"$J_{{\mathrm{{dev}}}}^t = {tol:g}$", pad=8)

    # outer (bottom row)
    a, d = ax[1, j], outer[j]
    for i in range(nstations):
        m = (d["s"][i] >= d["llim"] / d["ss_interp"][i]) & (d["s"][i] <= d["ulim"] / d["ss_interp"][i])  # collapse range
        a.plot(d["s"][i], shift[i] * d["q"][i], "-", color=colors[i], linewidth=2.5)
        a.plot(d["s"][i][m], shift[i] * d["q"][i][m], "-", color=colors[i], linewidth=7, alpha=0.5)

for n, a in enumerate(ax.flat):
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_yticks([1e-9, 1e-3, 1e3])
    a.set_xlabel(r"$s$")
    a.tick_params(axis="y", labelleft=True)  # keep the y tick labels on every panel (sharey hides them)
    a.tick_params(axis="x", labelbottom=True)  # keep the x tick labels on every row (sharex hides them)
    a.text(-0.2, 1.1, panel_labels[n], transform=a.transAxes, fontsize=16, va="top", ha="left")

ax[0, 0].set_ylabel(r"$10^{-j}\times q$")
ax[1, 0].set_ylabel(r"$10^{-j}\times q$")
ax[0, 0].legend(frameon=False, fontsize=15, loc="lower left", handlelength=3)

plt.tight_layout()

plt.savefig(
    os.path.join(FIG_DIR, f"syn_inner_outer_clean_range.pdf"),
    format="pdf",
    bbox_inches="tight",
    dpi=300,
)



# %% syn_inner_outer_noise  ######################################################
##################################################################################
##################################################################################
##################################################################################
##################################################################################
noises = [0.001, 0.01, 0.05, 0.1]  # columns
eps_tol = 0.001  # collapse at the first range with J <= 2 sigma^2 + eps_tol

# ---- load ----
inner = [load_case("inner", noise, eps_tol) for noise in noises]
outer = [load_case("outer", noise, eps_tol) for noise in noises]
inner_0 = load_case("inner", 0.0, eps_tol)  # noise-free: printed only, not plotted
outer_0 = load_case("outer", 0.0, eps_tol)

nstations = len(inner[0]["t"])
color_map = plt.get_cmap("copper", nstations)
colors = [color_map(i / (nstations - 1)) for i in range(nstations)]

# ---- print ----
for d in [inner_0] + inner + [outer_0] + outer:
    print(
        f"{d['region']}, noise = {d['noise']:g}, eps = {d['eps']:g}, range {d['idx_m'] + 1} of {len(d['loss_arr'])}, "
        f"loss = {d['loss']:.3e}: "
        f"s_i^{d['ss_l_i']:0.3f} s_o^{d['ss_l_o']:0.3f} s,  A^-1 s_i^{d['sq_l_i']:0.3f} s_o^{d['sq_l_o']:0.3f} q"
    )

# ---- plot ----
fig, ax = plt.subplots(2, len(noises), figsize=(18, 7), sharex="row", sharey="row")

for j, noise in enumerate(noises):
    # inner (top row)
    a, d = ax[0, j], inner[j]
    for i in range(nstations):
        a.plot(d["s_til"][i], d["q_til"][i], "-", color=colors[i], label=f"$t={d['t'][i]:g}$")
    a.axvline(d["ulim"] / d["ss_const"], color="k", linewidth=1.0)  # inner: upper bound of the collapse range
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(3e-3, 3e5)
    a.set_yticks([1e-11, 1e-5, 1e1])
    a.set_xlabel(r"$\tilde{s}_i$")
    a.set_title(rf"$\sigma = {noise:g}$")

    # outer (bottom row)
    a, d = ax[1, j], outer[j]
    for i in range(nstations):
        a.plot(d["s_til"][i], d["q_til"][i], "-", color=colors[i])
    a.axvline(d["llim"] / d["ss_const"], color="k", linewidth=1.0)  # outer: lower bound of the collapse range
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(1e-7, 2e1)
    a.set_xticks([1e-6, 1e-3, 1e0])
    a.set_ylim(None, 1e9)
    a.set_yticks([1e-4, 1e2, 1e8])
    a.set_xlabel(r"$\tilde{s}_o$")

ax[0, 0].set_ylabel(r"$\tilde{q}_i$")
ax[1, 0].set_ylabel(r"$\tilde{q}_o$")
for n, a in enumerate(ax.flat):
    a.yaxis.set_tick_params(labelleft=True)  # sharey hides these on inner columns
    a.text(-0.25, 1.1, panel_labels[n], transform=a.transAxes, fontsize=16, va="top", ha="left")
ax[0, 0].legend(frameon=False, fontsize=15, loc="lower left", handlelength=3)


plt.tight_layout()

plt.savefig(
    os.path.join(FIG_DIR, f"syn_inner_outer_noise.pdf"),
    format="pdf",
    bbox_inches="tight",
    dpi=300,
)








# %% syn_loss_noise 2*4  #########################################################
##################################################################################
##################################################################################
##################################################################################
##################################################################################
noises = [0.001, 0.01, 0.05, 0.1]  # columns
eps_tol = 0.001  # collapse at the first range with J <= 2 sigma^2 + eps_tol

# ---- load ----
inner = [load_case("inner", noise, eps_tol) for noise in noises]
outer = [load_case("outer", noise, eps_tol) for noise in noises]

for d in inner:  # inner: the search moves s_e
    d["s_x"] = d["s_e_arr"]
for d in outer:  # outer: the search moves s_s
    d["s_x"] = d["s_s_arr"]

# plateau + eps_tol (no noise information used)
for d in inner + outer:
    d["idx_pl"], _, _ = plateau_index(d["s_x"], d["loss_arr"])
    if d["idx_pl"] is not None:
        d["eps_pl"] = d["loss_arr"][d["idx_pl"]] + eps_tol

# ---- plot ----
fig, ax = plt.subplots(2, len(noises), figsize=(18, 7))

for a, d in zip(ax.flat, inner + outer):  # top row: inner, bottom row: outer
    s_x, J = d["s_x"], d["loss_arr"]
    mask = J < 100  # failed ranges

    a.plot(s_x[mask], J[mask], "-k", marker="o", markersize=4)
    a.axhline(d["eps"], color="0.35", linewidth=0.8, linestyle="-", label=rf"$J = 2\sigma^2 + {eps_tol:g}$")
    if d["idx_pl"] is not None:
        a.axhline(d["eps_pl"], color="blue", linewidth=0.8, linestyle=(0, (2, 2)),
                  label=rf"$J = J_{{\mathrm{{noise}}}}' + {eps_tol:g}$")
    a.set_xscale("log")
    a.set_yscale("log")

for j, noise in enumerate(noises):
    ax[0, j].set_title(rf"$\sigma = {noise:g}$")
    ax[0, j].set_xlabel(r"$s_e$")  # inner
    ax[1, j].set_xlabel(r"$s_s$")  # outer
ax[0, 0].set_ylabel(r"$J$")
ax[1, 0].set_ylabel(r"$J$")
for n, a in enumerate(ax.flat):
    a.text(-0.25, 1.1, panel_labels[n], transform=a.transAxes, fontsize=16, va="top", ha="left")
ax[0, 0].legend(frameon=False, fontsize=15, loc="upper left")

# panel (d): label only 10^{-1} on the y axis
ax[0, 3].yaxis.set_major_formatter(FuncFormatter(lambda y, _: r"$10^{-1}$" if np.isclose(y, 0.1) else ""))
ax[0, 3].yaxis.set_minor_formatter(NullFormatter())

plt.tight_layout()

plt.savefig(
    os.path.join(FIG_DIR, f"syn_loss_noise.pdf"),
    format="pdf",
    bbox_inches="tight",
    dpi=300,
)




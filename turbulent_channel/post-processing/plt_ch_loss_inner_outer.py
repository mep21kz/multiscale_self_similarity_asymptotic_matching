"""
Description:
    - Post-processing of turbulent_channel/ch_inner_outer_search.py
    - Collapse at the first range with J < J_t (J_t = J_floor + 1e-3 or eps_fix, set by eps_mode),
      with the moving bound of the collapse range set to the J = J_t crossing
    - Figures:
        ch_loss.pdf: J and J_t vs the search bound, (a) inner, (b) outer
        ch_inner.pdf, ch_outer.pdf: (a) the collapse, (b) the raw profiles with the collapse range highlighted
"""

# %% load the necessary libraries and functions
# load the necessary libraries and functions #####################################
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "turbulent_channel"))
from data_process import load_data  # noqa: E402

RES_DIR = os.path.join(PROJECT_ROOT, "turbulent_channel", "results")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")
LM_DIR = os.path.join(PROJECT_ROOT, "turbulent_channel", "dns-data", "lee-moser-2015")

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
n_st = 6  # number of stations of the run
case = "LM180"  # reference station
eps_mode = "fixed"  # "floor": J_t = J_floor + 1e-3;  "fixed": J_t = eps_fix
eps_fix = 1.516e-04 + 1e-3

# %% Read relative standard deviation
# Read relative standard deviation ############################################################
lm_cases = ["5200", "2000", "1000", "0550", "0180"]

sd_Y, sd_Yp, sigma = {}, {}, {}  # y/delta, y+, sigma = sd(dU/dy) / (dU/dy); keys "LM180", ...
for c in lm_cases:
    prof = np.genfromtxt(os.path.join(LM_DIR, f"LM_Channel_{c}_mean_prof.dat"), comments="%")
    sd = np.genfromtxt(os.path.join(LM_DIR, f"LM_Channel_{c}_mean_stdev.dat"), comments="%")
    m = prof[:, 3] > 0  # skip dU/dy = 0
    st = f"LM{int(c)}"
    sd_Y[st], sd_Yp[st], sigma[st] = prof[m, 0], prof[m, 1], sd[m, 3] / prof[m, 3]


# %% load data and calculate J_floor
# load data and calculate J_floor ##############################################
assert eps_mode in ("floor", "fixed")

regions = {}
for region in ["inner", "outer"]:
    fname = f"ch_{region}_stations{n_st}_ref{case}.npz"
    data = np.load(os.path.join(RES_DIR, fname), allow_pickle=True)  # y, Uy are ragged object arrays
    print(f"loaded: {fname} (eps of the run = {float(data['eps']):g})")
    d = {key: data[key] for key in data.files}
    d["nstations"] = list(d["nstations"])
    d["Um"] = np.array([load_data(st)["Um"] for st in d["nstations"]])  # bulk velocity U_b

    # J_floor = 2 mean_i( mean_y sigma_i^2 ) over the LM stations of the run (no std for LJ4200)
    st_idx = d["nstations"].index(case)
    y_ref = d["y"][st_idx]
    d["delta_ref"] = d["delta"][st_idx]
    lm_run = [str(st) for st in d["nstations"] if st in sigma]
    J_floor = np.zeros(len(d["loss_arr"]))
    for k in range(len(J_floor)):
        iy_s = np.argmin(np.abs(y_ref - d["y_s_arr"][k]))
        iy_e = np.argmin(np.abs(y_ref - d["y_e_arr"][k]))
        yk = y_ref[iy_s:iy_e]
        yk = yk[yk > 0]
        if region == "inner":
            xk, sd_x = yk / d["delta_tau"][st_idx], sd_Yp
        else:
            xk, sd_x = yk / d["delta"][st_idx], sd_Y
        J_floor[k] = 2 * np.mean([np.mean(np.interp(xk, sd_x[st], sigma[st] ** 2)) for st in lm_run])

    loss = d["loss_arr"]
    J_t = J_floor + 1e-3 if eps_mode == "floor" else np.full(len(loss), eps_fix)
    d["J_t"] = J_t

    # first range with J < J_t (idx_m) and the crossing x_c of the moving bound,
    # interpolating log10(J/J_t) linearly between ranges idx_m - 1 and idx_m
    x = d["y_e_arr"] if region == "inner" else d["y_s_arr"]
    below = np.flatnonzero(loss < J_t)
    if below.size == 0:
        d["idx_m"], d["x_c"] = np.argmin(loss), None
        print(f"WARNING ({region}): J never < J_t; using the minimum loss {loss.min():.3e}")
    else:
        k = below[0]
        d["idx_m"] = k
        if k == 0:
            d["x_c"] = x[0]
        else:
            f0, f1 = np.log10(loss[k - 1] / J_t[k - 1]), np.log10(loss[k] / J_t[k])
            d["x_c"] = x[k - 1] + f0 / (f0 - f1) * (x[k] - x[k - 1])
    print(f"{region}: J = J_t crossing at {d['x_c']}")

    regions[region] = d

# %% Plotting loss vs y_e (inner, left) and y_s (outer, right)
# Plotting loss vs y_e and y_s ###################################################
# Plotting loss vs y_e and y_s ###################################################
# Plotting loss vs y_e and y_s ###################################################
# Plotting loss vs y_e and y_s ###################################################
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))

# inner ############################################################
d = regions["inner"]
x, J, J_t = d["y_e_arr"] / d["delta_ref"], d["loss_arr"], d["J_t"]
o = np.argsort(x)
ax[0].plot(x, J, "-ok", lw=1.0, mfc="w", mew=1.0, ms=5, markevery=sorted({*range(0, len(J), 2), len(J) - 1}))
ax[0].plot(np.r_[0.0, x[o], 1.0], np.r_[J_t[o][0], J_t[o], J_t[o][-1]], ls=(0, (2, 2)), c="k", lw=1.0, zorder=0)
ax[0].text(0.03, 1.3 * J_t[o][0], r"$J_t$", fontsize=14, va="bottom", ha="left")
if d["x_c"] is not None:
    x_c = d["x_c"] / d["delta_ref"]
    ax[0].axvline(x_c, ls=":", c="k", lw=1.0, zorder=0)
    ax[0].text(x_c - 0.015, 0.95, r"$y_e^t$", transform=ax[0].get_xaxis_transform(), fontsize=14, va="top", ha="right")

ax[0].set_xlabel(r"$y_e/\delta$")
ax[0].set_ylabel(r"$J$")
ax[0].set_yscale("log")
ax[0].set_xlim([0.0, 1.0])
ax[0].set_ylim([1e-6, 1e0])
ax[0].set_yticks([1e-6, 1e-4, 1e-2, 1e0])
ax[0].text(-0.2, 1.1, r"$(a)$", transform=ax[0].transAxes, fontsize=16, va="top", ha="left")

# outer ############################################################
d = regions["outer"]
x, J, J_t = d["y_s_arr"] / d["delta_ref"], d["loss_arr"], d["J_t"]
o = np.argsort(x)
ax[1].plot(x, J, "-ok", lw=1.0, mfc="w", mew=1.0, ms=5, markevery=sorted({*range(0, len(J), 2), len(J) - 1}))
ax[1].plot(np.r_[0.0, x[o], 1.0], np.r_[J_t[o][0], J_t[o], J_t[o][-1]], ls=(0, (2, 2)), c="k", lw=1.0, zorder=0)
ax[1].text(0.97, 1.3 * J_t[o][-1], r"$J_t$", fontsize=14, va="bottom", ha="right")
if d["x_c"] is not None:
    x_c = d["x_c"] / d["delta_ref"]
    ax[1].axvline(x_c, ls=":", c="k", lw=1.0, zorder=0)
    ax[1].text(x_c + 0.015, 0.95, r"$y_s^t$", transform=ax[1].get_xaxis_transform(), fontsize=14, va="top", ha="left")

ax[1].set_xlabel(r"$y_s/\delta$")
ax[1].set_ylabel(r"$J$")
ax[1].set_yscale("log")
ax[1].set_xlim([0.02, 1.0])
ax[1].text(-0.17, 1.1, r"$(b)$", transform=ax[1].transAxes, fontsize=16, va="top", ha="left")

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "ch_loss.pdf"), format="pdf", bbox_inches="tight")


# %% inner-outer collapse (paper plots: ch_inner.pdf and ch_outer.pdf)
# inner-outer #########################################################################
# inner-outer #########################################################################
# inner-outer #########################################################################
# inner-outer #########################################################################
for region, d in regions.items():
    nstations, y, Uy = d["nstations"], d["y"], d["Uy"]
    u_tau, delta, delta_tau, Um = d["u_tau"], d["delta"], d["delta_tau"], d["Um"]
    idx_m = d["idx_m"]

    # collapse range: scalings of range idx_m, moving bound set to the J = J_t crossing
    llim, ulim = d["llim_arr"][idx_m], d["ulim_arr"][idx_m]
    if d["x_c"] is not None:
        if region == "inner":
            ulim = d["x_c"]
        else:
            llim = d["x_c"]
    sy_const, sUy_const = d["sy_const_arr"][idx_m], d["sUy_const_arr"][idx_m]
    sy_delta, sy_delta_tau = d["sy_delta_arr"][idx_m], d["sy_delta_tau_arr"][idx_m]
    sUy_delta, sUy_delta_tau = d["sUy_delta_arr"][idx_m], d["sUy_delta_tau_arr"][idx_m]

    sy = sy_const * delta**sy_delta * delta_tau**sy_delta_tau
    sUy = sUy_const / u_tau * delta**sUy_delta * delta_tau**sUy_delta_tau
    yrange = np.column_stack([llim / sy, ulim / sy])  # collapse range of each station

    print("=" * 60)
    print(f"{region}: range {idx_m + 1} of {len(d['loss_arr'])}, J_t = {d['J_t'][idx_m]:.3e}")
    print(f"loss = {d['loss_arr'][idx_m]}, sy_loss = {d['sy_loss_sr'][idx_m]}, sUy_loss = {d['sUy_loss_sr'][idx_m]}")
    print(f"llim = {llim:.5e}, ulim = {ulim:.5e}")
    print(f"\\tilde{{y}} = delta^{sy_delta:0.3f} * delta_tau^{sy_delta_tau:0.3f} * y")
    print(f"\\tilde{{Uy}} = u_tau^{{-1}} * delta^{sUy_delta:0.3f} * delta_tau^{sUy_delta_tau:0.3f} * Uy")
    print("collapse range: y =\n", yrange)
    print("=" * 60)

    colors = plt.cm.copper(np.linspace(0.15, 0.85, len(nstations)))

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))

    # (a) collapse ########################################################
    for i in range(len(nstations)):
        ax[0].plot(y[i] * sy[i] / sy_const, Uy[i] * sUy[i] / sUy_const, "-", color=colors[i])

    sub = "i" if region == "inner" else "o"
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel(rf"$\tilde{{y}}_{sub}$")
    ax[0].set_ylabel(rf"$\left(\mathrm{{d}}\widetilde{{\overline{{U}}/\mathrm{{d}}y}}\right)_{sub}$")
    if region == "inner":
        ax[0].axvline(ulim / sy_const, ls="-", c="k", lw=1.0)
        ax[0].set_xlim([3e-3, 1e4])
        ax[0].set_ylim([7e-7, 3e0])
        ax[0].set_yticks([1e-6, 1e-3, 1e0])
    else:
        ax[0].axvline(llim / sy_const, ls="-", c="k", lw=1.0)
        ax[0].set_xlim([1e-5, 3])
        ax[0].set_ylim([1e-4, None])
        ax[0].set_xticks([1e-4, 1e-2, 1e0])
        ax[0].set_yticks([1e-3, 1e0, 1e3])
    ax[0].text(-0.2, 1.1, r"$(a)$", transform=ax[0].transAxes, fontsize=16, va="top", ha="left")

    # (b) y/delta vs (delta/U_b) dU/dy, shifted by 10^-j, collapse range highlighted
    for i in range(len(nstations)):
        y_c = np.linspace(yrange[i, 0], yrange[i, 1], 500)
        Uy_c = np.interp(y_c, y[i], Uy[i])
        shift = delta[i] / Um[i] * 0.1**i
        ax[1].plot(y[i] / delta[i], Uy[i] * shift, "-", color=colors[i], lw=2.5)
        ax[1].plot(y_c / delta[i], Uy_c * shift, "-", color=colors[i], lw=7, alpha=0.5)

    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel(r"$y/\delta$")
    ax[1].set_ylabel(r"$10^{-j}\times\left(\delta/U_b\right)\mathrm{d}\overline{U}/\mathrm{d}y$")
    ax[1].set_xlim([3e-5, 2])
    ax[1].set_ylim([3e-13, 1e3])
    ax[1].set_xticks([1e-4, 1e-2, 1e0])
    ax[1].set_yticks([1e-11, 1e-5, 1e1])
    ax[1].text(-0.2, 1.1, r"$(b)$", transform=ax[1].transAxes, fontsize=16, va="top", ha="left")

    for a in ax:
        if region == "outer":
            a.minorticks_off()
        a.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
        a.xaxis.set_minor_formatter(NullFormatter())
        a.tick_params(axis="x", which="minor", length=2)
        a.tick_params(axis="x", which="major", length=4)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"ch_{region}.pdf"), format="pdf", bbox_inches="tight", dpi=300)


"""
Description:
    - Post-processing of turbulent_channel/ch_sliding_window.py (sliding window)
    - y~ = y / (delta**a * delta_nu**(1-a)),  dU/dy~ = dU/dy * (delta**b * delta_nu**(1-b)) / u_tau;
      inner a = b = 0, outer a = b = 1; admissible (a, b): loss < omega * loss_opt
    - Figures:
        ch_fit.pdf: slope and intercept of the loss valley b = b0 + slope * a in each window
        ch_ab_line.pdf: averaged valley line b vs a
        ch_ab.pdf: optimal and admissible a, b vs window location
        ch_dudy.pdf: dU/dy in outer units and compensated in inner units
    - Table (printed): Barenblatt power-law coefficients
"""

# %% load the necessary libraries and functions
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import LogLocator, NullFormatter

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES_DIR = os.path.join(PROJECT_ROOT, "turbulent_channel", "results")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "sans-serif",
        "axes.labelsize": 18,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 16,
        "axes.titlesize": 16,
        "lines.markersize": 6,
        "lines.linewidth": 2,
    }
)


def load_sampling_data(fname):
    """
    Load the sampling results of one run.
    Input: fname: results file name in RES_DIR (saved by ch_sliding_window.py).
    Output: dict with the saved arrays (st_idx unpacked to int) plus
            y_mid: (n_windows,) window centres in outer units, y/delta of the reference station
                   (geometric mean of y_s and y_e).
    """
    data = np.load(os.path.join(RES_DIR, fname), allow_pickle=True)
    print(f"loaded: {fname}")

    d = {key: data[key] for key in data.files}
    d["st_idx"] = d["st_idx"].item()
    d["y_mid"] = np.sqrt(d["y_s"] * d["y_e"]) / d["delta"][d["st_idx"]]

    return d


# %% Sampling processing


def exponent_ranges_from_mask(d, J_t):
    """
    Range of a and b over the admissible sampled (a, b) (loss < J_t), for each window.
    Inputs: d: dict from load_sampling_data; J_t: (n_windows,) loss threshold.
    Outputs: alpha_min, alpha_max, beta_min, beta_max: (n_windows,) arrays
             (collapsed onto the optimum where no sampled (a, b) is admissible).
    """
    n_win = len(d["y_s"])

    alpha_min = np.zeros(n_win)
    alpha_max = np.zeros(n_win)
    beta_min = np.zeros(n_win)
    beta_max = np.zeros(n_win)

    for i in range(n_win):
        j_indices, k_indices = np.where(d["loss_smpl"][i] < J_t[i])

        if len(j_indices) > 0:
            alpha_min[i] = d["a_smpl"][j_indices.min()]
            alpha_max[i] = d["a_smpl"][j_indices.max()]
            beta_min[i] = d["b_smpl"][k_indices.min()]
            beta_max[i] = d["b_smpl"][k_indices.max()]
        else:
            alpha_min[i] = alpha_max[i] = d["alpha_opt"][i]
            beta_min[i] = beta_max[i] = d["beta_opt"][i]

    return alpha_min, alpha_max, beta_min, beta_max


def fit_valley(d, J_t, min_points=3):
    """
    Fit the loss valley of each window with a straight line b = b0 + slope * a.
    For each sampled a, the valley floor b*(a) is the sampled b with the smallest loss; only the a values whose
    b*(a) is admissible (loss < J_t) and not on the edge of the b grid are fitted.
    Inputs: d: dict from load_sampling_data; J_t: (n_windows,) loss threshold;
            min_points: int, minimum number of admissible a values for a fit.
    Outputs: slope, b0, slope_err, b0_err, a_span: (n_windows,) arrays of the valley slope and intercept, their
             1 standard error (sqrt of the diagonal of the polyfit covariance) and the admissible a extent;
             slope, b0 and their errors are NaN where fewer than min_points a values are admissible.
    """
    n_win = len(d["y_s"])
    slope = np.full(n_win, np.nan)
    b0 = np.full(n_win, np.nan)
    slope_err = np.full(n_win, np.nan)
    b0_err = np.full(n_win, np.nan)
    a_span = np.zeros(n_win)

    for i in range(n_win):
        kb = np.argmin(d["loss_smpl"][i], axis=1)  # b index of the valley floor for each a
        ok = (d["loss_smpl"][i] < J_t[i]).any(axis=1)
        ok &= (kb > 0) & (kb < len(d["b_smpl"]) - 1)

        if ok.sum() >= min_points:
            p, C = np.polyfit(d["a_smpl"][ok], d["b_smpl"][kb[ok]], 1, cov=True)
            slope[i], b0[i] = p
            slope_err[i], b0_err[i] = np.sqrt(np.diag(C))
            a_span[i] = d["a_smpl"][ok].max() - d["a_smpl"][ok].min()

    return slope, b0, slope_err, b0_err, a_span


# %% Settings shared by all figures
omega = 1.4  # admissible (a, b): loss < omega * loss_opt


# %% FIGURE: fit - slope - intercept

omega = 1.1
# (results file, colour, marker, [first, last] averaged windows, inclusive; None: the window(s) with the largest admissible a span)
valley_cases = [
    ("sampling_n4_5200_1000_Nw6_overlap0p8.npz", "black", "o", [18,20]),
    ("sampling_n4_4200_550_Nw6_overlap0p8.npz", "blue", "s", [18, 18]),
]  


fig, ax = plt.subplots(1, 2, figsize=(10, 4))
axins = ax[0].inset_axes([0.43, 0.3, 0.5, 0.4])  # inset of (a): zoom on the rectangle ins_rect
ins_rect = [0.48, 0.02, 0.45, 0.14]  # region of (a) shown in the inset: [x0, y0, width, height] in axes fractions

avg_win = {}  # results file -> indices of the averaged windows (marked in the a, b vs y figure)

for fname, color, marker, manual_win in valley_cases:
    d = load_sampling_data(fname)

    # windows with fewer than 3 admissible a values are not fitted (NaN) and not plotted
    slope, b0, slope_err, b0_err, a_span = fit_valley(d, omega * d["loss_opt"])
    fitted = ~np.isnan(slope)
    y_mid = d["y_mid"]

    print(f"\n{fname}: {list(d['nstations'])}")
    print(f"{'win':>4} {'y_mid':>10} {'slope':>8} {'+-':>7} {'b0':>8} {'+-':>7} {'a_span':>7}")
    for i in range(len(y_mid)):
        print(
            f"{i:4d} {y_mid[i]:10.3e} {slope[i]:8.4f} {slope_err[i]:7.4f}"
            f" {b0[i]:8.4f} {b0_err[i]:7.4f} {a_span[i]:7.2f}"
        )

    # window(s) with the largest admissible a span (the longest, best-resolved valley); a_span is a multiple
    # of the a grid step, so windows within half a step of the maximum are tied and averaged
    if manual_win is not None:
        win_idx = np.arange(manual_win[0], manual_win[1] + 1)  # [first, last], inclusive
        print(f"manually chosen window(s): {win_idx} (y_mid = {y_mid[win_idx]}, a_span = {a_span[win_idx]})")
    else:
        da = d["a_smpl"][1] - d["a_smpl"][0]
        win_idx = np.flatnonzero(np.isclose(a_span, a_span.max(), rtol=0, atol=0.5 * da))
        print(f"window(s) with the largest a span: {win_idx} (y_mid = {y_mid[win_idx]}, a_span = {a_span.max():.2f})")
    avg_win[fname] = win_idx
    # uncertainty of the average: mean of the fit standard errors, i.e. the errors are taken as fully
    # correlated between the averaged windows (they overlap), which does not shrink them by 1/sqrt(n)
    print(
        f"slope (averaged over these windows): {np.nanmean(slope[win_idx]):.4f}"
        f" +- {np.nanmean(slope_err[win_idx]):.4f}"
    )
    print(
        f"intercept (averaged over these windows): {np.nanmean(b0[win_idx]):.4f}"
        f" +- {np.nanmean(b0_err[win_idx]):.4f}"
    )

    # (a) and its inset: slope; (b): intercept. Fitted windows: open symbols; averaged windows: solid
    Re_str = ", ".join(f"{r:.0f}" for r in d["Re_tau"][::-1])
    for axk, val, err, label in [
        (ax[0], slope, slope_err, rf"$Re_\tau = {Re_str}$"),
        (axins, slope, slope_err, None),
        (ax[1], b0, b0_err, None),
    ]:
        axk.plot(y_mid[win_idx], val[win_idx], marker, color=color)
        axk.errorbar(
            y_mid[fitted], val[fitted], yerr=err[fitted], fmt=marker, mfc="none", color=color, capsize=3,
            label=label,
        )

for j, ylabel in enumerate([r"$b_1-b_0$", r"$b_0$"]):
    ax[j].set_xscale("log")
    ax[j].set_xlabel(r"$y_w/\delta$")
    ax[j].set_ylabel(ylabel)
    ax[j].text(-0.15, 1.1, rf"$({chr(ord('a') + j)})$", transform=ax[j].transAxes, fontsize=16, va="top", ha="left")

ax[0].legend(frameon=False, fontsize=12)
ax[0].set_yticks(np.arange(0.8, 1.9, 0.5))


# freeze the (autoscaled) limits of (a), then map the corners of ins_rect from axes fractions to data
# coordinates (log x handled by transData); these are the inset limits
ax[0].set_xlim(ax[0].get_xlim())
ax[0].set_ylim(ax[0].get_ylim())
x0, y0, w, h = ins_rect
(ins_x0, ins_y0), (ins_x1, ins_y1) = (ax[0].transAxes - ax[0].transData).transform([[x0, y0], [x0 + w, y0 + h]])

axins.set_xscale("log")
axins.set_xlim(ins_x0, ins_x1)
axins.set_ylim(ins_y0, ins_y1)
axins.xaxis.set_minor_formatter(plt.NullFormatter())  # no minor tick labels on the short log axis
axins.tick_params(labelsize=10)

# rectangle on (a) marking the region shown in the inset
ax[0].indicate_inset([ins_x0, ins_y0, ins_x1 - ins_x0, ins_y1 - ins_y0], edgecolor="gray", alpha=0.8)

# single line from the middle of the rectangle's top edge to the middle of the inset's bottom edge
fig.add_artist(
    ConnectionPatch(
        xyA=(x0 + 0.5 * w, y0 + h), coordsA=ax[0].transAxes, xyB=(0.5, 0), coordsB=axins.transAxes,
        color="gray", alpha=0.8,
    )
)

plt.tight_layout()

fig.savefig(os.path.join(FIG_DIR, "ch_fit.pdf"), format="pdf", bbox_inches="tight")

plt.show()


# %% FIGURE: valley line b vs a

# valley b = b0 + slope * a, slope and b0 averaged over the windows chosen in the fit cell (avg_win, run it first)

fig, ax = plt.subplots(figsize=(5, 4.3))
a_line = np.array([0.0, 1.0])
line_styles = ["-", "-."]  # all lines black, told apart by line style, in valley_cases order

for (fname, color, marker, manual_win), ls in zip(valley_cases, line_styles):
    d = load_sampling_data(fname)
    slope, b0, slope_err, b0_err, _ = fit_valley(d, omega * d["loss_opt"])
    slope_avg = np.nanmean(slope[avg_win[fname]])
    b0_avg = np.nanmean(b0[avg_win[fname]])
    # same uncertainty convention as the fit cell: mean of the per-window standard errors (fully correlated)
    slope_avg_err = np.nanmean(slope_err[avg_win[fname]])
    b0_avg_err = np.nanmean(b0_err[avg_win[fname]])

    Re_str = ", ".join(f"{r:.0f}" for r in d["Re_tau"])  # stored order (reverse of the fit cell's legend)
    print(
        f"Re_tau = {Re_str} (windows {list(avg_win[fname])}):\n"
        f" b = ({b0_avg:.4f} +- {b0_avg_err:.4f}) + ({slope_avg:.4f} +- {slope_avg_err:.4f}) a"
    )
    label = rf"$Re_\tau = [{Re_str}]$"
    ax.plot(a_line, b0_avg + slope_avg * a_line, linestyle=ls, color="black", label=label)

# log law dU/dy = u_tau / (kappa y) collapses for any a = b
ax.plot(a_line, a_line, "-", color="black", linewidth=1, label="logarithmic law")

ax.set_xlabel(r"$a$")
ax.set_ylabel(r"$b$")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=12)

plt.tight_layout()

fig.savefig(os.path.join(FIG_DIR, "ch_ab_line.pdf"), format="pdf", bbox_inches="tight")

plt.show()


# %% FIGURE: a, b vs y

ab_files = [
    "sampling_n4_2000_180_Nw6_overlap0p8.npz",
    valley_cases[1][0],  # 4200_550 file from valley_cases
    valley_cases[0][0],  # 5200_1000 file from valley_cases
]  # results files in RES_DIR, one panel each

fig, ax = plt.subplots(1, len(ab_files), figsize=(15, 4))

for c, fname in enumerate(ab_files):
    ax[c].set_ylabel(r"$a,\ b$")
    ax[c].set_xlabel(r"$y_w/\delta$")

    if not os.path.exists(os.path.join(RES_DIR, fname)):
        print(f"{fname} not found, skipped")
        ax[c].text(0.5, 0.5, "not found", transform=ax[c].transAxes, ha="center", va="center")
        continue

    d = load_sampling_data(fname)
    alpha_min, alpha_max, beta_min, beta_max = exponent_ranges_from_mask(d, omega * d["loss_opt"])
    y_mid = d["y_mid"]

    Re_str = ", ".join(f"{r:.0f}" for r in d["Re_tau"][::-1])
    ax[c].set_title(rf"$Re_\tau = {Re_str}$")

    ax[c].fill_between(y_mid, alpha_min, alpha_max, alpha=0.15, color="black", label=r"$a$ range")
    ax[c].fill_between(y_mid, beta_min, beta_max, alpha=0.15, color="blue", label=r"$b$ range")
    ax[c].plot(y_mid, d["alpha_opt"], "ok", label=r"optimal $a$", markersize=7)
    ax[c].plot(y_mid, d["beta_opt"], "s", color="blue", alpha=0.6, label=r"optimal $b$", markersize=6)

    # windows averaged in the fit figure (avg_win is set by the fit cell, run it first): thin black strip just below the top of the axes, whose edges
    # lie midway (geometric mean, log axis) between the outermost averaged windows and their outside neighbours
    if fname in avg_win:
        i0, i1 = min(avg_win[fname]), max(avg_win[fname])
        y_lo = np.sqrt(y_mid[i0 - 1] * y_mid[i0]) if i0 > 0 else y_mid[i0]
        y_hi = np.sqrt(y_mid[i1] * y_mid[i1 + 1]) if i1 < len(y_mid) - 1 else y_mid[i1]
        ax[c].axvspan(y_lo, y_hi, ymin=0.955, ymax=0.97, color="black", linewidth=0)
        for y_edge in (y_lo, y_hi):  # short end ticks, bracket-like
            ax[c].axvline(y_edge, ymin=0.935, ymax=0.99, color="black", linewidth=1)

        # range covered by the averaged windows (lower limit of the leftmost, upper limit of the rightmost),
        # in outer and inner units of the reference station (the windows are defined on its y);
        # y/delta_nu = (y/delta) Re_tau
        st = d["st_idx"]
        win_lo = d["y_s"][i0] / d["delta"][st]
        win_hi = d["y_e"][i1] / d["delta"][st]
        re_st = d["Re_tau"][st]
        print(
            f"{fname}: averaged windows {list(avg_win[fname])}, reference station Re_tau = {re_st:.0f}\n"
            f"    y/delta    = [{win_lo:.4e}, {win_hi:.4e}]\n"
            f"    y/delta_nu = [{win_lo * re_st:.2f}, {win_hi * re_st:.2f}]"
        )

    # inner a = b = 0, outer a = b = 1
    ax[c].axhline(0, color="gray", linestyle=":", linewidth=1)
    ax[c].axhline(1, color="gray", linestyle=":", linewidth=1)

    ax[c].set_xlim(1.5e-3, 7e-1)
    ax[c].set_ylim(-0.2, 1.7)
    ax[c].set_yticks([0.0, 1.0])
    ax[c].set_xscale("log")

# legend order: optimal symbols first, then the ranges
handles, labels = ax[0].get_legend_handles_labels()
order = [2, 3, 0, 1]  # plotted as: a range, b range, optimal a, optimal b
ax[0].legend(
    [handles[i] for i in order],
    [labels[i] for i in order],
    frameon=False,
    ncol=2,
    fontsize=14,
    loc="upper left",
)

# panel labels: (a)-(c)
for k, axk in enumerate(ax.ravel()):
    axk.text(-0.11, 1.1, rf"$({chr(ord('a') + k)})$", transform=axk.transAxes, fontsize=16, va="top", ha="left")

plt.tight_layout()

fig.savefig(os.path.join(FIG_DIR, "ch_ab.pdf"), format="pdf", bbox_inches="tight")

plt.show()




# %% TABLE: Barenblatt power-law coefficients

# U+ = C (y+)^alpha with C = ln(Re_m)/sqrt(3) + 5/2, alpha = 3/(2 ln Re_m), Re_m = U_b (2 delta) / nu.
# U+ = int_0^y (dU/dy) dy / u_tau (trapezoidal), U_b+ = int_0^delta U+ dy / delta, Re_m = 2 U_b+ Re_tau.


def cumtrapz(f, x):
    """
    Cumulative trapezoidal integral of f over x, starting from 0.
    Inputs: f, x: (n,) arrays. Output: (n,) array, F[i] = int_{x[0]}^{x[i]} f dx.
    """
    return np.concatenate(([0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))))


barenblatt_files = [
    "sampling_n4_2000_180_Nw6_overlap0p8.npz",
    "sampling_n4_4200_550_Nw6_overlap0p8.npz",
    "sampling_n4_5200_1000_Nw6_overlap0p8.npz",
]  # results files in RES_DIR; each Re_tau station they contain is used once

profiles = {}  # Re_tau -> (y, dU/dy, delta, u_tau, delta_nu), each station once
for fname in barenblatt_files:
    d = load_sampling_data(fname)
    for k, re in enumerate(d["Re_tau"]):
        profiles.setdefault(
            round(re), (d["y"][k], d["Uy"][k], d["delta"][k], d["u_tau"][k], d["delta_tau"][k])
        )

print(f"\n{'Re_tau':>8} {'U_b+':>8} {'Re_m':>10} {'C':>8} {'alpha':>8}")
for re in sorted(profiles):
    y, dudy, delta, u_tau, _ = profiles[re]
    U_plus = cumtrapz(dudy, y) / u_tau
    Ub_plus = np.trapezoid(U_plus, y) / delta
    Re_m = 2 * Ub_plus * re
    C = np.log(Re_m) / np.sqrt(3) + 2.5
    alpha = 3 / (2 * np.log(Re_m))
    print(f"{re:8d} {Ub_plus:8.3f} {Re_m:10.0f} {C:8.4f} {alpha:8.4f}")

# %% FIGURE: dU+/dy+

# outer scaling: y/delta and (delta/U_b) dU/dy, U_b = int_0^delta U dy / delta (trapezoidal, as in the table above)
# reference power laws (delta/U_b) dU/dy = c (y/delta)^(-p), as (c, p, line style); c shifts the line up on the log axis
ref_lines = [
    (0.23, 0.807, "-."),
    (0.24, 0.849, (0, (2, 2))),
    (0.24, 1, ":"),
]

# (b)-(d): inner units, compensated gradient (y+)^p dU+/dy+ = y^p delta_nu^(1-p) (dU/dy) / u_tau vs y+ = y/delta_nu;
# p = 1: y dU/dy / u_tau; p < 1 (= 1 - alpha): a Barenblatt profile U+ = C (y+)^alpha is flat at C alpha
comp_powers = [ref_lines[2][1], ref_lines[0][1], ref_lines[1][1]]  # p for panels (b), (c), (d), taken from ref_lines

fig, axs = plt.subplots(2, 2, figsize=(12, 9))
ax = axs[0, 0]  # (a): outer scaling
ax_comp = [axs[0, 1], axs[1, 0], axs[1, 1]]  # (b)-(d)
re_plot = sorted(profiles)[1:]  # all stations except the lowest Re_tau
colors = plt.cm.copper(np.linspace(0.15, 0.85, len(re_plot)))  # one colour per station

for color, re in zip(colors, re_plot[::-1]):  # highest Re_tau first, darkest colour
    y, dudy, delta, u_tau, delta_nu = profiles[re]
    U_b = np.trapezoid(cumtrapz(dudy, y), y) / delta  # bulk velocity
    eta = y / delta
    dudy_outer = dudy * delta / U_b
    ax.plot(eta[1:], dudy_outer[1:], "-", color=color, label=rf"$Re_\tau = {re}$")  # skip y = 0 on the log axis

    y_plus = y / delta_nu
    dudy_plus = dudy * delta_nu / u_tau
    for k, (axk, p) in enumerate(zip(ax_comp, comp_powers)):
        if (k == 1 and re == re_plot[-1]) or (k == 2 and re == re_plot[0]):
            continue  # (c): no highest Re_tau; (d): no lowest Re_tau
        axk.plot(
            y_plus[1:], y_plus[1:] ** p * dudy_plus[1:], "-", color=color, label=rf"$Re_\tau = {re}$"
        )

eta_ref = np.logspace(-3, 0, 200)
for c, p, ls in ref_lines:
    label = rf"$(y/\delta)^{{-{p}}}$"
    ax.plot(eta_ref, c * eta_ref ** (-p), linestyle=ls, color="k", linewidth=1.0, zorder=3, label=label)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1e-3, 1)
ax.set_xlabel(r"$y/\delta$")
ax.set_ylim(5e-2, 3e2)
ax.set_ylabel(r"$(\delta/U_b)\mathrm{d}\overline{U}/\mathrm{d}y$")
ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.tick_params(axis="x", which="minor", length=2)
ax.tick_params(axis="x", which="major", length=4)
ax.legend(frameon=False, fontsize=12, ncol=2, )

for axk, p in zip(ax_comp, comp_powers):
    p_str = "" if p == 1 else rf"^{{{p}}}"
    axk.set_xscale("log")
    axk.set_xlim(10, 1e4)
    axk.set_xlabel(r"$y/\delta_\nu$")
    axk.set_ylabel(rf"$(y/\delta_\nu){p_str}\,(\delta_\nu/u_\tau)\,\mathrm{{d}}\overline{{U}}/\mathrm{{d}}y$")
    axk.xaxis.set_minor_formatter(NullFormatter())


ax_comp[0].set_ylim(2, 3.5)
ax_comp[0].set_yticks([2, 2.5, 3, 3.5])

kappa = 0.384 
ax_comp[0].axhline(1 / kappa, color="k", linestyle="--", linewidth=1.0)

# panel labels: (a)-(d)
for k, axk in enumerate(axs.ravel()):
    axk.text(-0.15, 1.1, rf"$({chr(ord('a') + k)})$", transform=axk.transAxes, fontsize=16, va="top", ha="left")


plt.tight_layout()

fig.savefig(os.path.join(FIG_DIR, "ch_dudy.pdf"), format="pdf", bbox_inches="tight")

plt.show()

"""
Description:
    - Post-processing of synthetic_case/syn_sliding_window.py (sliding window)
    - Loads results/syn_sampling_*.npz and plots the optimal a, b (m, n in the figures) vs window location,
      with the range of admissible (a, b)
    - Figures (saved in FIG_DIR):
        syn_fit.pdf: slope and intercept of the loss valley b = b0 + slope * a in each window, with and without
            an overlap correction (gamma, lam)
        syn_fit_span.pdf: span of the admissible a along the valley in each window (cases as syn_fit.pdf)
        syn_mn_Nw5.pdf: Nw = 5, noise free, with and without the overlap correction
        syn_mn_Nw.pdf: Nw = 3, 5, 8
        syn_mn_omega.pdf: different mult_factor (Nw = 4)
        syn_fit_Nw8.pdf: as syn_fit.pdf, case A only, first window selected
        syn_inner_outer_corr.pdf: n0 and 1 - n1 vs window location, absolute s range, several station ranges
        syn_complete.pdf: (a) |n0| + |1 - n1| vs window location and (b) its minimum over the windows vs t_mid
    - Table (printed): valley slope and intercept vs admissible criterion and Nw

    - s~ = s / (s_o**a * s_i**(1-a)),  q~ = q * (s_o**b * s_i**(1-b))**p_s / A
    - Ground truth: inner a = b = 0, outer a = b = 1

"""

# %% load the necessary libraries and functions
# load the necessary libraries and functions ###################################
# load the necessary libraries and functions ###################################
# load the necessary libraries and functions ###################################
# load the necessary libraries and functions ###################################
import os
import re

import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES_DIR = os.path.join(PROJECT_ROOT, "synthetic_case", "results")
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


def parse_sampling_filename(fname):
    """
    Extract the run settings from a sampling results file name.
    Input: fname: e.g. "syn_sampling_noise0.01_160_10_n5_ref10_Nw4_overlap0p8.npz", optionally with an
           overlap-correction tag, e.g. "_gam0.05_lam0.03", a legacy "_cubic" suffix and an "_abs" suffix
           (s range given in absolute units) before ".npz".
    Output: dict with noise, t_max, t_min (largest/smallest station), n_stations, t_ref (reference station),
            Nw (number of windows) and overlap (fraction of interval overlap).
    """
    match = re.fullmatch(
        r"syn_sampling_noise(?P<noise>[0-9.eE+-]+)_(?P<t_max>\d+)_(?P<t_min>\d+)"
        r"_n(?P<n_stations>\d+)_ref(?P<t_ref>\d+)_Nw(?P<Nw>\d+)_overlap(?P<overlap>[0-9p]+)"
        r"(?:_gam[0-9.eE+-]+_lam[0-9.eE+-]+)?(?:_cubic)?(?:_abs)?\.npz",
        os.path.basename(fname),
    )
    if match is None:
        raise ValueError(f"Unexpected sampling file name: {fname}")

    return {
        "noise": float(match["noise"]),
        "t_max": int(match["t_max"]),
        "t_min": int(match["t_min"]),
        "n_stations": int(match["n_stations"]),
        "t_ref": int(match["t_ref"]),
        "Nw": int(match["Nw"]),
        "overlap": float(match["overlap"].replace("p", ".")),
    }


def load_sampling_data(fname):
    """
    Load the sampling results of one run.
    Input: fname: results file name in RES_DIR (saved by syn_sliding_window.py).
    Output: dict with the saved arrays, plus the run settings parsed from the file name and
            s_mid: (n_windows,) window centres on the reference profile (geometric mean of s_s and s_e).
    """
    data = np.load(os.path.join(RES_DIR, fname))
    print(f"loaded: {fname}")

    d = {key: data[key] for key in data.files}
    for key in ["nsample", "st_idx", "p_s"]:
        d[key] = d[key].item()

    d.update(parse_sampling_filename(fname))
    d["s_mid"] = np.sqrt(d["s_s"] * d["s_e"])

    return d


# %% Sampling processing
# Sampling processing ##########################################################
# Sampling processing ##########################################################
# Sampling processing ##########################################################
# Sampling processing ##########################################################
def exponent_ranges_from_mask(d, loss_criterion, mult_factor=None, J_dev=None):
    """
    Range of a and b over the admissible sampled (a, b), for each window.
    Admissible: "relative": loss < mult_factor * loss_opt;  "noise": loss < 2 * noise**2 + J_dev.
    Only the argument of the chosen criterion is needed (mult_factor or J_dev).
    """
    n_win = len(d["s_s"])

    alpha_min = np.zeros(n_win)
    alpha_max = np.zeros(n_win)
    beta_min = np.zeros(n_win)
    beta_max = np.zeros(n_win)

    for i in range(n_win):
        if loss_criterion == "relative":
            mask4loss = d["loss_smpl"][i] < d["loss_opt"][i] * mult_factor
        else:
            mask4loss = d["loss_smpl"][i] < 2.0 * d["noise"] ** 2 + J_dev
        j_indices, k_indices = np.where(mask4loss)

        if len(j_indices) > 0:
            alpha_min[i] = d["a_smpl"][j_indices.min()]
            alpha_max[i] = d["a_smpl"][j_indices.max()]
            beta_min[i] = d["b_smpl"][k_indices.min()]
            beta_max[i] = d["b_smpl"][k_indices.max()]
        else:
            alpha_min[i] = alpha_max[i] = d["alpha_opt"][i]
            beta_min[i] = beta_max[i] = d["beta_opt"][i]

    return alpha_min, alpha_max, beta_min, beta_max


def fit_valley(d, loss_criterion, mult_factor=None, J_dev=None, min_points=20):
    """
    Fit the loss valley of each window with a straight line b = b0 + slope * a.
    For each sampled a, the valley floor b*(a) is the sampled b with the smallest loss; only the a values whose
    b*(a) is admissible (see exponent_ranges_from_mask) and not on the edge of the b grid are fitted.
    """
    n_win = len(d["s_s"])
    slope = np.full(n_win, np.nan)
    b0 = np.full(n_win, np.nan)
    slope_err = np.full(n_win, np.nan)
    b0_err = np.full(n_win, np.nan)
    a_span = np.zeros(n_win)

    for i in range(n_win):
        kb = np.argmin(d["loss_smpl"][i], axis=1)  # b index of the valley floor for each a
        if loss_criterion == "relative":
            ok = (d["loss_smpl"][i] < d["loss_opt"][i] * mult_factor).any(axis=1)
        else:
            ok = (d["loss_smpl"][i] < 2.0 * d["noise"] ** 2 + J_dev).any(axis=1)
        ok &= (kb > 0) & (kb < len(d["b_smpl"]) - 1)

        if ok.sum() >= min_points:
            p, C = np.polyfit(d["a_smpl"][ok], d["b_smpl"][kb[ok]], 1, cov=True)
            slope[i], b0[i] = p
            slope_err[i], b0_err[i] = np.sqrt(np.diag(C))
            a_span[i] = d["a_smpl"][ok].max() - d["a_smpl"][ok].min()

    return slope, b0, slope_err, b0_err, a_span


def predict_valley(d):
    """
    Valley in the overlap for the constant correction q -> q * (s/s_o)**gamma * (s/s_i)**lam:
        slope = 1 - (gamma + lam) / p_s,  b0 = gamma / p_s  (gamma = lam = 0: slope 1, b0 0).
    Valid where F_i and F_o are close to 1, i.e. away from the ends of the overlap.
    """
    gamma = float(d["gamma"])
    lam = float(d["lam"])
    p_s = d["p_s"]

    return 1 - (gamma + lam) / p_s, gamma / p_s


# %% FIGURE: fit - slope - intercept
# fit - slope - intercept ######################################################
# fit - slope - intercept ######################################################
# fit - slope - intercept ######################################################
# fit - slope - intercept ######################################################
# b = b0 + slope * a within each window, compared with the prediction (predict_valley):
#   A: no correction        -> slope 1, b0 0
#   B: constant gamma, lam  -> slope 1 - (gamma + lam)/p_s, b0 gamma/p_s

valley_cases = [  # (label, file, colour, marker, [first, last] windows to average, inclusive; None: largest a span)
    ("A", "syn_sampling_noise0.0_3600_1300_n5_ref3600_Nw5_overlap0p8.npz", "black", "o", [10, 11]),
    ("B", "syn_sampling_noise0.0_3600_1300_n5_ref3600_Nw5_overlap0p8_gam0.05_lam0.03.npz", "blue", "o", [10, 11]),
]

loss_criterion = "noise"
J_dev = 0.001
ab_lim = (-1.0, 2.0)

# ---- load ----
fits = []  # one dict per case found
for label, fname, color, marker, manual_win in valley_cases:
    if not os.path.exists(os.path.join(RES_DIR, fname)):
        print(f"case {label}: {fname} not found, skipped")
        continue

    d = load_sampling_data(fname)
    # keep only the sampled a, b in ab_lim (the same range for runs sampled on different grids);
    # loss_smpl: (n_windows, n_a, n_b)
    ia = (d["a_smpl"] >= ab_lim[0]) & (d["a_smpl"] <= ab_lim[1])
    ib = (d["b_smpl"] >= ab_lim[0]) & (d["b_smpl"] <= ab_lim[1])
    d["a_smpl"] = d["a_smpl"][ia]
    d["b_smpl"] = d["b_smpl"][ib]
    d["loss_smpl"] = d["loss_smpl"][:, ia][:, :, ib]

    # fit every window with >= 3 admissible a values (open markers); windows with fewer are not plotted
    slope, b0, slope_err, b0_err, a_span = fit_valley(d, loss_criterion, J_dev=J_dev, min_points=3)
    slope_pred, b0_pred = predict_valley(d)

    # correction recovered by inverting the prediction: gamma = p_s * b0, lam = p_s * (1 - slope) - gamma
    gam_rec = d["p_s"] * b0
    lam_rec = d["p_s"] * (1 - slope) - gam_rec

    if manual_win is not None:
        win_idx = np.arange(manual_win[0], manual_win[1] + 1)  # windows first..last, inclusive
    else:
        da = d["a_smpl"][1] - d["a_smpl"][0]
        win_idx = np.flatnonzero(np.isclose(a_span, a_span.max(), rtol=0, atol=0.5 * da))

    fits.append(
        dict(label=label, color=color, marker=marker, manual=manual_win is not None, d=d, s_mid=d["s_mid"],
             slope=slope, b0=b0, slope_err=slope_err, b0_err=b0_err, a_span=a_span,
             slope_pred=slope_pred, b0_pred=b0_pred, gam_rec=gam_rec, lam_rec=lam_rec, win_idx=win_idx)
    )

if not fits:
    raise FileNotFoundError(f"none of the valley_cases files found in {RES_DIR}")

# ---- print ----
for f in fits:
    s_mid, win_idx = f["s_mid"], f["win_idx"]
    print(f"\ncase {f['label']}: gamma = {float(f['d']['gamma']):g}, lam = {float(f['d']['lam']):g}")
    print(
        f"{'win':>4} {'s_mid':>10} {'slope':>8} {'+-':>7} {'pred':>8} {'b0':>8} {'+-':>7} {'pred':>8}"
        f" {'a_span':>7} {'gam_rec':>8} {'lam_rec':>8}"
    )
    for i in range(len(s_mid)):
        print(
            f"{i:4d} {s_mid[i]:10.3e} {f['slope'][i]:8.4f} {f['slope_err'][i]:7.4f} {f['slope_pred']:8.4f}"
            f" {f['b0'][i]:8.4f} {f['b0_err'][i]:7.4f} {f['b0_pred']:8.4f}"
            f" {f['a_span'][i]:7.2f} {f['gam_rec'][i]:8.4f} {f['lam_rec'][i]:8.4f}"
        )

    if f["manual"]:
        print(f"manually chosen window(s): {win_idx} (s_mid = {s_mid[win_idx]}, a_span = {f['a_span'][win_idx]})")
    else:
        print(
            f"window(s) with the largest a span: {win_idx} (s_mid = {s_mid[win_idx]}, "
            f"a_span = {f['a_span'].max():.2f})"
        )
    print(f"slope (averaged over these windows): {np.nanmean(f['slope'][win_idx]):.4f}")
    print(f"intercept (averaged over these windows): {np.nanmean(f['b0'][win_idx]):.4f}")
    print(f"gamma (averaged over these windows): {np.nanmean(f['gam_rec'][win_idx]):.4f}")
    print(f"lambda (averaged over these windows): {np.nanmean(f['lam_rec'][win_idx]):.4f}")

# ---- plot ----
fig, ax = plt.subplots(1, 2, figsize=(10, 4))

for f in fits:
    s_mid, win_idx, short = f["s_mid"], f["win_idx"], np.isnan(f["slope"])
    color, marker = f["color"], f["marker"]

    ax[0].plot(s_mid[win_idx], f["slope"][win_idx], marker, color=color)  # windows averaged: solid
    ax[0].errorbar(
        s_mid[~short], f["slope"][~short], yerr=f["slope_err"][~short], fmt=marker, mfc="none", color=color,
        capsize=3,
    )
    ax[0].axhline(f["slope_pred"], color=color, linewidth=1)  # prediction is constant over windows

    ax[1].plot(s_mid[win_idx], f["b0"][win_idx], marker, color=color)  # windows averaged: solid
    ax[1].errorbar(
        s_mid[~short], f["b0"][~short], yerr=f["b0_err"][~short], fmt=marker, mfc="none", color=color,
        capsize=3,
    )
    ax[1].axhline(f["b0_pred"], color=color, linewidth=1)

for j, ylabel in enumerate([r"$n_1-n_0$", r"$n_0$"]):
    ax[j].set_xscale("log")
    ax[j].set_xlabel(r"$s_w$")
    ax[j].set_ylabel(ylabel)
    ax[j].text(
        -0.15,
        1.1,
        rf"$({chr(ord('a') + j)})$",
        transform=ax[j].transAxes,
        fontsize=16,
        va="top",
        ha="left",
    )

ax[0].set_ylim(0.2, 1.6)
ax[0].set_yticks(np.arange(0.3, 1.9, 0.4))
ax[1].set_ylim(-0.6, 0.2)

plt.tight_layout()

fig.savefig(os.path.join(FIG_DIR, "syn_fit.pdf"), format="pdf", bbox_inches="tight")

plt.show()

# span of the admissible a along the valley (a_span = 0: fewer than min_points admissible a)
fig, ax = plt.subplots(figsize=(5, 4))

for f in fits:
    ax.plot(f["s_mid"], f["a_span"], f["marker"] + "-", mfc="none", color=f["color"], label=f"case {f['label']}")

ax.set_xscale("log")
ax.set_xlabel(r"$s_w$")
ax.set_ylabel(r"admissible $m$ span")
ax.legend(frameon=False, fontsize=12)

plt.tight_layout()

fig.savefig(os.path.join(FIG_DIR, "syn_fit_span.pdf"), format="pdf", bbox_inches="tight")

plt.show()

# %% FIGURE: Nw = 5 noise free
# Nw = 5 noise free ############################################################
# Nw = 5 noise free ############################################################
# Nw = 5 noise free ############################################################
# Nw = 5 noise free ############################################################
files = [  # one row per case, one column per station set
    [  # no correction
        "syn_sampling_noise0.0_160_10_n5_ref160_Nw5_overlap0p8.npz",
        "syn_sampling_noise0.0_1300_300_n5_ref1300_Nw5_overlap0p8.npz",
        "syn_sampling_noise0.0_2400_600_n5_ref2400_Nw5_overlap0p8.npz",
        "syn_sampling_noise0.0_3600_1300_n5_ref3600_Nw5_overlap0p8.npz",
    ],
    [  # overlap correction gamma = 0.05, lam = 0.03
        "syn_sampling_noise0.0_160_10_n5_ref160_Nw5_overlap0p8_gam0.05_lam0.03.npz",
        "syn_sampling_noise0.0_1300_300_n5_ref1300_Nw5_overlap0p8_gam0.05_lam0.03.npz",
        "syn_sampling_noise0.0_2400_600_n5_ref2400_Nw5_overlap0p8_gam0.05_lam0.03.npz",
        "syn_sampling_noise0.0_3600_1300_n5_ref3600_Nw5_overlap0p8_gam0.05_lam0.03.npz",
    ],
]

loss_criterion = "noise"
J_dev = 0.001
# x range of each column; columns are the station sets t = 10-160, 300-1300, 600-2400, 1300-3600
xlims = [(2e-4, 4e2), (3e-5, 3e3), (2e-5, 5e3), (2e-5, 8e3)]

# windows averaged in the fit cell, marked by a strip
avg_win = {
    "syn_sampling_noise0.0_3600_1300_n5_ref3600_Nw5_overlap0p8.npz": [10, 11],
    "syn_sampling_noise0.0_3600_1300_n5_ref3600_Nw5_overlap0p8_gam0.05_lam0.03.npz": [10, 11],
}

n_rows, n_cols = len(files), len(files[0])

# ---- load ----
data = [[None] * n_cols for _ in range(n_rows)]  # None: file not found
for r in range(n_rows):
    for c in range(n_cols):
        fname = files[r][c]
        if not os.path.exists(os.path.join(RES_DIR, fname)):
            print(f"{fname} not found, skipped")
            continue
        d = load_sampling_data(fname)
        d["alpha_min"], d["alpha_max"], d["beta_min"], d["beta_max"] = exponent_ranges_from_mask(
            d, loss_criterion, J_dev=J_dev
        )
        data[r][c] = d

# ---- print ----
# range covered by the averaged windows (lower limit of the leftmost, upper limit of the rightmost), on the
# reference station (the windows are defined on its s), in inner and outer units
for r in range(n_rows):
    for c in range(n_cols):
        fname, d = files[r][c], data[r][c]
        if d is None or fname not in avg_win:
            continue
        i0, i1 = min(avg_win[fname]), max(avg_win[fname])
        st = d["st_idx"]
        win_lo, win_hi = d["s_s"][i0], d["s_e"][i1]
        print(
            f"{fname}: averaged windows {list(avg_win[fname])}, reference station t = {d['t'][st]:g}\n"
            f"    s       = [{win_lo:.4e}, {win_hi:.4e}]\n"
            f"    s / s_i = [{win_lo / d['s_i'][st]:.4e}, {win_hi / d['s_i'][st]:.4e}]\n"
            f"    s / s_o = [{win_lo / d['s_o'][st]:.4e}, {win_hi / d['s_o'][st]:.4e}]"
        )

# ---- plot ----
fig, ax = plt.subplots(n_rows, n_cols, figsize=(18, 7.5))

for r in range(n_rows):
    for c in range(n_cols):
        fname, d = files[r][c], data[r][c]

        if c == 0:
            ax[r, c].set_ylabel(r"$m,\ n$")
        if r == n_rows - 1:
            ax[r, c].set_xlabel(r"$s_w$")

        if d is None:
            ax[r, c].text(
                0.5,
                0.5,
                "not found",
                transform=ax[r, c].transAxes,
                ha="center",
                va="center",
            )
            continue

        s_mid = d["s_mid"]

        if r == 0:
            t_str = ", ".join(f"{ti:g}" for ti in np.sort(d["t"]))
            ax[r, c].set_title(rf"$t = {t_str}$")

        ax[r, c].fill_between(
            s_mid, d["alpha_min"], d["alpha_max"], alpha=0.15, color="black", label=r"$m$ range"
        )
        ax[r, c].fill_between(
            s_mid, d["beta_min"], d["beta_max"], alpha=0.15, color="blue", label=r"$n$ range"
        )
        ax[r, c].plot(s_mid, d["alpha_opt"], "ok", label=r"optimal $m$", markersize=7)
        ax[r, c].plot(
            s_mid,
            d["beta_opt"],
            "s",
            color="blue",
            alpha=0.6,
            label=r"optimal $n$",
            markersize=6,
        )

        if fname in avg_win:
            i0, i1 = min(avg_win[fname]), max(avg_win[fname])
            s_lo = np.sqrt(s_mid[i0 - 1] * s_mid[i0]) if i0 > 0 else s_mid[i0]
            s_hi = np.sqrt(s_mid[i1] * s_mid[i1 + 1]) if i1 < len(s_mid) - 1 else s_mid[i1]
            ax[r, c].axvspan(s_lo, s_hi, ymin=0.955, ymax=0.97, color="black", linewidth=0)
            for s_edge in (s_lo, s_hi):  # short end ticks, bracket-like
                ax[r, c].axvline(s_edge, ymin=0.935, ymax=0.99, color="black", linewidth=1)

        # ground truth (inner a = b = 0, outer a = b = 1)
        ax[r, c].axhline(0, color="gray", linestyle=":", linewidth=1)
        ax[r, c].axhline(1, color="gray", linestyle=":", linewidth=1)

        ax[r, c].set_ylim(-1.0, 2.0)
        ax[r, c].set_yticks(np.arange(-1.0, 2.5, 1.0))
        ax[r, c].set_xscale("log")
        ax[r, c].set_xlim(xlims[c])

    ax[r, 0].set_xticks([1e-3, 1e-1, 1e1])

handles, labels = ax[0, 0].get_legend_handles_labels()
order = [2, 3, 0, 1]  # plotted as: m range, n range, optimal m, optimal n
ax[0, 0].legend(
    [handles[i] for i in order],
    [labels[i] for i in order],
    frameon=False,
    ncol=2,
    fontsize=14,
    loc="upper left",
)

# panel labels: (a)-(d) no correction, (e)-(h) gamma = 0.05, lam = 0.03
for k, axk in enumerate(ax.ravel()):
    axk.text(
        -0.15,
        1.1,
        rf"$({chr(ord('a') + k)})$",
        transform=axk.transAxes,
        fontsize=16,
        va="top",
        ha="left",
    )

plt.tight_layout()

fig.savefig(
    os.path.join(FIG_DIR, "syn_mn_Nw5.pdf"),
    format="pdf",
    bbox_inches="tight",
)

plt.show()

# %% FIGURE: Nw = 3, 5, 8
# Nw = 3, 5, 8 #################################################################
# Nw = 3, 5, 8 #################################################################
# Nw = 3, 5, 8 #################################################################
# Nw = 3, 5, 8 #################################################################
files = [  # one row per Nw, one column per station set
    [
        "syn_sampling_noise0.03_160_10_n5_ref160_Nw3_overlap0p8.npz",
        "syn_sampling_noise0.03_1300_300_n5_ref1300_Nw3_overlap0p8.npz",
        "syn_sampling_noise0.03_2400_600_n5_ref2400_Nw3_overlap0p8.npz",
        "syn_sampling_noise0.03_3600_1300_n5_ref3600_Nw3_overlap0p8.npz",
    ],
    [
        "syn_sampling_noise0.03_160_10_n5_ref160_Nw5_overlap0p8.npz",
        "syn_sampling_noise0.03_1300_300_n5_ref1300_Nw5_overlap0p8.npz",
        "syn_sampling_noise0.03_2400_600_n5_ref2400_Nw5_overlap0p8.npz",
        "syn_sampling_noise0.03_3600_1300_n5_ref3600_Nw5_overlap0p8.npz",
    ],
    [
        "syn_sampling_noise0.03_160_10_n5_ref160_Nw8_overlap0p8.npz",
        "syn_sampling_noise0.03_1300_300_n5_ref1300_Nw8_overlap0p8.npz",
        "syn_sampling_noise0.03_2400_600_n5_ref2400_Nw8_overlap0p8.npz",
        "syn_sampling_noise0.03_3600_1300_n5_ref3600_Nw8_overlap0p8.npz",
    ],
]

loss_criterion = "noise"
J_dev = 0.001
# x range of each column; columns are the station sets t = 10-160, 300-1300, 600-2400, 1300-3600
xlims = [(2e-4, 4e2), (3e-5, 3e3), (2e-5, 5e3), (2e-5, 8e3)]

n_rows, n_cols = len(files), len(files[0])

# ---- load ----
data = [[None] * n_cols for _ in range(n_rows)]  # None: file not found
for r in range(n_rows):
    for c in range(n_cols):
        fname = files[r][c]
        if not os.path.exists(os.path.join(RES_DIR, fname)):
            print(f"{fname} not found, skipped")
            continue
        d = load_sampling_data(fname)
        d["alpha_min"], d["alpha_max"], d["beta_min"], d["beta_max"] = exponent_ranges_from_mask(
            d, loss_criterion, J_dev=J_dev
        )
        data[r][c] = d

# ---- plot ----
fig, ax = plt.subplots(n_rows, n_cols, figsize=(18, 10), sharex="col", sharey=True)

for r in range(n_rows):
    for c in range(n_cols):
        d = data[r][c]

        if c == 0:
            ax[r, c].set_ylabel(r"$m,\ n$")
        if r == n_rows - 1:
            ax[r, c].set_xlabel(r"$s_w$")

        if d is None:
            ax[r, c].text(
                0.5,
                0.5,
                "not found",
                transform=ax[r, c].transAxes,
                ha="center",
                va="center",
            )
            continue

        s_mid = d["s_mid"]

        if r == 0:
            t_str = ", ".join(f"{ti:g}" for ti in np.sort(d["t"]))
            ax[r, c].set_title(rf"$t = {t_str}$")

        ax[r, c].fill_between(
            s_mid, d["alpha_min"], d["alpha_max"], alpha=0.15, color="black", label=r"$m$ range"
        )
        ax[r, c].fill_between(
            s_mid, d["beta_min"], d["beta_max"], alpha=0.15, color="blue", label=r"$n$ range"
        )
        ax[r, c].plot(s_mid, d["alpha_opt"], "ok", label=r"optimal $m$", markersize=7)
        ax[r, c].plot(
            s_mid,
            d["beta_opt"],
            "s",
            color="blue",
            alpha=0.6,
            label=r"optimal $n$",
            markersize=6,
        )

        # ground truth (inner a = b = 0, outer a = b = 1)
        ax[r, c].axhline(0, color="gray", linestyle=":", linewidth=1)
        ax[r, c].axhline(1, color="gray", linestyle=":", linewidth=1)

        ax[r, c].set_ylim(-1.0, 2.0)
        ax[r, c].set_xscale("log")
        ax[r, c].tick_params(
            labelbottom=True, labelleft=True
        )  # sharex="col" / sharey=True hide them on the upper rows / right columns

ax[0, 0].set_yticks(np.arange(-1.0, 2.5, 1.0))

handles, labels = ax[0, 0].get_legend_handles_labels()
order = [2, 3, 0, 1]  # plotted as: m range, n range, optimal m, optimal n
ax[0, 0].legend(
    [handles[i] for i in order],
    [labels[i] for i in order],
    frameon=False,
    ncol=2,
    fontsize=14,
    loc="upper left",
)

for c in range(n_cols):
    ax[0, c].set_xlim(xlims[c])
    if c == 0:
        ax[0, c].set_xticks([1e-3, 1e-1, 1e1])

# panel labels: (a)-(d) Nw = 3, (e)-(h) Nw = 5, (i)-(l) Nw = 8
for k, axk in enumerate(ax.ravel()):
    axk.text(
        -0.15,
        1.1,
        rf"$({chr(ord('a') + k)})$",
        transform=axk.transAxes,
        fontsize=16,
        va="top",
        ha="left",
    )

plt.tight_layout()

fig.savefig(os.path.join(FIG_DIR, "syn_mn_Nw.pdf"), format="pdf", bbox_inches="tight")

plt.show()

# %% FIGURE: mult_factor
# mult_factor ##################################################################
# mult_factor ##################################################################
# mult_factor ##################################################################
# mult_factor ##################################################################
files = [  # one per column; the same files in every row
    "syn_sampling_noise0.03_160_10_n5_ref160_Nw4_overlap0p8.npz",
    "syn_sampling_noise0.03_1300_300_n5_ref1300_Nw4_overlap0p8.npz",
    "syn_sampling_noise0.03_2400_600_n5_ref2400_Nw4_overlap0p8.npz",
    "syn_sampling_noise0.03_3600_1300_n5_ref3600_Nw4_overlap0p8.npz",
]
loss_criterion = "relative"
mult_list = [1.1, 1.2, 1.5, 1.9]  # one row per mult_factor
# x range of each column; columns are the station sets t = 10-160, 300-1300, 600-2400, 1300-3600
xlims = [(2e-4, 4e2), (3e-5, 3e3), (2e-5, 5e3), (2e-5, 8e3)]

n_rows, n_cols = len(mult_list), len(files)

# ---- load ----
data = []  # one per column; None: file not found
for fname in files:
    if not os.path.exists(os.path.join(RES_DIR, fname)):
        print(f"{fname} not found, skipped")
        data.append(None)
        continue
    data.append(load_sampling_data(fname))

# ranges[r][c]: (alpha_min, alpha_max, beta_min, beta_max) for mult_list[r] and files[c]
ranges = [
    [None if d is None else exponent_ranges_from_mask(d, loss_criterion, mult_factor=mult_factor) for d in data]
    for mult_factor in mult_list
]

# ---- plot ----
fig, ax = plt.subplots(n_rows, n_cols, figsize=(18, 13.3), sharex="col", sharey=True)

for r in range(n_rows):
    for c in range(n_cols):
        d = data[c]

        if c == 0:
            ax[r, c].set_ylabel(r"$m,\ n$")
        if r == n_rows - 1:
            ax[r, c].set_xlabel(r"$s_w$")

        if d is None:
            ax[r, c].text(
                0.5,
                0.5,
                "not found",
                transform=ax[r, c].transAxes,
                ha="center",
                va="center",
            )
            continue

        alpha_min, alpha_max, beta_min, beta_max = ranges[r][c]
        s_mid = d["s_mid"]

        if r == 0:
            t_str = ", ".join(f"{ti:g}" for ti in np.sort(d["t"]))
            ax[r, c].set_title(rf"$t = {t_str}$")

        ax[r, c].fill_between(
            s_mid, alpha_min, alpha_max, alpha=0.15, color="black", label=r"$m$ range"
        )
        ax[r, c].fill_between(
            s_mid, beta_min, beta_max, alpha=0.15, color="blue", label=r"$n$ range"
        )
        ax[r, c].plot(s_mid, d["alpha_opt"], "ok", label=r"optimal $m$", markersize=7)
        ax[r, c].plot(
            s_mid,
            d["beta_opt"],
            "s",
            color="blue",
            alpha=0.6,
            label=r"optimal $n$",
            markersize=6,
        )

        # ground truth (inner a = b = 0, outer a = b = 1)
        ax[r, c].axhline(0, color="gray", linestyle=":", linewidth=1)
        ax[r, c].axhline(1, color="gray", linestyle=":", linewidth=1)

        ax[r, c].set_ylim(-1.0, 2.0)
        ax[r, c].set_xscale("log")
        ax[r, c].tick_params(
            labelbottom=True, labelleft=True
        )  # sharex="col" / sharey=True hide them on the upper rows / right columns

ax[0, 0].set_yticks(np.arange(-1.0, 2.5, 1.0))
handles, labels = ax[0, 0].get_legend_handles_labels()
order = [2, 3, 0, 1]  # plotted as: m range, n range, optimal m, optimal n
ax[0, 0].legend(
    [handles[i] for i in order],
    [labels[i] for i in order],
    frameon=False,
    ncol=2,
    fontsize=14,
    loc="upper left",
)

for c in range(n_cols):
    ax[0, c].set_xlim(xlims[c])
    if c == 0:
        ax[0, c].set_xticks([1e-3, 1e-1, 1e1])

# panel labels: (a)-(d), (e)-(h), (i)-(l), (m)-(p), row by row
for k, axk in enumerate(ax.ravel()):
    axk.text(
        -0.15,
        1.1,
        rf"$({chr(ord('a') + k)})$",
        transform=axk.transAxes,
        fontsize=16,
        va="top",
        ha="left",
    )

plt.tight_layout()

fig.savefig(
    os.path.join(FIG_DIR, "syn_mn_omega.pdf"), format="pdf", bbox_inches="tight"
)

plt.show()



# %% TABLE: valley slope and intercept vs criterion and Nw
# valley slope and intercept vs criterion and Nw ###############################
# valley slope and intercept vs criterion and Nw ###############################
# valley slope and intercept vs criterion and Nw ###############################
# valley slope and intercept vs criterion and Nw ###############################
# slope (n1 - n0) and intercept (n0) averaged over the window(s) with the largest admissible a span,
# as in the fit cell above, for case A (no correction) and case B (constant gamma, lam);
# 1 - n1 = 1 - (slope + n0) (prediction: lam / p_s)
files = {  # case: one file per column
    "A": [
        "syn_sampling_noise0.03_3600_1300_n5_ref3600_Nw3_overlap0p8.npz",
        "syn_sampling_noise0.03_3600_1300_n5_ref3600_Nw5_overlap0p8.npz",
        "syn_sampling_noise0.03_3600_1300_n5_ref3600_Nw8_overlap0p8.npz",
    ],
    "B": [
        "syn_sampling_noise0.03_3600_1300_n5_ref3600_Nw3_overlap0p8_gam0.05_lam0.03.npz",
        "syn_sampling_noise0.03_3600_1300_n5_ref3600_Nw5_overlap0p8_gam0.05_lam0.03.npz",
        "syn_sampling_noise0.03_3600_1300_n5_ref3600_Nw8_overlap0p8_gam0.05_lam0.03.npz",
    ],
}
# (loss_criterion, mult_factor), one row each
criteria = [
    ("noise", None),
    ("relative", 1.01),
    ("relative", 1.1),
    ("relative", 1.2),
    ("relative", 1.5),
    ("relative", 1.9),
]
J_dev = 0.001

# ---- load ----
data = {}  # file name -> dict from load_sampling_data; None: file not found
for case_files in files.values():
    for fname in case_files:
        if os.path.exists(os.path.join(RES_DIR, fname)):
            data[fname] = load_sampling_data(fname)
        else:
            print(f"{fname} not found, skipped")
            data[fname] = None

# ---- print ----
for case, case_files in files.items():
    print(f"\ncase {case}")
    print(
        f"{'criterion':>12}"
        + "".join(
            f" {'Nw=' + str(parse_sampling_filename(f)['Nw']) + ' n1-n0':>12} {'n0':>8} {'1-n1':>8} {'win':>7}"
            for f in case_files
        )
    )

    for loss_criterion, mult_factor in criteria:
        crit_str = "noise" if loss_criterion == "noise" else f"{mult_factor}*J_m"
        row = f"{crit_str:>12}"

        for fname in case_files:
            d = data[fname]
            if d is None:
                row += f" {'-':>12} {'-':>8} {'-':>8} {'-':>7}"
                continue

            slope, b0, slope_err, b0_err, a_span = fit_valley(
                d, loss_criterion, mult_factor=mult_factor, J_dev=J_dev, min_points=3
            )

            # window(s) with the largest admissible a span, ties within half an a step averaged
            da = d["a_smpl"][1] - d["a_smpl"][0]
            win_idx = np.flatnonzero(np.isclose(a_span, a_span.max(), rtol=0, atol=0.5 * da))
            # windows used, as "i-j" if contiguous, else "i,j,..."
            if len(win_idx) > 1 and np.all(np.diff(win_idx) == 1):
                win_str = f"{win_idx[0]}-{win_idx[-1]}"
            else:
                win_str = ",".join(str(i) for i in win_idx)
            slope_avg, b0_avg = np.nanmean(slope[win_idx]), np.nanmean(b0[win_idx])
            row += f" {slope_avg:12.3f} {b0_avg:8.3f} {1 - (slope_avg + b0_avg):8.3f} {win_str:>7}"

        print(row)

# %% FIGURE: fit - slope - intercept (Nw = 8, case A only, first window)
# fit - slope - intercept (Nw = 8, case A only) ################################
# fit - slope - intercept (Nw = 8, case A only) ################################
# fit - slope - intercept (Nw = 8, case A only) ################################
# fit - slope - intercept (Nw = 8, case A only) ################################
valley_cases = [  # (label, file, colour, marker)
    ("A", "syn_sampling_noise0.0_160_10_n5_ref160_Nw5_overlap0p8.npz", "black", "o"),
]

loss_criterion = "noise"
J_dev = 0.001
win_idx = np.array([0])  # selected window: the first one

# ---- load ----
fits = []  # one dict per case found
for label, fname, color, marker in valley_cases:
    if not os.path.exists(os.path.join(RES_DIR, fname)):
        print(f"case {label}: {fname} not found, skipped")
        continue

    d = load_sampling_data(fname)
    # fit every window with >= 3 admissible a values (open markers); windows with fewer are not plotted
    slope, b0, slope_err, b0_err, a_span = fit_valley(d, loss_criterion, J_dev=J_dev, min_points=3)
    slope_pred = 1/3
    b0_pred = 0

    # correction recovered by inverting the prediction: gamma = p_s * b0, lam = p_s * (1 - slope) - gamma
    gam_rec = d["p_s"] * b0
    lam_rec = d["p_s"] * (1 - slope) - gam_rec

    fits.append(
        dict(label=label, color=color, marker=marker, d=d, s_mid=d["s_mid"],
             slope=slope, b0=b0, slope_err=slope_err, b0_err=b0_err, a_span=a_span,
             slope_pred=slope_pred, b0_pred=b0_pred, gam_rec=gam_rec, lam_rec=lam_rec)
    )

if not fits:
    raise FileNotFoundError(f"none of the valley_cases files found in {RES_DIR}")

# ---- print ----
for f in fits:
    s_mid = f["s_mid"]
    print(f"\ncase {f['label']}: gamma = {float(f['d']['gamma']):g}, lam = {float(f['d']['lam']):g}")
    print(
        f"{'win':>4} {'s_mid':>10} {'slope':>8} {'+-':>7} {'pred':>8} {'b0':>8} {'+-':>7} {'pred':>8}"
        f" {'a_span':>7} {'gam_rec':>8} {'lam_rec':>8}"
    )
    i = 0
    print(
        f"{i:4d} {s_mid[i]:10.3e} {f['slope'][i]:8.4f} {f['slope_err'][i]:7.4f} {f['slope_pred']:8.4f}"
        f" {f['b0'][i]:8.4f} {f['b0_err'][i]:7.4f} {f['b0_pred']:8.4f}"
        f" {f['a_span'][i]:7.2f} {f['gam_rec'][i]:8.4f} {f['lam_rec'][i]:8.4f}"
    )

    print(f"selected window: {win_idx} (s_mid = {s_mid[win_idx]}, a_span = {f['a_span'][win_idx]})")
    print(f"slope: {f['slope'][0]:.4f} +- {f['slope_err'][0]:.4f}")
    print(f"intercept: {f['b0'][0]:.4f} +- {f['b0_err'][0]:.4f}")
    print(f"gamma: {f['gam_rec'][0]:.4f}")
    print(f"lambda: {f['lam_rec'][0]:.4f}")

# ---- plot ----
fig, ax = plt.subplots(1, 2, figsize=(10, 4))

for f in fits:
    s_mid, short = f["s_mid"], np.isnan(f["slope"])
    color, marker = f["color"], f["marker"]

    ax[0].plot(s_mid[win_idx], f["slope"][win_idx], marker, color=color)  # selected window: solid
    ax[0].errorbar(
        s_mid[~short], f["slope"][~short], yerr=f["slope_err"][~short], fmt=marker, mfc="none", color=color,
        capsize=3,
    )
    ax[0].axhline(f["slope_pred"], color=color, linewidth=1)  # prediction is constant over windows

    ax[1].plot(s_mid[win_idx], f["b0"][win_idx], marker, color=color)  # selected window: solid
    ax[1].errorbar(
        s_mid[~short], f["b0"][~short], yerr=f["b0_err"][~short], fmt=marker, mfc="none", color=color,
        capsize=3,
    )
    ax[1].axhline(f["b0_pred"], color=color, linewidth=1)

for j, ylabel in enumerate([r"$n_1-n_0$", r"$n_0$"]):
    ax[j].set_xscale("log")
    ax[j].set_xlabel(r"$s_w$")
    ax[j].set_ylabel(ylabel)
    ax[j].text(
        -0.15,
        1.1,
        rf"$({chr(ord('a') + j)})$",
        transform=ax[j].transAxes,
        fontsize=16,
        va="top",
        ha="left",
    )

ax[0].set_ylim(0.2, 1.6)
ax[0].set_yticks(np.arange(0.3, 1.9, 0.4))
ax[1].set_ylim(-0.6, 0.2)

plt.tight_layout()

fig.savefig(os.path.join(FIG_DIR, "syn_fit_Nw8.pdf"), format="pdf", bbox_inches="tight")

plt.show()



# %% FIGURE: n0 and 1 - n1 vs window location, absolute s range
# n0 and 1 - n1 vs window location #############################################
# n0 and 1 - n1 vs window location #############################################
# n0 and 1 - n1 vs window location #############################################
# n0 and 1 - n1 vs window location #############################################
# n0 = intercept, n1 = slope + intercept of the valley fit in each window
files = [
    "syn_sampling_noise0.0_100_50_n6_ref100_Nw5_overlap0p8_abs.npz",
    "syn_sampling_noise0.0_200_100_n6_ref200_Nw5_overlap0p8_abs.npz",
    "syn_sampling_noise0.0_400_200_n6_ref400_Nw5_overlap0p8_abs.npz",
    "syn_sampling_noise0.0_800_400_n6_ref800_Nw5_overlap0p8_abs.npz",
    "syn_sampling_noise0.0_1600_800_n6_ref1600_Nw5_overlap0p8_abs.npz",
    "syn_sampling_noise0.0_3200_1600_n6_ref3200_Nw5_overlap0p8_abs.npz",
]

loss_criterion = "noise"
J_dev = 0.001

colors = plt.cm.copper(np.linspace(0, 0.85, len(files)))

# ---- load ----
data = []  # one per file; None: file not found
for fname in files:
    if not os.path.exists(os.path.join(RES_DIR, fname)):
        print(f"{fname} not found, skipped")
        data.append(None)
        continue

    d = load_sampling_data(fname)
    slope, b0, slope_err, b0_err, a_span = fit_valley(d, loss_criterion, J_dev=J_dev, min_points=3)
    d["n0"] = b0
    d["n1"] = slope + b0
    data.append(d)

# ---- plot ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

for d, color in zip(data, colors):
    if d is None:
        continue
    label = rf"$t = {d['t_min']}$--${d['t_max']}$"
    ax[0].plot(d["s_mid"], d["n0"], "o-", color=color, label=label)
    ax[1].plot(d["s_mid"], 1 - d["n1"], "o-", color=color)

# self-similar values: n0 = 0 (inner), 1 - n1 = 0 (outer)
ax[0].axhline(0, color="gray", linestyle=":", linewidth=1)
ax[1].axhline(0, color="gray", linestyle=":", linewidth=1)

for j, ylabel in enumerate([r"$n_0$", r"$1 - n_1$"]):
    ax[j].set_xscale("log")
    ax[j].set_xlabel(r"$s_w$")
    ax[j].set_ylabel(ylabel)
    ax[j].text(-0.15, 1.1, rf"$({chr(ord('a') + j)})$", transform=ax[j].transAxes, fontsize=16, va="top", ha="left")

ax[0].legend(frameon=False, fontsize=11)
ax[0].set_ylim(None, 0.001)
ax[1].set_ylim(-0.001, None)

plt.tight_layout()

fig.savefig(os.path.join(FIG_DIR, "syn_inner_outer_corr.pdf"), format="pdf", bbox_inches="tight")

plt.show()

# %% FIGURE: |n0| + |1 - n1| vs window location, absolute s range
# |n0| + |1 - n1| vs window location ###########################################
# |n0| + |1 - n1| vs window location ###########################################
# |n0| + |1 - n1| vs window location ###########################################
# |n0| + |1 - n1| vs window location ###########################################
# reuses `data` and `colors` from the previous cell
# right panel: min over windows of |n0| + |1 - n1| vs t_mid = (t_min + t_max) / 2
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

t_mid = []
err_min = []
for d, color in zip(data, colors):
    if d is None:
        continue
    err = np.abs(d["n0"]) + np.abs(1 - d["n1"])
    label = rf"$t = {d['t_min']}$--${d['t_max']}$"
    ax[0].plot(d["s_mid"], err, "o-", color=color, label=label)

    t_mid.append(0.5 * (d["t_min"] + d["t_max"]))
    err_min.append(np.nanmin(err))
    ax[1].plot(t_mid[-1], err_min[-1], "o", color=color)

ax[1].plot(t_mid, err_min, "-", color="gray", linewidth=1, zorder=0)

# self-similar value: |n0| + |1 - n1| = 0
ax[0].axhline(0, color="gray", linestyle=":", linewidth=1)

ax[1].set_xscale("log")
ax[1].set_xlabel(r"$t_{mid}$")
ax[1].set_ylabel(r"$\min_{s_w} (|n_0| + |1 - n_1|)$")

ax[0].set_xscale("log")
ax[0].set_xlabel(r"$s_w$")
ax[0].set_ylabel(r"$|n_0| + |1 - n_1|$")
# ax[0].legend(frameon=True, fontsize=11)

ax[0].set_ylim(0.0, 0.05)

for j in range(2):
    ax[j].text(-0.15, 1.1, rf"$({chr(ord('a') + j)})$", transform=ax[j].transAxes, fontsize=16, va="top", ha="left")

plt.tight_layout()

fig.savefig(os.path.join(FIG_DIR, "syn_complete.pdf"), format="pdf", bbox_inches="tight")

plt.show()


"""
Description:
    - This code generates synthetic two-scale self-similar data from synthetic_data.py

    - Sliding window method:
        - the code chooses MULTIPLE ranges of s of one profile (profile index: st_idx)
            - s_s: start values of each range
            - s_e: end values of each range
        - find the corresponding ranges of other profiles which can provide the best collapse
        - for each range, the loss is first sampled on an (a, b) grid (global search); a local
          optimisation (Nelder-Mead) is then started from the nstart lowest, mutually separated
          grid cells and the best result is kept
        - the loss is evaluated at the data points of the (transformed) reference window
"""

# %% load the necessary libraries and functions
# load the necessary libraries and functions #####################################
# load the necessary libraries and functions #####################################
# load the necessary libraries and functions #####################################
# load the necessary libraries and functions #####################################
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SYN_DIR = os.path.join(PROJECT_ROOT, "synthetic_case")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")

if SYN_DIR not in sys.path:
    sys.path.insert(0, SYN_DIR)

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.interpolate import interp1d
from joblib import Parallel, delayed

import importlib
import synthetic_data

importlib.reload(synthetic_data)
from synthetic_data import generate, DEFAULTS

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
# Initialisation #################################################################
# Initialisation #################################################################

# model parameters passed to synthetic_data.generate (see DEFAULTS there)
syn_kwargs = dict(
    # t_values=[3600, 3000, 2400, 1800, 1300],
    # t_values=[2400, 1800, 1300, 900, 600],
    # t_values=[1300, 900, 600, 400, 300],
    noise=0.0,
    # gamma=0.05,
    # lam=0.03,
)
param = {**DEFAULTS, **syn_kwargs}
p_s = param["p_s"]
nstations = list(param["t_values"])

# the reference station (profile)
case = nstations[0]
st_idx = nstations.index(case)
print(f"Profile t = {case} is selected as a reference")

# each window spans 1/Nw of the whole range in log s
Nw = 5
overlap = 0.8  # fraction of interval overlap, 0 = no overlap
overlap_label = f"{overlap:g}".replace(".", "p")

# ends of the whole searching range (None: the ends of the reference profile)
r0 = None
r1 = None

# (a, b) sampling grid: nsample points in [smpl_lo, smpl_hi], also the bounds of the local optimisation
nsample = 400
smpl_lo = -1.0
smpl_hi = 2.0

# number of local optimisations per s range, started from the lowest grid cells,
# and minimum separation of the starting cells (in grid cells, along a or b)
nstart = 5
start_sep = 10


# %% Load data
# Load data ######################################################################
# Load data ######################################################################
# Load data ######################################################################
# Load data ######################################################################

data = generate(**syn_kwargs)

t = np.array([d["t"] for d in data], dtype=float)
A = np.array([d["A"] for d in data])
s_o = np.array([d["s_o"] for d in data])
s_i = np.array([d["s_i"] for d in data])

s = np.empty(len(nstations), dtype=object)
q = np.empty(len(nstations), dtype=object)
for i, d in enumerate(data):
    s[i] = d["s"]
    q[i] = d["q"]

# Print parameters ###############################################################
print(f"{'t':>8} {'A':>12} {'s_o':>12} {'s_i':>12} {'s_min':>12} {'s_max':>12}")
for tt, a, so, si, sp in zip(t, A, s_o, s_i, s):
    print(f"{tt:8.1f} {a:12.5e} {so:12.5e} {si:12.5e} {sp[0]:12.5e} {sp[-1]:12.5e}")

# Sliding windows ################################################################
if r0 is None:
    r0 = s[st_idx][0]
if r1 is None:
    r1 = s[st_idx][-1]

w_log = (np.log(r1) - np.log(r0)) / Nw  # Width of interval
step = w_log * (1 - overlap)  # Step between interval starts

# Interval starts and ends
s_s = np.arange(np.log(r0), np.log(r1) - w_log + 1e-12, step)  # +1e-12 for rounding
s_e = s_s + w_log

# Convert back to linear scale
s_s = np.exp(s_s)
s_e = np.exp(s_e)

s_range_idx = np.arange(len(s_s), dtype=int)

# nearest point in log s on the reference profile (the end point is included)
is_s = np.zeros(len(s_s), dtype=int)
is_e = np.zeros(len(s_s), dtype=int)
ninterp_arr = np.zeros(len(s_s), dtype=int)

for i in range(len(s_s)):
    is_s[i] = np.argmin(np.abs(np.log(s[st_idx]) - np.log(s_s[i])))
    is_e[i] = np.argmin(np.abs(np.log(s[st_idx]) - np.log(s_e[i])))
    ninterp_arr[i] = is_e[i] - is_s[i] + 1

srange_rows = [
    f"{int(idx):4d}  {ss: .6e}  {se: .6e}"
    for idx, ss, se in zip(s_range_idx, s[st_idx][is_s], s[st_idx][is_e])
]

srange_rows_i = [
    f"{int(idx):4d}  {ss: .6e}  {se: .6e}"
    for idx, ss, se in zip(
        s_range_idx,
        s[st_idx][is_s] / s_i[st_idx],
        s[st_idx][is_e] / s_i[st_idx],
    )
]

print("Searching s range: s=\n" + "\n".join(srange_rows))
print("Searching s range (inner units): s/s_i=\n" + "\n".join(srange_rows_i))
print(f"Data points for interpolation:\n{ninterp_arr}")


# %% plot selected data
# plot selected data #############################################################
# plot selected data #############################################################
# plot selected data #############################################################
# plot selected data #############################################################

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))

color_map = plt.get_cmap("copper", len(nstations))
colors = [color_map(i / (len(nstations) - 1)) for i in range(len(nstations))]

for i in range(len(nstations)):
    ax[0].plot(s[i], q[i], label=f"$t={t[i]:g}$", color=colors[i])

for i in range(len(s_s)):
    ax[0].plot(
        s[st_idx][is_s[i] : is_e[i] + 1],
        q[st_idx][is_s[i] : is_e[i] + 1],
        linewidth=9,
        alpha=0.5,
    )

ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel(r"$s$")
ax[0].set_ylabel(r"$q$")

ax[0].text(
    1 - 0.075,
    0.95,
    r"$(a)$",
    transform=ax[0].transAxes,
    fontsize=14,
    va="top",
    ha="left",
)

ax[0].legend(frameon=False)

# ---------------------------------------------------------------------------------

for i in range(len(nstations)):
    ax[1].plot(s[i] / s_i[i], q[i], color=colors[i])

for i in range(len(s_s)):
    ax[1].plot(
        s[st_idx][is_s[i] : is_e[i] + 1] / s_i[st_idx],
        q[st_idx][is_s[i] : is_e[i] + 1],
        linewidth=9,
        alpha=0.5,
    )

ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel(r"$s/s_i$")

ax[1].text(
    1 - 0.075,
    0.95,
    r"$(b)$",
    transform=ax[1].transAxes,
    fontsize=14,
    va="top",
    ha="left",
)

plt.tight_layout()

# fig.savefig(
#     os.path.join(FIG_DIR, "syn_windows.pdf"),
#     format="pdf",
#     bbox_inches="tight",
# )

# %% plot sliding windows (paper)
# plot sliding windows (paper) ###################################################
# plot sliding windows (paper) ###################################################
# plot sliding windows (paper) ###################################################
# plot sliding windows (paper) ###################################################

fig, ax = plt.subplots(1, 4, figsize=(13, 2.5))
fig.subplots_adjust(wspace=0)

# indices of the s ranges to be plotted (first, last and two in between)
win_idx = np.linspace(0, len(s_s) - 1, 4).astype(int)

#########################################################################
for j in range(len(win_idx)):

    for i in range(len(nstations)):
        ax[j].plot(s[i], q[i], "-", color=colors[i], linewidth=2.5)

    ax[j].plot(
        s[st_idx][is_s[win_idx[j]] : is_e[win_idx[j]] + 1],
        q[st_idx][is_s[win_idx[j]] : is_e[win_idx[j]] + 1],
        color="black",
        linewidth=9,
        alpha=0.5,
    )

    ax[j].set_xscale("log")
    ax[j].set_yscale("log")
    ax[j].tick_params(axis="both", which="major", labelsize=14)

    ax[j].set_xlabel(r"$s$", fontsize=14)

    if j > 0:
        ax[j].sharey(ax[0])
        ax[j].tick_params(axis="y", which="both", left=False, right=False, labelleft=False)

ax[0].set_ylabel(r"$q$", fontsize=14)

ax[0].minorticks_off()

#########################################################################

# fig.savefig(
#     os.path.join(FIG_DIR, "syn_sliding_windows.pdf"),
#     format="pdf",
#     bbox_inches="tight",
# )
plt.show()


# %% Define loss functions
# Define loss functions ##########################################################
# Define loss functions ##########################################################
# Define loss functions ##########################################################
# Define loss functions ##########################################################


def f_loss(var, xinput, yinput):
    """
    Collapse loss for exponents var = [a, b].
    """
    global llim, ulim

    scal1 = np.power(lib[:, 1], var[0]) * np.power(lib[:, 2], 1 - var[0])

    scal2 = np.power(lib[:, 0], 1) * (
        np.power(lib[:, 1], var[1]) * np.power(lib[:, 2], 1 - var[1])
    ) ** (-p_s)

    xtran = []
    ytran = []
    # Build transformed profiles from the candidate exponents.
    for i in range(len(nstations)):
        xtran.append(xinput[i] / scal1[i])
        ytran.append(yinput[i] / scal2[i])

    xtran_min = np.array([arr.min() for arr in xtran])
    xtran_max = np.array([arr.max() for arr in xtran])

    llim = np.max(xtran_min)
    ulim = np.min(xtran_max)

    if llim > ulim:
        return 1e12

    # Evaluate all profiles at the points of the (transformed) reference window.
    mask = (xtran[st_idx] >= llim) & (xtran[st_idx] <= ulim)
    if np.count_nonzero(mask) < 2:
        return 1e12

    newgr = xtran[st_idx][mask]

    new_y = np.zeros((len(nstations), len(newgr)))
    for i in range(len(nstations)):
        if i == st_idx:
            new_y[i, :] = ytran[i][mask]
        else:
            f = interp1d(xtran[i], ytran[i], kind="cubic", fill_value="extrapolate")
            new_y[i, :] = f(newgr)

    # upper triangle only (i < j): the pair distance is symmetric and zero for i = j
    dist_mat = np.zeros((len(nstations), len(nstations)))
    for i in range(len(nstations)):
        for j in range(i + 1, len(nstations)):
            dist_mat[i, j] = np.mean(
                ((new_y[i, :] - new_y[j, :]) * 2 / (new_y[i, :] + new_y[j, :])) ** 2
            )
    dist = np.mean(dist_mat[np.triu_indices(len(nstations), k=1)])

    return dist


# %% MAIN MAIN MAIN
# main ###########################################################################
# main ###########################################################################
# main ###########################################################################
# main ###########################################################################

lib = np.array([A, s_o, s_i]).T


def trim_inputs(kk):
    """
    Trim the reference profile to s range kk; the other profiles are kept whole.
    """
    s_in = s.copy()
    q_in = q.copy()

    s_in[st_idx] = s_in[st_idx][is_s[kk] : is_e[kk] + 1]
    q_in[st_idx] = q_in[st_idx][is_s[kk] : is_e[kk] + 1]

    return s_in, q_in


def sample_s_range(kk):
    """
    Evaluate the loss on the (a, b) sampling grid for s range kk.
    """
    print(f"\nSampling s range NO.{kk} of {len(s_s)-1}" + "=" * 60)

    s_in, q_in = trim_inputs(kk)

    loss_slice = np.zeros((nsample, nsample))
    llim_slice = np.zeros((nsample, nsample))
    ulim_slice = np.zeros((nsample, nsample))

    for ii, a in enumerate(a_smpl):
        for jj, b in enumerate(b_smpl):
            loss_slice[ii, jj] = f_loss([a, b], s_in, q_in)
            llim_slice[ii, jj] = llim
            ulim_slice[ii, jj] = ulim

    return kk, loss_slice, llim_slice, ulim_slice


def start_cells(loss_slice):
    """
    Pick the starting cells for the local optimisation: the lowest-loss grid cells,
    each at least start_sep cells (along a or b) from those already picked.
    """
    cells = []
    for flat in np.argsort(loss_slice, axis=None):
        i, j = np.unravel_index(flat, loss_slice.shape)
        if all(max(abs(i - ic), abs(j - jc)) >= start_sep for ic, jc in cells):
            cells.append((i, j))
        if len(cells) == nstart:
            break
    return cells


# Sampling (global search) #######################################################

# exponent of s_o in \tilde{s} = s / (s_o^a * s_i^(1-a))
a_smpl = np.linspace(smpl_lo, smpl_hi, nsample)
b_smpl = np.linspace(smpl_lo, smpl_hi, nsample)

loss_smpl = np.zeros((len(s_s), nsample, nsample))

llim_arr_smpl = np.zeros((len(s_s), nsample, nsample))
ulim_arr_smpl = np.zeros((len(s_s), nsample, nsample))

n_jobs_sampling = min(os.cpu_count() or 1, len(s_s))

sampling_results = Parallel(n_jobs=n_jobs_sampling, verbose=10)(
    delayed(sample_s_range)(kk) for kk in range(len(s_s))
)

for kk, loss_slice, llim_slice, ulim_slice in sampling_results:
    loss_smpl[kk] = loss_slice
    llim_arr_smpl[kk] = llim_slice
    ulim_arr_smpl[kk] = ulim_slice


# Local optimisation from the lowest grid cells ##################################

# alpha_opt, beta_opt: optimal a, b (exponents of s_o in the length scales of s and q)
alpha_opt = np.zeros(len(s_s))
beta_opt = np.zeros(len(s_s))

loss_opt = np.full(len(s_s), np.inf)
llim_opt = np.zeros(len(s_s))
ulim_opt = np.zeros(len(s_s))

# bounds = sampling range, so the local search stays inside the globally searched region
bnds = [(smpl_lo, smpl_hi)] * 2

for kk in range(len(s_s)):

    s_in, q_in = trim_inputs(kk)

    print(f"\ns range NO.{kk}" + "=" * 60)
    print(f"Data points in the reference window: {ninterp_arr[kk]}")

    # Nelder-Mead: derivative-free, robust to the non-smooth (noisy) loss
    # (the set of reference points inside [llim, ulim] changes discretely with a)
    for i_g, j_g in start_cells(loss_smpl[kk]):
        res = minimize(
            f_loss,
            [a_smpl[i_g], b_smpl[j_g]],
            args=(s_in, q_in),
            bounds=bnds,
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-9},
        )

        print(
            f"start (a, b) = ({a_smpl[i_g]:.4f}, {b_smpl[j_g]:.4f}), loss = {loss_smpl[kk, i_g, j_g]:.5f}"
            f" -> (a, b) = ({res.x[0]:.4f}, {res.x[1]:.4f}), loss = {res.fun:.5f}"
        )

        if res.fun < loss_opt[kk]:
            alpha_opt[kk], beta_opt[kk] = res.x
            loss_opt[kk] = res.fun

    # re-evaluate at the optimum so llim/ulim correspond to (alpha_opt, beta_opt)
    f_loss([alpha_opt[kk], beta_opt[kk]], s_in, q_in)
    llim_opt[kk] = llim
    ulim_opt[kk] = ulim

# %% Plotting Parameters
# Plotting Parameters ############################################################
# Plotting Parameters ############################################################
# Plotting Parameters ############################################################
# Plotting Parameters ############################################################

# index of the s range
idx0 = 0
idx1 = len(s_s) // 2
idx2 = len(s_s) - 1


def compute_transforms(a, b):
    """
    Transform all profiles with exponents a (for s) and b (for q).
    Inputs: a, b: floats, exponents of s_o in the length scales of s and q.
    Outputs: ss_interp, sq_interp: (nstations,) scalings of s and q;
             s_tran, q_tran: object arrays (nstations,) of the transformed profiles.
    """
    ss_interp = np.zeros(len(nstations))
    sq_interp = np.zeros(len(nstations))
    s_tran = np.zeros(len(nstations), dtype=object)
    q_tran = np.zeros(len(nstations), dtype=object)

    for i in range(len(nstations)):
        ss_interp[i] = s_o[i] ** a * s_i[i] ** (1 - a)
        sq_interp[i] = A[i] * (s_o[i] ** b * s_i[i] ** (1 - b)) ** (-p_s)

        q_tran[i] = q[i] / sq_interp[i]
        s_tran[i] = s[i] / ss_interp[i]

    return ss_interp, sq_interp, s_tran, q_tran


ss_interp_0, sq_interp_0, s_tran0, q_tran0 = compute_transforms(
    alpha_opt[idx0], beta_opt[idx0]
)
ss_interp_1, sq_interp_1, s_tran1, q_tran1 = compute_transforms(
    alpha_opt[idx1], beta_opt[idx1]
)
ss_interp_2, sq_interp_2, s_tran2, q_tran2 = compute_transforms(
    alpha_opt[idx2], beta_opt[idx2]
)


print(f"exponent of s_o (s): {alpha_opt}")
print(f"exponent of s_o (q): {beta_opt}")
print("ground truth: inner a = b = 0, outer a = b = 1")

# %% Plotting Distribution
# Plotting Distribution ##########################################################
# Plotting Distribution ##########################################################
# Plotting Distribution ##########################################################
# Plotting Distribution ##########################################################


fig, ax = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)

for k, (idx_k, s_tran_k, q_tran_k, ss_interp_k) in enumerate(
    [
        (idx0, s_tran0, q_tran0, ss_interp_0),
        (idx1, s_tran1, q_tran1, ss_interp_1),
        (idx2, s_tran2, q_tran2, ss_interp_2),
    ]
):
    ##################################################################################
    for i in range(len(nstations)):
        ax[0, k].plot(s_tran_k[i], q_tran_k[i], color=colors[i])

    ax[0, k].set_xscale("log")
    ax[0, k].set_yscale("log")
    ax[0, k].set_xlabel(r"$\tilde{s}$")
    ax[0, k].set_ylabel(r"$\tilde{q}$")

    fs2 = f"{-alpha_opt[idx_k]:.3f}"
    fs3 = f"{-1+alpha_opt[idx_k]:.3f}"
    fq2 = f"{p_s*beta_opt[idx_k]:.3f}"
    fq3 = f"{p_s*(1-beta_opt[idx_k]):.3f}"

    ax[0, k].text(
        0.05,
        0.45,
        f"s range: [{s[st_idx][is_s[idx_k]]:.2e},{s[st_idx][is_e[idx_k]]:.2e}]"
        f"\nloss: {loss_opt[idx_k]:.5f}"
        "\n\n"
        rf"$\tilde{{s}}=s_o^{{{fs2}}}s_i^{{{fs3}}}s$"
        "\n"
        rf"$\tilde{{q}}=A^{{-1}}s_o^{{{fq2}}}s_i^{{{fq3}}}q$",
        transform=ax[0, k].transAxes,
        fontsize=15,
        va="top",
        ha="left",
    )

    ##################################################################################
    srange = np.column_stack(
        [
            llim_opt[idx_k] * ss_interp_k,
            ulim_opt[idx_k] * ss_interp_k,
        ]
    )

    for i in range(len(nstations)):
        ax[1, k].plot(s[i], q[i] * (1e-1) ** i, color=colors[i])
        mask = (s[i] >= srange[i, 0]) & (s[i] <= srange[i, 1])
        ax[1, k].plot(
            s[i][mask], q[i][mask] * (1e-1) ** i, color=colors[i], linewidth=9, alpha=0.5
        )

    ax[1, k].set_xscale("log")
    ax[1, k].set_yscale("log")
    ax[1, k].set_xlabel(r"$s$")
    ax[1, k].set_ylabel(r"$10^{-j}\times q$")

# fig.savefig(
#     os.path.join(FIG_DIR, "syn_collapse_windows.pdf"),
#     format="pdf",
#     bbox_inches="tight",
# )

# %% save data for sampling processing
# save data for sampling processing ##############################################
# save data for sampling processing ##############################################
# save data for sampling processing ##############################################
# save data for sampling processing ##############################################

RES_DIR = os.path.join(SYN_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

# correction tag only when a correction is imposed, so the baseline file names are unchanged
corr_label = ""
if param["gamma"] != 0 or param["lam"] != 0:
    corr_label = f"_gam{param['gamma']:g}_lam{param['lam']:g}"

# trailing tag only for an absolute s range, so the scaled-range file names are unchanged
unit_label = "_abs" if param["s_range_unit"] == "abs" else ""

sampling_filename = os.path.join(
    RES_DIR,
    f"syn_sampling_noise{param['noise']}_{max(nstations)}_{min(nstations)}_n{len(nstations)}_ref{case}_"
    f"Nw{Nw}_overlap{overlap_label}{corr_label}{unit_label}.npz",
)

np.savez(
    sampling_filename,
    s_s=s_s,
    s_e=s_e,
    is_s=is_s,
    is_e=is_e,
    a_smpl=a_smpl,
    b_smpl=b_smpl,
    loss_smpl=loss_smpl,
    # llim_arr_smpl=llim_arr_smpl,
    # ulim_arr_smpl=ulim_arr_smpl,
    loss_opt=loss_opt,
    alpha_opt=alpha_opt,
    beta_opt=beta_opt,
    llim_opt=llim_opt,
    ulim_opt=ulim_opt,
    Nw=Nw,
    overlap=overlap,
    nsample=nsample,
    nstations=np.asarray(nstations),
    st_idx=st_idx,
    reference_station=case,
    noise=param["noise"],
    gamma=param["gamma"],
    lam=param["lam"],
    p_i=param["p_i"],
    p_o=param["p_o"],
    p_s=p_s,
    t=t,
    A=A,
    s_o=s_o,
    s_i=s_i,
    s=np.stack(s),
    q=np.stack(q),
)


print(f"Data saved for sampling processing:\n{sampling_filename}.")

"""
Description:
    - This code read turbulent channel DNS data from
        - http://turbulence.ices.utexas.edu
        - https://torroja.dmt.upm.es

    - One-step method:
        - the code choose MULTIPLE ranges of y of one profile (profile index: st_idx)
            - y_s: start values of each range
            - y_e: end values of each range
        - find the corresponding ranges of other profiles which can provide the best collapse
        - for each range, the loss is first sampled on an (a, b) grid (global search); a local
          optimisation (Nelder-Mead) is then started from the nstart lowest, mutually separated
          grid cells and the best result is kept
        - the loss is evaluated at the data points of the (transformed) reference window

    - lib: u_tau, delta, delta_tau

    - No IMPOSE of same length scales for y and Uy

"""

# %% load the necessary libraries and functions
# load the necessary libraries and functions #####################################
# load the necessary libraries and functions #####################################
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CHANNEL_DIR = os.path.join(PROJECT_ROOT, "turbulent_channel")

if CHANNEL_DIR not in sys.path:
    sys.path.insert(0, CHANNEL_DIR)

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.interpolate import interp1d
from joblib import Parallel, delayed

import importlib
import data_process

importlib.reload(data_process)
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
# Initialisation #################################################################
# Initialisation #################################################################

nstations = [
    "LM5200",
    "LJ4200",
    "LM2000",
    "LM1000",
    "LM550",
    "LM180",
]

# ------------------------------------------------------------------
# # equally spaced intervals in log-space with overlap
Nw = 9
overlap = 0.8  # fraction of interval overlap, 0 = no overlap
overlap_label = f"{overlap:g}".replace(".", "p")
r0 = 1e-3
r1 = 1.0

# Width of interval in log-space
w_log = (np.log(r1) - np.log(r0)) / Nw

# Step between interval starts in log-space
step = w_log * (1 - overlap)

# Interval starts in log-space
y_s = np.arange(np.log(r0), np.log(r1) - w_log + 1e-12, step)  # +1e-12 for rounding

# Interval ends
y_e = y_s + w_log

# Convert back to linear scale
y_s = np.exp(y_s)
y_e = np.exp(y_e)

y_range_idx = np.arange(len(y_s), dtype=int)

# the reference station (profile)
case = nstations[0]
st_idx = nstations.index(case)
print(f"Profile {case} is selected as a reference")

# sampling grid of a and b (smpl_lo, smpl_hi);
# also used as the bounds of the local optimisation
nsample = 500
smpl_lo = -0.5
smpl_hi = 2.0

# number of local optimisations per y range, started from the lowest grid cells,
# and minimum separation of the starting cells (in grid cells, along a or b)
nstart = 5
start_sep = 10


# %% Load data
# Load data ######################################################################
# Load data ######################################################################
# Load data ######################################################################
# Load data ######################################################################

nu = []
u_tau = []
delta = []
delta_tau = []
Um = []
Uc = []
Re_tau = []
Re_b = []

y = []
U = []
Uy = []

for station in nstations:
    data = load_data(station)

    nu.append(data["nu"])
    u_tau.append(data["u_tau"])
    delta.append(data["delta"])
    delta_tau.append(data["delta_tau"])
    Um.append(data["Um"])
    Uc.append(data["Uc"])
    Re_tau.append(data["Re_tau"])
    Re_b.append(data["Re_b"])

    y.append(data["y"])
    U.append(data["U"])
    Uy.append(data["Uy"])

# Convert scalar metadata to numpy arrays
nu = np.array(nu)
u_tau = np.array(u_tau)
delta = np.array(delta)
delta_tau = np.array(delta_tau)
Um = np.array(Um)
Uc = np.array(Uc)
Re_tau = np.array(Re_tau)
Re_b = np.array(Re_b)

# Profile arrays use object dtype because stations may have different grid lengths
y = np.array(y, dtype=object)
U = np.array(U, dtype=object)
Uy = np.array(Uy, dtype=object)

# Print parameters ###############################################################
print(
    f"{'case':<8} {'nu':>12} {'u_tau':>12} {'delta':>8} {'delta_tau':>12} {'Um':>8} {'Uc':>10} {'Re_tau':>10} {'Re_b':>10}"
)
for name, n, ut, d, dtau, um, ucv, Re, Reb in zip(
    nstations, nu, u_tau, delta, delta_tau, Um, Uc, Re_tau, Re_b
):
    print(
        f"{name:<8} {n:12.3e} {ut:12.5e} {d:8.3f} {dtau:12.3e} {um:8.3f} {ucv:10.5f} {Re:10.2f} {Reb:10.2f}"
    )

iy_s = np.zeros(len(y_s), dtype=int)
iy_e = np.zeros(len(y_s), dtype=int)
ninterp_arr = np.zeros(len(y_s), dtype=int)

# every window has the same log width w_log: nearest grid points in log y to y_s[i], y_e[i]
# (the end point is included)
with np.errstate(divide="ignore"):  # log(0) = -inf at the wall is never the nearest point
    logy_ref = np.log(y[st_idx].astype(float))

for i in range(len(y_s)):
    # if i == 0:  # first window extended to the wall (y = 0)
    #     iy_s[i] = 0
    #     iy_e[i] = np.argmin(np.abs(y[st_idx] - y_e[i]))
    # elif i == len(y_s) - 1:
    #     iy_s[i] = np.argmin(np.abs(y[st_idx] - y_s[i]))
    #     iy_e[i] = len(y[st_idx]) - 1
    # else:
    iy_s[i] = np.argmin(np.abs(logy_ref - np.log(y_s[i])))
    iy_e[i] = np.argmin(np.abs(logy_ref - np.log(y_e[i])))
    ninterp_arr[i] = iy_e[i] - iy_s[i] + 1

yrange_rows = [
    f"{int(idx):4d}  {ys: .6e}  {ye: .6e}"
    for idx, ys, ye in zip(y_range_idx, y[st_idx][iy_s], y[st_idx][iy_e])
]

yrange_rows_log = [
    f"{int(idx):4d}  {ys: .6e}  {ye: .6e}"
    for idx, ys, ye in zip(
        y_range_idx,
        y[st_idx][iy_s] / delta_tau[st_idx],
        y[st_idx][iy_e] / delta_tau[st_idx],
    )
]

print("Searching y range (linear): y=\n" + "\n".join(yrange_rows))

print("Searching y range (log): y=\n" + "\n".join(yrange_rows_log))

print(f"Data points for interpolation:\n{ninterp_arr}")


# %% plot selected data
# plot selected data #############################################################
# plot selected data #############################################################
# plot selected data #############################################################
# plot selected data #############################################################

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))

# One perceptually uniform colormap, one colour per station (used in all plots)
cmap = plt.cm.copper
colors = cmap(np.linspace(0.15, 0.85, len(nstations)))

for i in range(len(nstations)):
    color = colors[i]

    ax[0].plot(
        y[i], Uy[i], label=f"{nstations[i]}: $Re_\\tau={Re_tau[i]:.2f}$", color=color
    )

for i in range(len(y_s)):
    ax[0].plot(
        y[st_idx][iy_s[i] : iy_e[i] + 1],
        Uy[st_idx][iy_s[i] : iy_e[i] + 1],
        linewidth=9,
        alpha=0.5,
    )

ax[0].plot([1, 0.005], [1, 200], "k", alpha=0.3)

# Set scales and limits
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel(r"$y$ [m]")
ax[0].set_ylabel(r"$\displaystyle\frac{d\overline{U}}{dy}$ [1/s]")
ax[0].set_xlim([1e-4, None])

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
    color = colors[i]

    ax[1].plot(
        y[i] / delta_tau[i], Uy[i], label=f"$Re_\\tau={Re_tau[i]:.2f}$", color=color
    )

for i in range(len(y_s)):
    ax[1].plot(
        y[st_idx][iy_s[i] : iy_e[i] + 1] / delta_tau[st_idx],
        Uy[st_idx][iy_s[i] : iy_e[i] + 1],
        linewidth=9,
        alpha=0.5,
    )

# Set scales and limits
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel(r"$y/\delta_\tau$")
# ax[1].set_ylabel(r"$\displaystyle\frac{d\overline{U}}{dy}$ [m/s]")
ax[1].set_xlim([1e-4, None])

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


# %% plot sliding windows (paper)

win_idx = [0, 12, 25]  # indices of the y ranges to be plotted, one panel each

fig, ax = plt.subplots(1, len(win_idx), figsize=(4.3 * len(win_idx), 2.5))  # 3.5 wide per panel
fig.subplots_adjust(wspace=0.3)  # room for the y tick labels and y label of each panel

#########################################################################
for j in range(len(win_idx)):

    # y -> y/delta, dU/dy -> (delta/U_b) dU/dy (U_b = Um: bulk velocity)
    for i in range(len(nstations)):
        ax[j].plot(
            y[i] / delta[i], Uy[i] * delta[i] / Um[i], "-", color=colors[i], linewidth=2.5,
            label=rf"$Re_\tau = {Re_tau[i]:.0f}$",
        )

    ax[j].plot(
        y[st_idx][iy_s[win_idx[j]] : iy_e[win_idx[j]] + 1] / delta[st_idx],
        Uy[st_idx][iy_s[win_idx[j]] : iy_e[win_idx[j]] + 1] * delta[st_idx] / Um[st_idx],
        color="black",
        linewidth=9,
        alpha=0.5,
    )

    ax[j].set_xscale("log")
    ax[j].set_yscale("log")

    ax[j].set_xlim([1e-3, 1])
    ax[j].set_ylim([3e-3, 200])

    ax[j].set_xticks([1e-3, 1e-2, 1e-1, 1e0])
    ax[j].set_yticks([1e-2, 1e0, 1e2])
    ax[j].tick_params(axis="both", which="major", labelsize=14)

    ax[j].set_xlabel(r"$y/\delta$", fontsize=14)
    ax[j].set_ylabel(r"$\left(\delta/U_b\right)\mathrm{d}\overline{U}/\mathrm{d}y$", fontsize=14)
    ax[j].minorticks_off()

    # if j > 0:
    #     ax[j].set_yticks([])
    #     ax[j].set_yticks([], minor=True)
    #     ax[j].tick_params(axis="y", which="both", left=False, right=False, labelleft=False)

ax[0].legend(frameon=False, fontsize=12, loc="lower left", handlelength=1.5)  # stations only (window unlabelled)

# Set scales and limits

# ax[0].set_xlim([3e-5, 2])
# ax[0].set_ylim([5e-5, 500])

# ax[0].set_xticks([1e-4, 1e-2, 1e0])
# ax[0].set_yticks([1e-4, 1e-2, 1e0, 1e2])

#########################################################################

# fig.tight_layout()
fig.savefig("./figures/sliding_windows.pdf", dpi=300, bbox_inches="tight")
plt.show()


# %% Define loss functions
# Define loss functions ##########################################################
# Define loss functions ##########################################################
# Define loss functions ##########################################################
# Define loss functions ##########################################################


def f_loss(var, xinput, yinput):
    """
    Collapse loss for exponents var = [a, b].
    Inputs: xinput, yinput: object arrays (nstations,) of y [m] and dU/dy [1/s] profiles
            (the reference is trimmed to the y window).
    Output: mean pairwise squared relative distance of the transformed dU/dy, evaluated at the
            points of the transformed reference window inside the common overlap
            (sets globals scal1, scal2, llim, ulim).
    """
    global scal1, scal2, llim, ulim

    # lib = np.array([u_tau, delta, delta_tau]).T

    scal1 = np.power(lib[:, 1], var[0]) * np.power(lib[:, 2], 1 - var[0])

    # scal1 = scal1 / np.mean(scal1)

    scal2 = np.power(lib[:, 0], 1) * (
        np.power(lib[:, 1], var[1]) * np.power(lib[:, 2], 1 - var[1])
    ) ** (-1)

    # scal2 = scal2 / np.mean(scal2)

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
        # raise ValueError("WARNING!\n")
        return 1e12

    # Evaluate all profiles at the points of the (transformed) reference window.
    # Only the points inside the common overlap [llim, ulim] are kept, so the other
    # profiles are interpolated, not extrapolated (extrapolation only at round-off level).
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

    # for i in range(len(nstations)):
    #     for j in range(len(nstations)):
    #         # for j in range(i, len(nstations)):
    #         dist_mat[i, j] = np.sum(
    #             ((new_y[i, :] - new_y[j, :]) * 2 / (new_y[i, :] + new_y[j, :])) ** 2
    #         )
    #         # dist_mat[i,j] = np.sum( (new_y[i,:] - new_y[j,:])**2 )

    # # a penalty term that encourages var[:, 1] to be close to 1

    # dist = (np.sum(dist_mat)) / (2.0 * ninterp)

    # only the pairs i < j are needed (the matrix is symmetric with a zero diagonal)
    dist_mat = np.zeros((len(nstations), len(nstations)))
    for i in range(len(nstations)):
        for j in range(i + 1, len(nstations)):
            dist_mat[i, j] = np.mean(
                ((new_y[i, :] - new_y[j, :]) * 2 / (new_y[i, :] + new_y[j, :])) ** 2
            )
    dist = np.mean(dist_mat[np.triu_indices(len(nstations), k=1)])

    # dist_mat = np.zeros(len(nstations))
    # for i in range(len(nstations)):
    #     dist_mat[i] = np.mean(
    #         ((new_y[i, :] - new_y[st_idx, :]) * 2 / (new_y[i, :] + new_y[st_idx, :]))
    #         ** 2
    #     )
    # dist = np.sum(dist_mat) / (len(nstations) - 1) # dicard the distance of the reference profile to itself

    return dist


# %% MAIN MAIN MIAN MAIN MAIN MIAN MAIN MAIN MIAN
# main ###########################################################################
# main ###########################################################################
# main ###########################################################################
# main ###########################################################################

lib = np.array([u_tau, delta, delta_tau]).T


def trim_inputs(kk):
    """
    Trim the reference profile to y range kk; the other profiles are kept whole.
    Input: kk: int, index of the y range.
    Outputs: y_in, Uy_in: object arrays (nstations,) of y [m] and dU/dy [1/s] profiles.
    """
    y_in = y.copy()
    Uy_in = Uy.copy()

    y_in[st_idx] = y_in[st_idx][iy_s[kk] : iy_e[kk] + 1]  # trim the profile
    Uy_in[st_idx] = Uy_in[st_idx][iy_s[kk] : iy_e[kk] + 1]  # trim the profile

    return y_in, Uy_in


def sample_y_range(kk):
    """
    Evaluate the loss on the (a, b) sampling grid for y range kk.
    Input: kk: int, index of the y range.
    Outputs: kk, and (nsample, nsample) arrays of loss, llim and ulim.
    """
    print(f"\nSampling y range NO.{kk} of {len(y_s)-1}" + "=" * 60)

    y_in, Uy_in = trim_inputs(kk)

    loss_slice = np.zeros((nsample, nsample))
    llim_slice = np.zeros((nsample, nsample))
    ulim_slice = np.zeros((nsample, nsample))

    for ii, a in enumerate(a_smpl):
        for jj, b in enumerate(b_smpl):
            loss_slice[ii, jj] = f_loss([a, b], y_in, Uy_in)
            llim_slice[ii, jj] = llim
            ulim_slice[ii, jj] = ulim

    return kk, loss_slice, llim_slice, ulim_slice


def start_cells(loss_slice):
    """
    Pick the starting cells for the local optimisation: the lowest-loss grid cells,
    each at least start_sep cells (along a or b) from those already picked.
    Input: loss_slice: (nsample, nsample) array of the sampled loss.
    Output: list of up to nstart (i, j) grid indices, in ascending loss.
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

# exponent of delta in \tilde{y} = y / (delta^a * delta_tau^(1-a))
a_smpl = np.linspace(smpl_lo, smpl_hi, nsample)
b_smpl = np.linspace(smpl_lo, smpl_hi, nsample)

loss_smpl = np.zeros((len(y_s), nsample, nsample))

llim_arr_smpl = np.zeros((len(y_s), nsample, nsample))
ulim_arr_smpl = np.zeros((len(y_s), nsample, nsample))

n_jobs_sampling = min(os.cpu_count() or 1, len(y_s))
# n_jobs_sampling = max(1, (os.cpu_count() or 1) - 2)
# n_jobs_sampling = 8

sampling_results = Parallel(n_jobs=n_jobs_sampling, verbose=10)(
    delayed(sample_y_range)(kk) for kk in range(len(y_s))
)

for kk, loss_slice, llim_slice, ulim_slice in sampling_results:
    loss_smpl[kk] = loss_slice
    llim_arr_smpl[kk] = llim_slice
    ulim_arr_smpl[kk] = ulim_slice


# Local optimisation from the lowest grid cells ##################################

# alpha: the exponent of delta in \tilde{y} = y / (delta^alpha * delta_tau^(1-alpha))
alpha_opt = np.zeros(len(y_s))
beta_opt = np.zeros(len(y_s))

loss_opt = np.full(len(y_s), np.inf)
llim_opt = np.zeros(len(y_s))
ulim_opt = np.zeros(len(y_s))

# bounds = sampling range, so the local search stays inside the globally searched region
bnds = [(smpl_lo, smpl_hi)] * 2

for kk in range(len(y_s)):

    y_in, Uy_in = trim_inputs(kk)

    print(f"\ny range NO.{kk}" + "=" * 60)
    print(f"Data points in the reference window: {ninterp_arr[kk]}")

    # Nelder-Mead: derivative-free, robust to the non-smooth loss
    # (the set of reference points inside [llim, ulim] changes discretely with a)
    for i_g, j_g in start_cells(loss_smpl[kk]):
        res = minimize(
            f_loss,
            [a_smpl[i_g], b_smpl[j_g]],
            args=(y_in, Uy_in),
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
    f_loss([alpha_opt[kk], beta_opt[kk]], y_in, Uy_in)
    llim_opt[kk] = llim
    ulim_opt[kk] = ulim

# %% Plotting Parameters
# Plotting Parameters ############################################################
# Plotting Parameters ############################################################
# Plotting Parameters ############################################################
# Plotting Parameters ############################################################

# index of the y range
idx0 = 0
idx1 = len(y_s) // 2
idx2 = len(y_s) - 1


def compute_transforms(a, b):
    """
    Transform all profiles with exponents a (for y) and b (for dU/dy).
    Inputs: a, b: floats, exponents of delta in the length scales of y and dU/dy.
    Outputs: sy_interp, sUy_interp: (nstations,) scalings of y and dU/dy;
             y_tran, Uy_tran: object arrays (nstations,) of the transformed profiles.
    """
    sy_interp = np.zeros(len(nstations))
    sUy_interp = np.zeros(len(nstations))
    y_tran = np.zeros(len(nstations), dtype=object)
    Uy_tran = np.zeros(len(nstations), dtype=object)

    for i in range(len(nstations)):
        sy_interp[i] = delta[i] ** a * delta_tau[i] ** (1 - a)
        sUy_interp[i] = u_tau[i] * (delta[i] ** b * delta_tau[i] ** (1 - b)) ** (-1)

        Uy_tran[i] = Uy[i] / sUy_interp[i]
        y_tran[i] = y[i] / sy_interp[i]

    return sy_interp, sUy_interp, y_tran, Uy_tran


sy_interp_0, sUy_interp_0, y_tran0, Uy_tran0 = compute_transforms(
    alpha_opt[idx0], beta_opt[idx0]
)
sy_interp_1, sUy_interp_1, y_tran1, Uy_tran1 = compute_transforms(
    alpha_opt[idx1], beta_opt[idx1]
)
sy_interp_2, sUy_interp_2, y_tran2, Uy_tran2 = compute_transforms(
    alpha_opt[idx2], beta_opt[idx2]
)


print(f"exponent of delta (y): {alpha_opt}")
print(f"exponent of delta (dU/dy): {beta_opt}")

# %% Plotting Distribution
# Plotting Distribution ##########################################################
# Plotting Distribution ##########################################################
# Plotting Distribution ##########################################################
# Plotting Distribution ##########################################################


fig, ax = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)

##################################################################################


##################################################################################
for i in range(len(nstations)):
    color = colors[i]
    ax[0, 0].plot(y_tran0[i], Uy_tran0[i], color=color)

ax[0, 0].set_xscale("log")
ax[0, 0].set_yscale("log")
ax[0, 0].set_xlabel(r"$\tilde{y}$")
ax[0, 0].set_ylabel(r"$d\widetilde{\overline{U}}/d\tilde{y}$ (step 2 only)")

fy2 = f"{-alpha_opt[idx0]:.3f}"
fy3 = f"{-1+alpha_opt[idx0]:.3f}"
fUy2 = f"{beta_opt[idx0]:.3f}"
fUy3 = f"{1-beta_opt[idx0]:.3f}"

ax[0, 0].text(
    0.05,
    0.7,
    f"y range: [{y[st_idx][iy_s[idx0]]:.3f},{y[st_idx][iy_e[idx0]]:.3f}]"
    f"\nloss: {loss_opt[idx0]:.5f}"
    "\n\n"
    rf"$\tilde{{y}}=\delta^{{{fy2}}}\delta_\tau^{{{fy3}}}y$"
    "\n"
    rf"$\tilde{{\frac{{dU}}{{dy}}}}=u_\tau^{{-1}}\delta^{{{fUy2}}}\delta_\tau^{{{fUy3}}}\frac{{dU}}{{dy}}$",
    transform=ax[0, 0].transAxes,
    fontsize=15,
    va="top",
    ha="left",
)


##################################################################################
for i in range(len(nstations)):
    color = colors[i]
    ax[0, 1].plot(y_tran1[i], Uy_tran1[i], color=color)

ax[0, 1].set_xscale("log")
ax[0, 1].set_yscale("log")
ax[0, 1].set_xlabel(r"$\tilde{y}$")
ax[0, 1].set_ylabel(r"$d\widetilde{\overline{U}}/d\tilde{y}$ (step 2 only)")

fy2 = f"{-alpha_opt[idx1]:.3f}"
fy3 = f"{-1+alpha_opt[idx1]:.3f}"
fUy2 = f"{beta_opt[idx1]:.3f}"
fUy3 = f"{1-beta_opt[idx1]:.3f}"

ax[0, 1].text(
    0.05,
    0.7,
    f"y range: [{y[st_idx][iy_s[idx1]]:.3f},{y[st_idx][iy_e[idx1]]:.3f}]"
    f"\nloss: {loss_opt[idx1]:.5f}"
    "\n\n"
    rf"$\tilde{{y}}=\delta^{{{fy2}}}\delta_\tau^{{{fy3}}}y$"
    "\n"
    rf"$\tilde{{\frac{{dU}}{{dy}}}}=u_\tau^{{-1}}\delta^{{{fUy2}}}\delta_\tau^{{{fUy3}}}\frac{{dU}}{{dy}}$",
    transform=ax[0, 1].transAxes,
    fontsize=15,
    va="top",
    ha="left",
)


##################################################################################
for i in range(len(nstations)):
    color = colors[i]
    ax[0, 2].plot(y_tran2[i], Uy_tran2[i], color=color)

ax[0, 2].set_xscale("log")
ax[0, 2].set_yscale("log")
ax[0, 2].set_xlabel(r"$\tilde{y}$")
ax[0, 2].set_ylabel(r"$d\widetilde{\overline{U}}/d\tilde{y}$ (step 2 only)")

fy2 = f"{-alpha_opt[idx2]:.3f}"
fy3 = f"{-1+alpha_opt[idx2]:.3f}"
fUy2 = f"{beta_opt[idx2]:.3f}"
fUy3 = f"{1-beta_opt[idx2]:.3f}"

ax[0, 2].text(
    0.05,
    0.7,
    f"y range: [{y[st_idx][iy_s[idx2]]:.3f},{y[st_idx][iy_e[idx2]]:.3f}]"
    f"\nloss: {loss_opt[idx2]:.5f}"
    "\n\n"
    rf"$\tilde{{y}}=\delta^{{{fy2}}}\delta_\tau^{{{fy3}}}y$"
    "\n"
    rf"$\tilde{{\frac{{dU}}{{dy}}}}=u_\tau^{{-1}}\delta^{{{fUy2}}}\delta_\tau^{{{fUy3}}}\frac{{dU}}{{dy}}$",
    transform=ax[0, 2].transAxes,
    fontsize=15,
    va="top",
    ha="left",
)

##################################################################################
yrange = np.column_stack(
    [
        llim_opt[idx0] * sy_interp_0,
        ulim_opt[idx0] * sy_interp_0,
    ]
)

for i in range(len(nstations)):
    color = colors[i]
    ax[1, 0].plot(y[i], Uy[i] * (1e-1) ** i, color=color)
    mask = (y[i] >= yrange[i, 0]) & (y[i] <= yrange[i, 1])
    ax[1, 0].plot(
        y[i][mask], Uy[i][mask] * (1e-1) ** i, color=color, linewidth=9, alpha=0.5
    )

ax[1, 0].set_xscale("log")
ax[1, 0].set_yscale("log")
ax[1, 0].set_xlabel(r"$y$ [m]")
ax[1, 0].set_ylabel(r"$d\overline{U}/dy$ [1/s]")


##################################################################################
yrange = np.column_stack(
    [
        llim_opt[idx1] * sy_interp_1,
        ulim_opt[idx1] * sy_interp_1,
    ]
)

for i in range(len(nstations)):
    color = colors[i]
    ax[1, 1].plot(y[i], Uy[i] * (1e-1) ** i, color=color)
    mask = (y[i] >= yrange[i, 0]) & (y[i] <= yrange[i, 1])
    ax[1, 1].plot(
        y[i][mask], Uy[i][mask] * (1e-1) ** i, color=color, linewidth=9, alpha=0.5
    )

ax[1, 1].set_xscale("log")
ax[1, 1].set_yscale("log")
ax[1, 1].set_xlabel(r"$y$ [m]")
ax[1, 1].set_ylabel(r"$d\overline{U}/dy$ [1/s]")

##################################################################################
yrange = np.column_stack(
    [
        llim_opt[idx2] * sy_interp_2,
        ulim_opt[idx2] * sy_interp_2,
    ]
)

for i in range(len(nstations)):
    color = colors[i]
    ax[1, 2].plot(y[i], Uy[i] * (1e-1) ** i, color=color)
    mask = (y[i] >= yrange[i, 0]) & (y[i] <= yrange[i, 1])
    ax[1, 2].plot(
        y[i][mask], Uy[i][mask] * (1e-1) ** i, color=color, linewidth=9, alpha=0.5
    )

ax[1, 2].set_xscale("log")
ax[1, 2].set_yscale("log")
ax[1, 2].set_xlabel(r"$y$ [m]")
ax[1, 2].set_ylabel(r"$d\overline{U}/dy$ [1/s]")


# plt.tight_layout()

# plt.show()

# fig.savefig("figures/figure1.pdf")


# %% a,b vs y
# a,b vs y #########################################################################
# a,b vs y #########################################################################
# a,b vs y #########################################################################
# a,b vs y #########################################################################

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.5))

#########################################################################

# Calculate alpha and beta ranges from mask
alpha_min = np.zeros(len(y_s))
alpha_max = np.zeros(len(y_s))
beta_min = np.zeros(len(y_s))
beta_max = np.zeros(len(y_s))

y_mid = np.exp((np.log(y_s) + np.log(y_e)) / 2)

# Plot optimal values
ax[0].plot(y_mid, alpha_opt, "ok", label=r"optimal $a$", markersize=7)
ax[0].plot(
    y_mid, beta_opt, "s", color="blue", alpha=0.6, label=r"optimal $b$", markersize=6
)


# ax[0].text(
#     0.6,
#     0.3,
#     r"$\tilde{y}=(\delta^\alpha\delta_\tau^{1-\alpha})^{-1} y$"
#     "\n"
#     r"$\tilde{\frac{dU}{dy}}=u_\tau^{-1}(\delta^\beta\delta_\tau^{1-\beta})\frac{dU}{dy}$",
#     transform=ax[0].transAxes,
#     fontsize=15,
#     va="top",
#     ha="left",
# )

# ax[0][1,1].set_xlim([0, 1.5])
ax[0].legend(frameon=False, ncol=1, fontsize=14)

ax[0].set_xscale("log")
ax[0].set_xlabel(r"$y\ [m]$")
ax[0].set_ylabel(r"$a,\ b$")
ax[0].set_yticks(np.arange(0, 1.1, 0.5))


ax[0].text(
    -0.15,
    1.1,
    r"$(a)$",
    transform=ax[0].transAxes,
    fontsize=16,
    va="top",
    ha="left",
)


def y_to_yp(y):
    return y / delta_tau[st_idx]


ax2 = ax[0].twiny()
ax2.set_xlim(y_to_yp(ax[0].get_xlim()))
ax2.set_xscale("log")
ax2.set_xlabel(r"$y/\delta_\nu$")


#########################################################################

# Ten stations
idx = np.argmax(loss_opt)

print(f"Optimal station index: {idx}")

a = alpha_opt[idx]
b = beta_opt[idx]

print(f"optimal a: {a:.3f}, optimal b: {b:.3f}")

print(f"minimal loss: {loss_opt[idx]:.4f}")

_, _, y_tran, Uy_tran = compute_transforms(a, b)

for i in range(len(nstations)):
    ax[1].plot(
        y_tran[i],
        Uy_tran[i],
        "-",
        color=colors[i],
        linewidth=2.5,
        label=f"$Re_\\tau={Re_tau[i]:.0f}$",
    )

yllim = llim_opt[idx]
yulim = ulim_opt[idx]

mask = (y_tran[st_idx] >= yllim) & (y_tran[st_idx] <= yulim)

ax[1].plot(
    y_tran[st_idx][mask],
    Uy_tran[st_idx][mask],
    "k",
    linewidth=9,
    alpha=0.3,
)


ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel(r"$\tilde{y}$")
ax[1].set_ylabel(r"$\mathrm{d}\widetilde{\overline{U}/\mathrm{d}y}$")


# # Ten stations
# ax[1].set_xlim(2e-6, None)

# ax[1].set_xticks([1e-5, 1e-3, 1e-1])

ax[1].set_xlim(2e-5, 6)
ax[1].set_xticks([1e-4, 1e-2, 1e0])


ax[1].text(
    -0.17, 1.1, r"$(b)$", transform=ax[1].transAxes, fontsize=16, va="top", ha="left"
)

ax[1].legend(frameon=False, fontsize=12, ncol=2, loc="lower left", handlelength=3)

plt.tight_layout()

plt.show()

# plt.savefig(
#     "figures/ch_ab_y_10.pdf",
#     format="pdf",
#     bbox_inches="tight",
# )


# %% a vs b 
# a vs b ######################################################################
# a vs b ######################################################################
# a vs b ######################################################################
# a vs b ######################################################################

fig, ax = plt.subplots(1, 1, figsize=(5, 4.5))

alpha_opt_trim = alpha_opt[8:-2]
beta_opt_trim = beta_opt[8:-2]

# alpha_opt_trim = alpha_opt
# beta_opt_trim = beta_opt

coeffs = np.polyfit(alpha_opt_trim, beta_opt_trim, deg=1)
p = np.poly1d(coeffs)

print(f"Fitted line: {p}")

ax.plot(alpha_opt_trim, beta_opt_trim, "ok")

alpha_max = np.max(alpha_opt_trim)
alpha_min = np.min(alpha_opt_trim)
ax.plot([alpha_min, alpha_max], [p(alpha_min), p(alpha_max)], "-k", linewidth=1)

# ax.plot([0, 1], [0, 1], linewidth=1, label=r"$\alpha=\beta$")

ax.set_xlim([-0.2, 2.2])
ax.set_ylim([-0.2, 2.2])
ax.set_xticks(np.arange(0, 2.1, 0.5))
ax.set_yticks(np.arange(0, 2.1, 0.5))
ax.legend(frameon=False, ncol=1, fontsize=14)

ax.set_xlabel(r"$a$")
ax.set_ylabel(r"$b$")

plt.tight_layout()

# fig.savefig(
#     "figures/ch_a_b_fit.pdf",
#     format="pdf",
#     bbox_inches="tight",
# )

plt.show()


# %% save data for sampling processing
# save data for sampling processing ################################################
# save data for sampling processing ################################################
# save data for sampling processing ################################################
# save data for sampling processing ################################################

def nominal_re(station):
    """Return the nominal Re_tau in a station name as a string (e.g. 'LM5200' -> '5200')."""
    return "".join(ch for ch in station if ch.isdigit())


sampling_filename = (
    f"turbulent_channel/results/sampling_n{len(nstations)}_"
    f"{nominal_re(nstations[np.argmax(Re_tau)])}_{nominal_re(nstations[np.argmin(Re_tau)])}_Nw{Nw}.npz"
)

np.savez(
    sampling_filename,
    y_s=y_s,
    y_e=y_e,
    iy_s=iy_s,
    iy_e=iy_e,
    a_smpl=a_smpl,
    b_smpl=b_smpl,
    loss_smpl=loss_smpl,
    llim_arr_smpl=llim_arr_smpl,
    ulim_arr_smpl=ulim_arr_smpl,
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
    delta=delta,
    delta_tau=delta_tau,
    Re_tau=Re_tau,
    u_tau=u_tau,
    Uy=Uy,
    y=y,
)


print(f"Data saved for sampling processing:\n{sampling_filename}.")

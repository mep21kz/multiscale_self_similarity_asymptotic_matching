"""
Description:
    - This code read turbulent channel DNS data from
        - http://turbulence.ices.utexas.edu
        - https://torroja.dmt.upm.es

    - The code choose a range of y of one profile (profile index: st_idx), and find the corresponding ranges of other profiles which can provide the best collapse

"""

# %% load the necessary libraries and functions
# load the necessary libraries and functions #####################################
# load the necessary libraries and functions #####################################
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CHANNEL_DIR = os.path.join(PROJECT_ROOT, "turbulent_channel")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")  # output folder for figures

if CHANNEL_DIR not in sys.path:
    sys.path.insert(0, CHANNEL_DIR)

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.interpolate import interp1d
from matplotlib.ticker import LogLocator, NullFormatter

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

# choose a y range
y_s = np.array([0.0])
y_e = np.array([1.0])

# the reference station (profile)
case = nstations[-1]
st_idx = nstations.index(case)
print(f"Profile {case} is selected as a reference")

# set the iteration number for symbolic regression
niter_sr = 100

var0 = np.ones((len(nstations) - 1, 2))

# initial guess for the optimisation
# I.C. = 1
c1 = 1.0
c2 = 0.0
# I.C. = c2*random
# c1 = 0.0
# c2 = 5.0

np.random.seed(42)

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

# trim the selected profile for collapsing #######################################
y_in = y.copy()
Uy_in = Uy.copy()

# choose the k range of profiles for collapsing
iy_s = np.argmin(np.abs(y[st_idx] - y_s))
iy_e = np.argmin(np.abs(y[st_idx] - y_e))

print(f"Searching y range: y=\n{np.column_stack((y[st_idx][iy_s], y[st_idx][iy_e]))}")

y_in[st_idx] = y_in[st_idx][iy_s : iy_e]  # trim the profile
Uy_in[st_idx] = Uy_in[st_idx][iy_s : iy_e]  # trim the profile


# %% plot selected data
# plot selected data #############################################################
# plot selected data #############################################################
# plot selected data #############################################################
# plot selected data #############################################################

fig, ax = plt.subplots(1, 3, figsize=(16, 4))

colors = plt.cm.copper(np.linspace(0.15, 0.85, len(nstations)))  

for i in range(len(nstations)):
    ax[0].plot(
        y[i], Uy[i], label=f"{nstations[i]}: $Re_\\tau={Re_tau[i]:.2f}$", color=colors[i]
    )

ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel(r"$y$ [m]")
ax[0].set_ylabel(r"$\displaystyle\frac{d\overline{U}}{dy}$ [1/s]")
ax[0].set_xlim([1e-6, None])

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
    ax[1].plot(
        y[i] / delta_tau[i],
        Uy[i] * delta_tau[i] / u_tau[i],
        label=f"$Re_\\tau={Re_tau[i]:.2f}$",
        color=colors[i],
    )

ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlim([1e-2, None])
ax[1].set_ylim([1e-4, None])
ax[1].set_xlabel(r"$y/\delta_\tau$")
ax[1].set_ylabel(r"$\displaystyle\frac{d\overline{U}}{dy}\frac{\delta_\tau}{u_\tau}$")

ax[1].text(
    1 - 0.075,
    0.95,
    r"$(b)$",
    transform=ax[1].transAxes,
    fontsize=14,
    va="top",
    ha="left",
)

# ---------------------------------------------------------------------------------

for i in range(len(nstations)):
    ax[2].plot(
        y[i] / delta[i],
        Uy[i] * delta[i] / u_tau[i],
        label=f"$Re_\\tau={Re_tau[i]:.2f}$",
        color=colors[i],
    )

ax[2].set_xscale("log")
ax[2].set_yscale("log")
ax[2].set_xlim([1e-3, None])
ax[2].set_ylim([1e-1, None])
ax[2].set_xlabel(r"$y/\delta$")
ax[2].set_ylabel(r"$\displaystyle\frac{d\overline{U}}{dy}\frac{\delta}{u_\tau}$")

ax[2].text(
    1 - 0.075,
    0.95,
    r"$(c)$",
    transform=ax[2].transAxes,
    fontsize=14,
    va="top",
    ha="left",
)

plt.tight_layout()

# %% Define loss functions
# Define loss functions ##########################################################
# Define loss functions ##########################################################
# Define loss functions ##########################################################
# Define loss functions ##########################################################


def loss(var, xinput, yinput):
    global llim, ulim

    var = np.reshape(var, (len(nstations) - 1, 2))

    xtran = []
    ytran = []

    # Build transformed profiles, keeping the reference profile unchanged.
    j = 0
    for i in range(len(nstations)):
        if i == st_idx:
            xtran.append(xinput[i])
            ytran.append(yinput[i])
        else:
            xtran.append(var[j, 0] * xinput[i])
            ytran.append(var[j, 1] * yinput[i])
            j += 1

    xtran_min = np.array([arr.min() for arr in xtran])
    xtran_max = np.array([arr.max() for arr in xtran])

    llim = np.max(xtran_min)
    ulim = np.min(xtran_max)

    if llim > ulim:
        # raise ValueError("WARNING!\n")
        return 1e12

    # Evaluate all profiles at the points of the (unscaled) reference profile.
    mask = xtran[st_idx] > 0
    newgr = xtran[st_idx][mask]
    llim = newgr[0]
    ulim = newgr[-1]

    new_y = np.zeros((len(nstations), len(newgr)))
    for i in range(len(nstations)):
        if i == st_idx:
            new_y[i, :] = ytran[i][mask]
        else:
            f = interp1d(xtran[i], ytran[i], kind="cubic", fill_value="extrapolate")
            new_y[i, :] = f(newgr)

    # only the pairs i < j are needed (the matrix is symmetric with a zero diagonal)
    dist_mat = np.zeros((len(nstations), len(nstations)))
    for i in range(len(nstations)):
        for j in range(i + 1, len(nstations)):
            dist_mat[i, j] = np.mean(
                ((new_y[i, :] - new_y[j, :]) * 2 / (new_y[i, :] + new_y[j, :] + 1e-12))
                ** 2
            )
    dist = np.mean(dist_mat[np.triu_indices(len(nstations), k=1)])

    return dist


# Interpret scaling of y #########################################################
def interpret_scaling_y(s_y):
    def loss_k(var, scal, lib):
        f = var[0]
        f *= np.power(lib[:, 0], var[1])
        f *= np.power(lib[:, 1], 1 - var[1])

        f = np.reshape(f, (np.size(f), 1))
        dist = np.sum((f - scal) ** 2)

        return dist

    scal = 1 / s_y
    scal = np.reshape(scal, (np.size(scal), 1))

    lib = np.array([delta, delta_tau]).T

    fmin1 = np.inf

    for i in range(niter_sr):
        var = np.zeros((np.shape(lib)[1] + 1 - 1))
        # +1: constant var[0], add a multiplitative constant to the power law as a bias
        # -1: one relation obtained from the dimensional constraint
        var += 10 * (np.random.rand(len(var)) - 0.5)

        res = minimize(loss_k, var, args=(scal, lib), bounds=None, method="L-BFGS-B")

        var_b = res.x.copy()
        var_b = np.append(var_b, 1 - var_b[1])

        if res.fun < fmin1:
            fmin1 = res.fun
            var_b1 = var_b.copy()

    sy_const = 1.0 / var_b1[0]

    var_b1 = -var_b1

    sy_delta = var_b1[1]
    sy_delta_tau = var_b1[2]

    return sy_const, sy_delta, sy_delta_tau, fmin1


# Interpret scaling of Uy ########################################################
def interpret_scaling_Uy(s_Uy):
    def loss_E(var, scal, lib):
        f = var[0]
        f *= np.power(lib[:, 0], 1)
        f *= np.power(lib[:, 1], var[1])
        f *= np.power(lib[:, 2], -1 - var[1])

        f = np.reshape(f, (np.size(f), 1))
        dist = np.sum((f - scal) ** 2)

        return dist

    scal = 1 / s_Uy
    scal = np.reshape(scal, (np.size(scal), 1))

    lib = np.array([u_tau, delta, delta_tau]).T

    fmin2 = np.inf

    for i in range(niter_sr):
        var = np.zeros((np.shape(lib)[1] + 1 - 2))
        # +1: constant var[0], add a multiplitative constant to the power law as a bias
        # -2: two relations obtained from the dimensional constraint
        var += 10 * (np.random.rand(np.size(var)) - 0.5)

        res = minimize(loss_E, var, args=(scal, lib), bounds=None, method="L-BFGS-B")

        var_b = res.x.copy()
        var_b = np.append(var_b, -1 - var_b[1])

        if res.fun < fmin2:
            fmin2 = res.fun
            var_b2 = var_b.copy()

    sUy_const = 1.0 / var_b2[0]

    var_b2 = -var_b2

    sUy_delta = var_b2[1]
    sUy_delta_tau = var_b2[2]

    return sUy_const, sUy_delta, sUy_delta_tau, fmin2


# %% MAIN MAIN MIAN
# main ###########################################################################
# main ###########################################################################
# main ###########################################################################
# main ###########################################################################

var = c1 * var0.flatten() + c2 * (np.random.rand(2 * (len(nstations) - 1)))

# Bounds on (alpha_i, beta_i) for each non-reference station:
#   alpha_i >= y_ref[-1] / y_i[-1], so the scaled profile alpha_i * y_i reaches the top
#   of the reference window; no upper bound is needed, because every profile starts
#   at y = 0 and therefore always covers the bottom of the window.
#   beta_i > 0 keeps the scaled Uy positive.
bnds = []

for i in range(len(nstations)):
    if i != st_idx:
        bnds.append((y_in[st_idx][-1] / (y_in[i][-1] + 1e-12), None))
        bnds.append((1e-12, None))

# step 1: optimise the scalings of y and Uy for each station
res = minimize(loss, var, args=(y_in, Uy_in), bounds=bnds, method="L-BFGS-B")

loss_opt = res.fun

# insert the reference station (scaling = 1) at st_idx
res_x = np.reshape(res.x, (len(nstations) - 1, 2))
sy_mat = np.insert(res_x[:, 0], st_idx, 1.0)
sUy_mat = np.insert(res_x[:, 1], st_idx, 1.0)

# step 2: interpret the scalings as power laws of delta and delta_tau
sy_const, sy_delta, sy_delta_tau, sy_loss_sr = interpret_scaling_y(sy_mat)
sUy_const, sUy_delta, sUy_delta_tau, sUy_loss_sr = interpret_scaling_Uy(sUy_mat)

print("\n" + "=" * 60)

print("Results summary:")
print(f"res.fun = {loss_opt}")

print(f"\nScalings for y ({len(nstations)} stations):")
print(sy_mat)
print(f"\nScalings for Uy ({len(nstations)} stations):")
print(sUy_mat)

print("\nExponents of delta, delta_tau, and loss w.r.t. y:")
print(sy_delta, sy_delta_tau, sy_loss_sr)
print("\nExponents of delta, delta_tau, and loss w.r.t. Uy:")
print(sUy_delta, sUy_delta_tau, sUy_loss_sr)

print("\n" + "=" * 60)

# %% Plotting Parameters
# Plotting Parameters ############################################################
# Plotting Parameters ############################################################
# Plotting Parameters ############################################################
# Plotting Parameters ############################################################

# step-2 scalings (power laws) and the transformed profiles
sy_interp = np.zeros(len(nstations))
sUy_interp = np.zeros(len(nstations))
y_tran = np.zeros(len(nstations), dtype=object)
Uy_tran = np.zeros(len(nstations), dtype=object)

for i in range(len(nstations)):
    sy_interp[i] = sy_const * delta[i] ** sy_delta * delta_tau[i] ** sy_delta_tau
    y_tran[i] = sy_interp[i] * y[i]

    sUy_interp[i] = (
        sUy_const
        * u_tau[i] ** (-1)
        * delta[i] ** sUy_delta
        * delta_tau[i] ** sUy_delta_tau
    )
    Uy_tran[i] = sUy_interp[i] * Uy[i]

Sy_diff = np.abs(sy_interp - sy_mat)
SUy_diff = np.abs(sUy_interp - sUy_mat)

print(f"sy_const:{sy_const}")
print(f"sy_delta:{sy_delta}")
print(f"sy_delta_tau:{sy_delta_tau}")
print(f"delta:{delta}")
print(f"delta_tau:{delta_tau}")

print("\nLoss of step1 optimisation:")
print(f"loss_opt:{loss_opt}")

print("\nLoss of step2 symbolic regression:")
print(f"sy_loss_sr:", sy_loss_sr)
print(f"sUy_loss_sr:", sUy_loss_sr)

# Print a table with station index as header (no function)
rows = [
    "sy_mat(step1)",
    "sUy_mat(step1)",
    "sy_interp(step2)",
    "SUy_interp(step2)",
    "Sy_diff",
    "SUy_diff",
]
label_w = max(len(r) for r in rows) + 2
print(
    f"\nScalings table (columns = station idx):\n"
    + f"{'case':<{label_w}} "
    + "".join(f"{i:>12}" for i in range(len(nstations)))
)
for name, values in zip(
    rows,
    [sy_mat, sUy_mat, sy_interp, sUy_interp, Sy_diff, SUy_diff],
):
    row_str = f"{name:<{label_w}} " + "".join(f"{v:>12.6g}" for v in values)
    print(row_str)


# %% Plotting step 1 collapse and step 2 collapse
# Plotting step 1 collapse and step 2 collapse ###################################
# Plotting step 1 collapse and step 2 collapse ###################################
# Plotting step 1 collapse and step 2 collapse ###################################
# Plotting step 1 collapse and step 2 collapse ###################################

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))

colors = plt.cm.copper(np.linspace(0.15, 0.85, len(nstations)))  # one colour per station

#########################################################################

# all stations
for i in range(len(nstations)):
    ax[0].plot(
        y[i] * sy_mat[i],
        Uy[i] * sUy_mat[i],
        "-",
        color=colors[i],
        linewidth=2.5,
        alpha=1,
        label=f"$Re_\\tau={Re_tau[i]:.0f}$",
    )

# Set scales and limits
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel(r"$\tilde{y}$")
ax[0].set_ylabel(r"$\mathrm{d}\widetilde{\overline{U}/\mathrm{d}y}$ (step 1)")

ax[0].set_xlim([1e-6, None])

ax[0].minorticks_on()

ax[0].text(
    -0.2,
    1.1,
    r"$(a)$",
    transform=ax[0].transAxes,
    fontsize=16,
    va="top",
    ha="left",
)


ax[0].legend(frameon=False, fontsize=12, ncol=2, loc="lower left", handlelength=3)


#########################################################################

# all stations
for i in range(len(nstations)):
    ax[1].plot(
        y_tran[i],
        Uy_tran[i],
        "-",
        color=colors[i],
        linewidth=2.5,
        alpha=1,
    )


ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel(r"$\tilde{y}$")
ax[1].set_ylabel(r"$\mathrm{d}\widetilde{\overline{U}/\mathrm{d}y}$ (step 2)")

ax[1].set_xlim([1e-6, None])


ax[1].minorticks_on()


ax[1].text(
    -0.2, 1.1, r"$(b)$", transform=ax[1].transAxes, fontsize=16, va="top", ha="left"
)


plt.tight_layout()


# %% one-scale
# one-scale #########################################################################
# one-scale #########################################################################
# one-scale #########################################################################
# one-scale #########################################################################
print("=" * 60)
print("Results summary:")
print(f"loss_opt={loss_opt}")
print(f"sy_loss={sy_loss_sr}")
print(f"sUy_loss={sUy_loss_sr}")

print(
    f"\\tilde{{y}} = {sy_const:0.3f} * delta^{sy_delta:0.3f} * delta_tau^{sy_delta_tau:0.3f} *y"
)
print(
    f"\\tilde{{Uy}} = {sUy_const:0.3f} * u_tau^{{-1}} * delta^{sUy_delta:0.3f} * delta_tau^{sUy_delta_tau:0.3f} * Uy"
)
print("=" * 60)

fig, ax = plt.subplots(2, 2, figsize=(10.5, 8))

colors = plt.cm.copper(np.linspace(0.15, 0.85, len(nstations)))  # one colour per station

#########################################################################

# all stations
for i in range(len(nstations)):
    ax[0][0].plot(
        y[i],
        Uy[i],
        "-",
        color=colors[i],
        linewidth=2.5,
        alpha=1,
        label=f"$Re_\\tau={Re_tau[i]:.0f}$",
    )

# Set scales and limits
ax[0][0].set_xscale("log")
ax[0][0].set_yscale("log")
ax[0][0].set_xlabel(r"$y\, [\mathrm{m}]$")
ax[0][0].set_ylabel(r"$\mathrm{d}\overline{U}/\mathrm{d}y\, [\mathrm{1/s}]$")


ax[0][0].set_xlim([3e-5, 2])
ax[0][0].set_ylim([5e-5, 500])

ax[0][0].set_xticks([1e-4, 1e-2, 1e0])
ax[0][0].set_yticks([1e-4, 1e-2, 1e0, 1e2])

ax[0][0].minorticks_off()


ax[0][0].text(
    -0.2,
    1.1,
    r"$(a)$",
    transform=ax[0][0].transAxes,
    fontsize=16,
    va="top",
    ha="left",
)


ax[0][0].legend(frameon=False, fontsize=12, ncol=2, loc="lower left", handlelength=3)


#########################################################################

# all stations
for i in range(len(nstations)):
    ax[0][1].plot(
        y[i] * sy_mat[i] / sy_const,
        Uy[i] * sUy_mat[i] / sUy_const,
        "-",
        color=colors[i],
        linewidth=2.5,
        alpha=1,
    )


ax[0][1].set_xscale("log")
ax[0][1].set_yscale("log")
ax[0][1].set_xlabel(r"$\tilde{y}$")
ax[0][1].set_ylabel(r"$\mathrm{d}\widetilde{\overline{U}/\mathrm{d}y}$")

ax[0][1].set_xlim([1e-5, 3])
ax[0][1].set_ylim([1e-4, None])

ax[0][1].set_xticks([1e-4, 1e-2, 1e0])
ax[0][1].set_yticks([1e-3, 1e0, 1e3])

ax[0][1].minorticks_off()


ax[0][1].text(
    -0.2, 1.1, r"$(b)$", transform=ax[0][1].transAxes, fontsize=16, va="top", ha="left"
)

ax[0][1].text(
    0.8, 0.9, "Step 1", transform=ax[0][1].transAxes, fontsize=16, va="top", ha="left"
)

#########################################################################

# all stations
for i in range(len(nstations)):
    ax[1][0].plot(
        y_tran[i] / sy_const,
        Uy_tran[i] / sUy_const,
        "-",
        color=colors[i],
        linewidth=2.5,
        alpha=1,
    )


ax[1][0].set_xscale("log")
ax[1][0].set_yscale("log")
ax[1][0].set_xlabel(r"$\tilde{y}$")
ax[1][0].set_ylabel(r"$\mathrm{d}\widetilde{\overline{U}/\mathrm{d}y}$")

ax[1][0].set_xlim([1e-5, 3])
ax[1][0].set_ylim([1e-4, None])

ax[1][0].set_xticks([1e-4, 1e-2, 1e0])
ax[1][0].set_yticks([1e-3, 1e0, 1e3])

ax[1][0].minorticks_off()


ax[1][0].text(
    -0.2, 1.1, r"$(c)$", transform=ax[1][0].transAxes, fontsize=16, va="top", ha="left"
)

ax[1][0].text(
    0.8, 0.9, "Step 2", transform=ax[1][0].transAxes, fontsize=16, va="top", ha="left"
)

#########################################################################

yrange = np.column_stack(
    [
        llim / sy_mat,
        ulim / sy_mat,
    ]
)

n_points = 2000
y_itp = np.zeros((len(nstations), n_points))
Uy_itp = np.zeros((len(nstations), n_points))

for i in range(len(nstations)):
    y_itp[i] = np.linspace(yrange[i, 0], yrange[i, 1], n_points)
    Uy_itp[i] = np.interp(y_itp[i], y[i], Uy[i])

# all stations
for i in range(len(nstations)):
    ax[1][1].plot(
        y[i],
        Uy[i] * (1e-1) ** i,
        "-",
        color=colors[i],
        linewidth=2.5,
        alpha=1,
    )
    ax[1][1].plot(
        y_itp[i],
        Uy_itp[i] * (1e-1) ** i,
        "-",
        color=colors[i],
        linewidth=7,
        alpha=0.5,
    )


ax[1][1].set_xscale("log")
ax[1][1].set_yscale("log")
ax[1][1].set_xlabel(r"$y\, [\mathrm{m}]$")
ax[1][1].set_ylabel(
    r"$10^{-j}\times\mathrm{d}\overline{U}/\mathrm{d}y\, [\mathrm{1/s}]$"
)

ax[1][1].set_xlim([3e-5, 2])
ax[1][1].set_ylim([3e-13, 1e3])

ax[1][1].set_xticks([1e-4, 1e-2, 1e0])
ax[1][1].set_yticks([1e-11, 1e-5, 1e1])

ax[1][1].minorticks_off()

ax[1][1].text(
    -0.2, 1.1, r"$(d)$", transform=ax[1][1].transAxes, fontsize=16, va="top", ha="left"
)

for a in ax.flat:
    a.xaxis.set_minor_locator(
        LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100)
    )
    a.xaxis.set_minor_formatter(NullFormatter())
    a.tick_params(axis="x", which="minor", length=2)
    a.tick_params(axis="x", which="major", length=4)

plt.tight_layout()

plt.savefig(os.path.join(FIG_DIR, "ch_one_scale.pdf"), format="pdf", bbox_inches="tight", dpi=300)

# %% one-scale (paper plot, 1 by 2)
# one-scale #########################################################################
# one-scale #########################################################################
# one-scale #########################################################################
# one-scale #########################################################################
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))

colors = plt.cm.copper(np.linspace(0.15, 0.85, len(nstations)))  # one colour per station

#########################################################################

# all stations
for i in range(len(nstations)):
    ax[0].plot(
        y[i] / delta[i],
        Uy[i] * delta[i] / Um[i],
        "-",
        color=colors[i],
        linewidth=2.5,
        alpha=1,
        label=f"$Re_\\tau={Re_tau[i]:.0f}$",
    )

# Set scales and limits
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel(r"$y/\delta$")
ax[0].set_ylabel(r"$\left(\delta/U_b\right)\mathrm{d}\overline{U}/\mathrm{d}y$")

ax[0].set_xlim([3e-5, 2])
ax[0].set_ylim([5e-5, None])

ax[0].set_xticks([1e-4, 1e-2, 1e0])
ax[0].set_yticks([1e-4, 1e-2, 1e0, 1e2])

ax[0].minorticks_off()

ax[0].text(
    -0.2,
    1.1,
    r"$(a)$",
    transform=ax[0].transAxes,
    fontsize=16,
    va="top",
    ha="left",
)

ax[0].legend(frameon=False, fontsize=14, ncol=1, loc="lower left", handlelength=3)

#########################################################################

# all stations
for i in range(len(nstations)):
    ax[1].plot(
        y_tran[i] / sy_const,
        Uy_tran[i] / sUy_const,
        "-",
        color=colors[i],
        linewidth=2.5,
        alpha=1,
    )

ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel(r"$\tilde{y}$")
ax[1].set_ylabel(r"$\mathrm{d}\widetilde{\overline{U}/\mathrm{d}y}$")

ax[1].set_xlim([1e-5, 3])
ax[1].set_ylim([1e-4, None])

ax[1].set_xticks([1e-4, 1e-2, 1e0])
ax[1].set_yticks([1e-3, 1e0, 1e3])

ax[1].minorticks_off()

ax[1].text(
    -0.2, 1.1, r"$(b)$", transform=ax[1].transAxes, fontsize=16, va="top", ha="left"
)

# ax[1].text(
#     0.8, 0.9, "Step 2", transform=ax[1].transAxes, fontsize=16, va="top", ha="left"
# )

for a in ax.flat:
    a.xaxis.set_minor_locator(
        LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100)
    )
    a.xaxis.set_minor_formatter(NullFormatter())
    a.tick_params(axis="x", which="minor", length=2)
    a.tick_params(axis="x", which="major", length=4)

plt.tight_layout()

plt.savefig(os.path.join(FIG_DIR, "ch_one_scale_1x2.pdf"), format="pdf", bbox_inches="tight", dpi=300)

# plt.show()



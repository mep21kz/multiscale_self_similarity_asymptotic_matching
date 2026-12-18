"""
Description:
    - Reads mean-velocity-gradient profiles dU/dy of turbulent channel DNS (via data_process.load_data,
      local copies in turbulent_channel/dns-data/ or downloaded) from
        - http://turbulence.ices.utexas.edu
        - https://torroja.dmt.upm.es

    - Searches for the inner (y_flag = 1) or outer (y_flag = 0) range of y in which the profiles
      collapse, with a two-step method:
        - Step 1: for every station i except the reference (st_idx), find the scalings alpha_i, beta_i
          such that (alpha_i * y, beta_i * dU/dy) collapse onto the unscaled reference profile over a
          window [y_s, y_e] of the reference. The loss is the mean, over all station pairs, of the
          mean squared relative difference, evaluated on the points of the reference profile.
        - Step 2: interpret the scalings as power laws (least squares, niter_sr random restarts):
              1/alpha = c * delta^a * delta_tau^(1 - a)
              1/beta  = c * u_tau * delta^b * delta_tau^(-1 - b)

    - The window is shrunk by y_step per iteration: y_s is raised from the wall (outer, y_flag = 0)
      or y_e is lowered from the centreline (inner, y_flag = 1). The search stops once the step-1
      loss falls below eps (noise level of the DNS data plus a tolerance) or the next window has
      fewer than n_pts_min reference points. With warm_start, each window also starts from the previous optimum.

    - The initial guess of step 1 is c1 + c2 * random, to check the effect of the I.C. on the scalings.

    - Outputs: printed search history and scalings, and figures (figures/ch_{inner,outer}_2.pdf); the whole
      history is saved to turbulent_channel/results/ch_{inner,outer}_stations{n}_ref{case}.npz for post-processing.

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
from matplotlib.ticker import LogLocator, NullFormatter
from scipy.optimize import minimize
from scipy.interpolate import interp1d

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
y_step = 0.01
n_pts_min = 5  # stop when the next window has fewer than this many points of the reference profile

# 1: reduce from the upper end y_e
# 0: reduce from the lower end y_s
y_flag = 1  

# thershold
# eps = 0.0
eps = 1.516e-04 + 1e-3 # 1.516e-04 the noise level of the DNS data, calculated in ch_noise_level_estimate.py

# the reference station (profile)
case = nstations[-1]
st_idx = nstations.index(case)
print(f"Profile {case} is selected as a reference")

# set the iteration numbers for optimisation and symbolic regression
niter_sr = 100

var0 = np.ones((len(nstations) - 1, 2))

# initial guess for the optimisation
# I.C. = 1
c1 = 1.0
c2 = 0.0
# I.C. = c2*random
# c1 = 0.0
# c2 = 5.0

# also start from the previous range's optimum and keep the better result
warm_start = True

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
Uzs = []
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
    Uzs.append(data["Uc"] - data["Um"])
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
Uzs = np.array(Uzs)  # Zagarola-Smits velocity scale

# Profile arrays use object dtype because stations may have different grid lengths
y = np.array(y, dtype=object)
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
ax[0].set_ylim([1e-3, None])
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

    # --- Option A: grid = points of the reference profile -------------------------------------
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

    # --- Option B: uniform grid over [llim, ulim] or [np.log(llim), np.log(ulim)]) ------------
    # ninterp = min(len(arr) for arr in xtran)
    # ninterp = max(ninterp, 100)
    # llim = max(llim, 1e-12)  # small offset so that the wall point y = 0 (0/0 in the loss) is excluded
    # newgr = np.linspace(llim, ulim, ninterp)  # linear grid for outer collapse
    # # newgr = np.exp(np.linspace(np.log(llim), np.log(ulim), ninterp))  # log grid for inner collapse
    # new_y = np.zeros((len(nstations), ninterp))
    # for i in range(len(nstations)):
    #     f = interp1d(xtran[i], ytran[i], kind="cubic", fill_value="extrapolate")
    #     new_y[i, :] = f(newgr)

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

    for _ in range(niter_sr):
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
    # lib = np.array([Uzs, delta, delta_tau]).T

    fmin2 = np.inf

    for _ in range(niter_sr):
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

loss_temp = np.inf
res_prev = None

sy_mat_arr = []
sUy_mat_arr = []

llim_arr = []
ulim_arr = []

# all the exponents w.r.t. alpha and beta in \tilde{y} = \alpha * y and \tilde{y} = \beta * y
sy_const_arr = []
sy_delta_arr = []
sy_delta_tau_arr = []
sy_loss_sr = []

sUy_const_arr = []
sUy_delta_arr = []
sUy_delta_tau_arr = []
sUy_loss_sr = []

# Initialize lists to track y_s, y_e, and loss_temp at each iteration
loss_arr = []
y_s_arr = []
y_e_arr = []

while loss_temp > eps:

    # trim the selected profile for collapsing #######################################
    y_in = y.copy()
    Uy_in = Uy.copy()

    # choose the k range of profiles for collapsing
    iy_s = np.argmin(np.abs(y[st_idx] - y_s))
    iy_e = np.argmin(np.abs(y[st_idx] - y_e))

    print(f"loss_temp={loss_temp}")
    print(
        f"Searching y range: y=\n{np.column_stack((y[st_idx][iy_s], y[st_idx][iy_e]))}"
    )

    print(f"Data points: {iy_e - iy_s}")

    y_in[st_idx] = y_in[st_idx][iy_s : iy_e]  # trim the profile
    Uy_in[st_idx] = Uy_in[st_idx][iy_s : iy_e]  # trim the profile

    ###########################################################################
    var = c1 * var0.flatten() + c2 * (np.random.rand(2 * (len(nstations) - 1)))

    bnds = []

    for i in range(len(nstations)):
        if i != st_idx:
            if y_flag == 0 and y_in[st_idx][0] > 1e-12:
                bnds.append(
                    (
                        y_in[st_idx][-1] / (y_in[i][-1] + 1e-12),
                        y_in[st_idx][0] / (y_in[i][0] + 1e-12),
                    )
                )
            else:
                bnds.append((y_in[st_idx][-1] / (y_in[i][-1] + 1e-12), None))
                # inner, or outer window starting at the wall: no upper bound because
                # y_in[i][0] = 0, so the lower end of the reference window is always covered
            bnds.append((1e-12, None))

    # warm start from the previous range (continuation) and keep the better of the two
    var_list = [var]
    if warm_start and res_prev is not None:
        var_list.append(res_prev.x)
    res = min(
        (
            minimize(loss, v, args=(y_in, Uy_in), bounds=bnds, method="L-BFGS-B")
            for v in var_list
        ),
        key=lambda r: r.fun,
    )
    res_prev = res

    # Store y_s, y_e, and loss_temp at this iteration
    y_s_arr.append(y[st_idx][iy_s])
    y_e_arr.append(y[st_idx][iy_e])

    loss_temp = res.fun
    loss_arr.append(loss_temp)

    res_x = np.reshape(res.x, (len(nstations) - 1, 2))

    llim_arr.append(llim)
    ulim_arr.append(ulim)

    sy_mat_tmp = res_x[:, 0]
    sUy_mat_tmp = res_x[:, 1]

    sy_mat_arr.append(np.insert(sy_mat_tmp, st_idx, 1, axis=0))
    sUy_mat_arr.append(np.insert(sUy_mat_tmp, st_idx, 1, axis=0))

    ya, yb, yc, yd = interpret_scaling_y(sy_mat_arr[-1])
    sy_const_arr.append(ya)
    sy_delta_arr.append(yb)
    sy_delta_tau_arr.append(yc)
    sy_loss_sr.append(yd)

    Uya, Uyb, Uyc, Uyd = interpret_scaling_Uy(sUy_mat_arr[-1])
    sUy_const_arr.append(Uya)
    sUy_delta_arr.append(Uyb)
    sUy_delta_tau_arr.append(Uyc)
    sUy_loss_sr.append(Uyd)

    if y_flag == 1:
        y_e = y_e - y_step
    elif y_flag == 0:
        y_s = y_s + y_step
    else:
        raise ValueError("Invalid y_flag value. Must be 0 or 1.")

    # number of reference-station points in the next window (same indexing as the trim above)
    n_pts = np.argmin(np.abs(y[st_idx] - y_e)) - np.argmin(np.abs(y[st_idx] - y_s))
    if n_pts < n_pts_min:
        print(
            f"WARNING: next window has {n_pts} < n_pts_min = {n_pts_min} points. Stopping optimisation."
        )
        break


# Convert history lists to numpy arrays

sy_mat_arr = np.array(sy_mat_arr)
sUy_mat_arr = np.array(sUy_mat_arr)

llim_arr = np.array(llim_arr).flatten()
ulim_arr = np.array(ulim_arr).flatten()

sy_const_arr = np.array(sy_const_arr).flatten()
sy_delta_arr = np.array(sy_delta_arr).flatten()
sy_delta_tau_arr = np.array(sy_delta_tau_arr).flatten()
sy_loss_sr = np.array(sy_loss_sr).flatten()

sUy_const_arr = np.array(sUy_const_arr).flatten()
sUy_delta_arr = np.array(sUy_delta_arr).flatten()
sUy_delta_tau_arr = np.array(sUy_delta_tau_arr).flatten()
sUy_loss_sr = np.array(sUy_loss_sr).flatten()

loss_arr = np.array(loss_arr).flatten()
y_s_arr = np.array(y_s_arr).flatten()
y_e_arr = np.array(y_e_arr).flatten()

print(f"\nIteration History:")
print(f"Total iterations: {len(loss_arr)}")
print("\nIteration data (y_s, y_e, loss_temp):")
print(np.column_stack((y_s_arr, y_e_arr, loss_arr)))

print("\n" + "=" * 60)

print("Results summary:")

print(f"loss_temp={loss_temp}")
print(f"sy_loss_sr={sy_loss_sr}")
print(f"sUy_loss_sr={sUy_loss_sr}")

print(f"\nScalings for y ({len(nstations)} stations):")
print(sy_mat_arr.T)
print(f"\nScalings for Uy ({len(nstations)} stations):")
print(sUy_mat_arr.T)

print("\nExponents of delta, delta_tau, and loss w.r.t. y:")
print(np.column_stack((sy_delta_arr, sy_delta_tau_arr, sy_loss_sr)))
print("\nExponents of delta, delta_tau, and loss w.r.t. Uy:")
print(np.column_stack((sUy_delta_arr, sUy_delta_tau_arr, sUy_loss_sr)))

print("\n" + "=" * 60)


# %% save data
# save data ######################################################################
# save data ######################################################################
# save data ######################################################################
# save data ######################################################################
# the whole search history is saved, so post-processing can pick the first range with loss <= any eps
# (only eps >= the eps used here are available, as the loop stops once loss <= eps)
# y and Uy have different lengths per station: saved as object arrays (load with allow_pickle=True)

RES_DIR = os.path.join(CHANNEL_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

region = "inner" if y_flag == 1 else "outer"
res_file = os.path.join(RES_DIR, f"ch_{region}_stations{len(nstations)}_ref{case}.npz")

np.savez(
    res_file,
    # data and settings
    nstations=np.array(nstations),
    case=case,
    u_tau=u_tau,
    delta=delta,
    delta_tau=delta_tau,
    Um=Um,
    Re_tau=Re_tau,
    y=y,
    Uy=Uy,
    st_idx=st_idx,
    y_flag=y_flag,
    eps=eps,
    y_step=y_step,
    # search history (one entry per range)
    loss_arr=loss_arr,
    y_s_arr=y_s_arr,
    y_e_arr=y_e_arr,
    llim_arr=llim_arr,
    ulim_arr=ulim_arr,
    sy_mat_arr=sy_mat_arr,
    sUy_mat_arr=sUy_mat_arr,
    sy_const_arr=sy_const_arr,
    sy_delta_arr=sy_delta_arr,
    sy_delta_tau_arr=sy_delta_tau_arr,
    sy_loss_sr=sy_loss_sr,
    sUy_const_arr=sUy_const_arr,
    sUy_delta_arr=sUy_delta_arr,
    sUy_delta_tau_arr=sUy_delta_tau_arr,
    sUy_loss_sr=sUy_loss_sr,
)
print(f"saved: {res_file}")


# %% PySR
# PySR ###########################################################################
# PySR ###########################################################################
# PySR ###########################################################################
# PySR ###########################################################################

# Xsr1 = np.array([delta, delta_tau]).T
# Xdim1 = ["m", "m"]
# Ysr1 = 1 / sy_mat_arr[-1]
# Ydim1 = ["m"]

# model1 = PySRRegressor(
#     model_selection="best",  # prefer simplest good model

#     # Core operators → encourage power laws
#     binary_operators=["*", "/", "^"],
#     unary_operators=["log", "exp"],

#     # Strong dimensional enforcement
#     dimensional_constraint_penalty=1e9,

#     # Make constants expensive → avoid "+ 0.05" junk
#     complexity_of_constants=8,
#     complexity_of_variables=1,

#     # Keep expressions interpretable
#     maxsize=20,
#     maxdepth=10,

#     # Encourage simplicity
#     parsimony=1e-3,

#     # Optional but helpful
#     niterations=1000,
# )
# model1.fit(Xsr1, Ysr1, X_units=Xdim1, y_units=Ydim1)
# # model1.equations_

# # %% 
# # Xsr2 = lib = np.array([u_tau, Uc, Um, delta, delta_tau]).T
# # Xdim2 = ["m/s", "m/s", "m/s", "m", "m"]
# # Xsr2 = lib = np.array([u_tau, Uzs, delta, delta_tau]).T
# # Xdim2 = ["m/s","m/s", "m", "m"]
# Xsr2 = lib = np.array([u_tau, delta, delta_tau, delta/delta_tau]).T
# Xdim2 = ["m/s", "m", "m" , "m/m"]
# Ysr2 = 1 / sUy_mat_arr[-1]
# Ydim2 = ["1/s"]

# model2 = PySRRegressor(
#     model_selection="best",  # prefer simplest good model

#     # Core operators → encourage power laws
#     binary_operators=["*", "/", "^"],
#     # unary_operators=["log", "exp"],

#     # Strong dimensional enforcement
#     dimensional_constraint_penalty=1e9,

#     # Make constants expensive → avoid "+ 0.05" junk
#     complexity_of_constants=4,
#     complexity_of_variables=1,

#     # Keep expressions interpretable
#     maxsize=30,
#     maxdepth=10,

#     # Encourage simplicity
#     parsimony=1e-3,

#     # Optional but helpful
#     niterations=1000,
# )
# model2.fit(Xsr2, Ysr2, X_units=Xdim2, y_units=Ydim2)

# %% Plotting parameters
# Plotting parameters ############################################################
# Plotting parameters ############################################################
# Plotting parameters ############################################################
# Plotting parameters ############################################################

idx_m = np.argmin(loss_arr)

loss_ = loss_arr[idx_m]

sy_mat = sy_mat_arr[idx_m]
sUy_mat = sUy_mat_arr[idx_m]

llim = llim_arr[idx_m]
ulim = ulim_arr[idx_m]


sy_const = sy_const_arr[idx_m]
sy_delta = sy_delta_arr[idx_m]
sy_delta_tau = sy_delta_tau_arr[idx_m]
sy_loss = sy_loss_sr[idx_m]

sUy_const = sUy_const_arr[idx_m]
sUy_delta = sUy_delta_arr[idx_m]
sUy_delta_tau = sUy_delta_tau_arr[idx_m]
sUy_loss = sUy_loss_sr[idx_m]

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


# %% Plotting step 1 collapse and step 2 collapse
# Plotting step 1 collapse and step 2 collapse ###################################
# Plotting step 1 collapse and step 2 collapse ###################################
# Plotting step 1 collapse and step 2 collapse ###################################
# Plotting step 1 collapse and step 2 collapse ###################################

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))

# One perceptually uniform colormap
cmap = plt.cm.copper

colors = cmap(np.linspace(0.15, 0.85, len(nstations)))

#########################################################################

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

# %% Plotting loss vs y_s and y_e
# Plotting loss vs y_s and y_e ###################################################
# Plotting loss vs y_s and y_e ###################################################
# Plotting loss vs y_s and y_e ###################################################
# Plotting loss vs y_s and y_e ###################################################

fig, ax = plt.subplots(1, 1, figsize=(6, 4))


if y_flag == 0:

    # mask = (y_s_arr > 0)

    mask = loss_arr < 100

    ax.plot(y_s_arr[mask], loss_arr[mask], "-k", marker="o", markersize=5, label="loss")

    ax.set_xlabel(r"$y_s$")
    ax.set_ylabel("loss function")

    ax2 = ax.twinx()
    ax2.plot(
        y_s_arr[mask],
        -sy_delta_arr[mask],
        "-",
        color="tab:blue",
        marker="s",
        markersize=5,
        markerfacecolor="none",
        label=r"exponent of $\delta$ w.r.t. $y$",
        alpha=0.7,
    )
    ax2.plot(
        y_s_arr[mask],
        sUy_delta_arr[mask],
        "-",
        color="tab:red",
        marker="s",
        markersize=5,
        markerfacecolor="none",
        label=r"exponent of $\delta$ w.r.t. $dU/dy$",
        alpha=0.7,
    )

    ax2.set_ylabel(r"Exponent of $\delta$")
    # ax2.set_ylim([-0.1, 0.1])

    ax2.axhline(1.0, color="k")

    ax.legend(loc="upper right")
    ax2.legend(loc="upper left")

elif y_flag == 1:
    mask = y_e_arr < 1

    # mask = loss_arr < 100

    ax.plot(y_e_arr[mask], loss_arr[mask], "-k", marker="o", markersize=5, label="loss")

    ax.set_xlabel(r"$y_e$")
    ax.set_ylabel("loss function")

    ax2 = ax.twinx()
    ax2.plot(
        y_e_arr[mask],
        -sy_delta_arr[mask],
        "-",
        color="tab:blue",
        marker="s",
        markersize=5,
        markerfacecolor="none",
        label=r"exponent of $\delta$ w.r.t. $y$",
        alpha=0.7,
    )
    ax2.plot(
        y_e_arr[mask],
        sUy_delta_arr[mask],
        "-",
        color="tab:red",
        marker="s",
        markersize=5,
        markerfacecolor="none",
        label=r"exponent of $\delta$ w.r.t. $dU/dy$",
        alpha=0.7,
    )

    ax2.set_ylabel(r"Exponent of $\delta$")
    # ax2.set_ylim([-0.1, 0.1])

    ax2.axhline(0.0, color="k")

    ax.legend(loc="upper right")
    ax2.legend(loc="upper left")


# %% inner-outer
# inner-outer #########################################################################
# inner-outer #########################################################################
# inner-outer #########################################################################
# inner-outer #########################################################################
if y_flag not in (0, 1):
    raise ValueError("Invalid y_flag value. Must be 0 or 1.")
region = "inner" if y_flag == 1 else "outer"

print("=" * 60)
print(f"Results summary ({region}):")
print(f"loss_opt={loss_}")
print(f"sy_loss={sy_loss}")
print(f"sUy_loss={sUy_loss}")
print(f"\\tilde{{y}} = delta^{sy_delta:0.3f} * delta_tau^{sy_delta_tau:0.3f} *y")
print(
    f"\\tilde{{Uy}} = u_tau^{{-1}} * delta^{sUy_delta:0.3f} * delta_tau^{sUy_delta_tau:0.3f} * Uy"
)
print("=" * 60)

colors = plt.cm.copper(np.linspace(0.15, 0.85, len(nstations)))  # one colour per station

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))

# (a) collapse ########################################################
for i in range(len(nstations)):
    ax[0].plot(y_tran[i] / sy_const, Uy_tran[i] / sUy_const, "-", color=colors[i], label=f"$Re_\\tau={Re_tau[i]:.0f}$")

ax[0].set_xscale("log")
ax[0].set_yscale("log")
sub = "i" if region == "inner" else "o"  # subscript: i = inner, o = outer
ax[0].set_xlabel(rf"$\tilde{{y}}_{sub}$")
ax[0].set_ylabel(rf"$\left(\mathrm{{d}}\widetilde{{\overline{{U}}/\mathrm{{d}}y}}\right)_{sub}$")

if y_flag == 1:  # INNER SETTINGS
    ax[0].set_xlim([3e-3, 1e4])
    ax[0].set_ylim([7e-7, 3e0])
    ax[0].set_yticks([1e-6, 1e-3, 1e0])
    ax[0].axvline(ulim / sy_const, linestyle="-", color="k", linewidth=1.0)
    print(f"inner collapse: vertical line at tilde(y)_i = ulim / sy_const = {ulim / sy_const:.5e}")
else:  # OUTER SETTINGS
    ax[0].set_xlim([1e-5, 3])
    ax[0].set_ylim([1e-4, None])
    ax[0].set_xticks([1e-4, 1e-2, 1e0])
    ax[0].set_yticks([1e-3, 1e0, 1e3])
    ax[0].axvline(llim / sy_const, linestyle="-", color="k", linewidth=1.0)
    print(f"outer collapse: vertical line at tilde(y)_o = llim / sy_const = {llim / sy_const:.5e}")

ax[0].text(-0.2, 1.1, r"$(a)$", transform=ax[0].transAxes, fontsize=16, va="top", ha="left")

ax[0].legend(frameon=False, fontsize=14, ncol=1, loc="lower left", handlelength=3)

# (b) profiles in y/delta and (delta/U_b) dU/dy (U_b: bulk velocity), shifted by 10^-j, with the collapse range highlighted ##
yrange = np.column_stack([llim / sy_interp, ulim / sy_interp])  # collapse range of each station [m]
for i in range(len(nstations)):
    y_itp = np.linspace(yrange[i, 0], yrange[i, 1], 500)  # collapse range of station i
    Uy_itp = np.interp(y_itp, y[i], Uy[i])
    sY, sUY = 1 / delta[i], delta[i] / Um[i]  # y -> y/delta, dU/dy -> (delta/U_b) dU/dy
    ax[1].plot(y[i] * sY, Uy[i] * sUY * (1e-1) ** i, "-", color=colors[i], linewidth=2.5)
    ax[1].plot(y_itp * sY, Uy_itp * sUY * (1e-1) ** i, "-", color=colors[i], linewidth=7, alpha=0.5)

ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel(r"$y/\delta$")
ax[1].set_ylabel(r"$10^{-j}\times\left(\delta/U_b\right)\mathrm{d}\overline{U}/\mathrm{d}y$")
ax[1].set_xlim([3e-5, 2])
ax[1].set_ylim([3e-13, 1e3])
ax[1].set_xticks([1e-4, 1e-2, 1e0])
ax[1].set_yticks([1e-11, 1e-5, 1e1])

ax[1].text(-0.2, 1.1, r"$(b)$", transform=ax[1].transAxes, fontsize=16, va="top", ha="left")

print("collapse range: y =\n", yrange)

for a in ax:
    if y_flag == 0:  # OUTER
        a.minorticks_off()
    a.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
    a.xaxis.set_minor_formatter(NullFormatter())
    a.tick_params(axis="x", which="minor", length=2)
    a.tick_params(axis="x", which="major", length=4)

plt.tight_layout()

plt.savefig(
    os.path.join(FIG_DIR, f"ch_{region}_2.pdf"),
    format="pdf",
    bbox_inches="tight",
    dpi=300,
)

"""
Description:
    - Generates synthetic two-scale self-similar profiles q(s) at times t (synthetic_data.generate,
      q = A / s**p_s * F, with inner and outer scales s_i, s_o); the model parameters, noise and
      null models are set in syn_kwargs.

    - Searches for the inner (s_flag = 1) or outer (s_flag = 0) range of s in which the profiles
      collapse, with a two-step method:
        - Step 1: for every profile i except the reference (st_idx), find the scalings alpha_i, beta_i
          such that (alpha_i * s, beta_i * q) collapse onto the unscaled reference profile over a
          window [s_s, s_e] of the reference. The loss is the mean, over all profile pairs, of the
          mean squared relative difference, evaluated on the points of the reference profile.
          The bounds on alpha_i make every scaled profile cover the whole window.
        - Step 2: interpret the scalings as power laws (least squares, niter_sr random restarts):
              1/alpha = c * s_o^a * s_i^(1 - a)
              1/beta  = c * A * s_o^b * s_i^(-p_s - b)

    - The window starts as the whole reference profile and is narrowed by s_step decades per
      iteration: s_e is lowered (inner, s_flag = 1) or s_s is raised (outer, s_flag = 0).
      Windows wider than a profile can cover are skipped. The search stops once the step-1 loss
      falls below eps (eps = 0 scans the whole range) or the next window has fewer than n_pts_min
      reference points. With warm_start, each window also starts from the previous optimum.

    - The initial guess of step 1 is c1 + c2 * random, to check the effect of the I.C. on the scalings.

    - Outputs: printed search history and scalings, and the whole history saved to
      synthetic_case/results/syn_{inner,outer}_noise..._ref{t}.npz for post-processing.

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
    noise=0.0,
    # noise_range=(1e-2, 1),  # localised noise: only for lo <= s / s_ref <= hi (None = everywhere)
    # noise_scale="i",  # s_ref for noise_range: "i" (s_i), "o" (s_o) or "abs" (1)
    # eps1=0.2,  # null model 1
    # eps2=1.0,  # null model 2
    t_values=[3600, 3000, 2400, 1800, 1300],
    # t_values=[2400, 1800, 1300, 900, 600],
    # t_values=[1300, 900, 600, 400, 300],
)
param = {**DEFAULTS, **syn_kwargs}
p_s = param["p_s"]
noise = param["noise"]
eps1 = param["eps1"]
eps2 = param["eps2"]
nstations = list(param["t_values"])

# the reference station (profile)
case = nstations[-1]
st_idx = nstations.index(case)
print(f"Profile t = {case} is selected as a reference")

# s spans several decades, so the range is stepped in decades (log10 s)
s_step = 0.1  # in decades
n_pts_min = 7  # stop when the next window has fewer than this many points of the reference profile

s_s = None
s_e = None

# 1 (INNER): reduce from the upper end s_e
# 0 (OUTER): reduce from the lower end s_s
s_flag = 1  

# thershold
eps = 0.0 ## to get the entire range of loss values
# eps = 2.0 * noise**2 + 0.001

# number of random starts for the step 2 (interpret_scaling_s/q)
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

data = generate(**syn_kwargs)

t = np.array([d["t"] for d in data], dtype=float)
A = np.array([d["A"] for d in data])
s_o = np.array([d["s_o"] for d in data])
s_i = np.array([d["s_i"] for d in data])

# Profile arrays use object dtype for consistency with the channel code
s = np.empty(len(nstations), dtype=object)
q = np.empty(len(nstations), dtype=object)
for i, d in enumerate(data):
    s[i] = d["s"]
    q[i] = d["q"]

# default ends of the range: the ends of the reference profile
if s_s is None:
    s_s = s[st_idx][0]
if s_e is None:
    s_e = s[st_idx][-1]

# Print parameters ###############################################################
print(f"{'t':>8} {'A':>12} {'s_o':>12} {'s_i':>12} {'s_min':>12} {'s_max':>12}")
for tt, a, so, si, sp in zip(t, A, s_o, s_i, s):
    print(f"{tt:8.1f} {a:12.5e} {so:12.5e} {si:12.5e} {sp[0]:12.5e} {sp[-1]:12.5e}")
print(
    f"initial range on the reference profile (t = {case}): s_s = {s_s:.5e}, s_e = {s_e:.5e}"
)


# %% plot selected data
# plot selected data #############################################################
# plot selected data #############################################################
# plot selected data #############################################################
# plot selected data #############################################################

fig, ax = plt.subplots(1, 3, figsize=(15, 4))

color_map = plt.get_cmap("copper", len(nstations))
colors = [color_map(i / (len(nstations) - 1)) for i in range(len(nstations))]

for i in range(len(nstations)):
    ax[0].loglog(s[i], q[i], label=f"$t={t[i]:g}$", color=colors[i])
    ax[1].loglog(s[i] / s_i[i], q[i] * s_i[i] ** p_s / A[i], color=colors[i])
    ax[2].loglog(s[i] / s_o[i], q[i] * s_o[i] ** p_s / A[i], color=colors[i])

ax[0].set_xlabel(r"$s$")
ax[0].set_ylabel(r"$q$")
ax[1].set_xlabel(r"$\tilde{s}_i$")
ax[1].set_ylabel(r"$\tilde{q}_i$")
ax[2].set_xlabel(r"$\tilde{s}_o$")
ax[2].set_ylabel(r"$\tilde{q}_o$")
ax[0].legend(frameon=False)

for j, label in enumerate([r"$(a)$", r"$(b)$", r"$(c)$"]):
    ax[j].text(
        -0.1, 1.1, label, transform=ax[j].transAxes, fontsize=16, va="top", ha="left"
    )

plt.tight_layout()

# plt.savefig(
#     os.path.join(FIG_DIR, "synthetic_data.pdf"),
#     format="pdf",
#     bbox_inches="tight",
#     dpi=300,
# )


# %% Define loss functions
# Define loss functions ##########################################################
# Define loss functions ##########################################################
# Define loss functions ##########################################################
# Define loss functions ##########################################################


def window_points(s_s_, s_e_):
    """
    Number of points of the reference profile in the window [s_s_, s_e_], with the bounds snapped to the
    nearest point in log s (as in the main loop).

    Inputs:
        s_s_, s_e_: lower and upper bounds of the window (> 0)
    Outputs:
        number of points, is_e - is_s + 1 (int)
    """
    is_s_ = np.argmin(np.abs(np.log(s[st_idx]) - np.log(s_s_)))
    is_e_ = np.argmin(np.abs(np.log(s[st_idx]) - np.log(s_e_)))
    return int(is_e_ - is_s_ + 1)


def next_window(s_s_, s_e_):
    """
    Narrow the window by one step of s_step decades: from the upper end (s_flag = 1, inner)
    or from the lower end (s_flag = 0, outer).
    """
    if s_flag == 1:
        return s_s_, s_e_ / 10**s_step
    if s_flag == 0:
        return s_s_ * 10**s_step, s_e_
    raise ValueError("Invalid s_flag value. Must be 0 or 1.")


def loss(var, xinput, yinput):
    """
    Collapse loss: rescale every profile except the reference (s -> alpha * s, q -> beta * q),
    interpolate onto the reference grid and average the squared relative difference over all profile pairs.
    Also sets the globals llim, ulim (limits of the comparison grid).
    """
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
        return 1e12

    # --- Option A: grid = points of the reference profile ---------------------------
    newgr = xtran[st_idx]
    llim = newgr[0]
    ulim = newgr[-1]
    new_y = np.zeros((len(nstations), len(newgr)))
    for i in range(len(nstations)):
        if i == st_idx:
            new_y[i, :] = ytran[i]
        else:
            f = interp1d(xtran[i], ytran[i], kind="cubic", fill_value="extrapolate")
            new_y[i, :] = f(newgr)

    # --- Option B: uniform grid over the overlap [llim, ulim] or [np.log(llim), np.log(ulim)]) ---------
    # ninterp = min(len(arr) for arr in xtran)
    # ninterp = max(ninterp, 50)
    # llim = max(llim, 1e-12)  # small floor so that llim > 0 (needed for the log grid)
    # newgr = np.linspace(llim, ulim, ninterp)  # linear grid for outer collapse
    # # newgr = np.exp(np.linspace(np.log(llim), np.log(ulim), ninterp))  
    # new_y = np.zeros((len(nstations), ninterp))
    # for i in range(len(nstations)):
    #     f = interp1d(xtran[i], ytran[i], kind="cubic", fill_value="extrapolate")
    #     new_y[i, :] = f(newgr)

    dist_mat = np.zeros((len(nstations), len(nstations)))
    for i in range(len(nstations)):
        for j in range(i + 1, len(nstations)):
            dist_mat[i, j] = np.mean(
                ((new_y[i, :] - new_y[j, :]) * 2 / (new_y[i, :] + new_y[j, :])) ** 2
            )
    dist = np.mean(dist_mat[np.triu_indices(len(nstations), k=1)])

    return dist


# Dimensions: [s] = [s_o] = [s_i] = L,  [q] = Q,  [A] = Q * L**p_s  (q = A / s**p_s * F)


# Interpret scaling of s #########################################################
def interpret_scaling_s(s_s_):
    """
    Fit the s-scalings to a power law in s_o and s_i with the dimensional constraint
    (exponents sum to -1): s_s_ = C * s_o**a_o * s_i**a_i, a_o + a_i = -1. 
    """

    def loss_k(var, scal, lib):
        f = var[0]
        f *= np.power(lib[:, 0], var[1])
        f *= np.power(lib[:, 1], 1 - var[1])

        f = np.reshape(f, (np.size(f), 1))
        dist = np.sum((f - scal) ** 2)

        return dist

    scal = 1 / s_s_
    scal = np.reshape(scal, (np.size(scal), 1))

    lib = np.array([s_o, s_i]).T

    fmin1 = np.inf

    for _ in range(niter_sr):
        var = np.zeros((np.shape(lib)[1] + 1 - 1))
        # +1: constant var[0], add a multiplitative constant to the power law as a bias
        # -1: one relation obtained from the dimensional constraint
        var += 10 * (np.random.rand(len(var)) - 0.5)

        # bnds = [(None, None)] + [(-1, 0)]
        res = minimize(loss_k, var, args=(scal, lib), bounds=None, method="L-BFGS-B")

        var_b = res.x.copy()
        var_b = np.append(var_b, 1 - var_b[1])

        if res.fun < fmin1:
            fmin1 = res.fun
            var_b1 = var_b.copy()

    ss_const = 1.0 / var_b1[0]

    var_b1 = -var_b1

    ss_l_o = var_b1[1]
    ss_l_i = var_b1[2]

    return ss_const, ss_l_o, ss_l_i, fmin1


# Interpret scaling of q #########################################################
def interpret_scaling_q(s_q_):
    """
    Fit the q-scalings to a power law in A, s_o and s_i with the dimensional constraint
    ([A] = Q * L**p_s, so the s_o and s_i exponents sum to p_s):
    s_q_ = C * A**-1 * s_o**b_o * s_i**b_i, b_o + b_i = p_s. 
    """

    def loss_E(var, scal, lib):
        f = var[0]
        f *= np.power(lib[:, 0], 1)
        f *= np.power(lib[:, 1], var[1])
        f *= np.power(lib[:, 2], -p_s - var[1])

        f = np.reshape(f, (np.size(f), 1))
        dist = np.sum((f - scal) ** 2)

        return dist

    scal = 1 / s_q_
    scal = np.reshape(scal, (np.size(scal), 1))

    lib = np.array([A, s_o, s_i]).T

    fmin2 = np.inf

    for _ in range(niter_sr):
        var = np.zeros((np.shape(lib)[1] + 1 - 2))
        # +1: constant var[0], add a multiplitative constant to the power law as a bias
        # -2: two relations obtained from the dimensional constraint
        var += 10 * (np.random.rand(np.size(var)) - 0.5)

        # bnds = [(None, None)] + [(1, 2)]
        res = minimize(loss_E, var, args=(scal, lib), bounds=None, method="L-BFGS-B")

        var_b = res.x.copy()
        var_b = np.append(var_b, -p_s - var_b[1])

        if res.fun < fmin2:
            fmin2 = res.fun
            var_b2 = var_b.copy()

    sq_const = 1.0 / var_b2[0]

    var_b2 = -var_b2

    sq_l_o = var_b2[1]
    sq_l_i = var_b2[2]

    return sq_const, sq_l_o, sq_l_i, fmin2


# %% MAIN MAIN MAIN
# main ###########################################################################
# main ###########################################################################
# main ###########################################################################
# main ###########################################################################

loss_temp = np.inf
res_prev = None

ss_mat_arr = []
sq_mat_arr = []

llim_arr = []
ulim_arr = []

# all the exponents w.r.t. alpha and beta in \tilde{s} = \alpha * s and \tilde{q} = \beta * q
ss_const_arr = []
ss_l_o_arr = []
ss_l_i_arr = []
ss_loss_sr = []

sq_const_arr = []
sq_l_o_arr = []
sq_l_i_arr = []
sq_loss_sr = []

# Initialize lists to track s_s, s_e, and loss_temp at each iteration
loss_arr = []
s_s_arr = []
s_e_arr = []

while loss_temp > eps:

    s_in = s.copy()
    q_in = q.copy()

    # choose the k range of profiles for collapsing (nearest point in log s)
    is_s = np.argmin(np.abs(np.log(s[st_idx]) - np.log(s_s)))
    is_e = np.argmin(np.abs(np.log(s[st_idx]) - np.log(s_e)))

    print(
        f"Searching s range: s=\n{np.column_stack((s[st_idx][is_s], s[st_idx][is_e]))}"
    )

    print(f"Data points: {is_e - is_s + 1}")

    s_in[st_idx] = s_in[st_idx][is_s:is_e+1]  # trim the profile
    q_in[st_idx] = q_in[st_idx][is_s:is_e+1]  # trim the profile

    ###########################################################################
    var = c1 * var0.flatten() + c2 * (np.random.rand(2 * (len(nstations) - 1)))

    bnds = []
    bad = []  # profiles with no admissible alpha (window spans more decades than the profile)

    for i in range(len(nstations)):
        if i != st_idx:
            # scaled profile i must cover the whole reference window:
            # alpha * s_in[i][-1] >= s_in[st_idx][-1]  and  alpha * s_in[i][0] <= s_in[st_idx][0]
            # (in the channel code y_in[i][0] = 0, so the upper bound is not needed there)
            lo = s_in[st_idx][-1] / (s_in[i][-1] + 1e-12)
            hi = s_in[st_idx][0] / (s_in[i][0] + 1e-12)
            bnds.append((lo, hi))
            bnds.append((1e-12, None))
            if lo > hi:
                bad.append(nstations[i])

    # skip this window (no minimize call) and keep narrowing it
    if bad:
        print(
            f"WARNING: the window log10(s_e/s_s) = {np.log10(s[st_idx][is_e] / s[st_idx][is_s]):.3f} "
            f"is wider than the profiles at t = {bad}, so they cannot cover it. Skipping and narrowing the window."
        )
        s_s, s_e = next_window(s_s, s_e)

        if window_points(s_s, s_e) < n_pts_min:
            print(
                f"WARNING: next window has {window_points(s_s, s_e)} < n_pts_min = {n_pts_min} points. Stopping optimisation."
            )
            break
        continue

    # warm start from the previous range (continuation) and keep the better of the two
    var_list = [var]
    if warm_start and res_prev is not None:
        var_list.append(res_prev.x)
    res = min(
        (
            minimize(loss, v, args=(s_in, q_in), bounds=bnds, method="L-BFGS-B")
            for v in var_list
        ),
        key=lambda r: r.fun,
    )
    res_prev = res

    s_s_arr.append(s[st_idx][is_s])
    s_e_arr.append(s[st_idx][is_e])

    loss_temp = res.fun
    loss_arr.append(loss_temp)
    print(f"loss_temp={loss_temp}")

    res_x = np.reshape(res.x, (len(nstations) - 1, 2))

    # re-evaluate at the optimum so llim/ulim correspond to res.x
    loss(res.x, s_in, q_in)
    llim_arr.append(llim)
    ulim_arr.append(ulim)

    ss_mat_tmp = res_x[:, 0]
    sq_mat_tmp = res_x[:, 1]

    ss_mat_arr.append(np.insert(ss_mat_tmp, st_idx, 1, axis=0))
    sq_mat_arr.append(np.insert(sq_mat_tmp, st_idx, 1, axis=0))

    sa, sb, sc, sd = interpret_scaling_s(ss_mat_arr[-1])
    ss_const_arr.append(sa)
    ss_l_o_arr.append(sb)
    ss_l_i_arr.append(sc)
    ss_loss_sr.append(sd)

    qa, qb, qc, qd = interpret_scaling_q(sq_mat_arr[-1])
    sq_const_arr.append(qa)
    sq_l_o_arr.append(qb)
    sq_l_i_arr.append(qc)
    sq_loss_sr.append(qd)

    s_s, s_e = next_window(s_s, s_e)

    if window_points(s_s, s_e) < n_pts_min:
        print(
            f"WARNING: next window has {window_points(s_s, s_e)} < n_pts_min = {n_pts_min} points. Stopping optimisation."
        )
        break


if len(loss_arr) == 0:
    sys.exit(
        "No range was optimised: every window down to n_pts_min points was wider than a profile. "
        "Reduce n_pts_min, change the initial range (s_s, s_e) or choose a narrower reference profile."
    )

ss_mat_arr = np.array(ss_mat_arr)
sq_mat_arr = np.array(sq_mat_arr)

llim_arr = np.array(llim_arr).flatten()
ulim_arr = np.array(ulim_arr).flatten()

ss_const_arr = np.array(ss_const_arr).flatten()
ss_l_o_arr = np.array(ss_l_o_arr).flatten()
ss_l_i_arr = np.array(ss_l_i_arr).flatten()
ss_loss_sr = np.array(ss_loss_sr).flatten()

sq_const_arr = np.array(sq_const_arr).flatten()
sq_l_o_arr = np.array(sq_l_o_arr).flatten()
sq_l_i_arr = np.array(sq_l_i_arr).flatten()
sq_loss_sr = np.array(sq_loss_sr).flatten()

loss_arr = np.array(loss_arr).flatten()
s_s_arr = np.array(s_s_arr).flatten()
s_e_arr = np.array(s_e_arr).flatten()

print(f"\nIteration History:")
print(f"Total iterations: {len(loss_arr)}")
print("\nIteration data (s_s, s_e, loss_temp):")
print(np.column_stack((s_s_arr, s_e_arr, loss_arr)))

print("\n" + "=" * 60)

print("Results summary:")

print(f"loss_temp={loss_temp}")
print(f"ss_loss_sr={ss_loss_sr}")
print(f"sq_loss_sr={sq_loss_sr}")

print(f"\nScalings for s ({len(nstations)} stations):")
print(ss_mat_arr.T)
print(f"\nScalings for q ({len(nstations)} stations):")
print(sq_mat_arr.T)

print("\nExponents of s_o, s_i, and loss w.r.t. s:")
print(np.column_stack((ss_l_o_arr, ss_l_i_arr, ss_loss_sr)))
print("\nExponents of s_o, s_i, and loss w.r.t. q:")
print(np.column_stack((sq_l_o_arr, sq_l_i_arr, sq_loss_sr)))

print("\n" + "=" * 60)


# %% save data
# save data ######################################################################
# save data ######################################################################
# save data ######################################################################
# save data ######################################################################
# the whole search history is saved, so post-processing can pick the first range with loss <= any eps
# (only eps >= the eps used here are available, as the loop stops once loss <= eps)

RES_DIR = os.path.join(SYN_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

region = "inner" if s_flag == 1 else "outer"

res_file =os.path.join(
    RES_DIR,
    f"syn_{region}_noise{noise}"
    + (f"_loc{param['noise_scale']}_{param['noise_range'][0]}_{param['noise_range'][1]}"
       if param["noise_range"] is not None else "")  # localised noise only
    + (f"_eps1_{eps1}" if eps1 != 0 else "")  # null model only
    + (f"_eps2_{eps2}" if eps2 != 0 else "")
    + f"_{max(nstations)}_{min(nstations)}_n{len(nstations)}_ref{case}.npz",
)

np.savez(
    res_file,
    # data and settings
    t=t,
    A=A,
    s_o=s_o,
    s_i=s_i,
    s=np.stack(s),
    q=np.stack(q),
    st_idx=st_idx,
    s_flag=s_flag,
    eps=eps,
    s_step=s_step,
    noise=noise,
    noise_range=np.array(param["noise_range"] if param["noise_range"] is not None else [np.nan, np.nan]),
    noise_scale=param["noise_scale"],
    eps1=eps1,
    eps2=eps2,
    p_s=p_s,
    loss_arr=loss_arr,
    s_s_arr=s_s_arr,
    s_e_arr=s_e_arr,
    llim_arr=llim_arr,
    ulim_arr=ulim_arr,
    ss_mat_arr=ss_mat_arr,
    sq_mat_arr=sq_mat_arr,
    ss_const_arr=ss_const_arr,
    ss_l_o_arr=ss_l_o_arr,
    ss_l_i_arr=ss_l_i_arr,
    ss_loss_sr=ss_loss_sr,
    sq_const_arr=sq_const_arr,
    sq_l_o_arr=sq_l_o_arr,
    sq_l_i_arr=sq_l_i_arr,
    sq_loss_sr=sq_loss_sr,
)
print(f"saved: {res_file}")



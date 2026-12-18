"""
Generic synthetic two-scale self-similar data with a known ground truth.

Model:

    q(s, t) = A(t) / s ** (p_s + eps2 * ln t) * F_i(s / s_i(t)) * F_o(s / s_o(t))
              * (s / s_o)**gamma * (s / s_i)**lam * (1 + s / s_o) ** (eps1 * ln t)

    F_i(x) = x / (1 + x**2)**(1/2)
    F_o(X) = exp(-X)

    s_i(t) = t**p_i,  s_o(t) = t**p_o,  A(t) = t**p_A

Ground truth (gamma = lam = eps1 = eps2 = 0):
    inner (s ~ s_i): xi = s / s_i,  q~ = q * s_i**p_s / A
    outer (s ~ s_o): xi = s / s_o,  q~ = q * s_o**p_s / A
    overlap (s_i << s << s_o): q = A / s**p_s

Null models:
    eps1 != 0 breaks the outer similarity only
    eps2 != 0 breaks both (null models)

Noise and range (keyword arguments of generate, see DEFAULTS):
    noise : q -> q * (1 + noise * zeta), zeta ~ N(0, 1) white noise
    noise_range, noise_scale : zeta applied only for lo <= s / s_ref <= hi, s_ref = s_i, s_o or 1 ("i", "o", "abs")
    s_min, s_max, s_range_unit : ends of the s range, in units of s_i and s_o ("scaled") or of s ("abs")
"""

import numpy as np

DEFAULTS = dict(
    t_values=[160, 80, 40, 20, 10],  # stations, largest first (each script chooses its own reference profile)
    p_s=1.5,
    p_i=-1.0,
    p_o=1.0,
    p_A=0.25,
    gamma=0.0,
    lam=0.0,
    noise=0.0,
    noise_range=None,  # (lo, hi) or None; (0.01, 1) for the case in the paper
    noise_scale="i",  # "i", "o" or "abs"
    eps1=0.0,  # 0 = self-similar
    eps2=0.0,  # 0 = self-similar
    seed=1,
    n_points=400,
    s_min=1e-2,  # in units of s_i ("scaled") or s ("abs")
    s_max=10.0,  # in units of s_o ("scaled") or s ("abs")
    # s_min=1e-5,
    # s_max=1e4,
    s_range_unit="scaled",  # "scaled" or "abs"
)


def q_model(s, t, param):
    """Noise-free model q(s, t).

    s : positions, shape (n,); t : station (scalar); param : dict of model parameters (see DEFAULTS).
    Returns q, shape (n,).
    """
    s_i, s_o, A = t ** param["p_i"], t ** param["p_o"], t ** param["p_A"]
    x, X = s / s_i, s / s_o
    F_i = x / np.sqrt(1.0 + x**2)
    F_o = np.exp(-X)
    G = (1.0 + X) ** (param["eps1"] * np.log(t))  # exponent drift in the outer region only (eps1 = 0: self-similar)
    p = param["p_s"] + param["eps2"] * np.log(t)  # power-law exponent (eps2 = 0: self-similar)
    return A / s**p * F_i * F_o * X ** param["gamma"] * x ** param["lam"] * G


def generate(**kwargs):
    """Generate the synthetic profiles at every station.

    kwargs : model parameters overriding DEFAULTS (incl. t_values).
    Returns a list with one dict per station, in the order of t_values, with keys
        t (scalar), s and q (shape (n_points,)), and the true scales s_i, s_o, A (scalars).
    The noise of station k uses the seed seed + k, so it depends on the position of t in t_values.
    """
    param = {**DEFAULTS, **kwargs}
    stations = []
    for k, t in enumerate(param["t_values"]):
        s_i, s_o, A = t ** param["p_i"], t ** param["p_o"], t ** param["p_A"]
        s_lo, s_hi = {"scaled": (s_i, s_o), "abs": (1.0, 1.0)}[param["s_range_unit"]]
        s = np.logspace(np.log10(param["s_min"] * s_lo), np.log10(param["s_max"] * s_hi), param["n_points"])
        q = q_model(s, t, param)

        if param["noise"] > 0:
            rng = np.random.default_rng(param["seed"] + k)
            zeta = rng.standard_normal(s.size)
            if param["noise_range"] is not None:  # localised noise
                s_ref = {"i": s_i, "o": s_o, "abs": 1.0}[param["noise_scale"]]
                lo, hi = param["noise_range"]
                zeta = np.where((s / s_ref >= lo) & (s / s_ref <= hi), zeta, 0.0)
            q = q * (1.0 + param["noise"] * zeta)

        stations.append({"t": t, "s": s, "q": q, "s_i": s_i, "s_o": s_o, "A": A})
    return stations


# %%
if __name__ == "__main__":
    # quick check: raw, inner-scaled and outer-scaled profiles
    import os
    import matplotlib.pyplot as plt

    FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
    os.makedirs(FIG_DIR, exist_ok=True)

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

    cmap = plt.cm.copper

    data = generate()
    p_s = DEFAULTS["p_s"]  # generate() above uses the defaults
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for i, d in enumerate(data):
        color = cmap(i / (len(data) - 1))
        ax[0].loglog(d["s"], d["q"], "-", color=color, label=rf"$t = {d['t']}$")
        ax[1].loglog(d["s"] / d["s_i"], d["q"] * d["s_i"] ** p_s / d["A"], "-", color=color)
        ax[2].loglog(d["s"] / d["s_o"], d["q"] * d["s_o"] ** p_s / d["A"], "-", color=color)

    ax[0].set_xlabel(r"$s$")
    ax[0].set_ylabel(r"$q$")
    ax[1].set_xlabel(r"$\tilde{s}_i$")
    ax[1].set_ylabel(r"$\tilde{q}_i$")
    ax[2].set_xlabel(r"$\tilde{s}_o$")
    ax[2].set_ylabel(r"$\tilde{q}_o$")

    ax[0].set_yticks([1e-7, 1e-1, 1e5])
    ax[1].set_yticks([1e-11, 1e-5, 1e1])
    ax[2].set_yticks([1e-4, 1e2, 1e8])

    for j, label in enumerate([r"$(a)$", r"$(b)$", r"$(c)$"]):
        ax[j].text(-0.1, 1.15, label, transform=ax[j].transAxes, fontsize=16, va="top", ha="left")
    # ax[1].text(0.9, 0.9, "inner", transform=ax[1].transAxes, fontsize=20, va="top", ha="right")
    # ax[2].text(0.9, 0.9, "outer", transform=ax[2].transAxes, fontsize=20, va="top", ha="right")

    ax[0].legend(frameon=False, fontsize=16)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "synthetic_data_clean.pdf"), format="pdf", bbox_inches="tight", dpi=300)
    plt.show()

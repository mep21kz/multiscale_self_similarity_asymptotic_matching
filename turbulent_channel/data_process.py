"""
Load DNS Channel Flow data from
- http://turbulence.ices.utexas.edu
- https://torroja.dmt.upm.es
- http://newton.dma.uniroma1.it


Paper:
- Lee M, Moser RD. 2015. Direct numerical simulation of turbulent channel flow up to. J. Fluid Mech. 774:395-415
- Lozano-Durán A, Jiménez J. 2014. Effect of the computational domain on direct simulations of turbulent channels up to Re τ = 4200. Physics of Fluids. 26(1):011702
- Bernardini M, Pirozzoli S, Orlandi P. 2014. Velocity statistics in turbulent channel flow up to. J. Fluid Mech. 742:171-91


"""

# %%
### Load the necessary libraries
import os

# Set cwd to the project root (one level above decaying_turbulence)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(PROJECT_ROOT)

import numpy as np
import urllib.request
import io
import ssl


DATA_DIR = os.path.join(PROJECT_ROOT, "turbulent_channel", "dns-data")


def read_data(url, sub_dir):
    # read the local copy in dns-data/<sub_dir>/ if it exists, otherwise download it
    local = os.path.join(DATA_DIR, sub_dir, os.path.basename(url))
    if os.path.exists(local):
        with open(local, "rb") as f:
            return f.read()

    # Create SSL context to bypass certificate verification
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE

    return urllib.request.urlopen(url, context=context).read()


# %%
### define the function
def load_data(case):

    LMcases = ["LM5200", "LM2000", "LM1000", "LM550", "LM180"]

    LJcases = ["LJ4200", "LJ2000", "LJ950", "LJ550", "LJ180"]

    BPOcases = ["BPO4000", "BPO2000", "BPO1000", "BPO550", "BPO180"]

    #######################################################################
    #######################################################################
    #######################################################################
    if case in LMcases:
        idx = LMcases.index(case)

        # parameters
        nu_arr = np.array([8e-6, 2.3e-5, 5e-5, 1e-4, 3.5e-4])
        u_tau_arr = np.array(
            [4.14872e-2, 4.58794e-2, 5.00256e-2, 5.43496e-2, 6.37309e-2]
        )

        delta_arr = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        Um_arr = np.array([1.0, 1.0, 1.0, 1.0, 1.0])

        urls = [
            "https://turbulence.oden.utexas.edu/channel2015/data/LM_Channel_5200_mean_prof.dat",
            "https://turbulence.oden.utexas.edu/channel2015/data/LM_Channel_2000_mean_prof.dat",
            "https://turbulence.oden.utexas.edu/channel2015/data/LM_Channel_1000_mean_prof.dat",
            "https://turbulence.oden.utexas.edu/channel2015/data/LM_Channel_0550_mean_prof.dat",
            "https://turbulence.oden.utexas.edu/channel2015/data/LM_Channel_0180_mean_prof.dat",
        ]

        # select the data for specified case
        nu = nu_arr[idx]
        u_tau = u_tau_arr[idx]

        delta = delta_arr[idx]
        Um = Um_arr[idx]

        data = np.genfromtxt(
            io.BytesIO(read_data(urls[idx], "lee-moser-2015")),
            comments="%",
            delimiter=None,
        )

        # process the selected data
        y = data[:, 0] * delta
        U = data[:, 2] * u_tau  # mean velocity
        Uy = data[:, 3] * u_tau**2 / nu  # Reynolds shear stress

        # extrapolate to obtain the centreline values
        k = 5  # use last k points
        coeffs_U = np.polyfit(y[-k:], U[-k:], deg=2)
        poly_U = np.poly1d(coeffs_U)
        Uc = poly_U(1.0)
        
        coeffs_Uy = np.polyfit(y[-k:], Uy[-k:], deg=2)
        poly_Uy = np.poly1d(coeffs_Uy)
        Uy_c = poly_Uy(1.0)
        
        # Append centreline values to arrays
        y = np.append(y, 1.0)
        U = np.append(U, Uc)
        Uy = np.append(Uy, Uy_c)

        delta_tau = nu / u_tau
        Re_tau = u_tau * delta / nu

        Re_b = Um * delta / nu

    #######################################################################
    #######################################################################
    #######################################################################
    elif case in LJcases:
        idx = LJcases.index(case)

        # parameters
        nu_arr = 1.0 / np.array(
            [0.11250000e06, 0.48500000e05, 0.20580000e05, 0.11180000e05, 0.32500000e04]
        )
        u_tau_arr = np.array(
            [
                0.37145600e-01,
                0.41302030e-01,
                0.45390026e-01,
                0.48904658e-01,
                0.57231059e-01,
            ]
        )

        delta_arr = np.array([1.0, 1.0, 1.0, 1.0, 1.0])

        urls = [
            "https://torroja.dmt.upm.es/channels/data/statistics/Re4200/profiles/Re4200.prof",
            "https://torroja.dmt.upm.es/channels/data/statistics/Re2000/profiles/Re2000.prof",
            "https://torroja.dmt.upm.es/channels/data/statistics/Re950/profiles/Re950.prof",
            "https://torroja.dmt.upm.es/channels/data/statistics/Re550/profiles/Re550.prof",
            "https://torroja.dmt.upm.es/channels/data/statistics/Re180/profiles/Re180.prof",
        ]

        # select the data for specified case
        nu = nu_arr[idx]
        u_tau = u_tau_arr[idx]

        delta = delta_arr[idx]

        data = np.genfromtxt(
            io.BytesIO(read_data(urls[idx], "lozano-duran-jimenez-2014")),
            comments="%",
            delimiter=None,
        )

        # process the selected data

        y = data[:, 0] * delta
        U = data[:, 2] * u_tau  # mean velocity
        Uy = data[:, 6] * u_tau**2 / nu  # -Om_z+ = dU+/dy+ (mean spanwise vorticity)

        Um = np.trapezoid(U, y) / delta  # bulk velocity

        Uc = U[-1]  # centreline velocity

        delta_tau = nu / u_tau
        Re_tau = u_tau * delta / nu

        Re_b = Um * delta / nu

    #######################################################################
    #######################################################################
    #######################################################################
    elif case in BPOcases:
        idx = BPOcases.index(case)

        # parameters
        u_tau_arr = np.array(
            [
                2.842412510536092e-002,
                3.095823173164204e-002,
                3.362762868343683e-002,
                3.654655741901339e-002,
                4.218559750858233e-002,
            ]
        )

        Re_tau_arr = np.array(
            [
                4078.86195261929,
                2021.57253207623,
                998.740571898074,
                549.916049483894,
                183.085493187247,
            ]
        )

        Re_b_arr = np.array(
            [
                191333.333333333,
                87066.6666666667,
                39600.0000000000,
                20062.6666666667,
                5786.66666666667,
            ]
        )

        delta_arr = np.array([1.0, 1.0, 1.0, 1.0, 1.0])

        urls = [
            "http://newton.dma.uniroma1.it/channel/stat/chann4000.dat",
            "http://newton.dma.uniroma1.it/channel/stat/chann2000.dat",
            "http://newton.dma.uniroma1.it/channel/stat/chann1000.dat",
            "http://newton.dma.uniroma1.it/channel/stat/chann550.dat",
            "http://newton.dma.uniroma1.it/channel/stat/chann180.dat",
        ]

        # select the data for specified case
        u_tau = u_tau_arr[idx]

        Re_tau = Re_tau_arr[idx]
        Re_b = Re_b_arr[idx] / 2.0 # base on channel height

        delta = delta_arr[idx]

        if idx == 4:
            sh = 14
        else:
            sh = 19

        data = np.genfromtxt(
            io.BytesIO(read_data(urls[idx], "bernarini-pirozzoli-orlandi-2014")),
            skip_header=sh,
            delimiter=None,
        )

        # process the selected data
        y = data[:, 0]
        U = data[:, 2] * u_tau  # mean velocity
        Uy = np.gradient(U, y, edge_order=2)

        Uc = U[-1]  # centreline velocity

        Um = np.trapezoid(U, y) / 1.0  # bulk velocity

        nu = Um * delta / Re_b

        delta_tau = nu / u_tau 

    #######################################################################
    #######################################################################
    #######################################################################
    else:
        raise ValueError(f"Case {case} not found. Available cases: {LMcases + LJcases}")

    return {
        # scalars
        "nu": nu,
        "u_tau": u_tau,
        "delta": delta,
        "delta_tau": delta_tau,
        "Um": Um,
        "Uc": Uc,
        "Re_tau": Re_tau,
        "Re_b": Re_b,
        # arrays
        "y": y,
        "U": U,
        "Uy": Uy,
    }

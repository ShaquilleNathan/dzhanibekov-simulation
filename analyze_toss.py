import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim import inertia_box, simulate, jacobian
from analysis import load_flight, eigen_coordinates, growth_slope, inertia_ratios

W = 3.4
plt.rcParams.update({"font.family": "serif", "font.size": 8, "legend.fontsize": 7,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.fontset": "stix"})
COL = {"x": "#c0392b", "y": "#2471a3", "z": "#27ae60"}

def read_all(path):
    d = np.genfromtxt(path, delimiter=",", skip_header=1)
    return d[:, 0], d[:, 1:4]

def preview(path, out):
    t, w = read_all(path)
    fig, ax = plt.subplots(figsize=(7, 3))
    for i, k in enumerate("xyz"):
        ax.plot(t, w[:, i], color=COL[k], lw=0.8, label=f"w{k}")
    ax.plot(t, np.linalg.norm(w, axis=1), "k", lw=0.5, label="|w|")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("rad/s")
    ax.grid(alpha=0.3)
    ax.legend(ncol=4)
    ax.minorticks_on()
    f = os.path.join(out, os.path.basename(path).replace(".csv", "_preview.png"))
    fig.savefig(f)
    dt = np.diff(t)
    print(f"saved {f}")
    print(f"real sampling rate: {1 / np.median(dt):.0f} Hz, largest |w| = {np.abs(w).max():.1f} rad/s")
    print("Pick T0 just after the release jump and T1 just before the catch jump.")

def flight(path, t0, t1, phone, out):
    t, w = load_flight(path, t0, t1)
    I = inertia_box(*phone)
    name = os.path.basename(path).replace(".csv", "")
    Omega = float(np.abs(w[:3, 0]).mean())
    print(f"== {name}: {len(t)} samples, flight {t[-1]:.3f} s")
    print(f"I box (1e-4 kg m^2): Ix={I[0]*1e4:.3f} Iy={I[1]*1e4:.3f} Iz={I[2]*1e4:.3f}")

    E = 0.5 * np.sum(I * w**2, axis=1)
    Ln = np.linalg.norm(I * w, axis=1)
    dE = 100 * (1 - E[-5:].mean() / E[:5].mean())
    dL = 100 * (1 - Ln[-5:].mean() / Ln[:5].mean())

    slope, kappa = growth_slope(t, w, I)
    print(f"Omega (start, about x) = {Omega:.2f} rad/s")
    print(f"kappa box = {kappa:.3f}, fitted slope = {slope:.3f}, "
          f"difference = {100 * (slope - kappa) / kappa:+.1f} %")
    try:
        rx, ry = inertia_ratios(t, w)
        Is = np.array([rx, ry, 1.0])
        k_svd = np.sqrt((Is[2] - Is[0]) * (Is[0] - Is[1]) / (Is[1] * Is[2]))
        print(f"SVD ratios: Ix/Iz = {rx:.3f} (box {I[0]/I[2]:.3f}), "
              f"Iy/Iz = {ry:.3f} (box {I[1]/I[2]:.3f}), kappa SVD = {k_svd:.3f}")
    except ValueError as e:
        k_svd = float("nan")
        print("SVD ratios: not available,", e)
    print(f"drop in E = {dE:.1f} %, drop in |L| = {dL:.1f} %")
    print(f"TABLE IV ROW: {name} & {Omega:.1f} & {slope:.3f} & {kappa:.3f} & {k_svd:.3f} & {dE:.1f}")

    w0 = w[:3].mean(0)
    ts, ws, _ = simulate(I, w0, t[-1], 1e-3)
    fig, ax = plt.subplots(figsize=(W, 2.0))
    for i, k in enumerate("xyz"):
        ax.plot(t, w[:, i], ".", ms=2.5, color=COL[k], label=rf"$\omega_{k}$ measured")
        ax.plot(ts, ws[:, i], "-", lw=0.9, color=COL[k])
    ax.set_xlabel("Time since release (s)")
    ax.set_ylabel("rad/s")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(os.path.join(out, f"{name}_omega.png"))
    plt.close(fig)

    tau, zu, _, _ = eigen_coordinates(t, w, I)
    keep = np.abs(zu) > 0.1 * np.abs(zu).max()
    b = np.polyfit(tau[keep], np.log(np.abs(zu[keep])), 1)
    fig, ax = plt.subplots(figsize=(W, 2.0))
    ax.plot(tau[keep], np.log(np.abs(zu[keep])), ".", ms=3, color=COL["x"], label=r"$\ln|z_u|$ measured")
    ax.plot(tau[~keep], np.log(np.abs(zu[~keep])), ".", ms=3, color="#bbbbbb", label="below 10% (not fitted)")
    ax.plot(tau, np.polyval(b, tau), "k-", lw=0.8, label=f"fit, slope {b[0]:.3f}")
    ax.plot(tau, b[1] + kappa * tau, "k--", lw=0.8, label=rf"prediction $\kappa$ = {kappa:.3f}")
    ax.set_xlabel(r"$\tau = \int \omega_2\,dt$ (rad)")
    ax.set_ylabel(r"$\ln|z_u|$")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=6.5)
    fig.savefig(os.path.join(out, f"{name}_growth.png"))
    plt.close(fig)
    print(f"saved {name}_omega.png and {name}_growth.png in {out}")

def table1(phone):
    I = inertia_box(*phone)
    I1, I2, I3 = I[1], I[0], I[2]
    kappa = np.sqrt((I3 - I2) * (I2 - I1) / (I1 * I3))
    print("TABLE I (my phone):")
    print(f"  Ix = {I[0]*1e4:.2f}, Iy = {I[1]*1e4:.2f}, Iz = {I[2]*1e4:.2f} (1e-4 kg m^2), kappa = {kappa:.3f}")
    for k, n in enumerate("xyz"):
        ev = np.linalg.eigvals(jacobian(I, k, 15.0))
        print(f"  eigenvalues at 15 rad/s about {n}: {np.round(ev, 2)}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["preview", "flight", "table1"])
    p.add_argument("csv", nargs="?")
    p.add_argument("t0", nargs="?", type=float)
    p.add_argument("t1", nargs="?", type=float)
    p.add_argument("--phone", nargs=4, type=float, metavar=("MASS", "WIDTH", "HEIGHT", "THICK"))
    p.add_argument("--out", default="results")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.mode == "preview":
        preview(a.csv, a.out)
    elif a.mode == "table1":
        table1(a.phone)
    else:
        flight(a.csv, a.t0, a.t1, a.phone, a.out)

import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from sim import inertia_box, simulate, invariants, qrot
from analysis import eigen_coordinates

OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
W = 3.4 
C = {"x": "#c0392b", "y": "#2471a3", "z": "#27ae60", "k": "#333333"}

PHONE = dict(m=0.202, w=0.0781, h=0.1584, d=0.0075)
I = inertia_box(**PHONE)

def _autocrop(path, pad=20):
    from PIL import Image, ImageChops
    im = Image.open(path).convert("RGB")
    box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
    l, t, r, b = box
    im.crop((max(l - pad, 0), max(t - pad, 0), min(r + pad, im.width), min(b + pad, im.height))).save(path)

def fig_axes():
    w, h, d = PHONE["w"], PHONE["h"], PHONE["d"] * 3
    xs, ys, zs = np.array([-1, 1]) * w / 2, np.array([-1, 1]) * h / 2, np.array([-1, 1]) * d / 2
    V = np.array([[x, y, z] for x in xs for y in ys for z in zs])
    faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    fig = plt.figure(figsize=(W, 2.3))
    ax = fig.add_axes([-0.12, -0.18, 1.3, 1.36], projection="3d")
    cols = ["#d5d8dc"] * 6
    cols[5] = "#5d6d7e"  
    ax.add_collection3d(Poly3DCollection([V[f] for f in faces], facecolors=cols,
                                         edgecolors="#566573", linewidths=0.5, alpha=0.9))
    L = 0.13
    for vec, key, lab in [((1, 0, 0), "x", "$x$, $I_2$\n(intermediate)"),
                          ((0, 1, 0), "y", "$y$, $I_1$\n(smallest)"),
                          ((0, 0, 1), "z", "$z$, $I_3$ (largest)")]:
        v = np.array(vec) * L * (0.75 if key == "x" else 1)
        ax.quiver(0, 0, 0, *v, color=C[key], arrow_length_ratio=0.12, linewidth=1.4)
        ax.text(*(v * 1.1), lab, color=C[key], fontsize=7.5)
    ax.set_xlim(-0.09, 0.09)
    ax.set_ylim(-0.1, 0.1)
    ax.set_zlim(-0.07, 0.11)
    ax.set_box_aspect((1, 1.1, 1))
    ax.view_init(elev=22, azim=-58)
    ax.set_axis_off()
    fig.savefig(f"{OUT}/fig_axes.png", bbox_inches=None)
    plt.close(fig)
    _autocrop(f"{OUT}/fig_axes.png")

def fig_omega():
    Om, eps, T = 15.0, 0.3, 3.0
    cases = [("Spin about $y$ (smallest moment)", [eps, Om, eps]),
             ("Spin about $x$ (intermediate moment)", [Om, eps, eps]),
             ("Spin about $z$ (largest moment)", [eps, eps, Om])]
    fig, axs = plt.subplots(3, 1, figsize=(W, 3.6), sharex=True)
    for ax, (title, w0) in zip(axs, cases):
        t, w, _ = simulate(I, w0, T, 1e-3)
        for i, k in enumerate("xyz"):
            ax.plot(t, w[:, i], color=C[k], label=rf"$\omega_{k}$")
        ax.set_title(title, loc="left", pad=2)
        ax.set_ylabel("rad/s")
        ax.set_ylim(-18, 18)
        ax.grid(alpha=0.25, linewidth=0.4)
    axs[0].legend(ncol=3, loc="lower right", frameon=False)
    axs[-1].set_xlabel("Time (s)")
    fig.tight_layout(h_pad=0.4)
    fig.savefig(f"{OUT}/fig_omega.png")
    plt.close(fig)

def fig_polhode():
    I1, I2, I3 = I[1], I[0], I[2]
    Ib = np.array([I1, I2, I3]) / I3
    fig = plt.figure(figsize=(W, 2.9))
    ax = fig.add_subplot(projection="3d")
    u, v = np.mgrid[0:2 * np.pi:60j, 0:np.pi:30j]
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v),
                      color="#d0d3d4", linewidth=0.3)
    starts = [(0.25, 1), (0.5, 1), (0.8, 1), (0.25, 3), (0.5, 3), (0.8, 3)]
    for a, axis in starts:
        for s in (1, -1):
            L0 = np.zeros(3)
            L0[axis - 1] = s
            L0[1] = a if axis != 2 else L0[1]
            L0 /= np.linalg.norm(L0)
            t, w, _ = simulate(Ib, L0 / Ib, 40.0, 0.005)
            Lb = w * Ib
            ax.plot(*Lb.T, color="#5d6d7e", linewidth=0.7)
    r = np.sqrt((I3 * (I2 - I1)) / (I1 * (I3 - I2)))
    th = np.linspace(0, 2 * np.pi, 400)
    for sgn in (1, -1):
        n = np.array([1.0, 0.0, -sgn / r])
        n /= np.linalg.norm(n)
        e1 = np.array([0.0, 1.0, 0.0])
        e2 = np.cross(n, e1)
        P = np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2)
        ax.plot(*P.T, color=C["x"], linewidth=1.3)
    for vec, lab, col in [((1.35, 0, 0), "$e_1$ ($-y$)", C["y"]), ((0, 1.35, 0), "$e_2$ ($x$)", C["x"]),
                          ((0, 0, 1.35), "$e_3$ ($z$)", C["z"])]:
        ax.quiver(0, 0, 0, *vec, color=col, arrow_length_ratio=0.08, linewidth=0.8)
        ax.text(*(np.array(vec) * 1.08), lab, color=col, fontsize=7)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=35)
    ax.set_axis_off()
    fig.savefig(f"{OUT}/fig_polhode.png")
    plt.close(fig)

def fig_flipangle():
    Om = 15.0
    fig, ax = plt.subplots(figsize=(W, 1.8))
    for eps, ls in [(0.3, "-"), (0.03, "--"), (0.003, ":")]:
        t, w, q = simulate(I, [Om, eps, eps], 4.0, 1e-3)
        _, _, Llab = invariants(I, w, q)
        Lhat = Llab[0] / np.linalg.norm(Llab[0])
        bx = np.array([qrot(qi)[:, 0] for qi in q])
        ang = np.degrees(np.arccos(np.clip(bx @ Lhat, -1, 1)))
        ax.plot(t, ang, ls, color=C["x"], label=rf"$\delta = {eps}$ rad/s")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle between\n$x$ axis and $L$ (deg)")
    ax.set_yticks([0, 90, 180])
    ax.grid(alpha=0.25, linewidth=0.4)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.5)
    fig.savefig(f"{OUT}/fig_flipangle.png")
    plt.close(fig)

def fig_growth():
    t, w, _ = simulate(I, [17, 0.5, 0.3], 0.9, 1e-3)
    rng = np.random.default_rng(3)
    ts, ws = t[::10], w[::10] + rng.normal(0, 0.1, w[::10].shape)
    tau, zp, zm, kap = eigen_coordinates(ts, ws, I)
    tc, zpc, zmc, _ = eigen_coordinates(t, w, I)
    fig, ax = plt.subplots(figsize=(W, 2.0))
    ax.plot(tau, np.log(np.abs(zp)), ".", ms=2.5, color=C["x"], label=r"$\ln|z_u|$ (noisy samples)")
    ax.plot(tau, np.log(np.abs(zm)), ".", ms=2.5, color=C["y"], label=r"$\ln|z_s|$ (noisy samples)")
    ax.plot(tc, np.log(np.abs(zpc[0])) + kap * tc, "-", color=C["k"], linewidth=0.8,
            label=rf"slopes $\pm\kappa = \pm{kap:.3f}$")
    ax.plot(tc, np.log(np.abs(zmc[0])) - kap * tc, "-", color=C["k"], linewidth=0.8)
    ax.set_xlabel(r"$\tau = \int \omega_2\, dt$ (rad)")
    ax.set_ylabel("log of eigen\ncoordinate")
    ax.grid(alpha=0.25, linewidth=0.4)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.savefig(f"{OUT}/fig_growth_sim.png")
    plt.close(fig)

def placeholder(name, text, h=2.0):
    fig, ax = plt.subplots(figsize=(W, h))
    ax.set_facecolor("#f2f3f4")
    ax.text(0.5, 0.5, "PLACEHOLDER\n" + text, ha="center", va="center",
            fontsize=8, color="#7b241c", transform=ax.transAxes, linespacing=1.4)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linestyle("--")
        s.set_color("#922b21")
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)

if __name__ == "__main__":
    fig_axes()
    fig_omega()
    fig_polhode()
    fig_flipangle()
    fig_growth()
    placeholder("ph_setup", "Photo: the phone in mid air above the bed,\n"
                "taken from a slow motion video of one toss.\nShow the toss height and the soft landing area.", 2.2)
    placeholder("ph_exp_omega", "Plot: measured wx, wy, wz of one toss about x\n"
                "(dots) with the simulation from the same\ninitial angular velocity (lines).")
    placeholder("ph_exp_growth", "Plot: ln|z_u| against tau for your best\n"
                "toss, with the fitted line and the predicted\nslope kappa from Table I.")
    print("figures written to", OUT)

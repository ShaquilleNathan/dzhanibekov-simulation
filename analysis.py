import numpy as np

def load_flight(path, t0, t1):
    data = np.genfromtxt(path, delimiter=",", skip_header=1)
    t, w = data[:, 0], data[:, 1:4]
    keep = (t >= t0) & (t <= t1)
    t, w = t[keep], w[keep]
    if np.any(np.diff(t) <= 0):
        raise ValueError("time stamps are not increasing")
    peak = np.abs(w).max()
    if np.sum(np.isclose(np.abs(w), peak, rtol=1e-4)) > 3:
        raise ValueError("gyroscope looks saturated")
    return t - t[0], w

def eigen_coordinates(t, w, I):
    I1, I2, I3 = I[1], I[0], I[2]
    w1, w2, w3 = -w[:, 1], w[:, 0], w[:, 2]
    a = np.sqrt(I3 * (I3 - I2))
    b = np.sqrt(I1 * (I2 - I1))
    kappa = np.sqrt((I3 - I2) * (I2 - I1) / (I1 * I3))
    tau = np.r_[0, np.cumsum((w2[1:] + w2[:-1]) / 2 * np.diff(t))]
    zp = (w1 / a - w3 / b) / 2
    zm = (w1 / a + w3 / b) / 2
    return tau, zp, zm, kappa

def growth_slope(t, w, I, rel_floor=0.1):
    tau, zp, _, kappa = eigen_coordinates(t, w, I)
    keep = np.abs(zp) > rel_floor * np.abs(zp).max()
    slope = np.polyfit(tau[keep], np.log(np.abs(zp[keep])), 1)[0]
    return slope, kappa

def inertia_ratios(t, w):
    P = np.stack([w[:, 1] * w[:, 2], w[:, 2] * w[:, 0], w[:, 0] * w[:, 1]], 1)
    C = np.vstack([np.zeros(3),
                   np.cumsum((P[1:] + P[:-1]) / 2 * np.diff(t)[:, None], 0)])
    C -= C.mean(0)
    D = w - w.mean(0)
    n = len(t)
    A = np.zeros((3 * n, 3))
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        A[i*n:(i+1)*n, i] = D[:, i]
        A[i*n:(i+1)*n, j] = -C[:, i]
        A[i*n:(i+1)*n, k] = C[:, i]
    spread = np.linalg.norm(D) / (np.sqrt(n) * np.linalg.norm(w, axis=1).mean())
    s, v = np.linalg.svd(A, full_matrices=False)[1:]
    if spread < 0.05 or s[-1] > 0.2 * s[-2]:
        raise ValueError("flight does not tumble enough to fix the ratios")
    v = v[-1]
    return v[0] / v[2], v[1] / v[2]

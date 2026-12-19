import numpy as np

def inertia_box(m, w, h, d):
    return np.array([m * (h**2 + d**2) / 12,
                     m * (w**2 + d**2) / 12,
                     m * (h**2 + w**2) / 12])

def euler_rhs(I, w):
    return np.cross(I * w, w) / I

def jacobian(I, axis, Omega):
    e = np.zeros(3)
    e[axis] = 1.0
    Ik = I[axis]
    K = np.array([[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]])
    return Omega * np.diag(1 / I) @ K @ (Ik * np.eye(3) - np.diag(I))

def qmul(p, q):
    pw, pv = p[0], p[1:]
    qw, qv = q[0], q[1:]
    return np.r_[pw * qw - pv @ qv, pw * qv + qw * pv + np.cross(pv, qv)]

def qrot(q):
    w, x, y, z = q
    return np.array([
        [w*w + x*x - y*y - z*z, 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), w*w - x*x + y*y - z*z, 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), w*w - x*x - y*y + z*z]])

def _rhs(I, s):
    w, q = s[:3], s[3:]
    return np.r_[euler_rhs(I, w), 0.5 * qmul(q, np.r_[0.0, w])]

def simulate(I, w0, T, dt, q0=(1.0, 0.0, 0.0, 0.0)):
    n = int(round(T / dt))
    s = np.r_[np.asarray(w0, float), np.asarray(q0, float)]
    out = np.empty((n + 1, 7))
    out[0] = s
    for i in range(n):
        k1 = _rhs(I, s)
        k2 = _rhs(I, s + dt / 2 * k1)
        k3 = _rhs(I, s + dt / 2 * k2)
        k4 = _rhs(I, s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        s[3:] /= np.linalg.norm(s[3:])
        out[i + 1] = s
    return np.arange(n + 1) * dt, out[:, :3], out[:, 3:]

def invariants(I, w, q):
    L = I * w
    E = 0.5 * np.sum(I * w**2, axis=1)
    Llab = np.array([qrot(qi) @ Li for qi, Li in zip(q, L)])
    return E, np.linalg.norm(L, axis=1), Llab

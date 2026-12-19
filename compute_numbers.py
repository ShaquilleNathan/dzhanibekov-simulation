import numpy as np, json
from scipy.special import ellipk
from sim import *
from analysis import *

I = inertia_box(0.202, 0.0781, 0.1584, 0.0075)
print('I', I)
Om = 15.0
out = {'I': I.tolist()}
for k in range(3):
    J = jacobian(I, k, Om)
    Jn = np.array([(euler_rhs(I, Om*np.eye(3)[k]+h) - euler_rhs(I, Om*np.eye(3)[k]-h))/2e-6 for h in np.eye(3)*1e-6]).T
    ev = np.linalg.eigvals(J)
    print('xyz'[k], np.round(ev, 3), np.abs(J-Jn).max())
    out['ev_'+'xyz'[k]] = [complex(e).__repr__() for e in ev]
I1, I2, I3 = I[1], I[0], I[2]
kap = np.sqrt((I3-I2)*(I2-I1)/(I1*I3)); print('kappa', kap, 'lambda', kap*Om, 'efold', 1/(kap*Om))

w0 = [Om, 0.3, 0.3]
t, w, q = simulate(I, w0, 4.0, 1e-3)
sc = np.where(np.diff(np.sign(w[:, 0])) != 0)[0]
print('wx sign changes at', t[sc][:6], 'intervals', np.diff(t[sc])[:4])

L = I*np.array(w0); L2 = L@L; E2 = I@np.array(w0)**2

print('L2', L2, '2EI2', E2*I2)
if L2 > E2*I2:
    D = np.sqrt((I3-I2)*(L2-E2*I1)/(I1*I2*I3)); m = (I2-I1)*(E2*I3-L2)/((I3-I2)*(L2-E2*I1))
else:
    D = np.sqrt((I2-I1)*(E2*I3-L2)/(I1*I2*I3)); m = (I3-I2)*(L2-E2*I1)/((I2-I1)*(E2*I3-L2))
T = 4*ellipk(m)/D; print('period', T, 'half', T/2, 'm', m)

for dt in [0.01, 0.005, 0.001]:
    t2, w2, q2 = simulate(I, w0, 20.0, dt)
    E, Ln, Ll = invariants(I, w2, q2)
    ang = np.degrees(np.arccos(np.clip(Ll@Ll[0]/np.linalg.norm(Ll,axis=1)/np.linalg.norm(Ll[0]), -1, 1)))
    print(dt, abs(E/E[0]-1).max(), abs(Ln/Ln[0]-1).max(), ang.max(), abs(np.linalg.norm(q2,axis=1)-1).max())
    
rng = np.random.default_rng(7)
t3, w3, q3 = simulate(I, [17, 0.5, 0.3], 0.9, 1e-3)
ts, ws = t3[::10], w3[::10] + rng.normal(0, 0.2, w3[::10].shape)
print('clean slope', growth_slope(t3, w3, I), 'noisy slope', growth_slope(ts, ws, I, floor=0.05))
print('ratios noisy', inertia_ratios(ts, ws), 'true', I[0]/I[2], I[1]/I[2])
print('wx range clean', w3[:,0].min(), 'flip times', t3[np.where(np.diff(np.sign(w3[:,0]))!=0)[0]])

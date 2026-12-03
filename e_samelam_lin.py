"""Same-wavelength comparison (linear quantities): omega fixed (nondim 13.66), resonance moved via R0, delta kept 0.0976."""
import numpy as np, json
import scipy.sparse.linalg as spla
from common import *
g = Grid(128); T = g.trace_op(); Tt = np.asarray(T.T.todense(), dtype=complex); E = g.pixel_op(4)
out = []
for lab, R0, nu in (('res_R2', 2e-6, 1e-6), ('above_R4', 4e-6, 2e-6), ('below_R04', 0.4e-6, 0.2e-6)):
    par = physical(nu=nu, R0=R0); w = physical(nu=1e-6)['w0']
    S = {m: -(m * w) ** 2 * (E.T @ spla.splu(g.Lm(m, w, par)).solve(Tt, trans='T')).T for m in (1, 2, 3)}
    Mm = Mmat(None, par, w, [0.4, 0.2], 3, par['zt'], par['xt'])
    K, _ = Kmat(S, Mm, [1, 2, 3]); s = np.linalg.svd(K, compute_uv=False)
    rho2 = [np.linalg.norm(np.linalg.inv(Mm[:, :, m])[1]) for m in (1, 2, 3)]
    out.append(dict(lab=lab, R0=R0, delta=par['delta'], w_over_w0=w / par['w0'], smin_px4=s[-1], smax=s[0], rho2=rho2,
                    absW1=[abs(Mm[0, 1, m]) for m in (1, 2, 3)]))
    print(out[-1])
json.dump(out, open('../results/res_samelam_lin.json', 'w'), indent=1, default=float)

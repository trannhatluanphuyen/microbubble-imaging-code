"""E3: dependence on amplitudes at w = w0: sigma_min(K_N) (pixels 4^2) vs A2/A1 (A1 = 0.4) and vs A1 (A2/A1 = 0.5);
P1 amplification rows; L1 check: q_m(A1,A2) = det M_m / (A1 A2 (A1 - A2) (psi^2)_m) vs chi_m."""
import numpy as np, json
import scipy.sparse.linalg as spla
from common import *

N = 3
g = Grid(128); T = g.trace_op(); Tt = np.asarray(T.T.todense(), dtype=complex)
E = g.pixel_op(4)
out = {}
for key, nu in (('d087', 8.9e-6), ('d0098', 1e-6)):
    par = physical(nu=nu); w = par['w0']
    Y = {m: spla.splu(g.Lm(m, w, par)).solve(Tt, trans='T') for m in range(1, N + 1)}
    S = {m: -(m * w) ** 2 * (E.T @ Y[m]).T for m in Y}
    ph = psi_hat(N); s2 = square_h(ph[None, :])[0]; chi = chi_hat(ph, par, w)
    res = {'alpha': [], 'A1': []}
    def evalc(A1, A2, zt, xt):
        Mm = Mmat(None, par, w, [A1, A2], N, zt, xt)
        K, _ = Kmat(S, Mm, range(1, N + 1))
        s = np.linalg.svd(K, compute_uv=False)
        P = 16
        sn = np.linalg.svd(K[:, P:], compute_uv=False); se = np.linalg.svd(K[:, :P], compute_uv=False)
        q = [(Mm[0, 0, m] * Mm[1, 1, m] - Mm[0, 1, m] * Mm[1, 0, m]) / (A1 * A2 * (A1 - A2) * s2[m]) for m in range(1, N + 1)]
        inv = [np.linalg.inv(Mm[:, :, m]) for m in range(1, N + 1)]
        return dict(smin=s[-1], smax=s[0], smin_n=sn[-1], smin_eta=se[-1],
                    q_over_chi=[complex(q[m - 1] / chi[m]) for m in range(1, N + 1)],
                    amp_n=[np.linalg.norm(iv_[1]) for iv_ in inv], amp_eta=[np.linalg.norm(iv_[0]) for iv_ in inv])
    for al in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.05, 1.1, 1.25]:
        A1 = 0.4
        res['alpha'].append(dict(alpha=al, nl=evalc(A1, al * A1, par['zt'], par['xt']), lin=evalc(A1, al * A1, 0, 0)))
    for A1 in [0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]:
        try:
            res['A1'].append(dict(A1=A1, nl=evalc(A1, 0.5 * A1, par['zt'], par['xt']), lin=evalc(A1, 0.5 * A1, 0, 0)))
        except RuntimeError as e:
            res['A1'].append(dict(A1=A1, error=str(e)))
    out[key] = res
    print(key, 'done', flush=True)
json.dump(out, open('../results/res_E3.json', 'w'), indent=1, default=lambda z: [z.real, z.imag] if isinstance(z, complex) else float(z))

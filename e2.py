"""E2: sweep w/w0 in [0.2, 2]: |chi_m|, |det M_m|, P1 amplification, sigma_min(K_N) on pixel spaces X_J,
with and without (zeta, xi), for delta = 0.87 (nu = 8.9e-6) and delta = 0.098 (nu = 1e-6).
Grid 128^2, one edge, 64 receivers, harmonics m = 1..3, amplitudes A = (0.4, 0.2)."""
import numpy as np, json, time
import scipy.sparse.linalg as spla
from common import *

N = 3
AMPS = [0.4, 0.2]
g = Grid(128)
T = g.trace_op()
Es = {k: g.pixel_op(k) for k in (4, 8, 16)}
Tt = np.asarray(T.T.todense(), dtype=complex)
ratios = np.round(np.linspace(0.2, 2.0, 37), 4)
pars = {'d087': physical(nu=8.9e-6), 'd0098': physical(nu=1e-6)}
w0 = pars['d087']['w0']
out = {'ratios': ratios.tolist(), 'N': N, 'amps': AMPS}
t0 = time.time()
rows = []
for r in ratios:
    w = r * w0
    Y = {}
    for m in range(1, N + 1):
        lu = spla.splu(g.Lm(m, w, pars['d087']))   # L_m does not depend on delta
        Y[m] = lu.solve(Tt, trans='T')
    S = {k: {m: -(m * w) ** 2 * (E.T @ Y[m]).T for m in Y} for k, E in Es.items()}
    rec = dict(ratio=float(r))
    for key, par in pars.items():
        ph = psi_hat(N)
        chi = chi_hat(ph, par, w)
        rec[key + '_chi'] = np.abs(chi[1:]).tolist()
        for lab, (zt, xt) in (('nl', (par['zt'], par['xt'])), ('lin', (0.0, 0.0))):
            Mm = Mmat(None, par, w, AMPS, N, zt, xt)
            det = [Mm[0, 0, m] * Mm[1, 1, m] - Mm[0, 1, m] * Mm[1, 0, m] for m in range(1, N + 1)]
            rec[key + '_' + lab + '_absdet'] = np.abs(det).tolist()
            amp_n = [np.linalg.norm(np.linalg.inv(Mm[:, :, m])[1, :]) for m in range(1, N + 1)]
            amp_e = [np.linalg.norm(np.linalg.inv(Mm[:, :, m])[0, :]) for m in range(1, N + 1)]
            rec[key + '_' + lab + '_amp_n'] = amp_n
            rec[key + '_' + lab + '_amp_eta'] = amp_e
            for k in (4, 8, 16):
                K, _ = Kmat(S[k], Mm, range(1, N + 1))
                s = np.linalg.svd(K, compute_uv=False)
                P = k * k
                sn = np.linalg.svd(K[:, P:], compute_uv=False)
                se = np.linalg.svd(K[:, :P], compute_uv=False)
                rec[key + '_' + lab + '_px%d' % k] = dict(smax=s[0], smin=s[-1], rank1e3=int(np.sum(s > 1e-3 * s[0])),
                                                          smin_n=sn[-1], smin_eta=se[-1],
                                                          rank1e3_n=int(np.sum(sn > 1e-3 * s[0])))
    rows.append(rec)
    print('%.3f done %.1fs' % (r, time.time() - t0), flush=True)
out['rows'] = rows
json.dump(out, open('../results/res_E2.json', 'w'), indent=1, default=float)

"""E5 (SM): role of the harmonic set and of Sigma. (i) sigma_min / effective rank of K for harmonic sets
{1,3} (odd), {1,2,3}, {1,3,5}, {1,..,5}; one edge vs four edges (64 receivers per edge); pixels 4^2, 8^2, 16^2.
(ii) reconstruction as in E4 (delta = 0.098, w = w0, 1% noise) with odd harmonics only and with four edges."""
import numpy as np, json
import scipy.sparse.linalg as spla
from common import *
import e4
out = {'sv': {}, 'rec': []}
g = Grid(128)
for key, nu in (('d0098', 1e-6), ('d087', 8.9e-6)):
    par = physical(nu=nu); w = par['w0']
    Mm = Mmat(None, par, w, [0.4, 0.2], 5, par['zt'], par['xt'])
    for edges in (('bottom',), ('bottom', 'top', 'left', 'right')):
        T = g.trace_op(edges); Tt = np.asarray(T.T.todense(), dtype=complex)
        Y = {m: spla.splu(g.Lm(m, w, par)).solve(Tt, trans='T') for m in range(1, 6)}
        for k in (4, 8, 16):
            E = g.pixel_op(k); S = {m: -(m * w) ** 2 * (E.T @ Y[m]).T for m in Y}
            for hs in ([1, 3], [1, 2, 3], [1, 3, 5], [1, 2, 3, 4, 5]):
                K, _ = Kmat(S, Mm, hs); s = np.linalg.svd(K, compute_uv=False)
                lab = '%s_%dedge_px%d_m%s' % (key, len(edges), k, ''.join(map(str, hs)))
                out['sv'][lab] = dict(smin=s[-1], smax=s[0], rank1e3=int(np.sum(s > 1e-3 * s[0])), rank1e6=int(np.sum(s > 1e-6 * s[0])))
                print(lab, '%.2e %d %d' % (s[-1], out['sv'][lab]['rank1e3'], out['sv'][lab]['rank1e6']), flush=True)
json.dump(out, open('../results/res_E5.json', 'w'), indent=1, default=float)
for edges, hs, tag in ((('bottom',), [1, 3], 'odd13_1edge'), (('bottom', 'top', 'left', 'right'), [1, 2, 3], 'all_4edge')):
    e4.EDGES = edges; e4.HS = hs
    out['rec'].append(e4.run_case(1e-6, 1.0, [0.01], tag='E5_' + tag))
    json.dump(out, open('../results/res_E5.json', 'w'), indent=1, default=float)

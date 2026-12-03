"""Decomposition of the model error eps (relative to ||y||) at w0 and 2w0 (delta = 0.098, narrow vessel, 1 edge, data m = 1..3).
y: 256^2, M = 5. Coarse model: NC in {128, 192}, Mc in {3, 5}; parameter = exact phantom at coarse nodes ('nodal')
or best 16^2-pixel approximation ('pixel'). Tests the hypothesis that the 2w0 error is due to harmonic truncation."""
import numpy as np, json
from common import *
import e4w
e4w.VES_SIG = 0.025
HS = [1, 2, 3]; AMPS = [0.4, 0.2]
par = physical(nu=1e-6)
out = []
for wr in (1.0, 2.0):
    w = wr * par['w0']
    gf = Grid(256); Tf = gf.trace_op()
    et, nn = e4w.phantoms(gf.Xf, gf.Yf)
    y = np.concatenate([(Tf @ p)[:, HS].T.ravel() for p in Forward(gf, par, w, 5, AMPS).solve(et * gf.inD, nn * gf.inD)])
    for NC in (128, 192):
        gc = Grid(NC); Tc = gc.trace_op(); E = gc.pixel_op(16); iD = gc.idxD
        etc, nc = e4w.phantoms(gc.Xf, gc.Yf); etc *= gc.inD; nc *= gc.inD
        Ed = E.toarray()[iD]
        pe = np.linalg.lstsq(Ed, etc[iD], rcond=None)[0]; pn = np.linalg.lstsq(Ed, nc[iD], rcond=None)[0]
        for Mc in (3, 5):
            fc = Forward(gc, par, w, Mc, AMPS)
            d = lambda a, b: np.concatenate([(Tc @ p)[:, HS].T.ravel() for p in fc.solve(a, b)])
            e_nod = np.linalg.norm(d(etc, nc) - y) / np.linalg.norm(y)
            e_pix = np.linalg.norm(d(np.asarray(E @ pe).ravel(), np.asarray(E @ pn).ravel()) - y) / np.linalg.norm(y)
            out.append(dict(w_over_w0=wr, NC=NC, Mc=Mc, eps_nodal=e_nod, eps_pixel=e_pix))
            print(wr, NC, Mc, 'nodal %.4f pixel %.4f' % (e_nod, e_pix), flush=True)
json.dump(out, open('../results/res_eps.json', 'w'), indent=1)

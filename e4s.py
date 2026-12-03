"""E4s: E4 with a corrected stopping rule and several noise seeds.

Same anti-inverse-crime setup as e4.py (data: 256^2, M = N+2, full nonlinear model, analytic phantoms;
inversion: NC^2, M = N, 16^2 pixels per unknown, frozen K at (0,0)).
The iteration is run for a fixed NMAX steps; residual and error histories are stored, and the stopping
rules are applied afterwards (this is equivalent to stopping on-line):
  rule 'old' : ||y_d - F(x_n)|| <= tau * delta_noise                         (discrepancy w.r.t. noise only; overfits the model error)
  rule 'bp'  : ||y_d - F(x_n)|| <= tau * (delta_noise + eps_bp)               eps_bp = ||F_c(best pixel approx) - y||
                                                                              (uses the phantom: simulation-only)
  rule 'gen' : ||y_d - F(x_n)|| <= tau * (delta_noise + eps_gen*||y_d||)      eps_gen = relative grid-pair
               difference ||F_f(q) - F_c(q)||/||F_f(q)|| at a generic parameter q (truth-free)
eps_bp and eps_gen contain discretisation, harmonic truncation (M = N+2 vs N, incl. psi truncation)
and, for eps_bp, the pixel approximation of the phantom.
"""
import numpy as np, json, time, sys
import scipy.sparse.linalg as spla
from common import *
import e4w

import os
TAU, NMAX, Q = 1.5, int(os.environ.get("NMAX", 50)), 0.8
NPX = 16
AMPS = [0.4, 0.2]


def setup(par, w, N, HS, edges, NC, ves_sig):
    e4w.VES_SIG = ves_sig
    gf, gc = Grid(256), Grid(NC)
    ff = Forward(gf, par, w, N + 2, AMPS)
    Tf = gf.trace_op(edges)
    fc = Forward(gc, par, w, N, AMPS)
    Tc = gc.trace_op(edges)
    E = gc.pixel_op(NPX); Ef = gf.pixel_op(NPX)
    P = NPX * NPX
    Tt = np.asarray(Tc.T.todense(), dtype=complex)
    S = {m: -(m * w) ** 2 * (E.T @ spla.splu(gc.Lm(m, w, par)).solve(Tt, trans='T')).T for m in range(1, N + 1)}
    Mm = Mmat(None, par, w, AMPS, N, par['zt'], par['xt'])
    Kr, Kc = Kmat(S, Mm, HS)
    sc = np.array([np.linalg.norm(Kr[:, :P]), np.linalg.norm(Kr[:, P:])])
    Wd = np.concatenate([np.ones(P) / sc[0], np.ones(P) / sc[1]]) * sc.mean()
    Ks = Kr * Wd[None, :]
    U, s, Vt = np.linalg.svd(Ks, full_matrices=False)
    dat = lambda T_, ps: np.concatenate([(T_ @ p)[:, HS].T.ravel() for p in ps])
    def Fc(x):   # x: unscaled pixel parameters
        return dat(Tc, fc.solve(np.asarray(E @ x[:P]).ravel(), np.asarray(E @ x[P:]).ravel()))
    def Ff(x):
        return dat(Tf, ff.solve(np.asarray(Ef @ x[:P]).ravel(), np.asarray(Ef @ x[P:]).ravel()))
    et_f, n_f = e4w.phantoms(gf.Xf, gf.Yf)
    y = dat(Tf, ff.solve(et_f * gf.inD, n_f * gf.inD))
    et_c, n_c = e4w.phantoms(gc.Xf, gc.Yf)
    iD = gc.idxD
    Ed = E.toarray()[iD]
    l2D = lambda f: np.sqrt(np.sum(np.abs(f) ** 2) * gc.h ** 2)
    pe = np.linalg.lstsq(Ed, et_c[iD], rcond=None)[0]; pn = np.linalg.lstsq(Ed, n_c[iD], rcond=None)[0]
    xbest = np.concatenate([pe, pn])
    eps_bp = np.linalg.norm(Fc(xbest) - y)
    # decomposition: coarse model with the exact phantom at the coarse nodes (no pixel error)
    eps_nodal = np.linalg.norm(dat(Tc, fc.solve(et_c * gc.inD, n_c * gc.inD)) - y)
    # truth-free generic parameter: constant eta = 0.025, n = 0.05 on D (pixel-constant, so no pixel error)
    qg = np.concatenate([np.full(P, 0.025 * 0.5 / NPX), np.full(P, 0.05 * 0.5 / NPX)])
    yf_g = Ff(qg); eps_gen = np.linalg.norm(yf_g - Fc(qg)) / np.linalg.norm(yf_g)
    best = dict(eta=l2D(Ed @ pe - et_c[iD]) / l2D(et_c[iD]), n=l2D(Ed @ pn - n_c[iD]) / l2D(n_c[iD]))
    return dict(Fc=Fc, Ks=Ks, s=s, Vt=Vt, Wd=Wd, E=E, iD=iD, l2D=l2D, et_c=et_c, n_c=n_c, P=P, y=y,
                eps_bp=eps_bp, eps_nodal=eps_nodal, eps_gen=eps_gen, best=best)


def iterate(st, yd):
    P, Wd, Vt, s, Ks = st['P'], st['Wd'], st['Vt'], st['s'], st['Ks']
    th = np.zeros(2 * P); th0 = th.copy(); a0 = s[0] ** 2
    res, err = [], []
    realv = lambda z: np.concatenate([z.real, z.imag])
    for it in range(NMAX + 1):
        x = Wd * th
        er = st['E'] @ x[:P]; nr = st['E'] @ x[P:]
        err.append((st['l2D'](er[st['iD']] - st['et_c'][st['iD']]) / st['l2D'](st['et_c'][st['iD']]),
                    st['l2D'](nr[st['iD']] - st['n_c'][st['iD']]) / st['l2D'](st['n_c'][st['iD']])))
        r = yd - st['Fc'](x)
        res.append(np.linalg.norm(r))
        if it == NMAX: break
        al = a0 * Q ** it
        g_ = Ks.T @ realv(r) + al * (th0 - th)
        Vg = Vt @ g_
        th = th + Vt.T @ (Vg / (s ** 2 + al)) + (g_ - Vt.T @ Vg) / al
    return np.array(res), np.array(err)


def stop_index(res, thr):
    idx = np.nonzero(res <= thr)[0]
    return int(idx[0]) if len(idx) else None


def run(tag, nu, wr, N, HS, edges, NC, ves_sig, noise, seeds, R0=2e-6):
    par = physical(nu=nu, R0=R0); w = wr * par['w0']
    t0 = time.time()
    st = setup(par, w, N, HS, edges, NC, ves_sig)
    y = st['y']; ny = np.linalg.norm(y)
    out = dict(tag=tag, nu=nu, R0=R0, delta=par['delta'], w0=par['w0'], w=w, w_over_w0=wr, N=N, HS=HS, edges=list(edges),
               NC=NC, ves_sig=ves_sig, data_norm=ny, eps_bp_rel=st['eps_bp'] / ny, eps_nodal_rel=st['eps_nodal'] / ny,
               eps_gen_rel=st['eps_gen'], best_pixel=st['best'], setup_time=time.time() - t0, runs=[])
    for lev in noise:
        for sd in seeds:
            rng = np.random.default_rng(sd)
            z = rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape)
            dl = lev * ny
            yd = y + dl * z / np.linalg.norm(z)
            res, err = iterate(st, yd)
            rec = dict(noise=lev, seed=sd, res=res.tolist(), err=err.tolist(),
                       oracle_eta=float(err[:, 0].min()), oracle_n=float(err[:, 1].min()),
                       oracle_sum_it=int(np.argmin(err.sum(1))))
            for rule, thr in (('old', TAU * dl), ('bp', TAU * (dl + st['eps_bp'])),
                              ('gen', TAU * (dl + st['eps_gen'] * np.linalg.norm(yd)))):
                k = stop_index(res, thr)
                kk = k if k is not None else NMAX
                rec[rule] = dict(stop=k, err_eta=float(err[kk, 0]), err_n=float(err[kk, 1]))
            out['runs'].append(rec)
            print(tag, lev, sd, {r: (rec[r]['stop'], round(rec[r]['err_eta'], 3), round(rec[r]['err_n'], 3)) for r in ('old', 'bp', 'gen')},
                  'oracle', round(rec['oracle_eta'], 3), round(rec['oracle_n'], 3), flush=True)
    return out


CONFIGS = {
    'orig_1e': dict(nu=1e-6, wr=1.0, N=3, HS=[1, 2, 3], edges=('bottom',), NC=128, ves_sig=0.025),
    'wide_4e': dict(nu=1e-6, wr=1.0, N=5, HS=[1, 2, 3, 4, 5], edges=('bottom', 'top', 'left', 'right'), NC=128, ves_sig=0.025 * 2),
    # same wavelength, resonance moved by R0 (delta kept = 0.0976 via nu ~ R0); omega = 13.66 (nondim) in all three
    'samelam_res_R2': dict(nu=1e-6, wr=1.0, N=3, HS=[1, 2, 3], edges=('bottom',), NC=128, ves_sig=0.05, R0=2e-6),
    'samelam_above_R4': dict(nu=2e-6, wr=2.0, N=3, HS=[1, 2, 3], edges=('bottom',), NC=128, ves_sig=0.05, R0=4e-6),
    'samelam_below_R04': dict(nu=0.2e-6, wr=0.2, N=3, HS=[1, 2, 3], edges=('bottom',), NC=128, ves_sig=0.05, R0=0.4e-6),
}

if __name__ == '__main__':
    name = sys.argv[1]
    noise = [float(v) for v in sys.argv[2].split(',')]
    seeds = list(range(int(sys.argv[3])))
    cfg = dict(CONFIGS[name])
    o = run(name, cfg.pop('nu'), cfg.pop('wr'), noise=noise, seeds=seeds, **cfg)
    json.dump(o, open('../results/res_E4s_%s.json' % name, 'w'), indent=1, default=float)

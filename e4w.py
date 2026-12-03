"""E4: phantom reconstruction by the (reduced) frozen Newton method, K23 (2.9) with P = 0 on X_J (16^2 pixels per unknown).
Data: fine grid 256^2, M = N + 2 harmonics, full nonlinear model, analytic phantoms (not in the pixel space).
Inversion: grid 128^2, M = N harmonics, K frozen at the reference (0, 0).
Stopping: discrepancy principle ||y_delta - F(x_n)|| <= tau * delta_abs, tau = 1.5, max 80 iterations."""
import numpy as np, json, time, sys
import scipy.sparse.linalg as spla
from common import *

N, NPX, TAU, NMAX = 3, 16, 1.5, 80
NC = 128        # inversion grid
Q = 0.8
EDGES = ('bottom',)
HS = [1, 2, 3]   # data harmonics used
AMPS = [0.4, 0.2]
ETA_MAX, N_MAX = 0.05, 0.1
VES_SIG = 0.025   # vessel Gaussian width (E4: 0.025; E4c wide: 0.05)


def window(X, Y, D=(0.25, 0.75), wdt=0.05):
    a, b = D
    s = lambda z: smooth_step((z - a) / wdt) * smooth_step((b - z) / wdt)
    return s(X) * s(Y)


def phantoms(X, Y):
    yc = 0.5 + 0.08 * np.sin(2 * np.pi * (X - 0.25) / 0.5)
    nn = N_MAX * np.exp(-(Y - yc) ** 2 / (2 * VES_SIG ** 2)) * window(X, Y)
    r = np.sqrt((X - 0.58) ** 2 + (Y - 0.42) ** 2)
    eta = ETA_MAX * 0.5 * (1 - np.tanh((r - 0.08) / 0.01)) * window(X, Y)
    return eta, nn


def run_case(nu, wr, noise_levels, seed=0, tag='', eta_on=True):
    par = physical(nu=nu); w = wr * par['w0']
    gf, gc = Grid(256), Grid(NC)
    # ---- data on fine grid
    t0 = time.time()
    ff = Forward(gf, par, w, N + 2, AMPS)
    et_f, n_f = phantoms(gf.Xf, gf.Yf)
    if not eta_on: et_f = 0 * et_f
    et_f *= gf.inD; n_f *= gf.inD
    Tf = gf.trace_op(EDGES)
    pf = ff.solve(et_f, n_f)
    y = np.concatenate([(Tf @ p)[:, HS].T.ravel() for p in pf])        # order: amp, m, receiver
    tdata = time.time() - t0
    # ---- inversion setup on coarse grid
    E = gc.pixel_op(NPX); Tc = gc.trace_op(EDGES)
    fc = Forward(gc, par, w, N, AMPS)
    Tt = np.asarray(Tc.T.todense(), dtype=complex)
    S = {m: -(m * w) ** 2 * (E.T @ spla.splu(gc.Lm(m, w, par)).solve(Tt, trans='T')).T for m in range(1, N + 1)}
    Mm = Mmat(None, par, w, AMPS, N, par['zt'], par['xt'])
    Kr, Kc = Kmat(S, Mm, HS)     # rows ordered amp, m, receiver
    P = NPX * NPX
    sc = np.array([np.linalg.norm(Kr[:, :P]), np.linalg.norm(Kr[:, P:])])
    Wd = np.concatenate([np.ones(P) / sc[0], np.ones(P) / sc[1]]) * sc.mean()
    Ks = Kr * Wd[None, :]
    U, s, Vt = np.linalg.svd(Ks, full_matrices=False)
    def Fc(theta):
        x = Wd * theta
        et = E @ x[:P]; nn = E @ x[P:]
        ps = fc.solve(np.asarray(et).ravel(), np.asarray(nn).ravel())
        return np.concatenate([(Tc @ p)[:, HS].T.ravel() for p in ps])
    realv = lambda z: np.concatenate([z.real, z.imag])
    # truth on coarse nodes, best pixel approximation
    et_c, n_c = phantoms(gc.Xf, gc.Yf)
    if not eta_on: et_c = 0 * et_c
    iD = gc.idxD
    Ed = E.toarray()[iD]
    def l2D(f):
        return np.sqrt(np.sum(np.abs(f) ** 2) * gc.h ** 2)
    proj_e = np.linalg.lstsq(Ed, et_c[iD], rcond=None)[0]; proj_n = np.linalg.lstsq(Ed, n_c[iD], rcond=None)[0]
    best = dict(eta=l2D(Ed @ proj_e - et_c[iD]) / max(l2D(et_c[iD]), 1e-300), n=l2D(Ed @ proj_n - n_c[iD]) / l2D(n_c[iD]))
    # model error: coarse model at best pixel approximation vs exact fine data
    th_best = np.concatenate([proj_e, proj_n]) / Wd
    modelerr = np.linalg.norm(Fc(th_best) - y) / np.linalg.norm(y)
    lin_err = np.linalg.norm(Kc @ np.concatenate([proj_e, proj_n]) - y) / np.linalg.norm(y)
    results = dict(NC=NC, tau=TAU, q=Q, edges=list(EDGES), harmonics=list(HS), tag=tag, nu=nu, delta=par['delta'], w_over_w0=wr, amps=AMPS, N=N, npx=NPX, t_data=tdata,
                   data_norm=np.linalg.norm(y), best_pixel_relerr=best, model_err_rel=modelerr, lin_err_rel=lin_err,
                   fine_fp_its=ff.last_its, runs=[])
    rng = np.random.default_rng(seed)
    for lev in noise_levels:
        z = rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape)
        dlt = lev * np.linalg.norm(y)
        yd = y + dlt * z / np.linalg.norm(z)
        th = np.zeros(2 * P); th0 = th.copy()
        alpha0 = s[0] ** 2; q = Q
        hist = []
        t1 = time.time()
        stop = None
        ehist = []
        for it in range(NMAX):
            xx = Wd * th; ehist.append((l2D((E @ xx[:P])[iD] - et_c[iD]) / max(l2D(et_c[iD]), 1e-300), l2D((E @ xx[P:])[iD] - n_c[iD]) / l2D(n_c[iD])))
            r = yd - Fc(th)
            rn = np.linalg.norm(r)
            hist.append(rn / np.linalg.norm(yd))
            if rn <= TAU * dlt:
                stop = it; break
            al = alpha0 * q ** it
            g_ = Ks.T @ realv(r) + al * (th0 - th)
            Vg = Vt @ g_
            th = th + Vt.T @ (Vg / (s ** 2 + al)) + (g_ - Vt.T @ Vg) / al
        x = Wd * th
        er = E @ x[:P]; nr = E @ x[P:]
        e_eta = l2D(er[iD] - et_c[iD]) / max(l2D(et_c[iD]), 1e-300) if eta_on else l2D(er[iD]) / l2D(phantoms(gc.Xf, gc.Yf)[0][iD])
        e_n = l2D(nr[iD] - n_c[iD]) / l2D(n_c[iD])
        results['runs'].append(dict(noise=lev, stop_it=stop, its=len(hist), final_res_rel=hist[-1], err_eta=e_eta, err_n=e_n,
                                    time=time.time() - t1, hist=hist, err_hist=ehist,
                                    oracle_min_eta=min(e[0] for e in ehist), oracle_min_n=min(e[1] for e in ehist)))
        np.savez('../results/rec_%s_%g.npz' % (tag, lev), eta=er.reshape(gc.n + 1, gc.n + 1), n=nr.reshape(gc.n + 1, gc.n + 1),
                 eta_true=et_c.reshape(gc.n + 1, gc.n + 1), n_true=n_c.reshape(gc.n + 1, gc.n + 1))
        print(tag, lev, 'oracle min eta %.3f n %.3f' % (min(e[0] for e in ehist), min(e[1] for e in ehist)), 'stop', stop, 'err eta %.3f n %.3f' % (e_eta, e_n), 'res %.4f' % hist[-1], 'model err %.4f lin %.4f' % (modelerr, lin_err), flush=True)
    return results


if __name__ == '__main__':
    cases = [('res_d0098', 1e-6, 1.0, True), ('off_d0098', 1e-6, 2.0, True), ('res_d087', 8.9e-6, 1.0, True),
             ('xtalk_res_d0098', 1e-6, 1.0, False)]
    allres = []
    for tag, nu, wr, eon in cases:
        allres.append(run_case(nu, wr, [0.01, 0.05] if eon else [0.01], tag=tag, eta_on=eon))
        json.dump(allres, open('../results/res_E4.json', 'w'), indent=1, default=float)

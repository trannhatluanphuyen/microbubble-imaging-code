"""Regenerate the E4 reconstruction figure with the corrected stopping rule 'bp'.
Reuses the modules in src/ unchanged; only stores the iterate at the bp stopping index (seed 0)."""
import sys, os, json
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE); os.chdir(CODE)
import numpy as np
import e4s

def iterate_store(st, yd):
    P, Wd, Vt, s, Ks = st['P'], st['Wd'], st['Vt'], st['s'], st['Ks']
    th = np.zeros(2 * P); th0 = th.copy(); a0 = s[0] ** 2
    res, err, xs = [], [], []
    realv = lambda z: np.concatenate([z.real, z.imag])
    for it in range(e4s.NMAX + 1):
        x = Wd * th; xs.append(x.copy())
        er = st['E'] @ x[:P]; nr = st['E'] @ x[P:]
        err.append((st['l2D'](er[st['iD']] - st['et_c'][st['iD']]) / st['l2D'](st['et_c'][st['iD']]),
                    st['l2D'](nr[st['iD']] - st['n_c'][st['iD']]) / st['l2D'](st['n_c'][st['iD']])))
        r = yd - st['Fc'](x); res.append(np.linalg.norm(r))
        if it == e4s.NMAX: break
        al = a0 * e4s.Q ** it
        g_ = Ks.T @ realv(r) + al * (th0 - th)
        Vg = Vt @ g_
        th = th + Vt.T @ (Vg / (s ** 2 + al)) + (g_ - Vt.T @ Vg) / al
    return np.array(res), np.array(err), xs

out = {}
for name in ('orig_1e', 'wide_4e'):
    cfg = dict(e4s.CONFIGS[name]); nu = cfg.pop('nu'); wr = cfg.pop('wr'); R0 = cfg.pop('R0', 2e-6)
    if name == 'wide_4e': e4s.NMAX = 40
    else: e4s.NMAX = 50
    par = e4s.physical(nu=nu, R0=R0); w = wr * par['w0']
    st = e4s.setup(par, w, cfg['N'], cfg['HS'], cfg['edges'], cfg['NC'], cfg['ves_sig'])
    y = st['y']; ny = np.linalg.norm(y)
    rng = np.random.default_rng(0)
    z = rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape)
    dl = 0.01 * ny; yd = y + dl * z / np.linalg.norm(z)
    res, err, xs = iterate_store(st, yd)
    thr = e4s.TAU * (dl + st['eps_bp'])
    k = int(np.nonzero(res <= thr)[0][0])
    x = xs[k]; P = st['P']
    gc = e4s.Grid(cfg['NC'])
    eta_rec = np.asarray(st['E'] @ x[:P]).ravel(); n_rec = np.asarray(st['E'] @ x[P:]).ravel()
    np.savez('../results/rec_bp_%s.npz' % name, eta_rec=eta_rec, n_rec=n_rec,
             eta_true=st['et_c'] * gc.inD, n_true=st['n_c'] * gc.inD, NC=cfg['NC'])
    out[name] = dict(stop=k, err_eta=float(err[k, 0]), err_n=float(err[k, 1]), eps_bp=float(st['eps_bp'] / ny))
    print(name, out[name], flush=True)
json.dump(out, open('../results/rec_bp_summary.json', 'w'), indent=1)

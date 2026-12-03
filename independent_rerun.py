"""Independent re-implementation (no import from src/) of the key numbers: sigma_min(K_3) in E2, rho_2, model error and one E4 run.

Conventions (same nondimensionalisation as src/common.py, rewritten from scratch):
  domain (0,1)^2, D=[0.25,0.75]^2, Sigma = edge y=0, 64 receivers at x=(2j+1)/128 (linear interpolation),
  data norm l2/sqrt(64); pixels = L2-normalised indicators; K stacked as [Re;Im];
  psi = (e^{2cos wt}-I0(2))/(e^2-I0(2)); phi = s(x)s(y), s=1 on [0.25,0.75], 0 outside [0.1,0.9].
  Nondimensionalisation: x=L xt, t=(L/c)tt, p=p_ref pt, v=v0 vt, L=2mm, p_ref=1e4 Pa.
  Equations (c=1): p_tt - Lap p - bt Lap p_t = eta (p^2)_tt + n v_tt + h,
                   v'' + delta w0 v' + w0^2 v = zt v^2 + xt(2vv''+v'^2) - mut p,
  Robin dn p + gt p + bet p_t = 0, bt=b/(cL), gt=gamma L, bet=beta c (beta=1/c, gamma=1 as in Nikolic-Rauscher, J. Sci. Comput. 2026).
Run: python3 independent_rerun.py [all|e2|e4]
"""
import sys, time, json
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import iv

RHO0, C, R0, KAP, B = 1000.0, 1500.0, 2e-6, 1.4, 1e-3


def nondim(nu, P0=1e5, L=2e-3, pref=1e4):
    w0 = np.sqrt(3 * KAP * P0 / (RHO0 * R0**2))
    d = 4 * nu / (w0 * R0**2)
    W0 = w0 * L / C
    return dict(delta=d, W0=W0, bt=B / (C * L), gt=1.0 * L, bet=1.0,
                zt=(KAP + 1) * W0**2 / 2, xt=1 / 6, mut=W0**2 * pref / (KAP * P0))


# ---------------- time harmonics (two-sided, store m=-K..K via full FFT) ----------------
def psi_coeffs(K, kap=2.0):
    s = np.exp(kap) - iv(0, kap)
    c = np.array([iv(abs(m), kap) / s if m != 0 else 0.0 for m in range(-K, K + 1)], complex)
    return c  # index m+K


def conv_trunc(a, b, K):
    """(ab)^_m for |m|<=K, inputs indexed -K..K (truncated product)."""
    full = np.convolve(a, b)  # index m+2K
    return full[K:3 * K + 1]


def ode_hb(fhat, prm, w, K, zt, xt, tol=1e-13, maxit=5000):
    """periodic sol. of v''+d W0 v'+W0^2 v = zt v^2 + xt(2vv''+v'^2) + f, harmonics -K..K, truncated
    (Galerkin) products; fhat shape (..., 2K+1). Damped fixed point."""
    m = np.arange(-K, K + 1)
    iw = 1j * m * w
    Dm = prm['W0']**2 + iw**2 + prm['delta'] * prm['W0'] * iw
    v = fhat / Dm
    if zt == 0 and xt == 0:
        return v
    nt = 8 * K + 8
    def tt(u):  # to time samples
        X = np.zeros(u.shape[:-1] + (nt,), complex)
        X[..., :K + 1] = u[..., K:]
        X[..., nt - K:] = u[..., :K]
        return np.fft.ifft(X, axis=-1) * nt
    def hh(u):
        X = np.fft.fft(u, axis=-1) / nt
        return np.concatenate([X[..., nt - K:], X[..., :K + 1]], axis=-1)
    for rl in (1.0, 0.5, 0.25, 0.1):
        v = fhat / Dm
        ok = False
        for it in range(maxit):
            a, at, att = tt(v), tt(iw * v), tt(iw**2 * v)
            N = hh(zt * a * a + xt * (2 * a * att + at * at))
            vn = (N + fhat) / Dm
            err = np.max(np.abs(vn - v)) / max(np.max(np.abs(vn)), 1e-300)
            v = (1 - rl) * v + rl * vn
            if not np.isfinite(err) or np.max(np.abs(v)) > 1e3:
                break
            if err < tol:
                ok = True
                break
        if ok:
            return v
    raise RuntimeError('HB failed')


# ---------------- space ----------------
def sstep(t):
    t = np.clip(t, 0, 1)
    f = lambda s: np.where(s > 0, np.exp(-1 / np.maximum(s, 1e-300)), 0.0)
    return f(t) / (f(t) + f(1 - t))


class Mesh:
    def __init__(self, n):
        self.n = n; self.h = 1.0 / n
        x = np.linspace(0, 1, n + 1)
        X, Y = np.meshgrid(x, x)          # row = y index, col = x index; flat k = ix + (n+1) iy
        self.X, self.Y = X.ravel(), Y.ravel()
        self.NN = (n + 1)**2
        e = 1e-12
        self.inD = (self.X > 0.25 - e) & (self.X < 0.75 + e) & (self.Y > 0.25 - e) & (self.Y < 0.75 + e)
        sx = lambda z: sstep((z - 0.1) / 0.15) * sstep((0.9 - z) / 0.15)
        self.phi = sx(self.X) * sx(self.Y)

    def lap(self, sig):
        n, h = self.n, self.h
        # 1D second difference with ghost-point Robin  -u'(0)+sig u=0, u'(1)+sig u=0
        A = sp.lil_matrix((n + 1, n + 1), dtype=complex)
        for i in range(n + 1):
            A[i, i] = -2.0
            if i > 0: A[i, i - 1] = 1.0
            if i < n: A[i, i + 1] = 1.0
        A[0, 1] = 2.0; A[n, n - 1] = 2.0
        A[0, 0] -= 2 * h * sig; A[n, n] -= 2 * h * sig
        A = A.tocsr() / h**2
        I = sp.identity(n + 1, format='csr')
        return sp.kron(I, A) + sp.kron(A, I)   # x-derivative acts on fast index

    def Lm(self, m, w, prm):
        sig = prm['gt'] + 1j * m * w * prm['bet']
        return (-(m * w)**2 * sp.identity(self.NN) - (1 + 1j * m * w * prm['bt']) * self.lap(sig)).tocsc()

    def trace(self, edges=('b',), nrec=64):
        n = self.n
        s = (2 * np.arange(nrec) + 1) / (2 * nrec)
        R = []
        for ed in edges:
            for sj in s:
                row = np.zeros(self.NN)
                pos = sj * n; i0 = min(int(pos), n - 1); th = pos - i0
                for ii, wt in ((i0, 1 - th), (i0 + 1, th)):
                    k = {'b': ii, 't': ii + (n + 1) * n, 'l': (n + 1) * ii, 'r': n + (n + 1) * ii}[ed]
                    row[k] += wt
                R.append(row)
        return sp.csr_matrix(np.array(R)) / np.sqrt(nrec)

    def pixels(self, npx):
        wd = 0.5 / npx
        idx = np.nonzero(self.inD)[0]
        ix = np.clip(((self.X[idx] - 0.25) / wd).astype(int), 0, npx - 1)
        iy = np.clip(((self.Y[idx] - 0.25) / wd).astype(int), 0, npx - 1)
        return sp.csr_matrix((np.full(len(idx), 1 / wd), (idx, ix + npx * iy)), shape=(self.NN, npx * npx))


def Mmatrix(prm, w, amps, K, nonlin=True, kap=2.0):
    """rows i: [A_i^2 s_m, W_m(A_i)], m=0..K (one-sided view)."""
    ps = psi_coeffs(K, kap)
    s2 = conv_trunc(ps, ps, K)
    zt, xt = (prm['zt'], prm['xt']) if nonlin else (0.0, 0.0)
    out = []
    for A in amps:
        Wv = ode_hb(-prm['mut'] * A * ps, prm, w, K, zt, xt)
        out.append(np.stack([A**2 * s2[K:], Wv[K:]]))
    return np.array(out)  # (namp, 2, K+1)


def build_K(mesh, prm, w, Mm, harm, npx, edges=('b',)):
    T = mesh.trace(edges); E = mesh.pixels(npx).toarray()
    blocks = []
    S = {}
    for m in harm:
        lu = spla.splu(mesh.Lm(m, w, prm))
        S[m] = T @ lu.solve((-(m * w)**2 * E).astype(complex))
    for i in range(Mm.shape[0]):
        for m in harm:
            blocks.append(np.hstack([Mm[i, 0, m] * S[m], Mm[i, 1, m] * S[m]]))
    Kc = np.vstack(blocks)
    return np.vstack([Kc.real, Kc.imag]), Kc


# ---------------- nonlinear forward (fixed point, as NR25 Thm 2.3) ----------------
class Fwd:
    def __init__(self, mesh, prm, w, K, amps, kap=2.0):
        self.m, self.prm, self.w, self.K, self.amps = mesh, prm, w, K, amps
        self.ps = psi_coeffs(K, kap)
        self.lu = {m: spla.splu(mesh.Lm(m, w, prm)) for m in range(1, K + 1)}
        self.L = {m: mesh.Lm(m, w, prm) for m in range(1, K + 1)}
        self.iD = np.nonzero(mesh.inD)[0]

    def solve(self, eta, n, tol=1e-11):
        out = []
        K = self.K; mm = np.arange(-K, K + 1); w = self.w
        for A in self.amps:
            p0 = A * self.m.phi[:, None] * self.ps[None, :]           # (NN, 2K+1)
            h = np.zeros_like(p0)
            for m in range(1, K + 1):
                h[:, K + m] = self.L[m] @ p0[:, K + m]
            p = p0.copy()
            for it in range(200):
                pD = p[self.iD]
                v = ode_hb(-self.prm['mut'] * pD, self.prm, w, K, self.prm['zt'], self.prm['xt'])
                sq = np.array([conv_trunc(r, r, K) for r in pD])
                src = -(mm * w)**2 * (eta[self.iD, None] * sq + n[self.iD, None] * v)
                pn = np.zeros_like(p)
                for m in range(1, K + 1):
                    rhs = h[:, K + m].copy(); rhs[self.iD] += src[:, K + m]
                    pn[:, K + m] = self.lu[m].solve(rhs)
                    pn[:, K - m] = np.conj(pn[:, K + m])
                err = np.linalg.norm(pn - p) / np.linalg.norm(pn)
                p = pn
                if err < tol:
                    break
            out.append(p)
        return out


def phantoms(X, Y):
    win = lambda z: sstep((z - 0.25) / 0.05) * sstep((0.75 - z) / 0.05)
    W = win(X) * win(Y)
    yc = 0.5 + 0.08 * np.sin(2 * np.pi * (X - 0.25) / 0.5)
    n = 0.1 * np.exp(-(Y - yc)**2 / (2 * 0.025**2)) * W
    r = np.hypot(X - 0.58, Y - 0.42)
    eta = 0.05 * 0.5 * (1 - np.tanh((r - 0.08) / 0.01)) * W
    return eta, n


# ================= E2 / P1 =================
def run_e2():
    res = {}
    mesh = Mesh(128)
    amps = [0.4, 0.2]
    for key, nu in (('d087', 8.9e-6), ('d0098', 1e-6)):
        prm = nondim(nu); w = prm['W0']
        for lab, nl in (('nl', True), ('lin', False)):
            for Kh in (3, 12):
                Mm = Mmatrix(prm, w, amps, Kh, nl)
                M1 = Mm[:, :, 1]
                rho2 = np.linalg.norm(np.linalg.inv(M1)[1]); rho1 = np.linalg.norm(np.linalg.inv(M1)[0])
                Kr, _ = build_K(mesh, prm, w, Mm, [1, 2, 3], 4)
                sv = np.linalg.svd(Kr, compute_uv=False)
                res[f'{key}_{lab}_K{Kh}'] = dict(delta=prm['delta'], rho2=rho2, rho1=rho1, smin=sv[-1], smax=sv[0])
                print(f'{key} {lab} HB-harm={Kh}: delta={prm["delta"]:.5f} rho2(m=1)={rho2:.2f} rho1={rho1:.1f}'
                      f' smin(K3,px4)={sv[-1]:.4e} smax={sv[0]:.3e}', flush=True)
        # P1 formula check (linear): rho2 = sqrt(A1^4+A2^4)/(A1A2|A1-A2||chi_1|)
        ps = psi_coeffs(3); W0 = prm['W0']
        chi1 = -prm['mut'] * ps[3 + 1] / (W0**2 - w**2 + 1j * w * prm['delta'] * W0)
        A1, A2 = amps
        print(f'   P1 closed form rho2 = {np.sqrt(A1**4 + A2**4) / (A1 * A2 * abs(A1 - A2) * abs(chi1)):.2f}')
    # discretisation sensitivity: 192^2 grid, nonlinear, K=3
    mesh2 = Mesh(192)
    for key, nu in (('d087', 8.9e-6), ('d0098', 1e-6)):
        prm = nondim(nu); w = prm['W0']
        Mm = Mmatrix(prm, w, amps, 3, True)
        sv = np.linalg.svd(build_K(mesh2, prm, w, Mm, [1, 2, 3], 4)[0], compute_uv=False)
        res[f'{key}_nl_grid192'] = dict(smin=sv[-1])
        print(f'{key} nl grid 192^2: smin={sv[-1]:.4e}')
    # amplitude scaling (P1 iii), linear, delta=0.87
    prm = nondim(8.9e-6); w = prm['W0']
    for A1 in (0.5, 0.025):
        Mm = Mmatrix(prm, w, [A1, A1 / 2], 3, False)
        Mi = np.linalg.inv(Mm[:, :, 1])
        print(f'   A1={A1}: rho2={np.linalg.norm(Mi[1]):.1f}, rho1={np.linalg.norm(Mi[0]):.1f}')
    return res


# ================= E4 model error and one reconstruction =================
def run_e4(nu=1e-6, wr=1.0, noise=0.01, seed=1, recon=True, edges=('b',), harm=(1, 2, 3), Kc_=3, Kf=5):
    prm = nondim(nu); w = wr * prm['W0']; amps = [0.4, 0.2]
    mf, mc = Mesh(256), Mesh(128)
    t0 = time.time()
    ef, nf = phantoms(mf.X, mf.Y); ef *= mf.inD; nf *= mf.inD
    Tf = mf.trace(edges)
    pf = Fwd(mf, prm, w, Kf, amps).solve(ef, nf)
    y = np.concatenate([(Tf @ p)[:, [Kf + m for m in harm]].T.ravel() for p in pf])
    print(f'data fine: {time.time()-t0:.1f}s, |y|={np.linalg.norm(y):.4e}', flush=True)
    E = mc.pixels(16); Ed = E.toarray()
    iD = np.nonzero(mc.inD)[0]
    ec, nc = phantoms(mc.X, mc.Y)
    # best pixel approx (L2 projection with nodal quadrature)
    pe = np.linalg.lstsq(Ed[iD], ec[iD], rcond=None)[0]; pn = np.linalg.lstsq(Ed[iD], nc[iD], rcond=None)[0]
    l2 = lambda f: np.sqrt(np.sum(np.abs(f)**2)) * mc.h
    best = (l2(Ed[iD] @ pe - ec[iD]) / l2(ec[iD]), l2(Ed[iD] @ pn - nc[iD]) / l2(nc[iD]))
    fc = Fwd(mc, prm, w, Kc_, amps); Tc = mc.trace(edges)
    def F(x):
        P = 256
        ps = fc.solve(E @ x[:P], E @ x[P:])
        return np.concatenate([(Tc @ p)[:, [Kc_ + m for m in harm]].T.ravel() for p in ps])
    x_best = np.concatenate([pe, pn])
    merr = np.linalg.norm(F(x_best) - y) / np.linalg.norm(y)
    print(f'nu={nu} w/w0={wr}: best-pixel err eta={best[0]:.3f} n={best[1]:.3f}; model err={merr:.4f}', flush=True)
    out = dict(nu=nu, wr=wr, ynorm=np.linalg.norm(y), best=best, model_err=merr)
    if not recon:
        return out
    # reduced frozen Newton K23 (2.9), P=0, alpha_n = smax^2 q^n, column-block scaling, discrepancy tau=1.5
    Mm = Mmatrix(prm, w, amps, Kc_, True)
    Kr, Kcx = build_K(mc, prm, w, Mm, list(harm), 16, edges)
    P = 256
    sc = np.array([np.linalg.norm(Kr[:, :P]), np.linalg.norm(Kr[:, P:])])
    Wd = np.concatenate([np.full(P, 1 / sc[0]), np.full(P, 1 / sc[1])]) * sc.mean()
    Ks = Kr * Wd
    U, s, Vt = np.linalg.svd(Ks, full_matrices=False)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape)
    dl = noise * np.linalg.norm(y); yd = y + dl * z / np.linalg.norm(z)
    th = np.zeros(2 * P)
    for it in range(80):
        r = yd - F(Wd * th)
        if np.linalg.norm(r) <= 1.5 * dl:
            break
        al = s[0]**2 * 0.8**it
        g = Ks.T @ np.concatenate([r.real, r.imag]) - al * th
        Vg = Vt @ g
        th = th + Vt.T @ (Vg / (s**2 + al)) + (g - Vt.T @ Vg) / al
    x = Wd * th
    er = E @ x[:P]; nr = E @ x[P:]
    e_eta = l2(er[iD] - ec[iD]) / l2(ec[iD]); e_n = l2(nr[iD] - nc[iD]) / l2(nc[iD])
    print(f'   recon noise={noise}: stop it={it}, err eta={e_eta:.3f}, err n={e_n:.3f}', flush=True)
    out.update(stop=it, err_eta=e_eta, err_n=e_n)
    return out


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    allr = {}
    if what in ('all', 'e2'):
        allr['e2'] = run_e2()
    if what in ('all', 'e4'):
        allr['e4_d0098'] = run_e4(1e-6, 1.0, recon=True)
        allr['e4_d087'] = run_e4(8.9e-6, 1.0, recon=True)
    if what == 'e4x':
        allr['e4_d0098_4edge'] = run_e4(1e-6, 1.0, recon=True, edges=('b', 't', 'l', 'r'))
    json.dump(allr, open(f'../results/independent_rerun_{what}.json', 'w'), indent=1, default=lambda o: float(np.real(o)) if np.isscalar(o) else list(o))

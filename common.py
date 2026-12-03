"""Common tools for the experiments E1-E5 (finite differences, multiharmonic solver, bubble ODE).

Nondimensional time-periodic Westervelt--bubble model (NR25 (1)/(3)), multiharmonic form.
Scaling (NR25 Sec. 2.3): x = L xt, t = (L/c) tt, p = p_ref pt, v = v0 vt (v0 = equilibrium bubble volume).
Nondimensional system (c = 1):
  p_tt - Lap p - bt Lap p_t = eta (p^2)_tt + n v_tt + h,          n := rho0 c^2 v0 n0 / p_ref
  v_tt + delta w0 v_t + w0^2 v = zt v^2 + xt (2 v v_tt + v_t^2) - mut p
  boundary: dn p + gt p + bet p_t = 0
Real fields u(t) = sum_{|m|<=M} u_m e^{i m w t}, u_{-m} = conj(u_m); arrays store m = 0..M.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import iv

# ---------------------------------------------------------------- physics
RHO0, C, R0, KAPPA = 1000.0, 1500.0, 2e-6, 1.4         # NR25 Table 1
B_DIFF = 1e-3                                           # NR25 Table 1 ('diffusivity of sound', units assumed m^2/s)
GAMMA_PHYS, BETA_PHYS = 1.0, 1.0 / C                    # NR25 l.1751: beta = 1/c, gamma = 1
BETA_A = 3.5                                            # NR25 Table 1


def physical(P0=1e5, nu=8.9e-6, L=2e-3, p_ref=1e4, R0=R0):
    w0 = np.sqrt(3 * KAPPA * P0 / (RHO0 * R0 ** 2))     # NR25 l.102-104
    delta = 4 * nu / (w0 * R0 ** 2)                     # NR25 l.100
    v0 = 4 * np.pi / 3 * R0 ** 3
    mu = 4 * np.pi * R0 / RHO0
    zeta = (KAPPA + 1) * w0 ** 2 / (2 * v0)
    xi = 1 / (6 * v0)
    tsc = L / C
    par = dict(P0=P0, nu=nu, L=L, p_ref=p_ref, w0_phys=w0, f0_phys=w0 / (2 * np.pi), delta=delta,
               w0=w0 * tsc, bt=B_DIFF / (C * L), gt=GAMMA_PHYS * L, bet=BETA_PHYS * C,
               zt=zeta * v0 * tsc ** 2, xt=xi * v0, mut=mu * p_ref * tsc ** 2 / v0,
               eta_phys=BETA_A * p_ref / (RHO0 * C ** 2),
               n_per_n0=RHO0 * C ** 2 * v0 / p_ref)
    return par


# ---------------------------------------------------------------- excitation
def psi_hat(M, kappa=2.0):
    """psi(t) = (exp(kappa cos wt) - I0(kappa)) / s,  s = max|.|; psi_m = I_m(kappa)/s (m>=1), psi_0 = 0."""
    s = np.exp(kappa) - iv(0, kappa)
    ph = np.array([0.0] + [iv(m, kappa) for m in range(1, M + 1)], dtype=complex) / s
    return ph


def to_time(uh, nt):
    """uh[..., 0..M] -> samples u(t_k), t_k = k T/nt."""
    M = uh.shape[-1] - 1
    X = np.zeros(uh.shape[:-1] + (nt // 2 + 1,), dtype=complex)
    X[..., :M + 1] = uh
    return np.fft.irfft(X, n=nt) * nt


def to_harm(u, M):
    nt = u.shape[-1]
    return np.fft.rfft(u)[..., :M + 1] / nt


def square_h(uh, nt=None):
    M = uh.shape[-1] - 1
    nt = nt or 4 * M + 4
    u = to_time(uh, nt)
    return to_harm(u * u, M)


# ---------------------------------------------------------------- ODE harmonic balance
def ode_solve(ph, par, w, zt=None, xt=None, v_init=None, tol=1e-13, maxit=2000, relax=None):
    """Wrapper: plain fixed point, falls back to under-relaxation if it fails."""
    for rl in ([relax] if relax else [1.0, 0.5, 0.25]):
        try:
            return _ode_fp(ph, par, w, zt, xt, v_init, tol, maxit, rl)
        except RuntimeError:
            continue
    raise RuntimeError('ODE harmonic balance failed for all relaxations')


def _ode_fp(ph, par, w, zt, xt, v_init, tol, maxit, relax):
    """Periodic solution of v'' + d w0 v' + w0^2 v = zt v^2 + xt(2 v v'' + v'^2) - mut p,
    p given by harmonics ph[..., 0..M]. Fixed point on harmonics, vectorised over leading axes."""
    zt = par['zt'] if zt is None else zt
    xt = par['xt'] if xt is None else xt
    M = ph.shape[-1] - 1
    m = np.arange(M + 1)
    iw = 1j * m * w
    Dm = par['w0'] ** 2 + iw ** 2 + par['delta'] * par['w0'] * iw
    nt = 4 * M + 4
    v = -par['mut'] * ph / Dm if v_init is None else v_init.copy()
    if zt == 0 and xt == 0:
        return v, 0
    for it in range(maxit):
        if not np.all(np.isfinite(v)) or np.max(np.abs(v)) > 1e3:
            raise RuntimeError('ODE fixed point diverged')
        vt = to_time(v, nt); vdt = to_time(iw * v, nt); vddt = to_time(iw ** 2 * v, nt)
        N = to_harm(zt * vt ** 2 + xt * (2 * vt * vddt + vdt ** 2), M)
        vn = (N - par['mut'] * ph) / Dm
        with np.errstate(all='ignore'):
            err = np.max(np.abs(vn - v)) / max(np.max(np.abs(vn)), 1e-300)
        v = (1 - relax) * v + relax * vn
        if not np.isfinite(err):
            raise RuntimeError('ODE fixed point diverged')
        if err < tol:
            return v, it + 1
    raise RuntimeError('ODE fixed point: no convergence, err=%g' % err)


def chi_hat(ph, par, w):
    M = ph.shape[-1] - 1
    iw = 1j * np.arange(M + 1) * w
    return -par['mut'] * ph / (par['w0'] ** 2 + iw ** 2 + par['delta'] * par['w0'] * iw)


# ---------------------------------------------------------------- grid and operators
def smooth_step(t):
    t = np.clip(t, 0, 1)
    f = lambda s: np.where(s > 0, np.exp(-1 / np.maximum(s, 1e-300)), 0.0)
    return f(t) / (f(t) + f(1 - t))


class Grid:
    def __init__(self, n, D=(0.25, 0.75), phi_out=(0.1, 0.9)):
        self.n, self.h = n, 1.0 / n
        x = np.linspace(0, 1, n + 1)
        self.x = x
        self.X, self.Y = np.meshgrid(x, x, indexing='xy')   # node k = i + (n+1) j, i <-> x
        self.Xf, self.Yf = self.X.ravel(), self.Y.ravel()
        self.N = (n + 1) ** 2
        a, b = D
        self.D = D
        self.inD = (self.Xf >= a - 1e-12) & (self.Xf <= b + 1e-12) & (self.Yf >= a - 1e-12) & (self.Yf <= b + 1e-12)
        self.idxD = np.nonzero(self.inD)[0]
        lo, hi = phi_out
        s = lambda z: smooth_step((z - lo) / (a - lo)) * smooth_step((hi - z) / (hi - b))
        self.phi = s(self.Xf) * s(self.Yf)

    def lap1d(self, sig):
        n, h = self.n, self.h
        main = -2 * np.ones(n + 1, dtype=complex)
        off = np.ones(n, dtype=complex)
        Dm = sp.diags([off, main, off], [-1, 0, 1], format='lil')
        Dm[0, 1] = 2; Dm[n, n - 1] = 2
        Dm[0, 0] += -2 * h * sig; Dm[n, n] += -2 * h * sig
        return Dm.tocsr() / h ** 2

    def lap(self, sig):
        I = sp.identity(self.n + 1, format='csr')
        D1 = self.lap1d(sig)
        return (sp.kron(I, D1) + sp.kron(D1, I)).tocsc()

    def Lm(self, m, w, par):
        """L_m = -(m w)^2 - (1 + i m w bt) Lap_h with Robin dn + gt + i m w bet."""
        sig = par['gt'] + 1j * m * w * par['bet']
        return (-(m * w) ** 2 * sp.identity(self.N, format='csc') - (1 + 1j * m * w * par['bt']) * self.lap(sig)).tocsc()

    def trace_op(self, edges=('bottom',), nrec=64):
        """Linear interpolation to receivers at midpoints (2j+1)/(2 nrec) on chosen edges."""
        n = self.n
        s = (2 * np.arange(nrec) + 1) / (2 * nrec)
        rows, cols, vals = [], [], []
        r = 0
        for e in edges:
            for sj in s:
                pos = sj * n
                i0 = min(int(np.floor(pos)), n - 1); th = pos - i0
                for ii, wt in ((i0, 1 - th), (i0 + 1, th)):
                    if e == 'bottom': k = ii
                    elif e == 'top': k = ii + (n + 1) * n
                    elif e == 'left': k = (n + 1) * ii
                    else: k = n + (n + 1) * ii
                    rows.append(r); cols.append(k); vals.append(wt)
                r += 1
        return sp.csr_matrix((vals, (rows, cols)), shape=(r, self.N)) / np.sqrt(nrec)  # ~ L^2(Sigma) norm per edge

    def pixel_op(self, npx):
        """E: pixel coefficients (L^2-normalised indicators of npx x npx pixels of D) -> nodal values."""
        a, b = self.D
        wd = (b - a) / npx
        ix = np.clip(np.floor((self.Xf[self.idxD] - a) / wd).astype(int), 0, npx - 1)
        iy = np.clip(np.floor((self.Yf[self.idxD] - a) / wd).astype(int), 0, npx - 1)
        col = ix + npx * iy
        return sp.csr_matrix((np.ones(len(col)) / wd, (self.idxD, col)), shape=(self.N, npx * npx))


# ---------------------------------------------------------------- forward solver
class Forward:
    """Multiharmonic forward solver for amplitudes A_i, harmonics 1..M, sources designed so that
    (p0, v0) = (A phi psi, ODE(A phi psi)) solves the system for (eta, n) = (0, 0)."""

    def __init__(self, grid, par, w, M, amps, kappa=2.0, zt=None, xt=None):
        self.g, self.par, self.w, self.M, self.amps = grid, par, w, M, list(amps)
        self.zt = par['zt'] if zt is None else zt
        self.xt = par['xt'] if xt is None else xt
        self.ph = psi_hat(M, kappa)
        self.lus = {m: spla.splu(grid.Lm(m, w, par)) for m in range(1, M + 1)}
        self.Lmat = {m: grid.Lm(m, w, par) for m in range(1, M + 1)}
        # reference states and design sources
        self.p0, self.h = [], []
        for A in self.amps:
            p0 = A * grid.phi[:, None] * self.ph[None, :]
            hh = np.zeros_like(p0)
            for m in range(1, M + 1):
                hh[:, m] = self.Lmat[m] @ p0[:, m]
            self.p0.append(p0); self.h.append(hh)

    def W(self, A):
        v, _ = ode_solve(A * self.ph, self.par, self.w, self.zt, self.xt)
        return v

    def solve(self, eta, n, tol=1e-11, maxit=200, return_v=False):
        """eta, n: nodal arrays (supported in D). Returns list over amplitudes of p harmonics (N x (M+1))."""
        g, M, w = self.g, self.M, self.w
        iD = g.idxD
        out, vs, its = [], [], []
        m = np.arange(M + 1)
        for p0, hh in zip(self.p0, self.h):
            p = p0.copy()
            v = None
            for it in range(maxit):
                pD = p[iD]
                v, _ = ode_solve(pD, self.par, w, self.zt, self.xt, v_init=v)
                src = -(m * w) ** 2 * (eta[iD, None] * square_h(pD) + n[iD, None] * v)
                pn = hh.copy()
                pn[iD] += src
                for mm in range(1, M + 1):
                    pn[:, mm] = self.lus[mm].solve(pn[:, mm])
                pn[:, 0] = 0
                err = np.linalg.norm(pn - p) / max(np.linalg.norm(pn), 1e-300)
                p = pn
                if err < tol:
                    break
            its.append(it + 1)
            out.append(p); vs.append(v)
        self.last_its = its
        return (out, vs) if return_v else out


def sens_blocks(grid, par, w, M, E, T):
    """S_m = T L_m^{-1} (-(m w)^2) E  for m = 1..M (adjoint trick: solve with L_m^T)."""
    S = {}
    for m in range(1, M + 1):
        lu = spla.splu(grid.Lm(m, w, par))
        Y = lu.solve(np.asarray(T.T.todense(), dtype=complex), trans='T')     # N x nrec
        S[m] = -(m * w) ** 2 * (E.T @ Y).T                                      # nrec x P
    return S


def Mmat(fw_or_ph, par, w, amps, M, zt, xt, kappa=2.0):
    ph = psi_hat(M, kappa)
    s2 = square_h(ph[None, :])[0]
    rows = []
    for A in amps:
        v, _ = ode_solve(A * ph, par, w, zt, xt)
        rows.append(np.stack([A ** 2 * s2, v]))        # (2, M+1): column 'eta', column 'n'
    return np.array(rows)                               # (namps, 2, M+1)


def Kmat(S, Mm, harmonics):
    """Real-stacked K for unknowns (eta pixels, n pixels)."""
    blocks = []
    for i in range(Mm.shape[0]):
        for m in harmonics:
            blocks.append(np.hstack([Mm[i, 0, m] * S[m], Mm[i, 1, m] * S[m]]))
    Kc = np.vstack(blocks)
    return np.vstack([Kc.real, Kc.imag]), Kc

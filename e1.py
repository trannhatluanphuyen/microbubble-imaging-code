"""E1: solver verification.
(a) 2D manufactured solution of the full nonlinear system (eta, n, zeta, xi != 0): error vs h.
(b) 1D closed-form solution (eta = zeta = xi = 0, constant n, constant source, Robin both ends): error vs h.
(c) truncation in the number of harmonics M (nonlinear data on Sigma), reference M = 10.
(d) ODE harmonic balance vs. direct time integration to the periodic state.
"""
import numpy as np, json, time
import scipy.sparse.linalg as spla
from scipy.integrate import solve_ivp
from common import *

res = {}
par = physical(nu=8.9e-6)
w = par['w0']

# ---------------- (a) manufactured solution
def manufactured(n, M=4, A=1.0):
    g = Grid(n)
    X, Y = g.Xf, g.Yf
    s2 = 0.01
    r2 = (X - .5) ** 2 + (Y - .5) ** 2
    B = np.exp(-r2 / s2)
    lapB = B * (4 * r2 / s2 ** 2 - 4 / s2)
    ph = psi_hat(M)
    P = A * B[:, None] * ph[None, :]
    eta = 0.05 * np.exp(-((X - .55) ** 2 + (Y - .45) ** 2) / 0.005) * g.inD
    nn = 0.1 * np.exp(-((Y - .5) ** 2) / 0.002) * g.inD
    iD = g.idxD
    V, _ = ode_solve(P[iD], par, w)
    mm = np.arange(M + 1)
    h = np.zeros_like(P)
    for m in range(1, M + 1):
        h[:, m] = -(m * w) ** 2 * P[:, m] - (1 + 1j * m * w * par['bt']) * A * ph[m] * lapB
    h[iD] -= -(mm * w) ** 2 * (eta[iD, None] * square_h(P[iD]) + nn[iD, None] * V)
    fw = Forward(g, par, w, M, [A])
    fw.h = [h]; fw.p0 = [np.zeros_like(P)]
    p = fw.solve(eta, nn, tol=1e-13)[0]
    err = np.sqrt(np.sum(np.abs(p - P) ** 2) * g.h ** 2) / np.sqrt(np.sum(np.abs(P) ** 2) * g.h ** 2)
    return err, fw.last_its[0]

ea = []
for n in [32, 64, 128, 256]:
    e, it = manufactured(n)
    ea.append((n, e, it))
    print('manufactured', n, e, it, flush=True)
res['a_manufactured'] = [dict(n=n, relL2=e, fp_its=it) for n, e, it in ea]
res['a_rates'] = [float(np.log2(ea[k][1] / ea[k + 1][1])) for k in range(len(ea) - 1)]

# ---------------- (b) 1D closed form with Robin
def oned(n, m=1, nconst=0.1, f=1.0):
    g = Grid(n)
    sig = par['gt'] + 1j * m * w * par['bet']
    D1 = g.lap1d(sig)
    Rm = 1.0 / (par['w0'] ** 2 - (m * w) ** 2 + 1j * m * w * par['delta'] * par['w0'])
    # harmonic m, linear: -(mw)^2 u - (1+imwb) u'' = f + (mw)^2 n mut Rm u  (since v_m = -mut Rm u)
    a = -(1 + 1j * m * w * par['bt'])
    K = -(m * w) ** 2 * (1 + nconst * par['mut'] * Rm)
    # a u'' + K u = f
    Aop = a * D1 + K * sp.identity(n + 1)
    u = spla.spsolve(Aop.tocsc(), f * np.ones(n + 1, dtype=complex))
    k = np.sqrt(K / a)
    up = f / K
    alpha = -sig * up / (sig * np.cos(k / 2) - k * np.sin(k / 2))
    x = g.x
    uex = up + alpha * np.cos(k * (x - .5))
    # check BC of exact solution at x = 1: u' + sig u = 0
    bc = -alpha * k * np.sin(k / 2) + sig * (up + alpha * np.cos(k / 2))
    return np.max(np.abs(u - uex)) / np.max(np.abs(uex)), abs(bc)

import scipy.sparse as sp
eb = []
for n in [32, 64, 128, 256, 512]:
    e1, bc = oned(n, m=1); e3, _ = oned(n, m=3)
    eb.append((n, e1, e3))
    print('1D', n, e1, e3, 'bc exact', bc, flush=True)
res['b_1d'] = [dict(n=n, relmax_m1=a, relmax_m3=b) for n, a, b in eb]

# ---------------- (c) harmonic truncation
g = Grid(128)
X, Y = g.Xf, g.Yf
eta = 0.05 * np.exp(-((X - .55) ** 2 + (Y - .45) ** 2) / 0.005) * g.inD
nn = 0.1 * np.exp(-((Y - .5) ** 2) / 0.002) * g.inD
T = g.trace_op()
Mref = 10
fr = Forward(g, par, w, Mref, [1.0])
pr = fr.solve(eta, nn, tol=1e-13)[0]
dref = (T @ pr)[:, 1:4]
ec = []
for M in [3, 4, 5, 6, 8]:
    f = Forward(g, par, w, M, [1.0])
    p = f.solve(eta, nn, tol=1e-13)[0]
    d = (T @ p)[:, 1:4]
    e = np.linalg.norm(d - dref) / np.linalg.norm(dref)
    ec.append((M, e)); print('M', M, e, flush=True)
res['c_truncation_data_m1to3'] = [dict(M=M, rel=e) for M, e in ec]

# ---------------- (d) ODE: harmonic balance vs time integration
ed = []
for nu, A in [(8.9e-6, 1.0), (1e-6, 0.4)]:
    pp = physical(nu=nu)
    M = 12
    ph = psi_hat(M)
    vh, _ = ode_solve(A * ph, pp, w)
    Tper = 2 * np.pi / w
    pt = lambda t: np.real(np.sum(A * ph * np.exp(1j * np.arange(M + 1) * w * t)) * 2 - A * ph[0])
    def rhs(t, y):
        v, vd = y
        # (1 - 2 xi v) v'' = -d w0 v' - w0^2 v + zt v^2 + xi v'^2 - mut p
        acc = (-pp['delta'] * pp['w0'] * vd - pp['w0'] ** 2 * v + pp['zt'] * v ** 2 + pp['xt'] * vd ** 2 - pp['mut'] * pt(t)) / (1 - 2 * pp['xt'] * v)
        return [vd, acc]
    ncyc = int(np.ceil(40 / (pp['delta'] * pp['w0'] * Tper))) + 5
    sol = solve_ivp(rhs, [0, ncyc * Tper], [0, 0], rtol=1e-11, atol=1e-13, dense_output=True)
    tt = (ncyc - 1) * Tper + np.linspace(0, Tper, 200, endpoint=False)
    vti = sol.sol(tt)[0]
    vhb = np.array([np.real(2 * np.sum(vh * np.exp(1j * np.arange(M + 1) * w * (t - (ncyc - 1) * Tper))) - vh[0]) for t in tt])
    e = np.max(np.abs(vti - vhb)) / np.max(np.abs(vti))
    ed.append(dict(delta=pp['delta'], A=A, cycles=ncyc, relmax=e)); print('ODE', pp['delta'], A, e, flush=True)
res['d_ode'] = ed
json.dump(res, open('../results/res_E1.json', 'w'), indent=1, default=float)

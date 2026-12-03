"""Independent check of the physical parameters (omega_0, delta, resonance peak) and two numerical checks of Lemma 3.3.

Formulas (NR25 = V. Nikolic, T. Rauscher, J. Sci. Comput. 107 (2026), Art. 41):
  delta  = 4 nu / (omega0 R0^2)
  omega0 = sqrt(3 kappa P0 / (rho0 R0^2))
  v0 = 4 pi R0^3 / 3
  mu = 4 pi R0 / rho0, zeta = (kappa+1) omega0^2 / (2 v0), xi = 1/(6 v0)
  parameters: NR25 Table 1; ambient pressure p_stat = 100 kPa and viscosity 8.9 mPa s
  from Nikolic-Rauscher, SIAM J. Appl. Math. 85 (2025), Table 1.
Run: python3 physical_parameters.py
"""
import numpy as np
from scipy.special import iv

c, rho0, R0, kap, b = 1500.0, 1000.0, 2e-6, 1.4, 1e-3


def params(P0, nu):
    w0 = np.sqrt(3 * kap * P0 / (rho0 * R0**2))
    delta = 4 * nu / (w0 * R0**2)
    v0 = 4 * np.pi * R0**3 / 3
    mu = 4 * np.pi * R0 / rho0
    zeta = (kap + 1) * w0**2 / (2 * v0)
    xi = 1 / (6 * v0)
    return dict(P0=P0, nu=nu, omega0=w0, f0=w0 / (2 * np.pi), delta=delta,
                v0=v0, mu=mu, zeta=zeta, xi=xi,
                mu_tilde=mu / (v0 * w0**2), kappaP0=kap * P0,
                zeta_tilde=zeta * v0 / w0**2, xi_tilde=xi * v0)


print("=== Physical parameters (SI) ===")
for P0, nu in [(100.0, 8.9e-6), (1e5, 8.9e-6), (1e5, 1e-6)]:
    d = params(P0, nu)
    print(f"P0={P0:.0e} Pa nu={nu:.1e}: omega0={d['omega0']:.4e} rad/s, "
          f"f0={d['f0']:.4e} Hz, delta={d['delta']:.4f}")
    print(f"   v0={d['v0']:.4e} m^3, mu={d['mu']:.4e}, zeta={d['zeta']:.4e}, "
          f"xi={d['xi']:.4e}")
    print(f"   nondimensional (v=v0*vt, t=s/omega0): mu/(v0 omega0^2)={d['mu_tilde']:.4e}"
          f" = 1/(kappa P0)={1/d['kappaP0']:.4e}; zeta~={d['zeta_tilde']:.4f};"
          f" xi~={d['xi_tilde']:.4f}")
    dl = d['delta']
    if dl < np.sqrt(2):
        wpk = d['omega0'] * np.sqrt(1 - dl**2 / 2)
        gain = 1 / (dl * np.sqrt(1 - dl**2 / 4))
        print(f"   P1: peak of |chi_m| at m*omega={wpk:.4e} rad/s"
              f" (= {wpk/d['omega0']:.4f} omega0); |chi(peak)|/|chi(0)|={gain:.3f}")
    else:
        print("   P1: delta >= sqrt(2): |chi_m| decreases monotonically in m*omega (no peak)")
    print(f"   b*omega0/c^2 = {b*d['omega0']/c**2:.3e}")

print("\n=== Gas volume fraction n0*v0 and kappa~ n0 (NR25) ===")
v0 = 4 * np.pi * R0**3 / 3
for n0 in [1e9, 1e12, 1e12 * 1e6]:  # bubbles/m^3; 1e12/mL = 1e18/m^3
    for pref in [1e4, 1e5, 1e6]:
        print(f"n0={n0:.0e}/m^3 pref={pref:.0e}: n0 v0={n0*v0:.3e},"
              f" kappa~n0={rho0*c**2*v0*n0/pref:.3e}")

print("\n=== Example psi = exp(k cos wt): psi_m = I_m(k), (psi^2)_m = I_m(2k) ===")
for k in [0.5, 1.0, 2.0]:
    m = np.arange(1, 41)
    a = iv(m, k)
    s_full = iv(m, 2 * k)
    s_mean0 = iv(m, 2 * k) - 2 * iv(0, k) * iv(m, k)   # psi - mean
    print(f"k={k}: min I_m(k)={a.min():.2e} (>0); min I_m(2k)={s_full.min():.2e};"
          f" mean-free psi: number of m<=40 with (psi^2)_m<=0: {(s_mean0<=0).sum()},"
          f" first m with >0: {m[s_mean0>0][0] if (s_mean0>0).any() else None}")
    print("     (psi^2)_m (mean-free psi), m=1..6:", np.array2string(s_mean0[:6], precision=3))

# ---------- Check of Lemma 3.3: harmonic balance for the nondimensional ODE ----------
# w'' + dl w' + w = zt w^2 + xt (2 w w'' + w'^2) - a*psi(s),  chu ky 2*pi/Om
print("\n=== Check of Lemma 3.3 (harmonic balance) ===")


def periodic_solution(a, Om, dl, zt, xt, psi_hat, K=64, tol=1e-13):
    n = 2 * K
    s = np.arange(n) * 2 * np.pi / (Om * n)
    k = np.fft.fftfreq(n, d=1.0 / n)  # integer harmonics
    D = (1j * k * Om)
    L = D**2 + dl * D + 1.0
    f = -a * np.real(np.fft.ifft(psi_hat * n))
    w = np.real(np.fft.ifft(np.fft.fft(f) / L))
    conv = False
    for _ in range(200):
        W = np.fft.fft(w)
        wt = np.real(np.fft.ifft(D * W))
        wtt = np.real(np.fft.ifft(D**2 * W))
        rhs = zt * w**2 + xt * (2 * w * wtt + wt**2) + f
        wn = np.real(np.fft.ifft(np.fft.fft(rhs) / L))
        if np.max(np.abs(wn - w)) < tol:
            w = wn
            conv = True
            break
        w = wn
    if not conv:
        raise RuntimeError(f'harmonic balance did not converge (a={a}, Om={Om})')
    return np.fft.fft(w) / n  # Fourier coefficients (1/T)int w e^{-ikOm s}


K = 64
n = 2 * K
kk = np.fft.fftfreq(n, d=1.0 / n)
kap_psi = 1.0
psi_hat = np.zeros(n, complex)
for j in range(n):
    psi_hat[j] = iv(abs(int(kk[j])), kap_psi) if abs(kk[j]) < K // 2 else 0.0
psi_hat[0] = 0.0  # remove the mean
for (dl, Om) in [(0.87, 0.5), (0.098, 0.3)]:
    for (zt, xt) in [(1.2, 1 / 6)]:
        L = (1j * kk * Om)**2 + dl * (1j * kk * Om) + 1
        chi = -psi_hat / L
        print(f"delta={dl}, Om=omega/omega0={Om}, zeta~={zt}, xi~={xt}")
        for A1, A2 in [(1e-3, 2e-3), (1e-2, 2e-2), (3e-2, 1e-2)]:
            W1 = periodic_solution(A1, Om, dl, zt, xt, psi_hat, K)
            W2 = periodic_solution(A2, Om, dl, zt, xt, psi_hat, K)
            G = (A1**2 * W2 - A2**2 * W1) / (A1 * A2 * (A1 - A2))
            for m in [1, 2, 3, 5]:
                rel = abs(G[m] - chi[m]) / abs(chi[m])
                print(f"   A=({A1:.0e},{A2:.0e}) m={m}: |G_m-chi_m|/|chi_m|={rel:.3e}"
                      f"  (scales like A1*A2={A1*A2:.1e})")

"""Figures 1-3 of the paper, exported directly by matplotlib (vector PDF + 600 dpi PNG).
Run from src/:  python3 figs_paper.py
Inputs: ../results/res_E2.json, ../results/res_E3.json, ../results/rec_bp_*.npz."""
import sys, os, json, numpy as np, matplotlib
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.getcwd())
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from common import physical, psi_hat, chi_hat

BLUE, ORANGE = '#257de0', '#f47230'          # validated categorical pair (delta = 0.87, delta = 0.098)
INK, GRID = '#191919', '#d9d9d9'
plt.rcParams.update({'font.size': 10, 'axes.labelsize': 10, 'legend.fontsize': 8, 'lines.linewidth': 1.8,
                     'axes.linewidth': 0.8, 'axes.edgecolor': '#666666', 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.5, 'pdf.fonttype': 42, 'font.family': 'serif'})
OUT = '../figures/'
FC = '../results/'
CASES = (('d087', BLUE, r'$\delta=0.87$', 8.9e-6), ('d0098', ORANGE, r'$\delta=0.098$', 1e-6))
MK = {'d087': 'o', 'd0098': '^'}   # delta is distinguished by colour AND marker (readable in grey scale)

# ---------------- Figure 1 (E2)
r2 = json.load(open('../results/res_E2.json')); ratios = np.array(r2['ratios']); rows = r2['rows']
fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.5), constrained_layout=True)
x = np.linspace(0.2, 2.0, 721)
for key, col, lab, nu in CASES:
    mk = MK[key]
    par = physical(nu=nu); ph = psi_hat(1)
    c = np.array([abs(chi_hat(ph, par, xx * par['w0'])[1]) for xx in x]) / abs(par['mut'] * ph[1] / par['w0'] ** 2)
    ax[0].plot(x, c, color=col, label=lab, marker=mk, ms=4, markevery=60)
    d = par['delta']
    if d < np.sqrt(2):
        ax[0].plot([np.sqrt(1 - d ** 2 / 2)], [1 / (d * np.sqrt(1 - d ** 2 / 4))], '*', color='k', ms=8, mec='white', mew=0.8, zorder=5)
    kw = dict(color=col, marker=mk, ms=4, markevery=4, mfc='white')
    ax[1].plot(ratios, [rw[key + '_nl_amp_n'][0] for rw in rows], '-', **kw)
    ax[1].plot(ratios, [rw[key + '_nl_amp_eta'][0] for rw in rows], '--', **kw)
    ax[2].plot(ratios, [rw[key + '_nl_px4']['smin'] for rw in rows], '-', **kw)
    ax[2].plot(ratios, [rw[key + '_lin_px4']['smin'] for rw in rows], '--', **kw)
ax[0].set_yscale('log'); ax[0].set_xlabel(r'$\omega/\omega_0$'); ax[0].set_ylabel(r'$|\hat\chi_1|\,\omega_0^2/(\mu|\hat\psi_1|)$')
ax[0].legend(frameon=False); ax[0].set_title('(a)', fontsize=10)
ax[1].set_yscale('log'); ax[1].set_xlabel(r'$\omega/\omega_0$'); ax[1].set_ylabel(r'row norms of $M_1^{-1}$')
ax[1].set_ylim(30, 3e3); ax[1].set_title('(b)', fontsize=10)
ax[1].plot([], [], '-', color='#666666', label=r'$n_0$ row'); ax[1].plot([], [], '--', color='#666666', label=r'$\eta$ row')
ax[1].legend(frameon=False, loc='upper left')
ax[2].set_yscale('log'); ax[2].set_xlabel(r'$\omega/\omega_0$'); ax[2].set_ylabel(r'$\sigma_{\min}(K_3)$, $4^2$ pixels')
ax[2].plot([], [], '-', color='#666666', label=r'with $\zeta,\xi$'); ax[2].plot([], [], '--', color='#666666', label=r'$\zeta=\xi=0$')
ax[2].legend(frameon=False, loc='lower left'); ax[2].set_title('(c)', fontsize=10)
fig.savefig(OUT + 'fig1_E2.pdf'); fig.savefig(OUT + 'fig1_E2.png', dpi=600)

# ---------------- Figure 2 (E3)
r3 = json.load(open('../results/res_E3.json'))
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.6), constrained_layout=True)
for key, col, lab, _ in CASES:
    mk = MK[key]
    al = [a['alpha'] for a in r3[key]['alpha']]
    ax[0].plot(al, [a['nl']['amp_n'][0] for a in r3[key]['alpha']], '-', color=col, marker=mk, ms=5, label=lab + r', $n_0$ row')
    ax[0].plot(al, [a['nl']['amp_eta'][0] for a in r3[key]['alpha']], '--', color=col, marker=mk, ms=5, mfc='white', label=lab + r', $\eta$ row')
    sel = [a for a in r3[key]['A1'] if 'nl' in a]; A1 = [a['A1'] for a in sel]
    ax[1].plot(A1, [a['nl']['amp_n'][0] for a in sel], '-', color=col, marker=mk, ms=5)
    ax[1].plot(A1, [a['nl']['amp_eta'][0] for a in sel], '--', color=col, marker=mk, ms=5, mfc='white')
ax[0].set_yscale('log'); ax[0].set_xlabel(r'$A_2/A_1$  ($A_1=0.4$)'); ax[0].set_ylabel(r'row norms of $M_1^{-1}$')
ax[0].set_title('(a)', fontsize=10); ax[0].set_ylim(20, 1.5e5)
ax[0].legend(frameon=False, fontsize=7, ncol=2, loc='upper center')
ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlabel(r'$A_1$  ($A_2=A_1/2$)'); ax[1].set_title('(b)', fontsize=10)
ax[1].set_xticks([0.025, 0.05, 0.1, 0.2, 0.5]); ax[1].set_xticklabels(['0.025', '0.05', '0.1', '0.2', '0.5']); ax[1].minorticks_off()
fig.savefig(OUT + 'fig2_E3.pdf'); fig.savefig(OUT + 'fig2_E3.png', dpi=600)

# ---------------- Figure 3 (E4): one-hue sequential ramps, white -> saturated
CM_ETA = LinearSegmentedColormap.from_list('eta', ['#ffffff', '#cce3fd', '#6aabf1', '#257de0', '#1757ac'])
CM_N = LinearSegmentedColormap.from_list('n', ['#ffffff', '#fde0cf', '#f9a77c', '#f47230', '#c4501a'])
S = json.load(open(FC + 'rec_bp_summary.json'))
cases = [('orig_1e',), ('wide_4e',)]
fig, ax = plt.subplots(2, 4, figsize=(6.5, 3.4), constrained_layout=True)
for j, (c,) in enumerate(cases):
    d = np.load(FC + 'rec_bp_%s.npz' % c); NC = int(d['NC'])
    sh = lambda f: np.asarray(f).reshape(NC + 1, NC + 1) if np.asarray(f).size == (NC + 1) ** 2 else np.asarray(f).reshape(NC, NC)
    for row, key, vmax, cm in ((0, 'eta', 0.05, CM_ETA), (1, 'n', 0.1, CM_N)):
        for k, kk in enumerate((key + '_true', key + '_rec')):
            F = sh(d[kk]).real; n = F.shape[0]; a, b = n // 4, 3 * (n - 1) // 4 + 1
            im = ax[row, 2 * j + k].imshow(F[a:b, a:b], origin='lower', cmap=cm, vmin=0, vmax=vmax,
                                           extent=[0.25, 0.75, 0.25, 0.75])
            ax[row, 2 * j + k].set_xticks([]); ax[row, 2 * j + k].set_yticks([]); ax[row, 2 * j + k].grid(False)
        fig.colorbar(im, ax=ax[row, 2 * j + 1], shrink=0.8)
    ax[0, 2 * j].set_title('(%s) true' % 'ab'[j], fontsize=8)
    ax[0, 2 * j + 1].set_title('reconstruction', fontsize=8)
ax[0, 0].set_ylabel(r'$\tilde\eta$'); ax[1, 0].set_ylabel(r'$\tilde n$')
fig.savefig(OUT + 'fig3_E4.pdf'); fig.savefig(OUT + 'fig3_E4.png', dpi=600)
print('ok')

import json, glob, numpy as np
for f in sorted(glob.glob('../results/res_E4s_*.json')):
    o = json.load(open(f))
    print('##', o['tag'], 'delta %.4f w/w0 %.2f R0 %.1e' % (o['delta'], o['w_over_w0'], o['R0']), '|y| %.3e' % o['data_norm'],
          'eps_bp %.4f eps_nodal %.4f eps_gen %.4f' % (o['eps_bp_rel'], o['eps_nodal_rel'], o['eps_gen_rel']), 'best', {k: round(v, 3) for k, v in o['best_pixel'].items()})
    for lev in sorted(set(r['noise'] for r in o['runs'])):
        rs = [r for r in o['runs'] if r['noise'] == lev]
        line = '  noise %.2f (n=%d)' % (lev, len(rs))
        for rule in ('old', 'bp', 'gen'):
            st = [r[rule]['stop'] for r in rs]
            e = np.array([[r[rule]['err_eta'], r[rule]['err_n']] for r in rs])
            line += ' | %s stop %s eta %.3f±%.3f n %.3f±%.3f' % (rule, st[0] if len(set(st)) == 1 else st, e[:, 0].mean(), e[:, 0].std(ddof=1), e[:, 1].mean(), e[:, 1].std(ddof=1))
        oe = np.array([[r['oracle_eta'], r['oracle_n']] for r in rs])
        line += ' | oracle eta %.3f±%.3f n %.3f±%.3f' % (oe[:, 0].mean(), oe[:, 0].std(ddof=1), oe[:, 1].mean(), oe[:, 1].std(ddof=1))
        print(line)

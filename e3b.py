"""E3b: single excitation vs two excitations (sigma_min on pixel spaces 4^2, 8^2) at w = w0."""
import numpy as np, json
import scipy.sparse.linalg as spla
from common import *
N=3; g=Grid(128); T=g.trace_op(); Tt=np.asarray(T.T.todense(),dtype=complex)
out={}
for key,nu in (('d087',8.9e-6),('d0098',1e-6)):
    par=physical(nu=nu); w=par['w0']
    Y={m:spla.splu(g.Lm(m,w,par)).solve(Tt,trans='T') for m in range(1,N+1)}
    for k in (4,8):
        E=g.pixel_op(k); S={m:-(m*w)**2*(E.T@Y[m]).T for m in Y}
        for lab,amps in (('one_A0.4',[0.4]),('two_0.4_0.2',[0.4,0.2]),('two_0.4_0.38',[0.4,0.38])):
            for zl,(zt,xt) in (('nl',(par['zt'],par['xt'])),('lin',(0,0))):
                Mm=Mmat(None,par,w,amps,N,zt,xt)
                for hl,hs in (('m123',[1,2,3]),('m1',[1])):
                    K,_=Kmat(S,Mm,hs); s=np.linalg.svd(K,compute_uv=False)
                    out['%s_px%d_%s_%s_%s'%(key,k,lab,zl,hl)]=dict(smin=s[-1],smax=s[0])
for kk,v in out.items(): print(kk,'%.3e'%v['smin'],'%.3e'%v['smax'])
json.dump(out,open('../results/res_E3b.json','w'),indent=1,default=float)

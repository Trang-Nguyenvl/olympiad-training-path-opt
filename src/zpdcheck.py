import copy, json, numpy as np
from data import suite; from heur import *; from core import objective
I=suite()['Real-7T']; I.Delta=float(__import__('sys').argv[1]); J=copy.deepcopy(I); J.zpd='static'
out={}
for nm,K in [('static',J),('dynamic',I)]:
  c=Ctx(K); Zg,Xg,Yg=greedy(c); best=None
  for sd in [11,22,33]:
    r=sa(c,Yg,T0=20,alpha=0.01**(1/4000),iters=4000,seed=sd)
    if best is None or r[0]>best[0]: best=r
  X=best[1]; v=0; tot=int(X.sum()); hard=0
  for s in range(K.S):
    for p in range(K.P):
      for t in range(K.T):
        if X[s,p,t]:
          k=K.topic[p]; lim=K.ell[s,k]+K.Delta+K.eta*X[s,K.Pk[k],:t].sum()
          if K.d[p]>lim+1e-9: v+=1
  out[nm]=dict(Z=best[0],assign=tot,viol_dyn=v,cov=float(objective(K,X)[3].mean()))
print(out); json.dump(out,open('res_zpd_'+__import__('sys').argv[1]+'.json','w'))

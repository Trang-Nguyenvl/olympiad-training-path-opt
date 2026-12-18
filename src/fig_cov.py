import os; os.makedirs('fig', exist_ok=True)
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from data import suite, TOPICS; from heur import *; from core import objective
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5})
I=suite()['Real-7T']; c=Ctx(I); Zg,Xg,Yg=greedy(c)
Zs,Xs,Ys,_=sa(c,Yg,T0=20,alpha=0.01**(1/4000),iters=4000,seed=11)
Xh=np.load('best_real_X.npy')
fig,(a1,a2)=plt.subplots(1,2,figsize=(7.2,2.4))
x=np.arange(I.K); w=0.27
for i,(lab,X,col) in enumerate([('Greedy',Xg,'#DD8452'),('SA',Xs,'#4C72B0'),('MILP + warm-start',Xh,'#8172B3')]):
    z=objective(I,X)[3]; a1.bar(x+(i-1)*w,100*z.mean(0),w,color=col,label=lab)
    load=[sum(I.r[p] for p in range(I.P) if X[:,p,t].any()) for t in range(I.T)]
    share=[X[:,:,t].sum()/max(1,X[:,:,t].any(0).sum()) for t in range(I.T)]
    a2.plot(range(1,I.T+1),share,'o-',color=col,label=lab)
a1.set_xticks(x); a1.set_xticklabels(TOPICS); a1.set_ylabel('% học sinh đạt bao phủ'); a1.set_ylim(0,110)
a1.legend(fontsize=6.5,frameon=False,ncol=3,loc='upper center'); a1.set_title('(a) Bao phủ theo chuyên đề',fontsize=9)
a2.set_xlabel('Tuần'); a2.set_ylabel('Số HS làm chung một bài được chữa'); a2.set_title('(b) Mức chia sẻ bài chữa',fontsize=9); a2.legend(fontsize=6.5,frameon=False)
plt.tight_layout(); plt.savefig('fig/cov.png',dpi=200)
print([round(100*objective(I,X)[3].mean(),1) for X in [Xg,Xs,Xh]], [round(X.sum()/X.any(0).sum(),2) for X in [Xg,Xs,Xh]])

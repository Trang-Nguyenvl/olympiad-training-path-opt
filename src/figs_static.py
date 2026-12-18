import os; os.makedirs('fig', exist_ok=True)
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, networkx as nx
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from data import suite, TOPICS
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
COL=['#4C72B0','#DD8452','#55A868','#C44E52','#8172B3','#937860','#DA8BC3']
# Fig: DAG of Real-7T
I=suite()['Real-7T']
G=nx.DiGraph(); G.add_nodes_from(range(I.P)); G.add_edges_from(I.E)
pos={}
for k in range(I.K):
    ps=[p for p in range(I.P) if I.topic[p]==k]
    for j,p in enumerate(sorted(ps,key=lambda p:(I.d[p],p))):
        pos[p]=(k*1.0+ (0.18 if j%2 else -0.18), -I.d[p]-0.08*j)
fig,ax=plt.subplots(figsize=(7.2,3.6))
intra=[(u,v) for u,v in I.E if I.topic[u]==I.topic[v]]; cross=[(u,v) for u,v in I.E if I.topic[u]!=I.topic[v]]
nx.draw_networkx_edges(G,pos,edgelist=intra,ax=ax,edge_color='#999',width=0.7,arrowsize=6,node_size=60)
nx.draw_networkx_edges(G,pos,edgelist=cross,ax=ax,edge_color='#C44E52',width=0.6,alpha=0.55,arrowsize=6,node_size=60,connectionstyle='arc3,rad=0.12')
nx.draw_networkx_nodes(G,pos,ax=ax,node_size=60,node_color=[COL[I.topic[p]] for p in range(I.P)],edgecolors='k',linewidths=0.4)
ax.set_xticks(range(I.K)); ax.set_xticklabels(TOPICS); ax.tick_params(left=True,bottom=True,labelleft=True,labelbottom=True)
ax.set_yticks([-2,-4,-6,-8]); ax.set_yticklabels(['d=2','d=4','d=6','d=8']); ax.set_ylabel('Độ khó')
ax.set_title(f'Đồ thị tiên quyết Real-7T: {I.P} bài, {len(I.E)} cạnh ({len(intra)} nội chuyên đề – xám, {len(cross)} liên chuyên đề – đỏ)',fontsize=9)
for s in ['top','right']: ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig('fig/dag.png',dpi=200); plt.close()

# Fig: toy example timeline
fig,axs=plt.subplots(1,2,figsize=(7.2,2.0),sharey=True)
plans={'Nghiệm khả thi (tham lam ngắn hạn), Z = 39':{('An',1):['P2'],('Bình',1):[],('An',2):['P3'],('Bình',2):['P4']},
       'Nghiệm tối ưu (MILP, vét cạn xác nhận), Z* = 70':{('An',1):['P3'],('Bình',1):['P1'],('An',2):['P2','P4'],('Bình',2):['P2','P4']}}
tau={'An':{'P2':2.5,'P3':2,'P4':2.5},'Bình':{'P1':2,'P2':2.5,'P4':2.5}}
tc={'P1':COL[0],'P2':COL[0],'P5':COL[0],'P3':COL[2],'P4':COL[2]}
for ax,(tt,pl) in zip(axs,plans.items()):
    for (s,w),ps in pl.items():
        y=0 if s=='An' else 1; x=(w-1)*5.5
        for p in ps:
            ax.barh(y,tau[s][p],left=x,color=tc[p],edgecolor='k',height=0.6,alpha=0.85)
            ax.text(x+tau[s][p]/2,y,p,ha='center',va='center',color='w',fontweight='bold'); x+=tau[s][p]
    ax.axvline(5.25,color='k',ls='--',lw=0.7)
    ax.set_xticks([2,7.75]); ax.set_xticklabels(['Tuần 1 (≤4h)','Tuần 2 (≤5h)'])
    ax.set_yticks([0,1]); ax.set_yticklabels(['An','Bình']); ax.set_title(tt,fontsize=8.5); ax.invert_yaxis(); ax.set_xlim(0,11)
plt.tight_layout(); plt.savefig('fig/toy.png',dpi=200); plt.close()

# Fig: framework
fig,ax=plt.subplots(figsize=(7.2,2.3)); ax.axis('off'); ax.set_xlim(-0.15,10.05); ax.set_ylim(0,3)
def box(x,y,w,h,t,c):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',fc=c,ec='k',lw=0.7)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=7.6)
box(0.0,1.0,1.9,1.0,'Dữ liệu\n6 tệp CSV\n(bài, DAG, HS,\ntuần, chuyên đề)','#eef')
box(2.4,1.0,1.9,1.0,'Tiền xử lý\ncố định biến\n(đã vững, ZPD,\ntuần sớm nhất ES)','#efe')
box(4.8,1.9,2.3,0.95,'Phương pháp chính xác\nMILP (1)–(12), HiGHS\nBranch-and-Cut + cận LP','#fee')
box(4.8,0.15,2.3,1.25,'Phương pháp xấp xỉ 2 tầng\nTầng trên: kế hoạch chữa Y\n(Greedy → SA)\nTầng dưới: Decode(Y)','#ffe')
box(7.7,1.0,2.2,1.0,'Kiểm chứng độc lập\nverify() (2)–(12)\nZ, gap theo cận đối ngẫu','#eee')
for a,b in [((1.95,1.5),(2.35,1.5)),((4.35,1.6),(4.75,2.3)),((4.35,1.4),(4.75,0.8)),((7.15,2.3),(7.65,1.6)),((7.15,0.8),(7.65,1.4))]:
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,lw=0.8))
ax.add_patch(FancyArrowPatch((6.3,1.45),(6.3,1.85),arrowstyle='-|>',mutation_scale=9,lw=0.8,ls='--'))
ax.text(6.4,1.62,'warm-start',fontsize=6.5,style='italic')
plt.tight_layout(); plt.savefig('fig/framework.png',dpi=200); plt.close()
print('ok',len(intra),len(cross))

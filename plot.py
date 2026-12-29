import matplotlib.pyplot as plt
import pandas as pd

g = pd.read_csv('grid.csv')
p = pd.read_csv('pareto.csv')
b = pd.read_csv('budgets.csv')
fig,(ax,bx) = plt.subplots(1,2,figsize=(12,5),layout='constrained')
ax.scatter(g.av_end2end_delay,g.powermeter_av,s=11,color='#d4dce5',label='All settings')
ax.scatter(p.av_end2end_delay,p.powermeter_av,s=15,color='#067b79',label='3D Pareto set')
for i,label in [(9,'Reference'),(313,'Minimum within limits')]:
    r = g.iloc[i]
    ax.scatter(r.av_end2end_delay,r.powermeter_av,color='#c34719',s=40)
    ax.annotate(label,(r.av_end2end_delay,r.powermeter_av),xytext=(7,6),textcoords='offset points')
ax.set(xlabel='Mean delay (s)',ylabel='Server power (W)',title='Power and latency • AP1 is the third objective')
ax.legend(frameon=False,loc='upper right')
for name,color in [('random','#294880'),('LHS','#067b79')]:
    t = b[b.method==name]
    bx.plot(t.budget,t.regret_W,'o-',color=color,label=name)
    bx.fill_between(t.budget,t.low95,t.high95,color=color,alpha=.18)
bx.set(xscale='log',xlabel='Settings queried (log scale)',ylabel='Mean excess power (W)',title='Search budget • mean delay ≤ 1 s, AP1 loss ≤ 0.02')
bx.legend(frameon=False)
for a in (ax,bx):
    a.spines[['top','right']].set_visible(False)
    a.grid(axis='y',alpha=.18)
fig.savefig('benchmark.png',dpi=180)

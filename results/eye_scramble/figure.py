"""Figure of the eye test: python results/eye_scramble/figure.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
C="results/eye_scramble/cache/"
g=np.load("results/fixed_weights/cache/graph.npz"); a=np.load(C+"eye.npz"); b=np.load(C+"eye_repaired.npz")
t=g["cell_type"][a["inputs"]]; y=g["position"][a["inputs"],1]; c=a["centres"]
fig,ax=plt.subplots(2,3,figsize=(11,7.4),layout="constrained")
r=np.random.default_rng(0)
for x,(m,e,n) in zip(ax[0],[(t=="R1-6",a,"R1-6, ull actual"),(np.isin(t,["R7","R8"]),a,"R7 i R8, ull actual"),(np.isin(t,["R7","R8"]),b,"R7 i R8, recol·locats")]):
    p=c[e["cell"][m]]+r.normal(0,3,(m.sum(),2))
    s=x.scatter(*p.T,c=y[m],s=5,cmap="viridis",vmin=np.percentile(y,2),vmax=np.percentile(y,98)); x.set_aspect("equal"); x.set_title(n); x.set_xticks([]); x.set_yticks([])
bar=fig.colorbar(s,ax=ax[0],ticks=[],shrink=.8); bar.set_label("posició real a la mosca\ndorsal → ventral")
f=pd.read_csv("results/eye_scramble/fixed.csv"); q=pd.read_csv("results/eye_scramble/repaired.csv")
K=["real","scramble","per_image"]; N=["Sense\nbarrejar","Barreja\nfixa","Barreja diferent\na cada imatge"]
for x,(task,v,n) in zip(ax[1],[("shapes","test","Formes"),("numerosity","test","Numerositat"),("numerosity","test_equalized","Numerositat, àrea igualada")]):
    for i,(d,l,col) in enumerate([(f,"ull actual","#7a7a7a"),(q,"R7 i R8 recol·locats","#2166ac")]):
        d=d[(d.task==task)&(d.passes==5)&(d.noise==.1)]
        h=[100*d[d.kind==k][v].mean() for k in K]; s=[0]+[100*d[d.kind==k][v].std() for k in K[1:]]
        o=x.bar(np.arange(3)+(i-.5)*.38,h,.36,yerr=s,color=col,label=l,ecolor="black"); x.bar_label(o,[f"{z:.0f}" for z in h],padding=2)
    x.axhline(50,color="black",lw=.8,ls="--"); x.set_ylim(40,95); x.set_xticks(range(3),N); x.set_title(n); x.spines[["top","right"]].set_visible(False)
ax[1,0].set_ylabel("encert (%), pesos fixos, amb soroll"); ax[1,0].legend(frameon=False,loc="upper right")
fig.savefig("results/eye_scramble/prova_ull.png",dpi=180)

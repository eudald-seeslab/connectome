import os, sys, pickle
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
Z = os.path.join(sys.argv[1], ''); D = 'new_data/'
m=pd.read_csv(Z+'match.csv'); mi=pd.read_csv(Z+'mi1.csv'); d=pd.read_csv(Z+'directions.csv'); g=pd.read_csv(Z+'grid.csv')
# two points of FlyWire per neuron would help little: keep only the clear matches
m=m[(m.nm<1500)&(m.second-m.nm>1000)]; mi=mi.merge(m,on='neu').merge(d.rename(columns=dict(x='dx',y='dy',z='dz')),on='mi1').merge(g.rename(columns=dict(ind='mi1',x='p',y='q')),on='mi1')
print('clear Mi1 with a direction:',len(mi),'of',len(d))
v=d[['x','y','z']].to_numpy(); print('mean direction',v.mean(0).round(2),'z range',v[:,2].min().round(2),v[:,2].max().round(2))
mi['elev']=np.degrees(np.arcsin(mi.dz)); mi['azim']=np.degrees(np.arctan2(-mi.dy,mi.dx)); print(mi[['azim','elev']].describe().loc[['min','50%','max']].round(0).T)
# plane around the centre of the eye, in degrees (equidistant)
c=v.mean(0)/np.linalg.norm(v.mean(0)); side=np.cross([0,0,1],c); side/=np.linalg.norm(side); up=np.cross(c,side)
w=mi[['dx','dy','dz']].to_numpy(); w=w/np.linalg.norm(w,axis=1)[:,None]; ang=np.degrees(np.arccos(w@c)); t=np.c_[w@side,w@up]; t=t/np.linalg.norm(t,axis=1)[:,None]*ang[:,None]
back=np.sign(np.corrcoef(t[:,0],mi.azim)[0,1]); mi['h'],mi['vv']=t[:,0]*back,t[:,1]   # h grows towards the back
dd=cKDTree(t).query(t,2)[0][:,1]; print('spacing between ommatidia, degrees',np.median(dd).round(1))
a=pd.read_csv(D+'neuron_annotations.tsv',sep='\t',low_memory=False,usecols=['root_id','cell_type','side','pos_x','pos_y','pos_z'])
types=a.set_index('root_id'); con=pd.read_csv(D+'connections.csv',usecols=['pre_root_id','post_root_id','syn_count'])
new=pd.read_csv(D+'left_visual_positions_all_neurons.csv'); old=pd.read_csv(D+'before_2026-12-28/left_visual_positions_all_neurons.csv').set_index('root_id')
l1=set(a[(a.cell_type=='L1')&(a.side=='left')].root_id); known=mi.set_index('root_id')[['h','vv','p','q','elev','azim']]
def top(pre,post,least):
    s=con[con.pre_root_id.isin(pre)&con.post_root_id.isin(post)].groupby(['pre_root_id','post_root_id']).syn_count.sum().reset_index()
    tot=s.groupby('pre_root_id').syn_count.transform('sum'); s['share']=s.syn_count/tot
    s=s.sort_values('syn_count').drop_duplicates('pre_root_id',keep='last'); return s[(s.syn_count>=least)&(s.share>.5)].set_index('pre_root_id').post_root_id
allmi=set(a[(a.cell_type=='Mi1')&(a.side=='left')].root_id)
r16=new[new.cell_type=='R1-6'].root_id; inner=new[new.cell_type!='R1-6']
L=top(l1,allmi,10); R=top(set(r16),l1,5); col16=R.map(L).dropna(); col78=top(set(inner.root_id),allmi,3)
def table(col):
    f=col[col.isin(known.index)]; o=known.loc[f].set_index(f.index); n=new.set_index('root_id').loc[f.index]
    o[['nx','ny']]=n[['x_axis','y_axis']]; o[['ox','oy']]=old.loc[f.index,['x_axis','y_axis']]; o['type']=n.cell_type; o['by']=n.placed_by; return o
A,B=table(col16),table(col78)
# anatomy alone: FlyWire's point of R7 and R8 against the axes of the columns (M5 to M10)
pts=inner.root_id.map(types.pos_x).to_numpy()
P=types.loc[inner.root_id,['pos_x','pos_y','pos_z']].to_numpy(float)*[4,4,40]
m5=mi[['m5.X','m5.Y','m5.Z']].to_numpy() if 'm5.X' in mi else mi[[k for k in mi if k.startswith('m5')]].to_numpy(); m10=mi[['x','y','z']].to_numpy() if 'x' in mi else mi[['X','Y','Z']].to_numpy()
u=m10-m5; f=((P[:,None]-m5[None])*u).sum(2)/(u**2).sum(1); f=f.clip(-.7,.3); dist=np.linalg.norm(P[:,None]-(m5+f[...,None]*u),axis=2)
j=dist.argmin(1); so=np.sort(dist,1); ok=(so[:,0]<4000); colan=pd.Series(mi.root_id.to_numpy()[j[ok]],index=inner.root_id[ok]); C=table(colan)
both=colan.index.intersection(col78.index); print('R7/R8 in the medulla by anatomy',ok.sum(),'column spacing nm',np.median(cKDTree(m10).query(m10,2)[0][:,1]).round())
def poly(x,k):
    x=(x-256)/256; return np.stack([x[:,0]**i*x[:,1]**j for i in range(k+1) for j in range(k+1-i)],1)
def fit(x,y,k):
    keep=np.ones(len(x),bool)
    for _ in range(5):
        W=np.linalg.lstsq(poly(x[keep],k),y[keep],rcond=None)[0]; e=np.linalg.norm(poly(x,k)@W-y,axis=1); keep=e<4*np.median(e)
    return W
rng=np.random.default_rng(0); T=['h','vv']
for eye,xy in (('OLD',['ox','oy']),('CORRECTED',['nx','ny'])):
    print('=====',eye)
    for n,t in (('R1-6',A),('R7/R8 by contacts with Mi1',B),('R7/R8 by anatomy',C)):
        print(f"{n}: n={len(t)} r horizontal {np.corrcoef(t[xy[0]],t.h)[0,1]:.2f} vertical {np.corrcoef(t[xy[1]],t.vv)[0,1]:.2f}")
    for k in (1,3):
        fold=rng.integers(0,5,len(A)); e=np.empty(len(A))
        for q in range(5):
            W=fit(A[xy].to_numpy()[fold!=q],A[T].to_numpy()[fold!=q],k); e[fold==q]=np.linalg.norm(poly(A[xy].to_numpy()[fold==q],k)@W-A[T].to_numpy()[fold==q],axis=1)
        W=fit(A[xy].to_numpy(),A[T].to_numpy(),k); r=[]
        for t in (B,C): x=np.linalg.norm(poly(t[xy].to_numpy(),k)@W-t[T].to_numpy(),axis=1); r.append(x)
        sh=np.linalg.norm(poly(B[xy].to_numpy(),k)@W-B[T].to_numpy()[rng.permutation(len(B))],axis=1)
        print(f' map of degree {k} from R1-6, median error in degrees (90%): R1-6 {np.median(e):.1f} ({np.percentile(e,90):.1f}); R7/R8 contacts {np.median(r[0]):.1f} ({np.percentile(r[0],90):.1f}); R7/R8 anatomy {np.median(r[1]):.1f} ({np.percentile(r[1],90):.1f}); shuffled {np.median(sh):.1f}')
x=pd.concat([colan.rename('an'),col78.rename('con')],axis=1).dropna(); x=x[x.an.isin(known.index)&x.con.isin(known.index)]
gd=np.linalg.norm(known.loc[x.an,T].to_numpy()-known.loc[x.con,T].to_numpy(),axis=1); print('column by anatomy against by contacts, degrees: median',np.median(gd).round(1),'n',len(x),'same',(x.an==x.con).mean().round(2))
print(B.by.value_counts().to_dict(),B.type.value_counts().to_dict())
pickle.dump((A,B,C),open(Z+'tables.pkl','wb'))
print('=================== details')
xy=['nx','ny']; W=fit(A[xy].to_numpy(),A[T].to_numpy(),3); err=lambda t:np.linalg.norm(poly(t[xy].to_numpy(),3)@W-t[T].to_numpy(),axis=1)
B['e'],A['e'],C['e']=err(B),err(A),err(C); s=lambda e:f'n={len(e)} median {np.median(e):.1f}, within 2 ommatidia (9.2 deg) {np.mean(e<9.2):.2f}, over 30 deg {np.mean(e>30):.2f}'
print('R1-6',s(A.e))
for k,t in B.groupby('by'): print('contacts',k,s(t.e))
C['dist']=pd.Series(so[ok,0],index=inner.root_id[ok])
for lim in (1000,2000,3000,4000):
    for k,t in C[C.dist<lim].groupby('by'): print('anatomy <',lim,k,s(t.e))
W1=fit(A[xy].to_numpy(),A[T].to_numpy(),1); M=np.array([W1[2 if False else [i for i,(p,q) in enumerate([(i,j) for i in range(2) for j in range(2-i)]) if (p,q)==ax][0]] for ax in ((1,0),(0,1))])
print('degrees per half image: along x -> (back, up)',M[0].round(0),'along y ->',M[1].round(0))
print('rotation of the image x axis',np.degrees(np.arctan2(M[0][1],-M[0][0])).round(0),'of the y axis',np.degrees(np.arctan2(M[1][0],M[1][1])).round(0))
# real horizontal and vertical (azimuth, elevation) against the image
for t,n in ((A,'R1-6'),): print(n,'r x-azimuth',np.corrcoef(t.nx,t.azim)[0,1].round(2),'x-elev',np.corrcoef(t.nx,t.elev)[0,1].round(2),'y-elev',np.corrcoef(t.ny,t.elev)[0,1].round(2),'y-azim',np.corrcoef(t.ny,t.azim)[0,1].round(2))
# R7/R8 placed again without any Mi1 among their partners
sys.path[:0]=['.','data_processing']
import place_photoreceptors as pp
ty,si,inp,rid=pp.load_graph(); ix=pd.Series(np.arange(len(rid)),index=rid); pl=np.full((len(rid),2),np.nan); n16=new[new.cell_type=='R1-6']; n16=n16[n16.root_id.isin(ix.index)]
pl[ix[n16.root_id]]=n16[['x_axis','y_axis']]; eye=np.zeros(len(rid),bool); eye[ix.reindex(new.root_id).dropna().astype(int)]=True
got=pp.place_r7_r8(pl,ty,eye,(si=='left')&~np.isin(ty,('R1-6','R7','R8','Mi1')),inp)
B2=B[B.index.isin(ix.index)].copy(); B2[xy]=got[ix[B2.index]]; B2=B2[B2.nx.notna()]; print('placed without Mi1, column by contact with Mi1',s(err(B2)))
C2=C[(C.dist<2000)&C.index.isin(ix.index)].copy(); C2[xy]=got[ix[C2.index]]; C2=C2[C2.nx.notna()]; print('placed without Mi1, column by anatomy <2 um',s(err(C2)))
print('=================== more')
for sd in ('left','right'):
    for kind in ('all','selected'):
        q=pd.read_csv(D+f'{sd}_visual_positions_{kind}_neurons.csv'); q=q[q.cell_type!='R1-6']; print(sd,kind,q.groupby('cell_type').placed_by.value_counts().to_dict())
# the equator from the lamina (cartridges with 7 or 8 R1-6), without the uCT of the other fly
pr=pd.read_csv(Z+'pr_number.csv'); print(pr.n.value_counts().to_dict())
eq=set(pr[pr.n.isin([7,8])].mi1); mid=mi[mi.mi1.isin(eq)]; print('equator Mi1: Zhao elevation',mid.elev.describe()[['min','50%','max']].round(0).to_dict())
ea=A[col16.reindex(A.index).isin(mid.root_id)]
c0=ea[xy].to_numpy(); c0=c0-np.median(c0,0); uu,ss,vt=np.linalg.svd(c0,full_matrices=False); print('R1-6 of the equator in our image: n',len(ea),'angle of their line to the horizontal',np.degrees(np.arctan(vt[0,1]/vt[0,0])).round(0),'spread',(ss/np.sqrt(len(ea))).round(0))
# those left to their neighbours: place them with fewer synapses
out=pp.mean_place; keep={}
def weaker(matrix,place,wanted,least):
    return out(matrix,place,wanted,1 if least==5 and wanted is eye78 else least)
eye78=None; orig=pp.place_r7_r8
lam,_=out(inp,pl,(si=='left')&np.isin(ty,('L1','L2','L3')),5); p2=lam
nn=(si=='left')&~np.isin(ty,('R1-6','R7','R8','Mi1'))
for _ in range(3):
    a_,sp=out(inp,p2,nn&np.isnan(p2[:,0]),10); sm=sp<40; p2[sm]=a_[sm]
g1,_=out(inp.T.tocsr(),p2,eye&np.isin(ty,('R7','R8')),1)
nb=B[(B.by=='neighbours')&B.index.isin(ix.index)].copy(); nb[xy]=g1[ix[nb.index]]; nb=nb[nb.nx.notna()]; print('those of the neighbours, with 1 to 4 synapses',s(err(nb)) if len(nb) else 0)
al=new[(new.placed_by=='neighbours')]; k=al.root_id.isin(ix.index); print('left, by neighbours:',len(al),'with some usable synapse',np.isfinite(g1[ix[al.root_id[k]].astype(int),0]).sum(),'without any connection at all',(np.asarray(inp.sum(0)).ravel()[ix[al.root_id[k]].astype(int)]==0).sum())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fg,ax=plt.subplots(1,3,figsize=(12,4.6),layout='constrained')
for x_,(t,c_,ti) in zip(ax,((A,['nx','ny'],'R1-6'),(B,['ox','oy'],"R7/R8, ull antic"),(B,['nx','ny'],"R7/R8, ull corregit"))):
    im=x_.scatter(t[c_[0]],t[c_[1]],c=t.elev,cmap='viridis',vmin=-70,vmax=80,s=16,lw=0); x_.set(title=ti,xlim=(0,512),ylim=(0,512),aspect='equal',xticks=[],yticks=[],xlabel='davant →')
W1i=np.linalg.inv(M); ax[0].set_ylabel('amunt →'); fg.colorbar(im,ax=ax,label='Elevació segons Zhao (graus)',shrink=.8)
fg.savefig(Z+'zhao.png',dpi=200)

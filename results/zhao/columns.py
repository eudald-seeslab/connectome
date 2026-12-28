import os, sys; sys.path[:0]=['.','data_processing']
import numpy as np, pandas as pd, place_photoreceptors as pp
from scipy.spatial import cKDTree
Z = os.path.join(sys.argv[1], '')
ty,si,inp,rid=pp.load_graph(); ix=pd.Series(np.arange(len(rid)),index=rid)
a=pd.read_csv('new_data/neuron_annotations.tsv',sep='\t',low_memory=False,usecols=['root_id','cell_type','side','pos_x','pos_y','pos_z','soma_x','soma_y','soma_z']).drop_duplicates('root_id').set_index('root_id')
pos=a[['pos_x','pos_y','pos_z']].to_numpy(float)*[4,4,40]
mid=np.mean([pos[(a.cell_type=='Mi1')&(a.side==s)].mean(0) for s in ('left','right')],0)
M=pd.read_csv(Z+'mi1.csv'); d=pd.read_csv(Z+'directions.csv'); M=M.merge(d.rename(columns=dict(x='dx',y='dy',z='dz')),on='mi1')
m10=M[['x','y','z']].to_numpy(); m5=M[['m5.x','m5.y','m5.z']].to_numpy(); V=M[['dx','dy','dz']].to_numpy()
layers=[m5+(m10-m5)*f for f in np.linspace(-.6,1.2,10)]; pts=np.concatenate(layers); col=np.tile(np.arange(len(M)),10)
def img(sd):
    q=pd.read_csv(f'new_data/{sd}_visual_positions_all_neurons.csv'); q=q[(q.cell_type=='R1-6')&q.root_id.isin(ix.index)]
    L=np.flatnonzero((ty=='L1')&(si==sd)); Mi=np.flatnonzero((ty=='Mi1')&(si==sd))
    m=inp[L][:,ix[q.root_id].to_numpy()].toarray(); b=m.argmax(0); ok=(m.max(0)>=5)&(m.max(0)>.5*m.sum(0))
    w=inp[Mi][:,L].toarray(); bm=w.argmax(0); okm=w.max(0)>=10
    r=np.flatnonzero(ok&okm[b]); return q[['x_axis','y_axis']].to_numpy()[r],rid[Mi[bm[b[r]]]]
def tilt(xy,v,sd):
    # direction of up in the image: local, in the tangent plane at the centre of the eye
    az=np.degrees(np.arctan2(-v[:,1],v[:,0])); el=np.degrees(np.arcsin(v[:,2])); c=V.mean(0)/np.linalg.norm(V.mean(0)); s=np.cross([0,0,1],c); s/=np.linalg.norm(s); u=np.cross(c,s)
    g=np.degrees(np.arccos(np.clip(v@c,-1,1))); t=np.c_[v@s,v@u]; t=t/np.linalg.norm(t,axis=1)[:,None]*g[:,None]
    back=1 if np.corrcoef(t[:,0],az)[0,1]>0 else -1; h=t[:,0]*back*(1 if sd=='right' else -1); Y=np.c_[h,t[:,1]]  # as the image: x to the right
    X=(xy-256)/256; keep=np.ones(len(X),bool)
    for _ in range(6):
        W=np.linalg.lstsq(np.c_[X,np.ones(len(X))][keep],Y[keep],rcond=None)[0]; e=np.linalg.norm(np.c_[X,np.ones(len(X))]@W-Y,axis=1); keep=e<3*np.median(e)
    J=W[:2].T; uu,ss,vt=np.linalg.svd(J); R=uu@vt; return np.degrees(np.arctan2(R[1,0],R[0,0])),np.linalg.det(R),np.median(e),ss
def register(target,mirror,rng=None,order=1,seed_angle=0):
    # moves Zhao's columns (mirrored) onto the Mi1 points of the other side
    T=pts.copy()
    if mirror: T[:,0]=2*mid[0]-T[:,0]
    T0=T-T.mean(0); ang=np.radians(seed_angle); Rm=np.array([[1,0,0],[0,np.cos(ang),-np.sin(ang)],[0,np.sin(ang),np.cos(ang)]]); T=T0@Rm.T+np.median(target,0)
    use=target if rng is None else target[rng.integers(0,len(target),len(target))]; use=use[np.linalg.norm(use-np.median(use,0),axis=1)<2.2e5]
    B=T.copy(); f=lambda x:np.c_[np.ones(len(x)),x-T.mean(0)] 
    for it in range(60):
        dd,i=cKDTree(B).query(use); k=dd<np.percentile(dd,90); src=T[i[k]]; W=np.linalg.lstsq(f(src),use[k],rcond=None)[0]; B=f(T)@W
    dd,i=cKDTree(B).query(target); return col[i],dd
c0=V.mean(0)/np.linalg.norm(V.mean(0)); s_=np.cross([0,0,1],c0); s_/=np.linalg.norm(s_); u_=np.cross(c0,s_)
def plane(v):  # degrees: (towards the back, up)
    g=np.degrees(np.arccos(np.clip(v@c0,-1,1))); t=np.c_[v@s_,v@u_]; t=t/np.maximum(np.linalg.norm(t,axis=1),1e-9)[:,None]*g[:,None]
    az=np.arctan2(-v[:,1],v[:,0]); return t*[1 if np.corrcoef(t[:,0],az)[0,1]>0 else -1,1]
H=plane(V)
m=pd.read_csv(Z+'match.csv'); m=m[(m.nm<1500)&(m.second-m.nm>1000)].merge(M.reset_index()[['index','neu']],on='neu')
h=H[m['index']]; pd.DataFrame(dict(root_id=m.root_id,towards_front=-h[:,0],up=h[:,1])).to_csv('new_data/left_columns_zhao.csv',index=False); print(len(m))

# Zhao's Mi1 (FAFB, CATMAID) against FlyWire's right Mi1
import os, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
Z = os.path.join(sys.argv[1], '')
D = 'new_data/'
sk=pd.read_csv(Z+'skeletons.csv')
a=pd.read_csv(D+'neuron_annotations.tsv',sep='\t',low_memory=False,usecols=['root_id','cell_type','side','pos_x','pos_y','pos_z'])
for side in ('left',):
    m=a[(a.cell_type=='Mi1')&(a.side==side)].reset_index(drop=True)
    p=m[['pos_x','pos_y','pos_z']].to_numpy(float)*[4,4,40]
    q=sk[['X','Y','Z']].to_numpy(float); t=cKDTree(q); shift=np.zeros(3)
    d,i=t.query(p); print(side,len(m),'nm to the nearest skeleton',np.percentile(d,[10,50,90]).round())
    pass
    neu=sk.neu.to_numpy()
    # local displacement between both spaces: smooth, from the nearest nodes
    off=np.zeros_like(p)
    for it in range(15):
        d,i=t.query(p+off); r=q[i]-p; X=np.c_[np.ones(len(p)),(p-p.mean(0))/p.std(0)]; X=np.c_[X,X[:,1:]**2,X[:,1]*X[:,2],X[:,1]*X[:,3],X[:,2]*X[:,3]]
        ok=d<np.percentile(d,80); off=X@np.linalg.lstsq(X[ok],r[ok],rcond=None)[0]
    d,i=t.query(p+off); print('after a smooth shift',np.percentile(d,[10,50,90]).round(),'shift',off.mean(0).round())
    dist=np.full((len(p),neu.max()),1e6)
    for n in range(1,neu.max()+1): dist[:,n-1]=cKDTree(q[neu==n]).query(p+off)[0]
    r,c=linear_sum_assignment(np.minimum(dist,1e5)); dd=dist[r,c]; second=np.sort(dist,1)[:,1]
    print('one to one: matched',(dd<1500).sum(),'median nm',np.median(dd).round(),'nearest agrees',(dist.argmin(1)[r]==c).mean().round(3),'second nearest median',np.median(second).round())
    out=pd.DataFrame(dict(root_id=m.root_id[r].to_numpy(),neu=c+1,nm=dd,second=np.array([np.sort(np.delete(dist[x],y))[0] for x,y in zip(r,c)])))
    out.to_csv(Z+'match.csv',index=False)

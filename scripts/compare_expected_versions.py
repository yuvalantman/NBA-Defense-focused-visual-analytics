"""Compare expected-position versions as the reference for exposure, on December games not used to fit them.
The offense-only situation is removed from exposure and outcome with out-of-fold trees before correlating."""
import time,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import HistGradientBoostingRegressor as R
from sklearn.model_selection import GroupKFold
from fit_expected import fit_fixed
from nba_defense.expected import *
from check_exposure import *
HP=np.array([88.75,25])
def one(a):
    gid,sh,MM=a;M=ThreatModel.load(P/"threat");F={k:game_exposure(gid,p,M) for k,p in MM.items()};d=F["full"]
    O=np.stack([d[[f"ox_{i}" for i in range(5)]].to_numpy(float),d[[f"oy_{i}" for i in range(5)]].to_numpy(float)],-1);B=d[["ball_x","ball_y"]].to_numpy(float);h=d.handler.to_numpy();n=np.arange(len(d))
    dh=np.linalg.norm(O-HP,axis=-1);on=np.arange(5)==h[:,None];db=np.linalg.norm(O-B[:,None],axis=-1);sp=np.zeros(len(d));sp[3:]=dh[:-3][n[3:]-3,h[3:]]-dh[3:][n[3:]-3,h[3:]];sp[d.t<.6]=0
    X=np.c_[O[n,h],dh[n,h],sp,np.sort(np.where(on,99,dh),1)[:,:4],np.sort(np.where(on,99,db),1)[:,:4],d.t];X=pd.DataFrame(X,columns=[f"X{i}" for i in range(X.shape[1])]);X["poss_id"]=d.poss_id.astype(int).to_numpy();X["frame_id"]=d.frame_id.astype(int).to_numpy()
    for k in F:X["E_"+k]=F[k].E_team.to_numpy()
    m=moments(d,sh).drop(columns="E_team").merge(X,on=["poss_id","frame_id"]);return m[(m.t>=3)&m.live&(((m.t*5).round()%5)==0)]
if __name__=="__main__":
    t=time.time();s=pd.read_parquet(P/"tables/shots_all.parquet");s["pts"]=s.made*s.points_value;da=s.groupby("game_id").game_date.first();tr=da.index[da<"20160101"][::5]
    dec=[g for g in da.index[(da>="20151201")&(da<"20160101")] if g not in set(tr)][::6];G={int(k):v for k,v in s.groupby("game_id")}
    with ProcessPoolExecutor(7) as ex:
        V=dict(franks=("franks",True),onoff=("onoff",False),zones=("zones",False),far=("far",False),full=("full",False))
        MM,_=fit_fixed([f"{g:010d}" for g in tr[::2]],V,ex);print("fit",round(time.time()-t),flush=True)
        m=pd.concat(ex.map(one,[(f"{g:010d}",G[g],MM) for g in dec])).dropna(subset=["E_"+k for k in MM])
    print("Dec games",len(dec),"moments",len(m),round(time.time()-t),flush=True)
    X=m[[c for c in m if c[0]=="X"]].to_numpy();g=m.game_id.to_numpy();u,i=np.unique(g,return_inverse=True);rs=np.random.default_rng(0).integers(0,len(u),(400,len(u)))
    def oof(v):
        o=np.zeros(len(v))
        for a,b in GroupKFold(3).split(X,groups=g):o[b]=R(max_iter=80,learning_rate=.1,random_state=0).fit(X[a],v[a]).predict(X[b])
        return v-o,1-((v-o)**2).mean()/v.var()
    y,_=oof(np.where(m.lead.le(3),m.pts,0.));z,_=oof(m.lead.le(3).to_numpy()*1.);C={}
    for k in MM:
        e,r2=oof(m["E_"+k].to_numpy(float));C[k]=e;print(f"{k:7s} mean {m['E_'+k].mean():+.4f} >0 {(m['E_'+k]>0).mean():.2f} situation share {r2:.3f} partial corr points {np.corrcoef(e,y)[0,1]:.4f} shot {np.corrcoef(e,z)[0,1]:.4f}",flush=True)
    def pc(e,j):
        a,b,c=(np.bincount(i,q)[j].sum(1) for q in(e*y,e*e,y*y));return a/np.sqrt(b*c)
    for k in("onoff","zones","far","full"):print(k,"minus franks, points partial corr 95%",np.quantile(pc(C[k],rs)-pc(C["franks"],rs),[.025,.975]).round(4))
    print(round(time.time()-t))

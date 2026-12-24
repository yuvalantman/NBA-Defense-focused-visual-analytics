"""Why is mean exposure above zero? Put defenders at EP + random normal error with the fitted spread and compare."""
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from nba_defense.config import PROCESSED_DIR as P
from nba_defense.threat import ThreatModel,nearest_def
from nba_defense.exposure import exposure
def f(g):
    d=pd.read_parquet(P/f"exposure/{g}.parquet");d["i"]=np.arange(len(d))
    XY=lambda a:np.stack([d[[f"{a}x_{i}" for i in range(5)]].to_numpy(float),d[[f"{a}y_{i}" for i in range(5)]].to_numpy(float)],-1)
    O,D,EP=XY("o"),XY("def"),XY("ep");dh=np.linalg.norm(O-[88.75,25],axis=-1);sp=np.zeros_like(dh);sp[1:]=(dh[:-1]-dh[1:])/.2;sp=np.clip(sp,-25,25)
    k=(d.t>=3)&d.live&(d.i%4==0);k=k.to_numpy();dd=d[[f"d_{i}" for i in range(5)]].to_numpy();sig=np.linalg.norm(D-EP,axis=-1)/np.maximum(dd,1e-6)
    M=ThreatModel.load(P/"threat");r=np.random.default_rng(int(g));B=d[["ball_x","ball_y"]].to_numpy(float);h=d.handler.to_numpy(int)
    D2=EP+r.normal(size=EP.shape)*sig[...,None];e=exposure(O[k],D2[k],B[k],h[k],sp[k],EP[k],M)["E_team"];n=np.arange(k.sum())
    return pd.DataFrame(dict(real=d.E_team[k].to_numpy(),scatter=e,sp_real=nearest_def(O[k],D[k])[n,h[k]],sp_ep=nearest_def(O[k],EP[k])[n,h[k]],sp_sc=nearest_def(O[k],D2[k])[n,h[k]],near=dh[k][n,h[k]]<10))
if __name__=="__main__":
    ids=sorted(p.stem for p in (P/"exposure").glob("*.parquet"))[-140::12]
    with ProcessPoolExecutor(3) as e:d=pd.concat(e.map(f,ids))
    print(len(d),d.mean().round(4).to_dict(),"share>0",(d[["real","scatter"]]>0).mean().round(3).to_dict(),"sd",d[["real","scatter"]].std().round(3).to_dict());print(d.groupby("near")[["real","scatter"]].mean().round(4).to_string())

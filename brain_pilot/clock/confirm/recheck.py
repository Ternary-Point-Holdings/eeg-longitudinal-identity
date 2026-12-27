"""Independent recheck, separate code (numpy + sklearn)."""
import torch, numpy as np, json, scipy.io as sio, time; from sklearn.linear_model import RidgeClassifier; from concurrent.futures import ThreadPoolExecutor
B="C:/Users/opnin/eeg-identity-paper/brain_pilot/local_data/"; t0=time.time(); say=lambda *a:print(f"[{time.time()-t0:5.1f}s]",*a,flush=True)
S={"ubm_base":("feats/dortmund/ubm_base.pt","ubm_base_pretrained_mean"),"labram":("feats/dortmund/labram.pt","labram_pretrained_mean"),"cbramod":("feats_abl/dortmund/cbramod_f03_75.pt","cbramod_f03_75_final_mean"),"reve":("feats/dortmund/reve_offfilt.pt","reve_pretrained_offfilt_mean")}
rest=torch.load(B+"cogbci/feats_rest_fcz.pt",weights_only=False)["F"]; T={}
for m in ("ubm_base","labram+cbramod+classical","reve"):
    for c,d in torch.load(B+f"cogbci/feats_tasks_fcz_{m}.pt",weights_only=False)["F"].items(): T.setdefault(c,{}).update({k:v.numpy() for k,v in d.items() if k.endswith("_mean")})
nb=sio.loadmat(B+"cogbci/meta/notebook.mat",squeeze_me=True,struct_as_record=False)["notebook"]; code={"twoback":3,"oneback":4,"zeroback":5,"matbeasy":6,"matbmed":7,"matbdiff":8}
pos={c:np.array([[list(getattr(getattr(nb,f"SBJ_{i}"),f"SESS_{s}").Order).index(k) for s in (1,2,3)] for i in range(1,30)]) for c,k in code.items()}
rng=np.random.default_rng(0); acc=[]; rs=[]; rs0=[]
for m,(f,n) in S.items():
    d=torch.load(B+f,mmap=True,weights_only=False)["F"]; ws=[]
    for eye,(b,e) in {"EC":("rs_beg_ec","rs_end_ec"),"EO":("rs_beg_eo","rs_end_eo")}.items():
        X=d[eye][n].float().mean(2).numpy(); X=X/X.reshape(-1,X.shape[-1]).std(0); D=np.concatenate([X[:,1]-X[:,0],X[:,3]-X[:,2]]).astype(float); K=D@D.T; w=D.T@np.linalg.solve(K+.1*np.trace(K)/len(K)*np.eye(len(K)),np.ones(len(K)))
        b,e=rest[b][m+"_mean"].numpy(),rest[e][m+"_mean"].numpy(); s=np.concatenate([b,e]).reshape(-1,b.shape[-1]).std(0); acc.append((((e-b)/s)@w>0).mean(1)); ws.append(w)
    w=ws[1]; A=np.stack([T[c][m+"_mean"] for c in code],2); A=(A/A.reshape(-1,A.shape[-1]).std(0))@w; P=np.stack([pos[c] for c in code],2).astype(float)   # person x session x task
    def r(P):   # remove task mean and session mean, correlate clock reading with position
        a=A-A.mean((0,1)); a=a-a.mean(2,keepdims=True); p=P-P.mean((0,1)); p=p-p.mean(2,keepdims=True); return float((a*p).sum()/np.sqrt((a**2).sum()*(p**2).sum()))
    rs.append(r(P)); rs0.append([r(np.take_along_axis(P,rng.random(P.shape).argsort(2),2)) for _ in range(500)])
a=np.mean(acc,0); I=rng.integers(0,29,(10000,29)); say("1a, electrode-averaged features: %.1f"%(100*a.mean()),np.round(100*np.percentile(a[I].mean(1),[2.5,97.5]),1))
say("clock reading against task position, per model",np.round(rs,3),"mean %.3f"%np.mean(rs),"| order shuffled: 97.5th percentile %.3f, p=%.4f"%(np.percentile(np.mean(rs0,0),97.5),(1+(np.mean(rs0,0)>=np.mean(rs)).sum())/501))
prim=[("zeroback","oneback"),("oneback","twoback"),("zeroback","twoback"),("matbeasy","matbmed"),("matbmed","matbdiff"),("matbeasy","matbdiff")]
def one(m):
    out=np.zeros((2,6,29)); cnt=np.zeros((2,6,29))
    for j,(p,q) in enumerate(prim):
        X=np.stack([T[p][m+"_mean"],T[q][m+"_mean"]]).reshape(2,87,-1).astype(float); early=(pos[p]<pos[q]).ravel(); who=np.repeat(np.arange(29),3); G=np.random.default_rng(5)
        for rep in range(10):
            pm=G.permutation(29)
            for f in range(5):
                te=np.isin(who,pm[f::5]); u,v=[G.permutation(np.where(~te&z)[0]) for z in (early,~early)]; N=min(len(u),len(v))//2*2; h=N//2
                for arm,ix,tests in ((0,u[:N],[te&early]),(0,v[:N],[te&~early]),(1,np.r_[u[:h],v[:h]],[te&early,te&~early]),(1,np.r_[u[h:N],v[h:N]],[te&early,te&~early])):
                    Z=np.r_[X[0][ix],X[1][ix]]; mu,sd=Z.mean(0),Z.std(0)+1e-9; c=RidgeClassifier(alpha=Z.shape[1]).fit((Z-mu)/sd,np.r_[np.zeros(N),np.ones(N)])
                    for tt in tests:
                        for lab in (0,1): np.add.at(out[arm,j],who[tt],c.predict((X[lab][tt]-mu)/sd)==lab); np.add.at(cnt[arm,j],who[tt],1)
    return out/np.maximum(cnt,1)
with ThreadPoolExecutor(4) as ex: R=np.mean(list(ex.map(one,S)),0).mean(1)
d=R[0]-R[1]; say("Test 2 COG-BCI, electrode-averaged, other classifier and folds: fixed %.1f balanced %.1f difference %.2f"%(100*R[0].mean(),100*R[1].mean(),100*d.mean()),np.round(100*np.percentile(d[I].mean(1),[2.5,97.5]),2))

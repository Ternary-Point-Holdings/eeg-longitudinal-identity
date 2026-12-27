import sys; OUTC="C:/Users/opnin/eeg-identity-paper/brain_pilot/clock/confirm/"; sys.path[:0]=[OUTC,"C:/Users/opnin/eeg-identity-paper/brain_pilot/clock/hidden-clock"]
from clock_common import *; from bench_common import boot
ref=sys.argv[1]; Q=torch.load(LD+f"cogbci/feats_rest_{ref}.pt",weights_only=False); F,amp,ch=Q["F"],Q["amp"],Q["ch"]; assert Q["present"].all(); SH=[c for c in DCH if c in ch]; log("shared electrodes",len(SH)); R={"shared_electrodes":SH}
NAME={"band_power":"band_power_car","connectivity":"connectivity_car","coherence":"coh_complex_car"}; CO={"EC":("rs_beg_ec","rs_end_ec"),"EO":("rs_beg_eo","rs_end_eo")}
rng=np.random.default_rng(7); sg=torch.tensor(rng.choice([-1.,1.],(208,2000)),device=dev); hit=lambda s:(s>0).double()+.5*(s==0).double(); H={}; FL={}
def scale(b,e):
    sd=torch.cat([b,e]).reshape(-1,b.shape[-1]).std(0); inv=torch.where(sd>1e-6,1/sd.clamp_min(1e-6),torch.zeros_like(sd)); return (e-b)*inv
for m in FM+CL:
    for eye in EYES:
        D,person=dort_parts(remap(load(m,"dortmund",eye),kind_of(m),DCH,SH))["A"]; f=fit_clock(D,person); b,e=[remap(F[c][NAME.get(m,m)].to(dev),kind_of(m),ch,SH) for c in CO[eye]]; Df=scale(b,e)
        s=Df@f["w"]; H[m,eye]=hit(s).cpu().numpy(); K=(D@D.T).double(); L=K+f["lam"]*f["m"]*torch.eye(len(K),dtype=torch.double,device=dev); FL[m,eye]=hit((Df@D.T).double()@torch.linalg.solve(L,sg[torch.tensor(person,device=dev)])).mean((0,1)).cpu().numpy()
        log(m,eye,"dortmund cv %.3f lam %g | COG-BCI %.3f by session"%(f["cv_acc"],f["lam"],H[m,eye].mean()),H[m,eye].mean(0).round(3))
for t in ("car","fcz"):          # simple baselines, frozen on Dortmund, ridge penalty 100
    for eye in EYES:
        X=openpt("feats/dortmund/classical.pt")["F"][eye][f"band_power_{t}"].clone().float().to(dev); X=remap(X,"electrode",DCH,SH); av=lambda x:x.reshape(*x.shape[:-1],len(SH),-1).mean(-2); D,_=dort_parts(av(X))["A"]
        K=(D.T@D).double(); m=float((D**2).sum(1).mean()); w=torch.linalg.solve(K+100*m*torch.eye(K.shape[0],dtype=torch.double,device=dev),D.T.double()@torch.ones(len(D),dtype=torch.double,device=dev)); b,e=[av(remap(F[c][f"band_power_{t}"].to(dev),"electrode",ch,SH)) for c in CO[eye]]; H["bp_"+t,eye]=hit(scale(b,e).double()@w).cpu().numpy()
da=meta("labram","dortmund")[1].log()      # loudness [208,4,2]
for ei,eye in enumerate(EYES):
    sgn=float(torch.sign((da[:,1,ei]-da[:,0,ei]+da[:,3,ei]-da[:,2,ei]).mean())); i,j=[Q["conds"].index(c) for c in CO[eye]]; H["loudness",eye]=hit(sgn*(amp[...,j].log()-amp[...,i].log())).numpy()
P=lambda ms:np.mean([H[m,e] for m in ms for e in EYES],(0,2)); prim=P(FM); R["1a primary"]=boot(prim); fl=np.mean([FL[m,e] for m in FM for e in EYES],0); R["1a p vs flipped"]=float((1+(fl>=prim.mean()).sum())/2001); R["1a flip sd"]=round(100*float(fl.std()),2)
for lab,ms in [(m,[m]) for m in FM+CL+["bp_car","bp_fcz","loudness"]]+[("pretrained without Meta",FM[1:])]: R["1a "+lab]=boot(P(ms))
for e in EYES: R[f"1a primary {e}"]=boot(np.mean([H[m,e] for m in FM],(0,2)))
base=max(("bp_car","bp_fcz","loudness"),key=lambda k:P([k]).mean()); R["1a best simple baseline"]=base; R["1a lead over it"]=boot(prim-P([base])); g=R["1a primary"]; R["1a PASS"]=bool(g[0]>=65 and g[1]>55 and R["1a lead over it"][0]>=5)
# ---- 1b
nrm=torch.nn.functional.normalize
def chg(k):
    ch_,lv=[],[]
    for e in EYES:
        b,x=[F[c][k].to(dev).double() for c in CO[e]]; sd=torch.cat([b,x]).reshape(-1,b.shape[-1]).std(0).clamp_min(1e-9); ch_.append((x-b)/sd); lv.append((x+b)/2/sd)
    d,l=torch.cat(ch_,-1),torch.cat(lv,-1); return d-d.mean(0),l-l.mean((0,1))
def auc(d,own=None):
    a=torch.zeros(29,dtype=torch.double,device=dev); o=~torch.eye(29,dtype=torch.bool,device=dev)
    for i in range(3):
        for j in range(3):
            if i!=j:
                S=nrm(d[:,i],dim=1)@nrm(d[:,j],dim=1).T
                if own is not None: S=S[:,own]
                g_=S.diag()[:,None]; a+=((((S<g_)+.5*(S==g_).double())*o).sum(1)/28)/6
    return a.cpu().numpy()
def resid(d,l):
    r=torch.zeros_like(d); y=d.reshape(87,-1); x=l.reshape(87,-1); who=torch.arange(29,device=dev).repeat_interleave(3); K=x@x.T; lam=K.diag().mean()
    for p in range(29):
        te,tr=who==p,who!=p; r[p]=y[te]-K[te][:,tr]@torch.linalg.solve(K[tr][:,tr]+lam*torch.eye(int(tr.sum()),dtype=torch.double,device=dev),y[tr])
    return r
for k in ("ubm_base_mean","labram_mean","cbramod_mean","reve_mean","ubm_base_random_mean","labram_random_mean","band_power_car"):
    d,l=chg(k); R["1b "+k]=boot(auc(d)); R["1b residual "+k]=boot(auc(resid(d,l)))
    if k=="ubm_base_mean": R["1b shuffled owner (mean of 200)"]=round(100*float(np.mean([auc(d,torch.tensor(np.roll(np.arange(29),0)[rng.permutation(29)],device=dev)).mean() for _ in range(200)])),2)
g=R["1b ubm_base_mean"]; R["1b PASS"]=bool(g[0]>=65 and g[1]>55)
for k,v in R.items(): log(k,v)
json.dump(R,open(OUTC+f"test1_{ref}.json","w"),indent=1); np.savez(OUTC+f"test1_{ref}_hits.npz",**{"|".join(k):v for k,v in H.items()})
